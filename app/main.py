# ai-service/app/main.py
import os
import time
import uuid
import json
import asyncio
import logging
from contextvars import ContextVar
from datetime import datetime
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Header, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from app.schemas import (
    ArCaptureMetadata,
    SegmentationResponse,
    RAGRecommendationRequest,
    RAGRecommendationResponse,
    ChatRequest,
    ChatResponse,
    ChatHistoryItem,
    ChatHistoryResponse
)
from app.segmenter import FoodSegmentationEngine
from app.volumetric_estimator import VolumetricFoodEstimator
from app.vision_fallback import GeminiVisionFallbackEngine
from app.rag_recommender import recommender
from app.chatbot.rag_engine import chatbot_engine

# Correlation ID context for end-to-end distributed log tracing
CORRELATION_ID_HEADER = "X-Correlation-ID"
correlation_id_ctx: ContextVar[str] = ContextVar("correlation_id", default="-")


class _CorrelationIdLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = correlation_id_ctx.get("-")
        return True


# Configure structured logging for AI Service
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [NutriLens-AI] [cid=%(correlation_id)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_CorrelationIdLogFilter())

# Prevent verbose HTTP client logs from printing raw request URLs / query parameters
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("nutrilens-ai")

app = FastAPI(
    title="AR NutriLens - Food Segmentation Microservice",
    description="Instance segmentation pipeline with in-depth image diagnostics, auto-orientation & debug capture exports",
    version="1.2.0"
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    incoming_cid = request.headers.get(CORRELATION_ID_HEADER)
    cid = incoming_cid.strip()[:64] if incoming_cid and incoming_cid.strip() else uuid.uuid4().hex[:16]
    token = correlation_id_ctx.set(cid)
    try:
        response = await call_next(request)
        response.headers[CORRELATION_ID_HEADER] = cid
        return response
    finally:
        correlation_id_ctx.reset(token)

if os.path.exists("weights/yolo26_vietfood_seg.pt"):
    default_weights = "weights/yolo26_vietfood_seg.pt"
elif os.path.exists("weights/yolo26s_vietfood_seg.pt"):
    default_weights = "weights/yolo26s_vietfood_seg.pt"
elif os.path.exists("weights/yolov8_vietfood_seg.pt"):
    default_weights = "weights/yolov8_vietfood_seg.pt"
else:
    default_weights = "yolov8n-seg.pt"
weights_path = os.getenv("MODEL_WEIGHTS_PATH", default_weights)
engine = FoodSegmentationEngine(weights_path=weights_path)
volumetric_estimator = VolumetricFoodEstimator()
vision_fallback = GeminiVisionFallbackEngine()

# Cache last diagnostic info in memory for instant inspection
last_diagnostic_cache = {}

# Security limits & feature flags
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
ENABLE_DEBUG_ENDPOINTS = os.getenv("ENABLE_DEBUG_ENDPOINTS", "false").lower() == "true"
ENABLE_VISION_DEBUG_CAPTURE = os.getenv("ENABLE_VISION_DEBUG_CAPTURE", "false").lower() == "true"
MAX_DEBUG_CAPTURES = int(os.getenv("MAX_DEBUG_CAPTURES", "100"))
VISION_DEBUG_CAPTURE_DIR = os.getenv("VISION_DEBUG_CAPTURE_DIR", "").strip()


def _require_debug_endpoints_enabled():
    if not ENABLE_DEBUG_ENDPOINTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Debug diagnostic endpoints are disabled"
        )


def _require_authenticated_user(x_user_username: Optional[str]) -> str:
    if not x_user_username or not x_user_username.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Missing authenticated user identity"
        )
    return x_user_username.strip()


def get_debug_capture_dirs() -> List[str]:
    """
    Returns valid target directories for saving debug captures when debug capture is enabled.
    Uses VISION_DEBUG_CAPTURE_DIR when configured, otherwise resolves cleanly to
    `<ai-service-root>/debug_captures` (`/app/debug_captures` in Docker or local `ai-service/debug_captures`).
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.abspath(os.path.join(base_dir, "..", "debug_captures"))
    candidates = [VISION_DEBUG_CAPTURE_DIR] if VISION_DEBUG_CAPTURE_DIR else [default_dir]
    valid_dirs = []
    seen = set()
    for d in candidates:
        if d and d not in seen:
            seen.add(d)
            try:
                os.makedirs(d, exist_ok=True)
                if os.path.isdir(d) and os.access(d, os.W_OK):
                    valid_dirs.append(d)
            except Exception as ex:
                logger.warning(f"Debug capture directory '{d}' is not writable: {ex}")
    return valid_dirs


def _prune_old_captures(directory: str, prefix: str):
    """Keeps at most MAX_DEBUG_CAPTURES timestamped files per prefix (<= 0 disables pruning)."""
    if MAX_DEBUG_CAPTURES <= 0:
        return
    try:
        files = sorted(
            [f for f in os.listdir(directory) if f.startswith(prefix) and f.endswith(".jpg")]
        )
        excess = len(files) - MAX_DEBUG_CAPTURES
        for old_file in files[:max(0, excess)]:
            try:
                os.remove(os.path.join(directory, old_file))
            except OSError:
                pass
    except OSError:
        pass


def save_raw_debug_captures(content: bytes, timestamp_str: str) -> List[str]:
    """Saves raw incoming JPEG bytes when ENABLE_VISION_DEBUG_CAPTURE is enabled."""
    if not ENABLE_VISION_DEBUG_CAPTURE:
        return []
    saved_paths = []
    for d in get_debug_capture_dirs():
        p_ts = os.path.join(d, f"capture_{timestamp_str}.jpg")
        p_last = os.path.join(d, "last_unity_capture.jpg")
        for p in [p_ts, p_last]:
            try:
                with open(p, "wb") as f:
                    f.write(content)
                saved_paths.append(p)
            except Exception as e:
                logger.debug(f"Failed to write raw capture to {p}: {e}")
        _prune_old_captures(d, "capture_")
    return saved_paths


def draw_prediction_overlay(cv_img, all_detected, conf_threshold: float):
    """
    Draws bounding boxes, polygon masks, and confidence badges onto the image
    for instant visual inspection in debug_captures.
    """
    import cv2
    import numpy as np

    annotated = cv_img.copy()
    h, w = annotated.shape[:2]
    mask_layer = annotated.copy()

    # Distinguishable color palette (BGR)
    palette = [
        (46, 204, 113),   # Emerald Green
        (52, 152, 219),   # Sky Blue
        (155, 89, 182),   # Amethyst Purple
        (241, 196, 15),   # Sun Yellow
        (230, 126, 34),   # Orange
        (231, 76, 60),    # Coral Red
        (26, 188, 156),   # Turquoise
        (243, 156, 18)    # Amber
    ]

    has_mask = False
    total_class_counts = {}
    for it in all_detected:
        total_class_counts[it.foodCode] = total_class_counts.get(it.foodCode, 0) + 1
    class_instance_counters = {}

    for idx, it in enumerate(all_detected):
        color = palette[idx % len(palette)]
        is_qualified = it.confidence >= conf_threshold
        class_instance_counters[it.foodCode] = class_instance_counters.get(it.foodCode, 0) + 1
        inst_idx = class_instance_counters[it.foodCode]
        total_inst = total_class_counts[it.foodCode]

        # 1. Fill polygon segmentation mask if present
        if it.polygonNormalized and len(it.polygonNormalized) >= 3:
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in it.polygonNormalized], np.int32)
            cv2.fillPoly(mask_layer, [pts], color)
            has_mask = True

        # 2. Draw bounding box rectangle
        if it.boundingBox and len(it.boundingBox) == 4:
            x1, y1, x2, y2 = [int(v) for v in it.boundingBox]
            box_color = color if is_qualified else (120, 120, 120)
            thickness = 2 if is_qualified else 1
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

            # 3. Label text pill badge with multi-instance numbering (e.g. BOILED_EGG #1/2)
            conf_pct = it.confidence * 100.0
            if total_inst > 1:
                label = f"{it.foodCode} #{inst_idx}/{total_inst} {conf_pct:.1f}%"
            else:
                label = f"{it.foodCode} {conf_pct:.1f}%"
            font_scale = 0.52
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

            badge_y1 = max(0, y1 - th - 8)
            badge_y2 = y1
            badge_x2 = min(w, x1 + tw + 10)

            # Draw background badge rectangle
            cv2.rectangle(annotated, (x1, badge_y1), (badge_x2, badge_y2), box_color, -1)
            text_color = (0, 0, 0) if is_qualified else (255, 255, 255)
            cv2.putText(
                annotated, label,
                (x1 + 4, badge_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA
            )

    # Blend semi-transparent segmentation masks
    if has_mask:
        cv2.addWeighted(mask_layer, 0.35, annotated, 0.65, 0, annotated)

    return annotated


def save_prediction_debug_captures(annotated_img, timestamp_str: str) -> List[str]:
    """Encodes and saves annotated prediction image when ENABLE_VISION_DEBUG_CAPTURE is enabled."""
    if not ENABLE_VISION_DEBUG_CAPTURE:
        return []
    import cv2
    saved_paths = []
    for d in get_debug_capture_dirs():
        p_ts = os.path.join(d, f"pred_{timestamp_str}.jpg")
        p_last = os.path.join(d, "last_unity_prediction.jpg")
        for p in [p_ts, p_last]:
            try:
                cv2.imwrite(p, annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                saved_paths.append(p)
            except Exception as e:
                logger.debug(f"Failed to write prediction image to {p}: {e}")
        _prune_old_captures(d, "pred_")
    return saved_paths


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    model_loaded = engine.model is not None
    return {
        "status": "HEALTHY",
        "service": "nutrilens-ai-segmentation",
        "modelLoaded": model_loaded,
        "architecture": getattr(engine, "architecture_tag", "YOLO8"),
        "nmsFree": getattr(engine, "is_nms_free", False),
        "weights": engine.weights_path,
        "volumetricEngine": volumetric_estimator.get_status(),
        "hybridVisionFallback": vision_fallback.get_status(),
        "chatbot": chatbot_engine.get_llm_status(),
        "debugCaptureDirs": get_debug_capture_dirs()
    }


@app.get("/api/v1/vision/last-capture", status_code=status.HTTP_200_OK)
async def get_last_capture():
    _require_debug_endpoints_enabled()
    for d in get_debug_capture_dirs():
        last_file = os.path.join(d, "last_unity_capture.jpg")
        if os.path.exists(last_file):
            return FileResponse(last_file, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="No capture received yet from Unity client")


@app.get("/api/v1/vision/last-prediction", status_code=status.HTTP_200_OK)
async def get_last_prediction():
    _require_debug_endpoints_enabled()
    for d in get_debug_capture_dirs():
        last_file = os.path.join(d, "last_unity_prediction.jpg")
        if os.path.exists(last_file):
            return FileResponse(last_file, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="No prediction image generated yet")


@app.get("/api/v1/vision/diagnose-last", status_code=status.HTTP_200_OK)
async def get_last_diagnostic():
    _require_debug_endpoints_enabled()
    if not last_diagnostic_cache:
        raise HTTPException(status_code=404, detail="No capture diagnostic available yet")
    return last_diagnostic_cache


@app.post("/api/v1/vision/segment", response_model=SegmentationResponse, status_code=status.HTTP_200_OK)
async def segment_food(
    image: UploadFile = File(...),
    depth_map: Optional[UploadFile] = File(None, description="Optional 16-bit millimeter PNG depth map from ARKit LiDAR / ARCore Depth"),
    ar_metadata: Optional[str] = Form(None, description="Optional JSON ArCaptureMetadata (intrinsics, tablePlane, mode, cropRect)"),
    user_allergies: Optional[str] = Form(None, description="Optional user declared allergies CSV (e.g. SEAFOOD:SEVERE,PEANUT) for allergen-aware visual verification"),
    min_conf: Optional[float] = Query(None, description="Optional minimum confidence threshold override (e.g. 0.40)"),
    include_all: bool = Query(False, description="If true, returns all detected candidates in items list"),
    allow_gemini_fallback: bool = Query(True, description="Allow hybrid Gemini Vision fallback when YOLO detects 0 items or low confidence"),
    force_gemini: bool = Query(False, description="Force Gemini Vision analysis directly (Deep AI Scan button)"),
    x_user_username: Optional[str] = Header(None, alias="X-User-Username")
):
    start_time = time.time()
    filename = image.filename or "unknown"
    content_type = image.content_type or "unknown"
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

    logger.info(
        f"📸 Incoming POST /api/v1/vision/segment | File: {filename} ({content_type}) | "
        f"ARMeta: {'yes' if ar_metadata else 'no'} | DepthMap: {'yes' if depth_map else 'no'}"
    )

    # Validate MIME type
    if image.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        logger.warning(f"❌ Rejected request: Unsupported image format '{image.content_type}'")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format: {image.content_type}. Only JPEG, PNG, and WebP are allowed."
        )

    parsed_ar_meta: Optional[ArCaptureMetadata] = None
    if ar_metadata and ar_metadata.strip():
        try:
            parsed_ar_meta = ArCaptureMetadata.model_validate_json(ar_metadata.strip())
        except Exception as meta_ex:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid ar_metadata JSON payload: {meta_ex}"
            )

    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        logger.warning(f"❌ Rejected request: Uploaded image exceeds limit ({MAX_UPLOAD_BYTES} bytes)")
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"
        )
    if len(content) == 0:
        logger.warning("❌ Rejected request: Uploaded image payload is empty")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image payload is empty"
        )

    depth_bytes: Optional[bytes] = None
    if depth_map is not None:
        raw_depth = await depth_map.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_depth) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded depth_map exceeds maximum allowed size"
            )
        if len(raw_depth) > 0:
            depth_bytes = raw_depth

    size_kb = len(content) / 1024.0

    # 1. SAVE RAW IMAGE IMMEDIATELY TO DEBUG_CAPTURES FOLDERS
    saved_raw = save_raw_debug_captures(content, timestamp_str)
    if saved_raw:
        logger.info(f"💾 Raw capture saved ({size_kb:.1f} KB): {os.path.basename(saved_raw[0])} -> {len(saved_raw)} locations")

    # 2. DECODE BGR IMAGE ONCE WHEN NEEDED (AR VOLUMETRIC ESTIMATION OR DEBUG DIAGNOSTICS)
    cv_img = None
    if ENABLE_VISION_DEBUG_CAPTURE or parsed_ar_meta is not None:
        try:
            import cv2
            import numpy as np

            nparr = np.frombuffer(content, np.uint8)
            cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if cv_img is not None and ENABLE_VISION_DEBUG_CAPTURE:
                img_h, img_w = cv_img.shape[:2]
                aspect_ratio = img_w / float(img_h)
                orientation_type = "Landscape" if aspect_ratio > 1.05 else ("Portrait" if aspect_ratio < 0.95 else "Square")

                gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                blur_status = "CRITICAL_BLUR" if laplacian_var < 35 else ("MILD_BLUR" if laplacian_var < 90 else "SHARP")

                mean_brightness = float(np.mean(gray))
                contrast_std = float(np.std(gray))
                lighting_status = "TOO_DARK" if mean_brightness < 50 else ("TOO_BRIGHT" if mean_brightness > 215 else "NORMAL")

                last_diagnostic_cache.update({
                    "timestamp": timestamp_str,
                    "resolution": f"{img_w}x{img_h}",
                    "aspectRatio": round(aspect_ratio, 2),
                    "orientation": orientation_type,
                    "blurScore": round(laplacian_var, 1),
                    "blurStatus": blur_status,
                    "brightness": round(mean_brightness, 1),
                    "lightingStatus": lighting_status,
                    "contrast": round(contrast_std, 1),
                })
        except Exception as diag_ex:
            logger.warning(f"Image decode / diagnostic error: {diag_ex}")

    # 3. PERFORM HYBRID RECOGNITION: FAST LOCAL YOLO26/YOLO8 CORE + GEMINI VISION FALLBACK
    default_conf_thresh = float(os.getenv("YOLO_CONF_THRESHOLD", "0.40"))
    effective_conf_thresh = min_conf if min_conf is not None else default_conf_thresh
    # Only scan below conf_threshold when diagnostic include_all=True (default min 0.20 instead of 0.01 noise)
    diagnostic_min_conf = float(os.getenv("YOLO_SCAN_MIN_CONF", "0.20"))
    effective_scan_conf = diagnostic_min_conf if include_all else effective_conf_thresh

    yolo_arch = getattr(engine, "architecture_tag", "YOLO8")
    recognition_engine = yolo_arch
    fallback_triggered = False
    fallback_reason: Optional[str] = None

    if force_gemini and vision_fallback.is_enabled():
        qualified_items, all_detected = [], []
    else:
        qualified_items, all_detected = await asyncio.to_thread(
            engine.segment_image_bytes,
            content,
            conf_threshold=effective_conf_thresh,
            scan_min_conf=effective_scan_conf,
            auto_orient=True,
            decoded_img=cv_img,
        )

    inference_ms = (time.time() - start_time) * 1000.0
    low_conf_items = [it for it in all_detected if it.confidence < effective_conf_thresh]

    if not force_gemini:
        if len(all_detected) == 0:
            logger.info(
                f"🔍 Scan Result ({size_kb:.1f} KB | {inference_ms:.1f}ms): "
                f"0 objects detected by {yolo_arch} model"
            )
        else:
            logger.info(
                f"🎯 Scan Result ({size_kb:.1f} KB | {inference_ms:.1f}ms): "
                f"Total {len(all_detected)} object(s) detected by {yolo_arch} "
                f"[{len(qualified_items)} qualified (>= {effective_conf_thresh * 100:.0f}%), "
                f"{len(low_conf_items)} low confidence (< {effective_conf_thresh * 100:.0f}%)]"
            )
            for idx, it in enumerate(all_detected, start=1):
                mask_pts = len(it.polygonNormalized) if it.polygonNormalized else 0
                status_tag = f"✅ [QUALIFIED >= {effective_conf_thresh * 100:.0f}%]" if it.confidence >= effective_conf_thresh else f"⚠️ [LOW_CONF  < {effective_conf_thresh * 100:.0f}%]"
                logger.info(
                    f"   [#{idx:02d}] {status_tag} FoodCode: {it.foodCode:<22} | "
                    f"Conf: {it.confidence * 100:5.1f}% | BBox: {it.boundingBox} | Mask: {mask_pts} pts"
                )

    # 3B. HYBRID GEMINI VISION FALLBACK (when 0 detections, uncertain confidence < 0.55, allergen verification, or user forced)
    should_fallback, trigger_reason = (
        vision_fallback.should_trigger_fallback(
            qualified_items,
            force_gemini=force_gemini,
            user_allergies=user_allergies,
        )
        if allow_gemini_fallback or force_gemini
        else (False, None)
    )
    if should_fallback:
        fallback_triggered = True
        fallback_reason = trigger_reason
        ai_vision_mode = "DEEP_AI_FORCED" if force_gemini else "AUTO_FALLBACK"
        user_label = (x_user_username or "anonymous").strip() or "anonymous"
        logger.info(
            "🤖 [AI-VISION][START] user=%s | mode=%s | trigger=%s | file=%s (%.1f KB)",
            user_label,
            ai_vision_mode,
            trigger_reason,
            filename,
            size_kb,
        )
        ai_vision_t0 = time.time()
        img_w = cv_img.shape[1] if cv_img is not None else None
        img_h = cv_img.shape[0] if cv_img is not None else None
        gemini_items, gemini_status = await vision_fallback.analyze_image(
            content,
            username=x_user_username,
            orig_w=img_w,
            orig_h=img_h,
            user_allergies=user_allergies,
        )
        ai_vision_ms = (time.time() - ai_vision_t0) * 1000.0
        if gemini_items:
            qualified_items = gemini_items
            all_detected = gemini_items
            recognition_engine = "GEMINI_VISION_FALLBACK"
            fallback_reason = f"{trigger_reason}:{gemini_status}"
        else:
            fallback_reason = f"{trigger_reason}:{gemini_status}"
        logger.info(
            "🤖 [AI-VISION][DONE] user=%s | mode=%s | trigger=%s | status=%s | engine=%s | elapsed=%.0fms | items=%d | dishes=%s",
            user_label,
            ai_vision_mode,
            trigger_reason,
            gemini_status,
            recognition_engine,
            ai_vision_ms,
            len(gemini_items),
            vision_fallback._format_items_for_log(gemini_items),
        )

    # 4. GENERATE AND SAVE ANNOTATED VISUAL PREDICTION OVERLAY
    if cv_img is not None and ENABLE_VISION_DEBUG_CAPTURE:
        try:
            annotated_img = draw_prediction_overlay(cv_img, all_detected, effective_conf_thresh)
            saved_pred = save_prediction_debug_captures(annotated_img, timestamp_str)
            if saved_pred:
                logger.info(f"🎨 Visual prediction overlay saved: pred_{timestamp_str}.jpg -> {len(saved_pred)} locations")
        except Exception as draw_ex:
            logger.warning(f"Could not generate prediction overlay image: {draw_ex}")

    output_items = all_detected if include_all else qualified_items

    # 5. 3-TIER AR VOLUMETRIC ESTIMATION (LiDAR / ARCore Depth -> Depth Anything V2 -> AR Plane Geometric)
    ar_summary = None
    if output_items and parsed_ar_meta is not None:
        output_items, ar_summary = await asyncio.to_thread(
            volumetric_estimator.estimate_items,
            output_items,
            cv_img,
            parsed_ar_meta,
            depth_bytes,
        )
        logger.info(
            "📐 AR Volumetric Summary: tier=%s | plane=%.2fm | hwDepth=%s | depthAnything=%s",
            ar_summary.get("tier"),
            ar_summary.get("planeDistanceMeters", 0.0),
            ar_summary.get("hardwareDepthUsed"),
            ar_summary.get("depthAnythingUsed"),
        )
        if include_all:
            all_detected = output_items

    # Compute instance summary counts (e.g. {"BOILED_EGG": 2})
    item_counts = {}
    for it in output_items:
        item_counts[it.foodCode] = item_counts.get(it.foodCode, 0) + 1

    if item_counts:
        logger.info(f"📊 Instance Summary Counts ({recognition_engine}): {item_counts}")

    return SegmentationResponse(
        status="SUCCESS",
        totalComponentsDetected=len(output_items),
        itemCounts=item_counts,
        items=output_items,
        allDetected=all_detected if include_all else None,
        arMeasurementSummary=ar_summary,
        recognitionEngine=recognition_engine,
        fallbackTriggered=fallback_triggered,
        fallbackReason=fallback_reason,
    )


@app.post(
    "/api/v1/recommendations/rag-suggest",
    response_model=RAGRecommendationResponse,
    status_code=status.HTTP_200_OK,
    summary="AI RAG Meal Recommendation Engine"
)
async def suggest_meal_rag(request: RAGRecommendationRequest):
    result = await asyncio.to_thread(recommender.recommend_next_meal, request)
    top_dish = result.recommendedDishes[0].displayName if result.recommendedDishes else "None"
    advice_one_line = " ".join((result.aiReasoningSummary or "").split())
    logger.info(
        "[RAG-RECOMMENDER][%s][%s] Món: %s | Lời khuyên: %s",
        result.modelSource,
        result.recommendationType,
        top_dish,
        advice_one_line,
    )
    return result


# ==============================================================================
# RAG Chatbot Endpoints
# ==============================================================================

@app.post(
    "/api/v1/chatbot/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Personalized Clinical Nutrition RAG Chatbot"
)
async def chat_with_bot(
    request: ChatRequest,
    x_user_username: Optional[str] = Header(None, alias="X-User-Username"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role")
):
    username = _require_authenticated_user(x_user_username)
    try:
        return await chatbot_engine.chat(
            query=request.message,
            username=username,
            conversation_id=request.conversationId,
            user_role=x_user_role,
            response_format=request.responseFormat or "markdown"
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))


@app.post(
    "/api/v1/chatbot/chat/stream",
    summary="Personalized Clinical Nutrition RAG Chatbot (SSE Streaming)"
)
async def chat_with_bot_stream(
    request: ChatRequest,
    x_user_username: Optional[str] = Header(None, alias="X-User-Username"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role")
):
    username = _require_authenticated_user(x_user_username)
    try:
        if request.conversationId:
            await asyncio.to_thread(
                chatbot_engine.assert_conversation_access,
                request.conversationId,
                username,
                x_user_role
            )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    return StreamingResponse(
        chatbot_engine.chat_stream(
            query=request.message,
            username=username,
            conversation_id=request.conversationId,
            user_role=x_user_role,
            response_format=request.responseFormat or "markdown"
        ),
        media_type="text/event-stream"
    )


@app.get(
    "/api/v1/chatbot/history",
    response_model=ChatHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get multi-turn conversation memory history"
)
async def get_chat_history(
    conversationId: str = Query(..., description="Conversation UUID"),
    limit: int = Query(30, ge=1, le=60, description="Maximum recent messages to return"),
    x_user_username: Optional[str] = Header(None, alias="X-User-Username"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role")
):
    username = _require_authenticated_user(x_user_username)
    try:
        meta = await asyncio.to_thread(
            chatbot_engine.get_conversation_metadata,
            conversationId,
            username,
            x_user_role,
            limit
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    items = [
        ChatHistoryItem(
            role=h["role"],
            content=h["content"],
            timestamp=h["timestamp"]
        )
        for h in meta["messages"]
    ]
    return ChatHistoryResponse(
        conversationId=conversationId,
        username=username,
        totalMessages=meta["totalMessages"],
        hasSummary=meta["hasSummary"],
        summary=meta["summary"],
        messages=items
    )


@app.delete(
    "/api/v1/chatbot/history",
    status_code=status.HTTP_200_OK,
    summary="Clear conversation memory history"
)
async def clear_chat_history(
    conversationId: str = Query(..., description="Conversation UUID"),
    x_user_username: Optional[str] = Header(None, alias="X-User-Username"),
    x_user_role: Optional[str] = Header(None, alias="X-User-Role")
):
    username = _require_authenticated_user(x_user_username)
    try:
        await asyncio.to_thread(
            chatbot_engine.clear_conversation_history,
            conversationId,
            username,
            x_user_role
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    return {"status": "SUCCESS", "message": f"Cleared memory for conversation {conversationId}"}

