# ai-service/app/vision_fallback.py
"""
Gemini Vision API Fallback Engine for AR-NutriLens Hybrid Architecture.

Invoked ONLY when the fast local YOLO26/YOLOv8 segmentation core returns:
  - 0 qualified food detections, OR
  - Uncertain max confidence (< HYBRID_FALLBACK_MIN_CONF, default 0.55), OR
  - Explicit user request ("Phân tích sâu bằng AI" / force_gemini=true).

Key safeguards:
1. Strict Structured JSON response schema (`responseMimeType: application/json`).
2. Catalog-first matching against the live canonical NutriLens food catalog so known
   Vietnamese dishes use authoritative DB macros instead of LLM estimates.
3. Physical anti-hallucination clamping on kcal, macros, density, and weight for
   external (`CUSTOM_*`) dishes + Anti-XSS sanitization on dish display names.
4. Inscribed elliptical polygon generation from Gemini's `box2d` ([ymin, xmin, ymax, xmax]
   in 0..1000) so AR LiDAR / Depth Anything V2 / AR Plane still measures real 3D volume!
5. Redis-backed per-user daily quota (default 20 scans/day) & image SHA-256 response cache
   with automatic bounded in-memory fallback when Redis is unreachable.
"""
import base64
import hashlib
import json
import logging
import math
import os
import re
import time
import unicodedata
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.chatbot.knowledge_corpus import CANONICAL_FOODS_DATA
from app.schemas import InlineNutritionEstimate, SegmentedFoodItem

try:
    import redis as redis_lib
except ImportError:
    redis_lib = None

logger = logging.getLogger("nutrilens-ai")

VN_TZ = timezone(timedelta(hours=7))

DEFAULT_VISION_MODELS: List[str] = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
]

ALLOWED_ALLERGENS = frozenset({
    "SEAFOOD",
    "CRUSTACEAN",
    "FISH",
    "MOLLUSK",
    "PEANUT",
    "EGG",
    "DAIRY",
    "SOY",
    "GLUTEN",
    "SESAME",
    "TREE_NUT",
})
ALLOWED_CONDITIONS = frozenset({"DIABETES", "GOUT", "HYPERTENSION", "DYSLIPIDEMIA", "GASTRITIS"})
ALLOWED_PRESENCE_TYPES = frozenset({"CONTAINS", "HIDDEN_SAUCE", "MAY_CONTAIN"})
ALLOWED_CATEGORIES = frozenset({"Breakfast", "Lunch", "Dinner", "Snack"})
ALLOWED_FOOD_TYPES = frozenset({"COMPOSITE_DISH", "ATOMIC_INGREDIENT"})

SEAFOOD_SUBTYPES = frozenset({"CRUSTACEAN", "FISH", "MOLLUSK"})

# Dishes with optional/visible toppings or sauces where visual allergen inspection adds high safety value
MAY_CONTAIN_VERIFY_MAP: Dict[str, frozenset] = {
    "GOI_CUON": frozenset({"PEANUT", "SEAFOOD", "CRUSTACEAN"}),
    "BUN_THIT_NUONG": frozenset({"PEANUT", "SEAFOOD", "FISH"}),
    "BANH_TRANG_TRON": frozenset({"PEANUT", "EGG", "SEAFOOD", "CRUSTACEAN"}),
    "BO_LA_LOT": frozenset({"PEANUT"}),
    "MI_QUANG": frozenset({"PEANUT", "EGG", "SESAME", "SEAFOOD", "CRUSTACEAN"}),
    "BANH_MI": frozenset({"EGG", "DAIRY", "GLUTEN"}),
    "COM_TAM": frozenset({"EGG", "SEAFOOD", "FISH"}),
    "HU_TIEU": frozenset({"EGG", "SEAFOOD", "CRUSTACEAN"}),
    "THIT_KHO": frozenset({"EGG", "SEAFOOD", "FISH"}),
    "CHA_GIO": frozenset({"EGG", "SEAFOOD", "CRUSTACEAN"}),
}


def parse_user_allergy_codes(raw_allergies: Optional[str]) -> List[str]:
    """Parses CSV like 'SEAFOOD:SEVERE,PEANUT:MILD' into normalized expanded allergen codes."""
    if not raw_allergies or not isinstance(raw_allergies, str):
        return []
    codes: List[str] = []
    seen = set()
    for token in raw_allergies.split(","):
        base = token.split(":", 1)[0].strip().upper()
        if not base or base == "NONE" or base not in ALLOWED_ALLERGENS:
            continue
        if base not in seen:
            seen.add(base)
            codes.append(base)
        if base == "SEAFOOD":
            for sub in ("CRUSTACEAN", "FISH", "MOLLUSK"):
                if sub not in seen:
                    seen.add(sub)
                    codes.append(sub)
        elif base in SEAFOOD_SUBTYPES and "SEAFOOD" not in seen:
            seen.add("SEAFOOD")
            codes.append("SEAFOOD")
    return codes

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_display_name(raw: Optional[str], fallback: str = "Món Ăn AI") -> str:
    if not raw or not isinstance(raw, str):
        return fallback
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = _CTRL_CHAR_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return fallback
    return cleaned[:120]


def make_custom_food_code(display_name: str, raw_code: Optional[str] = None) -> str:
    candidate = raw_code or display_name or "EXTERNAL_DISH"
    normalized = unicodedata.normalize("NFKD", str(candidate))
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii").upper()
    ascii_only = ascii_only.replace("Đ", "D")
    slug = re.sub(r"[^A-Z0-9]+", "_", ascii_only).strip("_")
    if slug.startswith("CUSTOM_"):
        slug = slug[len("CUSTOM_"):]
    if not slug:
        slug = "EXTERNAL_DISH"
    return f"CUSTOM_{slug[:40]}"


def box2d_to_polygon_and_bbox(
    box2d: Optional[List[Any]],
    img_w: int,
    img_h: int,
    num_vertices: int = 24,
) -> Tuple[List[List[float]], List[float]]:
    """
    Converts Gemini Vision normalized `box2d` ([ymin, xmin, ymax, xmax] in 0..1000)
    into an inscribed elliptical normalized polygon [x, y] in 0..1 and pixel bbox.
    Elliptical contours closely approximate plates/bowls/dishes for 3D AR volumetric integration.
    """
    ymin, xmin, ymax, xmax = 200.0, 200.0, 800.0, 800.0
    if isinstance(box2d, (list, tuple)) and len(box2d) == 4:
        try:
            vals = [float(v) for v in box2d]
            if all(math.isfinite(v) for v in vals):
                y1, x1, y2, x2 = vals
                # Handle both 0..1000 Gemini convention and accidental 0..1 normalized output
                if max(abs(y1), abs(x1), abs(y2), abs(x2)) <= 1.5:
                    y1, x1, y2, x2 = y1 * 1000.0, x1 * 1000.0, y2 * 1000.0, x2 * 1000.0
                ymin = max(0.0, min(980.0, min(y1, y2)))
                ymax = max(ymin + 20.0, min(1000.0, max(y1, y2)))
                xmin = max(0.0, min(980.0, min(x1, x2)))
                xmax = max(xmin + 20.0, min(1000.0, max(x1, x2)))
        except (TypeError, ValueError):
            pass

    nx1, ny1, nx2, ny2 = xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0
    cx = (nx1 + nx2) / 2.0
    cy = (ny1 + ny2) / 2.0
    rx = max(0.02, (nx2 - nx1) / 2.0)
    ry = max(0.02, (ny2 - ny1) / 2.0)

    polygon: List[List[float]] = []
    for i in range(num_vertices):
        angle = 2.0 * math.pi * i / num_vertices
        px = max(0.0, min(1.0, cx + rx * math.cos(angle)))
        py = max(0.0, min(1.0, cy + ry * math.sin(angle)))
        polygon.append([round(px, 3), round(py, 3)])

    safe_w = max(1, int(img_w or 640))
    safe_h = max(1, int(img_h or 640))
    bbox = [
        round(nx1 * safe_w, 2),
        round(ny1 * safe_h, 2),
        round(nx2 * safe_w, 2),
        round(ny2 * safe_h, 2),
    ]
    return polygon, bbox


def clamp_inline_nutrition(raw: Dict[str, Any]) -> InlineNutritionEstimate:
    """Clamps LLM-estimated nutritional values to physically plausible bounds."""
    def _num(key: str, default: float) -> float:
        try:
            v = float(raw.get(key, default))
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    density = max(0.25, min(1.40, _num("densityGramsPerCm3", 0.95)))
    kcal = max(0.0, min(900.0, _num("kcalPer100g", 160.0)))
    protein = max(0.0, min(100.0, _num("proteinPer100g", 8.0)))
    carb = max(0.0, min(100.0, _num("carbPer100g", 18.0)))
    fat = max(0.0, min(100.0, _num("fatPer100g", 5.0)))

    macro_sum = protein + carb + fat
    if macro_sum > 100.0:
        scale = 100.0 / macro_sum
        protein *= scale
        carb *= scale
        fat *= scale

    # Ensure kcal isn't wildly inconsistent with macros (Atwater minimum floor check)
    atwater_kcal = protein * 4.0 + carb * 4.0 + fat * 9.0
    if kcal == 0.0 and atwater_kcal > 0.0:
        kcal = min(900.0, atwater_kcal)

    est_weight = max(15.0, min(2500.0, _num("estimatedWeightGrams", 220.0)))

    return InlineNutritionEstimate(
        densityGramsPerCm3=round(density, 3),
        kcalPer100g=round(kcal, 1),
        proteinPer100g=round(protein, 2),
        carbPer100g=round(carb, 2),
        fatPer100g=round(fat, 2),
        estimatedWeightGrams=round(est_weight, 1),
    )


class GeminiVisionFallbackEngine:
    """
    Production-grade Gemini Vision fallback with:
      - Redis quota enforcement (default 20/user/day)
      - Image SHA-256 cache (TTL 600s)
      - Multi-model failover & circuit breaker
      - Strict JSON schema & catalog-first resolution
    """

    def __init__(self) -> None:
        self.enabled = os.getenv("HYBRID_FALLBACK_ENABLED", "true").lower() == "true"
        self.min_yolo_conf = float(os.getenv("HYBRID_FALLBACK_MIN_CONF", "0.55"))
        self.daily_limit = int(os.getenv("GEMINI_VISION_DAILY_LIMIT", "20"))
        self.cache_ttl = int(os.getenv("GEMINI_VISION_CACHE_TTL_SECONDS", "600"))
        self.per_model_timeout = float(os.getenv("GEMINI_VISION_TIMEOUT_SECONDS", "15.0"))
        self.redis_url = os.getenv("REDIS_URL", "").strip()

        raw_models = os.getenv("GEMINI_VISION_MODELS", "").strip()
        if raw_models:
            self.models = [m.strip() for m in raw_models.split(",") if m.strip()]
        else:
            self.models = list(DEFAULT_VISION_MODELS)

        self._model_cooldown_until: Dict[str, float] = {}
        self._mem_cache: "OrderedDict[str, Tuple[float, List[Dict[str, Any]]]]" = OrderedDict()
        self._mem_quota: Dict[str, int] = {}
        self._redis = None
        self._init_redis()

    def _init_redis(self) -> None:
        if not self.redis_url or redis_lib is None:
            return
        try:
            self._redis = redis_lib.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
        except Exception as exc:
            logger.warning("GeminiVisionFallback Redis init failed (using in-memory fallback): %s", exc)
            self._redis = None

    @property
    def api_key(self) -> str:
        return os.getenv("GEMINI_API_KEY", "").strip()

    def is_enabled(self) -> bool:
        return bool(self.enabled and self.api_key)

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "apiKeyConfigured": bool(self.api_key),
            "ready": self.is_enabled(),
            "minYoloConfTrigger": self.min_yolo_conf,
            "dailyQuotaPerUser": self.daily_limit,
            "models": self.models,
        }

    def should_trigger_fallback(
        self,
        qualified_items: List[SegmentedFoodItem],
        force_gemini: bool = False,
        user_allergies: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        if not self.is_enabled():
            return False, None
        if force_gemini:
            return True, "USER_FORCED"
        if not qualified_items:
            return True, "ZERO_DETECTIONS"
        max_conf = max((it.confidence for it in qualified_items), default=0.0)
        if max_conf < self.min_yolo_conf:
            return True, f"LOW_CONFIDENCE_{max_conf:.2f}"

        # Tier 4: Allergen-aware visual verification for dishes with optional/removable toppings
        allergy_codes = set(parse_user_allergy_codes(user_allergies))
        if allergy_codes:
            for item in qualified_items:
                code_up = (item.foodCode or "").strip().upper()
                suspect_allergens = MAY_CONTAIN_VERIFY_MAP.get(code_up)
                if suspect_allergens and (suspect_allergens & allergy_codes) and item.confidence < 0.85:
                    return True, f"ALLERGEN_VERIFICATION_{code_up}"

        return False, None

    def _today_vn(self) -> str:
        return datetime.now(VN_TZ).strftime("%Y-%m-%d")

    def _check_and_consume_quota(self, username: Optional[str]) -> Tuple[bool, int]:
        if self.daily_limit <= 0:
            return True, 0
        user_key = (username or "anonymous").strip().lower()[:64]
        day_str = self._today_vn()
        redis_key = f"nutrilens:vision_fallback:quota:{user_key}:{day_str}"

        if self._redis is not None:
            try:
                count = int(self._redis.incr(redis_key))
                if count == 1:
                    self._redis.expire(redis_key, 86400)
                return count <= self.daily_limit, count
            except Exception as exc:
                logger.debug("Redis quota check failed, falling back to memory: %s", exc)

        mem_key = f"{user_key}:{day_str}"
        if len(self._mem_quota) > 1000:
            self._mem_quota.clear()
        current = self._mem_quota.get(mem_key, 0) + 1
        self._mem_quota[mem_key] = current
        return current <= self.daily_limit, current

    def _get_cached(self, img_hash: str) -> Optional[List[SegmentedFoodItem]]:
        cache_key = f"nutrilens:vision_fallback:cache:{img_hash}"
        if self._redis is not None:
            try:
                raw = self._redis.get(cache_key)
                if raw:
                    parsed = json.loads(raw)
                    return [SegmentedFoodItem.model_validate(item) for item in parsed]
            except Exception:
                pass

        entry = self._mem_cache.get(img_hash)
        if entry is not None:
            expires_at, payload = entry
            if time.time() < expires_at:
                self._mem_cache.move_to_end(img_hash)
                return [SegmentedFoodItem.model_validate(item) for item in payload]
            self._mem_cache.pop(img_hash, None)
        return None

    def _set_cached(self, img_hash: str, items: List[SegmentedFoodItem]) -> None:
        if not items or self.cache_ttl <= 0:
            return
        serialized = [it.model_dump() for it in items]
        cache_key = f"nutrilens:vision_fallback:cache:{img_hash}"
        if self._redis is not None:
            try:
                self._redis.setex(cache_key, self.cache_ttl, json.dumps(serialized, ensure_ascii=False))
                return
            except Exception:
                pass

        self._mem_cache[img_hash] = (time.time() + self.cache_ttl, serialized)
        self._mem_cache.move_to_end(img_hash)
        while len(self._mem_cache) > 128:
            self._mem_cache.popitem(last=False)

    @staticmethod
    def _prepare_jpeg_for_gemini(image_bytes: bytes, max_side: int = 1024) -> Tuple[bytes, int, int]:
        """Downscales large photos to <=1024px JPEG for fast, low-cost Gemini Vision inference."""
        try:
            import cv2
            import numpy as np

            arr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return image_bytes, 640, 640

            orig_h, orig_w = img.shape[:2]
            largest = max(orig_h, orig_w)
            if largest > max_side:
                scale = max_side / float(largest)
                resized = cv2.resize(
                    img,
                    (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                resized = img

            ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                return encoded.tobytes(), orig_w, orig_h
            return image_bytes, orig_w, orig_h
        except Exception:
            return image_bytes, 640, 640

    @staticmethod
    def _build_prompt_and_schema(user_allergies: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        catalog_lines = [
            f"- {code}: {info.get('displayName', code)}"
            for code, info in CANONICAL_FOODS_DATA.items()
        ]
        catalog_block = "\n".join(catalog_lines)

        user_allergy_codes = parse_user_allergy_codes(user_allergies)
        allergy_focus_block = ""
        if user_allergy_codes:
            allergy_focus_block = (
                f"\nCẢNH BÁO AN TOÀN ĐẶC BIỆT: Người dùng khai báo dị ứng với [{', '.join(user_allergy_codes)}].\n"
                "Hãy quan sát kỹ trực quan trên ảnh xem có thấy topping/thành phần liên quan (đậu phộng rắc, tôm, cua, trứng, sốt bơ, mè, mì lúa mì, nước mắm/mắm tôm...) không, "
                "và ghi nhận rõ ngắn gọn bằng tiếng Việt vào `visualAllergenNotes` cùng trạng thái `allergenPresence` (`CONTAINS` | `HIDDEN_SAUCE` | `MAY_CONTAIN`).\n"
            )

        prompt = (
            "Bạn là chuyên gia thị giác máy tính & dinh dưỡng lâm sàng của hệ thống AR-NutriLens.\n"
            "Hãy phân tích ảnh bữa ăn và liệt kê TỐI ĐA 5 món ăn / thành phần thực phẩm chính nhìn thấy rõ trong ảnh.\n\n"
            "DANH MỤC MÓN CHUẨN TRONG CƠ SỞ DỮ LIỆU (BẮT BUỘC ƯU TIÊN KHỚP NẾU ĐÚNG MÓN):\n"
            f"{catalog_block}\n"
            f"{allergy_focus_block}\n"
            "QUY TẮC:\n"
            "1. Nếu món ăn trong ảnh trùng với một món trong danh mục chuẩn ở trên, điền đúng mã vào `matchedCatalogCode` và đặt `isExternalDish = false`.\n"
            "2. Nếu món ăn KHÔNG có trong danh mục chuẩn (VD: Trà sữa trân châu, Sushi, Mì cay Hàn Quốc, Gà rán, Bánh tráng nướng...), đặt `matchedCatalogCode = null`, `isExternalDish = true`, đặt `displayNameVi` tiếng Việt tự nhiên và ước lượng trung thực dinh dưỡng trên 100g + mật độ (g/cm3) + khối lượng khẩu phần hiện thấy (gram).\n"
            "3. Với mỗi món, trả về tọa độ khung bao `box2d` dạng [ymin, xmin, ymax, xmax] theo thang 0..1000.\n"
            "4. Điền `allergenTags` chỉ dùng các mã trong: [SEAFOOD, CRUSTACEAN, FISH, MOLLUSK, PEANUT, EGG, DAIRY, SOY, GLUTEN, SESAME, TREE_NUT] nếu món có chứa hoặc nguy cơ chứa dị nguyên đó.\n"
            "5. Điền `conditionRisks` chỉ dùng các mã trong: [DIABETES, GOUT, HYPERTENSION, DYSLIPIDEMIA, GASTRITIS] nếu món cần lưu ý với bệnh lý đó.\n"
            "6. Điền `visualAllergenNotes` (1 câu ngắn tiếng Việt) nếu quan sát thấy rõ dị nguyên hoặc gia vị/topping nghi ngờ trên đĩa.\n"
            "7. Nếu ảnh hoàn toàn không có thức ăn/đồ uống có năng lượng, trả mảng `items` rỗng []."
        )

        response_schema = {
            "type": "OBJECT",
            "properties": {
                "items": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "matchedCatalogCode": {"type": "STRING", "nullable": True},
                            "isExternalDish": {"type": "BOOLEAN"},
                            "displayNameVi": {"type": "STRING"},
                            "category": {"type": "STRING"},
                            "foodType": {"type": "STRING"},
                            "confidence": {"type": "NUMBER"},
                            "estimatedWeightGrams": {"type": "NUMBER"},
                            "densityGramsPerCm3": {"type": "NUMBER"},
                            "kcalPer100g": {"type": "NUMBER"},
                            "proteinPer100g": {"type": "NUMBER"},
                            "carbPer100g": {"type": "NUMBER"},
                            "fatPer100g": {"type": "NUMBER"},
                            "box2d": {
                                "type": "ARRAY",
                                "items": {"type": "NUMBER"},
                            },
                            "allergenTags": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                            },
                            "conditionRisks": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                            },
                            "visualAllergenNotes": {
                                "type": "STRING",
                                "nullable": True,
                            },
                        },
                        "required": ["displayNameVi", "isExternalDish", "confidence"],
                    },
                }
            },
            "required": ["items"],
        }
        return prompt, response_schema

    def _parse_gemini_items(
        self,
        raw_payload: Dict[str, Any],
        orig_w: int,
        orig_h: int,
    ) -> List[SegmentedFoodItem]:
        raw_items = raw_payload.get("items")
        if not isinstance(raw_items, list):
            return []

        parsed: List[SegmentedFoodItem] = []
        for raw in raw_items[:5]:
            if not isinstance(raw, dict):
                continue

            matched_raw = raw.get("matchedCatalogCode")
            matched_code = str(matched_raw).strip().upper() if matched_raw else ""
            is_catalog_match = matched_code in CANONICAL_FOODS_DATA

            try:
                conf = float(raw.get("confidence", 0.85))
                conf = round(max(0.10, min(0.99, conf)), 3)
            except (TypeError, ValueError):
                conf = 0.85

            polygon, bbox = box2d_to_polygon_and_bbox(raw.get("box2d"), orig_w, orig_h)

            allergens = [
                str(t).strip().upper()
                for t in (raw.get("allergenTags") or [])
                if str(t).strip().upper() in ALLOWED_ALLERGENS
            ]
            conditions = [
                str(t).strip().upper()
                for t in (raw.get("conditionRisks") or [])
                if str(t).strip().upper() in ALLOWED_CONDITIONS
            ]
            raw_notes = raw.get("visualAllergenNotes")
            visual_notes = (
                sanitize_display_name(raw_notes, "")[:260]
                if isinstance(raw_notes, str) and raw_notes.strip()
                else None
            )
            raw_presence = raw.get("allergenPresence")
            presence_map = None
            if isinstance(raw_presence, dict):
                cleaned_p = {
                    str(k).strip().upper(): str(v).strip().upper()
                    for k, v in raw_presence.items()
                    if str(k).strip().upper() in ALLOWED_ALLERGENS
                    and str(v).strip().upper() in ALLOWED_PRESENCE_TYPES
                }
                if cleaned_p:
                    presence_map = cleaned_p

            if is_catalog_match:
                cat_info = CANONICAL_FOODS_DATA[matched_code]
                parsed.append(
                    SegmentedFoodItem(
                        foodCode=matched_code,
                        confidence=conf,
                        polygonNormalized=polygon,
                        boundingBox=bbox,
                        recognitionSource="GEMINI_CATALOG",
                        displayName=cat_info.get("displayName", matched_code),
                        category=cat_info.get("category"),
                        foodType=cat_info.get("foodType", "COMPOSITE_DISH"),
                        isExternalDish=False,
                        inlineNutrition=None,
                        allergenTags=allergens,
                        conditionRisks=conditions,
                        allergenPresence=presence_map,
                        visualAllergenNotes=visual_notes,
                    )
                )
            else:
                display_name = sanitize_display_name(raw.get("displayNameVi"), "Món Ăn AI")
                food_code = make_custom_food_code(display_name, matched_code or None)
                category = raw.get("category") if raw.get("category") in ALLOWED_CATEGORIES else "Lunch"
                food_type = raw.get("foodType") if raw.get("foodType") in ALLOWED_FOOD_TYPES else "COMPOSITE_DISH"
                inline_nutri = clamp_inline_nutrition(raw)
                est_vol = round(
                    max(15.0, min(3500.0, (inline_nutri.estimatedWeightGrams or 200.0) / inline_nutri.densityGramsPerCm3)),
                    1,
                )

                parsed.append(
                    SegmentedFoodItem(
                        foodCode=food_code,
                        confidence=conf,
                        polygonNormalized=polygon,
                        boundingBox=bbox,
                        estimatedVolumeCm3=est_vol,
                        estimationSource="AI_VISION_ESTIMATE",
                        recognitionSource="GEMINI_EXTERNAL",
                        displayName=display_name,
                        category=category,
                        foodType=food_type,
                        isExternalDish=True,
                        inlineNutrition=inline_nutri,
                        allergenTags=allergens,
                        conditionRisks=conditions,
                        allergenPresence=presence_map,
                        visualAllergenNotes=visual_notes,
                    )
                )

        return parsed

    async def _call_gemini_rest(
        self,
        model: str,
        jpeg_bytes: bytes,
        prompt: str,
        response_schema: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": b64_img,
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.15,
                "maxOutputTokens": 1200,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }

        async with httpx.AsyncClient(timeout=self.per_model_timeout) as client:
            resp = await client.post(
                url,
                headers={
                    "x-goog-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json=body,
            )

        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            text_blob = "".join(
                str(p.get("text", ""))
                for p in parts
                if isinstance(p, dict) and not p.get("thought") and p.get("text")
            ).strip()
            if not text_blob:
                return None
            # Strip accidental markdown code fences if a model ignores MIME hint
            if text_blob.startswith("```"):
                text_blob = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_blob, flags=re.IGNORECASE | re.DOTALL)
            return json.loads(text_blob)

        if resp.status_code in (400, 404):
            self._model_cooldown_until[model] = time.time() + 600.0
        else:
            self._model_cooldown_until[model] = time.time() + 60.0
        logger.warning(
            "🤖 [AI-VISION][MODEL-ERR] model=%s | http=%s | body=%s",
            model,
            resp.status_code,
            resp.text[:160].replace("\n", " "),
        )
        return None

    @staticmethod
    def _format_items_for_log(items: List[SegmentedFoodItem]) -> str:
        if not items:
            return "[]"
        parts = []
        for it in items:
            tag = "EXT" if it.isExternalDish else "DB"
            label = it.displayName or it.foodCode
            if it.isExternalDish and it.inlineNutrition:
                w = it.inlineNutrition.estimatedWeightGrams or 0
                kcal = round((it.inlineNutrition.kcalPer100g or 0) * w / 100.0)
                parts.append(f"{label} ({it.foodCode}|{tag}|{it.confidence*100:.0f}%|~{w:.0f}g/{kcal}kcal)")
            else:
                parts.append(f"{label} ({it.foodCode}|{tag}|{it.confidence*100:.0f}%)")
        return "[" + ", ".join(parts) + "]"

    async def analyze_image(
        self,
        image_bytes: bytes,
        username: Optional[str] = None,
        orig_w: Optional[int] = None,
        orig_h: Optional[int] = None,
        user_allergies: Optional[str] = None,
    ) -> Tuple[List[SegmentedFoodItem], str]:
        """
        Runs Gemini Vision fallback with cache + quota protection.
        Returns `(items, status_note)` where `status_note` is one of:
        `CACHE_HIT`, `GEMINI_OK`, `QUOTA_EXCEEDED`, `DISABLED`, `FAILED`.
        """
        user_label = (username or "anonymous").strip() or "anonymous"
        if not self.is_enabled():
            logger.warning("🤖 [AI-VISION][DISABLED] user=%s | Gemini Vision disabled or missing API key", user_label)
            return [], "DISABLED"

        jpeg_bytes, detected_w, detected_h = self._prepare_jpeg_for_gemini(image_bytes)
        width = orig_w or detected_w
        height = orig_h or detected_h

        allergy_sig = ",".join(sorted(parse_user_allergy_codes(user_allergies)))
        cache_input = jpeg_bytes + (f"|allergy:{allergy_sig}".encode("utf-8") if allergy_sig else b"")
        img_hash = hashlib.sha256(cache_input).hexdigest()[:24]
        cached = self._get_cached(img_hash)
        if cached is not None:
            logger.info(
                "⚡ [AI-VISION][CACHE-HIT] user=%s | hash=%s | items=%d | dishes=%s",
                user_label,
                img_hash,
                len(cached),
                self._format_items_for_log(cached),
            )
            return cached, "CACHE_HIT"

        allowed, used_today = self._check_and_consume_quota(username)
        if not allowed:
            logger.warning(
                "🚫 [AI-VISION][QUOTA-EXCEEDED] user=%s | quota=%d/%d",
                user_label,
                used_today,
                self.daily_limit,
            )
            return [], "QUOTA_EXCEEDED"

        prompt, schema = self._build_prompt_and_schema(user_allergies=user_allergies)
        now = time.time()
        tried_models: List[str] = []
        for model in self.models:
            if self._model_cooldown_until.get(model, 0.0) > now:
                continue
            tried_models.append(model)
            t0 = time.time()
            try:
                raw_json = await self._call_gemini_rest(model, jpeg_bytes, prompt, schema)
                if raw_json is not None:
                    elapsed_ms = (time.time() - t0) * 1000.0
                    items = self._parse_gemini_items(raw_json, width, height)
                    self._set_cached(img_hash, items)
                    logger.info(
                        "✨ [AI-VISION][OK] user=%s | model=%s | elapsed=%.0fms | quota=%d/%d | items=%d | dishes=%s",
                        user_label,
                        model,
                        elapsed_ms,
                        used_today,
                        self.daily_limit,
                        len(items),
                        self._format_items_for_log(items),
                    )
                    return items, "GEMINI_OK"
            except Exception as exc:
                self._model_cooldown_until[model] = time.time() + 60.0
                logger.warning(
                    "🤖 [AI-VISION][MODEL-EXC] user=%s | model=%s | error=%s: %s",
                    user_label,
                    model,
                    type(exc).__name__,
                    exc,
                )

        logger.warning(
            "❌ [AI-VISION][FAILED] user=%s | quota=%d/%d | tried_models=%s",
            user_label,
            used_today,
            self.daily_limit,
            tried_models,
        )
        return [], "FAILED"
