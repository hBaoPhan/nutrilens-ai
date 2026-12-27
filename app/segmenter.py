# ai-service/app/segmenter.py
import os
import json
import logging
from typing import Dict, List, Optional, Tuple
from app.schemas import SegmentedFoodItem

logger = logging.getLogger("nutrilens-ai")

# Atomic ingredients, Eat Clean & fruit/yogurt classes (24 classes -> lower calibrated confidence threshold)
ATOMIC_AND_FRUIT_CODES = frozenset({
    "BOILED_EGG",
    "CARROT",
    "CHICKEN_BREAST",
    "BROCCOLI",
    "CUCUMBER",
    "SWEET_POTATO",
    "TOFU_STEAMED",
    "SHRIMP_BOILED",
    "RICE_WHITE",
    "PORK_GRILLED",
    "ORANGE",
    "BANANA",
    "APPLE",
    "COCONUT",
    "SUA_CHUA",
    "WATERMELON",
    # 8 New Core Eat Clean Atomic Ingredients (VietFood67 + FoodSeg103 v2)
    "AVOCADO",
    "SALMON_FILLET",
    "BEEF_LEAN",
    "SALAD_GREENS",
    "CHERRY_TOMATO",
    "CORN_BOILED",
    "MUSHROOM",
    "OATMEAL_BOWL",
})

# Standardized mapping from YOLO class labels to canonical NutriLens food codes
FOOD_MAPPING = {
    # Fruits & Yogurt Classes
    "APPLE": "APPLE",
    "BANANA": "BANANA",
    "ORANGE": "ORANGE",
    "COCONUT": "COCONUT",
    "WATERMELON": "WATERMELON",
    "SUA_CHUA": "SUA_CHUA",
    "YOGURT": "SUA_CHUA",
    "GREEK_YOGURT": "SUA_CHUA",
    "BROCCOLI": "BROCCOLI",
    "CARROT": "CARROT",
    "PIZZA": "PIZZA",

    # Pure Vietnamese Food Classes (Thuần Việt)
    "PHO_BO": "PHO_BO",
    "BEEF_PHO": "PHO_BO",
    "COM_TAM": "COM_TAM",
    "BROKEN_RICE": "COM_TAM",
    "RICE_WHITE_COOKED": "RICE_WHITE_COOKED",
    "PORK_GRILLED_RIB": "PORK_GRILLED_RIB",
    "BUN_CHA_HA_NOI": "BUN_CHA_HA_NOI",
    "BANH_CUON": "BANH_CUON",
    "BANH_GIO": "BANH_GIO",
    "BANH_MI": "BANH_MI",
    "BUN_BO_HUE": "BUN_BO_HUE",
    "BUN_DAU_MAM_TOM": "BUN_DAU_MAM_TOM",
    "BUN_THIT_NUONG": "BUN_THIT_NUONG",
    "CHAO_LONG": "CHAO_LONG",
    "COM_DEP": "COM_DEP",
    "COM_RANG": "COM_RANG",
    "GOI_CUON": "GOI_CUON",
    "XOI": "XOI",
    # 20 New Vietnamese Composite Dishes (VietFood67 v2)
    "BANH_CANH": "BANH_CANH",
    "BANH_CHUNG": "BANH_CHUNG",
    "BANH_KHOT": "BANH_KHOT",
    "BANH_TRANG_TRON": "BANH_TRANG_TRON",
    "BANH_XEO": "BANH_XEO",
    "BO_KHO": "BO_KHO",
    "BO_LA_LOT": "BO_LA_LOT",
    "BUN_MAM": "BUN_MAM",
    "BUN_RIEU": "BUN_RIEU",
    "CANH_CHUA": "CANH_CHUA",
    "CHA_GIO": "CHA_GIO",
    "HEO_QUAY": "HEO_QUAY",
    "HU_TIEU": "HU_TIEU",
    "KHO_QUA_THIT": "KHO_QUA_THIT",
    "LAU": "LAU",
    "MI_XAO": "MI_XAO",
    "THIT_KHO": "THIT_KHO",
    "BANH_BEO": "BANH_BEO",
    "BUN_CHA_CA": "BUN_CHA_CA",
    "MI_QUANG": "MI_QUANG",
    # 8 New Eat Clean Atomic Ingredients (v2)
    "AVOCADO": "AVOCADO",
    "SALMON_FILLET": "SALMON_FILLET",
    "BEEF_LEAN": "BEEF_LEAN",
    "SALAD_GREENS": "SALAD_GREENS",
    "CHERRY_TOMATO": "CHERRY_TOMATO",
    "CORN_BOILED": "CORN_BOILED",
    "MUSHROOM": "MUSHROOM",
    "OATMEAL_BOWL": "OATMEAL_BOWL",
    "SALAD_EGG": "SALAD_EGG",
    "SALMON_STEAK": "SALMON_FILLET",
    "GRILLED_CHICKEN_BREAST": "CHICKEN_BREAST",
    "CHICKEN_SALAD": "SALAD_GREENS",
    "CANH_CHUA_CA_HOI": "CANH_CHUA",
    "BEEF_QUINOA_BOWL": "BEEF_LEAN",
    "OATMEAL_BERRY": "OATMEAL_BOWL",

    # Atomic Food Ingredients
    "BOILED_EGG": "BOILED_EGG",
    "BOILED EGG": "BOILED_EGG",
    "EGG": "BOILED_EGG",
    "CHICKEN_BREAST": "CHICKEN_BREAST",
    "SWEET_POTATO": "SWEET_POTATO",
    "TOFU_STEAMED": "TOFU_STEAMED",
    "SHRIMP_BOILED": "SHRIMP_BOILED",
    "CUCUMBER": "CUCUMBER",
    "RICE_WHITE": "RICE_WHITE",
    "PORK_GRILLED": "PORK_GRILLED",

    # Dataset Label Aliases to Standard Codes
    "STEAMED RICE ROLLS": "BANH_CUON",
    "VIETNAMESE PYRAMID RICE DUMPLING": "BANH_GIO",
    "GRILLED PORK BANH MI": "BANH_MI",
    "HUE-STYLE SPICY BEEF NOODLE SOUP": "BUN_BO_HUE",
    "GRILLED PORK WITH VERMICELLI": "BUN_CHA_HA_NOI",
    "VERMICELLI WITH TOFU": "BUN_DAU_MAM_TOM",
    "GRILLED PORK VERMICELLI": "BUN_THIT_NUONG",
    "PORK OFFAL PORRIDGE": "CHAO_LONG",
    "FLATTENED GREEN RICE": "COM_DEP",
    "BROKEN RICE": "COM_TAM",
    "COM TAM": "COM_TAM",
    "FRIED RICE": "COM_RANG",
    "BEEF PHO": "PHO_BO",
    "PHO BO": "PHO_BO",
    "SPRING ROLLS": "GOI_CUON",
    "STICKY RICE": "XOI",
}


class FoodSegmentationEngine:
    """
    Production YOLOv8 Instance Segmentation inference engine.
    Features single-decode reuse, threshold-gated mask extraction,
    and fast early-exit orientation recovery for rotated mobile frames.
    """

    def __init__(self, weights_path: Optional[str] = None):
        self.weights_path = weights_path
        self.model = None
        self.architecture_tag = "YOLO8"
        self.is_nms_free = False
        self.atomic_conf_threshold = float(os.getenv("YOLO_ATOMIC_CONF_THRESHOLD", "0.38"))
        self.nms_iou_threshold = float(os.getenv("YOLO_NMS_IOU", "0.55"))
        self.class_thresholds: Dict[str, float] = self._load_class_thresholds()
        self._load_model()

    @staticmethod
    def _load_class_thresholds() -> Dict[str, float]:
        """
        Loads optional calibrated per-class confidence overrides:
          1. Optional JSON file at `YOLO_CLASS_THRESHOLDS_PATH` (default `weights/class_thresholds.json`)
          2. Env var `YOLO_CLASS_THRESHOLDS` JSON string (highest priority overrides)
        """
        merged: Dict[str, float] = {}
        file_path = os.getenv("YOLO_CLASS_THRESHOLDS_PATH", "weights/class_thresholds.json").strip()
        if file_path and os.path.isfile(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as fp:
                    file_parsed = json.load(fp)
                if isinstance(file_parsed, dict):
                    for k, v in file_parsed.items():
                        merged[str(k).strip().upper()] = max(0.05, min(0.99, float(v)))
            except Exception as ex:
                logger.warning(f"Invalid class thresholds file {file_path} ignored: {ex}")

        raw = os.getenv("YOLO_CLASS_THRESHOLDS", "").strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        merged[str(k).strip().upper()] = max(0.05, min(0.99, float(v)))
            except Exception as ex:
                logger.warning(f"Invalid YOLO_CLASS_THRESHOLDS JSON ignored: {ex}")
        return merged

    def get_class_threshold(self, food_code: str, default_threshold: float) -> float:
        """
        Returns calibrated confidence threshold for a given food class:
        1. Explicit per-class override in YOLO_CLASS_THRESHOLDS (if configured)
        2. Calibrated lower threshold (default 0.30) for smaller/minority atomic & fruit classes
        3. Standard threshold (default 0.40) for composite Vietnamese dishes
        """
        code = (food_code or "").strip().upper()
        overrides = getattr(self, "class_thresholds", None) or {}
        if code in overrides:
            return overrides[code]
        if code in ATOMIC_AND_FRUIT_CODES:
            atomic_thresh = getattr(self, "atomic_conf_threshold", 0.30)
            return min(default_threshold, atomic_thresh)
        return default_threshold

    def _effective_floor_conf(self, default_threshold: float, scan_min_conf: Optional[float]) -> float:
        atomic_thresh = getattr(self, "atomic_conf_threshold", 0.30)
        overrides = getattr(self, "class_thresholds", None) or {}
        candidates = [default_threshold, min(default_threshold, atomic_thresh)]
        if overrides:
            candidates.append(min(overrides.values()))
        if scan_min_conf is not None:
            candidates.append(scan_min_conf)
        return max(0.05, min(candidates))

    def _load_model(self):
        try:
            import sys
            from ultralytics import YOLO
            target_weights = self.weights_path
            if not target_weights or not os.path.exists(target_weights):
                if os.path.exists("weights/yolo26_vietfood_seg.pt"):
                    target_weights = "weights/yolo26_vietfood_seg.pt"
                elif os.path.exists("weights/yolo26s_vietfood_seg.pt"):
                    target_weights = "weights/yolo26s_vietfood_seg.pt"
                elif os.path.exists("weights/yolov8_vietfood_seg.pt"):
                    target_weights = "weights/yolov8_vietfood_seg.pt"
                elif os.path.exists("yolov8_vietfood_seg.pt"):
                    target_weights = "yolov8_vietfood_seg.pt"
                else:
                    target_weights = "yolov8n-seg.pt"
            self.weights_path = target_weights
            print(f"[NutriLens AI] Loading YOLO segmentation model from: {target_weights}")
            try:
                self.model = YOLO(target_weights)
            except AttributeError as attr_err:
                if "__main__" not in str(attr_err):
                    raise
                # Recover gracefully if a Colab checkpoint pickled training-only loss wrappers on __main__
                class _TrainingWrapperStub:
                    def __init__(self, *args, **kwargs):
                        pass

                    def __call__(self, *args, **kwargs):
                        return None

                main_mod = sys.modules.get("__main__")
                injected = []
                if main_mod is not None:
                    for stub_name in (
                        "WrappedCriterionInit",
                        "PositiveFocalCrossGroupBCE",
                        "_wrapped_init_criterion",
                        "wrapped_init",
                    ):
                        if not hasattr(main_mod, stub_name):
                            setattr(main_mod, stub_name, _TrainingWrapperStub)
                            injected.append(stub_name)
                try:
                    self.model = YOLO(target_weights)
                    inner = getattr(self.model, "model", None)
                    if inner is not None and hasattr(inner, "__dict__"):
                        for bad_attr in ("init_criterion", "criterion", "_nutrilens_loss_patched"):
                            inner.__dict__.pop(bad_attr, None)
                    logger.warning(
                        f"Recovered YOLO checkpoint with training-only __main__ wrapper ({attr_err}); loaded cleanly for inference."
                    )
                finally:
                    if main_mod is not None:
                        for stub_name in injected:
                            try:
                                delattr(main_mod, stub_name)
                            except Exception:
                                pass
            inner_model = getattr(self.model, "model", None)
            self.is_nms_free = bool(
                getattr(inner_model, "end2end", False)
                or "yolo26" in str(target_weights).lower()
            )
            self.architecture_tag = "YOLO26" if "yolo26" in str(target_weights).lower() else "YOLO8"
            print(
                f"[NutriLens AI] {self.architecture_tag} model loaded successfully "
                f"(nms_free={self.is_nms_free})!"
            )
        except Exception as e:
            print(f"[NutriLens AI] Warning: Could not initialize YOLO model: {e}")
            self.model = None

    def _run_model_predict(self, img, conf: float):
        if getattr(self, "is_nms_free", False):
            try:
                return self.model(img, conf=conf, verbose=False)[0]
            except TypeError:
                return self.model(img, conf=conf)[0]
        iou = getattr(self, "nms_iou_threshold", 0.55)
        try:
            return self.model(img, conf=conf, iou=iou, agnostic_nms=True, verbose=False)[0]
        except TypeError:
            return self.model(img, conf=conf, verbose=False)[0]

    @staticmethod
    def _bbox_iou(box_a: List[float], box_b: List[float]) -> float:
        if len(box_a) < 4 or len(box_b) < 4:
            return 0.0
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        denom = area_a + area_b - inter
        return inter / denom if denom > 0.0 else 0.0

    @classmethod
    def _suppress_cross_class_overlaps(
        cls, items: List[SegmentedFoodItem], iou_threshold: float = 0.65
    ) -> List[SegmentedFoodItem]:
        """Keeps only the highest-confidence prediction when two different classes overlap on the same object."""
        ordered = sorted(items, key=lambda x: x.confidence, reverse=True)
        kept: List[SegmentedFoodItem] = []
        for cand in ordered:
            if any(cls._bbox_iou(cand.boundingBox, prev.boundingBox) >= iou_threshold for prev in kept):
                continue
            kept.append(cand)
        return kept

    def segment_image_bytes(
        self,
        image_bytes: bytes,
        conf_threshold: float = 0.40,
        scan_min_conf: Optional[float] = None,
        auto_orient: bool = True,
        decoded_img=None,
    ) -> Tuple[List[SegmentedFoodItem], List[SegmentedFoodItem]]:
        """
        Runs YOLOv8-seg inference on image bytes (or a pre-decoded OpenCV BGR ndarray).
        - Uses class-agnostic NMS (`agnostic_nms=True`) so one food item never fires duplicate labels.
        - Performs fast orientation recovery (90° CW, 270° CW, 180°) with immediate early-exit
          once qualified items are found.
        """
        if self.model is None:
            return [], []

        try:
            import cv2
            import numpy as np

            if decoded_img is not None:
                img = decoded_img
            else:
                nparr = np.frombuffer(image_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is None:
                    return [], []

            orig_h, orig_w = img.shape[:2]
            effective_scan_conf = self._effective_floor_conf(conf_threshold, scan_min_conf)

            # 1. Primary pass at 0° orientation (with class-agnostic NMS)
            results = self._run_model_predict(img, conf=effective_scan_conf)
            all_detected = self._suppress_cross_class_overlaps(
                self._extract_items_from_results(results, orig_w, orig_h)
            )
            qualified_items = [
                it for it in all_detected
                if it.confidence >= self.get_class_threshold(it.foodCode, conf_threshold)
            ]

            # 2. Fast Orientation Recovery with Early Exit (only if 0° found nothing qualified)
            if len(qualified_items) == 0 and auto_orient:
                orientations = (
                    ("rot_90", cv2.ROTATE_90_CLOCKWISE),
                    ("rot_270", cv2.ROTATE_90_COUNTERCLOCKWISE),
                    ("rot_180", cv2.ROTATE_180),
                )
                rot_floor_conf = self._effective_floor_conf(conf_threshold, None)

                for name, rot_code in orientations:
                    rot_img = cv2.rotate(img, rot_code)
                    rot_h, rot_w = rot_img.shape[:2]
                    # Filter directly at calibrated floor during recovery to avoid wasting CPU on noise masks
                    rot_res = self._run_model_predict(rot_img, conf=rot_floor_conf)
                    rot_raw_items = self._suppress_cross_class_overlaps(
                        self._extract_items_from_results(rot_res, rot_w, rot_h)
                    )

                    if rot_raw_items:
                        mapped_items = self._remap_items_to_original(rot_raw_items, name, orig_w, orig_h)
                        rot_qual = [
                            it for it in mapped_items
                            if it.confidence >= self.get_class_threshold(it.foodCode, conf_threshold)
                        ]
                        if rot_qual:
                            logger.info(
                                f"🔄 Auto-Orientation Applied: Recovered {len(rot_qual)} item(s) via {name} (early exit)"
                            )
                            qualified_items = rot_qual
                            all_detected = mapped_items
                            break

            all_detected.sort(key=lambda x: x.confidence, reverse=True)
            qualified_items.sort(key=lambda x: x.confidence, reverse=True)
            return qualified_items, all_detected

        except Exception as ex:
            logger.warning(f"Inference runtime error: {type(ex).__name__}: {ex}")
            return [], []

    def _extract_items_from_results(self, results, w: int, h: int) -> List[SegmentedFoodItem]:
        items: List[SegmentedFoodItem] = []
        if results.boxes is not None and len(results.boxes) > 0:
            for i, box in enumerate(results.boxes):
                raw_class_name = self.model.names[int(box.cls[0])].upper()
                food_code = FOOD_MAPPING.get(raw_class_name, raw_class_name)
                confidence = round(float(box.conf[0]), 3)
                bbox = [round(c, 2) for c in box.xyxy[0].tolist()]

                polygon = []
                if results.masks is not None and i < len(results.masks.xyn):
                    mask_pts = results.masks.xyn[i]
                    if len(mask_pts) > 0:
                        polygon = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in mask_pts.tolist()]

                if not polygon:
                    polygon = [
                        [round(bbox[0] / w, 3), round(bbox[1] / h, 3)],
                        [round(bbox[2] / w, 3), round(bbox[1] / h, 3)],
                        [round(bbox[2] / w, 3), round(bbox[3] / h, 3)],
                        [round(bbox[0] / w, 3), round(bbox[3] / h, 3)],
                        [round(bbox[0] / w, 3), round(bbox[1] / h, 3)],
                    ]

                items.append(SegmentedFoodItem(
                    foodCode=food_code,
                    confidence=confidence,
                    polygonNormalized=polygon,
                    boundingBox=bbox,
                ))
        return items

    def _remap_items_to_original(
        self,
        items: List[SegmentedFoodItem],
        orientation: str,
        orig_w: int,
        orig_h: int,
    ) -> List[SegmentedFoodItem]:
        remapped: List[SegmentedFoodItem] = []
        for it in items:
            new_poly = []
            for p in it.polygonNormalized:
                u_r, v_r = p[0], p[1]
                if orientation == "rot_90":  # Clockwise 90°
                    u, v = v_r, 1.0 - u_r
                elif orientation == "rot_270":  # Counter-Clockwise 90°
                    u, v = 1.0 - v_r, u_r
                elif orientation == "rot_180":
                    u, v = 1.0 - u_r, 1.0 - v_r
                else:
                    u, v = u_r, v_r
                new_poly.append([round(max(0.0, min(1.0, u)), 3), round(max(0.0, min(1.0, v)), 3)])

            all_x = [p[0] * orig_w for p in new_poly]
            all_y = [p[1] * orig_h for p in new_poly]
            new_bbox = [
                round(min(all_x), 2),
                round(min(all_y), 2),
                round(max(all_x), 2),
                round(max(all_y), 2),
            ]

            remapped.append(SegmentedFoodItem(
                foodCode=it.foodCode,
                confidence=it.confidence,
                polygonNormalized=new_poly,
                boundingBox=new_bbox,
            ))
        return remapped
