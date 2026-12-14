# ai-service/app/depth_anything.py
"""
Depth Anything V2 Small (ViT-S) ONNX Monocular Depth Estimator.

Used as Tier 2A volumetric fallback on mobile devices that have ARKit / ARCore
horizontal plane tracking (providing exact metric table plane equation & camera intrinsics)
but lack a hardware LiDAR / Depth API sensor (e.g. non-Pro iPhones, mid-range Android).

How metric calibration works:
1. Depth Anything V2 Small predicts a dense relative inverse-depth (disparity) map D_rel(u, v)
   from a single RGB image (higher values = closer to the camera, unitless).
2. Using the AR table plane equation (n . p + d = 0), we know the exact metric depth z_plane(u, v)
   of every table pixel in a background ring surrounding the detected food masks.
3. Fitting a robust linear mapping (1 / z_metric = a * D_rel + b) on that table ring converts
   the relative map into calibrated metric depth in meters for every food pixel!
"""
import os
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("nutrilens-ai")

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DepthAnythingV2Estimator:
    """Lazy-loading ONNX Runtime wrapper for Depth Anything V2 Small (ViT-S, 518x518)."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        input_size: int = 518,
        enabled: Optional[bool] = None,
    ):
        self.model_path = model_path or os.getenv(
            "DEPTH_ANYTHING_ONNX_PATH",
            "weights/depth_anything_v2_vits.onnx",
        )
        self.input_size = int(os.getenv("DEPTH_ANYTHING_INPUT_SIZE", str(input_size)))
        env_enabled = os.getenv("ENABLE_DEPTH_ANYTHING", "true").lower() == "true"
        self.enabled = env_enabled if enabled is None else enabled
        self._session = None
        self._input_name: Optional[str] = None
        self._output_name: Optional[str] = None
        self._load_attempted = False

    def is_available(self) -> bool:
        if not self.enabled or ort is None:
            return False
        if self._session is not None:
            return True
        if self._load_attempted:
            return False
        return os.path.isfile(self.model_path)

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if not self.enabled:
            return False
        if self._load_attempted:
            return False
        self._load_attempted = True

        if ort is None:
            logger.info("[DEPTH-ANYTHING] onnxruntime not installed; Tier 2A monocular depth disabled.")
            return False
        if not os.path.isfile(self.model_path):
            logger.info(
                "[DEPTH-ANYTHING] Model file '%s' not found; Tier 2B geometric fallback will be used. "
                "Run scripts/download_depth_anything_v2.py to enable Tier 2A ONNX depth.",
                self.model_path,
            )
            return False

        try:
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                self.model_path,
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._output_name = self._session.get_outputs()[0].name
            logger.info("[DEPTH-ANYTHING] Loaded Depth Anything V2 Small ONNX from '%s'", self.model_path)
            return True
        except Exception as ex:
            logger.warning("[DEPTH-ANYTHING] Failed to load ONNX session: %s", ex)
            self._session = None
            return False

    def get_status(self) -> dict:
        return {
            "enabled": self.enabled,
            "onnxRuntimeInstalled": ort is not None,
            "weightsPresent": os.path.isfile(self.model_path),
            "weightsPath": self.model_path,
            "sessionLoaded": self._session is not None,
        }

    def predict_relative_disparity(self, bgr_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Runs Depth Anything V2 Small ONNX on a BGR OpenCV image and returns a float32
        relative inverse-depth (disparity) map resized to (H, W), normalized to [0, 1].
        Higher values correspond to points closer to the camera.
        """
        if bgr_image is None or bgr_image.size == 0 or cv2 is None:
            return None
        if not self._ensure_loaded():
            return None

        orig_h, orig_w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_CUBIC,
        )
        tensor = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        # HWC -> NCHW
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, :, :, :]

        try:
            outputs = self._session.run([self._output_name], {self._input_name: tensor})
            raw = np.squeeze(outputs[0]).astype(np.float32)
            if raw.ndim != 2:
                return None
            disp = cv2.resize(raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            d_min = float(np.percentile(disp, 1))
            d_max = float(np.percentile(disp, 99))
            if d_max - d_min < 1e-6:
                return None
            norm_disp = np.clip((disp - d_min) / (d_max - d_min), 0.0, 1.0)
            return norm_disp.astype(np.float32)
        except Exception as ex:
            logger.warning("[DEPTH-ANYTHING] Inference failed: %s", ex)
            return None


def calibrate_relative_disparity_to_metric_depth(
    rel_disparity: np.ndarray,
    plane_depth_map: np.ndarray,
    table_ring_mask: np.ndarray,
    food_mask: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Calibrates Depth Anything V2 relative inverse depth D_rel(u, v) into true metric depth (meters)
    using known AR table-plane depths z_plane(u, v) on the surrounding table ring.

    Because Depth Anything V2 predicts affine-invariant inverse depth (1/z = a * D_rel + b),
    solving least-squares on the background table ring yields (a, b) with metric scale!
    If the table ring is nearly fronto-parallel (low variance in z_plane across the ring),
    falls back to a robust anchor slope calibrated to the ring median distance.
    """
    if rel_disparity.shape != plane_depth_map.shape:
        return None

    valid_ring = (
        table_ring_mask
        & np.isfinite(plane_depth_map)
        & (plane_depth_map > 0.10)
        & (plane_depth_map < 3.00)
        & np.isfinite(rel_disparity)
    )
    ring_count = int(np.count_nonzero(valid_ring))
    if ring_count < 30:
        return None

    d_ring = rel_disparity[valid_ring].astype(np.float64)
    inv_z_ring = 1.0 / plane_depth_map[valid_ring].astype(np.float64)

    # Trim extreme 10% tails on table ring to reject plates/cutlery/noise
    lo_q, hi_q = np.percentile(d_ring, [10, 90])
    inliers = (d_ring >= lo_q) & (d_ring <= hi_q)
    if np.count_nonzero(inliers) >= 20:
        d_ring = d_ring[inliers]
        inv_z_ring = inv_z_ring[inliers]

    d_std = float(np.std(d_ring))
    inv_z_std = float(np.std(inv_z_ring))
    d_med = float(np.median(d_ring))
    inv_z_med = float(np.median(inv_z_ring))

    # Solve 1/z = a * D_rel + b with positivity constraint a > 0
    if d_std > 0.015 and inv_z_std > 0.02:
        cov = float(np.mean((d_ring - np.mean(d_ring)) * (inv_z_ring - np.mean(inv_z_ring))))
        var = float(np.var(d_ring))
        a = cov / max(var, 1e-8)
        if a <= 0.05 or a > 8.0:
            # Guard against noisy tilt fits: estimate scale from typical food elevation range
            a = float(np.clip(inv_z_med * 0.45, 0.25, 2.5))
        b = inv_z_med - a * d_med
    else:
        # Nearly top-down camera (z_plane is almost constant across the table ring):
        # Anchor table ring median to z_plane median and use calibrated inverse-depth gain.
        a = float(np.clip(inv_z_med * 0.45, 0.25, 2.5))
        b = inv_z_med - a * d_med

    inv_z_pred = a * rel_disparity.astype(np.float64) + b
    # Keep predicted metric depths strictly within physically plausible camera range [0.08m, 3.0m]
    inv_z_pred = np.clip(inv_z_pred, 1.0 / 3.0, 1.0 / 0.08)
    metric_depth = (1.0 / inv_z_pred).astype(np.float32)

    # Sanity check: food mask median should not be wildly behind the table plane
    if np.count_nonzero(food_mask) > 0:
        food_med = float(np.median(metric_depth[food_mask]))
        plane_med = float(np.median(plane_depth_map[food_mask]))
        if food_med > plane_med + 0.15:
            return None

    return metric_depth
