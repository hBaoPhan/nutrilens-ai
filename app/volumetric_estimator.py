# ai-service/app/volumetric_estimator.py
"""
3-Tier AR Volumetric Food Estimator for AR-NutriLens.

Computes real physical food volume (cm3), footprint area (cm2), and height (cm)
by fusing YOLOv8-seg instance masks with ARKit / ARCore 3D camera geometry:

  - Tier 1 (AR_LIDAR_DEPTH / AR_CORE_DEPTH):
      Uses real hardware 16-bit millimeter depth map from iPhone LiDAR / ARCore Depth API.
      Back-projects masked pixels into 3D camera space, transforms into the AR table-plane
      orthogonal coordinate system (X_table, Y_table, H_perp), bins onto a 2mm x 2mm grid
      to eliminate tilt foreshortening & side-wall double counting, and integrates V = sum(dA * h).

  - Tier 2A (AR_PLANE_DEPTH_ANYTHING):
      On non-LiDAR iPhones / devices with AR plane tracking only, runs Depth Anything V2 Small
      (ONNX) on the RGB frame, calibrates relative inverse depth to metric meters using the
      AR table plane ring surrounding the dish, then executes the exact same 3D grid integration!

  - Tier 2B (AR_PLANE_GEOMETRIC):
      Fast geometric fallback when Depth Anything V2 weights are not installed: intersects
      the YOLOv8 polygon with the 3D AR table plane via camera intrinsics (fx, fy, cx, cy)
      for exact real-world footprint area A_cm2, then applies calibrated shape/height priors.

  - Tier 3 (CATALOG_DEFAULT):
      When no AR metadata is supplied (2D gallery / Expo Go), leaves volume unset so mobile
      falls back transparently to catalog serving defaults.
"""
import logging
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.schemas import ArCaptureMetadata, SegmentedFoodItem
from app.depth_anything import (
    DepthAnythingV2Estimator,
    calibrate_relative_disparity_to_metric_depth,
)

logger = logging.getLogger("nutrilens-ai")

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# Shape priors for Tier 1 vessel-fill compensation & Tier 2B geometric height fallback
# (typical_height_cm, shape_fill_factor_for_geometric, vessel_fill_factor_for_depth)
FOOD_SHAPE_PRIORS: Dict[str, Tuple[float, float, float]] = {
    # Deep soup bowls (rim height includes bowl wall -> ~0.82 liquid/noodle fill inside depth hull)
    "PHO_BO": (5.5, 0.78, 0.82),
    "BUN_BO_HUE": (5.5, 0.78, 0.82),
    "CHAO_LONG": (4.8, 0.80, 0.84),
    # Noodle / plate composite dishes
    "BUN_CHA_HA_NOI": (4.2, 0.72, 0.88),
    "BUN_DAU_MAM_TOM": (3.8, 0.68, 0.88),
    "BUN_THIT_NUONG": (4.5, 0.74, 0.86),
    "COM_TAM": (3.5, 0.75, 0.92),
    "COM_RANG": (3.8, 0.75, 0.92),
    "XOI": (3.6, 0.78, 0.93),
    "BANH_MI": (5.2, 0.68, 0.90),
    "BANH_CUON": (2.2, 0.82, 0.94),
    "BANH_GIO": (4.5, 0.52, 0.90),
    "GOI_CUON": (2.8, 0.76, 0.92),
    "COM_DEP": (2.6, 0.78, 0.93),
    # 20 New Vietnamese Composite Dishes (VietFood67 v2)
    "BANH_CANH": (5.4, 0.78, 0.82),
    "BANH_CHUNG": (3.2, 0.92, 0.96),
    "BANH_KHOT": (2.4, 0.72, 0.90),
    "BANH_TRANG_TRON": (3.5, 0.65, 0.86),
    "BANH_XEO": (2.8, 0.64, 0.88),
    "BO_KHO": (5.0, 0.78, 0.84),
    "BO_LA_LOT": (2.6, 0.74, 0.91),
    "BUN_MAM": (5.5, 0.78, 0.82),
    "BUN_RIEU": (5.5, 0.78, 0.82),
    "CANH_CHUA": (4.6, 0.80, 0.83),
    "CHA_GIO": (2.6, 0.72, 0.90),
    "HEO_QUAY": (2.6, 0.82, 0.94),
    "HU_TIEU": (5.4, 0.78, 0.82),
    "KHO_QUA_THIT": (4.8, 0.78, 0.84),
    "LAU": (6.5, 0.80, 0.82),
    "MI_XAO": (4.0, 0.74, 0.89),
    "THIT_KHO": (3.8, 0.78, 0.88),
    "BANH_BEO": (2.0, 0.80, 0.92),
    "BUN_CHA_CA": (5.4, 0.78, 0.82),
    "MI_QUANG": (4.8, 0.76, 0.85),
    # Atomic ingredients, Eat Clean & fruits (24 classes)
    "BOILED_EGG": (4.2, 0.67, 0.94),
    "CHICKEN_BREAST": (2.6, 0.78, 0.94),
    "PORK_GRILLED": (1.8, 0.82, 0.95),
    "SHRIMP_BOILED": (1.8, 0.72, 0.93),
    "TOFU_STEAMED": (2.8, 0.90, 0.96),
    "RICE_WHITE": (4.2, 0.72, 0.92),
    "BROCCOLI": (4.0, 0.60, 0.85),
    "CARROT": (2.2, 0.75, 0.94),
    "CUCUMBER": (1.6, 0.82, 0.95),
    "SWEET_POTATO": (4.5, 0.70, 0.92),
    "ORANGE": (6.8, 0.67, 0.93),
    "APPLE": (7.2, 0.67, 0.93),
    "BANANA": (3.2, 0.74, 0.92),
    "WATERMELON": (4.0, 0.72, 0.94),
    "COCONUT": (2.2, 0.75, 0.92),
    "SUA_CHUA": (4.5, 0.82, 0.88),
    "AVOCADO": (2.8, 0.74, 0.93),
    "SALMON_FILLET": (2.4, 0.80, 0.94),
    "BEEF_LEAN": (2.2, 0.82, 0.95),
    "SALAD_GREENS": (3.2, 0.55, 0.82),
    "CHERRY_TOMATO": (2.6, 0.72, 0.93),
    "CORN_BOILED": (3.5, 0.76, 0.92),
    "MUSHROOM": (2.2, 0.72, 0.91),
    "OATMEAL_BOWL": (4.2, 0.82, 0.88),
}

DEFAULT_SHAPE_PRIOR = (3.5, 0.74, 0.90)
GRID_CELL_METERS = 0.002  # 2mm x 2mm table-plane voxel column resolution
MIN_VOLUME_CM3 = 10.0
MAX_VOLUME_CM3 = 2500.0


def decode_depth_map_bytes(depth_bytes: bytes, depth_scale_meters: float = 0.001) -> Optional[np.ndarray]:
    """
    Decodes a 16-bit lossless PNG (or raw float/uint16 image) into a float32 depth map in meters.
    Zero values are treated as invalid/missing depth measurements (converted to NaN).
    """
    if not depth_bytes or cv2 is None:
        return None
    nparr = np.frombuffer(depth_bytes, np.uint8)
    raw = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        return None
    depth_m = raw.astype(np.float32) * float(depth_scale_meters)
    depth_m[(depth_m <= 0.05) | (depth_m > 4.0)] = np.nan
    return depth_m


def _normalize_plane_toward_camera(normal: List[float], distance_meters: float) -> Tuple[np.ndarray, float]:
    """
    Ensures plane equation `n . p + d = 0` has unit normal `n` pointing UPWARD toward camera
    (so `n_z < 0` when camera looks along +Z) and `d > 0`.
    For any 3D point `p` above the table, perpendicular height is `h = n . p + d >= 0`.
    """
    n = np.array(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-6:
        # Fallback to horizontal top-down plane facing camera
        return np.array([0.0, 0.0, -1.0], dtype=np.float64), abs(float(distance_meters))
    n = n / norm
    if n[2] > 0.0:
        n = -n
    return n, abs(float(distance_meters))


def _build_plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Builds two orthonormal tangent axes (u_axis, v_axis) spanning the table plane."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(normal, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = np.cross(normal, ref)
    u_axis /= max(float(np.linalg.norm(u_axis)), 1e-8)
    v_axis = np.cross(normal, u_axis)
    v_axis /= max(float(np.linalg.norm(v_axis)), 1e-8)
    return u_axis, v_axis


def _effective_intrinsics(meta: ArCaptureMetadata, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """Adjusts camera intrinsics (fx, fy, cx, cy) for optional cropRect and image resizing."""
    intr = meta.intrinsics
    assert intr is not None
    fx, fy, cx, cy = float(intr.fx), float(intr.fy), float(intr.cx), float(intr.cy)
    ref_w, ref_h = float(intr.width), float(intr.height)

    if meta.cropRect and len(meta.cropRect) == 4:
        crop_x, crop_y, crop_w, crop_h = [float(v) for v in meta.cropRect]
        cx -= crop_x
        cy -= crop_y
        ref_w = max(1.0, crop_w)
        ref_h = max(1.0, crop_h)

    scale_x = float(img_w) / max(ref_w, 1.0)
    scale_y = float(img_h) / max(ref_h, 1.0)
    return fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y


def _polygon_to_binary_mask(polygon_norm: List[List[float]], w: int, h: int) -> np.ndarray:
    """Rasterizes a normalized [0..1] polygon into a boolean (H, W) mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if not polygon_norm or len(polygon_norm) < 3 or cv2 is None:
        return mask.astype(bool)
    pts = np.array(
        [[int(round(p[0] * (w - 1))), int(round(p[1] * (h - 1)))] for p in polygon_norm],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def _compute_plane_depth_grid(
    w: int,
    h: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    normal: np.ndarray,
    d: float,
) -> np.ndarray:
    """Computes exact ray-plane depth z_plane(u, v) in meters for every pixel in (H, W)."""
    us = (np.arange(w, dtype=np.float64) - cx) / fx
    vs = (np.arange(h, dtype=np.float64) - cy) / fy
    uu, vv = np.meshgrid(us, vs)
    denom = normal[0] * uu + normal[1] * vv + normal[2]
    # Rays must hit front of table plane (denom < -0.15 avoids horizon division blowup)
    z_plane = np.full((h, w), np.nan, dtype=np.float32)
    valid = denom < -0.15
    z_plane[valid] = (-d / denom[valid]).astype(np.float32)
    return z_plane


def _integrate_point_cloud_volume(
    food_mask: np.ndarray,
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    normal: np.ndarray,
    d: float,
    vessel_fill_factor: float = 0.90,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Projects masked depth pixels into 3D camera coordinates, transforms into the table-plane
    orthogonal frame (X_table, Y_table, H_perp), bins onto a 2mm x 2mm grid taking the
    maximum surface elevation per column, and integrates:
        V = vessel_fill_factor * sum(grid_cell_area * H_perp)

    Returns (volume_cm3, footprint_area_cm2, mean_height_cm, valid_pixel_ratio) or None.
    """
    ys, xs = np.nonzero(food_mask)
    total_mask_px = len(xs)
    if total_mask_px < 15:
        return None

    z = depth_m[ys, xs].astype(np.float64)
    valid = np.isfinite(z) & (z > 0.08) & (z < 3.0)
    valid_px = int(np.count_nonzero(valid))
    if valid_px < 15:
        return None

    xs = xs[valid].astype(np.float64)
    ys = ys[valid].astype(np.float64)
    z = z[valid]

    # Back-project pixels to 3D camera coordinates
    x3d = ((xs - cx) / fx) * z
    y3d = ((ys - cy) / fy) * z
    z3d = z
    pts = np.stack([x3d, y3d, z3d], axis=1)  # (N, 3)

    # Perpendicular height above table plane: h = n . p + d
    heights = pts @ normal + d
    # Clamp noise below table & extreme outlier spikes (IQR/p98 filter)
    above = heights > 0.002  # > 2mm above table
    if int(np.count_nonzero(above)) < 10:
        return None

    pts = pts[above]
    heights = heights[above]
    h_cap = float(np.percentile(heights, 98))
    h_cap = min(h_cap, 0.25)  # Physically cap single-dish height at 25cm
    heights = np.clip(heights, 0.0, h_cap)

    # Transform 3D points onto table-plane 2D grid (eliminates tilt foreshortening & side-wall double count!)
    u_axis, v_axis = _build_plane_basis(normal)
    u_coords = pts @ u_axis
    v_coords = pts @ v_axis

    u_min, v_min = float(np.min(u_coords)), float(np.min(v_coords))
    u_idx = np.floor((u_coords - u_min) / GRID_CELL_METERS).astype(np.int32)
    v_idx = np.floor((v_coords - v_min) / GRID_CELL_METERS).astype(np.int32)

    grid_w = int(np.max(u_idx)) + 1
    grid_h = int(np.max(v_idx)) + 1
    # Guard against wildly spread noisy depth outliers
    if grid_w <= 0 or grid_h <= 0 or grid_w * grid_h > 400_000:
        return None

    height_grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    np.maximum.at(height_grid, (v_idx, u_idx), heights)

    occupied = height_grid > 0.0
    occupied_cells = int(np.count_nonzero(occupied))
    if occupied_cells == 0:
        return None

    # Fill tiny 1-cell sparse holes when depth map is lower-res than 2mm grid (e.g. ARKit 256x192 LiDAR)
    if cv2 is not None and occupied_cells > 10:
        kernel = np.ones((3, 3), np.uint8)
        closed = cv2.morphologyEx(height_grid.astype(np.float32), cv2.MORPH_CLOSE, kernel)
        # Only fill interior holes where closing raised zero cells
        height_grid = np.where(height_grid > 0.0, height_grid, closed.astype(np.float64))
        occupied = height_grid > 0.0
        occupied_cells = int(np.count_nonzero(occupied))

    cell_area_m2 = GRID_CELL_METERS * GRID_CELL_METERS
    footprint_area_cm2 = occupied_cells * cell_area_m2 * 1e4
    raw_volume_cm3 = float(np.sum(height_grid[occupied])) * cell_area_m2 * 1e6
    volume_cm3 = float(np.clip(raw_volume_cm3 * vessel_fill_factor, MIN_VOLUME_CM3, MAX_VOLUME_CM3))
    mean_height_cm = float(np.mean(height_grid[occupied])) * 100.0
    valid_ratio = min(1.0, valid_px / float(total_mask_px))
    return round(volume_cm3, 1), round(footprint_area_cm2, 1), round(mean_height_cm, 2), round(valid_ratio, 3)


def _estimate_plane_geometric_volume(
    polygon_norm: List[List[float]],
    w: int,
    h: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    normal: np.ndarray,
    d: float,
    food_code: str,
) -> Optional[Tuple[float, float, float]]:
    """
    Tier 2B: Intersects YOLOv8 polygon vertices with the 3D AR table plane to compute
    exact metric footprint area A_cm2 via Shoelace formula, then multiplies by
    calibrated food height & shape fill factor.
    """
    if not polygon_norm or len(polygon_norm) < 3:
        return None

    u_axis, v_axis = _build_plane_basis(normal)
    pts_2d: List[Tuple[float, float]] = []
    for p in polygon_norm:
        px = float(p[0]) * (w - 1)
        py = float(p[1]) * (h - 1)
        ray = np.array([(px - cx) / fx, (py - cy) / fy, 1.0], dtype=np.float64)
        denom = float(np.dot(normal, ray))
        if denom >= -0.15:
            continue
        z_hit = -d / denom
        if z_hit <= 0.05 or z_hit > 4.0:
            continue
        hit_3d = z_hit * ray
        pts_2d.append((float(np.dot(hit_3d, u_axis)), float(np.dot(hit_3d, v_axis))))

    if len(pts_2d) < 3:
        return None

    # Shoelace area in m^2 -> cm^2
    area_m2 = 0.0
    n_pts = len(pts_2d)
    for i in range(n_pts):
        x1, y1 = pts_2d[i]
        x2, y2 = pts_2d[(i + 1) % n_pts]
        area_m2 += x1 * y2 - x2 * y1
    area_cm2 = abs(area_m2) * 0.5 * 1e4
    if area_cm2 < 2.0:
        return None

    typical_h_cm, geom_fill, _ = FOOD_SHAPE_PRIORS.get(food_code.upper(), DEFAULT_SHAPE_PRIOR)
    # Mild scale adaptation: larger bowls/plates are slightly taller than small portions
    radius_cm = math.sqrt(area_cm2 / math.pi)
    scale_adj = float(np.clip(radius_cm / 7.5, 0.70, 1.35))
    est_height_cm = typical_h_cm * scale_adj
    volume_cm3 = float(np.clip(area_cm2 * est_height_cm * geom_fill, MIN_VOLUME_CM3, MAX_VOLUME_CM3))
    return round(volume_cm3, 1), round(area_cm2, 1), round(est_height_cm, 2)


class VolumetricFoodEstimator:
    """Orchestrates 3-tier AR volumetric estimation for detected food items."""

    def __init__(self, depth_anything_estimator: Optional[DepthAnythingV2Estimator] = None):
        self.depth_anything = depth_anything_estimator or DepthAnythingV2Estimator()

    def get_status(self) -> dict:
        return {
            "tiers": [
                "AR_LIDAR_DEPTH",
                "AR_CORE_DEPTH",
                "AR_PLANE_DEPTH_ANYTHING",
                "AR_PLANE_GEOMETRIC",
                "CATALOG_DEFAULT",
            ],
            "depthAnythingV2": self.depth_anything.get_status(),
        }

    def estimate_items(
        self,
        items: List[SegmentedFoodItem],
        bgr_image: Optional[np.ndarray],
        ar_metadata: Optional[ArCaptureMetadata],
        depth_bytes: Optional[bytes] = None,
    ) -> Tuple[List[SegmentedFoodItem], dict]:
        """
        Enriches each SegmentedFoodItem in-place (returns updated list + diagnostic summary).
        """
        if not items or ar_metadata is None:
            return items, {
                "tier": "CATALOG_DEFAULT",
                "reason": "No AR metadata supplied (2D camera or gallery mode)",
            }

        if ar_metadata.intrinsics is None or ar_metadata.tablePlane is None:
            return items, {
                "tier": "CATALOG_DEFAULT",
                "reason": "Incomplete AR metadata (missing intrinsics or tablePlane)",
            }

        if bgr_image is not None and bgr_image.size > 0:
            img_h, img_w = bgr_image.shape[:2]
        else:
            img_w = ar_metadata.intrinsics.width
            img_h = ar_metadata.intrinsics.height

        fx, fy, cx, cy = _effective_intrinsics(ar_metadata, img_w, img_h)
        normal, d = _normalize_plane_toward_camera(
            ar_metadata.tablePlane.normal,
            ar_metadata.tablePlane.distanceMeters,
        )

        # Decode hardware depth map if provided (Tier 1: iOS LiDAR / ARCore Depth)
        hw_depth_m = None
        if depth_bytes:
            decoded = decode_depth_map_bytes(depth_bytes, ar_metadata.depthScaleMeters)
            if decoded is not None and cv2 is not None:
                if decoded.shape[:2] != (img_h, img_w):
                    hw_depth_m = cv2.resize(decoded, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
                else:
                    hw_depth_m = decoded

        # Precompute masks for all items
        item_masks = [_polygon_to_binary_mask(it.polygonNormalized, img_w, img_h) for it in items]

        # Tier 2A: If no hardware depth map, try Depth Anything V2 Small ONNX calibrated against AR table plane
        mono_metric_depth_m = None
        mono_attempted = False
        if hw_depth_m is None and bgr_image is not None and self.depth_anything.is_available():
            mono_attempted = True
            rel_disp = self.depth_anything.predict_relative_disparity(bgr_image)
            if rel_disp is not None and cv2 is not None:
                plane_depth_grid = _compute_plane_depth_grid(img_w, img_h, fx, fy, cx, cy, normal, d)
                union_food = np.zeros((img_h, img_w), dtype=np.uint8)
                for m in item_masks:
                    union_food |= m.astype(np.uint8)
                ring_radius = max(12, int(min(img_w, img_h) * 0.08))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_radius * 2 + 1, ring_radius * 2 + 1))
                dilated = cv2.dilate(union_food, kernel)
                table_ring = (dilated > 0) & (union_food == 0)
                mono_metric_depth_m = calibrate_relative_disparity_to_metric_depth(
                    rel_disparity=rel_disp,
                    plane_depth_map=plane_depth_grid,
                    table_ring_mask=table_ring,
                    food_mask=(union_food > 0),
                )

        # Determine source tag for active depth map
        hw_source = (
            "AR_LIDAR_DEPTH"
            if (ar_metadata.mode or "").upper() == "AR_LIDAR_DEPTH"
            else "AR_CORE_DEPTH"
        )

        enriched: List[SegmentedFoodItem] = []
        tier_counts: Dict[str, int] = {}

        for it, mask in zip(items, item_masks):
            _, _, vessel_fill = FOOD_SHAPE_PRIORS.get(it.foodCode.upper(), DEFAULT_SHAPE_PRIOR)
            est_vol = None
            est_area = None
            est_h = None
            source = "CATALOG_DEFAULT"
            meas_conf = None

            # 1) Try Tier 1 (Hardware LiDAR / ARCore Depth)
            if hw_depth_m is not None:
                res = _integrate_point_cloud_volume(
                    food_mask=mask,
                    depth_m=hw_depth_m,
                    fx=fx, fy=fy, cx=cx, cy=cy,
                    normal=normal, d=d,
                    vessel_fill_factor=vessel_fill,
                )
                if res is not None:
                    est_vol, est_area, est_h, valid_ratio = res
                    source = hw_source
                    meas_conf = round(min(0.98, 0.72 + 0.25 * valid_ratio), 3)

            # 2) Try Tier 2A (Depth Anything V2 Small calibrated to AR table plane)
            if est_vol is None and mono_metric_depth_m is not None:
                res = _integrate_point_cloud_volume(
                    food_mask=mask,
                    depth_m=mono_metric_depth_m,
                    fx=fx, fy=fy, cx=cx, cy=cy,
                    normal=normal, d=d,
                    vessel_fill_factor=vessel_fill,
                )
                if res is not None:
                    est_vol, est_area, est_h, valid_ratio = res
                    source = "AR_PLANE_DEPTH_ANYTHING"
                    meas_conf = round(min(0.88, 0.65 + 0.20 * valid_ratio), 3)

            # 3) Try Tier 2B (AR Plane + Pinhole Intrinsics Metric Footprint + Geometric Height)
            if est_vol is None:
                res_geom = _estimate_plane_geometric_volume(
                    polygon_norm=it.polygonNormalized,
                    w=img_w, h=img_h,
                    fx=fx, fy=fy, cx=cx, cy=cy,
                    normal=normal, d=d,
                    food_code=it.foodCode,
                )
                if res_geom is not None:
                    est_vol, est_area, est_h = res_geom
                    source = "AR_PLANE_GEOMETRIC"
                    meas_conf = 0.72

            tier_counts[source] = tier_counts.get(source, 0) + 1
            enriched.append(
                it.model_copy(
                    update={
                        "estimatedVolumeCm3": est_vol,
                        "footprintAreaCm2": est_area,
                        "estimatedHeightCm": est_h,
                        "estimationSource": source,
                        "measurementConfidence": meas_conf,
                    }
                )
            )

        primary_tier = max(tier_counts, key=tier_counts.get) if tier_counts else "CATALOG_DEFAULT"
        summary = {
            "tier": primary_tier,
            "tierCounts": tier_counts,
            "planeDistanceMeters": round(d, 3),
            "hardwareDepthUsed": hw_depth_m is not None,
            "depthAnythingUsed": mono_metric_depth_m is not None,
            "depthAnythingAttempted": mono_attempted,
        }
        return enriched, summary
