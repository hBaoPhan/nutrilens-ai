"""
Post-Training Per-Class Confidence Calibration, Confusion Matrix Reporting,
and Clean Production Checkpoint Exporter for AR-NutriLens YOLO26s-seg.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .manifest import ClassManifest


def strip_training_wrappers(src_checkpoint: Path, dst_checkpoint: Path) -> Path:
    """
    Removes custom training loss closures (`init_criterion`, `criterion`, `_nutrilens_loss_patched`,
    `class_weights`) before deploying to FastAPI/uvicorn so torch.load never raises __main__ pickle errors.
    """
    import torch

    ckpt = torch.load(str(src_checkpoint), map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        model_obj = ckpt.get(key)
        if model_obj is not None and hasattr(model_obj, "__dict__"):
            for bad_attr in ("init_criterion", "criterion", "_nutrilens_loss_patched", "class_weights"):
                model_obj.__dict__.pop(bad_attr, None)
    dst_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(dst_checkpoint))
    return dst_checkpoint


def calibrate_per_class_thresholds_from_curves(
    f1_curve: np.ndarray,
    ap_class_index: np.ndarray,
    manifest: ClassManifest,
    min_thresh: float = 0.22,
    max_thresh: float = 0.65,
    default_composite: float = 0.40,
    default_atomic: float = 0.34,
) -> Dict[str, float]:
    """
    Extracts optimal F1 confidence threshold per class from Ultralytics validation `f1_curve`
    (shape: [num_active_classes, 1000] spanning conf in [0.0, 1.0]), clamped safely into
    `[min_thresh, max_thresh]` so no class becomes overly noisy or unreachable.
    """
    thresholds: Dict[str, float] = {}
    for spec in manifest.specs:
        thresholds[spec.food_code] = (
            default_composite if spec.id < manifest.composite_end_id else default_atomic
        )

    if f1_curve is None or len(ap_class_index) == 0:
        return thresholds

    curve = np.asarray(f1_curve, dtype=np.float32)
    if curve.ndim != 2 or curve.shape[1] < 2:
        return thresholds

    x_grid = np.linspace(0.0, 1.0, curve.shape[1])
    for row_idx, raw_cid in enumerate(ap_class_index):
        cid = int(raw_cid)
        if cid not in manifest.by_id or row_idx >= curve.shape[0]:
            continue
        row = curve[row_idx]
        if float(np.max(row)) <= 1e-4:
            continue
        best_pos = int(np.argmax(row))
        best_conf = float(x_grid[best_pos])
        clamped = max(min_thresh, min(max_thresh, best_conf))
        thresholds[manifest.by_id[cid].food_code] = round(clamped, 3)

    return thresholds


def extract_top_confusions(
    confusion_matrix: np.ndarray,
    manifest: ClassManifest,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Extracts the top-K off-diagonal food-vs-food confusion pairs from Ultralytics ConfusionMatrix."""
    if confusion_matrix is None:
        return []
    mat = np.asarray(confusion_matrix, dtype=np.float32)
    nc = min(manifest.num_classes, mat.shape[0], mat.shape[1])
    pairs: List[Tuple[float, int, int]] = []
    # In Ultralytics ConfusionMatrix: rows = predicted, cols = ground truth (excluding last background idx)
    for pred_cid in range(nc):
        for true_cid in range(nc):
            if pred_cid == true_cid:
                continue
            val = float(mat[pred_cid, true_cid])
            if val > 0.0:
                pairs.append((val, true_cid, pred_cid))
    pairs.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "trueClass": manifest.by_id[t_cid].food_code,
            "predictedAs": manifest.by_id[p_cid].food_code,
            "count": int(round(cnt)),
        }
        for cnt, t_cid, p_cid in pairs[:top_k]
    ]


def evaluate_and_export_yolo26(
    weights_path: Path,
    data_yaml: Path,
    manifest: ClassManifest,
    out_weights_path: Path,
    out_thresholds_path: Path,
    imgsz: int = 640,
) -> Dict[str, Any]:
    """Runs validation, exports clean checkpoint + calibrated class_thresholds.json, and summarizes metrics."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(weights_path))
    res = model.val(data=str(data_yaml), imgsz=imgsz, verbose=False)

    comp_aps, atom_aps = [], []
    per_class = []
    for idx, cls_idx in enumerate(res.seg.ap_class_index):
        cid = int(cls_idx)
        ap50 = float(res.seg.ap50[idx])
        if cid < manifest.composite_end_id:
            comp_aps.append(ap50)
        else:
            atom_aps.append(ap50)
        per_class.append({
            "id": cid,
            "foodCode": manifest.by_id[cid].food_code if cid in manifest.by_id else str(cid),
            "group": "COMPOSITE" if cid < manifest.composite_end_id else "ATOMIC",
            "boxMap50": round(float(res.box.ap50[idx]), 4),
            "maskMap50": round(ap50, 4),
        })

    f1_curve = getattr(res.seg, "f1_curve", None)
    if f1_curve is None:
        f1_curve = getattr(res.box, "f1_curve", None)
    thresholds = calibrate_per_class_thresholds_from_curves(
        f1_curve=f1_curve,
        ap_class_index=res.seg.ap_class_index,
        manifest=manifest,
    )
    out_thresholds_path.parent.mkdir(parents=True, exist_ok=True)
    out_thresholds_path.write_text(json.dumps(thresholds, indent=2, sort_keys=True), encoding="utf-8")

    cm_matrix = getattr(getattr(res, "confusion_matrix", None), "matrix", None)
    top_confusions = extract_top_confusions(cm_matrix, manifest, top_k=10)

    strip_training_wrappers(weights_path, out_weights_path)

    return {
        "maskMap50": round(float(res.seg.map50), 4),
        "maskMap5095": round(float(res.seg.map), 4),
        "compositeMeanMap50": round(sum(comp_aps) / len(comp_aps), 4) if comp_aps else 0.0,
        "atomicMeanMap50": round(sum(atom_aps) / len(atom_aps), 4) if atom_aps else 0.0,
        "compositeEvaluatedCount": len(comp_aps),
        "atomicEvaluatedCount": len(atom_aps),
        "topConfusions": top_confusions,
        "perClass": per_class,
        "thresholdsPath": str(out_thresholds_path),
        "exportedWeightsPath": str(out_weights_path),
    }
