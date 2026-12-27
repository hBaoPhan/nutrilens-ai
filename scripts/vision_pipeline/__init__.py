"""
AR-NutriLens Vision Data Crawling, Auto-Segmentation (SAM 2.1),
Leakage-Free Rebalancing, and YOLO26s-seg Calibration Pipeline.
"""
from .manifest import ClassManifest, load_manifest, normalize_label_text

__all__ = [
    "ClassManifest",
    "load_manifest",
    "normalize_label_text",
]
