"""
Clean Multi-Source Data Ingestion & Auto-Segmentation Crawlers for AR-NutriLens YOLO26s-seg.

Fixes all 7 data-crawling flaws identified in the audit:
  1. VietFood67/57 (BBox-only + Human Face class):
     - Auto-strips 100% of human/face annotations
     - Filters corrupt/tiny/collage images
     - Converts GT bounding boxes -> crisp polygon masks via SAM 2.1 (`sam2.1_b.pt`)
       with strict Auto-QA Gate (area ratio + mask/GT bbox IoU + all-or-nothing per image)
     - Exports `qa_sam2_preview.jpg` visual audit grid
  2. Legacy 14-class raw polygon import:
     - Strictly strips `rfs_*`, `copypaste_plate_*`, `synth_atomic_*` to prevent train/val leakage
  3. MS-COCO 2017 (`instances_train2017.json`, NOT `val2017`):
     - Image-centric multi-label extraction (ALL target classes in an image written once -> zero
       duplicate images and zero cross-class missing-label conflicts)
     - Selects largest polygon by true `cv2.contourArea`, filters tiny background objects
     - Multi-threaded HTTP download with timeout + retries + OpenCV decode verification
  4. FoodSeg103:
     - Deterministic shuffle before capping
     - Never maps `potato (70)` to `SWEET_POTATO`
     - Optional OpenCLIP zero-shot semantic filter for ambiguous Eat Clean classes
       (`BOILED_EGG`, `CHICKEN_BREAST`, `PORK_GRILLED`, `SALMON_FILLET`)
  5. Custom Eat Clean / OpenImages / Roboflow ingestion (supports both polygon and bbox->SAM2).
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import random
import re
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .manifest import ClassManifest, normalize_label_text

logger = logging.getLogger("nutrilens-vision-pipeline")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
LEAKED_AUG_TOKENS = ("synth_atomic", "rfs_", "copypaste_plate")

# Official 68-class mapping (IDs 0..67) for VietFood67 (`thomasnguyen6868/vietfood68` & `nvhnam/FoodDetector` v2).
# Used automatically when the Kaggle mirror omits a top-level `data.yaml` / `classes.txt`.
VIETFOOD67_OFFICIAL_NAMES: Dict[int, str] = {
    0: "Banh canh (Vietnamese thick noodle soup)",
    1: "Banh chung (Square sticky rice cake)",
    2: "Banh cuon (Rolled rice pancake)",
    3: "Banh khot (Mini savory pancakes)",
    4: "Banh mi (Vietnamese baguette sandwich)",
    5: "Banh trang (Rice paper)",
    6: "Banh trang tron (Rice paper salad)",
    7: "Banh xeo (Vietnamese sizzling pancake)",
    8: "Bo kho (Beef stew)",
    9: "Bo la lot (Grilled beef wrapped in betel leaves)",
    10: "Bong cai (Cauliflower)",
    11: "Bun (Rice vermicelli)",
    12: "Bun bo Hue (Hue beef noodle soup)",
    13: "Bun cha (Grilled pork with vermicelli)",
    14: "Bun dau (Vermicelli with tofu)",
    15: "Bun mam (Fermented fish noodle soup)",
    16: "Bun rieu (Crab noodle soup)",
    17: "Ca (Fish)",
    18: "Ca chua (Tomato)",
    19: "Ca phao (Pickled eggplant)",
    20: "Ca rot (Carrot)",
    21: "Canh (Soup)",
    22: "Cha (Vietnamese pork roll)",
    23: "Cha gio (Spring rolls)",
    24: "Chanh (Lime)",
    25: "Com (Rice)",
    26: "Com tam (Broken rice)",
    27: "Con nguoi (Human)",
    28: "Cu kieu (Pickled scallion head)",
    29: "Cua (Crab)",
    30: "Dau hu (Tofu)",
    31: "Dua chua (Pickled vegetables)",
    32: "Dua leo (Cucumber)",
    33: "Goi cuon (Fresh spring rolls)",
    34: "Hamburger",
    35: "Heo quay (Roast pork)",
    36: "Hu tieu (Clear rice noodle soup)",
    37: "Kho qua thit (Stuffed bitter melon soup)",
    38: "Khoai tay chien (French fries)",
    39: "Lau (Hotpot)",
    40: "Long heo (Pork offal)",
    41: "Mi (Egg noodles)",
    42: "Muc (Squid)",
    43: "Nam (Mushroom)",
    44: "Oc (Snails)",
    45: "Ot chuong (Bell pepper)",
    46: "Pho (Vietnamese noodle soup)",
    47: "Pho mai (Cheese)",
    48: "Rau (Vegetables)",
    49: "Salad (Salad)",
    50: "Thit bo (Beef)",
    51: "Thit ga (Chicken)",
    52: "Thit heo (Pork)",
    53: "Thit kho (Braised pork)",
    54: "Thit nuong (Grilled meat)",
    55: "Tom (Shrimp)",
    56: "Trung (Egg)",
    57: "Xoi (Sticky rice)",
    58: "Banh beo (Vietnamese savory steamed rice cake)",
    59: "Cao lau (Cao lau noodles)",
    60: "Mi Quang (Quang-style noodles)",
    61: "Com chien duong chau (Yangzhou fried rice)",
    62: "Bun cha ca (Fish cake noodle soup)",
    63: "Com chien ga (Fried rice with chicken)",
    64: "Chao long (Pork organ congee)",
    65: "Nom hoa chuoi (Banana blossom salad)",
    66: "Nui xao bo (Stir-fried macaroni with beef)",
    67: "Sup cua (Crab soup)",
}


def is_leaked_augmented_filename(filename: str) -> bool:
    low = filename.lower()
    return any(tok in low for tok in LEAKED_AUG_TOKENS)


def bbox_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def write_yolo_polygon_label(label_path: Path, anns: Sequence[Tuple[int, Sequence[Tuple[float, float]]]]) -> None:
    lines = []
    for cid, pts in anns:
        if len(pts) < 3:
            continue
        flat = " ".join(f"{max(0.0, min(1.0, x)):.6f} {max(0.0, min(1.0, y)):.6f}" for x, y in pts)
        lines.append(f"{cid} {flat}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def mask_to_qa_polygon(
    binary_mask: np.ndarray,
    gt_bbox_xyxy: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    min_fill_ratio: float = 0.28,
    max_fill_ratio: float = 0.96,
    min_bbox_iou: float = 0.72,
    min_vertices: int = 6,
    max_vertices: int = 64,
) -> Optional[List[Tuple[float, float]]]:
    """
    Auto-QA Gate converting a binary mask (e.g. from SAM 2.1) into a clean normalized polygon.
    Rejects degenerate masks that bleed into the table background or miss too much of the GT box.
    """
    if binary_mask is None or binary_mask.size == 0:
        return None
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    if mask_u8.shape[0] != img_h or mask_u8.shape[1] != img_w:
        mask_u8 = cv2.resize(mask_u8, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    # Remove tiny isolated islands via morphological opening
    kernel = np.ones((3, 3), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_cnt = max(contours, key=cv2.contourArea)
    mask_area = float(cv2.contourArea(best_cnt))
    x1, y1, x2, y2 = gt_bbox_xyxy
    gt_area = max(1.0, (x2 - x1) * (y2 - y1))
    fill_ratio = mask_area / gt_area
    if fill_ratio < min_fill_ratio or fill_ratio > max_fill_ratio:
        return None

    mx, my, mw, mh = cv2.boundingRect(best_cnt)
    mask_bbox = (float(mx), float(my), float(mx + mw), float(my + mh))
    if bbox_iou_xyxy(mask_bbox, gt_bbox_xyxy) < min_bbox_iou:
        return None

    peri = cv2.arcLength(best_cnt, True)
    approx = cv2.approxPolyDP(best_cnt, 0.004 * peri, True)
    if len(approx) > max_vertices:
        approx = cv2.approxPolyDP(best_cnt, 0.008 * peri, True)
    if len(approx) > max_vertices:
        approx = cv2.approxPolyDP(best_cnt, 0.015 * peri, True)
    if len(approx) < min_vertices:
        # Fallback to finer tolerance if dish contour is very smooth/simple
        approx = cv2.approxPolyDP(best_cnt, 0.0015 * peri, True)
    if len(approx) < 4:
        return None

    return [
        (max(0.0, min(1.0, float(pt[0][0]) / img_w)), max(0.0, min(1.0, float(pt[0][1]) / img_h)))
        for pt in approx
    ]


def parse_vietfood_class_names(dataset_root: Path) -> Dict[int, str]:
    """
    Auto-discovers class ID -> label name mapping inside a VietFood67 / VietFood57 / Roboflow archive.
    Supports:
      - data.yaml (list or dict `names:`)
      - classes.txt / obj.names (one class per line)
      - class_names.py (Python list literal)
    """
    for yaml_cand in sorted(dataset_root.rglob("*.yaml")):
        text = yaml_cand.read_text(encoding="utf-8", errors="ignore")
        if "names:" not in text:
            continue
        names = _parse_names_from_yaml_text(text)
        if names:
            return names

    for txt_name in ("classes.txt", "obj.names", "labels.txt"):
        for cand in sorted(dataset_root.rglob(txt_name)):
            lines = [ln.strip() for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if lines:
                return {idx: name for idx, name in enumerate(lines)}

    for py_cand in sorted(dataset_root.rglob("class_names.py")):
        text = py_cand.read_text(encoding="utf-8", errors="ignore")
        quoted = re.findall(r"""['"]([^'"]+)['"]""", text)
        if len(quoted) >= 10:
            return {idx: name for idx, name in enumerate(quoted)}

    # Automatic fallback for VietFood67/VietFood68 Kaggle mirrors (`thomasnguyen6868/vietfood68`,
    # `dnsg196/vietfood68`) that ship `dataset/images/*` + `dataset/labels/*` without a data.yaml.
    root_hint = str(dataset_root).lower()
    if any(tok in root_hint for tok in ("vietfood68", "vietfood67", "vietfood57")):
        print("ℹ️ No data.yaml found in VietFood archive — using official 68-class VietFood67 mapping (IDs 0..67).")
        return dict(VIETFOOD67_OFFICIAL_NAMES)

    # Probe sample YOLO .txt label files to check if IDs match the 68-class VietFood67 range
    sample_cids: set[int] = set()
    for lbl_cand in sorted(dataset_root.rglob("*.txt"))[:300]:
        if "labels" not in lbl_cand.parts:
            continue
        for raw_line in lbl_cand.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw_line.strip().split()
            if len(parts) >= 5 and parts[0].isdigit():
                sample_cids.add(int(parts[0]))
    if sample_cids and max(sample_cids) <= 67 and max(sample_cids) >= 30:
        print(
            f"ℹ️ Auto-detected YAML-less VietFood67 labels (max_cid={max(sample_cids)}) — "
            "using official 68-class VietFood67 mapping."
        )
        return dict(VIETFOOD67_OFFICIAL_NAMES)

    return {}


def _parse_names_from_yaml_text(yaml_text: str) -> Dict[int, str]:
    """Lightweight YAML `names:` parser that requires zero external PyYAML dependency."""
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(yaml_text)
        if isinstance(parsed, dict) and "names" in parsed:
            raw_names = parsed["names"]
            if isinstance(raw_names, list):
                return {i: str(v) for i, v in enumerate(raw_names)}
            if isinstance(raw_names, dict):
                return {int(k): str(v) for k, v in raw_names.items()}
    except Exception:
        pass

    # Fallback regex parser for simple `names: ['a', 'b']` or block dict `  0: Foo`
    inline_match = re.search(r"names:\s*\[([^\]]+)\]", yaml_text, flags=re.DOTALL)
    if inline_match:
        items = re.findall(r"""['"]([^'"]+)['"]""", inline_match.group(1))
        if items:
            return {i: name for i, name in enumerate(items)}

    names: Dict[int, str] = {}
    in_names = False
    for line in yaml_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            continue
        if in_names:
            if not stripped or stripped.startswith("#"):
                continue
            if not line.startswith((" ", "\t", "-")):
                break
            m_dict = re.match(r"^(\d+)\s*:\s*['\"]?(.+?)['\"]?\s*$", stripped)
            if m_dict:
                names[int(m_dict.group(1))] = m_dict.group(2).strip()
                continue
            m_list = re.match(r"^-\s*['\"]?(.+?)['\"]?\s*$", stripped)
            if m_list:
                names[len(names)] = m_list.group(1).strip()
    return names


def parse_yolo_or_voc_boxes(
    label_path: Path,
    img_w: int,
    img_h: int,
    source_id_to_name: Optional[Dict[int, str]] = None,
) -> List[Tuple[str, Tuple[float, float, float, float], Optional[List[Tuple[float, float]]]]]:
    """
    Parses a label file into [(raw_label_name, (x1, y1, x2, y2), optional_norm_polygon), ...].
    Supports:
      - YOLO 5-column bbox `.txt`
      - YOLO polygon `.txt` (returns both bbox and polygon)
      - Pascal VOC `.xml`
    """
    results: List[Tuple[str, Tuple[float, float, float, float], Optional[List[Tuple[float, float]]]]] = []
    if not label_path.is_file():
        return results

    if label_path.suffix.lower() == ".xml":
        try:
            tree = ET.parse(str(label_path))
            root = tree.getroot()
            for obj in root.findall("object"):
                name = (obj.findtext("name") or "").strip()
                bnd = obj.find("bndbox")
                if not name or bnd is None:
                    continue
                x1 = max(0.0, min(float(img_w), float(bnd.findtext("xmin") or 0)))
                y1 = max(0.0, min(float(img_h), float(bnd.findtext("ymin") or 0)))
                x2 = max(0.0, min(float(img_w), float(bnd.findtext("xmax") or 0)))
                y2 = max(0.0, min(float(img_h), float(bnd.findtext("ymax") or 0)))
                if x2 - x1 >= 8 and y2 - y1 >= 8:
                    results.append((name, (x1, y1, x2, y2), None))
        except Exception:
            return []
        return results

    for raw_line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            src_cid = int(parts[0])
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue

        raw_name = source_id_to_name.get(src_cid, str(src_cid)) if source_id_to_name else str(src_cid)
        if len(vals) == 4:
            xc, yc, bw, bh = vals
            x1 = max(0.0, (xc - bw / 2.0) * img_w)
            y1 = max(0.0, (yc - bh / 2.0) * img_h)
            x2 = min(float(img_w), (xc + bw / 2.0) * img_w)
            y2 = min(float(img_h), (yc + bh / 2.0) * img_h)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                results.append((raw_name, (x1, y1, x2, y2), None))
        elif len(vals) >= 6:
            if len(vals) % 2 != 0:
                vals = vals[:-1]
            pts = [
                (max(0.0, min(1.0, vals[i])), max(0.0, min(1.0, vals[i + 1])))
                for i in range(0, len(vals), 2)
            ]
            if len(pts) < 3:
                continue
            xs = [p[0] * img_w for p in pts]
            ys = [p[1] * img_h for p in pts]
            bbox = (min(xs), min(ys), max(xs), max(ys))
            if bbox[2] - bbox[0] >= 8 and bbox[3] - bbox[1] >= 8:
                results.append((raw_name, bbox, pts))

    return results


def _find_matching_label_path(img_path: Path) -> Optional[Path]:
    """
    Locates a YOLO .txt or Pascal VOC .xml label matching an image path.
    Supports both standard YOLO directory layouts:
      - Layout 1 (Roboflow):    <split>/images/<stem>.jpg  -> <split>/labels/<stem>.txt
      - Layout 2 (Ultralytics): images/<split>/<stem>.jpg  -> labels/<split>/<stem>.txt
    """
    parent = img_path.parent
    candidates: List[Path] = [
        img_path.with_suffix(".txt"),
        img_path.with_suffix(".xml"),
    ]
    if parent.name.lower() == "images":
        lbl_dir = parent.parent / "labels"
        ann_dir = parent.parent / "annotations"
        candidates.extend([
            lbl_dir / f"{img_path.stem}.txt",
            ann_dir / f"{img_path.stem}.xml",
        ])

    # Layout 2 (VietFood67 on Kaggle): .../images/<split>/<stem>.jpg -> .../labels/<split>/<stem>.txt
    parts = list(img_path.parts)
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx].lower() == "images":
            lbl_parts = list(parts)
            lbl_parts[idx] = "labels"
            candidates.append(Path(*lbl_parts).with_suffix(".txt"))
            ann_parts = list(parts)
            ann_parts[idx] = "annotations"
            candidates.append(Path(*ann_parts).with_suffix(".xml"))
            break

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _render_qa_preview_grid(
    samples: List[Tuple[np.ndarray, List[Tuple[str, Tuple[float, float, float, float], List[Tuple[float, float]]]]]],
    out_path: Path,
    cols: int = 5,
    cell_size: int = 320,
) -> None:
    """Renders a visual QA inspection grid (yellow GT box + green SAM2 polygon + class label)."""
    if not samples:
        return
    cols = max(1, min(cols, len(samples)))
    rows = (len(samples) + cols - 1) // cols
    grid = np.full((rows * cell_size, cols * cell_size, 3), 24, dtype=np.uint8)
    for idx, (img, items) in enumerate(samples):
        r, c = divmod(idx, cols)
        h, w = img.shape[:2]
        canvas = img.copy()
        for label_txt, (x1, y1, x2, y2), norm_poly in items:
            cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 255), 2)
            abs_pts = np.array([[int(px * w), int(py * h)] for px, py in norm_poly], dtype=np.int32)
            if len(abs_pts) >= 3:
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [abs_pts], (40, 220, 90))
                canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
                cv2.polylines(canvas, [abs_pts], True, (40, 240, 90), 2)
            cv2.putText(
                canvas,
                label_txt[:18],
                (max(4, int(x1)), max(18, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        resized = cv2.resize(canvas, (cell_size, cell_size), interpolation=cv2.INTER_AREA)
        grid[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size] = resized
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def ingest_vietfood67_with_sam2(
    vietfood_root: Path,
    out_raw_dir: Path,
    manifest: ClassManifest,
    sam_weights: str = "sam2.1_b.pt",
    max_images_per_class: int = 450,
    min_img_side: int = 256,
    max_aspect_ratio: float = 2.5,
    max_boxes_per_image: int = 8,
    sam_predictor: Optional[Callable[[np.ndarray, List[Tuple[float, float, float, float]]], List[Optional[np.ndarray]]]] = None,
    qa_preview_path: Optional[Path] = None,
    source_names_override: Optional[Dict[int, str]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Ingests VietFood67 / VietFood57 (BBox detection dataset) into clean YOLO polygon segmentation:
      - Auto-discovers class names (with automatic fallback to official 68-class VietFood67 map)
      - Strips 100% of human/face labels (e.g. class 27 `Con nguoi (Human)`)
      - Pre-filters labels BEFORE reading JPEGs (5x faster on 26GB Kaggle datasets!)
      - Filters tiny / corrupt / collage / cluttered images
      - Runs SAM 2.1 Box-Prompted Auto-Segmentation + Auto-QA Gate (all-or-nothing per image)
      - Optionally writes a visual QA preview collage (`qa_sam2_preview.jpg`)
    """
    source_names = dict(source_names_override) if source_names_override else parse_vietfood_class_names(vietfood_root)
    if not source_names:
        raise RuntimeError(f"Could not find data.yaml / classes.txt inside {vietfood_root}")

    # Map source IDs -> manifest target IDs (logging dropped & unmapped classes transparently)
    dropped_src: List[str] = []
    unmapped_src: List[str] = []
    mapped_src: Dict[str, int] = {}
    src_cid_to_target: Dict[int, int] = {}
    dropped_src_cids: set[int] = set()
    for src_cid, raw_name in sorted(source_names.items()):
        if manifest.is_dropped_vietfood_label(raw_name):
            dropped_src.append(raw_name)
            dropped_src_cids.add(int(src_cid))
            continue
        target_cid = manifest.resolve_vietfood_label(raw_name)
        if target_cid is not None:
            mapped_src[raw_name] = target_cid
            src_cid_to_target[int(src_cid)] = target_cid
        else:
            unmapped_src.append(raw_name)

    all_mapped_targets = set(src_cid_to_target.values())

    # Scan candidate images across splits
    all_imgs = [
        p for p in sorted(vietfood_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_leaked_augmented_filename(p.name)
    ]
    rng = random.Random(seed)
    rng.shuffle(all_imgs)
    print(f"🔎 Scanning {len(all_imgs)} images in {vietfood_root} (mapped {len(mapped_src)}/{len(source_names)} source classes)...")

    candidates: List[Dict[str, Any]] = []
    stats = Counter()
    pre_cap_counts = Counter()

    for img_path in all_imgs:
        if all_mapped_targets and all(pre_cap_counts[tc] >= max_images_per_class for tc in all_mapped_targets):
            break

        lbl_path = _find_matching_label_path(img_path)
        if lbl_path is None:
            stats["skipped_no_label"] += 1
            continue

        # Fast pre-filter on lightweight YOLO .txt BEFORE decoding large JPEG bytes from disk!
        if lbl_path.suffix.lower() == ".txt":
            raw_lines = lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            quick_targets: set[int] = set()
            quick_boxes = 0
            for ln in raw_lines:
                p0 = ln.strip().split()
                if len(p0) < 5:
                    continue
                try:
                    scid = int(p0[0])
                except ValueError:
                    continue
                if scid in dropped_src_cids:
                    stats["stripped_human_face_boxes"] += 1
                    continue
                tcid = src_cid_to_target.get(scid)
                if tcid is not None:
                    quick_targets.add(tcid)
                    quick_boxes += 1
            if not quick_targets:
                stats["skipped_only_face_or_unmapped"] += 1
                continue
            if quick_boxes > max_boxes_per_image:
                stats["skipped_too_cluttered"] += 1
                continue
            if not any(pre_cap_counts[tc] < max_images_per_class for tc in quick_targets):
                stats["skipped_over_precap"] += 1
                continue

        img = cv2.imread(str(img_path))
        if img is None:
            stats["skipped_corrupt"] += 1
            continue
        h, w = img.shape[:2]
        if min(h, w) < min_img_side:
            stats["skipped_tiny"] += 1
            continue
        if max(h, w) / float(max(1, min(h, w))) > max_aspect_ratio:
            stats["skipped_collage_aspect"] += 1
            continue

        parsed_items = parse_yolo_or_voc_boxes(lbl_path, w, h, source_id_to_name=source_names)
        if not parsed_items:
            stats["skipped_empty_label"] += 1
            continue

        mapped_boxes: List[Tuple[int, Tuple[float, float, float, float], Optional[List[Tuple[float, float]]]]] = []
        has_unmapped_food = False
        for raw_name, bbox, existing_poly in parsed_items:
            if manifest.is_dropped_vietfood_label(raw_name):
                if lbl_path.suffix.lower() != ".txt":
                    stats["stripped_human_face_boxes"] += 1
                continue
            target_cid = manifest.resolve_vietfood_label(raw_name)
            if target_cid is None:
                has_unmapped_food = True
                continue
            mapped_boxes.append((target_cid, bbox, existing_poly))

        if not mapped_boxes:
            stats["skipped_only_face_or_unmapped"] += 1
            continue
        if len(mapped_boxes) > max_boxes_per_image:
            stats["skipped_too_cluttered"] += 1
            continue
        # Only keep if at least one class in this image still needs pre-SAM2 candidates
        target_cids = {cid for cid, _, _ in mapped_boxes}
        if not any(pre_cap_counts[cid] < max_images_per_class for cid in target_cids):
            stats["skipped_over_precap"] += 1
            continue

        for cid in target_cids:
            pre_cap_counts[cid] += 1
        candidates.append({
            "img_path": img_path,
            "w": w,
            "h": h,
            "boxes": mapped_boxes,
            "has_unmapped_food": has_unmapped_food,
        })

    print(f"🎯 Selected {len(candidates)} candidate images for SAM 2.1 auto-segmentation...")

    # Initialize SAM 2.1 predictor lazily only when bbox-only items exist
    need_sam = any(poly is None for cand in candidates for _, _, poly in cand["boxes"])
    if need_sam and sam_predictor is None:
        from ultralytics import SAM  # type: ignore

        sam_model = SAM(sam_weights)

        def _ultralytics_sam2_predict(img_bgr: np.ndarray, bboxes: List[Tuple[float, float, float, float]]) -> List[Optional[np.ndarray]]:
            if not bboxes:
                return []
            res = sam_model.predict(img_bgr, bboxes=[list(b) for b in bboxes], verbose=False)
            if not res or res[0].masks is None:
                return [None] * len(bboxes)
            masks_arr = res[0].masks.data.cpu().numpy()
            out: List[Optional[np.ndarray]] = []
            for idx in range(len(bboxes)):
                out.append(masks_arr[idx] if idx < len(masks_arr) else None)
            return out

        sam_predictor = _ultralytics_sam2_predict

    img_out = out_raw_dir / "train" / "images"
    lbl_out = out_raw_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    saved_counts = Counter()
    qa_preview_samples = []

    for idx, cand in enumerate(candidates):
        if idx > 0 and idx % 500 == 0:
            print(f"   ... SAM 2.1 progress: {idx}/{len(candidates)} processed | saved={stats['saved_images']} | qa_rejected={stats['rejected_sam2_qa']}")
        img = cv2.imread(str(cand["img_path"]))
        if img is None:
            continue
        w, h = cand["w"], cand["h"]
        boxes = cand["boxes"]

        # Predict SAM2 masks for all bbox-only annotations in this image in one batched call
        need_indices = [i for i, (_, _, poly) in enumerate(boxes) if poly is None]
        sam_masks: Dict[int, Optional[np.ndarray]] = {}
        if need_indices and sam_predictor is not None:
            prompt_bboxes = [boxes[i][1] for i in need_indices]
            preds = sam_predictor(img, prompt_bboxes)
            for pos, i in enumerate(need_indices):
                sam_masks[i] = preds[pos] if pos < len(preds) else None

        final_anns: List[Tuple[int, List[Tuple[float, float]]]] = []
        preview_items = []
        image_qa_failed = False

        for i, (target_cid, bbox, existing_poly) in enumerate(boxes):
            if existing_poly is not None:
                poly = existing_poly
            else:
                poly = mask_to_qa_polygon(sam_masks.get(i), bbox, w, h)
                if poly is None:
                    image_qa_failed = True
                    stats["rejected_sam2_qa"] += 1
                    break
            final_anns.append((target_cid, poly))
            preview_items.append((manifest.by_id[target_cid].food_code, bbox, poly))

        # All-or-nothing per image to avoid internal missing-label noise
        if image_qa_failed or not final_anns:
            continue

        stem = f"vf67_{idx:05d}_{cand['img_path'].stem[:32]}"
        cv2.imwrite(str(img_out / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_yolo_polygon_label(lbl_out / f"{stem}.txt", final_anns)
        for cid, _ in final_anns:
            saved_counts[cid] += 1
        stats["saved_images"] += 1

        if qa_preview_path is not None and len(qa_preview_samples) < 30 and (idx % max(1, len(candidates) // 30) == 0):
            qa_preview_samples.append((img, preview_items))

    if qa_preview_path is not None and qa_preview_samples:
        _render_qa_preview_grid(qa_preview_samples[:30], qa_preview_path)

    return {
        "source_classes_found": len(source_names),
        "mapped_source_classes": len(mapped_src),
        "dropped_human_classes": dropped_src,
        "unmapped_source_classes": unmapped_src,
        "stats": dict(stats),
        "saved_instances_per_class": dict(sorted(saved_counts.items())),
    }


def ingest_legacy_raw_polygons(
    legacy_root: Path,
    out_raw_dir: Path,
    manifest: ClassManifest,
) -> Dict[str, Any]:
    """
    Safely imports ONLY genuine un-augmented polygon samples from the legacy 30-class dataset,
    explicitly stripping `rfs_*`, `copypaste_plate_*`, and `synth_atomic_*` to eliminate leakage!
    """
    img_out = out_raw_dir / "train" / "images"
    lbl_out = out_raw_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    saved_counts = Counter()

    for img_path in sorted(legacy_root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        if is_leaked_augmented_filename(img_path.name):
            stats["stripped_leaked_augmented"] += 1
            continue
        lbl_path = _find_matching_label_path(img_path)
        if lbl_path is None:
            continue

        anns: List[Tuple[int, List[Tuple[float, float]]]] = []
        for raw_line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 7:
                continue
            try:
                old_cid = int(parts[0])
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                continue
            new_cid = manifest.resolve_legacy_30_id(old_cid)
            if new_cid is None:
                continue
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            pts = [
                (max(0.0, min(1.0, coords[i])), max(0.0, min(1.0, coords[i + 1])))
                for i in range(0, len(coords), 2)
            ]
            if len(pts) >= 3:
                anns.append((new_cid, pts))

        if not anns:
            continue

        stem = f"legacy14_{stats['saved_images']:05d}_{img_path.stem[:32]}"
        shutil.copy2(img_path, img_out / f"{stem}{img_path.suffix.lower()}")
        write_yolo_polygon_label(lbl_out / f"{stem}.txt", anns)
        for cid, _ in anns:
            saved_counts[cid] += 1
        stats["saved_images"] += 1

    return {
        "stats": dict(stats),
        "saved_instances_per_class": dict(sorted(saved_counts.items())),
    }


def _select_largest_coco_polygon(segs: Any) -> Optional[List[float]]:
    """Selects the polygon with the largest true pixel area (NOT vertex count `len`)."""
    if not isinstance(segs, list) or not segs:
        return None
    best_poly = None
    best_area = -1.0
    for poly in segs:
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        area = float(cv2.contourArea(pts))
        if area > best_area:
            best_area = area
            best_poly = poly
    return best_poly


def _download_image_verified(url: str, dest_path: Path, timeout: float = 10.0, retries: int = 2) -> bool:
    """Downloads an image with timeout + retries and verifies it decodes cleanly via OpenCV."""
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return True
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AR-NutriLens-DatasetBuilder/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or min(img.shape[:2]) < 128:
                continue
            dest_path.write_bytes(raw_bytes)
            return True
        except Exception:
            if attempt >= retries:
                return False
    return False


def crawl_coco_train2017_multilabel(
    instances_json_path: Path,
    out_raw_dir: Path,
    manifest: ClassManifest,
    max_images_per_class: int = 220,
    max_polys_per_image: int = 5,
    min_area_ratio: float = 0.015,
    max_workers: int = 16,
    downloader: Optional[Callable[[str, Path], bool]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Image-Centric Multi-Label MS-COCO 2017 crawler (designed for `instances_train2017.json`):
      - Groups by `image_id` first so every downloaded image exports ALL matching target classes
        together into ONE label file (`coco_{image_id:012d}.txt`) -> zero duplicates, zero
        cross-class missing-label conflicts!
      - Picks largest polygon per object via true `cv2.contourArea`
      - Rejects tiny background fruit/veg (`area_ratio < min_area_ratio`)
      - Multi-threaded download with timeout, retry, and OpenCV decode verification
    """
    raw_coco = json.loads(instances_json_path.read_text(encoding="utf-8"))
    target_name_to_cid = {k.strip().lower(): v for k, v in manifest.coco_to_id.items()}
    coco_cat_to_target: Dict[int, int] = {}
    for cat in raw_coco.get("categories", []):
        cname = str(cat.get("name", "")).strip().lower()
        if cname in target_name_to_cid:
            coco_cat_to_target[int(cat["id"])] = target_name_to_cid[cname]

    images_by_id: Dict[int, Dict[str, Any]] = {
        int(im["id"]): im for im in raw_coco.get("images", [])
    }
    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in raw_coco.get("annotations", []):
        if ann.get("iscrowd"):
            continue
        cid = int(ann.get("category_id", -1))
        if cid in coco_cat_to_target:
            anns_by_img[int(ann["image_id"])].append(ann)

    rng = random.Random(seed)
    ordered_img_ids = sorted(anns_by_img.keys())
    rng.shuffle(ordered_img_ids)

    selected_jobs: List[Dict[str, Any]] = []
    class_img_counts = Counter()

    for img_id in ordered_img_ids:
        if all(class_img_counts[tcid] >= max_images_per_class for tcid in manifest.coco_to_id.values()):
            break
        info = images_by_id.get(img_id)
        if not info:
            continue
        w, h = int(info["width"]), int(info["height"])
        if min(w, h) < 200:
            continue
        img_area = float(w * h)

        # Fetch ALL target-category annotations in this image simultaneously (prevents missing labels!)
        anns = anns_by_img[img_id]
        yolo_anns: List[Tuple[int, List[Tuple[float, float]]]] = []
        present_targets: set[int] = set()

        for ann in anns:
            if float(ann.get("area", 0.0)) / img_area < min_area_ratio:
                continue
            best_poly = _select_largest_coco_polygon(ann.get("segmentation"))
            if best_poly is None:
                continue
            target_cid = coco_cat_to_target[int(ann["category_id"])]
            pts = [
                (max(0.0, min(1.0, best_poly[i] / float(w))), max(0.0, min(1.0, best_poly[i + 1] / float(h))))
                for i in range(0, len(best_poly), 2)
            ]
            if len(pts) >= 3:
                yolo_anns.append((target_cid, pts))
                present_targets.add(target_cid)

        if not yolo_anns or len(yolo_anns) > max_polys_per_image:
            continue
        if not any(class_img_counts[tcid] < max_images_per_class for tcid in present_targets):
            continue

        for tcid in present_targets:
            class_img_counts[tcid] += 1
        selected_jobs.append({
            "img_id": img_id,
            "url": info["coco_url"],
            "anns": yolo_anns,
        })

    img_out = out_raw_dir / "train" / "images"
    lbl_out = out_raw_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    dl_fn = downloader if downloader is not None else _download_image_verified
    saved_instances = Counter()
    saved_images = 0
    failed_downloads = 0

    def _process_job(job: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        stem = f"coco_{job['img_id']:012d}"
        dest_img = img_out / f"{stem}.jpg"
        ok = dl_fn(job["url"], dest_img)
        if ok:
            write_yolo_polygon_label(lbl_out / f"{stem}.txt", job["anns"])
        return ok, job

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for ok, job in pool.map(_process_job, selected_jobs):
            if ok:
                saved_images += 1
                for cid, _ in job["anns"]:
                    saved_instances[cid] += 1
            else:
                failed_downloads += 1

    return {
        "saved_images": saved_images,
        "failed_downloads": failed_downloads,
        "saved_instances_per_class": dict(sorted(saved_instances.items())),
    }


class ClipSemanticFilter:
    """
    Lightweight OpenCLIP zero-shot semantic filter to strip preparation-style noise from FoodSeg103
    (e.g. removes fried chicken wings from CHICKEN_BREAST, scrambled eggs from BOILED_EGG).
    """

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k") -> None:
        import open_clip  # type: ignore
        import torch
        from PIL import Image

        self._torch = torch
        self._PIL_Image = Image
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self._text_cache: Dict[Tuple[str, ...], Any] = {}

    def _encode_prompts(self, prompts: Sequence[str]):
        key = tuple(prompts)
        if key not in self._text_cache:
            with self._torch.no_grad():
                tokens = self.tokenizer(list(prompts)).to(self.device)
                feats = self.model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                self._text_cache[key] = feats
        return self._text_cache[key]

    def passes(self, crop_bgr: np.ndarray, filter_spec: Dict[str, Any]) -> bool:
        if crop_bgr is None or min(crop_bgr.shape[:2]) < 24:
            return False
        pos_prompts = filter_spec.get("positivePrompts", [])
        neg_prompts = filter_spec.get("negativePrompts", [])
        min_margin = float(filter_spec.get("minMargin", 0.015))
        if not pos_prompts or not neg_prompts:
            return True

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = self._PIL_Image.fromarray(rgb)
        tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        pos_feats = self._encode_prompts(pos_prompts)
        neg_feats = self._encode_prompts(neg_prompts)
        with self._torch.no_grad():
            img_feat = self.model.encode_image(tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            pos_score = float((img_feat @ pos_feats.T).max().item())
            neg_score = float((img_feat @ neg_feats.T).max().item())
        return (pos_score - neg_score) >= min_margin


def crawl_foodseg103_filtered(
    out_raw_dir: Path,
    manifest: ClassManifest,
    max_instances_per_class: int = 320,
    min_area_ratio: float = 0.006,
    max_contours_per_class_in_img: int = 4,
    enable_clip_filter: bool = True,
    clip_filter: Optional[Any] = None,
    dataset_rows: Optional[Iterable[Tuple[str, int, Any, np.ndarray]]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Crawls EduardoPacheco/FoodSeg103 with:
      - Verified FoodSeg103 IDs from ClassManifest (never maps `potato` -> `SWEET_POTATO`)
      - Deterministic shuffle before capping
      - Optional OpenCLIP semantic filter on ambiguous Eat Clean classes (all-or-nothing per image)
    """
    if dataset_rows is None:
        from datasets import load_dataset  # type: ignore

        fs_ds = load_dataset("EduardoPacheco/FoodSeg103")
        rows_materialized = []
        for split_name in fs_ds.keys():
            split_data = fs_ds[split_name]
            for idx in range(len(split_data)):
                rows_materialized.append((split_name, idx, split_data))
        rng = random.Random(seed)
        rng.shuffle(rows_materialized)

        def _row_iter():
            for split_name, idx, split_data in rows_materialized:
                row = split_data[idx]
                pil_img = row["image"].convert("RGB")
                img_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
                lbl_arr = np.asarray(row["label"])
                yield split_name, idx, img_bgr, lbl_arr

        row_stream = _row_iter()
    else:
        row_stream = dataset_rows

    if enable_clip_filter and clip_filter is None:
        try:
            clip_filter = ClipSemanticFilter()
        except Exception as exc:
            logger.warning("OpenCLIP unavailable (%s); continuing FoodSeg103 without semantic filter.", exc)
            clip_filter = None

    img_out = out_raw_dir / "train" / "images"
    lbl_out = out_raw_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    kernel = np.ones((3, 3), np.uint8)
    fs_map = manifest.foodseg_to_id
    all_target_cids = sorted(set(fs_map.values()))
    inst_counts = Counter()
    stats = Counter()

    for split_name, idx, img_bgr, lbl_arr in row_stream:
        if all(inst_counts[tcid] >= max_instances_per_class for tcid in all_target_cids):
            break
        if lbl_arr.ndim == 3:
            lbl_arr = lbl_arr[:, :, 0]
        present_fids = [int(v) for v in np.unique(lbl_arr) if int(v) in fs_map]
        if not present_fids:
            continue
        if not any(inst_counts[fs_map[fid]] < max_instances_per_class for fid in present_fids):
            continue

        h, w = img_bgr.shape[:2]
        if min(h, w) < 200:
            continue
        if lbl_arr.shape[:2] != (h, w):
            lbl_arr = cv2.resize(lbl_arr, (w, h), interpolation=cv2.INTER_NEAREST)

        min_area = h * w * min_area_ratio
        yolo_anns: List[Tuple[int, List[Tuple[float, float]]]] = []
        semantic_rejected = False

        for fid in present_fids:
            tcid = fs_map[fid]
            bin_mask = ((lbl_arr == fid).astype(np.uint8) * 255)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_contours_per_class_in_img]

            filter_spec = manifest.clip_filters_by_id.get(tcid)
            for cnt in contours:
                if cv2.contourArea(cnt) < min_area:
                    continue
                if enable_clip_filter and clip_filter is not None and filter_spec is not None:
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    pad = int(0.08 * max(bw, bh))
                    x1, y1 = max(0, bx - pad), max(0, by - pad)
                    x2, y2 = min(w, bx + bw + pad), min(h, by + bh + pad)
                    if not clip_filter.passes(img_bgr[y1:y2, x1:x2], filter_spec):
                        semantic_rejected = True
                        stats[f"clip_rejected_{manifest.by_id[tcid].food_code}"] += 1
                        break
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.005 * peri, True)
                if len(approx) < 3:
                    continue
                pts = [
                    (max(0.0, min(1.0, float(pt[0][0]) / w)), max(0.0, min(1.0, float(pt[0][1]) / h)))
                    for pt in approx
                ]
                yolo_anns.append((tcid, pts))

            if semantic_rejected:
                break

        if semantic_rejected or not yolo_anns:
            continue

        stem = f"fs103_{split_name}_{idx:05d}"
        cv2.imwrite(str(img_out / f"{stem}.jpg"), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_yolo_polygon_label(lbl_out / f"{stem}.txt", yolo_anns)
        for cid, _ in yolo_anns:
            inst_counts[cid] += 1
        stats["saved_images"] += 1

    return {
        "stats": dict(stats),
        "saved_instances_per_class": dict(sorted(inst_counts.items())),
    }


def ingest_custom_eatclean_folder(
    custom_root: Path,
    out_raw_dir: Path,
    manifest: ClassManifest,
    sam_weights: str = "sam2.1_b.pt",
    sam_predictor: Optional[Callable[[np.ndarray, List[Tuple[float, float, float, float]]], List[Optional[np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """
    Imports extra Eat Clean datasets (e.g. Roboflow Sweet Potato / Yogurt / Coconut / Oatmeal
    or OpenImages bbox exports). Automatically detects whether labels are polygons or boxes,
    running bbox-only exports through the SAM 2.1 QA Gate seamlessly.
    """
    return ingest_vietfood67_with_sam2(
        vietfood_root=custom_root,
        out_raw_dir=out_raw_dir,
        manifest=manifest,
        sam_weights=sam_weights,
        max_images_per_class=450,
        sam_predictor=sam_predictor,
    )
