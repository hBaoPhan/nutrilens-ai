"""
Single Source of Truth loader & alias resolver for AR-NutriLens Vision classes.
Handles VietFood57/VietFood67 bilingual labels (e.g. 'Bún bò Huế (Spicy beef noodle soup)'),
COCO categories, FoodSeg103 category IDs, and dynamic expansion if full VietFood67 mode is enabled.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_MANIFEST_PATH = Path(__file__).with_name("class_manifest.json")


def normalize_label_text(raw: str) -> str:
    """
    Normalizes Vietnamese or bilingual labels into clean lowercase ASCII keys:
      'Bún bò Huế (Spicy beef noodle soup)' -> 'bun bo hue'
      'Đậu hũ (Tofu)'                       -> 'dau hu'
    Also strips parenthetical English glosses when matching primary Vietnamese names.
    """
    if not raw:
        return ""
    text = str(raw).strip()
    # Replace Vietnamese d-stroke before NFKD decomposition
    text = text.replace("đ", "d").replace("Đ", "D")
    # Remove parenthetical suffix if present (keep primary dish name)
    no_paren = re.sub(r"\s*\([^)]*\)", "", text).strip()
    target = no_paren if no_paren else text
    decomposed = unicodedata.normalize("NFKD", target)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", ascii_only).strip()
    return cleaned


def extract_paren_label_text(raw: str) -> str:
    """Extracts and normalizes the parenthetical English gloss, if present."""
    if not raw:
        return ""
    match = re.search(r"\(([^)]+)\)", str(raw))
    if not match:
        return ""
    return normalize_label_text(match.group(1))


@dataclass(frozen=True)
class ClassSpec:
    id: int
    food_code: str
    display_name_vi: str
    food_type: str
    category: str
    shape_prior: Tuple[float, float, float]
    nutrition: Dict[str, float]
    vietfood_aliases: Tuple[str, ...]
    coco_category: Optional[str] = None
    foodseg_ids: Tuple[int, ...] = ()
    clip_filter: Optional[Dict[str, Any]] = None


class ClassManifest:
    """Loaded taxonomy with fast lookup tables for VietFood67, COCO, and FoodSeg103."""

    def __init__(self, raw_data: Dict[str, Any]) -> None:
        self.version: str = str(raw_data.get("version", "2.0.0"))
        self.profile: str = str(raw_data.get("profile", "curated_58_vietfood67_eatclean"))
        self.composite_end_id: int = int(raw_data["compositeEndId"])
        self.drop_vietfood_labels: Set[str] = {
            normalize_label_text(lbl) for lbl in raw_data.get("dropVietfoodLabels", [])
        }

        specs: List[ClassSpec] = []
        for entry in sorted(raw_data["classes"], key=lambda x: int(x["id"])):
            sp = entry["shapePrior"]
            specs.append(
                ClassSpec(
                    id=int(entry["id"]),
                    food_code=str(entry["foodCode"]).strip().upper(),
                    display_name_vi=str(entry["displayNameVi"]).strip(),
                    food_type=str(entry["foodType"]).strip().upper(),
                    category=str(entry["category"]).strip(),
                    shape_prior=(float(sp[0]), float(sp[1]), float(sp[2])),
                    nutrition={k: float(v) for k, v in entry.get("nutrition", {}).items()},
                    vietfood_aliases=tuple(
                        normalize_label_text(a) for a in entry.get("vietfoodAliases", []) if a
                    ),
                    coco_category=entry.get("cocoCategory"),
                    foodseg_ids=tuple(int(i) for i in entry.get("foodsegIds", [])),
                    clip_filter=entry.get("clipFilter"),
                )
            )

        # Validate contiguous IDs 0..nc-1 and composite/atomic partitioning
        expected_ids = list(range(len(specs)))
        actual_ids = [s.id for s in specs]
        if actual_ids != expected_ids:
            raise ValueError(f"Class IDs must be contiguous 0..{len(specs)-1}, got {actual_ids}")
        for s in specs:
            if s.id < self.composite_end_id and s.food_type != "COMPOSITE_DISH":
                raise ValueError(f"Class {s.id}:{s.food_code} is < compositeEndId but foodType={s.food_type}")
            if s.id >= self.composite_end_id and s.food_type != "ATOMIC_INGREDIENT":
                raise ValueError(f"Class {s.id}:{s.food_code} is >= compositeEndId but foodType={s.food_type}")

        self.specs: List[ClassSpec] = specs
        self.by_id: Dict[int, ClassSpec] = {s.id: s for s in specs}
        self.by_code: Dict[str, ClassSpec] = {s.food_code: s for s in specs}

        self.vietfood_alias_to_id: Dict[str, int] = {}
        self.coco_to_id: Dict[str, int] = {}
        self.foodseg_to_id: Dict[int, int] = {}
        self.clip_filters_by_id: Dict[int, Dict[str, Any]] = {}

        for s in specs:
            self.vietfood_alias_to_id[normalize_label_text(s.food_code.replace("_", " "))] = s.id
            for alias in s.vietfood_aliases:
                if alias:
                    self.vietfood_alias_to_id[alias] = s.id
            if s.coco_category:
                self.coco_to_id[s.coco_category.strip().lower()] = s.id
            for fsid in s.foodseg_ids:
                self.foodseg_to_id[int(fsid)] = s.id
            if s.clip_filter:
                self.clip_filters_by_id[s.id] = s.clip_filter

    @property
    def num_classes(self) -> int:
        return len(self.specs)

    @property
    def id_to_code(self) -> Dict[int, str]:
        return {s.id: s.food_code for s in self.specs}

    def is_dropped_vietfood_label(self, raw_label: str) -> bool:
        """Returns True if the label is human/face/person noise (e.g. VietFood67 class 68)."""
        primary = normalize_label_text(raw_label)
        gloss = extract_paren_label_text(raw_label)
        return primary in self.drop_vietfood_labels or gloss in self.drop_vietfood_labels

    def resolve_vietfood_label(self, raw_label: str) -> Optional[int]:
        """
        Maps a raw VietFood57/VietFood67 label name to a canonical NutriLens class ID.
        Returns None for dropped human/face labels or unmapped dishes.
        """
        if self.is_dropped_vietfood_label(raw_label):
            return None
        primary = normalize_label_text(raw_label)
        if primary in self.vietfood_alias_to_id:
            return self.vietfood_alias_to_id[primary]
        gloss = extract_paren_label_text(raw_label)
        if gloss and gloss in self.vietfood_alias_to_id:
            return self.vietfood_alias_to_id[gloss]
        return None

    def resolve_legacy_30_id(self, legacy_cid: int) -> Optional[int]:
        """
        Maps legacy 30-class IDs (0..13 Composite, 14..29 Atomic/Fruit) into the new manifest IDs:
          - 0..13 stay 0..13 (exact backward compatibility)
          - 14..29 shift to 34..49 by food_code lookup
        """
        legacy_30_codes = [
            "BANH_CUON", "BANH_GIO", "BANH_MI", "BUN_BO_HUE", "BUN_CHA_HA_NOI",
            "BUN_DAU_MAM_TOM", "BUN_THIT_NUONG", "CHAO_LONG", "COM_DEP", "COM_TAM",
            "COM_RANG", "PHO_BO", "GOI_CUON", "XOI",
            "BOILED_EGG", "CARROT", "CHICKEN_BREAST", "BROCCOLI", "CUCUMBER",
            "SWEET_POTATO", "TOFU_STEAMED", "SHRIMP_BOILED", "RICE_WHITE", "PORK_GRILLED",
            "ORANGE", "BANANA", "APPLE", "COCONUT", "SUA_CHUA", "WATERMELON",
        ]
        if 0 <= legacy_cid < len(legacy_30_codes):
            spec = self.by_code.get(legacy_30_codes[legacy_cid])
            return spec.id if spec else None
        return None

    def write_data_yaml(self, out_dir: Path, path_override: Optional[str] = None) -> Path:
        """Writes a YOLO-compatible data.yaml reflecting the manifest."""
        yaml_path = out_dir / "data.yaml"
        root_str = path_override if path_override else out_dir.as_posix()
        lines = [
            f"path: {root_str}",
            "train: train/images",
            "val: valid/images",
            "test: test/images",
            "",
            f"nc: {self.num_classes}",
            f"# composite_end_id: {self.composite_end_id}",
            "names:",
        ]
        for s in self.specs:
            lines.append(f"  {s.id}: {s.food_code}")
        yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return yaml_path


def load_manifest(path: Optional[Path | str] = None) -> ClassManifest:
    target = Path(path) if path else DEFAULT_MANIFEST_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return ClassManifest(raw)
