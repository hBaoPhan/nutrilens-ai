"""
Dynamic Class-Balanced Two-Stage YOLO26-seg Trainer (E2E NMS-Free + MuSGD).

Reads `composite_end_id` dynamically from ClassManifest (e.g. 34 for the 58-class
VietFood67 + Eat Clean taxonomy) and patches PositiveFocalCrossGroupBCE across BOTH
`one2many` and `one2one` branches of YOLO26 E2ELoss.
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

from .manifest import ClassManifest


class PositiveFocalCrossGroupBCE(nn.Module):
    """
    Positive-only class weighting + bounded hard-positive focal boost + dynamic cross-group
    ignore mask (Composite 0..composite_end_id-1 vs Atomic composite_end_id..nc-1).
    """

    def __init__(
        self,
        class_weights: Optional[List[float]] = None,
        focal_gamma: float = 1.5,
        composite_end_id: int = 34,
        cross_group_neg_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.focal_gamma = max(0.0, float(focal_gamma))
        self.composite_end_id = int(composite_end_id)
        self.cross_group_neg_weight = max(0.0, min(1.0, float(cross_group_neg_weight)))
        if class_weights is not None:
            self.register_buffer(
                "pos_class_weights",
                torch.tensor(class_weights, dtype=torch.float32).view(1, 1, -1),
            )
        else:
            self.pos_class_weights = None

    def forward(self, pred_scores: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
        target = target_scores.to(dtype=pred_scores.dtype)
        raw_bce = F.binary_cross_entropy_with_logits(pred_scores, target, reduction="none")
        pos_mask = target > 0

        if self.pos_class_weights is not None and self.pos_class_weights.shape[-1] == pred_scores.shape[-1]:
            cw = self.pos_class_weights.to(device=pred_scores.device, dtype=pred_scores.dtype)
            weight_map = torch.where(pos_mask, cw, torch.ones_like(raw_bce))
        else:
            weight_map = torch.ones_like(raw_bce)

        if self.focal_gamma > 0.0:
            probs = pred_scores.detach().sigmoid()
            weight_map = torch.where(pos_mask, weight_map * (1.0 + self.focal_gamma * (1.0 - probs)), weight_map)

        nc, split = pred_scores.shape[-1], self.composite_end_id
        if 0 < split < nc:
            comp_t, atom_t = target[:, :, :split], target[:, :, split:]
            fg_comp = comp_t.sum(dim=-1, keepdim=True) > 0
            fg_atom = atom_t.sum(dim=-1, keepdim=True) > 0
            img_comp = comp_t.sum(dim=(1, 2), keepdim=True) > 0
            img_atom = atom_t.sum(dim=(1, 2), keepdim=True) > 0
            pure_comp = img_comp & (~img_atom)
            pure_atom = img_atom & (~img_comp)
            neg_mask = ~pos_mask

            comp_s = torch.ones_like(raw_bce[:, :, :split])
            atom_s = torch.ones_like(raw_bce[:, :, split:])
            comp_s = torch.where(
                pure_atom & neg_mask[:, :, :split],
                torch.full_like(comp_s, self.cross_group_neg_weight),
                comp_s,
            )
            atom_s = torch.where(
                pure_comp & neg_mask[:, :, split:],
                torch.full_like(atom_s, self.cross_group_neg_weight),
                atom_s,
            )
            atom_s = torch.where(fg_comp & neg_mask[:, :, split:], torch.zeros_like(atom_s), atom_s)
            comp_s = torch.where(fg_atom & neg_mask[:, :, :split], torch.zeros_like(comp_s), comp_s)
            weight_map = weight_map * torch.cat([comp_s, atom_s], dim=-1)

        return raw_bce * weight_map


def _apply_bce_to_criterion(
    crit: Any,
    class_weights: List[float],
    composite_end_id: int,
    focal_gamma: float,
    cross_group_neg_weight: float,
    patched_names: List[str],
) -> Any:
    if crit is None:
        return crit
    if hasattr(crit, "class_weights"):
        crit.class_weights = None
    if hasattr(crit, "bce"):
        crit.bce = PositiveFocalCrossGroupBCE(
            class_weights=class_weights,
            focal_gamma=focal_gamma,
            composite_end_id=composite_end_id,
            cross_group_neg_weight=cross_group_neg_weight,
        )
        patched_names.append(type(crit).__name__)
    for sub in ("one2many", "one2one"):
        sub_crit = getattr(crit, sub, None)
        if sub_crit is not None:
            _apply_bce_to_criterion(
                sub_crit,
                class_weights,
                composite_end_id,
                focal_gamma,
                cross_group_neg_weight,
                patched_names,
            )
    return crit


class PatchedCriterionInit:
    """Top-level picklable callable wrapper replacing `model.init_criterion` safely for torch.save."""

    def __init__(
        self,
        orig_init: Any,
        class_weights: List[float],
        composite_end_id: int,
        focal_gamma: float,
        cross_group_neg_weight: float,
    ) -> None:
        self.orig_init = orig_init
        self.class_weights = list(class_weights)
        self.composite_end_id = int(composite_end_id)
        self.focal_gamma = float(focal_gamma)
        self.cross_group_neg_weight = float(cross_group_neg_weight)

    def __call__(self) -> Any:
        names: List[str] = []
        crit = _apply_bce_to_criterion(
            self.orig_init(),
            self.class_weights,
            self.composite_end_id,
            self.focal_gamma,
            self.cross_group_neg_weight,
            names,
        )
        print(
            f"✨ YOLO26 E2E Loss Patched ({len(names)} BCE head(s): {names}) | "
            f"composite_end={self.composite_end_id}, gamma={self.focal_gamma}, cross_neg={self.cross_group_neg_weight}"
        )
        return crit


def patch_yolo26_loss(
    model: Any,
    class_weights: List[float],
    composite_end_id: int,
    focal_gamma: float = 1.5,
    cross_group_neg_weight: float = 0.05,
) -> None:
    """Patches BCE across BOTH `one2many` and `one2one` branches of YOLO26 E2ELoss (pickle-safe)."""
    if hasattr(model, "class_weights"):
        model.class_weights = None

    if getattr(model, "criterion", None) is not None:
        _apply_bce_to_criterion(
            model.criterion,
            class_weights,
            composite_end_id,
            focal_gamma,
            cross_group_neg_weight,
            [],
        )

    orig_init = getattr(model, "init_criterion", None)
    if callable(orig_init) and not isinstance(orig_init, PatchedCriterionInit):
        model.init_criterion = PatchedCriterionInit(
            orig_init=orig_init,
            class_weights=class_weights,
            composite_end_id=composite_end_id,
            focal_gamma=focal_gamma,
            cross_group_neg_weight=cross_group_neg_weight,
        )
        model._nutrilens_loss_patched = True


def build_balanced_trainer_class():
    """Lazily constructs BalancedYolo26SegTrainer so pure unit tests don't require ultralytics installed."""
    from ultralytics.data.build import InfiniteDataLoader  # type: ignore
    from ultralytics.models.yolo.segment import SegmentationTrainer  # type: ignore

    class BalancedYolo26SegTrainer(SegmentationTrainer):
        def __init__(
            self,
            overrides: Optional[Dict[str, Any]] = None,
            composite_end_id: int = 34,
            focal_gamma: float = 1.5,
            cross_group_neg_weight: float = 0.05,
            sampler_alpha: float = 0.45,
        ) -> None:
            self.composite_end_id = int(composite_end_id)
            self.focal_gamma = float(focal_gamma)
            self.cross_group_neg_weight = float(cross_group_neg_weight)
            self.sampler_alpha = float(sampler_alpha)
            super().__init__(overrides=overrides)

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train" or (rank not in (-1, 0)):
                return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)

            dataset = self.build_dataset(dataset_path, mode="train", batch=batch_size)
            nc = int(self.data.get("nc", 58))
            counts: Counter = Counter()
            img_classes: List[List[int]] = []
            for lbl in dataset.labels:
                cids = [int(c) for c in np.asarray(lbl.get("cls", [])).reshape(-1).tolist()]
                img_classes.append(cids)
                for c in cids:
                    if 0 <= c < nc:
                        counts[c] += 1

            active = [v for v in counts.values() if v > 0]
            median_cnt = float(sorted(active)[len(active) // 2]) if active else 1.0
            raw_w = {c: max(0.6, min(2.5, (median_cnt / counts[c]) ** 0.5)) for c in range(nc) if counts[c] > 0}
            mean_w = sum(raw_w.values()) / max(1, len(raw_w))
            cls_w = [round(raw_w[c] / mean_w, 4) if c in raw_w else 1.0 for c in range(nc)]

            if self.model is not None:
                patch_yolo26_loss(
                    self.model,
                    cls_w,
                    composite_end_id=self.composite_end_id,
                    focal_gamma=self.focal_gamma,
                    cross_group_neg_weight=self.cross_group_neg_weight,
                )
                print(f"🎯 Positive class weights ready (nc={nc}): [{min(cls_w):.2f}, {max(cls_w):.2f}]")

            sample_w = [
                max(0.5, min(4.0, max((median_cnt / counts[c]) ** self.sampler_alpha for c in cids if counts[c] > 0)))
                if any(counts[c] > 0 for c in cids)
                else 1.0
                for cids in img_classes
            ]
            sampler = WeightedRandomSampler(
                torch.as_tensor(sample_w, dtype=torch.double),
                len(dataset),
                replacement=True,
            )
            return InfiniteDataLoader(
                dataset=dataset,
                batch_size=min(batch_size, len(dataset)),
                shuffle=False,
                num_workers=min(os.cpu_count() or 1, self.args.workers),
                sampler=sampler,
                pin_memory=True,
                collate_fn=getattr(dataset, "collate_fn", None),
            )

        def save_model(self):
            """
            Temporarily strips custom training loss hooks before Ultralytics deepcopy + torch.save
            so every saved `last.pt` / `best.pt` is a 100% clean, pickle-safe vanilla checkpoint.
            """
            detached: List[Tuple[Any, Dict[str, Any]]] = []
            for target_obj in (
                getattr(self, "model", None),
                getattr(getattr(self, "ema", None), "ema", None),
            ):
                if target_obj is None or not hasattr(target_obj, "__dict__"):
                    continue
                saved_attrs: Dict[str, Any] = {}
                for attr in ("init_criterion", "criterion", "_nutrilens_loss_patched", "class_weights"):
                    if attr in target_obj.__dict__:
                        saved_attrs[attr] = target_obj.__dict__.pop(attr)
                if saved_attrs:
                    detached.append((target_obj, saved_attrs))
            try:
                return super().save_model()
            finally:
                for target_obj, saved_attrs in detached:
                    target_obj.__dict__.update(saved_attrs)

    return BalancedYolo26SegTrainer


def run_two_stage_yolo26_training(
    data_yaml: Path,
    manifest: ClassManifest,
    base_model: str = "yolo26s-seg.pt",
    stage1_epochs: int = 100,
    stage2_epochs: int = 35,
    run_stage2: bool = True,
    backup_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Executes Stage 1 (640px MuSGD) + Stage 2 (768px Frozen-Backbone Atomic Fine-Tuning)."""
    TrainerCls = build_balanced_trainer_class()
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    s1_batch = 32 if vram_gb >= 22.0 else 16
    s2_batch = 16 if vram_gb >= 22.0 else 8
    print(f"🚀 Training {base_model} (nc={manifest.num_classes}) | VRAM={vram_gb:.1f} GB | Batch={s1_batch}->{s2_batch}")

    stage1_overrides = {
        "model": base_model,
        "data": str(data_yaml),
        "epochs": stage1_epochs,
        "imgsz": 640,
        "batch": s1_batch,
        "device": 0 if torch.cuda.is_available() else "cpu",
        "workers": 4,
        "optimizer": "auto",  # Enables YOLO26 MuSGD optimizer
        "name": f"nutrilens_yolo26_{manifest.num_classes}cls_stage1_seg",
        "exist_ok": True,
        "amp": True,
        "cos_lr": True,
        "lr0": 0.01,
        "lrf": 0.01,
        "patience": 25,
        "mosaic": 1.0,
        "close_mosaic": 15,
        "mixup": 0.10,
        "copy_paste": 0.35,
        "hsv_h": 0.015,
        "hsv_s": 0.70,
        "hsv_v": 0.40,
        "degrees": 10.0,
        "fliplr": 0.50,
        "flipud": 0.0,
        "save": True,
        "plots": True,
    }
    trainer1 = TrainerCls(
        overrides=stage1_overrides,
        composite_end_id=manifest.composite_end_id,
        focal_gamma=0.5,
        cross_group_neg_weight=0.10,
        sampler_alpha=0.40,
    )
    trainer1.train()
    s1_best = Path(trainer1.save_dir) / "weights" / "best.pt"
    if backup_dir and s1_best.is_file():
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s1_best, backup_dir / "yolo26_stage1_best.pt")

    s2_best: Optional[Path] = None
    if run_stage2 and s1_best.is_file():
        stage2_overrides = {
            "model": str(s1_best),
            "data": str(data_yaml),
            "epochs": stage2_epochs,
            "imgsz": 768,
            "batch": s2_batch,
            "device": 0 if torch.cuda.is_available() else "cpu",
            "workers": 4,
            "optimizer": "auto",
            "freeze": 10,
            "name": f"nutrilens_yolo26_{manifest.num_classes}cls_stage2_seg",
            "exist_ok": True,
            "amp": True,
            "cos_lr": True,
            "lr0": 0.0008,
            "lrf": 0.05,
            "patience": 15,
            "mosaic": 0.0,
            "close_mosaic": 0,
            "mixup": 0.0,
            "copy_paste": 0.20,
            "hsv_h": 0.015,
            "hsv_s": 0.70,
            "hsv_v": 0.40,
            "degrees": 10.0,
            "fliplr": 0.50,
            "flipud": 0.0,
            "save": True,
            "plots": True,
        }
        trainer2 = TrainerCls(
            overrides=stage2_overrides,
            composite_end_id=manifest.composite_end_id,
            focal_gamma=1.5,
            cross_group_neg_weight=0.05,
            sampler_alpha=0.50,
        )
        trainer2.train()
        s2_cand = Path(trainer2.save_dir) / "weights" / "best.pt"
        if s2_cand.is_file():
            s2_best = s2_cand
            if backup_dir:
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s2_best, backup_dir / "yolo26_stage2_best.pt")

    return (s1_best if s1_best.is_file() else None), s2_best
