"""Pre-registered Amendment §9: Q1 Modern Baselines Supplement (`SwinUNETR` & `MedNeXt-S`).

Strict isolation (Rule 9):
  - Never modifies frozen v1 checkpoints, protected `results/`, `Rasnet-v2/`,
    `retrain_v1_1/checkpoints/`, `retrain_v1_1/logs/`, `retrain_v1_1/results/`
    (including `locked_recipes.json`), or `retrain_v1_1/results_asoca_zeroshot/`.
  - Reuses frozen transform-hashed blosc2 cache (`retrain_v1_1/cache/tf_<hash>/`) and
    verified ASOCA LAS NIfTI cache (`retrain_v1_1/cache/asoca_las_nifti/`) strictly read-only.
  - Writes all new checkpoints, logs, lock files, GFLOPs tables, 8-model comparisons, and
    qualitative overlays exclusively to the isolated top-level `modern_baselines_v1_1/` folder.
  - Crash-safe per-epoch resume during training (`latest_state.pt` + `DONE.flag`) and
    crash-safe per-case resume during Val-94, Test-150, and ASOCA evaluation (`os.fsync()`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import SwinUNETR
from monai.networks.nets import mednext as monai_mednext
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark import symmetric_eval as se
from benchmark.adapters.nnunet_adapter import infer_nnunet_probability
from benchmark.dataset import resolve_case_pairs
from benchmark.postprocess import prune_components
from benchmark.preflight import validate_splits
from retrain_v1_1.src.asoca_zeroshot import (
    asoca_done_keys,
    evaluate_asoca_four_recipes_case,
)
from retrain_v1_1.src.cache import case_cache_dir, check_disk_headroom_gb
from retrain_v1_1.src.eval_pipeline import (
    GRID_ROWS_PER_CASE_V11,
    MODES_V11,
    PRIMARY_RECIPE_V11,
    RECIPES_V11,
    TAU_GRID_V11,
    _analyze_family_v11,
    _invert_prob_to_zyx,
    build_strategy_a_lock,
    evaluate_four_recipes_case,
    infer_monai_v11_1pass_and_tta8,
    load_gt_zyx,
    load_model_for_eval,
    load_strategy_a_lock,
    paired_noninferiority_v11,
    score_val_grid_v11,
    write_strategy_a_lock,
)
from retrain_v1_1.src.losses import downsample_binary_target
from retrain_v1_1.src.models import count_parameters
from retrain_v1_1.src.run_strategy_a import resolve_dataset_root
from retrain_v1_1.src.train import (
    DeterministicStrategyADataset,
    _capture_rng_state,
    _dl_worker_init,
    _restore_rng_state,
    atomic_torch_save,
    atomic_write_csv,
    atomic_write_json,
    build_warmup_cosine_scheduler,
    evaluate_cached_val,
    resolve_amp_dtype,
    set_all_seeds,
)
from retrain_v1_1.src.transforms import (
    PAD_IMAGE_VAL,
    PAD_LABEL_VAL,
    build_deterministic_preprocess,
    compute_transform_hash,
)

PROTOCOL_VERSION_Q1 = "q1-modern-baselines-v1.1"
Q1_CODE_PATHS = ("retrain_v1_1/src", "retrain_v1_1/configs", "benchmark")
MODERN_MODELS = ("swinunetr_v1_1", "mednext_s_v1_1")

MODERN_FAMILIES = {
    "FG_rasnet_vs_swinunetr": [
        ("rasnet_v1_1", "swinunetr_v1_1", "dice", "higher"),
        ("rasnet_v1_1", "swinunetr_v1_1", "precision", "higher"),
        ("rasnet_v1_1", "swinunetr_v1_1", "hd95", "lower"),
        ("rasnet_v1_1", "swinunetr_v1_1", "cldice", "higher"),
    ],
    "FH_rasnet_vs_mednext_s": [
        ("rasnet_v1_1", "mednext_s_v1_1", "dice", "higher"),
        ("rasnet_v1_1", "mednext_s_v1_1", "precision", "higher"),
        ("rasnet_v1_1", "mednext_s_v1_1", "hd95", "lower"),
        ("rasnet_v1_1", "mednext_s_v1_1", "cldice", "higher"),
    ],
}


class MedNeXtSV11(nn.Module):
    """Official MONAI MedNeXt-S (Roy et al., MICCAI 2023) with optional stage gradient checkpointing."""

    def __init__(
        self,
        kernel_size: int = 3,
        enable_ds: bool = True,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.enable_ds = bool(enable_ds)
        self.net = monai_mednext.MedNeXtS(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            kernel_size=int(kernel_size),
            deep_supervision=bool(enable_ds),
        )

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and x.requires_grad:
            return grad_checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        x = self.net.stem(x)
        enc_outputs: list[torch.Tensor] = []
        for enc_stage, down_block in zip(self.net.enc_stages, self.net.down_blocks):
            x = self._run_block(enc_stage, x)
            enc_outputs.append(x)
            x = self._run_block(down_block, x)

        x = self._run_block(self.net.bottleneck, x)

        ds_outputs: list[torch.Tensor] = []
        for i, (up_block, dec_stage) in enumerate(zip(self.net.up_blocks, self.net.dec_stages)):
            if self.net.do_ds and i < len(self.net.out_blocks):
                ds_outputs.append(self.net.out_blocks[i](x))
            x = self._run_block(up_block, x)
            x = x + enc_outputs[-(i + 1)]
            x = self._run_block(dec_stage, x)

        x = self.net.out_0(x)
        if self.net.do_ds and self.training:
            return (x, *ds_outputs[::-1])
        return x


class FlexibleMultiScaleDiceCEDSLoss(nn.Module):
    """Unified FP32 DiceCELoss(batch=True) supporting single-head and N-scale downsampled-GT DS."""

    def __init__(
        self,
        main_weight: float = 1.0,
        aux_weights: tuple[float, ...] | list[float] = (),
        normalize_by_sum: bool = True,
    ):
        super().__init__()
        self.main_weight = float(main_weight)
        self.aux_weights = tuple(float(w) for w in aux_weights)
        self.normalize_by_sum = bool(normalize_by_sum)
        self.base_loss = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            include_background=False,
            batch=True,
        )

    def forward(
        self,
        outputs: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
        target: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            tgt = target.long()
            if isinstance(outputs, (tuple, list)):
                main_pred = outputs[0]
                aux_preds = list(outputs[1:])
            else:
                main_pred = outputs
                aux_preds = []

            total = self.main_weight * self.base_loss(main_pred.float(), tgt)
            weight_sum = self.main_weight

            if aux_preds:
                if len(aux_preds) != len(self.aux_weights):
                    raise ValueError(
                        f"Expected {len(self.aux_weights)} aux DS outputs, got {len(aux_preds)}"
                    )
                for w, aux_pred in zip(self.aux_weights, aux_preds):
                    if w <= 0.0:
                        continue
                    aux_tgt = downsample_binary_target(tgt, tuple(aux_pred.shape[2:]))
                    total = total + w * self.base_loss(aux_pred.float(), aux_tgt)
                    weight_sum += w

            if self.normalize_by_sum and weight_sum > 0.0:
                total = total / weight_sum
            return total


def _dice_ce_stats_single(
    logits_f32: torch.Tensor,
    tgt_long: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample (intersection, denominator, CE) matching MONAI DiceCELoss(batch=True)."""
    probs_fg = torch.softmax(logits_f32, dim=1)[:, 1]
    tgt_fg = (tgt_long[:, 0] == 1).float()
    inter = (probs_fg * tgt_fg).sum()
    denom = probs_fg.sum() + tgt_fg.sum()
    ce = F.cross_entropy(logits_f32, tgt_long[:, 0])
    return inter, denom, ce


def exact_batchdice_microbatch_backward(
    model: nn.Module,
    imgs: torch.Tensor,
    lbls: torch.Tensor,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None = None,
    use_scaler: bool = False,
    smooth: float = 1e-5,
) -> float:
    """Exact mathematical BatchDice+CE backward via micro-batch=1 accumulation (zero approximation).

    Valid for models with sample-independent normalization (InstanceNorm/LayerNorm) and zero dropout.
    Matches single-shot batch_size=B DiceCELoss(batch=True) gradients to floating-point precision
    (<1e-5) while halving peak activation VRAM to avoid 16 GB WDDM shared-memory paging.
    """
    bsz = int(imgs.shape[0])
    # Pre-compute detached BatchDice stats for samples 1..B-1 under no_grad
    cached_i: list[torch.Tensor] = [torch.zeros((), device=imgs.device, dtype=torch.float32)] * bsz
    cached_d: list[torch.Tensor] = [torch.zeros((), device=imgs.device, dtype=torch.float32)] * bsz
    for k in range(1, bsz):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out_ng = model(imgs[k : k + 1])
            if isinstance(out_ng, (tuple, list)):
                out_ng = out_ng[0]
        with torch.amp.autocast("cuda", enabled=False):
            ik, dk, _ = _dice_ce_stats_single(out_ng.float(), lbls[k : k + 1].long())
            cached_i[k] = ik.detach()
            cached_d[k] = dk.detach()
        del out_ng

    ce_vals: list[float] = []
    for k in range(bsz):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out_k = model(imgs[k : k + 1])
            if isinstance(out_k, (tuple, list)):
                out_k = out_k[0]
        with torch.amp.autocast("cuda", enabled=False):
            ik, dk, cek = _dice_ce_stats_single(out_k.float(), lbls[k : k + 1].long())
            cached_i[k] = ik.detach()
            cached_d[k] = dk.detach()
            other_i = sum((cached_i[j] for j in range(bsz) if j != k), torch.zeros((), device=imgs.device, dtype=torch.float32))
            other_d = sum((cached_d[j] for j in range(bsz) if j != k), torch.zeros((), device=imgs.device, dtype=torch.float32))
            loss_k = (1.0 - (2.0 * (ik + other_i) + smooth) / (dk + other_d + smooth)) + (1.0 / bsz) * cek
            if not torch.isfinite(loss_k):
                return float("nan")
            ce_vals.append(float(cek.detach().item()))
        if use_scaler and scaler is not None:
            scaler.scale(loss_k).backward()
        else:
            loss_k.backward()
        del out_k, ik, dk, cek, loss_k

    tot_i = sum(cached_i, torch.zeros((), device=imgs.device, dtype=torch.float32))
    tot_d = sum(cached_d, torch.zeros((), device=imgs.device, dtype=torch.float32))
    dice_loss = float((1.0 - (2.0 * tot_i + smooth) / (tot_d + smooth)).item())
    return dice_loss + float(sum(ce_vals) / bsz)


def _model_sw_batch_size(q1_cfg: dict[str, Any], strategy_cfg: dict[str, Any], model_name: str) -> int:
    default_bs = int(strategy_cfg["evaluation"]["sw_batch_size"])
    for spec in q1_cfg.get("models", []):
        if spec["name"] == model_name and "sw_batch_size" in spec:
            return int(spec["sw_batch_size"])
    return default_bs


def build_modern_baseline_model(
    arch: str,
    feature_size: int = 48,
    kernel_size: int = 3,
    enable_ds: bool = True,
    use_checkpoint: bool = True,
) -> nn.Module:
    """Instantiate Amendment §9 modern 3D medical segmentation baseline (`SwinUNETR` or `MedNeXt-S`)."""
    arch_l = str(arch).lower()
    if arch_l == "swinunetr":
        return SwinUNETR(
            in_channels=1,
            out_channels=2,
            feature_size=int(feature_size),
            spatial_dims=3,
            use_checkpoint=bool(use_checkpoint),
        )
    if arch_l == "mednext_s":
        return MedNeXtSV11(
            kernel_size=int(kernel_size),
            enable_ds=bool(enable_ds),
            use_checkpoint=bool(use_checkpoint),
        )
    raise ValueError(f"Unsupported Amendment §9 modern baseline architecture: {arch!r}")


def load_modern_model_for_eval(
    q1_cfg: dict[str, Any],
    model_name: str,
    repo_root: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load trained Amendment §9 best checkpoint in eval mode."""
    ckpts_root = repo_root / q1_cfg["study"]["checkpoints_dir"]
    spec = next(m for m in q1_cfg["models"] if m["name"] == model_name)
    ckpt_path = ckpts_root / model_name / "best_model.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing best checkpoint for {model_name}: {ckpt_path}")
    net = build_modern_baseline_model(
        arch=spec["arch"],
        feature_size=int(spec.get("feature_size", 48)),
        kernel_size=int(spec.get("kernel_size", 3)),
        enable_ds=bool(spec.get("enable_ds", True)),
        use_checkpoint=False,
    ).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net, {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": se.sha256_file(ckpt_path),
        "n_params": count_parameters(net),
    }


def train_modern_model(
    strategy_cfg: dict[str, Any],
    model_spec: dict[str, Any],
    cache_root: Path,
    ckpt_dir: Path,
    log_dir: Path,
    train_ids: list[int],
    val_ids: list[int],
    device_str: str = "cuda",
    queue_status_path: Path | None = None,
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Train one Amendment §9 modern baseline identically to Strategy A §7 with atomic epoch resume."""
    ckpt_dir = Path(ckpt_dir)
    log_dir = Path(log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    done_flag = ckpt_dir / "DONE.flag"
    if done_flag.is_file():
        print(f"[SKIP] {model_spec['name']} already complete ({done_flag})", flush=True)
        return json.loads(done_flag.read_text(encoding="utf-8"))

    tr_cfg = strategy_cfg["training"]
    pre_cfg = strategy_cfg["preprocessing"]
    aug_cfg = strategy_cfg["augmentations"]

    tf_hash = compute_transform_hash(pre_cfg)
    cache_dir = case_cache_dir(cache_root, tf_hash)
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Transform-hashed cache dir missing: {cache_dir}")

    cfg_sha256 = hashlib.sha256(
        json.dumps({"strategy": strategy_cfg, "model": model_spec}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    seed = int(strategy_cfg["study"]["seed"])
    n_epochs = int(tr_cfg["epochs"])
    steps_per_ep = int(tr_cfg["steps_per_epoch"])
    batch_size = int(tr_cfg["batch_size"])
    samples_per_ep = steps_per_ep * batch_size
    total_steps = n_epochs * steps_per_ep
    warmup_steps = int(tr_cfg.get("warmup_epochs", 5)) * steps_per_ep
    base_lr = float(tr_cfg["lr"])
    eta_min = float(tr_cfg.get("eta_min", 1e-6))
    grad_clip = float(tr_cfg.get("grad_clip_norm", 1.0))
    val_interval = int(tr_cfg.get("val_interval_epochs", 20))
    patch_size_xyz = tuple(int(v) for v in pre_cfg["patch_size_xyz"])
    roi_size_xyz = tuple(int(v) for v in strategy_cfg["evaluation"]["roi_size_xyz"])
    fg_prob = float(tr_cfg.get("foreground_ratio", 1.0 / 3.0))
    num_workers = int(tr_cfg.get("num_workers", 4))
    min_free_gb = float(tr_cfg.get("min_free_disk_gb", 25.0))

    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(device_str)
    amp_dtype = resolve_amp_dtype(device, tr_cfg.get("amp_dtype", "bfloat16"))
    amp_enabled = device.type == "cuda"
    use_scaler = amp_enabled and (amp_dtype == torch.float16)

    set_all_seeds(seed)
    model = build_modern_baseline_model(
        arch=model_spec["arch"],
        feature_size=int(model_spec.get("feature_size", 48)),
        kernel_size=int(model_spec.get("kernel_size", 3)),
        enable_ds=bool(model_spec.get("enable_ds", True)),
        use_checkpoint=bool(model_spec.get("use_checkpoint", True)),
    ).to(device)
    n_params = count_parameters(model)

    ds_weights = tuple(float(w) for w in model_spec.get("ds_weights", ()))
    criterion = FlexibleMultiScaleDiceCEDSLoss(
        main_weight=1.0,
        aux_weights=ds_weights if bool(model_spec.get("enable_ds", False)) else (),
        normalize_by_sum=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(tr_cfg.get("weight_decay", 1e-5)),
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        base_lr=base_lr,
        eta_min=eta_min,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    global_step = 0
    best_val_dice = -1.0
    best_epoch = 0
    elapsed_prior = 0.0
    log_rows: list[dict[str, Any]] = []

    latest_path = ckpt_dir / "latest_state.pt"
    log_csv = log_dir / "train_log.csv"
    fieldnames = ["epoch", "train_loss", "val_dice", "val_soft_dice_loss", "lr", "epoch_sec", "elapsed_sec"]

    if latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        if str(ckpt.get("transform_sha256", "")) != tf_hash:
            raise RuntimeError(f"Resume transform_sha256 mismatch for {model_spec['name']}")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * steps_per_ep))
        best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))
        log_rows = list(ckpt.get("log_rows", []))
        _restore_rng_state(ckpt["rng_state"])
        print(
            f"[RESUME] {model_spec['name']} from epoch {start_epoch}/{n_epochs} "
            f"(best_val_dice={best_val_dice:.4f} @ ep {best_epoch})",
            flush=True,
        )
    else:
        print(
            f"[START] {model_spec['name']} ({n_params:,} params, device={device}, "
            f"amp={amp_dtype}, epochs={n_epochs}, steps/ep={steps_per_ep}, lr={base_lr})",
            flush=True,
        )

    if device.type == "cuda":
        check_disk_headroom_gb(ckpt_dir, min_free_gb=min_free_gb)

    t_session = time.time()
    last_epoch_run = start_epoch - 1
    nonfinite_streak = 0

    remaining_epochs = max(0, n_epochs - start_epoch + 1)
    if remaining_epochs > 0:
        ds = DeterministicStrategyADataset(
            cache_dir=cache_dir,
            train_ids=train_ids,
            seed=seed,
            start_global_idx=(start_epoch - 1) * samples_per_ep,
            total_samples=n_epochs * samples_per_ep,
            patch_size_xyz=patch_size_xyz,
            fg_prob=fg_prob,
            aug_cfg=aug_cfg,
            pad_image_val=float(pre_cfg.get("pad_image_val", PAD_IMAGE_VAL)),
            pad_label_val=int(pre_cfg.get("pad_label_val", PAD_LABEL_VAL)),
        )
        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=_dl_worker_init if num_workers > 0 else None,
            generator=dl_gen,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
            persistent_workers=False,
        )
        loader_iter = iter(loader)
    else:
        loader_iter = iter(())

    for epoch in range(start_epoch, n_epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        n_batches = 0
        use_exact_mb = bool(model_spec.get("exact_batchdice_microbatch", False)) and (batch_size > 1) and not bool(model_spec.get("enable_ds", False))
        for _ in range(steps_per_ep):
            imgs, lbls = next(loader_iter)
            imgs = imgs.to(device, non_blocking=(device.type == "cuda"))
            lbls = lbls.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)

            if use_exact_mb:
                step_loss_val = exact_batchdice_microbatch_backward(
                    model=model,
                    imgs=imgs,
                    lbls=lbls,
                    amp_dtype=amp_dtype,
                    amp_enabled=amp_enabled,
                    scaler=scaler,
                    use_scaler=use_scaler,
                )
                if not np.isfinite(step_loss_val):
                    nonfinite_streak += 1
                    optimizer.zero_grad(set_to_none=True)
                    if nonfinite_streak >= 5:
                        raise RuntimeError(f"Non-finite loss for 5 consecutive steps in {model_spec['name']} ep {epoch}")
                    continue
                nonfinite_streak = 0
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    optimizer.step()
            else:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    outputs = model(imgs)
                    loss = criterion(outputs, lbls)

                if not torch.isfinite(loss):
                    nonfinite_streak += 1
                    if nonfinite_streak >= 5:
                        raise RuntimeError(f"Non-finite loss for 5 consecutive steps in {model_spec['name']} ep {epoch}")
                    continue
                nonfinite_streak = 0

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    optimizer.step()
                step_loss_val = float(loss.item())
            scheduler.step()

            loss_sum += step_loss_val
            n_batches += 1
            global_step += 1

        mean_loss = loss_sum / max(n_batches, 1)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        val_dice_str = ""
        val_loss_str = ""
        is_val_epoch = (epoch % val_interval == 0) or (epoch == n_epochs)
        if is_val_epoch:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                check_disk_headroom_gb(ckpt_dir, min_free_gb=min_free_gb)
            val_sw_bs = int(model_spec.get("sw_batch_size", tr_cfg.get("val_sw_batch_size", 4)))
            val_dice, val_soft_loss = evaluate_cached_val(
                model=model,
                val_ids=val_ids,
                cache_dir=cache_dir,
                roi_size_xyz=roi_size_xyz,
                sw_overlap=float(tr_cfg.get("val_sw_overlap", 0.50)),
                sw_mode=str(tr_cfg.get("val_sw_mode", "gaussian")),
                sw_batch_size=val_sw_bs,
                device=device,
                amp_dtype=amp_dtype,
            )
            val_dice_str = f"{val_dice:.6f}"
            val_loss_str = f"{val_soft_loss:.6f}"
            if val_dice > best_val_dice:
                best_val_dice = float(val_dice)
                best_epoch = int(epoch)
                atomic_torch_save(model.state_dict(), ckpt_dir / "best_model.pth")
            if device.type == "cuda":
                torch.cuda.empty_cache()

        ep_sec = time.time() - ep_t0
        total_elapsed = elapsed_prior + (time.time() - t_session)
        log_rows = [r for r in log_rows if int(r["epoch"]) < epoch]
        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": f"{mean_loss:.6f}",
                "val_dice": val_dice_str,
                "val_soft_dice_loss": val_loss_str,
                "lr": f"{cur_lr:.8e}",
                "epoch_sec": f"{ep_sec:.2f}",
                "elapsed_sec": f"{total_elapsed:.1f}",
            }
        )
        atomic_write_csv(log_rows, fieldnames, log_csv)
        last_epoch_run = epoch

        state_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_dice": best_val_dice,
            "best_epoch": best_epoch,
            "elapsed_sec": total_elapsed,
            "transform_sha256": tf_hash,
            "cfg_sha256": cfg_sha256,
            "model_name": model_spec["name"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "rng_state": _capture_rng_state(),
            "log_rows": log_rows,
        }
        atomic_torch_save(state_payload, latest_path)

        if queue_status_path is not None:
            free_gb = check_disk_headroom_gb(ckpt_dir, min_free_gb=0.0)
            atomic_write_json(
                {
                    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "current_model": model_spec["name"],
                    "epoch": epoch,
                    "total_epochs": n_epochs,
                    "best_val_dice": best_val_dice,
                    "best_epoch": best_epoch,
                    "last_train_loss": round(mean_loss, 6),
                    "free_disk_gb": round(free_gb, 2),
                    "state": "running" if epoch < n_epochs else "model_done",
                },
                queue_status_path,
            )

        if is_val_epoch:
            print(
                f"[{model_spec['name']}] ep {epoch:03d}/{n_epochs} | loss={mean_loss:.4f} | "
                f"val94_dice={val_dice_str} (best={best_val_dice:.4f} @ ep {best_epoch}) | "
                f"lr={cur_lr:.2e} | {ep_sec:.1f}s",
                flush=True,
            )

        if stop_after_epoch is not None and epoch >= int(stop_after_epoch) and epoch < n_epochs:
            return {
                "protocol_version": PROTOCOL_VERSION_Q1,
                "model": model_spec["name"],
                "paused_after_epoch": epoch,
                "best_epoch": best_epoch,
                "best_val_dice": best_val_dice,
                "latest_state_path": str(latest_path),
            }

    final_path = ckpt_dir / f"final_epoch{n_epochs}.pth"
    atomic_torch_save(model.state_dict(), final_path)
    best_path = ckpt_dir / "best_model.pth"
    if not best_path.is_file():
        atomic_torch_save(model.state_dict(), best_path)

    manifest = {
        "protocol_version": PROTOCOL_VERSION_Q1,
        "model": model_spec["name"],
        "arch": model_spec["arch"],
        "n_params": n_params,
        "seed": seed,
        "epochs_completed": last_epoch_run,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "transform_sha256": tf_hash,
        "cfg_sha256": cfg_sha256,
        "best_model_path": str(best_path),
        "best_model_sha256": se.sha256_file(best_path),
        "final_model_path": str(final_path),
        "final_model_sha256": se.sha256_file(final_path),
        "git": se.git_info(REPO_ROOT, code_paths=Q1_CODE_PATHS),
        "env": se.env_info(),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(manifest, log_dir / "train_manifest.json")
    atomic_write_json(manifest, done_flag)
    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return manifest


def write_q1_stage_manifest(
    out_dir: Path,
    stage: str,
    repo_root: Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write Rule-5 reproducibility manifest (git commit, source hashes, env, extra metadata)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%SZ", time.gmtime())
    src_files = [
        repo_root / "retrain_v1_1" / "src" / "q1_modern_baselines.py",
        repo_root / "retrain_v1_1" / "configs" / "q1_modern_baselines.yaml",
        repo_root / "retrain_v1_1" / "configs" / "strategy_a.yaml",
    ]
    payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION_Q1,
        "stage": str(stage),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": se.git_info(repo_root, code_paths=Q1_CODE_PATHS),
        "source_sha256": {
            p.relative_to(repo_root).as_posix(): se.sha256_file(p)
            for p in src_files
            if p.is_file()
        },
        "env": se.env_info(),
    }
    if extra:
        payload.update(extra)
    out_p = out_dir / f"manifest_{stage}_{stamp}.json"
    atomic_write_json(payload, out_p)
    return out_p


def measure_single_patch_gflops(
    model: nn.Module,
    input_shape: tuple[int, int, int, int, int] = (1, 1, 160, 160, 96),
) -> float:
    """Measure exact single-patch forward GFLOPs via PyTorch FlopCounterMode."""
    model.eval()
    dev = next(model.parameters()).device
    x = torch.randn(*input_shape, device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        out = model(x)
        if isinstance(out, (tuple, list)):
            _ = out[0]
    return float(fc.get_total_flops() / 1e9)


def run_stage_gflops_all_8(
    q1_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    device_str: str = "cuda",
) -> Path:
    """Measure exact Params, Checkpoint MB, Single-Patch GFLOPs, Patch Latency & Peak VRAM for all 8 models."""
    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16

    roi_monai = tuple(int(v) for v in strategy_cfg["evaluation"]["roi_size_xyz"])
    all_models = list(q1_cfg["evaluation"]["all_eight_models_order"])
    rows: list[dict[str, Any]] = []

    for m in all_models:
        if m in MODERN_MODELS:
            model_obj, meta = load_modern_model_for_eval(q1_cfg, m, repo_root, device)
            net = model_obj
            patch_shape = (1, 1, *roi_monai)
        elif m == "nnunet_v2":
            predictor, meta = load_model_for_eval(strategy_cfg, m, repo_root, device)
            net = predictor.network.to(device).eval()
            patch_shape = (1, 1, 96, 160, 160)
        else:
            model_obj, meta = load_model_for_eval(strategy_cfg, m, repo_root, device)
            net = model_obj
            patch_shape = (1, 1, *roi_monai)

        ckpt_mb = Path(meta["checkpoint_path"]).stat().st_size / (1024 ** 2)
        gflops = measure_single_patch_gflops(net, input_shape=patch_shape)

        # Single-patch GPU latency (median of 10 runs after 3 warmups) & peak VRAM
        x = torch.randn(*patch_shape, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_ok):
            for _ in range(3):
                _ = net(x)
        if amp_ok:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        times_ms = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_ok):
            for _ in range(10):
                t0 = time.perf_counter()
                _ = net(x)
                if amp_ok:
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if amp_ok else 0.0

        rows.append(
            {
                "model": m,
                "params": int(meta["n_params"]),
                "params_m": float(meta["n_params"]) / 1e6,
                "checkpoint_mb": float(ckpt_mb),
                "patch_shape": "x".join(str(v) for v in patch_shape[2:]),
                "single_patch_gflops": float(gflops),
                "single_patch_latency_ms_median": float(np.median(times_ms)),
                "single_patch_peak_vram_mb": float(peak_mb),
            }
        )
        del net, x
        if m == "nnunet_v2":
            del predictor
        else:
            del model_obj
        gc.collect()
        if amp_ok:
            torch.cuda.empty_cache()

    out_csv = out_dir / "patch_efficiency_8models_rtx4080super.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, lineterminator="\n")
    write_q1_stage_manifest(out_dir, "gflops", repo_root, {"output_csv": out_csv.name, "models": all_models})
    return out_csv


def compute_modern_combined_stats(
    combined_df: pd.DataFrame,
    cohort_label: str,
    n_boot: int = 10000,
    seed: int = 42,
    ni_margin: float = -0.005,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute combined 8-model summary, FG/FH Holm families, and Dice NI (-0.005) vs modern baselines."""
    df = combined_df.drop_duplicates(subset=["model", "case_id", "recipe"], keep="last").copy()
    summ = se.summarize(df)

    fam_rows: list[dict[str, Any]] = []
    ni_rows: list[dict[str, Any]] = []
    for recipe in sorted(df["recipe"].unique()):
        role = "primary" if recipe == PRIMARY_RECIPE_V11 else "secondary"
        sub = df[df["recipe"] == recipe]
        tables = {m: g for m, g in sub.groupby("model")}
        for fam_name, hyps in MODERN_FAMILIES.items():
            valid_hyps = [h for h in hyps if h[0] in tables and h[1] in tables]
            if not valid_hyps:
                continue
            for r in _analyze_family_v11(tables, valid_hyps, n_boot=int(n_boot), seed=int(seed)):
                fam_rows.append({"cohort": cohort_label, "family": fam_name, "recipe": recipe, "role": role, **r})
        for comp in MODERN_MODELS:
            if "rasnet_v1_1" in tables and comp in tables:
                ni_rows.append(
                    {
                        "cohort": cohort_label,
                        "comparator": comp,
                        "recipe": recipe,
                        "role": role,
                        **paired_noninferiority_v11(
                            tables["rasnet_v1_1"],
                            tables[comp],
                            metric="dice",
                            margin=float(ni_margin),
                            n_boot=int(n_boot),
                            seed=int(seed),
                        ),
                    }
                )
    return summ, pd.DataFrame(fam_rows), pd.DataFrame(ni_rows)


def render_case_comparison_overlay(
    img_zyx: np.ndarray,
    gt_zyx: np.ndarray,
    preds_by_model: dict[str, tuple[np.ndarray, float]],
    title: str,
    out_path: Path,
) -> Path:
    """Render a 2-row publication qualitative panel: Row 1 = 3D Axial MIP, Row 2 = Peak-GT Axial Slice.

    Error coding: True Positive = Green, False Positive = Red, False Negative = Blue.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt_b = gt_zyx.astype(bool)
    z_counts = gt_b.sum(axis=(1, 2))
    best_z = int(np.argmax(z_counts)) if z_counts.max() > 0 else int(img_zyx.shape[0] // 2)

    # Window CT to coronary CTA display range [-160, 720] HU -> [0, 1]
    img_norm = np.clip((img_zyx.astype(np.float32) + 160.0) / 880.0, 0.0, 1.0)
    mip_bg = np.max(img_norm, axis=0)
    slice_bg = img_norm[best_z]

    # Tight bounding crop around GT + predictions for legible vessel detail
    union = gt_b.copy()
    for pred_mask, _ in preds_by_model.values():
        union |= pred_mask.astype(bool)
    ys, xs = np.where(union.any(axis=0))
    if len(ys) > 0:
        pad = 24
        y0, y1 = max(0, int(ys.min()) - pad), min(img_zyx.shape[1], int(ys.max()) + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(img_zyx.shape[2], int(xs.max()) + pad)
    else:
        y0, y1, x0, x1 = 0, img_zyx.shape[1], 0, img_zyx.shape[2]

    def _color_overlay(bg_2d: np.ndarray, pred_2d: np.ndarray, gt_2d: np.ndarray) -> np.ndarray:
        rgb = np.stack([bg_2d, bg_2d, bg_2d], axis=-1).copy()
        tp = pred_2d & gt_2d
        fp = pred_2d & (~gt_2d)
        fn = (~pred_2d) & gt_2d
        rgb[tp] = np.array([0.10, 0.90, 0.20], dtype=np.float32)  # Green = TP
        rgb[fp] = np.array([0.95, 0.15, 0.15], dtype=np.float32)  # Red   = FP
        rgb[fn] = np.array([0.15, 0.45, 1.00], dtype=np.float32)  # Blue  = FN
        return rgb

    n_cols = 1 + len(preds_by_model)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.4 * n_cols, 6.8), squeeze=False)

    # Column 0: Ground Truth
    gt_mip = gt_b.any(axis=0)[y0:y1, x0:x1]
    gt_sl = gt_b[best_z, y0:y1, x0:x1]
    axes[0, 0].imshow(_color_overlay(mip_bg[y0:y1, x0:x1], gt_mip, gt_mip))
    axes[0, 0].set_title("Ground Truth\n(3D Axial MIP)", fontsize=10)
    axes[1, 0].imshow(_color_overlay(slice_bg[y0:y1, x0:x1], gt_sl, gt_sl))
    axes[1, 0].set_title(f"Ground Truth\n(Slice z={best_z})", fontsize=10)

    for col, (m_name, (pred_mask, dice_val)) in enumerate(preds_by_model.items(), start=1):
        p_b = pred_mask.astype(bool)
        p_mip = p_b.any(axis=0)[y0:y1, x0:x1]
        p_sl = p_b[best_z, y0:y1, x0:x1]
        axes[0, col].imshow(_color_overlay(mip_bg[y0:y1, x0:x1], p_mip, gt_mip))
        axes[0, col].set_title(f"{m_name}\nR4 Dice={dice_val:.4f}", fontsize=10)
        axes[1, col].imshow(_color_overlay(slice_bg[y0:y1, x0:x1], p_sl, gt_sl))
        axes[1, col].set_title(f"{m_name} (z={best_z})", fontsize=9)

    for r in range(2):
        for c in range(n_cols):
            axes[r, c].axis("off")

    fig.suptitle(f"{title}   |   Green=TP, Red=FP, Blue=FN", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_stage_val_modern(
    q1_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    dataset_root: str | Path,
    models: list[str],
    device_str: str = "cuda",
) -> Path:
    """Run crash-safe Val-94 widened [0.10..0.70] grid sweep for modern baselines."""
    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = strategy_cfg["evaluation"]
    device = torch.device(device_str)
    splits = json.loads((repo_root / strategy_cfg["study"]["splits_file"]).read_text(encoding="utf-8"))
    val_ids = sorted(int(c) for c in splits["val"])
    pairs = resolve_case_pairs(str(dataset_root), val_ids, check_headers=False)
    csv_path = out_dir / "val_grid_scores_modern.csv"
    done = se.done_keys(csv_path, rows_per_case=GRID_ROWS_PER_CASE_V11)
    transform = build_deterministic_preprocess(strategy_cfg["preprocessing"], with_label=False, track_meta=True)
    roi_xyz = tuple(int(v) for v in eval_cfg["roi_size_xyz"])

    for m in models:
        todo = [cid for cid in val_ids if (m, cid) not in done]
        if not todo:
            print(f"[q1/val] {m}: all {len(val_ids)} cases already done", flush=True)
            continue
        model_obj, meta = load_modern_model_for_eval(q1_cfg, m, repo_root, device)
        sw_bs = _model_sw_batch_size(q1_cfg, strategy_cfg, m)
        print(f"[q1/val] {m}: running {len(todo)}/{len(val_ids)} cases (sw_bs={sw_bs}, ckpt={meta['checkpoint_sha256'][:12]})", flush=True)
        t0 = time.time()
        for idx, cid in enumerate(todo, 1):
            img_p, lbl_p = pairs[cid]
            gt_zyx, sp_zyx = load_gt_zyx(lbl_p)
            p1, p8 = infer_monai_v11_1pass_and_tta8(
                model_obj, img_p, transform, roi_xyz,
                float(eval_cfg["sw_overlap"]), str(eval_cfg["sw_mode"]),
                float(eval_cfg.get("sw_sigma_scale", 0.125)), sw_bs, device,
            )
            rows = score_val_grid_v11(p1, gt_zyx, sp_zyx, m, cid, "sw050_gauss_1pass")
            rows += score_val_grid_v11(p8, gt_zyx, sp_zyx, m, cid, "sw050_gauss_tta8")
            se.append_rows(csv_path, rows)
            if idx % 10 == 0 or idx == len(todo):
                print(f"  [q1/val/{m}] {idx}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        del model_obj
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_q1_stage_manifest(out_dir, "val", repo_root, {"output_csv": csv_path.name, "models": models})
    return csv_path


def run_stage_test_modern(
    q1_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    dataset_root: str | Path,
    models: list[str],
    device_str: str = "cuda",
) -> Path:
    """Run crash-safe retrospective Test-150 evaluation after verifying committed modern lock."""
    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    eval_cfg = strategy_cfg["evaluation"]
    device = torch.device(device_str)
    splits = json.loads((repo_root / strategy_cfg["study"]["splits_file"]).read_text(encoding="utf-8"))
    lock_path = out_dir / "locked_recipes_modern.json"
    lock, sha = load_strategy_a_lock(lock_path, splits, models=models, allow_smoke=False)
    se.assert_lock_committed(repo_root, lock_path)

    test_ids = sorted(int(c) for c in splits["test"])
    pairs = resolve_case_pairs(str(dataset_root), test_ids, check_headers=False)
    csv_path = out_dir / "test_per_case_modern.csv"
    done = se.done_keys(csv_path, rows_per_case=len(RECIPES_V11))
    transform = build_deterministic_preprocess(strategy_cfg["preprocessing"], with_label=False, track_meta=True)
    roi_xyz = tuple(int(v) for v in eval_cfg["roi_size_xyz"])

    for m in models:
        todo = [cid for cid in test_ids if (m, cid) not in done]
        if not todo:
            print(f"[q1/test] {m}: all {len(test_ids)} cases already done", flush=True)
            continue
        model_obj, meta = load_modern_model_for_eval(q1_cfg, m, repo_root, device)
        sw_bs = _model_sw_batch_size(q1_cfg, strategy_cfg, m)
        print(f"[q1/test] {m}: running {len(todo)}/{len(test_ids)} cases (sw_bs={sw_bs}, lock={sha[:12]}, ckpt={meta['checkpoint_sha256'][:12]})", flush=True)
        t0 = time.time()
        for idx, cid in enumerate(todo, 1):
            img_p, lbl_p = pairs[cid]
            gt_zyx, sp_zyx = load_gt_zyx(lbl_p)
            p1, p8 = infer_monai_v11_1pass_and_tta8(
                model_obj, img_p, transform, roi_xyz,
                float(eval_cfg["sw_overlap"]), str(eval_cfg["sw_mode"]),
                float(eval_cfg.get("sw_sigma_scale", 0.125)), sw_bs, device,
            )
            rows = evaluate_four_recipes_case(m, cid, p1, p8, gt_zyx, sp_zyx, lock["thresholds"][m])
            se.append_rows(csv_path, rows)
            if idx % 15 == 0 or idx == len(todo):
                print(f"  [q1/test/{m}] {idx}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        del model_obj
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_q1_stage_manifest(
        out_dir, "test", repo_root, {"output_csv": csv_path.name, "models": models, "lock_sha256": sha}
    )
    return csv_path


def run_stage_asoca_modern(
    q1_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    models: list[str],
    device_str: str = "cuda",
) -> Path:
    """Run crash-safe zero-shot ASOCA evaluation for modern baselines (zero ASOCA tuning)."""
    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    manifest = json.loads((repo_root / q1_cfg["study"]["existing_asoca_manifest_json"]).read_text(encoding="utf-8"))
    intact_cases = manifest["intact_cases"]
    splits = json.loads((repo_root / strategy_cfg["study"]["splits_file"]).read_text(encoding="utf-8"))
    lock_path = out_dir / "locked_recipes_modern.json"
    lock, sha = load_strategy_a_lock(lock_path, splits, models=models, allow_smoke=False)
    se.assert_lock_committed(repo_root, lock_path)

    eval_cfg = strategy_cfg["evaluation"]
    device = torch.device(device_str)
    csv_path = out_dir / "asoca_per_case_modern.csv"
    done = asoca_done_keys(csv_path, rows_per_case=len(RECIPES_V11))
    transform = build_deterministic_preprocess(strategy_cfg["preprocessing"], with_label=False, track_meta=True)
    roi_xyz = tuple(int(v) for v in eval_cfg["roi_size_xyz"])

    for m in models:
        todo = [rec for rec in intact_cases if (str(m), str(rec["case_id"])) not in done]
        if not todo:
            print(f"[q1/asoca] {m}: all {len(intact_cases)} cases already done", flush=True)
            continue
        model_obj, meta = load_modern_model_for_eval(q1_cfg, m, repo_root, device)
        sw_bs = _model_sw_batch_size(q1_cfg, strategy_cfg, m)
        print(f"[q1/asoca] {m}: running {len(todo)}/{len(intact_cases)} cases (sw_bs={sw_bs}, lock={sha[:12]}, ckpt={meta['checkpoint_sha256'][:12]})", flush=True)
        t0 = time.time()
        for idx, rec in enumerate(todo, 1):
            cid = str(rec["case_id"])
            sg = str(rec["subgroup"])
            gt_zyx, sp_zyx = load_gt_zyx(rec["label_nifti_path"])
            p1, p8 = infer_monai_v11_1pass_and_tta8(
                model_obj, rec["image_nifti_path"], transform, roi_xyz,
                float(eval_cfg["sw_overlap"]), str(eval_cfg["sw_mode"]),
                float(eval_cfg.get("sw_sigma_scale", 0.125)), sw_bs, device,
            )
            rows = evaluate_asoca_four_recipes_case(
                model=m, case_id=cid, subgroup=sg,
                prob_1pass=p1, prob_tta8=p8, gt_zyx=gt_zyx, spacing_zyx=sp_zyx,
                lock_thresholds=lock["thresholds"][m],
            )
            se.append_rows(csv_path, rows)
            if idx % 10 == 0 or idx == len(todo):
                print(f"  [q1/asoca/{m}] {idx}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        del model_obj
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_q1_stage_manifest(
        out_dir, "asoca", repo_root, {"output_csv": csv_path.name, "models": models, "lock_sha256": sha}
    )
    return csv_path


def run_stage_timing_modern(
    q1_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    dataset_root: str | Path,
    models: list[str],
    device_str: str = "cuda",
) -> Path:
    """Measure full-volume Val runtime & peak VRAM (n=10 + 1 warmup) for modern baselines."""
    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = strategy_cfg["evaluation"]
    device = torch.device(device_str)
    n_cases = int(q1_cfg["evaluation"].get("timing_val_cases", 10))
    splits = json.loads((repo_root / strategy_cfg["study"]["splits_file"]).read_text(encoding="utf-8"))
    ids = sorted(int(c) for c in splits["val"])[: n_cases + 1]
    pairs = resolve_case_pairs(str(dataset_root), ids, check_headers=False)
    transform = build_deterministic_preprocess(strategy_cfg["preprocessing"], with_label=False, track_meta=True)
    roi_xyz = tuple(int(v) for v in eval_cfg["roi_size_xyz"])
    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16

    per_case_rows = []
    for m in models:
        model_obj, meta = load_modern_model_for_eval(q1_cfg, m, repo_root, device)
        sw_bs = _model_sw_batch_size(q1_cfg, strategy_cfg, m)
        params_m = float(meta["n_params"]) / 1e6
        for mode in MODES_V11:
            for i, cid in enumerate(ids):
                img_p, _ = pairs[cid]
                if amp_ok:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                if mode == "sw050_gauss_1pass":
                    batch = transform({"image": str(img_p)})
                    x = batch["image"].unsqueeze(0)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_ok):
                        out = sliding_window_inference(
                            x, roi_xyz, sw_bs, model_obj,
                            overlap=float(eval_cfg["sw_overlap"]), mode=str(eval_cfg["sw_mode"]),
                            sigma_scale=float(eval_cfg.get("sw_sigma_scale", 0.125)),
                            sw_device=device, device=torch.device("cpu"),
                        )
                        if isinstance(out, (tuple, list)):
                            out = out[0]
                        p1 = torch.softmax(out.float(), dim=1)[0, 1:2]
                    _ = _invert_prob_to_zyx(p1, batch, transform)
                else:
                    _, _ = infer_monai_v11_1pass_and_tta8(
                        model_obj, img_p, transform, roi_xyz,
                        float(eval_cfg["sw_overlap"]), str(eval_cfg["sw_mode"]),
                        float(eval_cfg.get("sw_sigma_scale", 0.125)), sw_bs, device,
                    )
                if amp_ok:
                    torch.cuda.synchronize()
                    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                else:
                    peak_mb = 0.0
                sec = time.perf_counter() - t0
                if i == 0:
                    continue
                per_case_rows.append(
                    {"model": m, "params_m": params_m, "mode": mode, "case_id": int(cid), "seconds": float(sec), "peak_vram_mb": peak_mb}
                )
        del model_obj
        if amp_ok:
            torch.cuda.empty_cache()

    df_t = pd.DataFrame(per_case_rows)
    df_t.to_csv(out_dir / "timing_per_case_modern.csv", index=False, lineterminator="\n")
    summ_rows = []
    for (m, mode), g in df_t.groupby(["model", "mode"]):
        s = g["seconds"].to_numpy(float)
        summ_rows.append(
            {
                "model": m, "params_m": float(g["params_m"].iloc[0]), "mode": mode, "n": int(len(s)),
                "seconds_median": float(np.median(s)), "seconds_q25": float(np.percentile(s, 25)),
                "seconds_q75": float(np.percentile(s, 75)), "peak_vram_mb": float(g["peak_vram_mb"].max()),
            }
        )
    summ_p = out_dir / "timing_summary_modern.csv"
    pd.DataFrame(summ_rows).to_csv(summ_p, index=False, lineterminator="\n")
    write_q1_stage_manifest(out_dir, "timing", repo_root, {"output_csv": summ_p.name, "models": models})
    return summ_p


def run_stage_stats_and_figures(q1_cfg: dict[str, Any], repo_root: Path) -> Path:
    """Merge frozen 6-model Strategy A + 2 modern baselines into complete 8-model tables, report & Pareto plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    ev = q1_cfg["evaluation"]
    n_boot = int(ev.get("bootstrap_resamples", 10000))
    seed = int(ev.get("bootstrap_seed", 42))
    ni_margin = float(ev.get("ni_margin", -0.005))

    ic_base = se.read_rows(repo_root / q1_cfg["study"]["existing_imagecas_per_case_csv"])
    ic_mod = se.read_rows(out_dir / "test_per_case_modern.csv")
    ic_all = pd.concat([ic_base, ic_mod], ignore_index=True).drop_duplicates(["model", "case_id", "recipe"], keep="last")

    as_base = se.read_rows(repo_root / q1_cfg["study"]["existing_asoca_per_case_csv"])
    as_mod = se.read_rows(out_dir / "asoca_per_case_modern.csv")
    as_all = pd.concat([as_base, as_mod], ignore_index=True).drop_duplicates(["model", "case_id", "recipe"], keep="last")

    ic_summ, ic_fam, ic_ni = compute_modern_combined_stats(ic_all, "ImageCAS_Test150", n_boot=n_boot, seed=seed, ni_margin=ni_margin)
    as_summ, as_fam, as_ni = compute_modern_combined_stats(as_all, "ASOCA_Overall", n_boot=n_boot, seed=seed, ni_margin=ni_margin)

    sg_frames, sg_fams, sg_nis = [], [], []
    for sg in ("Normal", "Diseased"):
        sub = as_all[as_all["subgroup"] == sg]
        s_s, s_f, s_n = compute_modern_combined_stats(sub, f"ASOCA_{sg}", n_boot=n_boot, seed=seed, ni_margin=ni_margin)
        s_s.insert(0, "subgroup", sg)
        sg_frames.append(s_s)
        sg_fams.append(s_f)
        sg_nis.append(s_n)
    as_sg_summ = pd.concat(sg_frames, ignore_index=True)

    fam_all = pd.concat([ic_fam, as_fam, *sg_fams], ignore_index=True)
    ni_all = pd.concat([ic_ni, as_ni, *sg_nis], ignore_index=True)

    ic_summ.to_csv(out_dir / "summary_imagecas_8models.csv", index=False, lineterminator="\n")
    as_summ.to_csv(out_dir / "summary_asoca_overall_8models.csv", index=False, lineterminator="\n")
    as_sg_summ.to_csv(out_dir / "summary_asoca_subgroup_8models.csv", index=False, lineterminator="\n")
    fam_all.to_csv(out_dir / "paired_stats_modern_families.csv", index=False, lineterminator="\n")
    ni_all.to_csv(out_dir / "noninferiority_rasnet_vs_modern_dice.csv", index=False, lineterminator="\n")

    # Pareto scatter: ImageCAS R4 Dice vs Params (M) & Single-Patch GFLOPs
    gflops_p = out_dir / "patch_efficiency_8models_rtx4080super.csv"
    if gflops_p.is_file():
        gf_df = pd.read_csv(gflops_p)
        r4_ic = ic_summ[ic_summ["recipe"] == PRIMARY_RECIPE_V11].merge(gf_df, on="model")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        for _, r in r4_ic.iterrows():
            is_ras = r["model"] == "rasnet_v1_1"
            ax1.scatter(r["params_m"], r["dice_mean"], s=140 if is_ras else 80, marker="*" if is_ras else "o",
                        color="crimson" if is_ras else "steelblue", zorder=5 if is_ras else 3)
            ax1.annotate(r["model"], (r["params_m"], r["dice_mean"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
            ax2.scatter(r["single_patch_gflops"], r["dice_mean"], s=140 if is_ras else 80, marker="*" if is_ras else "o",
                        color="crimson" if is_ras else "steelblue", zorder=5 if is_ras else 3)
            ax2.annotate(r["model"], (r["single_patch_gflops"], r["dice_mean"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
        ax1.set_xscale("log")
        ax1.set_xlabel("Parameters (M, log scale)")
        ax1.set_ylabel("ImageCAS Test-150 R4 Dice (Retrospective)")
        ax1.set_title("Accuracy vs Parameter Count (8 Models)")
        ax1.grid(True, alpha=0.3)
        ax2.set_xscale("log")
        ax2.set_xlabel("Single-Patch GFLOPs (log scale)")
        ax2.set_ylabel("ImageCAS Test-150 R4 Dice (Retrospective)")
        ax2.set_title("Accuracy vs Single-Patch GFLOPs (8 Models)")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_q1_8models_pareto_dice_vs_params_gflops.png", dpi=200)
        plt.close(fig)

    # Combined report markdown
    def _tbl(sub: pd.DataFrame) -> list[str]:
        rows = [
            "| Model | τ | n | Dice | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in sub.sort_values("dice_mean", ascending=False).iterrows():
            rows.append(
                f"| {r['model']} | {r['tau']:.2f} | {int(r['n'])} | {r['dice_mean']:.4f} ± {r['dice_sd']:.4f} | "
                f"{r['precision_strict_mean']:.4f} | {r['recall_mean']:.4f} ± {r['recall_sd']:.4f} | "
                f"{r['hd95_mean']:.2f} ± {r['hd95_sd']:.2f} | {r['asd_mean']:.2f} ± {r['asd_sd']:.2f} | "
                f"{r['cldice_mean']:.4f} ± {r['cldice_sd']:.4f} | {int(r['n_empty_pred'])} |"
            )
        return rows

    lines = [
        "# Amendment §9 — Q1 Modern Baselines Supplement (`8` Models Combined)",
        "",
        "> **Scope Disclosures:** ImageCAS Test-150 (`N = 150`) is a **retrospective reassessment**; ASOCA (`N = 39`: `20` Diseased + `19` Normal, `Normal_13` missing CTCA excluded) is a **zero-shot external validation** reusing committed ImageCAS Val-94 locks with zero ASOCA tuning.",
        "",
        "## 1. ImageCAS Test-150 (Retrospective) — Primary `R4_tuned_tta8_top2` (`8` Models)",
        "",
        *_tbl(ic_summ[ic_summ["recipe"] == PRIMARY_RECIPE_V11]),
        "",
        "## 2. ASOCA Zero-Shot External (`N = 39` Overall) — Primary `R4_tuned_tta8_top2` (`8` Models)",
        "",
        *_tbl(as_summ[as_summ["recipe"] == PRIMARY_RECIPE_V11]),
        "",
        "## 3. Modern Baseline Dice Non-Inferiority (`rasnet_v1_1 − comparator`, Margin −0.005, Primary R4)",
        "",
        "| Cohort | Comparator | n | Mean Diff | Median Diff | 95% CI (10k boot) | Wilcoxon p | W/T/L | Non-inferior | Superior |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in ni_all[ni_all["recipe"] == PRIMARY_RECIPE_V11].iterrows():
        lines.append(
            f"| {r['cohort']} | {r['comparator']} | {int(r['n'])} | {r['mean_diff']:+.4f} | {r['median_diff']:+.4f} | "
            f"[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] | {r['p_wilcoxon']:.3g} | "
            f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} | {bool(r['non_inferior'])} | {bool(r['superior'])} |"
        )
    lines += [
        "",
        "## 4. Pre-Declared Families `FG` (vs `SwinUNETR`) & `FH` (vs `MedNeXt-S`), Primary R4",
        "",
        "| Cohort | Family | A vs B | Metric | Mean Diff | 95% CI (10k boot) | p | Holm p | W/T/L |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in fam_all[fam_all["role"] == "primary"].iterrows():
        lines.append(
            f"| {r['cohort']} | {r['family']} | {r['a']} vs {r['b']} | {r['metric']} | "
            f"{r['mean_difference']:+.4f} | [{r['diff_ci95_lo']:+.4f}, {r['diff_ci95_hi']:+.4f}] | "
            f"{r['p']:.3g} | {r['holm_p']:.3g} | {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} |"
        )

    # Merge 8-model efficiency (GFLOPs + full-volume timing/VRAM if available)
    t_base_p = repo_root / q1_cfg["study"]["existing_imagecas_timing_csv"]
    t_mod_p = out_dir / "timing_summary_modern.csv"
    if gflops_p.is_file():
        eff_df = pd.read_csv(gflops_p)
        if t_base_p.is_file() and t_mod_p.is_file():
            t_all = pd.concat([pd.read_csv(t_base_p), pd.read_csv(t_mod_p)], ignore_index=True)
            t1 = t_all[t_all["mode"] == "sw050_gauss_1pass"][["model", "seconds_median", "peak_vram_mb"]].rename(
                columns={"seconds_median": "val_1pass_sec_median", "peak_vram_mb": "val_1pass_peak_vram_mb"}
            )
            t8 = t_all[t_all["mode"] == "sw050_gauss_tta8"][["model", "seconds_median", "peak_vram_mb"]].rename(
                columns={"seconds_median": "val_tta8_sec_median", "peak_vram_mb": "val_tta8_peak_vram_mb"}
            )
            eff_df = eff_df.merge(t1, on="model", how="left").merge(t8, on="model", how="left")
        eff_df.to_csv(out_dir / "timing_and_efficiency_8models.csv", index=False, lineterminator="\n")
        lines += [
            "",
            "## 5. Computational Efficiency Across All `8` Models (RTX 4080 SUPER)",
            "",
            "| Model | Params (M) | Ckpt (MB) | Patch Shape | Single-Patch GFLOPs | Patch Latency (ms) | Val 1-Pass (s) | Val TTA-8 (s) | Val Peak VRAM (MB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in eff_df.iterrows():
            v1s = f"{r['val_1pass_sec_median']:.2f}" if "val_1pass_sec_median" in r and pd.notna(r["val_1pass_sec_median"]) else "—"
            v8s = f"{r['val_tta8_sec_median']:.2f}" if "val_tta8_sec_median" in r and pd.notna(r["val_tta8_sec_median"]) else "—"
            vram = f"{r['val_tta8_peak_vram_mb']:.0f}" if "val_tta8_peak_vram_mb" in r and pd.notna(r["val_tta8_peak_vram_mb"]) else "—"
            lines.append(
                f"| {r['model']} | {r['params_m']:.3f} | {r['checkpoint_mb']:.1f} | `{r['patch_shape']}` | "
                f"{r['single_patch_gflops']:.1f} | {r['single_patch_latency_ms_median']:.1f} | {v1s} | {v8s} | {vram} |"
            )

    rep_p = out_dir / "Q1_MODERN_BASELINES_RESULTS.md"
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_q1_stage_manifest(out_dir, "stats", repo_root, {"report": rep_p.name})
    return rep_p


def run_stage_overlays(
    q1_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    dataset_root: str | Path,
    device_str: str = "cuda",
) -> list[Path]:
    """Generate publication-ready qualitative TP/FP/FN overlays for representative ImageCAS & ASOCA cases."""
    out_dir = repo_root / q1_cfg["study"]["results_dir"]
    ov_dir = out_dir / "qualitative_overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = strategy_cfg["evaluation"]
    device = torch.device(device_str)
    transform = build_deterministic_preprocess(strategy_cfg["preprocessing"], with_label=False, track_meta=True)
    roi_xyz = tuple(int(v) for v in eval_cfg["roi_size_xyz"])
    overlay_models = list(q1_cfg["evaluation"]["overlay_models"])

    # Load both frozen locks read-only
    lock_base = json.loads((repo_root / q1_cfg["study"]["existing_imagecas_lock_json"]).read_text(encoding="utf-8"))
    lock_mod = json.loads((out_dir / "locked_recipes_modern.json").read_text(encoding="utf-8"))
    taus = {**lock_base["thresholds"], **lock_mod["thresholds"]}

    # Select 3 distinct representative ImageCAS Test-150 cases (median RASNet, top RASNet-vs-SwinUNETR gain, challenging low-Dice)
    ic_all = pd.concat(
        [se.read_rows(repo_root / q1_cfg["study"]["existing_imagecas_per_case_csv"]), se.read_rows(out_dir / "test_per_case_modern.csv")],
        ignore_index=True,
    ).drop_duplicates(["model", "case_id", "recipe"], keep="last")
    ic_r4 = ic_all[ic_all["recipe"] == PRIMARY_RECIPE_V11]
    ras_ic = ic_r4[ic_r4["model"] == "rasnet_v1_1"].sort_values("dice")
    med_ic = int(ras_ic.iloc[len(ras_ic) // 2]["case_id"])
    low_ic = int(ras_ic.iloc[2]["case_id"])
    piv_ic = ic_r4.pivot(index="case_id", columns="model", values="dice")
    if "swinunetr_v1_1" in piv_ic:
        gain_order = [int(c) for c in (piv_ic["rasnet_v1_1"] - piv_ic["swinunetr_v1_1"]).sort_values(ascending=False).index]
        gain_ic = next((c for c in gain_order if c not in {med_ic, low_ic}), gain_order[0])
    else:
        gain_ic = int(ras_ic.iloc[-3]["case_id"])
    ic_selected = [("imagecas_median", med_ic), ("imagecas_rasnet_gain", gain_ic), ("imagecas_challenging", low_ic)]

    # Select 2 representative ASOCA cases (median Diseased + median Normal)
    as_all = pd.concat(
        [se.read_rows(repo_root / q1_cfg["study"]["existing_asoca_per_case_csv"]), se.read_rows(out_dir / "asoca_per_case_modern.csv")],
        ignore_index=True,
    ).drop_duplicates(["model", "case_id", "recipe"], keep="last")
    as_r4 = as_all[as_all["recipe"] == PRIMARY_RECIPE_V11]
    ras_as = as_r4[as_r4["model"] == "rasnet_v1_1"]
    dis_sub = ras_as[ras_as["subgroup"] == "Diseased"].sort_values("dice")
    nor_sub = ras_as[ras_as["subgroup"] == "Normal"].sort_values("dice")
    as_selected = [
        ("asoca_diseased_median", str(dis_sub.iloc[len(dis_sub) // 2]["case_id"])),
        ("asoca_normal_median", str(nor_sub.iloc[len(nor_sub) // 2]["case_id"])),
    ]

    ic_pairs = resolve_case_pairs(str(dataset_root), [cid for _, cid in ic_selected], check_headers=False)
    manifest = json.loads((repo_root / q1_cfg["study"]["existing_asoca_manifest_json"]).read_text(encoding="utf-8"))
    as_map = {str(r["case_id"]): (Path(r["image_nifti_path"]), Path(r["label_nifti_path"])) for r in manifest["intact_cases"]}

    # Run inference one model at a time across the 5 showcase scans to keep VRAM low
    ic_preds: dict[int, dict[str, tuple[np.ndarray, float]]] = {cid: {} for _, cid in ic_selected}
    as_preds: dict[str, dict[str, tuple[np.ndarray, float]]] = {cid: {} for _, cid in as_selected}
    piv_as = as_r4.pivot(index="case_id", columns="model", values="dice")

    for m in overlay_models:
        if m in MODERN_MODELS:
            model_obj, _ = load_modern_model_for_eval(q1_cfg, m, repo_root, device)
        else:
            model_obj, _ = load_model_for_eval(strategy_cfg, m, repo_root, device)
        sw_bs = _model_sw_batch_size(q1_cfg, strategy_cfg, m)
        tau = float(taus[m]["sw050_gauss_tta8"])

        for _, cid in ic_selected:
            img_p, lbl_p = ic_pairs[cid]
            _, sp_zyx = load_gt_zyx(lbl_p)
            if m == "nnunet_v2":
                p8 = infer_nnunet_probability(model_obj, str(img_p), tta=True)
            else:
                _, p8 = infer_monai_v11_1pass_and_tta8(
                    model_obj, img_p, transform, roi_xyz,
                    float(eval_cfg["sw_overlap"]), str(eval_cfg["sw_mode"]),
                    float(eval_cfg.get("sw_sigma_scale", 0.125)), sw_bs, device,
                )
            mask, _ = prune_components((p8 >= tau).astype(np.uint8), spacing_zyx=sp_zyx, keep_top_k=2, connectivity=26)
            ic_preds[cid][m] = (mask.astype(bool), float(piv_ic.loc[cid, m]))

        for _, cid in as_selected:
            img_p, lbl_p = as_map[cid]
            _, sp_zyx = load_gt_zyx(lbl_p)
            if m == "nnunet_v2":
                p8 = infer_nnunet_probability(model_obj, str(img_p), tta=True)
            else:
                _, p8 = infer_monai_v11_1pass_and_tta8(
                    model_obj, img_p, transform, roi_xyz,
                    float(eval_cfg["sw_overlap"]), str(eval_cfg["sw_mode"]),
                    float(eval_cfg.get("sw_sigma_scale", 0.125)), sw_bs, device,
                )
            mask, _ = prune_components((p8 >= tau).astype(np.uint8), spacing_zyx=sp_zyx, keep_top_k=2, connectivity=26)
            as_preds[cid][m] = (mask.astype(bool), float(piv_as.loc[cid, m]))

        del model_obj
        if device.type == "cuda":
            torch.cuda.empty_cache()

    saved: list[Path] = []
    for tag, cid in ic_selected:
        img_p, lbl_p = ic_pairs[cid]
        img_zyx = sitk.GetArrayFromImage(sitk.ReadImage(str(img_p)))
        gt_zyx, _ = load_gt_zyx(lbl_p)
        saved.append(
            render_case_comparison_overlay(
                img_zyx, gt_zyx, ic_preds[cid],
                title=f"ImageCAS Test-150 ({tag}, case {cid})",
                out_path=ov_dir / f"{tag}_case{cid}.png",
            )
        )
    for tag, cid in as_selected:
        img_p, lbl_p = as_map[cid]
        img_zyx = sitk.GetArrayFromImage(sitk.ReadImage(str(img_p)))
        gt_zyx, _ = load_gt_zyx(lbl_p)
        saved.append(
            render_case_comparison_overlay(
                img_zyx, gt_zyx, as_preds[cid],
                title=f"ASOCA Zero-Shot ({tag}, {cid} — Lumen-Width Shift)",
                out_path=ov_dir / f"{tag}_{cid}.png",
            )
        )
    write_q1_stage_manifest(
        out_dir,
        "overlays",
        repo_root,
        {
            "overlay_models": overlay_models,
            "imagecas_cases": ic_selected,
            "asoca_cases": as_selected,
            "files": [p.name for p in saved],
        },
    )
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Amendment §9 Q1 Modern Baselines Orchestrator")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "retrain_v1_1" / "configs" / "q1_modern_baselines.yaml")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("train", "record_checkpoints", "val", "lock", "test", "timing", "asoca", "gflops", "stats", "overlays"),
    )
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    q1_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    strategy_cfg = yaml.safe_load((REPO_ROOT / q1_cfg["study"]["strategy_a_config"]).read_text(encoding="utf-8"))
    ckpts_root = REPO_ROOT / q1_cfg["study"]["checkpoints_dir"]
    logs_root = REPO_ROOT / q1_cfg["study"]["logs_dir"]
    cache_root = REPO_ROOT / q1_cfg["study"]["cache_dir"]
    out_dir = REPO_ROOT / q1_cfg["study"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ginfo = se.git_info(REPO_ROOT, code_paths=Q1_CODE_PATHS)
    if ginfo["dirty_code"] and not args.allow_dirty and args.stage in (
        "train", "val", "lock", "test", "timing", "asoca", "gflops", "stats", "overlays"
    ):
        raise SystemExit("Refusing to run Amendment §9 stage with git.dirty_code=True. Commit locally first.")

    models = list(args.models) if args.models else list(q1_cfg["evaluation"]["models_order"])
    splits_raw = json.loads((REPO_ROOT / strategy_cfg["study"]["splits_file"]).read_text(encoding="utf-8"))
    parts = validate_splits(splits_raw)

    if args.stage == "train":
        q_status = logs_root / "queue_status_modern.json"
        spec_by_name = {s["name"]: s for s in q1_cfg["models"]}
        for m in models:
            if m not in spec_by_name:
                raise SystemExit(f"Unknown modern baseline model: {m}")
            spec = spec_by_name[m]
            train_modern_model(
                strategy_cfg=strategy_cfg,
                model_spec=spec,
                cache_root=cache_root,
                ckpt_dir=ckpts_root / spec["name"],
                log_dir=logs_root / spec["name"],
                train_ids=sorted(parts["train"]),
                val_ids=sorted(parts["val"]),
                device_str=args.device,
                queue_status_path=q_status,
            )
        return 0

    if args.stage == "record_checkpoints":
        recs = []
        for spec in q1_cfg["models"]:
            name = spec["name"]
            cdir = ckpts_root / name
            ldir = logs_root / name
            man = json.loads((ldir / "train_manifest.json").read_text(encoding="utf-8"))
            bp, fp = cdir / "best_model.pth", cdir / f"final_epoch{strategy_cfg['training']['epochs']}.pth"
            recs.append(
                {
                    "model": name, "n_params": int(man["n_params"]), "best_epoch": int(man["best_epoch"]),
                    "best_val94_dice": float(man["best_val_dice"]),
                    "best_model_path": str(bp.relative_to(REPO_ROOT).as_posix()), "best_size_bytes": int(bp.stat().st_size),
                    "best_sha256": se.sha256_file(bp),
                    "final_model_path": str(fp.relative_to(REPO_ROOT).as_posix()), "final_size_bytes": int(fp.stat().st_size),
                    "final_sha256": se.sha256_file(fp),
                }
            )
        out_p = out_dir / "checkpoint_hashes_modern.json"
        atomic_write_json({"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": recs}, out_p)
        print(f"Recorded modern checkpoint hashes -> {out_p}", flush=True)
        return 0

    dataset_root = resolve_dataset_root(strategy_cfg, REPO_ROOT)

    if args.stage == "val":
        run_stage_val_modern(q1_cfg, strategy_cfg, REPO_ROOT, dataset_root, models, device_str=args.device)
        return 0
    if args.stage == "lock":
        val_df = se.read_rows(out_dir / "val_grid_scores_modern.csv")
        payload = build_strategy_a_lock(val_df, splits_raw, models=models, allow_partial=False)
        payload["protocol_version"] = PROTOCOL_VERSION_Q1
        sha = write_strategy_a_lock(out_dir / "locked_recipes_modern.json", payload)
        write_q1_stage_manifest(out_dir, "lock", REPO_ROOT, {"lock_sha256": sha, "models": models})
        print(json.dumps(payload["thresholds"], indent=2), flush=True)
        print(f"MODERN LOCK SHA-256: {sha}", flush=True)
        return 0
    if args.stage == "test":
        run_stage_test_modern(q1_cfg, strategy_cfg, REPO_ROOT, dataset_root, models, device_str=args.device)
        return 0
    if args.stage == "timing":
        run_stage_timing_modern(q1_cfg, strategy_cfg, REPO_ROOT, dataset_root, models, device_str=args.device)
        return 0
    if args.stage == "asoca":
        run_stage_asoca_modern(q1_cfg, strategy_cfg, REPO_ROOT, models, device_str=args.device)
        return 0
    if args.stage == "gflops":
        p = run_stage_gflops_all_8(q1_cfg, strategy_cfg, REPO_ROOT, device_str=args.device)
        print(f"Wrote 8-model efficiency table -> {p}", flush=True)
        return 0
    if args.stage == "stats":
        p = run_stage_stats_and_figures(q1_cfg, REPO_ROOT)
        print(f"Wrote combined 8-model report -> {p}", flush=True)
        return 0
    if args.stage == "overlays":
        figs = run_stage_overlays(q1_cfg, strategy_cfg, REPO_ROOT, dataset_root, device_str=args.device)
        print(f"Wrote {len(figs)} qualitative overlays -> {out_dir / 'qualitative_overlays'}", flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
