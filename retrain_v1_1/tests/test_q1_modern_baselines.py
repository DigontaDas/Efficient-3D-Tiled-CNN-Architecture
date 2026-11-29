"""Unit tests for Amendment §9 Q1 Modern Baselines (SwinUNETR + MedNeXt-S, GFLOPs & Overlays).

Rule 6: Written BEFORE implementation of `retrain_v1_1/src/q1_modern_baselines.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrain_v1_1.src import q1_modern_baselines as q1  # noqa: E402
from retrain_v1_1.src.eval_pipeline import PRIMARY_RECIPE_V11, RECIPES_V11  # noqa: E402


def test_preregistration_section9_and_config_isolation():
    """Amendment §9 exists, config is isolated, and zero hardcoded dataset paths appear in code."""
    prereg = (REPO_ROOT / "BENCHMARK_PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "## 9. Amendment: Q1 Modern Baselines Supplement" in prereg
    assert "swinunetr_v1_1" in prereg
    assert "mednext_s_v1_1" in prereg
    assert "FG_rasnet_vs_swinunetr" in prereg
    assert "FH_rasnet_vs_mednext_s" in prereg

    cfg = yaml.safe_load((REPO_ROOT / "retrain_v1_1" / "configs" / "q1_modern_baselines.yaml").read_text(encoding="utf-8"))
    assert cfg["study"]["results_dir"] == "retrain_v1_1/results_q1_modern_baselines"
    assert [m["name"] for m in cfg["models"]] == ["swinunetr_v1_1", "mednext_s_v1_1"]
    src_text = (REPO_ROOT / "retrain_v1_1" / "src" / "q1_modern_baselines.py").read_text(encoding="utf-8")
    assert "C:/Asoca" not in src_text and "C:\\Asoca" not in src_text
    assert "C:\\Thesis_RASNET" not in src_text


def test_modern_models_factory_shapes_and_checkpoint_gradient_parity():
    """SwinUNETR & MedNeXt-S instantiate cleanly; stage checkpointing preserves exact forward/backward parity."""
    # 1. SwinUNETR (use tiny feature_size=12 on CPU; >=64 along one dim so 32x downsample bottleneck has >1 voxel for InstanceNorm3d)
    swin_small = q1.build_modern_baseline_model(arch="swinunetr", feature_size=12, use_checkpoint=True)
    x = torch.randn(1, 1, 64, 32, 32)
    swin_small.train()
    out_tr = swin_small(x)
    assert isinstance(out_tr, torch.Tensor) and out_tr.shape == (1, 2, 64, 32, 32)
    swin_small.eval()
    with torch.no_grad():
        assert swin_small(x).shape == (1, 2, 64, 32, 32)

    # 2. MedNeXt-S with vs without stage-level gradient checkpointing -> identical outputs & gradients
    torch.manual_seed(0)
    m_nockpt = q1.build_modern_baseline_model(arch="mednext_s", kernel_size=3, enable_ds=True, use_checkpoint=False)
    m_ckpt = q1.build_modern_baseline_model(arch="mednext_s", kernel_size=3, enable_ds=True, use_checkpoint=True)
    m_ckpt.load_state_dict(m_nockpt.state_dict(), strict=True)
    assert sum(p.numel() for p in m_ckpt.parameters()) == 5_552_842

    x1 = torch.randn(1, 1, 32, 32, 32, requires_grad=False)
    x2 = x1.detach().clone()
    m_nockpt.train()
    m_ckpt.train()
    y1 = m_nockpt(x1)
    y2 = m_ckpt(x2)
    assert isinstance(y2, (tuple, list)) and len(y2) == 5
    assert [tuple(t.shape) for t in y2] == [
        (1, 2, 32, 32, 32),
        (1, 2, 16, 16, 16),
        (1, 2, 8, 8, 8),
        (1, 2, 4, 4, 4),
        (1, 2, 2, 2, 2),
    ]
    for t1, t2 in zip(y1, y2):
        assert torch.allclose(t1, t2, atol=1e-5)

    loss_fn = q1.FlexibleMultiScaleDiceCEDSLoss(main_weight=1.0, aux_weights=(0.5, 0.25, 0.125, 0.0625))
    tgt = torch.zeros(1, 1, 32, 32, 32, dtype=torch.long)
    tgt[:, :, 10:18, 10:18, 10:18] = 1
    l1 = loss_fn(y1, tgt)
    l2 = loss_fn(y2, tgt)
    assert torch.allclose(l1, l2, atol=1e-5)
    l1.backward()
    l2.backward()
    for (n1, p1), (n2, p2) in zip(m_nockpt.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch in {n1}"

    # Eval mode returns single main-resolution tensor
    m_ckpt.eval()
    with torch.no_grad():
        ev_out = m_ckpt(x2.detach())
    assert isinstance(ev_out, torch.Tensor) and ev_out.shape == (1, 2, 32, 32, 32)


def test_flexible_multiscale_loss_matches_single_and_4scale_ds():
    """FlexibleMultiScaleDiceCEDSLoss works for single tensor (SwinUNETR) and 4-scale DS (MedNeXt-S)."""
    loss_single = q1.FlexibleMultiScaleDiceCEDSLoss(main_weight=1.0, aux_weights=())
    tgt = torch.zeros(2, 1, 32, 32, 32, dtype=torch.long)
    tgt[:, :, 15, 15, 8:24] = 1  # thin 1-voxel vessel preserved by max_pool3d

    main = torch.randn(2, 2, 32, 32, 32)
    ls = loss_single(main, tgt)
    assert torch.isfinite(ls) and ls.item() > 0.0

    aux = [
        torch.randn(2, 2, 16, 16, 16),
        torch.randn(2, 2, 8, 8, 8),
        torch.randn(2, 2, 4, 4, 4),
        torch.randn(2, 2, 2, 2, 2),
    ]
    loss_ds = q1.FlexibleMultiScaleDiceCEDSLoss(main_weight=1.0, aux_weights=(0.5, 0.25, 0.125, 0.0625))
    ld = loss_ds((main, *aux), tgt)
    assert torch.isfinite(ld) and ld.item() > 0.0

    # Length mismatch must fail loudly
    with pytest.raises(ValueError, match="aux"):
        loss_ds((main, aux[0], aux[1]), tgt)


def test_combined_8model_stats_families_and_ni_and_report(tmp_path: Path):
    """Combined 8-model stats compute FG (vs SwinUNETR), FH (vs MedNeXt-S), NI (-0.005), and report."""
    rng = np.random.default_rng(11)
    models = [
        "rasnet_v1_1", "segresnet_v1_1", "nnunet_v2", "vnet_v1_1",
        "ablation_no_attn_v1_1", "ablation_no_ds_v1_1",
        "swinunetr_v1_1", "mednext_s_v1_1",
    ]
    offsets = {
        "rasnet_v1_1": 0.02, "mednext_s_v1_1": 0.015, "nnunet_v2": 0.012,
        "segresnet_v1_1": 0.01, "ablation_no_attn_v1_1": 0.014, "ablation_no_ds_v1_1": 0.011,
        "swinunetr_v1_1": -0.015, "vnet_v1_1": -0.02,
    }
    rows = []
    for m in models:
        for cid in range(1, 13):
            for rec in RECIPES_V11:
                d = float(np.clip(0.80 + offsets[m] + rng.normal(0, 0.008), 0.1, 0.99))
                rows.append(
                    {
                        "model": m,
                        "case_id": cid,
                        "recipe": rec,
                        "tau": 0.50,
                        "status": "ok",
                        "dice": d,
                        "iou": d / (2 - d),
                        "precision": float(np.clip(d + 0.02, 0.1, 0.99)),
                        "recall": float(np.clip(d - 0.02, 0.1, 0.99)),
                        "hd95": float(8.0 - 30.0 * offsets[m] + rng.uniform(0, 1)),
                        "asd": float(1.4 + rng.uniform(0, 0.3)),
                        "cldice": float(np.clip(d + 0.04, 0.1, 0.99)),
                        "centerline_recall": float(np.clip(d + 0.02, 0.1, 0.99)),
                        "components_total": 5,
                    }
                )
    df = pd.DataFrame(rows)
    summ, fam, ni = q1.compute_modern_combined_stats(df, cohort_label="ImageCAS_Test150", n_boot=200, seed=42)
    assert set(summ["model"].unique()) == set(models)
    assert set(fam["family"].unique()) == {"FG_rasnet_vs_swinunetr", "FH_rasnet_vs_mednext_s"}
    r4_ni = ni[ni["recipe"] == PRIMARY_RECIPE_V11]
    assert set(r4_ni["comparator"].unique()) == {"swinunetr_v1_1", "mednext_s_v1_1"}
    sw_ni = r4_ni[r4_ni["comparator"] == "swinunetr_v1_1"].iloc[0]
    assert bool(sw_ni["non_inferior"]) is True
    assert bool(sw_ni["superior"]) is True


def test_single_patch_gflops_and_qualitative_overlay_helpers(tmp_path: Path):
    """Single-patch FLOPs helper, stage manifest writer, and qualitative TP/FP/FN overlay renderer run cleanly."""
    m_swin = q1.build_modern_baseline_model(arch="swinunetr", feature_size=12, use_checkpoint=False).eval()
    gflops_swin = q1.measure_single_patch_gflops(m_swin, input_shape=(1, 1, 64, 32, 32))
    assert np.isfinite(gflops_swin) and gflops_swin > 0.0

    m_med = q1.build_modern_baseline_model(arch="mednext_s", kernel_size=3, enable_ds=True, use_checkpoint=False).eval()
    gflops_med = q1.measure_single_patch_gflops(m_med, input_shape=(1, 1, 32, 32, 32))
    assert np.isfinite(gflops_med) and gflops_med > 0.0

    man_p = q1.write_q1_stage_manifest(tmp_path, "unit_test", REPO_ROOT, {"models": ["swinunetr_v1_1"]})
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["stage"] == "unit_test"
    assert "git" in man and "source_sha256" in man and "env" in man
    assert "retrain_v1_1/src/q1_modern_baselines.py" in man["source_sha256"]
    assert "retrain_v1_1/configs/q1_modern_baselines.yaml" in man["source_sha256"]
    assert "retrain_v1_1/configs/strategy_a.yaml" in man["source_sha256"]

    # Synthetic 3D volume + GT + 2 model masks -> render TP/FP/FN MIP + axial slice figure
    img = np.random.default_rng(0).normal(100, 50, size=(16, 32, 32)).astype(np.float32)
    gt = np.zeros((16, 32, 32), dtype=bool)
    gt[6:10, 10:22, 12:20] = True
    pred_a = gt.copy()
    pred_a[6:10, 22:24, 12:20] = True  # slight FP
    pred_b = gt.copy()
    pred_b[6:10, 10:14, 12:20] = False  # slight FN

    out_png = tmp_path / "overlay_test.png"
    q1.render_case_comparison_overlay(
        img_zyx=img,
        gt_zyx=gt,
        preds_by_model={"rasnet_v1_1": (pred_a, 0.90), "swinunetr_v1_1": (pred_b, 0.78)},
        title="Synthetic Case Comparison",
        out_path=out_png,
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000
