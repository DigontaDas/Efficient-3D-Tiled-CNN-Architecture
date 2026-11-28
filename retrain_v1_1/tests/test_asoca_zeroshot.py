"""Unit tests for Section 8 ASOCA zero-shot external cross-dataset validation (Rule 6: Tests First)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrain_v1_1.src import asoca_zeroshot as az  # noqa: E402
from retrain_v1_1.src.eval_pipeline import MODELS_V11, PRIMARY_RECIPE_V11, RECIPES_V11, write_strategy_a_lock  # noqa: E402


def _write_synthetic_lps_nrrd_pair(
    ct_path: Path,
    gt_path: Path,
    shape_zyx: tuple[int, int, int] = (16, 20, 24),
    spacing_xyz: tuple[float, float, float] = (0.35, 0.40, 0.625),
    marker_hu: int = 450,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic LPS .nrrd (CTCA, Annotation) pair with asymmetric marker foreground."""
    rng = np.random.default_rng(1234)
    img_arr = rng.integers(-200, 100, size=shape_zyx, dtype=np.int32)
    lbl_arr = np.zeros(shape_zyx, dtype=np.uint8)
    # Asymmetric region so flipping Y (LPS -> LAS) changes array indices visibly
    lbl_arr[4:10, 2:7, 10:18] = 1
    img_arr[lbl_arr == 1] = int(marker_hu)

    img = sitk.GetImageFromArray(img_arr)
    lbl = sitk.GetImageFromArray(lbl_arr)
    origin = (-100.0, -120.0, 50.0)
    lps_dir = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # LPS identity
    for s in (img, lbl):
        s.SetSpacing(spacing_xyz)
        s.SetOrigin(origin)
        s.SetDirection(lps_dir)

    ct_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(ct_path))
    sitk.WriteImage(lbl, str(gt_path))
    return img_arr, lbl_arr


def test_lps_to_las_conversion_preserves_spacing_voxels_and_alignment(tmp_path: Path):
    """LPS -> LAS conversion preserves spacing, foreground voxel count, and exact image-label alignment."""
    asoca_root = tmp_path / "asoca_raw"
    cache_dir = tmp_path / "cache_las"
    out_dir = tmp_path / "results_asoca"

    spacing_xyz = (0.35, 0.40, 0.625)
    _, orig_lbl = _write_synthetic_lps_nrrd_pair(
        asoca_root / "Diseased" / "CTCA" / "Diseased_1.nrrd",
        asoca_root / "Diseased" / "Annotations" / "Diseased_1.nrrd",
        spacing_xyz=spacing_xyz,
        marker_hu=450,
    )
    orig_fg = int((orig_lbl > 0).sum())

    manifest = az.prepare_asoca_las_dataset(
        asoca_root=asoca_root,
        cache_nifti_dir=cache_dir,
        results_dir=out_dir,
        target_orientation="LAS",
    )
    assert manifest["n_intact"] == 1
    assert manifest["n_excluded"] == 0
    rec = manifest["intact_cases"][0]
    assert rec["case_id"] == "Diseased_1"
    assert rec["subgroup"] == "Diseased"
    assert rec["original_orientation"] == "LPS"
    assert rec["target_orientation"] == "LAS"
    assert rec["fg_voxels"] == orig_fg

    img_las = sitk.ReadImage(rec["image_nifti_path"])
    lbl_las = sitk.ReadImage(rec["label_nifti_path"])
    orienter = sitk.DICOMOrientImageFilter()
    assert orienter.GetOrientationFromDirectionCosines(img_las.GetDirection()) == "LAS"
    assert orienter.GetOrientationFromDirectionCosines(lbl_las.GetDirection()) == "LAS"
    assert np.allclose(img_las.GetSpacing(), spacing_xyz, atol=1e-4)
    assert np.allclose(lbl_las.GetSpacing(), spacing_xyz, atol=1e-4)
    assert img_las.GetSize() == lbl_las.GetSize()

    arr_i = sitk.GetArrayFromImage(img_las)
    arr_l = sitk.GetArrayFromImage(lbl_las)
    assert int((arr_l > 0).sum()) == orig_fg
    # Every foreground voxel must still have the exact marker HU intensity -> zero misalignment
    assert np.all(arr_i[arr_l > 0] == 450)
    # Verify LPS->LAS flipped the Y axis (orig Y=[2:7] in size 20 -> flipped Y=[13:18])
    assert arr_l[4:10, 13:18, 10:18].sum() == orig_fg

    # Idempotent crash-safe re-run skips existing verified NIfTI cleanly
    mtime_before = Path(rec["image_nifti_path"]).stat().st_mtime_ns
    manifest2 = az.prepare_asoca_las_dataset(
        asoca_root=asoca_root,
        cache_nifti_dir=cache_dir,
        results_dir=out_dir,
        target_orientation="LAS",
    )
    assert manifest2["n_intact"] == 1
    assert Path(rec["image_nifti_path"]).stat().st_mtime_ns == mtime_before


def test_audit_excludes_missing_or_corrupt_and_ignores_testset(tmp_path: Path):
    """Missing/corrupt pairs are cleanly logged as exclusions and unlabeled Testset_* folders are ignored."""
    asoca_root = tmp_path / "asoca_raw"
    cache_dir = tmp_path / "cache_las"
    out_dir = tmp_path / "results_asoca"

    _write_synthetic_lps_nrrd_pair(
        asoca_root / "Diseased" / "CTCA" / "Diseased_1.nrrd",
        asoca_root / "Diseased" / "Annotations" / "Diseased_1.nrrd",
    )
    _write_synthetic_lps_nrrd_pair(
        asoca_root / "Normal" / "CTCA" / "Normal_1.nrrd",
        asoca_root / "Normal" / "Annotations" / "Normal_1.nrrd",
    )
    # Normal_13: label exists, CTCA missing (simulates CompressedVersion-001.zip CRC error)
    _, _ = _write_synthetic_lps_nrrd_pair(
        tmp_path / "discard_ct.nrrd",
        asoca_root / "Normal" / "Annotations" / "Normal_13.nrrd",
    )
    # Normal_14: corrupt CTCA bytes
    (asoca_root / "Normal" / "CTCA" / "Normal_14.nrrd").write_bytes(b"NOT_A_VALID_NRRD_FILE")
    _, _ = _write_synthetic_lps_nrrd_pair(
        tmp_path / "discard_ct2.nrrd",
        asoca_root / "Normal" / "Annotations" / "Normal_14.nrrd",
    )
    # Unlabeled Testset_* files that MUST be ignored completely
    (asoca_root / "Diseased" / "Testset_Disease").mkdir(parents=True, exist_ok=True)
    (asoca_root / "Diseased" / "Testset_Disease" / "0.nrrd").write_bytes(b"UNLABELED_TEST")
    (asoca_root / "Normal" / "Testset_Normal").mkdir(parents=True, exist_ok=True)
    (asoca_root / "Normal" / "Testset_Normal" / "0.nrrd").write_bytes(b"UNLABELED_TEST")

    manifest = az.prepare_asoca_las_dataset(
        asoca_root=asoca_root,
        cache_nifti_dir=cache_dir,
        results_dir=out_dir,
        target_orientation="LAS",
    )
    assert manifest["n_intact"] == 2
    assert manifest["n_excluded"] == 2
    assert [c["case_id"] for c in manifest["intact_cases"]] == ["Diseased_1", "Normal_1"]
    excl_ids = {c["case_id"]: c["reason"] for c in manifest["excluded_cases"]}
    assert set(excl_ids) == {"Normal_13", "Normal_14"}
    assert "missing" in excl_ids["Normal_13"].lower()
    assert "read_error" in excl_ids["Normal_14"].lower()
    assert (out_dir / "asoca_manifest.json").is_file()


def test_lock_loader_strictly_reuses_val94_lock_and_rejects_tampering(tmp_path: Path):
    """ASOCA strictly reuses ImageCAS Val-94 locked_recipes.json verified against .sha256 with zero tuning."""
    splits_path = REPO_ROOT / "Phase3_Local_Integration" / "splits_final.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    val_ids = sorted(int(c) for c in splits["val"])

    lock_path = tmp_path / "locked_recipes.json"
    payload = {
        "protocol_version": "strategy-a-retrain-v1.1",
        "split": "val",
        "case_ids": val_ids,
        "models": list(MODELS_V11),
        "modes": ["sw050_gauss_1pass", "sw050_gauss_tta8"],
        "grid": [round(0.10 + 0.05 * i, 2) for i in range(13)],
        "thresholds": {
            m: {"sw050_gauss_1pass": 0.50, "sw050_gauss_tta8": 0.45 if m != "nnunet_v2" else 0.20}
            for m in MODELS_V11
        },
    }
    sha = write_strategy_a_lock(lock_path, payload)
    loaded, got_sha = az.load_asoca_frozen_lock(lock_path, splits, models=list(MODELS_V11), require_committed=False)
    assert got_sha == sha
    assert loaded["thresholds"]["nnunet_v2"]["sw050_gauss_tta8"] == 0.20
    assert loaded["thresholds"]["rasnet_v1_1"]["sw050_gauss_tta8"] == 0.45

    # Tampering with lock JSON without matching .sha256 must fail loudly
    tampered = json.loads(lock_path.read_text(encoding="utf-8"))
    tampered["thresholds"]["rasnet_v1_1"]["sw050_gauss_tta8"] = 0.30
    lock_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="SHA-256"):
        az.load_asoca_frozen_lock(lock_path, splits, models=list(MODELS_V11), require_committed=False)


def test_asoca_done_keys_string_ids_crash_safe_dedup_and_tail_repair(tmp_path: Path):
    """String case_id resume handles duplicate retries and truncated crash tails safely."""
    csv_path = tmp_path / "asoca_per_case.csv"
    rows = []
    # Complete case: Diseased_1 has all 4 distinct recipes
    for r in RECIPES_V11:
        rows.append({"model": "rasnet_v1_1", "case_id": "Diseased_1", "subgroup": "Diseased", "recipe": r, "dice": 0.8})
    # Repeated retries of ONLY R1 (4 rows, 1 recipe) must NOT count as done!
    for _ in range(4):
        rows.append({"model": "rasnet_v1_1", "case_id": "Normal_2", "subgroup": "Normal", "recipe": "R1_raw_1pass", "dice": 0.7})
    pd.DataFrame(rows).to_csv(csv_path, index=False, lineterminator="\n")
    # Simulate power-loss truncated last line without trailing newline
    with open(csv_path, "ab") as f:
        f.write(b"rasnet_v1_1,Normal_3,Normal,R1_raw_1pass,0.75")

    done = az.asoca_done_keys(csv_path, rows_per_case=4)
    assert done == {("rasnet_v1_1", "Diseased_1")}
    assert ("rasnet_v1_1", "Normal_2") not in done
    assert ("rasnet_v1_1", "Normal_3") not in done


def test_subgroup_aggregation_and_strict_empty_prediction_counting(tmp_path: Path):
    """Subgroup stats (Normal vs Diseased) and strict empty-prediction tracking never drop empties silently."""
    rng = np.random.default_rng(7)
    rows = []
    cases = [(f"Diseased_{i}", "Diseased") for i in range(1, 7)] + [(f"Normal_{i}", "Normal") for i in range(1, 7)]
    offsets = {
        "rasnet_v1_1": 0.03,
        "segresnet_v1_1": 0.01,
        "nnunet_v2": 0.02,
        "vnet_v1_1": -0.02,
        "ablation_no_attn_v1_1": 0.02,
        "ablation_no_ds_v1_1": 0.015,
    }
    for m in MODELS_V11:
        for cid, sg in cases:
            for rec in RECIPES_V11:
                is_empty = (m == "vnet_v1_1" and cid == "Normal_1" and rec == PRIMARY_RECIPE_V11)
                base_d = float(np.clip(0.80 + offsets[m] + rng.normal(0, 0.01), 0.1, 0.99))
                rows.append(
                    {
                        "model": m,
                        "case_id": cid,
                        "subgroup": sg,
                        "recipe": rec,
                        "tau": 0.50 if m != "nnunet_v2" else 0.20,
                        "status": "prediction_empty" if is_empty else "ok",
                        "dice": 0.0 if is_empty else base_d,
                        "iou": 0.0 if is_empty else base_d / (2 - base_d),
                        "precision": np.nan if is_empty else float(np.clip(base_d + 0.02, 0.1, 0.99)),
                        "recall": 0.0 if is_empty else float(np.clip(base_d - 0.02, 0.1, 0.99)),
                        "hd95": np.nan if is_empty else float(5.0 - 10.0 * offsets[m] + rng.uniform(0, 1)),
                        "asd": np.nan if is_empty else float(1.0 + rng.uniform(0, 0.3)),
                        "cldice": 0.0 if is_empty else float(np.clip(base_d + 0.03, 0.1, 0.99)),
                        "centerline_recall": 0.0 if is_empty else float(np.clip(base_d + 0.01, 0.1, 0.99)),
                        "components_total": 0 if is_empty else 4,
                    }
                )
    df = pd.DataFrame(rows)
    overall, by_sg, fam, ni = az.compute_asoca_stats(df, n_boot=200, seed=42, ni_margin=-0.005)

    # Check overall & subgroup coverage
    assert set(by_sg["subgroup"].unique()) == {"Diseased", "Normal"}
    assert set(fam["cohort"].unique()) == {"Overall", "Diseased", "Normal"}
    assert set(ni["cohort"].unique()) == {"Overall", "Diseased", "Normal"}

    # Strict empty prediction accounting on vnet_v1_1 R4 (Normal_1 empty)
    v_ov = overall[(overall["model"] == "vnet_v1_1") & (overall["recipe"] == PRIMARY_RECIPE_V11)].iloc[0]
    assert int(v_ov["n_empty_pred"]) == 1
    assert int(v_ov["n_ok"]) == 11
    assert float(v_ov["precision_strict_mean"]) < float(v_ov["precision_mean"])

    v_norm = by_sg[
        (by_sg["subgroup"] == "Normal") & (by_sg["model"] == "vnet_v1_1") & (by_sg["recipe"] == PRIMARY_RECIPE_V11)
    ].iloc[0]
    assert int(v_norm["n_empty_pred"]) == 1
    assert int(v_norm["n_ok"]) == 5

    # Paired family FC (rasnet_v1_1 vs vnet_v1_1) must report n_excluded_nan == 1 on precision/hd95
    fc_prec = fam[
        (fam["cohort"] == "Overall")
        & (fam["recipe"] == PRIMARY_RECIPE_V11)
        & (fam["family"] == "FC_rasnet_vs_vnet")
        & (fam["metric"] == "precision")
    ].iloc[0]
    assert int(fc_prec["n_excluded_nan"]) == 1
    assert int(fc_prec["n"]) == 11

    # End-to-end report & 3 publication figures
    manifest_stub = {
        "n_intact": 12,
        "n_excluded": 1,
        "subgroup_counts": {"Diseased": 6, "Normal": 6},
        "excluded_cases": [{"case_id": "Normal_13", "subgroup": "Normal", "reason": "missing_file"}],
        "target_orientation": "LAS",
    }
    rep = az.write_asoca_report(tmp_path, overall, by_sg, fam, ni, manifest_stub, lock_sha256="deadbeef" * 8)
    text = rep.read_text(encoding="utf-8")
    assert "Zero-Shot" in text
    assert "Normal_13" in text
    assert "WARNING" in text  # because 1 empty prediction existed
    assert "Diseased" in text and "Normal" in text

    figs = az.make_asoca_figures(overall, by_sg, df, tmp_path)
    assert len(figs) == 3
    for f in figs:
        assert f.is_file() and f.stat().st_size > 1000


def test_config_only_asoca_root_no_hardcode_in_source():
    """Rule 1: ASOCA dataset root lives strictly in config YAML, never hardcoded in Python."""
    cfg_path = REPO_ROOT / "retrain_v1_1" / "configs" / "asoca_zeroshot.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "asoca_root" in cfg["dataset"]
    src_text = (REPO_ROOT / "retrain_v1_1" / "src" / "asoca_zeroshot.py").read_text(encoding="utf-8")
    assert "C:/Asoca" not in src_text
    assert "C:\\Asoca" not in src_text
