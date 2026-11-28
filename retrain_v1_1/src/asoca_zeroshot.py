"""Pre-registered Zero-Shot External Cross-Dataset Validation on ASOCA (Amendment §8).

Strict guardrails:
  - Config-only dataset path (`retrain_v1_1/configs/asoca_zeroshot.yaml` or `ASOCA_DATA_ROOT`).
  - Strictly ZERO threshold or post-processing tuning on ASOCA: reuses committed ImageCAS
    Val-94 `locked_recipes.json` verified against `locked_recipes.sha256`.
  - Symmetric `LPS -> LAS` orientation conversion into gitignored `retrain_v1_1/cache/asoca_las_nifti/`
    with automated spacing, voxel-count, and image-label geometry integrity checks.
  - Crash-safe per-case resume across all 6 frozen models in priority order using
    string-safe `asoca_done_keys()` + `repair_csv_tail()` + `os.fsync()`.
  - Outputs written exclusively to `retrain_v1_1/results_asoca_zeroshot/`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark import symmetric_eval as se
from benchmark.adapters.nnunet_adapter import infer_nnunet_probability
from benchmark.metrics import compute_metrics
from benchmark.postprocess import prune_components
from retrain_v1_1.src.eval_pipeline import (
    FAMILIES_V11,
    MODELS_V11,
    PRIMARY_RECIPE_V11,
    RECIPES_V11,
    _analyze_family_v11,
    infer_monai_v11_1pass_and_tta8,
    load_gt_zyx,
    load_model_for_eval,
    load_strategy_a_lock,
    paired_noninferiority_v11,
)
from retrain_v1_1.src.train import atomic_write_json
from retrain_v1_1.src.transforms import build_deterministic_preprocess

PROTOCOL_VERSION_ASOCA = "asoca-zeroshot-v1.1"
ASOCA_CODE_PATHS = ("retrain_v1_1/src", "retrain_v1_1/configs", "benchmark")
DEFAULT_PRIORITY_MODELS = (
    "rasnet_v1_1",
    "segresnet_v1_1",
    "nnunet_v2",
    "vnet_v1_1",
    "ablation_no_attn_v1_1",
    "ablation_no_ds_v1_1",
)


def _natural_sort_key(text: str) -> tuple[Any, ...]:
    return tuple(int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(text)))


def resolve_asoca_root(cfg: dict[str, Any]) -> Path:
    """Resolve ASOCA dataset root strictly from env override or config YAML (Rule 1)."""
    env_root = os.environ.get("ASOCA_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    ds_root = cfg.get("dataset", {}).get("asoca_root")
    if not ds_root:
        raise RuntimeError("dataset.asoca_root missing in asoca_zeroshot.yaml")
    return Path(str(ds_root))


def _geometry_matches(img: sitk.Image, lbl: sitk.Image) -> bool:
    return (
        img.GetSize() == lbl.GetSize()
        and bool(np.allclose(img.GetSpacing(), lbl.GetSpacing(), atol=1e-4))
        and bool(np.allclose(img.GetOrigin(), lbl.GetOrigin(), atol=1e-3))
        and bool(np.allclose(img.GetDirection(), lbl.GetDirection(), atol=1e-4))
    )


def _atomic_write_sitk_nifti(image: sitk.Image, target_path: Path) -> None:
    """Atomically write a SimpleITK image as `.nii.gz` so interruption never leaves corrupt files."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.stem}.tmp.nii.gz")
    if tmp_path.exists():
        tmp_path.unlink()
    sitk.WriteImage(image, str(tmp_path))
    os.replace(tmp_path, target_path)


def _verify_existing_las_pair(
    img_nifti: Path,
    lbl_nifti: Path,
    expected_ori: str,
    expected_spacing_xyz: tuple[float, ...],
    expected_fg_voxels: int,
) -> bool:
    if not (img_nifti.is_file() and lbl_nifti.is_file()):
        return False
    try:
        orienter = sitk.DICOMOrientImageFilter()
        img = sitk.ReadImage(str(img_nifti))
        lbl = sitk.ReadImage(str(lbl_nifti))
        if orienter.GetOrientationFromDirectionCosines(img.GetDirection()) != expected_ori:
            return False
        if orienter.GetOrientationFromDirectionCosines(lbl.GetDirection()) != expected_ori:
            return False
        if not _geometry_matches(img, lbl):
            return False
        if not np.allclose(img.GetSpacing(), expected_spacing_xyz, atol=1e-4):
            return False
        if int((sitk.GetArrayFromImage(lbl) > 0).sum()) != int(expected_fg_voxels):
            return False
        return True
    except Exception:
        return False


def prepare_asoca_las_dataset(
    asoca_root: str | Path,
    cache_nifti_dir: str | Path,
    results_dir: str | Path,
    subgroups: tuple[str, ...] | list[str] = ("Diseased", "Normal"),
    ctca_subdir: str = "CTCA",
    annotation_subdir: str = "Annotations",
    target_orientation: str = "LAS",
) -> dict[str, Any]:
    """Audit ASOCA labeled pairs, log exclusions, and symmetrically convert LPS -> LAS NIfTI."""
    asoca_root = Path(asoca_root)
    cache_dir = Path(cache_nifti_dir)
    out_dir = Path(results_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    orienter = sitk.DICOMOrientImageFilter()
    intact_cases: list[dict[str, Any]] = []
    excluded_cases: list[dict[str, Any]] = []
    subgroup_counts: dict[str, int] = {str(sg): 0 for sg in subgroups}

    for sg in subgroups:
        sg_root = asoca_root / sg
        ct_dir = sg_root / ctca_subdir
        gt_dir = sg_root / annotation_subdir

        # Strictly collect ONLY labeled .nrrd stems under CTCA/ and Annotations/ (ignores Testset_*)
        ct_stems = {p.stem for p in ct_dir.glob("*.nrrd")} if ct_dir.is_dir() else set()
        gt_stems = {p.stem for p in gt_dir.glob("*.nrrd")} if gt_dir.is_dir() else set()
        all_stems = sorted(ct_stems | gt_stems, key=_natural_sort_key)

        for cid in all_stems:
            ct_p = ct_dir / f"{cid}.nrrd"
            gt_p = gt_dir / f"{cid}.nrrd"
            if not ct_p.is_file() or not gt_p.is_file():
                excluded_cases.append(
                    {
                        "case_id": cid,
                        "subgroup": sg,
                        "reason": f"missing_file (ct_exists={ct_p.is_file()}, gt_exists={gt_p.is_file()})",
                        "ct_path": str(ct_p),
                        "gt_path": str(gt_p),
                    }
                )
                continue

            try:
                img_raw = sitk.ReadImage(str(ct_p))
                lbl_raw = sitk.ReadImage(str(gt_p))
                arr_i_raw = sitk.GetArrayFromImage(img_raw)
                arr_l_raw = sitk.GetArrayFromImage(lbl_raw)
            except Exception as exc:
                excluded_cases.append(
                    {
                        "case_id": cid,
                        "subgroup": sg,
                        "reason": f"read_error: {type(exc).__name__}: {exc}",
                        "ct_path": str(ct_p),
                        "gt_path": str(gt_p),
                    }
                )
                continue

            if not _geometry_matches(img_raw, lbl_raw):
                excluded_cases.append(
                    {
                        "case_id": cid,
                        "subgroup": sg,
                        "reason": "geometry_mismatch_between_ct_and_annotation",
                        "ct_path": str(ct_p),
                        "gt_path": str(gt_p),
                    }
                )
                continue

            if not np.all(np.isfinite(arr_i_raw)):
                excluded_cases.append(
                    {
                        "case_id": cid,
                        "subgroup": sg,
                        "reason": "non_finite_ct_intensities",
                        "ct_path": str(ct_p),
                        "gt_path": str(gt_p),
                    }
                )
                continue

            uniq_l = sorted(int(v) for v in np.unique(arr_l_raw))
            fg_raw = int((arr_l_raw > 0).sum())
            if fg_raw == 0 or not set(uniq_l).issubset({0, 1}):
                excluded_cases.append(
                    {
                        "case_id": cid,
                        "subgroup": sg,
                        "reason": f"invalid_label (unique={uniq_l}, fg_voxels={fg_raw})",
                        "ct_path": str(ct_p),
                        "gt_path": str(gt_p),
                    }
                )
                continue

            orig_img_ori = orienter.GetOrientationFromDirectionCosines(img_raw.GetDirection())
            orig_lbl_ori = orienter.GetOrientationFromDirectionCosines(lbl_raw.GetDirection())
            if orig_img_ori != orig_lbl_ori:
                excluded_cases.append(
                    {
                        "case_id": cid,
                        "subgroup": sg,
                        "reason": f"orientation_mismatch (ct={orig_img_ori}, gt={orig_lbl_ori})",
                        "ct_path": str(ct_p),
                        "gt_path": str(gt_p),
                    }
                )
                continue

            img_nifti = cache_dir / sg / f"{cid}_0000.nii.gz"
            lbl_nifti = cache_dir / sg / f"{cid}.nii.gz"

            # Reorient both image and label symmetrically via DICOMOrient(..., target_orientation)
            img_las = sitk.DICOMOrient(img_raw, target_orientation)
            lbl_las = sitk.DICOMOrient(lbl_raw, target_orientation)
            expected_spacing = tuple(float(s) for s in img_las.GetSpacing())

            if not _verify_existing_las_pair(img_nifti, lbl_nifti, target_orientation, expected_spacing, fg_raw):
                # Verify orientation, spacing, geometry, and voxel-count invariance prior to export
                got_img_ori = orienter.GetOrientationFromDirectionCosines(img_las.GetDirection())
                got_lbl_ori = orienter.GetOrientationFromDirectionCosines(lbl_las.GetDirection())
                if got_img_ori != target_orientation or got_lbl_ori != target_orientation:
                    raise RuntimeError(f"Failed to orient {cid} to {target_orientation}: {(got_img_ori, got_lbl_ori)}")
                if not _geometry_matches(img_las, lbl_las):
                    raise RuntimeError(f"Post-reorientation geometry mismatch for {cid}")
                fg_las = int((sitk.GetArrayFromImage(lbl_las) > 0).sum())
                if fg_las != fg_raw:
                    raise RuntimeError(f"Foreground voxel count changed on reorientation for {cid}: {fg_raw} -> {fg_las}")
                if not np.allclose(sorted(img_raw.GetSpacing()), sorted(img_las.GetSpacing()), atol=1e-4):
                    raise RuntimeError(f"Physical spacing changed on reorientation for {cid}")

                _atomic_write_sitk_nifti(img_las, img_nifti)
                _atomic_write_sitk_nifti(sitk.Cast(lbl_las > 0, sitk.sitkUInt8), lbl_nifti)

                # Round-trip verification on written NIfTI pair
                if not _verify_existing_las_pair(img_nifti, lbl_nifti, target_orientation, expected_spacing, fg_raw):
                    raise RuntimeError(f"Round-trip NIfTI verification failed for {cid}")

            subgroup_counts[str(sg)] += 1
            intact_cases.append(
                {
                    "case_id": cid,
                    "subgroup": sg,
                    "original_orientation": orig_img_ori,
                    "target_orientation": target_orientation,
                    "size_xyz": [int(v) for v in img_las.GetSize()],
                    "spacing_xyz": [round(float(v), 6) for v in expected_spacing],
                    "fg_voxels": fg_raw,
                    "source_ct_nrrd": str(ct_p),
                    "source_gt_nrrd": str(gt_p),
                    "image_nifti_path": str(img_nifti),
                    "label_nifti_path": str(lbl_nifti),
                    "image_nifti_sha256": se.sha256_file(img_nifti),
                    "label_nifti_sha256": se.sha256_file(lbl_nifti),
                }
            )

    manifest = {
        "protocol_version": PROTOCOL_VERSION_ASOCA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "asoca_root": str(asoca_root),
        "cache_nifti_dir": str(cache_dir),
        "target_orientation": target_orientation,
        "n_intact": len(intact_cases),
        "n_excluded": len(excluded_cases),
        "subgroup_counts": subgroup_counts,
        "intact_cases": intact_cases,
        "excluded_cases": excluded_cases,
    }
    atomic_write_json(manifest, out_dir / "asoca_manifest.json")
    return manifest


def load_asoca_frozen_lock(
    lock_path: str | Path,
    splits: dict[str, list[int]],
    models: list[str] | tuple[str, ...] = DEFAULT_PRIORITY_MODELS,
    repo_root: Path | None = None,
    require_committed: bool = True,
) -> tuple[dict[str, Any], str]:
    """Strictly reuse committed ImageCAS Val-94 locked_recipes.json with zero tuning on ASOCA."""
    lock_p = Path(lock_path)
    lock_data, sha = load_strategy_a_lock(lock_p, splits=splits, models=models, allow_smoke=False)
    if require_committed:
        if repo_root is None:
            repo_root = REPO_ROOT
        se.assert_lock_committed(repo_root, lock_p)
    return lock_data, sha


def asoca_done_keys(csv_path: str | Path, rows_per_case: int = len(RECIPES_V11)) -> set[tuple[str, str]]:
    """String-keyed crash-safe resume check: repairs truncated tail and dedups per-row identity."""
    p = Path(csv_path)
    df = se.read_rows(p)
    if df.empty:
        return set()
    if "recipe" in df.columns:
        df = df.drop_duplicates(subset=["model", "case_id", "recipe"], keep="last")
    counts = df.groupby(["model", "case_id"]).size()
    return {(str(m), str(c)) for (m, c), n in counts.items() if int(n) >= int(rows_per_case)}


def evaluate_asoca_four_recipes_case(
    model: str,
    case_id: str,
    subgroup: str,
    prob_1pass: np.ndarray,
    prob_tta8: np.ndarray,
    gt_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    lock_thresholds: dict[str, float],
    keep_top_k: int = 2,
    connectivity: int = 26,
) -> list[dict[str, Any]]:
    """Compute surface-v1 metrics for R1..R4 on one ASOCA scan using locked ImageCAS Val-94 tau*."""
    specs = [
        ("R1_raw_1pass", prob_1pass, 0.50, None),
        ("R2_raw_tta8", prob_tta8, 0.50, None),
        ("R3_tuned_1pass_top2", prob_1pass, float(lock_thresholds["sw050_gauss_1pass"]), keep_top_k),
        ("R4_tuned_tta8_top2", prob_tta8, float(lock_thresholds["sw050_gauss_tta8"]), keep_top_k),
    ]
    rows: list[dict[str, Any]] = []
    for recipe, prob, tau, top_k in specs:
        raw = (prob >= tau).astype(np.uint8)
        mask, cc = prune_components(raw, spacing_zyx=spacing_zyx, keep_top_k=top_k, connectivity=connectivity)
        m = compute_metrics(mask.astype(bool), gt_zyx, spacing_zyx)
        rows.append(
            {
                "model": str(model),
                "case_id": str(case_id),
                "subgroup": str(subgroup),
                "recipe": recipe,
                "tau": round(float(tau), 4),
                **m,
                **cc,
            }
        )
    return rows


def run_asoca_stage_infer(
    asoca_cfg: dict[str, Any],
    strategy_cfg: dict[str, Any],
    repo_root: Path,
    models: list[str] | tuple[str, ...],
    device_str: str = "cuda",
    require_committed_lock: bool = True,
) -> Path:
    """Run crash-safe zero-shot ASOCA inference across all frozen models in exact priority order."""
    out_dir = repo_root / asoca_cfg["study"]["results_dir"]
    manifest_path = out_dir / "asoca_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing ASOCA manifest (run --stage prep first): {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    intact_cases = manifest["intact_cases"]
    if not intact_cases:
        raise RuntimeError("No intact ASOCA cases found in asoca_manifest.json")

    splits = json.loads((repo_root / strategy_cfg["study"]["splits_file"]).read_text(encoding="utf-8"))
    lock_path = repo_root / asoca_cfg["study"]["locked_recipes_path"]
    lock, lock_sha = load_asoca_frozen_lock(
        lock_path,
        splits=splits,
        models=models,
        repo_root=repo_root,
        require_committed=require_committed_lock,
    )

    eval_cfg = strategy_cfg["evaluation"]
    asoca_eval_cfg = asoca_cfg["evaluation"]
    device = torch.device(device_str)
    env = se.env_info()
    fp = {
        "protocol_version": PROTOCOL_VERSION_ASOCA,
        "code_digest": se.code_digest(repo_root, paths=ASOCA_CODE_PATHS),
        "locked_recipes_sha256": lock_sha,
        "manifest_n_intact": int(manifest["n_intact"]),
        "sw_batch_size": int(eval_cfg["sw_batch_size"]),
        "device": str(device),
        "torch": env.get("torch"),
        "monai": env.get("monai"),
    }
    se.check_or_write_fingerprint(out_dir, fp)

    csv_path = out_dir / "asoca_per_case.csv"
    done = asoca_done_keys(csv_path, rows_per_case=len(RECIPES_V11))
    transform = build_deterministic_preprocess(strategy_cfg["preprocessing"], with_label=False, track_meta=True)
    roi_xyz = tuple(int(v) for v in eval_cfg["roi_size_xyz"])
    keep_top_k = int(asoca_eval_cfg.get("keep_top_k", 2))
    connectivity = int(asoca_eval_cfg.get("connectivity", 26))

    for m in models:
        todo = [rec for rec in intact_cases if (str(m), str(rec["case_id"])) not in done]
        if not todo:
            print(f"[asoca] {m}: all {len(intact_cases)} cases already done", flush=True)
            continue
        model_obj, meta = load_model_for_eval(strategy_cfg, m, repo_root, device)
        print(
            f"[asoca] {m}: running {len(todo)}/{len(intact_cases)} cases "
            f"(lock={lock_sha[:12]}, ckpt={meta['checkpoint_sha256'][:12]})",
            flush=True,
        )
        t0 = time.time()
        for idx, rec in enumerate(todo, 1):
            cid = str(rec["case_id"])
            sg = str(rec["subgroup"])
            img_p = Path(rec["image_nifti_path"])
            lbl_p = Path(rec["label_nifti_path"])
            gt_zyx, sp_zyx = load_gt_zyx(lbl_p)
            if m == "nnunet_v2":
                p1 = infer_nnunet_probability(model_obj, str(img_p), tta=False)
                p8 = infer_nnunet_probability(model_obj, str(img_p), tta=True)
            else:
                p1, p8 = infer_monai_v11_1pass_and_tta8(
                    model_obj,
                    img_p,
                    transform,
                    roi_xyz,
                    float(eval_cfg["sw_overlap"]),
                    str(eval_cfg["sw_mode"]),
                    float(eval_cfg.get("sw_sigma_scale", 0.125)),
                    int(eval_cfg["sw_batch_size"]),
                    device,
                )
            if p1.shape != gt_zyx.shape or p8.shape != gt_zyx.shape:
                raise RuntimeError(f"Shape mismatch on {m}/{cid}: p1={p1.shape}, p8={p8.shape}, gt={gt_zyx.shape}")
            rows = evaluate_asoca_four_recipes_case(
                model=m,
                case_id=cid,
                subgroup=sg,
                prob_1pass=p1,
                prob_tta8=p8,
                gt_zyx=gt_zyx,
                spacing_zyx=sp_zyx,
                lock_thresholds=lock["thresholds"][m],
                keep_top_k=keep_top_k,
                connectivity=connectivity,
            )
            se.append_rows(csv_path, rows)
            if idx % 10 == 0 or idx == len(todo):
                print(f"  [asoca/{m}] {idx}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        del model_obj
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return csv_path


def compute_asoca_stats(
    per_case_df: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = 42,
    ni_margin: float = -0.005,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute overall + subgroup summaries, 5 Holm families, and Dice NI (-0.005) on ASOCA."""
    df = per_case_df.drop_duplicates(subset=["model", "case_id", "recipe"], keep="last").copy()
    overall = se.summarize(df)

    sg_frames: list[pd.DataFrame] = []
    subgroups = sorted(df["subgroup"].dropna().unique())
    for sg in subgroups:
        s_df = se.summarize(df[df["subgroup"] == sg])
        s_df.insert(0, "subgroup", str(sg))
        sg_frames.append(s_df)
    by_subgroup = pd.concat(sg_frames, ignore_index=True) if sg_frames else pd.DataFrame()

    fam_rows: list[dict[str, Any]] = []
    ni_rows: list[dict[str, Any]] = []
    cohorts: list[tuple[str, pd.DataFrame]] = [("Overall", df)] + [
        (str(sg), df[df["subgroup"] == sg]) for sg in subgroups
    ]
    for cohort_name, c_df in cohorts:
        for recipe in sorted(c_df["recipe"].unique()):
            role = "primary" if recipe == PRIMARY_RECIPE_V11 else "secondary"
            sub = c_df[c_df["recipe"] == recipe]
            tables = {m: g for m, g in sub.groupby("model")}
            for fam_name, hyps in FAMILIES_V11.items():
                valid_hyps = [h for h in hyps if h[0] in tables and h[1] in tables]
                if not valid_hyps:
                    continue
                for r in _analyze_family_v11(tables, valid_hyps, n_boot=int(n_boot), seed=int(seed)):
                    fam_rows.append({"cohort": cohort_name, "family": fam_name, "recipe": recipe, "role": role, **r})
            if "rasnet_v1_1" in tables and "nnunet_v2" in tables:
                ni_rows.append(
                    {
                        "cohort": cohort_name,
                        "recipe": recipe,
                        "role": role,
                        **paired_noninferiority_v11(
                            tables["rasnet_v1_1"],
                            tables["nnunet_v2"],
                            metric="dice",
                            margin=float(ni_margin),
                            n_boot=int(n_boot),
                            seed=int(seed),
                        ),
                    }
                )

    return overall, by_subgroup, pd.DataFrame(fam_rows), pd.DataFrame(ni_rows)


def write_asoca_report(
    out_dir: Path,
    overall: pd.DataFrame,
    by_subgroup: pd.DataFrame,
    fam: pd.DataFrame,
    ni: pd.DataFrame,
    manifest: dict[str, Any],
    lock_sha256: str,
) -> Path:
    """Write ASOCA_ZEROSHOT_RESULTS.md with overall + Normal/Diseased tables and full disclosures."""
    out_dir = Path(out_dir)

    def _fmt(row, col):
        return f"{row[f'{col}_mean']:.4f} ± {row[f'{col}_sd']:.4f}"

    def _model_table(df_sub: pd.DataFrame) -> list[str]:
        rows = [
            "| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in df_sub.sort_values("dice_mean", ascending=False).iterrows():
            rows.append(
                f"| {r['model']} | {r['tau']:.2f} | {int(r['n'])} | {_fmt(r, 'dice')} | {_fmt(r, 'precision')} | "
                f"{r['precision_strict_mean']:.4f} | {_fmt(r, 'recall')} | {_fmt(r, 'hd95')} | "
                f"{_fmt(r, 'asd')} | {_fmt(r, 'cldice')} | {int(r['n_empty_pred'])} |"
            )
        return rows

    def _fam_table(sub: pd.DataFrame) -> list[str]:
        rows = [
            "| Cohort | Recipe | Family | A vs B | Metric | Mean Diff (A−B) | 95% CI (10k boot) | p | Holm p | W/T/L | n excl. |",
            "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in sub.iterrows():
            rows.append(
                f"| {r['cohort']} | {r['recipe']} | {r['family']} | {r['a']} vs {r['b']} | {r['metric']} | "
                f"{r['mean_difference']:+.4f} | [{r['diff_ci95_lo']:+.4f}, {r['diff_ci95_hi']:+.4f}] | "
                f"{r['p']:.3g} | {r['holm_p']:.3g} | {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} | "
                f"{int(r.get('n_excluded_nan', 0))} |"
            )
        return rows

    def _ni_table(sub: pd.DataFrame) -> list[str]:
        rows = [
            "| Cohort | Recipe | n | Mean Diff | Median Diff | 95% CI (10k boot) | Wilcoxon p | W/T/L | Non-inferior (> −0.005) | Superior (> 0) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for _, r in sub.iterrows():
            rows.append(
                f"| {r['cohort']} | {r['recipe']} | {int(r['n'])} | {r['mean_diff']:+.4f} | {r['median_diff']:+.4f} | "
                f"[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] | {r['p_wilcoxon']:.3g} | "
                f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} | {bool(r['non_inferior'])} | {bool(r['superior'])} |"
            )
        return rows

    sg_counts = manifest.get("subgroup_counts", {})
    excl_list = manifest.get("excluded_cases", [])
    excl_str = (
        "; ".join(f"`{e['case_id']}` ({e['reason']})" for e in excl_list)
        if excl_list
        else "None"
    )
    lines = [
        "# Zero-Shot External Cross-Dataset Validation on ASOCA (`retrain_v1_1/results_asoca_zeroshot`)",
        "",
        "> **Zero-Shot External Scope Notice:** All 6 frozen models were trained exclusively on ImageCAS (`200` epochs) and evaluated on ASOCA (`LPS -> LAS` symmetrically oriented) with **strictly zero retraining and zero ASOCA threshold tuning**, reusing each model's committed ImageCAS `Val-94` locked `τ*` (`locked_recipes.json` SHA-256: `"
        + str(lock_sha256)
        + "`).",
        "",
        f"- **Evaluated Cohort:** `N = {int(manifest.get('n_intact', 0))}` verified intact pairs (`Diseased = {int(sg_counts.get('Diseased', 0))}`, `Normal = {int(sg_counts.get('Normal', 0))}`), target orientation `{manifest.get('target_orientation', 'LAS')}`.",
        f"- **Pre-Registered Exclusions (`{int(manifest.get('n_excluded', 0))}`):** {excl_str}. Unlabeled `Testset_*` folders excluded.",
        "",
    ]

    n_empty = int(overall["n_empty_pred"].sum()) if len(overall) else 0
    n_excl = int(fam[fam["cohort"] == "Overall"]["n_excluded_nan"].fillna(0).sum()) if len(fam) else 0
    if n_empty or n_excl:
        lines += [
            f"> **WARNING:** `{n_empty}` empty prediction(s) and `{n_excl}` NaN-excluded overall pair-comparison(s) occurred. Report these counts alongside every claim.",
            "",
        ]

    lines += [
        f"## PRIMARY Result (Pre-Registered): `{PRIMARY_RECIPE_V11}` — Overall",
        "",
        *_model_table(overall[overall["recipe"] == PRIMARY_RECIPE_V11]),
        "",
        f"### Primary `{PRIMARY_RECIPE_V11}` Stratified by Subgroup (`Normal` vs `Diseased`)",
        "",
    ]
    for sg in ("Normal", "Diseased"):
        sub = by_subgroup[(by_subgroup["subgroup"] == sg) & (by_subgroup["recipe"] == PRIMARY_RECIPE_V11)]
        if len(sub):
            lines += [f"#### {sg} (`n = {int(sub['n'].iloc[0])}`)", "", *_model_table(sub), ""]

    lines += [
        "### Pre-Declared Hypothesis Families (Holm Within Family, Primary R4)",
        "",
        *_fam_table(fam[fam["role"] == "primary"]),
        "",
        "### Dice Non-Inferiority: `rasnet_v1_1` vs `nnunet_v2` (Margin −0.005, Primary R4)",
        "",
        *_ni_table(ni[ni["recipe"] == PRIMARY_RECIPE_V11]),
        "",
        "## Secondary Recipes (Descriptive Only — Overall)",
        "",
    ]
    for recipe in sorted(r for r in overall["recipe"].unique() if r != PRIMARY_RECIPE_V11):
        lines += [f"### `{recipe}`", "", *_model_table(overall[overall["recipe"] == recipe]), ""]
    lines += [
        "### Secondary Non-Inferiority (Overall & Subgroups)",
        "",
        *_ni_table(ni[ni["recipe"] != PRIMARY_RECIPE_V11]),
        "",
    ]

    report_path = out_dir / "ASOCA_ZEROSHOT_RESULTS.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return report_path


def make_asoca_figures(
    overall: pd.DataFrame,
    by_subgroup: pd.DataFrame,
    per_case: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    """Generate 3 publication figures in `retrain_v1_1/results_asoca_zeroshot/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    saved: list[Path] = []
    r4 = per_case[per_case["recipe"] == PRIMARY_RECIPE_V11].copy()
    order = [m for m in DEFAULT_PRIORITY_MODELS if m in set(r4["model"])]

    # 1. Overall R4 Dice boxplots across all 6 models
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [r4[r4["model"] == m]["dice"].dropna().to_numpy(float) for m in order]
    ax.boxplot(data, tick_labels=order, showmeans=True)
    ax.set_ylabel("ASOCA Zero-Shot Dice (R4_tuned_tta8_top2)")
    ax.set_title(f"ASOCA External Zero-Shot Validation: Primary R4 Dice (N = {r4['case_id'].nunique()})")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = out_dir / "fig_asoca_r4_dice_overall_boxplots.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # 2. Normal vs Diseased subgroup comparison (mean +/- SD bars)
    fig, ax = plt.subplots(figsize=(10.5, 5))
    x = np.arange(len(order))
    width = 0.36
    sg_r4 = by_subgroup[by_subgroup["recipe"] == PRIMARY_RECIPE_V11]
    for idx, sg in enumerate(("Normal", "Diseased")):
        means = []
        sds = []
        for m in order:
            row = sg_r4[(sg_r4["subgroup"] == sg) & (sg_r4["model"] == m)]
            means.append(float(row["dice_mean"].iloc[0]) if len(row) else np.nan)
            sds.append(float(row["dice_sd"].iloc[0]) if len(row) else 0.0)
        offset = -width / 2 if idx == 0 else width / 2
        ax.bar(x + offset, means, width, yerr=sds, capsize=3, alpha=0.85, label=sg)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel("ASOCA Zero-Shot Dice (Mean ± SD)")
    ax.set_title("ASOCA Zero-Shot R4 Dice Stratified by Normal vs Diseased Subgroups")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = out_dir / "fig_asoca_r4_normal_vs_diseased.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # 3. Paired rasnet_v1_1 - nnunet_v2 Dice difference histogram
    if {"rasnet_v1_1", "nnunet_v2"} <= set(r4["model"]):
        merged = pd.merge(
            r4[r4["model"] == "rasnet_v1_1"][["case_id", "dice"]].rename(columns={"dice": "ras"}),
            r4[r4["model"] == "nnunet_v2"][["case_id", "dice"]].rename(columns={"dice": "nnu"}),
            on="case_id",
        )
        diff = (merged["ras"] - merged["nnu"]).to_numpy(float)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(diff, bins=min(20, max(6, len(diff) // 2)), alpha=0.8, edgecolor="black")
        ax.axvline(0.0, color="black", linestyle="--", label="Zero")
        ax.axvline(-0.005, color="red", linestyle=":", label="NI margin (-0.005)")
        ax.axvline(float(np.mean(diff)), color="blue", linestyle="-", label=f"Mean ({np.mean(diff):+.4f})")
        ax.set_xlabel("Paired Dice Difference (rasnet_v1_1 − nnunet_v2)")
        ax.set_ylabel("Case Count")
        ax.set_title(f"ASOCA Zero-Shot R4 Paired Dice Difference: RASNet-v1.1 vs nnU-Net V2 (N = {len(diff)})")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p3 = out_dir / "fig_asoca_r4_paired_diff_rasnet_vs_nnunet.png"
        fig.savefig(p3, dpi=180)
        plt.close(fig)
        saved.append(p3)

    return saved


def write_asoca_stage_manifest(out_dir: Path, stage: str, args, extra: dict[str, Any] | None = None) -> Path:
    payload = {
        "protocol_version": PROTOCOL_VERSION_ASOCA,
        "stage": stage,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": {k: str(v) for k, v in vars(args).items()},
        "git": se.git_info(REPO_ROOT, code_paths=ASOCA_CODE_PATHS),
        "env": se.env_info(),
        **(extra or {}),
    }
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    p = out_dir / f"manifest_{stage}_{stamp}.json"
    atomic_write_json(payload, p)
    return p


def main() -> int:
    parser = argparse.ArgumentParser(description="ASOCA Zero-Shot External Validation (Amendment §8)")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "retrain_v1_1" / "configs" / "asoca_zeroshot.yaml",
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=("prep", "infer", "stats", "all"),
    )
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    asoca_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    strategy_cfg = yaml.safe_load((REPO_ROOT / asoca_cfg["study"]["strategy_a_config"]).read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / asoca_cfg["study"]["results_dir"]
    cache_dir = REPO_ROOT / asoca_cfg["study"]["cache_nifti_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ginfo = se.git_info(REPO_ROOT, code_paths=ASOCA_CODE_PATHS)
    if ginfo["dirty_code"] and not args.allow_dirty and args.stage in ("infer", "all"):
        raise SystemExit("Refusing to run ASOCA GPU inference with git.dirty_code=True. Commit locally first.")

    models = list(args.models) if args.models else list(asoca_cfg["evaluation"]["models_priority_order"])

    if args.stage in ("prep", "all"):
        ds_cfg = asoca_cfg["dataset"]
        manifest = prepare_asoca_las_dataset(
            asoca_root=resolve_asoca_root(asoca_cfg),
            cache_nifti_dir=cache_dir,
            results_dir=out_dir,
            subgroups=ds_cfg["subgroups"],
            ctca_subdir=ds_cfg["ctca_subdir"],
            annotation_subdir=ds_cfg["annotation_subdir"],
            target_orientation=ds_cfg["target_orientation"],
        )
        write_asoca_stage_manifest(
            out_dir,
            "prep",
            args,
            {"n_intact": manifest["n_intact"], "n_excluded": manifest["n_excluded"]},
        )
        print(
            f"[asoca/prep] intact={manifest['n_intact']} excluded={manifest['n_excluded']} "
            f"subgroups={manifest['subgroup_counts']}",
            flush=True,
        )

    if args.stage in ("infer", "all"):
        csv_p = run_asoca_stage_infer(
            asoca_cfg=asoca_cfg,
            strategy_cfg=strategy_cfg,
            repo_root=REPO_ROOT,
            models=models,
            device_str=args.device,
            require_committed_lock=True,
        )
        write_asoca_stage_manifest(out_dir, "infer", args, {"asoca_per_case_csv": str(csv_p)})

    if args.stage in ("stats", "all"):
        manifest = json.loads((out_dir / "asoca_manifest.json").read_text(encoding="utf-8"))
        per_case = se.read_rows(out_dir / "asoca_per_case.csv").drop_duplicates(
            subset=["model", "case_id", "recipe"], keep="last"
        )
        ev = asoca_cfg["evaluation"]
        overall, by_sg, fam, ni = compute_asoca_stats(
            per_case,
            n_boot=int(ev.get("bootstrap_resamples", 10000)),
            seed=int(ev.get("bootstrap_seed", 42)),
            ni_margin=float(ev.get("ni_margin", -0.005)),
        )
        overall.to_csv(out_dir / "asoca_summary_overall.csv", index=False, lineterminator="\n")
        by_sg.to_csv(out_dir / "asoca_summary_by_subgroup.csv", index=False, lineterminator="\n")
        fam.to_csv(out_dir / "asoca_paired_stats_families.csv", index=False, lineterminator="\n")
        ni.to_csv(out_dir / "asoca_noninferiority_rasnet_vs_nnunet_dice.csv", index=False, lineterminator="\n")
        lock_sha = se.sha256_file(REPO_ROOT / asoca_cfg["study"]["locked_recipes_path"])
        rep_p = write_asoca_report(out_dir, overall, by_sg, fam, ni, manifest, lock_sha256=lock_sha)
        figs = make_asoca_figures(overall, by_sg, per_case, out_dir)
        write_asoca_stage_manifest(
            out_dir,
            "stats",
            args,
            {"report": str(rep_p), "figures": [str(f) for f in figs]},
        )
        print(f"[asoca/stats] Wrote report -> {rep_p} and {len(figs)} figure(s).", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
