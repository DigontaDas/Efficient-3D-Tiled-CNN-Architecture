# Amendment §9 — Modern Baselines (`SwinUNETR` & `MedNeXt-S`) State Handoff

- **Protocol:** `BENCHMARK_PREREGISTRATION.md` Section 9 (`APPROVED BY USER 2026-11-29`)
- **Local Commits (NOT pushed):** `6a883c2` → `01831c5` (`git.dirty_code = False`)
- **Isolated Directory:** `modern_baselines_v1_1/` (`checkpoints/` gitignored, `logs/`, `results/`, `STATE_HANDOFF.md`)
- **Read-Only Inputs:** `retrain_v1_1/cache/tf_ac5dfd145db81bfa/` (`784` cases), `retrain_v1_1/cache/asoca_las_nifti/` (`39` cases), `retrain_v1_1/results/`, `retrain_v1_1/results_asoca_zeroshot/`
- **Current State:** **`TRAINING mednext_s_v1_1`**
  - **`swinunetr_v1_1`:** **DONE (`200 / 200`)** — `DONE.flag` + `best_model.pth` + `final_epoch200.pth` + `train_manifest.json` saved (`best_val94_dice = 0.7849 @ Ep 200`; Ep 20 `0.6830` → Ep 40 `0.7195` → Ep 60 `0.7469` → Ep 80 `0.7697` → Ep 100 `0.7693` → Ep 120 `0.7664` → Ep 140 `0.7736` → Ep 160 `0.7799` → Ep 180 `0.7838` → Ep 200 `0.7849`).
  - **`mednext_s_v1_1`:** **RUNNING (`0 -> 200`)** (`5.553 M` params, native 4-scale halved DS, stage checkpointing, `~8.8 GB` reserved VRAM, ~12–13 h).
- **Last Updated (UTC):** `2026-12-02T01:48Z`

## Stage Checklist
- [ ] `train` (`swinunetr_v1_1`: **200/200 DONE**; `mednext_s_v1_1`: **IN PROGRESS**)
- [ ] `record_checkpoints` + `CHECKPOINTS.md` §1C local commit
- [ ] `val` (Val-94 widened `[0.10..0.70]` grid)
- [ ] `lock` (`modern_baselines_v1_1/results/locked_recipes_modern.json` + `.sha256` local commit)
- [ ] `test` (ImageCAS Test-150 retrospective, R1–R4)
- [ ] `timing` (Val-only `n=10` full-volume runtime & peak VRAM)
- [ ] `asoca` (Zero-shot ASOCA `N=39`, zero tuning)
- [ ] `gflops` (All 8 models single-patch GFLOPs/latency/VRAM)
- [ ] `stats` (Combined 8-model ImageCAS + ASOCA tables, Holm `FG`/`FH`, NI `-0.005`, Pareto figures)
- [ ] `overlays` (Qualitative 3D MIP + axial TP/FP/FN overlays)

## One-Command Crash-Safe Resume Instructions (PowerShell)
```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$PY = "C:\Thesis_RASNET_env\bench\Scripts\python.exe"

# 1. Resume training cleanly (auto-skips completed swinunetr_v1_1, resumes mednext_s_v1_1 at epoch+1)
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage train --models swinunetr_v1_1 mednext_s_v1_1

# 2. Record checkpoint SHA-256 hashes (append CHECKPOINTS.md §1C and commit locally)
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage record_checkpoints

# 3. Val-94 grid sweep and lock thresholds
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage val --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage lock --models swinunetr_v1_1 mednext_s_v1_1
# Commit modern_baselines_v1_1/results/locked_recipes_modern.json + .sha256 locally before Test/ASOCA!

# 4. Test-150, Val timing, ASOCA zero-shot, 8-model GFLOPs, stats, and overlays
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage test --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage timing --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage asoca --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage gflops
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage stats
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage overlays
```
