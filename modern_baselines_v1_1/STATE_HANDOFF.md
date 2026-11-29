# Amendment §9 — Modern Baselines (`SwinUNETR` & `MedNeXt-S`) State Handoff

- **Protocol:** `BENCHMARK_PREREGISTRATION.md` Section 9 (`APPROVED BY USER 2026-11-29`)
- **Isolated Directory:** `modern_baselines_v1_1/` (`checkpoints/` gitignored, `logs/`, `results/`, `STATE_HANDOFF.md`)
- **Read-Only Inputs:** `retrain_v1_1/cache/tf_ac5dfd145db81bfa/`, `retrain_v1_1/cache/asoca_las_nifti/`, `retrain_v1_1/results/`, `retrain_v1_1/results_asoca_zeroshot/`
- **Current Stage:** `PRE-FLIGHT READY` (starting `--stage train`)
- **Models & Order:** `swinunetr_v1_1` (`62.187 M`) → `mednext_s_v1_1` (`5.553 M`)
- **Last Updated (UTC):** `2026-11-29`

## Stage Checklist
- [ ] `train` (`swinunetr_v1_1` 200 ep, `mednext_s_v1_1` 200 ep)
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
Every training epoch saves an atomic `latest_state.pt` (model, optimizer, scheduler, scaler, RNG, `log_rows`) and writes `DONE.flag` at epoch 200. Every evaluation stage (`val`, `test`, `asoca`) repairs truncated CSV tails (`repair_csv_tail`) and resumes per case via `os.fsync()`.

```powershell
$PY = "C:\Thesis_RASNET_env\bench\Scripts\python.exe"

# 1. Resume training (automatically skips completed models and resumes at epoch+1)
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage train --models swinunetr_v1_1 mednext_s_v1_1

# 2. Record checkpoint SHA-256 hashes (update CHECKPOINTS.md §1C and commit locally)
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage record_checkpoints

# 3. Resume Val-94 grid sweep and lock thresholds
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage val --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage lock --models swinunetr_v1_1 mednext_s_v1_1
# Commit modern_baselines_v1_1/results/locked_recipes_modern.json + .sha256 locally before Test/ASOCA!

# 4. Resume Test-150, Val timing, ASOCA zero-shot, 8-model GFLOPs, stats, and overlays
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage test --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage timing --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage asoca --models swinunetr_v1_1 mednext_s_v1_1
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage gflops
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage stats
& $PY -u -m retrain_v1_1.src.q1_modern_baselines --stage overlays
```
