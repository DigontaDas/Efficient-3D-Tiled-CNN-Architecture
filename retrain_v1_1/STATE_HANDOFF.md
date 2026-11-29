# Strategy A (`retrain_v1_1/`) Execution State & Resume Handoff

- **Saved At:** `2026-11-25T00:43+06:00` (`2026-11-24T18:43Z`)
- **Status:** **Cleanly Paused (Mid-Stage 5 Retrospective Test-150 Evaluation — `426 / 900` model-cases saved)** — background job (`task-645`) and watchdog timer (`task-661`) stopped cleanly; zero `python` processes running; zero `.tmp` files; GPU idle (`46 °C`, `714 / 16,376 MiB` VRAM).
- **Environment:** `C:\Thesis_RASNET_env\bench\Scripts\python.exe` | `NVIDIA GeForce RTX 4080 SUPER` (`16,376 MiB`) | Disk `C:\` Free: **`258.40 GB`** | `HEAD`: `0f1c380` (`git.dirty_code = false`, zero pushes).
- **Pre-Registration:** `BENCHMARK_PREREGISTRATION.md` Section 7 (approved & committed at `9d108e2`; Val-94 lock committed at `136c66d`).

---

## 1. Completed & Verified Stages

1. **Stage 1 — Transform-Hashed Cache (`--stage cache`) — `784 / 784` COMPLETE:**
   - Directory: `retrain_v1_1/cache/tf_ac5dfd145db81bfa/` (`51.24 GB`, lossless `blosc2` ZSTD-1 `float16` img + `uint8` lbl + `fg/bg` coords)
   - `transform_sha256`: `ac5dfd145db81bfa701d78517bcd46251097c37298ee7ac0a275a44306d8307a`

2. **Stage 2 — 200-Epoch Sequential Training (`--stage train`) — `5 / 5` COMPLETE (`DONE.flag`, all peaked @ ep `200`):**

| # | Model | Params | Raw `Val-94` Dice (`τ=0.50`, no CC) | Verified `best_model.pth` / `final_epoch200.pth` SHA-256 |
|---:|---|---:|---:|---|
| 1 | `rasnet_v1_1` | `4,706,657` | **`0.7940`** | `efa090871fa0ec6bd4b6f57cddb1d343f374488c8e0c14a9481b5efc6e092ab8` |
| 2 | `ablation_no_attn_v1_1` | `4,701,110` | **`0.7917`** | `a146dda1ed79b97e798d58969b8ee26e3e331df61526fb8b7bf493a90b0b84d5` |
| 3 | `ablation_no_ds_v1_1` | `4,706,461` | **`0.7908`** | `819f4035f3c97d79b76d7c89526b0f6a2a4bc1d66e1ca9bd2371eef8dac80ac3` |
| 4 | `segresnet_v1_1` | `4,700,914` | **`0.7872`** | `a512e2f72567f4f3a18a1b3072fdb5e3a48023081200873633a26e5b88d39f48` |
| 5 | `vnet_v1_1` | `45,599,452` | **`0.7783`** | `f7f8577274d4deb74e989f6352bfc729b9f235e0bf0cc002d60d27520592ceea` |
| 6 | `nnunet_v2` (frozen reuse) | `30,788,004` | — | `9accddf283b1c480e386f30f426b9200ca8d4aa1ecd70d5b5af0b8aad6058711` |

   - Recorded in `retrain_v1_1/results/checkpoint_hashes.json` and `CHECKPOINTS.md` §1B (committed at `136c66d`).

3. **Stage 3 & 4 — Symmetric Val-94 Grid (`[0.10..0.70]`) & Threshold Lock (`--stage val`, `--stage lock`) — COMPLETE & COMMITTED (`136c66d`):**
   - `retrain_v1_1/results/val_grid_scores.csv`: `14,664 / 14,664` rows (`6` models × `94` Val cases × `26` mode-thresholds).
   - `retrain_v1_1/results/locked_recipes.json` (`SHA-256: f94866305a202a13243814de6555632a05afed30058acd47ed7836b33acd0bbb`) + `.sha256` sidecar.
   - All `6` models peaked strictly interior (zero lower-edge clamp):
     - `rasnet_v1_1`: 1-pass `τ*=0.50` (`0.8040`) | TTA-8 `τ*=0.50` (`0.8057`)
     - `ablation_no_ds_v1_1`: 1-pass `τ*=0.50` (`0.8008`) | TTA-8 `τ*=0.40` (`0.8051`)
     - `ablation_no_attn_v1_1`: 1-pass `τ*=0.50` (`0.7999`) | TTA-8 `τ*=0.50` (`0.8038`)
     - `segresnet_v1_1`: 1-pass `τ*=0.50` (`0.7983`) | TTA-8 `τ*=0.50` (`0.8006`)
     - `vnet_v1_1`: 1-pass `τ*=0.40` (`0.7800`) | TTA-8 `τ*=0.35` (`0.7816`)
     - `nnunet_v2`: 1-pass `τ*=0.35` (`0.8075`) | TTA-8 `τ*=0.20` (`0.8098`)

---

## 2. Paused Stage — Retrospective Test-150 (`--stage test`)

- **File:** `retrain_v1_1/results/test_per_case.csv` (`400,781` bytes, tail verified intact via `repair_csv_tail`, `1,704 / 3,600` unique rows, `426 / 900` complete `4`-recipe model-cases, `0` partial cases, `0` empty predictions, `0` NaN Dice).
- **Per-model progress (exact user priority order):**
  1. `rasnet_v1_1`: **`150 / 150` DONE** (`600` rows — skipped automatically on resume)
  2. `segresnet_v1_1`: **`150 / 150` DONE** (`600` rows — skipped automatically on resume)
  3. `nnunet_v2`: **`126 / 150` DONE** (`504` rows, through `case_id=976` — resumes automatically at **`case_id=977`**, only `24` cases left)
  4. `vnet_v1_1`: `0 / 150` PENDING
  5. `ablation_no_attn_v1_1`: `0 / 150` PENDING
  6. `ablation_no_ds_v1_1`: `0 / 150` PENDING

---

## 3. Exact Commands to Resume Later (PowerShell, `C:\Thesis_RASNET`)

```powershell
$PY = "C:\Thesis_RASNET_env\bench\Scripts\python.exe"
Set-Location C:\Thesis_RASNET

# 1. Resume retrospective Test-150 in exact priority order (skips 426/900 completed model-cases automatically)
& $PY -u -m retrain_v1_1.src.run_strategy_a --stage test --models rasnet_v1_1 segresnet_v1_1 nnunet_v2 vnet_v1_1 ablation_no_attn_v1_1 ablation_no_ds_v1_1

# 2. Val-only full-volume timing & VRAM (n=10 Val cases + 1 warm-up per model)
& $PY -u -m retrain_v1_1.src.run_strategy_a --stage timing --models rasnet_v1_1 segresnet_v1_1 nnunet_v2 vnet_v1_1 ablation_no_attn_v1_1 ablation_no_ds_v1_1

# 3. Generate final ImageCAS Strategy A stats CSVs, report, and publication figures
& $PY -u -m retrain_v1_1.src.run_strategy_a --stage stats
```

## 4. Next Planned Step After ImageCAS `--stage stats`
- **Step 2 — Pre-registered Zero-Shot External Cross-Dataset Validation on ASOCA (`C:\Asoca Dataset`):**
  1. Add **Section 8** amendment to `BENCHMARK_PREREGISTRATION.md` (config-only path in `retrain_v1_1/configs/asoca_zeroshot.yaml`, `N = 39` verified intact pairs with `Normal_13` CTCA missing logged in `asoca_manifest.json`, symmetric `LPS -> LAS` conversion to gitignored `retrain_v1_1/cache/asoca_las_nifti/`, strictly zero tuning reusing `locked_recipes.json` + `.sha256`, crash-safe per-case resume across all 6 models in priority order, outputs strictly in `retrain_v1_1/results_asoca_zeroshot/`).
  2. Tests first (`retrain_v1_1/tests/test_asoca_zeroshot.py`), verify failing, implement, verify all test suites pass.
  3. Local commit (`git.dirty_code = false`, **NO `git push`**).
  4. Run ASOCA prep, 6-model inference, and overall + Normal/Diseased subgroup stats & figures, then stop and deliver the final decision report.
