# Strategy A (`retrain_v1_1/`) & ASOCA Zero-Shot Execution State

- **Completed At:** `2026-11-29T11:27+06:00` (`2026-11-29T05:27Z`)
- **Status:** **ALL PRE-REGISTERED EXPERIMENTS COMPLETE (ImageCAS Strategy A + ASOCA Zero-Shot External Validation)** — zero active GPU jobs, zero background tasks, zero Python processes, GPU idle (`41 °C`, `573 / 16,376 MiB` VRAM), Disk `C:\` Free: **`268.77 GB`**, `git.dirty_code = false`.
- **Pre-Registrations:**
  - `BENCHMARK_PREREGISTRATION.md` Section 7 (Strategy A upgraded 200-epoch retrain, committed `9d108e2`; Val-94 lock committed `136c66d`)
  - `BENCHMARK_PREREGISTRATION.md` Section 8 (ASOCA Zero-Shot External Validation, committed `194d335`)
- **Protected Directories Verified Unmodified:** `results/benchmark_runs/`, `results/rasnet_fixed_weight_optimization/`, `results/thesis_outputs/`, `results/optionA_v1_symmetric_sw050/`, `Rasnet-v2/`, `retrain_v1_1/results/locked_recipes.json` + `.sha256`.

---

## 1. Completed Deliverables

### A. ImageCAS Strategy A (`retrain_v1_1/results/`, Retrospective `N = 150`, `0` empty predictions across `3,600` rows)
- `retrain_v1_1/results/STRATEGY_A_RESULTS.md`
- `retrain_v1_1/results/test_per_case.csv` (`3,600` unique rows: `6` models × `150` cases × `4` recipes)
- `retrain_v1_1/results/summary_test.csv`
- `retrain_v1_1/results/paired_stats_families.csv` (`FA`–`FE`, `10,000`-bootstrap 95% CIs, Holm-Bonferroni)
- `retrain_v1_1/results/noninferiority_rasnet_vs_nnunet_dice.csv` (`margin = -0.005`)
- `retrain_v1_1/results/timing_per_case.csv` & `timing_summary.csv` (Val-only `n = 10` + 1 warm-up per model)
- Figures: `fig_strategyA_r4_dice_distributions.png`, `fig_strategyA_paired_diff_rasnet_vs_nnunet.png`

### B. ASOCA Zero-Shot External Validation (`retrain_v1_1/results_asoca_zeroshot/`, `N = 39` intact = `20` Diseased + `19` Normal, `1` excluded `Normal_13`, `0` empty predictions across `936` rows)
- `retrain_v1_1/results_asoca_zeroshot/asoca_manifest.json`
- `retrain_v1_1/results_asoca_zeroshot/ASOCA_ZEROSHOT_RESULTS.md`
- `retrain_v1_1/results_asoca_zeroshot/asoca_per_case.csv` (`936` unique rows: `6` models × `39` cases × `4` recipes)
- `retrain_v1_1/results_asoca_zeroshot/asoca_summary_overall.csv`
- `retrain_v1_1/results_asoca_zeroshot/asoca_summary_by_subgroup.csv`
- `retrain_v1_1/results_asoca_zeroshot/asoca_paired_stats_families.csv` (`Overall`, `Diseased`, `Normal`)
- `retrain_v1_1/results_asoca_zeroshot/asoca_noninferiority_rasnet_vs_nnunet_dice.csv` (`Overall`, `Diseased`, `Normal`)
- Figures: `fig_asoca_r4_dice_overall_boxplots.png`, `fig_asoca_r4_normal_vs_diseased.png`, `fig_asoca_r4_paired_diff_rasnet_vs_nnunet.png`

### C. Verified Automated Tests (`156 / 156` Passing at `194d335`, Zero Code Edits Since)
- `retrain_v1_1/tests/`: `16 passed`
- `tests/`: `94 passed`
- `Rasnet-v2/tests/`: `46 passed`

---

## 2. Next Step
- Lock all experiments (no further training needed) and proceed to **P5 (thesis manuscript & defense slide integration)** after user review and commit/push authorization.
