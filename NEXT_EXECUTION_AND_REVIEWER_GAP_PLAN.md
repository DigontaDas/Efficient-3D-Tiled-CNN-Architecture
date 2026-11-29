# Next Execution & Reviewer-Gap Closure Plan (`retrain_v1_1` → Thesis & Q1 / MICCAI 2027)

**Date:** `2026-11-29`  
**Repo Baseline:** Commit `9f83f60` (`Strategy A` + `ASOCA Zero-Shot` complete; `Section 9` `SwinUNETR` & `MedNeXt-S` code ready and awaiting approval)  
**Core Rule:** **Do NOT start a new architecture redesign right now.** First finish and lock **Phase A** (the 8-model `v1.1` package + zero-retraining reviewer diagnostics) for the thesis and fast Q1 submission; park **Phase B** (new vessel-native V2 architecture + Mamba + 3 seeds + 150-CT hospital cohort) strictly until **after** Phase A is locked.

---

## 1. Three Codebase Fact-Checks Before Executing

1. **`Section 9` (`SwinUNETR` & `MedNeXt-S`) Is Already Coded & Tested:**
   - `retrain_v1_1/src/q1_modern_baselines.py`, `retrain_v1_1/configs/q1_modern_baselines.yaml`, `retrain_v1_1/tests/test_q1_modern_baselines.py`, and `BENCHMARK_PREREGISTRATION.md` §9 are already written and sitting at the pre-registration approval gate.
2. **The "200-Epoch `nnU-Net` LR Decay" Question Is Already Solved in Code (Zero GPU Needed):**
   - `nnU-Net V2` was **not** truncated early from a 1,000-epoch schedule. `prepare_and_run_nnunet_200ep.py` used official stock **`nnUNetTrainer_200epochs`**, which explicitly rescaled polynomial LR decay across 200 epochs (`lr = 0.01 → 8e-5` over `50,000` optimizer steps — an exact 1:1 step and patch-budget match with the `200 ep × 250 steps/ep = 50,000` steps of all `retrain_v1_1` MONAI models). This only needs explicit disclosure in the Methods text.
3. **3D Probability Maps Are Computed In-Memory (Not Stored on Disk):**
   - `retrain_v1_1/src/eval_pipeline.py` (`:310-332`) evaluates 8-pass probabilities in RAM and discards them so `C:\` does not fill with ~200+ GB of `.nii.gz` floats.
   - Therefore, adding **Betti error ($\beta_{\text{err}}$)**, **vessel-caliber stratification (`<1.5 mm`)**, and **ECE / Brier calibration** requires **one clean read-only in-memory inference pass** (accumulating scalar/histogram statistics on the fly without writing 3D probability volumes to disk).

---

## 2. PHASE A — Execute Immediately (Thesis Defense & Fast Q1 Track)

### Step A1 — Approve & Run `Section 9` (`SwinUNETR` + `MedNeXt-S` Modern Baselines)
- **Action:** Approve and commit `BENCHMARK_PREREGISTRATION.md` Section 9 (`git.dirty_code = false`), then run `retrain_v1_1/src/q1_modern_baselines.py` sequentially on the lab RTX 4080 SUPER:
  1. Train `swinunetr_v1_1` (`62.187 M` params, 3D Transformer) and `mednext_s_v1_1` (`5.553 M` params, ConvNeXt-3D, 4-scale max-pool DS) for 200 epochs under the exact Strategy A recipe and transform-hashed cache.
  2. Lock Val-94 thresholds (`τ ∈ [0.10, 0.70]`) into `locked_recipes_modern.json` + `.sha256` and commit before test inference.
  3. Run one-shot evaluations on **ImageCAS Test-150** (retrospective) and **ASOCA Zero-Shot (`N = 39`)** (zero tuning).
  4. Generate the **8-model RTX 4080 SUPER efficiency table** (`patch_efficiency_8models_rtx4080super.csv`: params, checkpoint MB, single-patch GFLOPs/latency/VRAM, full-volume 1-pass & TTA-8 runtime) and **qualitative 3D MIP + axial TP/FP/FN overlays** (`qualitative_overlays/`).

---

### Step A2 — Run `Section 10`: Zero-Retraining Reviewer Diagnostics (In-Memory Pass Across All 8 Frozen Models)
After Step A1 completes, pre-register a short **Section 10** read-only diagnostic script (`retrain_v1_1/src/q1_diagnostics.py`, writing to `retrain_v1_1/results_q1_diagnostics/`, **never** overwriting `results/`, `results_asoca_zeroshot/`, or `results_q1_modern_baselines/`) that computes four high-impact reviewer analyses **in RAM** across all 8 frozen models on ImageCAS Test-150 (`N = 150`) and ASOCA (`N = 39`):

1. **Topological Betti Error ($\beta_0$, $\beta_1$, $\beta_{\text{err}}$):**
   - Compute 3D connected-component Betti-0 error $|\beta_0(\hat{Y}) - \beta_0(Y)|$ (broken branches / floating islands) and Betti-1 / Euler-characteristic loop error $|\beta_1(\hat{Y}) - \beta_1(Y)|$ on native-grid `R2` (unpruned) and `R4` (Top-2 CC) masks alongside `clDice` and `HD95`.
2. **Vessel-Caliber Stratified Recall & Centerline Coverage (`<1.5 mm`, `1.5–3.0 mm`, `≥3.0 mm`):**
   - Extract the physical-spacing 3D ground-truth centerline skeleton and local vessel diameter $d(v) = 2 \cdot \text{EDT}_{\text{mm}}(v)$ on the ground-truth mask.
   - Report centerline recall per caliber band (`<1.5 mm` distal/stenotic, `1.5–3.0 mm` mid, `≥3.0 mm` proximal main trunks) and compare paired `rasnet_v1_1` vs. `nnunet_v2` / `segresnet_v1_1` / `mednext_s_v1_1` / `swinunetr_v1_1`, plus ASOCA `Diseased` (`N = 20`) vs. `Normal` (`N = 19`).
3. **Out-of-the-Box Probability Calibration (`ECE` & `Brier Score`):**
   - Accumulate streaming 20-bin foreground probability histograms (both whole-volume and within a 5 mm dilated vascular ROI so 99.8% empty chest background does not trivially dominate) on raw 8-pass probabilities (`R2`).
   - Compute **Expected Calibration Error (ECE)**, **Brier Score**, and reliability curves — providing direct quantitative proof of why `rasnet_v1_1` locks naturally at **`τ* = 0.50`** while `nnunet_v2` requires shifting to **`τ* = 0.20`** and suffers severe boundary/FP degradation at default `τ = 0.50` (`R1`/`R2`).
4. **Explicit Failure-Mode Taxonomy (Bottom 15 Test Cases):**
   - Generate a structured case-by-case table + overlay strip for the 10–15 lowest-Dice `R4` cases, classifying each into verifiable geometric/imaging modes:
     - *(a)* Hard `keep_top_k=2` third-branch amputation on fragmented trees (e.g., Cases `930, 948, 861, 978` from `top2cc_outlier_components.md`),
     - *(b)* Sub-`1.5 mm` distal branch termination dropout,
     - *(c)* High-attenuation calcified plaque / stent boundary error,
     - *(d)* Venous / aortic root / myocardial false-positive bridging.

---

### Step A3 — Lock "Path A" Manuscript & Defense Framing (Zero GPU Cost)
Close the *"Incremental Novelty"* critique preemptively in the thesis and fast-Q1 manuscript text:

1. **Honest Architectural Attribution (Do NOT Overclaim `1×1×1` Gates):**
   - Explicitly report that in the unconfounded Strategy A ablation, **max-pool multi-scale Deep Supervision** drives the primary gain (`+0.0179` ImageCAS Precision, `p = 5.01e-23`; **`+0.0123` ASOCA zero-shot Dice, `p = 3.31e-7`, `35/39` wins**), while `conv_bias` `1×1×1` attention gates provide a smaller, statistically significant refinement (`+0.0011` ImageCAS `R4` Dice, `p = 0.012`; `+0.0034` Precision, `p = 4.3e-4`; `+0.0090` ASOCA Diseased `clDice`).
   - Frame the paper's core contribution around **four pillars**:
     1. **Compact 8-Model Efficiency Pareto:** Matching or outperforming `30.8M` `nnU-Net V2` and `62.2M` `SwinUNETR` at **`4.71M` parameters** (`6.5×–13.2×` smaller).
     2. **Out-of-the-Box Probability Calibration (`τ* = 0.50`):** Superior raw (`R1`/`R2`) Dice (`+0.0249` / `+0.0224` over `nnU-Net`, `p < 10^{-17}`), Recall (`+0.0066`), and `HD95` (`-9.26 mm`) without post-hoc threshold rescue.
     3. **Zero-Shot Cross-Dataset Generalization on ASOCA (`N = 39`):** Statistically significant Dice superiority over `nnU-Net V2` overall (`+0.0096`, `p = 0.00178`, `28/39` wins) and on **Diseased CAD patients** (`+0.0166`, `p = 0.00063`, `17/20` wins), with the highest `clDice` (`0.7553` overall, `0.7658` diseased).
     4. **Quantifying Cross-Dataset Lumen-Caliber Annotation Shift (Citing ImageCAS-X, 2026):** Cite **ImageCAS-X** (which showed original ImageCAS labels achieve only **`41.8%` Dice** but **`78.2%` clDice** against strict consensus lumen annotations) to independently validate why all ImageCAS-trained models achieve **`~44–45%` Dice** alongside **`93–96%` Recall** and **`~75.5%` clDice** zero-shot on ASOCA.
2. **Explicit `nnU-Net V2` Schedule Parity Disclosure:**
   - Document in Methods that `nnU-Net V2` trained via `nnUNetTrainer_200epochs` with full rescaled polynomial LR decay (`0.01 → 8e-5` over `50,000` steps / `100,000` patches), matching the exact step/patch budget of all MONAI models, while noting single-seed (`seed = 42`) and 200-epoch budget scope transparently in Limitations.

---

## 3. PHASE B — Park Until AFTER Thesis Is Locked (MICCAI 2027 / IEEE TMI Track)

Once Phase A (`retrain_v1_1` 8-model benchmark + diagnostics + thesis text) is completely frozen and submitted, open a separate pre-registered **V2 Research Track** specifically for **MICCAI 2027 / IEEE TMI**:

1. **Close the Novelty Gap ("Path B" Vessel-Native Module):**
   - Replace `1×1×1` Oktay gates with a genuinely vessel-specialized module — **3D Orthogonal Tubular Strip Convolutions (`7×1×1`, `1×7×1`, `1×1×5`) + 6-Stage Anisotropic Receptive Field + Bottleneck 3D Global Self-Attention + `Skeleton Recall Loss` (Kirchhoff et al., ECCV 2024)** (see `V2_DECISION_AND_ARCHITECTURE_GUIDE.md`) — gated by a fast 2-hour 50-epoch Val-94 check to ensure the module ablation jumps decisively (`>= +0.01` Dice/recall on `<1.5 mm` vessels) over `no_module`.
2. **Add a 3D State-Space / Mamba Baseline (`SegMamba` or `U-Mamba`):**
   - Benchmark alongside `SegResNet`, `nnU-Net V2`, `MedNeXt-S`, and `SwinUNETR` so all **four** modern 3D backbones (CNN, ConvNeXt, Transformer, State-Space/Mamba) are represented.
3. **3-Seed Robustness & Unconstrained `nnU-Net` Reference:**
   - Run 3 seeds (`42, 123, 456`) on the lead models + 1 unconstrained native `nnU-Net V2` (`1,000` ep / `ResEnc-M`) ceiling reference row.
4. **Independent 150-CT Hospital Cohort (`Phase I`):**
   - Run true single-shot locked external validation (plus separate 5-fold local adaptation) on the **IRB-approved, blindly physician-annotated 150-CT clinical cohort**, reporting inter-reader Dice (`20–30` dual-read scans), branch-level / CAD-RADS agreement, and blinded radiologist correction time saved.

---

## 4. Action Checklist (In Exact Execution Order)

### Immediate (Phase A — Do Now)
- [ ] **1.** Approve & commit `BENCHMARK_PREREGISTRATION.md` Section 9 (`git.dirty_code = false`).
- [ ] **2.** Run `retrain_v1_1/src/q1_modern_baselines.py` (`SwinUNETR` + `MedNeXt-S` 200-ep train → Val-94 lock commit → Test-150 → ASOCA Zero-Shot → 8-model efficiency CSV → qualitative overlays).
- [ ] **3.** Implement, unit-test, pre-register (§10), and run `q1_diagnostics.py` (in-memory **Betti error $\beta_{\text{err}}$**, **`<1.5 mm` caliber-stratified recall**, **streaming `ECE` / Brier calibration**, and **15-case failure taxonomy** across all 8 frozen models on Test-150 & ASOCA).
- [ ] **4.** Integrate the 8-model tables, ASOCA zero-shot tables, calibration/caliber/Betti diagnostics, `nnUNetTrainer_200epochs` 50k-step parity note, and **ImageCAS-X (2026)** citation into the thesis manuscript and defense slides (**Path A framing**).

### Deferred (Phase B — Start Only After Thesis Is Locked)
- [ ] **5.** Prototype Vessel-Native V2 (`3D Strip-Convs` + `6-stage anisotropic` + `Skeleton Recall Loss`) in a 2-hour 50-epoch Val-94 gate.
- [ ] **6.** Add `SegMamba` / `U-Mamba` + 3-seed (`42, 123, 456`) runs + 1,000-ep / `ResEnc-M` `nnU-Net` reference.
- [ ] **7.** Execute single-shot confirmatory evaluation on the blinded 150-CT hospital cohort (`Phase I`) for MICCAI 2027 / IEEE TMI.
