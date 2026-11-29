# Strategy A — Upgraded 200-Epoch Retrain Results (`retrain_v1_1`)

> **Retrospective Scope Notice:** ImageCAS Test-150 (`IDs 851–1000`) was previously inspected during v1 development; all Test-150 results below are reported strictly as **retrospective reassessments** under the pre-registered Amendment §7 protocol (`BENCHMARK_PREREGISTRATION.md`).

All numbers are generated directly from `summary_test.csv`, `paired_stats_families.csv`, `noninferiority_rasnet_vs_nnunet_dice.csv`, and `timing_summary.csv`.

## PRIMARY Result (Pre-Registered): `R4_tuned_tta8_top2`

| Model | τ | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| rasnet_v1_1 | 0.50 | 0.8085 ± 0.0590 | 0.8358 ± 0.0576 | 0.8358 | 0.7904 ± 0.0927 | 7.7937 ± 9.4077 | 1.3053 ± 1.4339 | 0.8828 ± 0.0666 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 0.8075 ± 0.0590 | 0.8324 ± 0.0571 | 0.8324 | 0.7915 ± 0.0929 | 7.7232 ± 9.2999 | 1.2878 ± 1.3783 | 0.8835 ± 0.0648 | 0 |
| nnunet_v2 | 0.20 | 0.8059 ± 0.0630 | 0.8084 ± 0.0669 | 0.8084 | 0.8104 ± 0.0917 | 8.1726 ± 9.8608 | 1.3899 ± 1.8662 | 0.8744 ± 0.0706 | 0 |
| ablation_no_ds_v1_1 | 0.40 | 0.8057 ± 0.0644 | 0.8179 ± 0.0649 | 0.8179 | 0.8018 ± 0.0969 | 7.6691 ± 9.6887 | 1.3672 ± 1.8768 | 0.8817 ± 0.0713 | 0 |
| segresnet_v1_1 | 0.50 | 0.8033 ± 0.0656 | 0.8325 ± 0.0637 | 0.8325 | 0.7839 ± 0.0983 | 8.2049 ± 10.2289 | 1.4321 ± 1.9283 | 0.8789 ± 0.0740 | 0 |
| vnet_v1_1 | 0.35 | 0.7835 ± 0.0661 | 0.8284 ± 0.0585 | 0.8284 | 0.7522 ± 0.1036 | 11.1456 ± 11.8759 | 1.7584 ± 1.7514 | 0.8619 ± 0.0728 | 0 |

### Pre-Declared Hypothesis Families (Holm Within Family, Primary R4)

| Recipe | Family | A vs B | Metric | Mean Diff (A−B) | 95% CI (10k boot) | p | Holm p | W/T/L | n excl. |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0274 | [+0.0221, +0.0334] | 5.13e-21 | 1.54e-20 | 129/0/21 | 0 |
| R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | -0.3790 | [-1.0963, +0.3092] | 0.186 | 0.371 | 83/5/62 | 0 |
| R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -0.0846 | [-0.3121, +0.0799] | 0.233 | 0.371 | 87/0/63 | 0 |
| R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | +0.0053 | [+0.0021, +0.0091] | 6.53e-07 | 2.61e-06 | 105/0/45 | 0 |
| R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | +0.0033 | [+0.0001, +0.0076] | 0.0292 | 0.0875 | 92/0/58 | 0 |
| R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | -0.4112 | [-1.1785, +0.1899] | 0.147 | 0.294 | 85/5/60 | 0 |
| R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0039 | [-0.0004, +0.0090] | 0.632 | 0.632 | 77/0/73 | 0 |
| R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | +0.0251 | [+0.0201, +0.0309] | 1.45e-23 | 5.79e-23 | 133/0/17 | 0 |
| R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | +0.0073 | [+0.0043, +0.0104] | 3.03e-06 | 3.03e-06 | 109/0/41 | 0 |
| R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | -3.3520 | [-4.7008, -2.1672] | 4.8e-13 | 1.44e-12 | 119/1/30 | 0 |
| R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | +0.0209 | [+0.0152, +0.0273] | 5.78e-12 | 1.16e-11 | 112/0/38 | 0 |
| R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0026 | [-0.0015, +0.0073] | 0.3 | 0.3 | 79/0/71 | 0 |
| R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0084 | [+0.0021, +0.0151] | 0.00127 | 0.00254 | 90/0/60 | 0 |
| R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | -0.0200 | [-0.0250, -0.0152] | 4.14e-18 | 1.24e-17 | 22/1/127 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | +0.0011 | [-0.0009, +0.0028] | 0.00201 | 0.012 | 94/0/56 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | +0.0034 | [+0.0015, +0.0054] | 6.16e-05 | 0.000431 | 101/0/49 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | +0.0705 | [-0.2613, +0.4641] | 0.61 | 1 | 66/11/73 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | -0.0007 | [-0.0034, +0.0020] | 0.473 | 1 | 70/0/80 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0028 | [-0.0004, +0.0066] | 0.0144 | 0.0719 | 92/0/58 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | +0.0179 | [+0.0147, +0.0222] | 6.27e-24 | 5.01e-23 | 143/0/7 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | +0.1246 | [-0.2758, +0.5632] | 0.725 | 1 | 72/5/73 | 0 |
| R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | +0.0011 | [-0.0031, +0.0062] | 0.799 | 1 | 78/0/72 | 0 |

### Dice Non-Inferiority: `rasnet_v1_1` vs `nnunet_v2` (Margin −0.005)

| Recipe | Mean Diff | Median Diff | 95% CI (10k boot) | Wilcoxon p | W/T/L | Non-inferior (> −0.005) | Superior (> 0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R4_tuned_tta8_top2 | +0.0026 | +0.0012 | [-0.0015, +0.0073] | 0.3 | 79/0/71 | True | False |

## Secondary Recipes (Descriptive Only)

### `R1_raw_1pass`

| Model | τ | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| rasnet_v1_1 | 0.50 | 0.7936 ± 0.0564 | 0.7789 ± 0.0816 | 0.7789 | 0.8163 ± 0.0677 | 11.2198 ± 12.3935 | 1.7729 ± 1.5497 | 0.8637 ± 0.0624 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 0.7932 ± 0.0556 | 0.7778 ± 0.0793 | 0.7778 | 0.8164 ± 0.0677 | 10.8555 ± 11.9481 | 1.7717 ± 1.5309 | 0.8654 ± 0.0607 | 0 |
| ablation_no_ds_v1_1 | 0.50 | 0.7908 ± 0.0573 | 0.7756 ± 0.0832 | 0.7756 | 0.8144 ± 0.0682 | 11.6863 ± 13.0125 | 1.9094 ± 1.7278 | 0.8573 ± 0.0650 | 0 |
| segresnet_v1_1 | 0.50 | 0.7863 ± 0.0588 | 0.7681 ± 0.0830 | 0.7681 | 0.8126 ± 0.0676 | 12.7701 ± 13.3890 | 2.0296 ± 1.7184 | 0.8544 ± 0.0664 | 0 |
| vnet_v1_1 | 0.50 | 0.7793 ± 0.0584 | 0.7962 ± 0.0808 | 0.7962 | 0.7706 ± 0.0759 | 10.9914 ± 11.8548 | 1.8306 ± 1.6800 | 0.8534 ± 0.0652 | 0 |
| nnunet_v2 | 0.50 | 0.7687 ± 0.0668 | 0.7391 ± 0.0967 | 0.7391 | 0.8106 ± 0.0680 | 21.1011 ± 17.1004 | 3.1683 ± 2.6359 | 0.8201 ± 0.0766 | 0 |

### `R2_raw_tta8`

| Model | τ | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| rasnet_v1_1 | 0.50 | 0.7984 ± 0.0555 | 0.7884 ± 0.0789 | 0.7884 | 0.8156 ± 0.0683 | 9.9842 ± 11.1894 | 1.6056 ± 1.4296 | 0.8674 ± 0.0618 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 0.7976 ± 0.0554 | 0.7870 ± 0.0783 | 0.7870 | 0.8153 ± 0.0679 | 10.2650 ± 11.6112 | 1.6744 ± 1.4916 | 0.8670 ± 0.0620 | 0 |
| ablation_no_ds_v1_1 | 0.50 | 0.7961 ± 0.0556 | 0.7857 ± 0.0801 | 0.7857 | 0.8140 ± 0.0685 | 10.8024 ± 12.5149 | 1.7209 ± 1.5581 | 0.8628 ± 0.0642 | 0 |
| segresnet_v1_1 | 0.50 | 0.7921 ± 0.0562 | 0.7795 ± 0.0796 | 0.7795 | 0.8120 ± 0.0679 | 11.2554 ± 12.3933 | 1.8254 ± 1.5993 | 0.8611 ± 0.0638 | 0 |
| vnet_v1_1 | 0.50 | 0.7828 ± 0.0570 | 0.8063 ± 0.0777 | 0.8063 | 0.7674 ± 0.0747 | 10.2144 ± 11.4964 | 1.6766 ± 1.5372 | 0.8582 ± 0.0641 | 0 |
| nnunet_v2 | 0.50 | 0.7760 ± 0.0641 | 0.7536 ± 0.0936 | 0.7536 | 0.8090 ± 0.0681 | 19.2462 ± 16.9329 | 2.9143 ± 2.4870 | 0.8264 ± 0.0750 | 0 |

### `R3_tuned_1pass_top2`

| Model | τ | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ablation_no_attn_v1_1 | 0.50 | 0.8065 ± 0.0569 | 0.8273 ± 0.0558 | 0.8273 | 0.7937 ± 0.0902 | 7.6127 ± 9.1929 | 1.2601 ± 1.3403 | 0.8847 ± 0.0619 | 0 |
| rasnet_v1_1 | 0.50 | 0.8055 ± 0.0596 | 0.8294 ± 0.0600 | 0.8294 | 0.7905 ± 0.0928 | 8.1697 ± 9.5770 | 1.3501 ± 1.4363 | 0.8795 ± 0.0673 | 0 |
| nnunet_v2 | 0.35 | 0.8055 ± 0.0633 | 0.8207 ± 0.0676 | 0.8207 | 0.7977 ± 0.0913 | 8.2617 ± 9.8067 | 1.3946 ± 1.8623 | 0.8738 ± 0.0679 | 0 |
| ablation_no_ds_v1_1 | 0.50 | 0.8032 ± 0.0647 | 0.8297 ± 0.0651 | 0.8297 | 0.7859 ± 0.0963 | 8.3190 ± 9.7936 | 1.4187 ± 1.8559 | 0.8777 ± 0.0707 | 0 |
| segresnet_v1_1 | 0.50 | 0.8008 ± 0.0657 | 0.8273 ± 0.0656 | 0.8273 | 0.7837 ± 0.0972 | 8.5928 ± 10.0534 | 1.4683 ± 1.9031 | 0.8761 ± 0.0737 | 0 |
| vnet_v1_1 | 0.40 | 0.7820 ± 0.0672 | 0.8322 ± 0.0597 | 0.8322 | 0.7470 ± 0.1042 | 11.4436 ± 11.8848 | 1.7970 ± 1.7637 | 0.8602 ± 0.0696 | 0 |

### Secondary Families

| Recipe | Family | A vs B | Metric | Mean Diff (A−B) | 95% CI (10k boot) | p | Holm p | W/T/L | n excl. |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| R1_raw_1pass | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0399 | [+0.0319, +0.0483] | 7.62e-17 | 7.62e-17 | 121/0/29 | 0 |
| R1_raw_1pass | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | -9.8812 | [-12.1636, -7.7685] | 3.16e-20 | 6.33e-20 | 131/0/19 | 0 |
| R1_raw_1pass | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -1.3954 | [-1.6802, -1.1291] | 1.28e-21 | 3.85e-21 | 129/0/21 | 0 |
| R1_raw_1pass | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | +0.0073 | [+0.0055, +0.0092] | 2.28e-12 | 9.12e-12 | 115/0/35 | 0 |
| R1_raw_1pass | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | +0.0108 | [+0.0078, +0.0139] | 8.97e-11 | 2.69e-10 | 112/0/38 | 0 |
| R1_raw_1pass | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | -1.5502 | [-2.4170, -0.7633] | 1.22e-07 | 1.22e-07 | 101/3/46 | 0 |
| R1_raw_1pass | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0092 | [+0.0064, +0.0122] | 1.62e-08 | 3.24e-08 | 100/0/50 | 0 |
| R1_raw_1pass | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | +0.0143 | [+0.0096, +0.0191] | 6.01e-11 | 2.41e-10 | 113/0/37 | 0 |
| R1_raw_1pass | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | -0.0173 | [-0.0239, -0.0109] | 6.69e-09 | 2.01e-08 | 43/0/107 | 0 |
| R1_raw_1pass | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | +0.2284 | [-1.2354, +1.7466] | 0.624 | 0.624 | 86/1/63 | 0 |
| R1_raw_1pass | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | +0.0103 | [+0.0054, +0.0152] | 1.12e-05 | 2.23e-05 | 104/0/46 | 0 |
| R1_raw_1pass | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0249 | [+0.0201, +0.0300] | 2.23e-19 | 4.46e-19 | 128/0/22 | 0 |
| R1_raw_1pass | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0435 | [+0.0376, +0.0498] | 1.7e-24 | 5.09e-24 | 139/0/11 | 0 |
| R1_raw_1pass | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | +0.0056 | [+0.0027, +0.0087] | 0.000231 | 0.000231 | 99/0/51 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | +0.0004 | [-0.0013, +0.0020] | 0.052 | 0.194 | 93/0/57 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | +0.0011 | [-0.0016, +0.0038] | 0.0485 | 0.194 | 92/0/58 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | +0.3644 | [-0.2877, +1.1446] | 0.81 | 0.81 | 78/3/69 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | -0.0017 | [-0.0040, +0.0005] | 0.183 | 0.365 | 69/0/81 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0027 | [+0.0010, +0.0045] | 0.0014 | 0.00981 | 95/0/55 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | +0.0033 | [+0.0003, +0.0063] | 0.0381 | 0.19 | 87/0/63 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | -0.4665 | [-1.3741, +0.4696] | 0.0239 | 0.143 | 85/3/62 | 0 |
| R1_raw_1pass | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | +0.0063 | [+0.0036, +0.0091] | 1.04e-05 | 8.34e-05 | 97/0/53 | 0 |
| R2_raw_tta8 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0348 | [+0.0267, +0.0436] | 6.65e-14 | 6.65e-14 | 110/0/40 | 0 |
| R2_raw_tta8 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | -9.2620 | [-11.5539, -7.1093] | 1.45e-20 | 2.91e-20 | 130/1/19 | 0 |
| R2_raw_tta8 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -1.3087 | [-1.6020, -1.0387] | 3.21e-22 | 9.63e-22 | 131/0/19 | 0 |
| R2_raw_tta8 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | +0.0064 | [+0.0049, +0.0079] | 3.15e-14 | 1.26e-13 | 117/0/33 | 0 |
| R2_raw_tta8 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | +0.0089 | [+0.0065, +0.0114] | 1.29e-10 | 3.86e-10 | 117/0/33 | 0 |
| R2_raw_tta8 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | -1.2712 | [-2.2818, -0.4119] | 3.78e-06 | 3.78e-06 | 99/4/47 | 0 |
| R2_raw_tta8 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0063 | [+0.0041, +0.0086] | 1.12e-06 | 2.23e-06 | 97/0/53 | 0 |
| R2_raw_tta8 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | +0.0157 | [+0.0114, +0.0201] | 1.17e-13 | 4.7e-13 | 118/0/32 | 0 |
| R2_raw_tta8 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | -0.0179 | [-0.0243, -0.0118] | 2.67e-11 | 8.02e-11 | 36/0/114 | 0 |
| R2_raw_tta8 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | -0.2301 | [-1.8623, +1.3913] | 0.166 | 0.166 | 90/2/58 | 0 |
| R2_raw_tta8 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | +0.0092 | [+0.0043, +0.0142] | 4.47e-05 | 8.94e-05 | 96/0/54 | 0 |
| R2_raw_tta8 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0224 | [+0.0176, +0.0276] | 5.48e-18 | 1.1e-17 | 125/0/25 | 0 |
| R2_raw_tta8 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0410 | [+0.0348, +0.0474] | 1.4e-24 | 4.19e-24 | 139/0/11 | 0 |
| R2_raw_tta8 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | +0.0066 | [+0.0038, +0.0095] | 9.15e-06 | 9.15e-06 | 98/0/52 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | +0.0009 | [-0.0005, +0.0022] | 0.0417 | 0.208 | 93/0/57 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | +0.0014 | [-0.0007, +0.0036] | 0.111 | 0.444 | 92/0/58 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | -0.2807 | [-0.7828, +0.1718] | 0.154 | 0.444 | 88/4/58 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | +0.0004 | [-0.0017, +0.0025] | 0.438 | 0.444 | 81/0/69 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0023 | [+0.0008, +0.0039] | 0.00302 | 0.0212 | 95/0/55 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | +0.0027 | [+0.0001, +0.0053] | 0.145 | 0.444 | 81/0/69 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | -0.8182 | [-1.5116, -0.2129] | 0.0113 | 0.0679 | 87/6/57 | 0 |
| R2_raw_tta8 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | +0.0046 | [+0.0020, +0.0072] | 0.00129 | 0.0103 | 92/0/58 | 0 |
| R3_tuned_1pass_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0087 | [+0.0032, +0.0150] | 0.00487 | 0.0146 | 90/0/60 | 0 |
| R3_tuned_1pass_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | -0.0920 | [-0.7412, +0.5788] | 0.213 | 0.427 | 82/6/62 | 0 |
| R3_tuned_1pass_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -0.0445 | [-0.2704, +0.1208] | 0.354 | 0.427 | 86/0/64 | 0 |
| R3_tuned_1pass_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | +0.0047 | [+0.0015, +0.0086] | 0.000102 | 0.000407 | 101/0/49 | 0 |
| R3_tuned_1pass_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | +0.0021 | [-0.0017, +0.0066] | 0.142 | 0.426 | 85/0/65 | 0 |
| R3_tuned_1pass_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | -0.4231 | [-0.9951, +0.1358] | 0.188 | 0.426 | 76/6/68 | 0 |
| R3_tuned_1pass_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0034 | [-0.0010, +0.0087] | 0.492 | 0.492 | 77/0/73 | 0 |
| R3_tuned_1pass_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | +0.0234 | [+0.0179, +0.0302] | 4.64e-20 | 1.86e-19 | 129/0/21 | 0 |
| R3_tuned_1pass_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | -0.0028 | [-0.0067, +0.0011] | 0.729 | 0.729 | 78/0/72 | 0 |
| R3_tuned_1pass_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | -3.2739 | [-4.6144, -2.0621] | 2.4e-10 | 7.2e-10 | 111/0/39 | 0 |
| R3_tuned_1pass_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | +0.0193 | [+0.0137, +0.0254] | 1.16e-09 | 2.32e-09 | 105/0/45 | 0 |
| R3_tuned_1pass_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0000 | [-0.0045, +0.0049] | 0.969 | 0.969 | 73/0/77 | 0 |
| R3_tuned_1pass_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0057 | [-0.0006, +0.0123] | 0.0138 | 0.0276 | 86/0/64 | 0 |
| R3_tuned_1pass_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | -0.0072 | [-0.0131, -0.0017] | 0.00628 | 0.0188 | 62/0/88 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | -0.0010 | [-0.0034, +0.0010] | 0.0754 | 0.302 | 92/0/58 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | +0.0021 | [-0.0007, +0.0049] | 0.000542 | 0.00434 | 103/0/47 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | +0.5570 | [+0.1417, +1.0485] | 0.00445 | 0.0267 | 55/9/86 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | -0.0051 | [-0.0082, -0.0023] | 0.00206 | 0.0144 | 57/0/93 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0023 | [-0.0010, +0.0062] | 0.0553 | 0.276 | 83/0/67 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | -0.0003 | [-0.0041, +0.0043] | 0.302 | 0.871 | 65/0/85 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | -0.1493 | [-0.6880, +0.4256] | 0.29 | 0.871 | 77/1/72 | 0 |
| R3_tuned_1pass_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | +0.0018 | [-0.0028, +0.0072] | 0.447 | 0.871 | 79/0/71 | 0 |

### Secondary Non-Inferiority

| Recipe | Mean Diff | Median Diff | 95% CI (10k boot) | Wilcoxon p | W/T/L | Non-inferior (> −0.005) | Superior (> 0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R1_raw_1pass | +0.0249 | +0.0166 | [+0.0201, +0.0300] | 2.23e-19 | 128/0/22 | True | True |
| R2_raw_tta8 | +0.0224 | +0.0140 | [+0.0176, +0.0276] | 5.48e-18 | 125/0/25 | True | True |
| R3_tuned_1pass_top2 | +0.0000 | -0.0003 | [-0.0045, +0.0049] | 0.969 | 73/0/77 | True | False |

## Computational Efficiency & Full-Volume Runtime (RTX 4080 SUPER, Val Cases)

| Model | Params (M) | Mode | n | Median s/case [IQR] | Peak VRAM (MB) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| ablation_no_attn_v1_1 | 4.701 | sw050_gauss_1pass | 10 | 11.87 [11.64, 12.11] | 3595 |
| ablation_no_attn_v1_1 | 4.701 | sw050_gauss_tta8 | 10 | 57.84 [57.58, 58.28] | 3595 |
| ablation_no_ds_v1_1 | 4.706 | sw050_gauss_1pass | 10 | 12.47 [12.33, 12.78] | 3890 |
| ablation_no_ds_v1_1 | 4.706 | sw050_gauss_tta8 | 10 | 63.32 [63.14, 63.47] | 3890 |
| nnunet_v2 | 30.786 | sw050_gauss_1pass | 10 | 30.06 [28.38, 32.06] | 2209 |
| nnunet_v2 | 30.786 | sw050_gauss_tta8 | 10 | 72.18 [70.70, 74.11] | 2228 |
| rasnet_v1_1 | 4.707 | sw050_gauss_1pass | 10 | 12.49 [12.21, 12.65] | 3891 |
| rasnet_v1_1 | 4.707 | sw050_gauss_tta8 | 10 | 63.25 [63.09, 63.63] | 3891 |
| segresnet_v1_1 | 4.701 | sw050_gauss_1pass | 10 | 11.79 [11.73, 12.14] | 2910 |
| segresnet_v1_1 | 4.701 | sw050_gauss_tta8 | 10 | 57.84 [57.57, 58.20] | 2910 |
| vnet_v1_1 | 45.599 | sw050_gauss_1pass | 10 | 13.37 [13.10, 13.52] | 5404 |
| vnet_v1_1 | 45.599 | sw050_gauss_tta8 | 10 | 70.11 [69.82, 70.56] | 5404 |

