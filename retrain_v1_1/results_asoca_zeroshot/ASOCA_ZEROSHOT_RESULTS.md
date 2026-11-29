# Zero-Shot External Cross-Dataset Validation on ASOCA (`retrain_v1_1/results_asoca_zeroshot`)

> **Zero-Shot External Scope Notice:** All 6 frozen models were trained exclusively on ImageCAS (`200` epochs) and evaluated on ASOCA (`LPS -> LAS` symmetrically oriented) with **strictly zero retraining and zero ASOCA threshold tuning**, reusing each model's committed ImageCAS `Val-94` locked `τ*` (`locked_recipes.json` SHA-256: `f94866305a202a13243814de6555632a05afed30058acd47ed7836b33acd0bbb`).

- **Evaluated Cohort:** `N = 39` verified intact pairs (`Diseased = 20`, `Normal = 19`), target orientation `LAS`.
- **Pre-Registered Exclusions (`1`):** `Normal_13` (missing_file (ct_exists=False, gt_exists=True)). Unlabeled `Testset_*` folders excluded.

## PRIMARY Result (Pre-Registered): `R4_tuned_tta8_top2` — Overall

| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| segresnet_v1_1 | 0.50 | 39 | 0.4535 ± 0.0498 | 0.3049 ± 0.0516 | 0.3049 | 0.9266 ± 0.1005 | 18.4498 ± 9.0847 | 3.2739 ± 1.2259 | 0.7482 ± 0.0614 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 39 | 0.4508 ± 0.0487 | 0.3013 ± 0.0495 | 0.3013 | 0.9344 ± 0.0972 | 17.7111 ± 7.6612 | 3.2179 ± 1.1899 | 0.7502 ± 0.0613 | 0 |
| rasnet_v1_1 | 0.50 | 39 | 0.4497 ± 0.0493 | 0.2979 ± 0.0477 | 0.2979 | 0.9522 ± 0.0842 | 17.3159 ± 8.0658 | 3.1396 ± 1.2134 | 0.7553 ± 0.0607 | 0 |
| vnet_v1_1 | 0.35 | 39 | 0.4444 ± 0.0387 | 0.3107 ± 0.0456 | 0.3107 | 0.8499 ± 0.1771 | 21.6905 ± 15.9990 | 3.9043 ± 2.6112 | 0.7540 ± 0.0872 | 0 |
| nnunet_v2 | 0.20 | 39 | 0.4402 ± 0.0481 | 0.2878 ± 0.0425 | 0.2878 | 0.9608 ± 0.0722 | 17.2445 ± 6.0512 | 3.1885 ± 1.0960 | 0.7481 ± 0.0616 | 0 |
| ablation_no_ds_v1_1 | 0.40 | 39 | 0.4375 ± 0.0491 | 0.2895 ± 0.0488 | 0.2895 | 0.9344 ± 0.0935 | 18.3914 ± 8.9310 | 3.2646 ± 1.2125 | 0.7532 ± 0.0583 | 0 |

### Primary `R4_tuned_tta8_top2` Stratified by Subgroup (`Normal` vs `Diseased`)

#### Normal (`n = 19`)

| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| vnet_v1_1 | 0.35 | 19 | 0.4349 ± 0.0420 | 0.2854 ± 0.0371 | 0.2854 | 0.9434 ± 0.1066 | 16.0537 ± 10.4666 | 2.9891 ± 1.5173 | 0.7820 ± 0.0687 | 0 |
| segresnet_v1_1 | 0.50 | 19 | 0.4347 ± 0.0430 | 0.2834 ± 0.0373 | 0.2834 | 0.9566 ± 0.0853 | 16.7402 ± 5.8400 | 3.1639 ± 1.1125 | 0.7438 ± 0.0655 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 19 | 0.4312 ± 0.0427 | 0.2808 ± 0.0377 | 0.2808 | 0.9554 ± 0.0857 | 17.1079 ± 5.6026 | 3.2268 ± 1.0851 | 0.7432 ± 0.0616 | 0 |
| rasnet_v1_1 | 0.50 | 19 | 0.4277 ± 0.0442 | 0.2763 ± 0.0369 | 0.2763 | 0.9680 ± 0.0783 | 17.0777 ± 6.0310 | 3.2047 ± 1.1410 | 0.7443 ± 0.0634 | 0 |
| nnunet_v2 | 0.20 | 19 | 0.4255 ± 0.0476 | 0.2746 ± 0.0392 | 0.2746 | 0.9687 ± 0.0806 | 17.3372 ± 6.4461 | 3.2991 ± 1.2629 | 0.7372 ± 0.0713 | 0 |
| ablation_no_ds_v1_1 | 0.40 | 19 | 0.4169 ± 0.0427 | 0.2675 ± 0.0350 | 0.2675 | 0.9653 ± 0.0770 | 16.8179 ± 6.0296 | 3.1969 ± 1.1418 | 0.7470 ± 0.0599 | 0 |

#### Diseased (`n = 20`)

| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| segresnet_v1_1 | 0.50 | 20 | 0.4715 ± 0.0501 | 0.3253 ± 0.0558 | 0.3253 | 0.8980 ± 0.1074 | 20.0740 ± 11.2718 | 3.3784 ± 1.3453 | 0.7525 ± 0.0586 | 0 |
| rasnet_v1_1 | 0.50 | 20 | 0.4707 ± 0.0455 | 0.3183 ± 0.0486 | 0.3183 | 0.9372 ± 0.0888 | 17.5421 ± 9.7748 | 3.0777 ± 1.3051 | 0.7658 ± 0.0577 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 20 | 0.4693 ± 0.0477 | 0.3208 ± 0.0522 | 0.3208 | 0.9146 ± 0.1053 | 18.2842 ± 9.3242 | 3.2096 ± 1.3099 | 0.7568 ± 0.0619 | 0 |
| ablation_no_ds_v1_1 | 0.40 | 20 | 0.4570 ± 0.0476 | 0.3104 ± 0.0516 | 0.3104 | 0.9050 ± 0.1001 | 19.8862 ± 10.9661 | 3.3289 ± 1.3024 | 0.7591 ± 0.0577 | 0 |
| nnunet_v2 | 0.20 | 20 | 0.4541 ± 0.0454 | 0.3003 ± 0.0427 | 0.3003 | 0.9532 ± 0.0644 | 17.1563 ± 5.8184 | 3.0834 ± 0.9315 | 0.7584 ± 0.0506 | 0 |
| vnet_v1_1 | 0.35 | 20 | 0.4535 ± 0.0339 | 0.3346 ± 0.0402 | 0.3346 | 0.7611 ± 0.1869 | 27.0455 ± 18.6063 | 4.7738 ± 3.1341 | 0.7273 ± 0.0958 | 0 |

### Pre-Declared Hypothesis Families (Holm Within Family, Primary R4)

| Cohort | Recipe | Family | A vs B | Metric | Mean Diff (A−B) | 95% CI (10k boot) | p | Holm p | W/T/L | n excl. |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0101 | [+0.0057, +0.0147] | 0.000158 | 0.000473 | 29/0/10 | 0 |
| Overall | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | +0.0714 | [-1.3486, +1.8875] | 0.199 | 0.199 | 25/0/14 | 0 |
| Overall | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -0.0489 | [-0.2484, +0.1993] | 0.0562 | 0.112 | 26/0/13 | 0 |
| Overall | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | -0.0038 | [-0.0069, -0.0004] | 0.00262 | 0.00785 | 9/0/30 | 0 |
| Overall | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | -0.0070 | [-0.0100, -0.0042] | 4.02e-06 | 1.61e-05 | 5/0/34 | 0 |
| Overall | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | -1.1340 | [-3.2303, +0.3536] | 0.634 | 0.634 | 16/0/23 | 0 |
| Overall | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0071 | [-0.0004, +0.0155] | 0.265 | 0.529 | 20/0/19 | 0 |
| Overall | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | +0.0053 | [-0.0056, +0.0180] | 0.372 | 1 | 12/0/27 | 0 |
| Overall | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | -0.0128 | [-0.0203, -0.0060] | 3.05e-06 | 1.22e-05 | 6/0/33 | 0 |
| Overall | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | -4.3747 | [-8.7707, -0.5348] | 0.852 | 1 | 12/0/27 | 0 |
| Overall | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | +0.0014 | [-0.0215, +0.0271] | 0.387 | 1 | 13/0/26 | 0 |
| Overall | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0096 | [+0.0049, +0.0145] | 0.000593 | 0.00178 | 28/0/11 | 0 |
| Overall | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0073 | [-0.0046, +0.0179] | 0.0372 | 0.0745 | 25/0/14 | 0 |
| Overall | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | -0.0086 | [-0.0221, +0.0011] | 0.0727 | 0.0745 | 12/0/27 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | -0.0010 | [-0.0037, +0.0018] | 0.121 | 0.603 | 13/0/26 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | -0.0035 | [-0.0060, -0.0010] | 0.00684 | 0.0411 | 11/0/28 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | -0.3953 | [-1.1449, +0.3004] | 0.674 | 1 | 19/0/20 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | +0.0051 | [-0.0021, +0.0132] | 0.46 | 1 | 21/0/18 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0123 | [+0.0088, +0.0159] | 4.14e-08 | 3.31e-07 | 35/0/4 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | +0.0084 | [+0.0055, +0.0112] | 4.53e-07 | 3.17e-06 | 33/0/6 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | -1.0755 | [-3.2641, +0.3986] | 0.477 | 1 | 20/0/19 | 0 |
| Overall | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | +0.0021 | [-0.0046, +0.0095] | 0.715 | 1 | 22/0/17 | 0 |
| Diseased | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0180 | [+0.0119, +0.0243] | 2.67e-05 | 8.01e-05 | 18/0/2 | 0 |
| Diseased | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | +0.3857 | [-2.2487, +3.7873] | 0.43 | 0.66 | 12/0/8 | 0 |
| Diseased | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -0.0056 | [-0.3754, +0.4565] | 0.33 | 0.66 | 13/0/7 | 0 |
| Diseased | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | -0.0008 | [-0.0060, +0.0050] | 0.388 | 0.388 | 7/0/13 | 0 |
| Diseased | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | -0.0070 | [-0.0118, -0.0022] | 0.00639 | 0.0256 | 3/0/17 | 0 |
| Diseased | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | -2.5320 | [-6.1676, +0.1688] | 0.114 | 0.228 | 12/0/8 | 0 |
| Diseased | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0133 | [+0.0031, +0.0244] | 0.0296 | 0.0887 | 14/0/6 | 0 |
| Diseased | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | +0.0172 | [-0.0022, +0.0388] | 0.349 | 0.349 | 10/0/10 | 0 |
| Diseased | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | -0.0163 | [-0.0301, -0.0034] | 0.00558 | 0.0223 | 5/0/15 | 0 |
| Diseased | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | -9.5035 | [-15.9752, -3.5729] | 0.0637 | 0.191 | 10/0/10 | 0 |
| Diseased | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | +0.0384 | [+0.0047, +0.0758] | 0.133 | 0.265 | 12/0/8 | 0 |
| Diseased | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0166 | [+0.0099, +0.0237] | 0.00021 | 0.000629 | 17/0/3 | 0 |
| Diseased | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0074 | [-0.0147, +0.0259] | 0.143 | 0.286 | 13/0/7 | 0 |
| Diseased | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | -0.0160 | [-0.0417, +0.0028] | 0.154 | 0.286 | 5/0/15 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | +0.0014 | [-0.0029, +0.0060] | 0.956 | 0.982 | 9/0/11 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | -0.0025 | [-0.0064, +0.0016] | 0.245 | 0.982 | 7/0/13 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | -0.7422 | [-1.8772, +0.3196] | 0.261 | 0.982 | 11/0/9 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | +0.0090 | [+0.0001, +0.0179] | 0.123 | 0.739 | 13/0/7 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0136 | [+0.0079, +0.0196] | 0.000322 | 0.00258 | 18/0/2 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | +0.0079 | [+0.0032, +0.0125] | 0.00143 | 0.01 | 16/0/4 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | -2.3441 | [-6.2606, +0.3887] | 0.165 | 0.825 | 11/0/9 | 0 |
| Diseased | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | +0.0066 | [-0.0042, +0.0185] | 0.368 | 0.982 | 13/0/7 | 0 |
| Normal | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | precision | +0.0017 | [-0.0023, +0.0057] | 0.465 | 0.883 | 11/0/8 | 0 |
| Normal | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | hd95 | -0.2595 | [-1.0948, +0.5922] | 0.441 | 0.883 | 13/0/6 | 0 |
| Normal | R4_tuned_tta8_top2 | FA_primary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | asd | -0.0944 | [-0.2362, +0.0550] | 0.113 | 0.34 | 13/0/6 | 0 |
| Normal | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | dice | -0.0070 | [-0.0102, -0.0041] | 0.00042 | 0.00126 | 2/0/17 | 0 |
| Normal | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | precision | -0.0070 | [-0.0105, -0.0040] | 0.000164 | 0.000656 | 2/0/17 | 0 |
| Normal | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | hd95 | +0.3376 | [-0.6382, +1.1046] | 0.0955 | 0.191 | 4/0/15 | 0 |
| Normal | R4_tuned_tta8_top2 | FB_rasnet_vs_segresnet | rasnet_v1_1 vs segresnet_v1_1 | cldice | +0.0006 | [-0.0094, +0.0128] | 0.395 | 0.395 | 6/0/13 | 0 |
| Normal | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | dice | -0.0072 | [-0.0118, -0.0013] | 0.00169 | 0.00351 | 2/0/17 | 0 |
| Normal | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | precision | -0.0091 | [-0.0118, -0.0064] | 7.63e-06 | 3.05e-05 | 1/0/18 | 0 |
| Normal | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | hd95 | +1.0241 | [-3.6805, +3.7813] | 0.00141 | 0.00351 | 2/0/17 | 0 |
| Normal | R4_tuned_tta8_top2 | FC_rasnet_vs_vnet | rasnet_v1_1 vs vnet_v1_1 | cldice | -0.0377 | [-0.0545, -0.0134] | 0.00117 | 0.00351 | 1/0/18 | 0 |
| Normal | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | dice | +0.0022 | [-0.0026, +0.0069] | 0.418 | 0.63 | 11/0/8 | 0 |
| Normal | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | cldice | +0.0072 | [-0.0024, +0.0170] | 0.21 | 0.63 | 12/0/7 | 0 |
| Normal | R4_tuned_tta8_top2 | FD_secondary_rasnet_vs_nnunet | rasnet_v1_1 vs nnunet_v2 | recall | -0.0007 | [-0.0024, +0.0010] | 0.293 | 0.63 | 7/0/12 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | dice | -0.0036 | [-0.0062, -0.0010] | 0.0181 | 0.0904 | 4/0/15 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | precision | -0.0045 | [-0.0074, -0.0018] | 0.00458 | 0.0275 | 4/0/15 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | hd95 | -0.0301 | [-0.9709, +0.7257] | 0.312 | 1 | 8/0/11 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_attn_v1_1 | cldice | +0.0011 | [-0.0096, +0.0149] | 0.515 | 1 | 8/0/11 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | dice | +0.0108 | [+0.0070, +0.0147] | 9.54e-05 | 0.000763 | 17/0/2 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | precision | +0.0089 | [+0.0055, +0.0123] | 0.000164 | 0.00115 | 17/0/2 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | hd95 | +0.2598 | [-0.2294, +0.7928] | 0.651 | 1 | 9/0/10 | 0 |
| Normal | R4_tuned_tta8_top2 | FE_ablations_vs_rasnet | rasnet_v1_1 vs ablation_no_ds_v1_1 | cldice | -0.0027 | [-0.0102, +0.0048] | 0.568 | 1 | 9/0/10 | 0 |

### Dice Non-Inferiority: `rasnet_v1_1` vs `nnunet_v2` (Margin −0.005, Primary R4)

| Cohort | Recipe | n | Mean Diff | Median Diff | 95% CI (10k boot) | Wilcoxon p | W/T/L | Non-inferior (> −0.005) | Superior (> 0) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | R4_tuned_tta8_top2 | 39 | +0.0096 | +0.0092 | [+0.0049, +0.0145] | 0.000593 | 28/0/11 | True | True |
| Diseased | R4_tuned_tta8_top2 | 20 | +0.0166 | +0.0158 | [+0.0099, +0.0237] | 0.00021 | 17/0/3 | True | True |
| Normal | R4_tuned_tta8_top2 | 19 | +0.0022 | +0.0014 | [-0.0026, +0.0069] | 0.418 | 11/0/8 | True | False |

## Secondary Recipes (Descriptive Only — Overall)

### `R1_raw_1pass`

| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| vnet_v1_1 | 0.50 | 39 | 0.4571 ± 0.0443 | 0.3127 ± 0.0507 | 0.3127 | 0.8972 ± 0.1232 | 19.3764 ± 7.4656 | 3.4070 ± 1.2178 | 0.7473 ± 0.0644 | 0 |
| ablation_no_ds_v1_1 | 0.50 | 39 | 0.4369 ± 0.0523 | 0.2852 ± 0.0466 | 0.2852 | 0.9581 ± 0.0444 | 21.3456 ± 6.9811 | 3.8299 ± 1.2824 | 0.7253 ± 0.0583 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 39 | 0.4360 ± 0.0493 | 0.2836 ± 0.0436 | 0.2836 | 0.9650 ± 0.0399 | 20.8987 ± 6.7138 | 3.7641 ± 1.2244 | 0.7303 ± 0.0568 | 0 |
| rasnet_v1_1 | 0.50 | 39 | 0.4337 ± 0.0495 | 0.2812 ± 0.0431 | 0.2812 | 0.9692 ± 0.0339 | 21.6160 ± 6.9819 | 3.9435 ± 1.2602 | 0.7281 ± 0.0562 | 0 |
| segresnet_v1_1 | 0.50 | 39 | 0.4335 ± 0.0482 | 0.2828 ± 0.0436 | 0.2828 | 0.9546 ± 0.0583 | 23.0540 ± 8.3916 | 4.1032 ± 1.3564 | 0.7187 ± 0.0569 | 0 |
| nnunet_v2 | 0.50 | 39 | 0.4264 ± 0.0510 | 0.2749 ± 0.0433 | 0.2749 | 0.9706 ± 0.0312 | 30.6850 ± 10.9466 | 5.4134 ± 2.0037 | 0.6913 ± 0.0692 | 0 |

### `R2_raw_tta8`

| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| vnet_v1_1 | 0.50 | 39 | 0.4648 ± 0.0447 | 0.3185 ± 0.0506 | 0.3185 | 0.9038 ± 0.1165 | 17.6120 ± 5.7517 | 3.1294 ± 0.9851 | 0.7585 ± 0.0618 | 0 |
| ablation_no_ds_v1_1 | 0.50 | 39 | 0.4421 ± 0.0519 | 0.2896 ± 0.0473 | 0.2896 | 0.9599 ± 0.0447 | 20.1484 ± 6.7754 | 3.6253 ± 1.2079 | 0.7349 ± 0.0551 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 39 | 0.4396 ± 0.0500 | 0.2870 ± 0.0451 | 0.2870 | 0.9628 ± 0.0411 | 20.5532 ± 6.7993 | 3.6711 ± 1.1907 | 0.7324 ± 0.0563 | 0 |
| segresnet_v1_1 | 0.50 | 39 | 0.4382 ± 0.0479 | 0.2869 ± 0.0441 | 0.2869 | 0.9540 ± 0.0571 | 21.3462 ± 7.1782 | 3.8564 ± 1.2285 | 0.7236 ± 0.0589 | 0 |
| nnunet_v2 | 0.50 | 39 | 0.4368 ± 0.0504 | 0.2834 ± 0.0437 | 0.2834 | 0.9720 ± 0.0274 | 28.5727 ± 10.3556 | 4.8975 ± 1.7777 | 0.7049 ± 0.0608 | 0 |
| rasnet_v1_1 | 0.50 | 39 | 0.4363 ± 0.0503 | 0.2830 ± 0.0436 | 0.2830 | 0.9731 ± 0.0310 | 20.4772 ± 6.7666 | 3.7405 ± 1.2358 | 0.7318 ± 0.0547 | 0 |

### `R3_tuned_1pass_top2`

| Model | τ | n | Dice | Precision | Precision (strict) | Recall | HD95 (mm) | ASD (mm) | clDice | Empties |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| segresnet_v1_1 | 0.50 | 39 | 0.4527 ± 0.0466 | 0.3048 ± 0.0495 | 0.3048 | 0.9233 ± 0.1102 | 18.2132 ± 9.2804 | 3.2288 ± 1.3179 | 0.7516 ± 0.0614 | 0 |
| ablation_no_ds_v1_1 | 0.50 | 39 | 0.4522 ± 0.0507 | 0.3031 ± 0.0505 | 0.3031 | 0.9276 ± 0.0968 | 18.9971 ± 9.2674 | 3.2930 ± 1.2226 | 0.7490 ± 0.0610 | 0 |
| nnunet_v2 | 0.35 | 39 | 0.4492 ± 0.0476 | 0.2961 ± 0.0426 | 0.2961 | 0.9546 ± 0.0757 | 16.9280 ± 6.4953 | 3.1230 ± 1.1279 | 0.7499 ± 0.0625 | 0 |
| rasnet_v1_1 | 0.50 | 39 | 0.4484 ± 0.0484 | 0.2989 ± 0.0487 | 0.2989 | 0.9349 ± 0.0946 | 18.2464 ± 8.1993 | 3.2819 ± 1.2402 | 0.7494 ± 0.0624 | 0 |
| vnet_v1_1 | 0.40 | 39 | 0.4480 ± 0.0410 | 0.3187 ± 0.0550 | 0.3187 | 0.8399 ± 0.1858 | 22.4420 ± 16.7125 | 4.0540 ± 2.7878 | 0.7459 ± 0.0999 | 0 |
| ablation_no_attn_v1_1 | 0.50 | 39 | 0.4479 ± 0.0474 | 0.2985 ± 0.0486 | 0.2985 | 0.9375 ± 0.0981 | 18.4622 ± 8.0953 | 3.3380 ± 1.2761 | 0.7493 ± 0.0624 | 0 |

### Secondary Non-Inferiority (Overall & Subgroups)

| Cohort | Recipe | n | Mean Diff | Median Diff | 95% CI (10k boot) | Wilcoxon p | W/T/L | Non-inferior (> −0.005) | Superior (> 0) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall | R1_raw_1pass | 39 | +0.0074 | +0.0023 | [+0.0005, +0.0150] | 0.18 | 23/0/16 | True | True |
| Overall | R2_raw_tta8 | 39 | -0.0006 | -0.0057 | [-0.0071, +0.0068] | 0.296 | 14/0/25 | False | False |
| Overall | R3_tuned_1pass_top2 | 39 | -0.0008 | +0.0007 | [-0.0052, +0.0035] | 0.972 | 22/0/17 | False | False |
| Diseased | R1_raw_1pass | 20 | +0.0136 | +0.0079 | [+0.0032, +0.0250] | 0.0532 | 13/0/7 | True | True |
| Diseased | R2_raw_tta8 | 20 | +0.0060 | -0.0003 | [-0.0032, +0.0168] | 0.756 | 10/0/10 | True | False |
| Diseased | R3_tuned_1pass_top2 | 20 | +0.0062 | +0.0059 | [+0.0012, +0.0109] | 0.0153 | 16/0/4 | True | True |
| Normal | R1_raw_1pass | 19 | +0.0007 | +0.0004 | [-0.0071, +0.0094] | 0.984 | 10/0/9 | False | False |
| Normal | R2_raw_tta8 | 19 | -0.0075 | -0.0090 | [-0.0153, +0.0011] | 0.0361 | 4/0/15 | False | False |
| Normal | R3_tuned_1pass_top2 | 19 | -0.0081 | -0.0078 | [-0.0136, -0.0028] | 0.0289 | 6/0/13 | False | False |

