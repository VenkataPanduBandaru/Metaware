# Baseline ET -> network model, coverage >= 0.9

## Run info and configuration

- Generated (UTC): 2026-12-08 10:37:19
- Subjects included: 27; excluded or rejected: 249
- Permutations: 1000; seed: 0; data root folder: `S1200`
- Versions: python 3.13.14, numpy 2.4.2, pandas 3.0.0, scipy 1.17.0, scikit-learn 1.8.0, matplotlib 3.10.8

```json
{
  "threshold": 0.9,
  "data_root": "S1200",
  "lags": [
    0,
    2,
    4
  ],
  "n_blocks": 5,
  "n_inner": 4,
  "n_groups": 5,
  "purge": 32,
  "n_perm": 1000,
  "min_shift": 60,
  "seed": 0,
  "alphas": [
    0.1,
    0.31622776601683794,
    1.0,
    3.1622776601683795,
    10.0,
    31.622776601683793,
    100.0,
    316.22776601683796,
    1000.0,
    3162.2776601683795,
    10000.0
  ],
  "n_jobs": 1,
  "min_valid_rows": 300,
  "include_derived": false
}
```

## Included subjects

| subject | et_coverage | n_total | n_valid | n_dropped |
|---|---|---|---|---|
| 100610 | 0.998 | 921 | 782 | 139 |
| 105923 | 0.996 | 921 | 732 | 189 |
| 111312 | 1.000 | 921 | 821 | 100 |
| 114823 | 1.000 | 921 | 768 | 153 |
| 115017 | 0.927 | 921 | 554 | 367 |
| 116726 | 0.984 | 921 | 712 | 209 |
| 118225 | 0.994 | 921 | 460 | 461 |
| 130114 | 1.000 | 921 | 677 | 244 |
| 132118 | 0.943 | 921 | 674 | 247 |
| 144226 | 0.996 | 921 | 740 | 181 |
| 145834 | 0.933 | 921 | 470 | 451 |
| 146129 | 0.976 | 921 | 604 | 317 |
| 146432 | 0.926 | 921 | 596 | 325 |
| 148133 | 1.000 | 921 | 866 | 55 |
| 155938 | 1.000 | 921 | 770 | 151 |
| 157336 | 0.974 | 921 | 641 | 280 |
| 158136 | 0.958 | 921 | 651 | 270 |
| 164636 | 1.000 | 921 | 796 | 125 |
| 167440 | 0.997 | 921 | 816 | 105 |
| 177140 | 0.966 | 921 | 716 | 205 |
| 360030 | 1.000 | 921 | 802 | 119 |
| 385046 | 0.998 | 921 | 884 | 37 |
| 401422 | 0.998 | 921 | 821 | 100 |
| 550439 | 0.976 | 921 | 646 | 275 |
| 644246 | 0.998 | 921 | 844 | 77 |
| 765864 | 0.912 | 921 | 711 | 210 |
| 878877 | 0.973 | 921 | 810 | 111 |

Note: 4 subject(s) passed the coverage threshold but were skipped because fewer than 300 rows had every predictor present (131722, 137128, 164131, 971160). Their fix_dur_mean_ms and sacc_vel_mean are undefined in many TRs (no fixation or saccade).

## Excluded subjects

| subject | reason |
|---|---|
| 131722 | n_valid 287 < 300 |
| 137128 | n_valid 0 < 300 |
| 164131 | n_valid 0 < 300 |
| 971160 | n_valid 109 < 300 |
| 101208 | status='missing' |
| 102109 | status='missing' |
| 102311 | et_coverage 0.220 < 0.9 |
| 102614 | status='missing' |
| 102715 | status='missing' |
| 102816 | et_coverage 0.192 < 0.9 |
| 103010 | status='missing' |
| 103212 | status='missing' |
| 104416 | et_coverage 0.730 < 0.9 |
| 106824 | status='missing' |
| 108020 | status='missing' |
| 108323 | status='missing' |
| 109123 | status='missing' |
| 111211 | status='missing' |
| 111514 | status='missing' |
| 113316 | status='missing' |
| 113417 | status='missing' |
| 114116 | status='missing' |
| 115724 | status='missing' |
| 115825 | et_coverage 0.781 < 0.9 |
| 116423 | status='missing' |
| 117021 | status='missing' |
| 117728 | status='missing' |
| 118831 | status='missing' |
| 119025 | status='missing' |
| 120010 | status='missing' |
| 120414 | status='missing' |
| 120818 | status='missing' |
| 122418 | status='missing' |
| 123723 | status='missing' |
| 125222 | status='missing' |
| 125424 | status='missing' |
| 125525 | et_coverage 0.743 < 0.9 |
| 126426 | known broken subject |
| 126931 | status='missing' |
| 127226 | status='missing' |
| 127731 | status='missing' |
| 127832 | status='missing' |
| 128935 | et_coverage 0.846 < 0.9 |
| 130518 | known broken subject |
| 130720 | status='missing' |
| 131217 | known broken subject |
| 134627 | et_coverage 0.648 < 0.9 |
| 134829 | et_coverage 0.465 < 0.9 |
| 135124 | et_coverage 0.540 < 0.9 |
| 135629 | status='missing' |
| 136126 | status='missing' |
| 136328 | status='missing' |
| 136530 | status='missing' |
| 136631 | status='missing' |
| 137431 | status='missing' |
| 137532 | status='missing' |
| 138130 | status='missing' |
| 138332 | status='missing' |
| 139435 | status='missing' |
| 140117 | status='missing' |
| 143224 | status='missing' |
| 143830 | status='missing' |
| 144933 | status='missing' |
| 145632 | status='missing' |
| 146735 | known broken subject |
| 146836 | status='missing' |
| 146937 | et_coverage 0.864 < 0.9 |
| 147636 | status='missing' |
| 150423 | et_coverage 0.003 < 0.9 |
| 151021 | status='missing' |
| 151324 | status='missing' |
| 151930 | status='missing' |
| 152225 | status='missing' |
| 152427 | status='missing' |
| 153126 | status='missing' |
| 153934 | status='missing' |
| 154330 | status='missing' |
| 156334 | et_coverage 0.594 < 0.9 |
| 158035 | status='missing' |
| 159239 | status='missing' |
| 161832 | status='missing' |
| 162935 | et_coverage 0.278 < 0.9 |
| 165436 | et_coverage 0.243 < 0.9 |
| 165941 | status='missing' |
| 167036 | et_coverage 0.869 < 0.9 |
| 168947 | status='missing' |
| 169545 | status='missing' |
| 171128 | status='missing' |
| 171734 | status='missing' |
| 172635 | status='missing' |
| 175136 | status='missing' |
| 176845 | status='missing' |
| 180230 | status='missing' |
| 180533 | et_coverage 0.550 < 0.9 |
| 183741 | status='missing' |
| 184642 | status='missing' |
| 185038 | status='missing' |
| 186040 | status='missing' |
| 186545 | status='missing' |
| 186848 | status='missing' |
| 186949 | et_coverage 0.217 < 0.9 |
| 188145 | status='missing' |
| 189551 | status='missing' |
| 189652 | status='missing' |
| 190940 | status='missing' |
| 191235 | status='missing' |
| 192237 | status='missing' |
| 193845 | known broken subject |
| 194443 | status='missing' |
| 196851 | status='missing' |
| 196952 | status='missing' |
| 198047 | status='missing' |
| 199352 | status='missing' |
| 199554 | status='missing' |
| 200513 | status='missing' |
| 200816 | status='missing' |
| 202820 | status='missing' |
| 204218 | status='missing' |
| 206323 | status='missing' |
| 206525 | status='missing' |
| 206727 | status='missing' |
| 206828 | status='missing' |
| 206929 | status='missing' |
| 208630 | status='missing' |
| 209531 | status='missing' |
| 210112 | status='missing' |
| 211619 | status='missing' |
| 211821 | status='missing' |
| 212520 | status='missing' |
| 213017 | status='missing' |
| 213522 | status='missing' |
| 219231 | status='missing' |
| 227533 | status='missing' |
| 238033 | status='missing' |
| 239136 | et_coverage 0.662 < 0.9 |
| 248238 | status='missing' |
| 255740 | status='missing' |
| 257946 | status='missing' |
| 274542 | status='missing' |
| 281135 | status='missing' |
| 286347 | status='missing' |
| 299760 | status='missing' |
| 300719 | status='missing' |
| 314225 | status='missing' |
| 325129 | status='missing' |
| 329844 | status='missing' |
| 341733 | status='missing' |
| 342129 | status='missing' |
| 349244 | status='missing' |
| 350330 | status='missing' |
| 355845 | status='missing' |
| 362034 | status='missing' |
| 368551 | status='missing' |
| 368753 | status='missing' |
| 376247 | status='missing' |
| 378756 | status='missing' |
| 384448 | status='missing' |
| 392447 | status='missing' |
| 392750 | status='missing' |
| 394956 | status='missing' |
| 413934 | status='missing' |
| 419239 | status='missing' |
| 421226 | status='missing' |
| 435136 | status='missing' |
| 453542 | status='missing' |
| 454140 | status='missing' |
| 457045 | status='missing' |
| 461743 | status='missing' |
| 462139 | status='missing' |
| 463040 | et_coverage 0.464 < 0.9 |
| 468050 | status='missing' |
| 469961 | status='missing' |
| 481042 | status='missing' |
| 510225 | status='missing' |
| 513130 | status='missing' |
| 516742 | status='missing' |
| 518746 | status='missing' |
| 519647 | status='missing' |
| 531940 | status='missing' |
| 537952 | status='missing' |
| 541640 | status='missing' |
| 552241 | status='missing' |
| 555954 | status='missing' |
| 558657 | status='missing' |
| 558960 | status='missing' |
| 559457 | status='missing' |
| 561949 | status='missing' |
| 567759 | status='missing' |
| 569965 | status='missing' |
| 577762 | status='missing' |
| 578057 | status='missing' |
| 578158 | status='missing' |
| 589567 | status='missing' |
| 590047 | status='missing' |
| 615441 | status='missing' |
| 620333 | status='missing' |
| 623137 | status='missing' |
| 630134 | status='missing' |
| 632037 | status='missing' |
| 634748 | status='missing' |
| 635245 | status='missing' |
| 654552 | et_coverage 0.410 < 0.9 |
| 675661 | status='missing' |
| 680452 | status='missing' |
| 688569 | status='missing' |
| 689470 | status='missing' |
| 692964 | status='missing' |
| 694362 | status='missing' |
| 698168 | status='missing' |
| 701535 | status='missing' |
| 723141 | status='missing' |
| 728454 | status='missing' |
| 729355 | status='missing' |
| 757764 | et_coverage 0.326 < 0.9 |
| 760551 | status='missing' |
| 763557 | status='missing' |
| 774663 | status='missing' |
| 788674 | status='missing' |
| 804646 | status='missing' |
| 809252 | status='missing' |
| 814548 | status='missing' |
| 815247 | status='missing' |
| 818455 | status='missing' |
| 822244 | status='missing' |
| 825553 | status='missing' |
| 825654 | status='missing' |
| 827052 | status='missing' |
| 828862 | status='missing' |
| 832651 | status='missing' |
| 869472 | status='missing' |
| 884064 | status='missing' |
| 886674 | status='missing' |
| 888678 | status='missing' |
| 902242 | status='missing' |
| 905147 | et_coverage 0.420 < 0.9 |
| 908860 | status='missing' |
| 911849 | status='missing' |
| 915554 | status='missing' |
| 929464 | status='missing' |
| 933253 | status='missing' |
| 943862 | et_coverage 0.836 < 0.9 |
| 959069 | status='missing' |
| 962058 | status='missing' |
| 969476 | status='missing' |
| 970764 | status='missing' |
| 973770 | status='missing' |
| 987074 | status='missing' |
| 989987 | status='missing' |
| 995174 | et_coverage 0.129 < 0.9 |

## Methods

- Predictors: 11 HRF-convolved ET metrics (already convolved in `et_bold_aligned.csv`, not convolved again), each at lags [0, 2, 4] TRs. Targets: 13 network BOLD time courses.
- Rows with any missing predictor or target are dropped (no imputation).
- Model: ridge regression, one alpha per network chosen by nested blocked CV on the training rows only (grid of 11 values, 0.1 to 10000).
- Alpha at the grid edge (within): 0% of selected alphas are at the lowest grid value and 40% at the highest (mean over networks); the largest share is 63% for Orbito-Affective. A high share means the grid may be too narrow (per-network values in `alpha_edge.csv`).
- Alpha at the grid edge (across): 0% of selected alphas are at the lowest grid value and 20% at the highest (mean over networks); the largest share is 100% for Somatomotor. A high share means the grid may be too narrow (per-network values in `alpha_edge.csv`).
- Within subject: 5 contiguous blocks; training rows are at least 32 TRs away from the test block; scaler and alpha use training rows only.
- Across subjects: leave-one-subject-out; each subject z-scored with its own statistics.
- Null: each subject's ET table is circularly shifted by a random offset (at least 60 TRs) and the whole pipeline is rerun, 1000 times.
- p_raw = (1 + #{null >= observed}) / (1 + B), one-sided. p_fwer: max-statistic over the 13 networks. q_bh: Benjamini-Hochberg.
- Coefficients: standardised, summed over lags. Within: mean over subjects. Across: one pooled fit; z is relative to the coefficient null from the shifted runs.
- Derived columns (`blink_frequency`, `pupil_mean_blink_weighted`) are excluded.

## Per-network results

### Within-subject (blocked CV)

| network | mean_r | mean_r2 | frac_subjects_pos | null_mean | null_sd | p_raw | p_fwer | q_bh | significant |
|---|---|---|---|---|---|---|---|---|---|
| Auditory | 0.183 | -0.010 | 0.963 | 0.000 | 0.022 | 0.0010 | 0.0010 | 0.0012 | yes |
| Cingulo-Opercular | 0.102 | -0.006 | 0.815 | -0.001 | 0.020 | 0.0010 | 0.0010 | 0.0012 | yes |
| Default Mode | 0.097 | -0.009 | 0.852 | -0.002 | 0.020 | 0.0010 | 0.0010 | 0.0012 | yes |
| Dorsal Attention | 0.148 | -0.008 | 0.963 | -0.000 | 0.021 | 0.0010 | 0.0010 | 0.0012 | yes |
| Frontoparietal | 0.073 | -0.004 | 0.630 | -0.005 | 0.021 | 0.0010 | 0.0020 | 0.0012 | yes |
| Language | 0.214 | 0.006 | 0.926 | 0.001 | 0.022 | 0.0010 | 0.0010 | 0.0012 | yes |
| Orbito-Affective | 0.062 | -0.008 | 0.667 | -0.002 | 0.021 | 0.0020 | 0.0110 | 0.0020 | yes |
| Posterior Multimodal | 0.274 | 0.002 | 0.963 | -0.004 | 0.022 | 0.0010 | 0.0010 | 0.0012 | yes |
| Premotor | 0.113 | -0.014 | 0.815 | 0.003 | 0.020 | 0.0010 | 0.0010 | 0.0012 | yes |
| Primary Visual | 0.372 | 0.058 | 0.963 | -0.004 | 0.023 | 0.0010 | 0.0010 | 0.0012 | yes |
| Secondary Visual | 0.313 | 0.002 | 1.000 | -0.000 | 0.023 | 0.0010 | 0.0010 | 0.0012 | yes |
| Somatomotor | 0.083 | -0.009 | 0.778 | -0.005 | 0.021 | 0.0020 | 0.0020 | 0.0020 | yes |
| Ventral Multimodal | 0.282 | 0.032 | 0.926 | -0.006 | 0.021 | 0.0010 | 0.0010 | 0.0012 | yes |

### Across-subject (leave-one-subject-out)

| network | mean_r | mean_r2 | frac_subjects_pos | null_mean | null_sd | p_raw | p_fwer | q_bh | significant |
|---|---|---|---|---|---|---|---|---|---|
| Auditory | 0.309 | 0.094 | 0.963 | 0.000 | 0.023 | 0.0010 | 0.0010 | 0.0010 | yes |
| Cingulo-Opercular | 0.152 | 0.022 | 0.963 | 0.001 | 0.019 | 0.0010 | 0.0010 | 0.0010 | yes |
| Default Mode | 0.118 | 0.013 | 0.926 | 0.000 | 0.022 | 0.0010 | 0.0010 | 0.0010 | yes |
| Dorsal Attention | 0.204 | 0.042 | 1.000 | 0.001 | 0.021 | 0.0010 | 0.0010 | 0.0010 | yes |
| Frontoparietal | 0.094 | 0.008 | 0.963 | 0.001 | 0.020 | 0.0010 | 0.0010 | 0.0010 | yes |
| Language | 0.263 | 0.067 | 1.000 | 0.001 | 0.023 | 0.0010 | 0.0010 | 0.0010 | yes |
| Orbito-Affective | 0.101 | 0.009 | 0.815 | 0.000 | 0.020 | 0.0010 | 0.0010 | 0.0010 | yes |
| Posterior Multimodal | 0.345 | 0.118 | 1.000 | 0.000 | 0.023 | 0.0010 | 0.0010 | 0.0010 | yes |
| Premotor | 0.139 | 0.018 | 0.963 | 0.001 | 0.021 | 0.0010 | 0.0010 | 0.0010 | yes |
| Primary Visual | 0.452 | 0.207 | 1.000 | -0.001 | 0.024 | 0.0010 | 0.0010 | 0.0010 | yes |
| Secondary Visual | 0.416 | 0.175 | 1.000 | -0.001 | 0.024 | 0.0010 | 0.0010 | 0.0010 | yes |
| Somatomotor | 0.121 | 0.014 | 0.852 | -0.000 | 0.020 | 0.0010 | 0.0010 | 0.0010 | yes |
| Ventral Multimodal | 0.404 | 0.165 | 1.000 | -0.001 | 0.022 | 0.0010 | 0.0010 | 0.0010 | yes |

## Top ET predictors per network

Top 3 by absolute lag-summed standardised coefficient. `z_null` is the pooled coefficient against its null (across analysis only); `sign_cons` is the fraction of subjects (within) or LOSO folds (across) with the same sign.

### Within-subject (blocked CV)

| network | top predictors |
|---|---|
| Auditory | pupil_mean (-0.104, sign_cons 0.96); fix_dur_total_ms (+0.041, sign_cons 0.85); fix_count (+0.026, sign_cons 0.81) |
| Cingulo-Opercular | pupil_mean (-0.034, sign_cons 0.70); fix_dur_total_ms (-0.022, sign_cons 0.74); blink_count (+0.012, sign_cons 0.63) |
| Default Mode | fix_dur_total_ms (-0.024, sign_cons 0.74); sacc_vel_mean (+0.022, sign_cons 0.63); fix_count (-0.012, sign_cons 0.52) |
| Dorsal Attention | sacc_vel_mean (+0.037, sign_cons 0.85); blink_count (-0.032, sign_cons 0.74); pupil_mean (-0.032, sign_cons 0.81) |
| Frontoparietal | sacc_vel_mean (+0.020, sign_cons 0.78); gaze_x_std (+0.019, sign_cons 0.70); fix_dur_total_ms (-0.014, sign_cons 0.52) |
| Language | pupil_mean (-0.071, sign_cons 0.93); blink_count (-0.046, sign_cons 0.78); fix_count (+0.032, sign_cons 0.81) |
| Orbito-Affective | gaze_y_std (-0.018, sign_cons 0.74); pupil_mean (-0.017, sign_cons 0.63); sacc_vel_mean (+0.016, sign_cons 0.63) |
| Posterior Multimodal | pupil_mean (-0.102, sign_cons 0.96); sacc_vel_mean (+0.068, sign_cons 0.85); blink_count (-0.062, sign_cons 0.85) |
| Premotor | pupil_mean (-0.040, sign_cons 0.89); blink_count (-0.012, sign_cons 0.70); sacc_count (+0.011, sign_cons 0.63) |
| Primary Visual | pupil_mean (-0.126, sign_cons 0.96); sacc_vel_mean (+0.095, sign_cons 0.89); sacc_count (+0.051, sign_cons 0.89) |
| Secondary Visual | pupil_mean (-0.120, sign_cons 0.93); sacc_vel_mean (+0.100, sign_cons 0.93); blink_count (-0.079, sign_cons 0.85) |
| Somatomotor | pupil_mean (-0.031, sign_cons 0.89); gaze_x_mean (+0.017, sign_cons 0.67); gaze_y_std (-0.010, sign_cons 0.70) |
| Ventral Multimodal | sacc_vel_mean (+0.106, sign_cons 0.89); pupil_mean (-0.083, sign_cons 0.93); gaze_x_std (+0.052, sign_cons 0.89) |

### Across-subject (leave-one-subject-out)

| network | top predictors |
|---|---|
| Auditory | pupil_mean (-0.255, sign_cons 1.00, z_null -16.8); fix_dur_total_ms (+0.114, sign_cons 1.00, z_null 7.1); gaze_y_mean (+0.055, sign_cons 1.00, z_null 3.7) |
| Cingulo-Opercular | pupil_mean (-0.059, sign_cons 1.00, z_null -4.6); sacc_vel_mean (-0.052, sign_cons 1.00, z_null -3.4); fix_dur_total_ms (-0.041, sign_cons 1.00, z_null -2.9) |
| Default Mode | fix_dur_total_ms (-0.089, sign_cons 1.00, z_null -6.5); pupil_mean (-0.059, sign_cons 1.00, z_null -4.4); fix_dur_mean_ms (+0.043, sign_cons 1.00, z_null 3.0) |
| Dorsal Attention | pupil_mean (-0.095, sign_cons 1.00, z_null -6.4); sacc_vel_mean (+0.093, sign_cons 1.00, z_null 5.8); blink_count (-0.086, sign_cons 1.00, z_null -5.7) |
| Frontoparietal | gaze_x_std (+0.050, sign_cons 1.00, z_null 3.2); pupil_mean (-0.046, sign_cons 1.00, z_null -3.3); fix_dur_total_ms (-0.042, sign_cons 1.00, z_null -3.0) |
| Language | pupil_mean (-0.169, sign_cons 1.00, z_null -10.5); gaze_x_mean (-0.084, sign_cons 1.00, z_null -5.3); blink_count (-0.072, sign_cons 1.00, z_null -4.8) |
| Orbito-Affective | pupil_mean (-0.065, sign_cons 1.00, z_null -4.8); gaze_x_std (+0.046, sign_cons 1.00, z_null 3.0); gaze_y_std (-0.041, sign_cons 1.00, z_null -2.7) |
| Posterior Multimodal | fix_count (+0.236, sign_cons 1.00, z_null 24.3); pupil_mean (-0.208, sign_cons 1.00, z_null -13.4); sacc_count (-0.172, sign_cons 1.00, z_null -17.7) |
| Premotor | pupil_mean (-0.109, sign_cons 1.00, z_null -7.7); blink_count (-0.043, sign_cons 1.00, z_null -2.9); gaze_x_mean (-0.036, sign_cons 1.00, z_null -2.4) |
| Primary Visual | sacc_count (+0.386, sign_cons 1.00, z_null 40.1); fix_count (-0.268, sign_cons 1.00, z_null -27.6); pupil_mean (-0.225, sign_cons 1.00, z_null -15.0) |
| Secondary Visual | sacc_count (+0.318, sign_cons 1.00, z_null 32.1); fix_count (-0.254, sign_cons 1.00, z_null -25.4); pupil_mean (-0.225, sign_cons 1.00, z_null -13.4) |
| Somatomotor | pupil_mean (-0.102, sign_cons 1.00, z_null -7.6); gaze_x_mean (+0.034, sign_cons 1.00, z_null 2.3); gaze_x_std (+0.012, sign_cons 1.00, z_null 0.8) |
| Ventral Multimodal | sacc_vel_mean (+0.183, sign_cons 1.00, z_null 11.3); pupil_mean (-0.183, sign_cons 1.00, z_null -12.7); sacc_count (+0.104, sign_cons 1.00, z_null 11.7) |

## Figures

![r_per_network](figures/r_per_network.png)

![subject_r_strips](figures/subject_r_strips.png)

![coef_heatmap](figures/coef_heatmap.png)

![null_hist_best](figures/null_hist_best.png)

## Conclusions (generated from the numbers above)

- Cohort: 31 subjects pass the coverage >= 0.9 rule, but the analysis uses 27. The other 4 were dropped by a second rule (fewer than 300 rows with every predictor present after removing missing values), so the cohort is not selected by coverage alone.
- Within subjects: 13 of 13 networks beat the circular-shift null at p_fwer < 0.05: Primary Visual (r = 0.372, p_fwer = 0.001), Secondary Visual (r = 0.313, p_fwer = 0.001), Ventral Multimodal (r = 0.282, p_fwer = 0.001), Posterior Multimodal (r = 0.274, p_fwer = 0.001), Language (r = 0.214, p_fwer = 0.001), Auditory (r = 0.183, p_fwer = 0.001), Dorsal Attention (r = 0.148, p_fwer = 0.001), Premotor (r = 0.113, p_fwer = 0.001), Cingulo-Opercular (r = 0.102, p_fwer = 0.001), Default Mode (r = 0.097, p_fwer = 0.001), Somatomotor (r = 0.083, p_fwer = 0.002), Frontoparietal (r = 0.073, p_fwer = 0.002), Orbito-Affective (r = 0.062, p_fwer = 0.011).
- Within subjects: the highest mean r is 0.372 (Primary Visual), positive in 96% of the 27 subjects; its mean R2 is 0.058. The mean r over all networks is 0.178.
- Within subjects: mean R2 is not above 0 for 8 of 13 networks (Auditory, Dorsal Attention, Premotor, Cingulo-Opercular, Default Mode, Somatomotor, Frontoparietal, Orbito-Affective) and its maximum is 0.058. For these networks the ET metrics rank time points in the right direction but do not predict the BOLD level; a significant r is not a large effect.
- Across subjects (leave-one-subject-out): 13 of 13 networks beat the circular-shift null at p_fwer < 0.05: Primary Visual (r = 0.452, p_fwer = 0.001), Secondary Visual (r = 0.416, p_fwer = 0.001), Ventral Multimodal (r = 0.404, p_fwer = 0.001), Posterior Multimodal (r = 0.345, p_fwer = 0.001), Auditory (r = 0.309, p_fwer = 0.001), Language (r = 0.263, p_fwer = 0.001), Dorsal Attention (r = 0.204, p_fwer = 0.001), Cingulo-Opercular (r = 0.152, p_fwer = 0.001), Premotor (r = 0.139, p_fwer = 0.001), Somatomotor (r = 0.121, p_fwer = 0.001), Default Mode (r = 0.118, p_fwer = 0.001), Orbito-Affective (r = 0.101, p_fwer = 0.001), Frontoparietal (r = 0.094, p_fwer = 0.001).
- Across subjects (leave-one-subject-out): the highest mean r is 0.452 (Primary Visual), positive in 100% of the 27 subjects; its mean R2 is 0.207. The mean r over all networks is 0.240.
- Significant in both analyses: Auditory, Cingulo-Opercular, Default Mode, Dorsal Attention, Frontoparietal, Language, Orbito-Affective, Posterior Multimodal, Premotor, Primary Visual, Secondary Visual, Somatomotor, Ventral Multimodal. One ET-to-network equation therefore transfers to unseen subjects for these networks. This is not stimulus-free: all subjects watch the same movie, so the across-subject result also reflects shared stimulus-locked structure (the shift null breaks that alignment), not only subject-independent eye-brain coupling.
- With 1000 permutations the smallest possible p is 0.0010. A significant result shows that ET carries information about the network beyond chance alignment of two autocorrelated series. It does not show that eye behaviour causes the activity (see limitations).

## Limitations

- Shared drivers: the movie drives both eye behaviour and brain activity, and global signal or arousal can move both. A positive r is not evidence of a direct eye-to-network effect. No stimulus regressors are used.
- Small sample: the subject count is the one listed above, so group estimates are noisy and per-subject spread is large.
- HRF start-up: the ET columns are already HRF-convolved; the first ~32 TRs use a truncated kernel.
- Collinearity: fix_count and sacc_count are nearly identical, so ridge splits weight between them and their individual coefficients should not be read alone.
- Structural NaNs: fix_dur_mean_ms and sacc_vel_mean are undefined when no fixation or saccade occurred. Rows with any missing lagged predictor are dropped (no imputation); drop counts are in the subject table.
- `sacc_vel_mean` comes from the saccade amplitude field of the EyeLink ESACC line, not peak velocity (see README).
- Per-subject normalisation: the across-subject analysis z-scores each subject with its own statistics. This does not change Pearson r; it only sets the scale used for R2.
- Null design: the circular shift keeps autocorrelation and the internal structure of the ET table but breaks its alignment with BOLD, including the stimulus phase relation. The max-statistic FWER correction is conservative.

## Open decisions

- Second model (network A = ET + other networks, lagged): designed for in `features.py` but not built. It needs a decision, because the research plan warns that the structural form lets the other networks absorb the ET coefficients.
- Stimulus-confound comparison: the 7T movie stimuli are in `s3://hcp-openaccess/HCP_Resources/7T_Movies` (`movie_stimulus.zip`, about 11 GB) with clip timing in `HCP_7T_Movie_Clip_Timing`. They are not downloaded. They would allow brightness/motion/cut regressors and a stimulus-only model to compare with the ET-only model. A free proxy is the across-subject mean BOLD time course of the training subjects.
- Structural-NaN rule: keep dropping rows with a missing predictor (current), or drop the two columns fix_dur_mean_ms and sacc_vel_mean. A sensitivity check is not run.
