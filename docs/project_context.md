# Project context and handover

Short record of what has been decided and done, so work can continue without the original chat history. Keep it updated when a decision changes. The hypothesis and longer research plan are in `research_plan.md`.

## Goal

Predict per-network brain activity (HCP 7T movie fMRI) from eye-tracking (ET) metrics, and test the hypothesis that eye behaviour is an expression of brain state.

- Model 1 (done, baseline): `network = f(ET metrics)`, one model per network.
- Model 2 (planned, not built): `network A = f(ET metrics + other networks)`. The research plan warns that the other networks can absorb the ET weights, so the design needs a decision first.
- Later: dynamical models (VAR/DCM) and deep learning, only once the baseline is solid. With about 700 usable TRs per subject, deep learning is not justified yet.

## Data

- Source: HCP Young Adult, 7T movie run MOVIE1 (921 TRs, TR = 1 s), S1200 release from `s3://hcp-openaccess/HCP_1200` (us-east-1). Each user needs their own HCP access and AWS key (created in BALSA under "Get/Reset AWS S3 Access") and must follow the HCP data use terms.
- The newer 2025 release (`..._rclean_tclean.dtseries.nii`) is only available through the BALSA website with Aspera, which cannot be scripted. HCP advises not to mix releases, so all subjects use S1200.
- There is no official BALSA download API yet (checked 2026).
- The `*_unproc.zip` packages hold raw BOLD only, with no eye-tracking and no structural scans. Do not use them for this project.
- Data and credentials are kept outside the repo (git-ignored `data/`, `.secrets/`). The data root is a configurable path.

## Extraction (package `hcp_et_fmri`)

Per subject:
1. Download from S3 the MOVIE1 eye-tracking `.asc`, its summary CSV and the per-run processed BOLD (`tfMRI_MOVIE1_7T_AP_Atlas_MSMAll_hp2000_clean.dtseries.nii`).
2. Parse the EyeLink `.asc` (samples, fixations, saccades, blinks, messages). Lost-eye values (`.`) are handled.
3. Align ET to fMRI using the `TRIALID N` messages as TR onsets. Do not use the summary CSV's `TRonset`; it is in a different time base.
4. Compute 11 ET metrics per TR and convolve them with the SPM double-gamma HRF.
5. Average BOLD into the 360 Glasser parcels, then into 13 custom networks (FEF moved to Dorsal Attention; V6, V3A/B, V7, MT/MST, PEF, 6a and SCEF not reassigned, open choice).
6. Write `et_bold_aligned.csv` (921 rows) and record status, source, `bold_trs` and `et_coverage` in a manifest. Delete the downloads.

Rules and known issues:
- `et_coverage` = fraction of TRs with valid ET. Subjects are filtered on it, never dropped automatically by the pipeline.
- Subjects whose `.asc` holds only one `TRIALID` cannot be aligned and are marked `failed` (`AlignmentError`). Known cases: 126426, 130518, 131217, 146735, 193845. Old 1-row outputs for them may still exist in the data folder; do not use them.
- `sacc_vel_mean` is actually saccade **amplitude** (from the EyeLink ESACC amplitude field), not velocity.
- `fix_count` and `sacc_count` are nearly collinear; don't interpret their weights alone.
- `fix_dur_mean_ms` and `sacc_vel_mean` are empty in TRs with no complete fixation or saccade, even for well-tracked subjects.

Batch result (276 subject IDs tried): 60 done, 216 missing (207 have no 7T movie data, 8 have BOLD but no eye-tracking, 1 has eye-tracking but no BOLD), 0 failed. 55 done subjects have valid 921-TR outputs; 43 have `et_coverage >= 0.5`, about 31 have `>= 0.9`.

## Baseline model (`hcp_et_fmri.baseline`)

Run: `python -m hcp_et_fmri.baseline --threshold 0.9 --n-perm 1000`. Results go to `results/baseline_cov<threshold>/` (`report.md`, CSVs, figures). Results are committed to git (user decision); `run.log` stays local.

Decisions:
- Subject inclusion by `et_coverage`: start at 0.9, then lower step by step (0.8, 0.5). The threshold is one parameter and each threshold gets its own output folder.
- TRs with any missing predictor are dropped, not imputed. A subject needs at least 300 valid rows.
- At 0.9, 31 subjects pass coverage but 4 (131722, 137128, 164131, 971160) fall below 300 valid rows, leaving 27. Main result keeps all 11 metrics with 27 subjects. A 31-subject run without `fix_dur_mean_ms` and `sacc_vel_mean` is a planned sensitivity check, not yet run.
- Derived columns `blink_frequency` and `pupil_mean_blink_weighted` are excluded (`pupil_mean_blink_weighted` is positive partly by construction).

Method:
- Inputs: 11 HRF-convolved ET metrics at lags 0, 2, 4 TRs (33 inputs). Targets: 13 networks.
- Ridge regression, alpha chosen per network by nested blocked cross-validation on training rows only (grid 0.1 to 10,000).
- Within subject: 5 contiguous time blocks, 32-TR gap between training and test rows, scaling fit on training rows only.
- Across subjects: leave-one-subject-out.
- Null: each subject's ET circularly shifted by at least 60 TRs, whole pipeline rerun 1,000 times. FWER (max statistic) and Benjamini-Hochberg correction across 13 networks.

Results at coverage 0.9 (27 subjects):
- All 13 networks beat the null in both analyses (p_fwer about 0.001).
- Best: Primary Visual, held-out r = 0.37 within subjects and 0.45 across subjects. Weakest: Frontoparietal and Orbito-Affective (r about 0.06 to 0.10).
- Pupil size has a negative weight for nearly every network. Saccade and fixation counts and saccade amplitude drive the visual networks.
- Within-subject R² is at or below 0 for 8 networks: the timing is tracked but the effect size is small.
- Caveats: the movie drives both eyes and brain, so the across-subject result partly reflects shared stimulus timing; no stimulus regressors yet. Correlation does not show cause.

## Next steps (agreed order)

1. Widen the ridge alpha grid (40% of within-subject fits and all across-subject Somatomotor fits hit the top value), rerun at 0.9, and run the 31-subject sensitivity check.
2. Lower the coverage threshold to 0.8, then 0.5.
3. Decide on and build model 2 (ET + other networks).
4. Stimulus confound check: movie stimuli are at `s3://hcp-openaccess/HCP_Resources/7T_Movies` (about 11 GB, not downloaded). A cheaper proxy is the across-subject mean BOLD time course.
5. Optional: a notebook that loads the baseline result files for interactive exploration.

## Working conventions

- Python only for scripts and tooling; no PowerShell scripts for the user.
- No git commit or push unless the user asks.
- Never print, log or commit credentials.
- Research claims need evidence from papers.
