# Metāware

Extract eye-tracking (EyeLink) and fMRI features from the Human Connectome Project (HCP) 7T movie
data and align them per fMRI TR. For each subject the tool produces eye-tracking features per TR,
BOLD time series per functional network, and a merged table that joins the two (eye-tracking
features convolved with a canonical HRF). It was written to study how eye behaviour relates to
brain-network activity during movie watching (see `docs/research_plan.md`).

The project name `hcp-et-fmri` is a placeholder (see [Renaming](#renaming-the-package)).

## Data access and terms

**No HCP data is included.** You need your own HCP access, and you must follow the
[HCP Data Use Terms](https://www.humanconnectome.org/study/hcp-young-adult/data-use-terms)
(including the restricted-data terms where they apply) when you download, store or share anything.
Do not commit raw data, subject-level outputs or credentials to a public repository.

Two sources are supported:

| Source | Release | You need |
|---|---|---|
| `s3` | HCP S1200 in the `hcp-openaccess` bucket | AWS access keys issued through your HCP account |
| `folder` | Files you downloaded yourself, for example the HCP-YA 2025 release from BALSA | The files placed in an ingest folder |

The Glasser parcellation and the RSN network `.dlabel.nii` files are not included. Download them
from their own sources and put them in one folder (default `data/Mapping`):

* `Q1-Q6_RelatedValidation210.CorticalAreas_dil_Final_Final_Areas_Group_Colors.32k_fs_LR.dlabel.nii`
* `CIFTI2-RSN-networks.32k_fs_LR.dlabel.nii`

## Install

Python 3.10 or newer.

```
pip install -e ".[s3,clean]"
```

`s3` adds `boto3` (needed for `--source s3`). `clean` adds `nilearn` (only needed if you pass
confounds to `extract_fmri`). `dev` adds `pytest`. This installs the command `hcp-et-fmri`; you can
also run `python -m hcp_et_fmri` or, from a source checkout without installing, `python tools/hcp_pipeline.py`.

## Configure credentials (S3 source)

Put your keys in an AWS shared-credentials file under a profile name. Keep the file outside any
repository, or in a git-ignored folder (this repo ignores `.secrets/`). Never commit it.

```
[hcp]
aws_access_key_id = <your-access-key-id>
aws_secret_access_key = <your-secret-access-key>
```

The tool picks the file and profile like this:

1. `--aws-credentials <file>`, else the `AWS_SHARED_CREDENTIALS_FILE` environment variable, else
   boto3's default `~/.aws/credentials`.
2. `--aws-profile <name>`, else the `HCP_AWS_PROFILE` environment variable, else `hcp`.

Key values are never read or logged by this code.

## Usage

Run from the folder that contains your `data/` folder, or pass explicit paths.

### From S3 (HCP S1200, 7T MOVIE1)

```
hcp-et-fmri --source s3 --subjects 100610 134829 \
    --aws-credentials /path/to/aws_credentials --aws-profile hcp \
    --tmp-root /path/to/scratch --out-root /path/to/output \
    --mapping-dir /path/to/mapping
```

Per subject, three files are downloaded into `<tmp-root>/<id>/s3` (about 1.3 GB), processed,
the small outputs are copied to `<out-root>`, and the download is deleted.

### From files you downloaded (folder ingest)

Put each subject's files under the ingest folder (`--tmp-root`), as zips (with an optional `.md5`
next to each) or extracted folders. Names must start with the subject id:

```
/path/to/ingest/100610/...                 (zips and/or extracted files, any depth)
/path/to/ingest/100610_something.zip
```

```
hcp-et-fmri --source folder --tmp-root /path/to/ingest --subjects 100610
hcp-et-fmri --source folder --tmp-root /path/to/ingest --discover      # every id found in the folder
```

The tool never logs in to BALSA and never handles BALSA or Aspera tokens. Download the files
yourself. `--download-cmd "<command with {subject} {tmp}>"` can run your own download script when a
subject has no files yet (disabled by default).

File name patterns (`fnmatch` on the file name) can be changed with `--asc-pattern`,
`--summary-pattern` and `--bold-pattern`. Defaults: `*MOV1*eyetrack.asc`,
`*MOV1*eyetrack_summary.csv`, `*tfMRI_MOVIE_7T_Atlas_MSMAll_hp2000_clean_rclean_tclean.dtseries.nii`.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--subjects ID ...` | | Subject ids |
| `--subjects-file FILE` | | Text file with ids (whitespace or comma separated, `#` comments) |
| `--discover` | off | Also process every id found in the ingest folder |
| `--source {folder,s3}` | `folder` | Where raw files come from |
| `--tmp-root DIR` | `$HCP_TMP_ROOT`, else `<system temp>/hcp_tmp` | Ingest and scratch folder. Keep it outside cloud-synced folders. Raw files in it are deleted after success |
| `--out-root DIR` | `./data` (`./data/S1200` for `--source s3`) | Output folder |
| `--mapping-dir DIR` | `./data/Mapping` | Folder with the two dlabel files |
| `--glasser FILE`, `--yeo FILE` | in mapping dir | Explicit dlabel files |
| `--network-scheme NAME` | `glasser13` | How Glasser parcels are grouped into networks |
| `--manifest FILE` | `<out-root>/hcp_manifest.json` | Run state |
| `--log-file FILE` | `<out-root>/hcp_pipeline.log` | Log file |
| `--backup-dir DIR` | `<out-root>/_backup` | Overwritten outputs are saved here (first backup wins) |
| `--tr SECONDS` | `1.0` | TR used for the HRF |
| `--force` | off | Reprocess subjects already `done` |
| `--keep-raw` | off | Do not delete raw files after success |
| `--keep-large` | off | Also keep `samples_clean.csv` (about 35 MB) and `parcel_timeseries.csv` (about 25 MB) |
| `--aws-credentials`, `--aws-profile` | see above | S3 credentials |
| `--s3-bucket`, `--s3-prefix`, `--s3-region` | `hcp-openaccess`, `HCP_1200`, `us-east-1` | S3 location |
| `--asc-pattern`, `--summary-pattern`, `--bold-pattern` | see above | Folder-source file patterns |
| `--download-cmd CMD` | none | Optional download hook (folder source) |

### Resume, failures and the manifest

`<out-root>/hcp_manifest.json` records one entry per subject with a `status`:

* `done`: outputs written and verified. Skipped on the next run unless `--force`.
* `failed`: processing raised an error; `error` holds the reason. Retried on the next run. The loop continues with the next subject.
* `missing`: the subject's required files do not exist (S3) or were not found (folder). Retried on the next run.

A `done` entry also has `source`, `release`, `bold_file`, `bold_trs`, `et_coverage`, `outputs`,
`aligned_shape`, `raw_deleted`, `started` and `finished`.

**Loud failure rule.** Eye-tracking TRs are located through the `TRIALID <n>` messages in the
`.asc` file. If fewer than 2 are found, the subject is marked `failed` with an `AlignmentError`
(a single marker cannot define TR windows; some HCP subjects only have `TRIALID 1`). With
`--source s3`, a subject is also `failed` when the BOLD run and the eye-tracking recording have
different TR counts (`BOLD has 921 TRs but ET has 1`). Nothing is copied to the output folder for a
failed subject, and its raw files are kept. With `--source folder` a longer BOLD run only logs a
warning, because the 2025 release concatenates several movie runs.

## Outputs

Per subject under `<out-root>`:

| File | Content |
|---|---|
| `ET/<id>/events_clean.csv` | Fixations, saccades and blinks |
| `ET/<id>/messages.csv` | `MSG` lines (`time`, `msg`) |
| `ET/<id>/et_metrics.csv` | One row of whole-recording metrics |
| `ET/<id>/<id>_7T_MOV1_eyetrack_summary.csv` | HCP's own summary file, copied |
| `fMRI/<id>/network_timeseries.csv` | Networks x time (`t0`, `t1`, ...) |
| `fMRI/<id>/parcel_metadata.csv` | One row per Glasser parcel |
| `fMRI/<id>/et_bold_aligned.csv` | Per-TR table joining eye-tracking features and network BOLD |
| `ET/<id>/samples_clean.csv`, `fMRI/<id>/parcel_timeseries.csv` | Only with `--keep-large` |

### `et_bold_aligned.csv` (index `TR`, starting at 0)

Eye-tracking features per TR window (from one `TRIALID` to the next). All columns except
`valid_frac` are convolved with the canonical HRF; a TR where the raw value was missing stays NaN.

| Column | Meaning |
|---|---|
| `fix_count`, `fix_dur_mean_ms`, `fix_dur_total_ms` | Fixations starting in the TR: count, mean and total duration |
| `sacc_count`, `sacc_vel_mean` | Saccades starting in the TR: count, mean of the `peak_vel` field (see Limitations) |
| `blink_count` | Blinks starting in the TR |
| `gaze_x_mean`, `gaze_y_mean`, `gaze_x_std`, `gaze_y_std` | Gaze position in pixels, mean and standard deviation |
| `pupil_mean` | Mean pupil size (tracker units) |
| `valid_frac` | Fraction of samples in the TR with finite gaze (not HRF-convolved) |
| 13 network columns | Mean BOLD per network: Primary Visual, Secondary Visual, Auditory, Somatomotor, Cingulo-Opercular, Default Mode, Dorsal Attention, Frontoparietal, Language, Posterior Multimodal, Ventral Multimodal, Orbito-Affective, Premotor |
| `blink_frequency` | Rolling mean of `blink_count` over 10 TRs |
| `pupil_mean_blink_weighted` | `pupil_mean` times +1 where the z-scored `blink_frequency` is at least 0, else -1 |

### `parcel_metadata.csv` (index `parcel_id`)

`parcel_name`, `hemisphere`, `lobe` (rough name-based guess), `network_name`, `yeo_id`, `yeo_label`
(the RSN label with the largest vertex overlap), `overlap_count`, `overlap_fraction`.

### `et_metrics.csv`

`total_fixation_duration_sec`, `average_fixation_duration_ms`, `total_blinks`, `blink_rate_per_min`,
`blink_mean_duration_ms`, `blink_median_duration_ms`, `total_saccades`, `saccade_frequency_per_min`,
`mean_saccadic_velocity`, `max_saccadic_velocity`, `gaze_stability_rms` (pixels), `pupil_baseline`.

### Filtering by eye-tracking quality

HCP eye tracking is often lost for part of a scan. The manifest field `et_coverage` is the fraction
of TRs with at least one valid gaze sample. Use it to select subjects before analysis.

## Python API

```python
import logging
logging.basicConfig(level=logging.INFO)   # progress messages are logged, not printed

import pandas as pd
from hcp_et_fmri import et_process, et_process_metrics, extract_fmri, align_et_to_tr, build_et_bold_aligned

samples, events, msgs = et_process("subject.asc", "et_out")      # writes three csv files
metrics = et_process_metrics(samples, events)
extract_fmri("bold.dtseries.nii", "glasser.dlabel.nii", "rsn.dlabel.nii", outdir="fmri_out")

et_tr = align_et_to_tr(samples, events, "subject_eyetrack_summary.csv", msgs_df=msgs)  # may raise AlignmentError
net = pd.read_csv("fmri_out/network_timeseries.csv", index_col=0)
aligned = build_et_bold_aligned(et_tr, net, tr=1.0)
```

Also available: `canonical_hrf`, `convolve_et_with_hrf`, `cosine_similarity_matrix`,
`partial_correlation_lw`, `assign_network_name`, `NETWORK_SCHEMES`.

## Notebook compatibility

Older notebooks use `import et_proccess as et` and `import fmri_proccess as fmri` with `src/` on
`sys.path`. Those two files are now thin shims that re-export the same names from the package, and
`fmri.main` is `extract_fmri`.

## Limitations

* Only the 7T MOVIE1 run is read from S3 (AP phase encoding). The folder source reads whatever movie file matches the patterns.
* TR is fixed at 1.0 s for the HCP 7T movie (`--tr`).
* Eye-tracking coverage varies a lot between subjects. Filter on `et_coverage`.
* Some subjects have only one `TRIALID` message in the `.asc` file (a handful of S1200 subjects). They cannot be aligned from the data provided and are marked `failed`. Approximating onsets from the summary file is not exact (about 30 ms off on a subject that has all markers), so it is not done.
* The 13-network scheme (`glasser13`) is a project choice, not an official atlas. It places FEF in Dorsal Attention. The region `10r` is listed twice in the map; the last entry (Orbito-Affective) wins.
* The `peak_vel` field (and so `sacc_vel_mean`, `mean_saccadic_velocity`, `max_saccadic_velocity`) is taken from the 9th field of the EyeLink `ESACC` line, which is the saccade amplitude in degrees, not the peak velocity in deg/s (the 10th field). It is kept this way so results stay identical to earlier runs.
* Samples are parsed from every numeric line of the `.asc` file; calibration lines that look like samples can add stray rows at the start of `samples_clean.csv`.
* Folder mode needs the files downloaded manually. Tested on Windows only.

## Tests

```
pip install -e ".[dev]"
python -m pytest tests -q
```

The tests use synthetic files and mocks; they need no network and no HCP data.
`tests/baseline` covers the baseline model with synthetic data. `tests/test_dan_prediction.py` belongs to a separate modelling module; its tests that need `data/fMRI/100610` are skipped when that folder is absent.

## Baseline model
Predicts each of the 13 network BOLD time courses from 11 eye-tracking metrics (HRF-convolved columns of `et_bold_aligned.csv`, lags 0, 2 and 4 TRs) with ridge regression. It is run on the subjects whose `et_coverage` passes a threshold.

```
$env:HCP_ET_DATA_ROOT = "path\to\S1200"       # or --data-root; falls back to data/S1200
python -m hcp_et_fmri.baseline --threshold 0.9 --n-perm 1000
python -m hcp_et_fmri.baseline --threshold 0.8   # rerun with more subjects
python -m hcp_et_fmri.baseline --threshold 0.5
```
Each threshold writes its own folder `results/baseline_cov<threshold>/` (git-ignored). Rerunning the same threshold overwrites that folder only. The same `--seed` gives an identical `summary.csv`.

Outputs per folder: `report.md` (subjects, per-network scores against the null, p_raw / p_fwer / q_bh, top ET predictors, figures, conclusions, limitations, open decisions), `summary.csv` (13 networks x 2 analyses), `subjects.csv`, `within_scores.csv`, `across_scores.csv`, `coefficients.csv`, `null_within.npz`, `null_across.npz`, `config.json`, `figures/*.png`.

| Option | Default | Meaning |
|---|---|---|
| `--threshold` | 0.9 | minimum ET coverage (inclusive) |
| `--data-root` | `$HCP_ET_DATA_ROOT`, then `data/S1200` | folder with `hcp_manifest.json` and `fMRI/` |
| `--out-root` | `results` | output root |
| `--n-perm` | 1000 | circular-shift null permutations |
| `--seed` | 0 | random seed |
| `--lags` | 0 2 4 | lags in TRs |
| `--n-blocks` | 5 | within-subject CV blocks |
| `--purge` | 32 | TRs removed between test block and training rows |
| `--n-jobs` | 1 | worker processes for the null |
| `--include-derived` | off | add `blink_frequency` and `pupil_mean_blink_weighted`, recomputed inside each fold |

Two analyses: within subject (5 contiguous blocks, purged) and across subjects (leave one subject out). Significance comes from a null that circularly shifts each subject's ET relative to BOLD and reruns the whole pipeline; p_fwer is a max-statistic over the 13 networks.

`--include-derived` caveat: in the across-subject analysis the blink-sign threshold is computed from each subject's whole run, including the held-out subject, so that analysis is not strictly leak-free for the derived columns (within-subject uses training rows only). The default run is unaffected. Selected ridge alphas at the grid edge are reported per network in `alpha_edge.csv` and in the report.

Cohort: subjects that pass the coverage threshold but have fewer than `min_valid_rows` rows with every predictor present are also dropped; the report lists them and says so in its Conclusions.

Leakage controls: standardisation, alpha selection and the derived-column threshold use training rows only; a purge of 32 TRs (the HRF kernel) separates test and training blocks; ET is not convolved a second time; the whole-run column `pupil_mean_blink_weighted` and the redundant `blink_frequency` are off by default; the null reruns alpha selection; the five broken subjects (126426, 130518, 131217, 146735, 193845) are always excluded.

Runtime: the null dominates. Use `--n-jobs` to spread permutations over processes; `--n-perm 20` gives a quick smoke run.
## Renaming the package

The name appears in three places: the directory `src/hcp_et_fmri/`, `name =` in `pyproject.toml`,
and the `import hcp_et_fmri` / `from hcp_et_fmri` lines in `tests/`, `tools/hcp_pipeline.py` and the
two shim files in `src/`. Rename the directory and search-and-replace the import name.

## Licence

Released under the MIT licence. See `LICENSE`. Copyright (c) 2026 Venkata Pandu Bandaru.
