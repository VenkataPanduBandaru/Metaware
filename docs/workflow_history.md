# Workflow history

Workflow runs that built this project, in order. They were run from a Kiro session in the earlier project folder (`metaware.ipynb`), so their reports live in that folder's git-ignored `.agents/tasks/`, not in this repo. Reusable versions of the main runs are in `.kiro/workflows/`.

| # | Run | What it did | Outcome | Reports (old project, `.agents/tasks/`) |
|---|---|---|---|---|
| 1 | hcp-pipeline-process-downloads | Ran the folder-mode pipeline on the subjects in Downloads (keep raw files) | 1 done (100610), 23 missing: no processed BOLD | `data/hcp_manifest.json` |
| 2 | investigate-balsa-hcp-download-api | Researched scripted HCP download routes | No BALSA API; S3 (S1200) is the only scriptable route; Aspera scripting unsupported | `hcp-pipeline/balsa_download_api_findings.md` |
| 3 | investigate-hcp-unproc-zip-processability | Inspected the 7T `_unproc.zip` contents | Raw BOLD only, no eye-tracking or structurals; not usable | `hcp-pipeline/unproc_zip_findings.md` |
| 4 | hcp-pipeline-s3-download | Added S3 download mode, fixed TR-count axis and deletion scope, piloted 134829 | S3 access works (us-east-1); pilot 921 rows | `hcp-pipeline/s3_listing_100610.md`, `s3_review.md` |
| 5 | hcp-s1200-batch-all-subjects | Diagnosed pilot ET gaps, added `et_coverage`, ran 276 IDs | Gaps are genuine ET loss; 60 done, 216 missing, 0 failed | `hcp-pipeline/s1200_partA_diagnosis.md`, `s1200_batch_summary.md` |
| 6 | hcp-extraction-clean-package | Refactored extraction into the `hcp_et_fmri` package with README and offline tests | 53 tests pass, outputs identical; single-TRIALID subjects now fail loudly | `hcp-publish/plan.md`, `bug_diagnosis.md`, `review.md`, `final_report.md` |
| 7 | publish-metaware-repo | Built this repo with a fresh history, safety scan, first push | Commit `3cbaf47` on `main` | `hcp-publish/` (build and push notes) |
| 8 | baseline-et-network-model-cov0.9 | Built and ran the ridge baseline at coverage 0.9 | 27 subjects; all 13 networks beat the null; best Primary Visual r 0.45 across subjects | `baseline-model/plan.md`, `features/`, `review.md`, `verdict.json`; results in `results/baseline_cov0.9/` |

Lessons for future runs:
- Review loops gated on a verdict JSON sometimes paused even when the file said `APPROVED` (file written with a BOM by PowerShell). Write verdict files from Python as UTF-8 without BOM, and check the file before granting extra passes.
- Long downloads must run detached with a watchdog and be resumable, because the shell tool can stop returning output.

## Reusable workflow recipes
Four recipes are in `.kiro/workflows/`. To run one, open a Kiro chat in this repo and ask, for example: "Run the workflow at `.kiro/workflows/baseline-run.workflow.json` with threshold 0.8, n_perm 1000, data_root <path>, extra_args empty." Give every input listed below.

| Recipe | Inputs | What it does |
|---|---|---|
| `hcp-s3-batch` | `subjects_file`, `tmp_root` (empty = `C:\hcp_tmp`), `data_root` | Runs the S3 batch detached and resumable, keeps at least 20 GB free, then writes `<data_root>/batch_summary.md` (done/missing/failed, reasons, `et_coverage` distribution). |
| `baseline-run` | `threshold`, `n_perm` (empty = 1000), `data_root`, `extra_args` (optional) | Runs `python -m hcp_et_fmri.baseline`, then a review of leakage controls, cohort, alpha-edge share and report-versus-numbers. Fix and review loop runs at most 2 times until `<data_root>/baseline_review/verdict.json` says APPROVED. |
| `change-with-review` | `task`, `workdir` | Implements a change, runs the tests, reviews it. Loop of at most 2 until `<workdir>/.agents/tasks/change-with-review/verdict.json` says APPROVED. No commit. |
| `safe-commit-push` | `paths` (space-separated), `message`, `push` (yes/no) | Scans the paths for secrets, personal paths, HCP data, files over 5 MB and `data/`, `results/`, `.secrets/`. Stops if anything is found. Otherwise commits only those paths and pushes only if `push` is yes. The other three recipes never commit. |
