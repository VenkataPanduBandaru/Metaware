# Metāware project steering

This repo predicts HCP 7T movie fMRI network activity from eye-tracking metrics. Read `docs/project_context.md` for decisions, data facts, results so far and the agreed next steps, and `docs/research_plan.md` for the hypothesis. Keep `docs/project_context.md` updated when a decision or result changes.

Rules:
- Python only for scripts and tooling. Do not give the user PowerShell scripts.
- Do not git commit or push unless the user explicitly asks.
- Never print, log or commit credentials. HCP AWS credentials live in a git-ignored `.secrets/` file (profile `hcp`).
- Keep HCP data out of git (`data/` is ignored). Derived results in `results/` are published (decided by the user); run logs stay local. Data paths must be configurable; no absolute personal paths in code or docs.
- Baseline modelling choices: drop TRs with missing predictors (no imputation), fit scaling and hyperparameters on training folds only, compare against the circular-shift null with correction across the 13 networks.
- `sacc_vel_mean` is saccade amplitude, not velocity. Subjects with a single TRIALID marker fail alignment by design.
- Research claims need evidence from papers.
- On this Windows machine the shell tool's output is often garbled or empty and commands may return early. Set cwd explicitly, have Python scripts write results to a file, then read the file.
