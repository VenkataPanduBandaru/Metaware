"""End-to-end pipeline on a tiny synthetic data root (no HCP files)."""
import json

import pandas as pd
import pytest
from baseline_helpers import make_subjects

from hcp_et_fmri.baseline import BaselineConfig
from hcp_et_fmri.baseline.cli import main
from hcp_et_fmri.baseline.pipeline import run_baseline

N = 400


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("s1200")
    subs = make_subjects(n_sub=6, n=N, seed=5)
    cov = [0.95, 0.93, 0.92, 0.91, 0.6, 0.55]
    manifest = {}
    for (sid, df), c in zip(subs.items(), cov):
        d = root / "fMRI" / sid
        d.mkdir(parents=True)
        df.to_csv(d / "et_bold_aligned.csv")
        manifest[sid] = {"status": "done", "et_coverage": c, "aligned_shape": [N, 27], "bold_trs": N}
    (root / "hcp_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _cfg(root, out, thr):
    return BaselineConfig(threshold=thr, data_root=root, out_root=out, n_perm=10, purge=8, min_shift=30,
                          min_valid_rows=100, seed=2)


def test_two_thresholds_two_folders_and_outputs(root, tmp_path):
    for thr in (0.9, 0.5):
        run_baseline(_cfg(root, tmp_path, thr))
    for name, n_sub in (("baseline_cov0.9", 4), ("baseline_cov0.5", 6)):
        d = tmp_path / name
        for f in ("config.json", "subjects.csv", "within_scores.csv", "across_scores.csv", "summary.csv",
                  "null_within.npz", "null_across.npz", "coefficients.csv", "report.md"):
            assert (d / f).exists(), f
        assert list((d / "figures").glob("*.png"))
        sub = pd.read_csv(d / "subjects.csv")
        assert sub["included"].sum() == n_sub
        assert len(pd.read_csv(d / "summary.csv")) == 26


def test_report_sections(root, tmp_path):
    run_baseline(_cfg(root, tmp_path, 0.9))
    text = (tmp_path / "baseline_cov0.9" / "report.md").read_text(encoding="utf-8")
    for h in ("Run info", "Included subjects", "Excluded subjects", "Methods", "Per-network results",
              "Top ET predictors", "Figures", "Conclusions", "Limitations", "Open decisions"):
        assert f"## {h}" in text or h in text
    assert "p_fwer" in text and "q_bh" in text


def test_same_seed_identical_summary(root, tmp_path):
    run_baseline(_cfg(root, tmp_path / "a", 0.9))
    run_baseline(_cfg(root, tmp_path / "b", 0.9))
    a = (tmp_path / "a" / "baseline_cov0.9" / "summary.csv").read_text()
    b = (tmp_path / "b" / "baseline_cov0.9" / "summary.csv").read_text()
    assert a == b


def test_cli_runs_and_data_root_env(root, tmp_path, monkeypatch):
    monkeypatch.setenv("HCP_ET_DATA_ROOT", str(root))
    assert main(["--threshold", "0.9", "--n-perm", "5", "--out-root", str(tmp_path), "--purge", "8"]) == 0
    assert (tmp_path / "baseline_cov0.9" / "report.md").exists()

