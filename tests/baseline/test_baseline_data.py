import json
import re
from pathlib import Path

import pytest
from baseline_helpers import make_manifest, make_subject

import numpy as np
from hcp_et_fmri.baseline import BaselineConfig, load_subject, select_subjects
from hcp_et_fmri.baseline.config import DATA_ROOT_ENV
from hcp_et_fmri.baseline.data import EXCLUDED_SUBJECTS, NETWORK_COLUMNS


def test_threshold_is_inclusive():
    kept, rej = select_subjects(make_manifest([0.9, 0.89, 1.0]), 0.9)
    assert kept == ["100000", "100002"]
    assert list(rej["subject"]) == ["100001"]


def test_known_broken_ids_excluded_even_at_full_coverage():
    m = make_manifest([1.0], bad_ids=EXCLUDED_SUBJECTS)
    kept, rej = select_subjects(m, 0.5)
    assert kept == ["100000"]
    assert set(rej["subject"]) == set(EXCLUDED_SUBJECTS)


def test_rejects_status_missing_coverage_and_one_row():
    m = make_manifest([1.0, 1.0, 1.0, 1.0])
    m["100001"]["status"] = "failed"
    m["100002"]["et_coverage"] = None
    m["100003"]["aligned_shape"] = [1, 27]
    kept, rej = select_subjects(m, 0.5)
    assert kept == ["100000"]
    assert set(rej["subject"]) == {"100001", "100002", "100003"}
    assert (rej["reason"] != "").all()


def test_loader_roundtrip_and_missing_column(tmp_path):
    df = make_subject(np.random.default_rng(0), 50)
    d = tmp_path / "fMRI" / "1"
    d.mkdir(parents=True)
    df.to_csv(d / "et_bold_aligned.csv")
    assert list(load_subject(tmp_path, "1")[list(NETWORK_COLUMNS)].columns) == list(NETWORK_COLUMNS)
    df.drop(columns=["Auditory"]).to_csv(d / "et_bold_aligned.csv")
    with pytest.raises(ValueError, match="Auditory"):
        load_subject(tmp_path, "1")


def test_config_out_dir_and_env(monkeypatch):
    assert BaselineConfig(threshold=0.9).out_dir == Path("results/baseline_cov0.9")
    assert BaselineConfig(threshold=0.5).out_dir.name == "baseline_cov0.5"
    monkeypatch.setenv(DATA_ROOT_ENV, "somewhere")
    assert BaselineConfig.from_env().data_root == Path("somewhere")
    assert BaselineConfig.from_env(data_root="x").data_root == Path("x")


def test_no_absolute_personal_paths_in_source():
    src = Path(__import__("hcp_et_fmri.baseline").baseline.__file__).parent
    for f in src.glob("*.py"):
        assert not re.search(r"C:\\\\|C:/|Users", f.read_text(encoding="utf-8")), f.name

