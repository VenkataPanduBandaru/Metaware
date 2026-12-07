"""Shared fixtures: a fake S3 client, a config factory and stubs for the heavy processing steps.

Nothing here needs network access or real HCP data.
"""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from hcp_et_fmri import pipeline, sources
from hcp_et_fmri.pipeline import PipelineConfig

try:
    from botocore.exceptions import ClientError
except ImportError:  # pragma: no cover
    ClientError = None


class FakeS3:
    """Minimal stand-in for a boto3 S3 client holding ``{key: bytes}``."""

    def __init__(self, objects):
        self.objects, self.downloads = objects, []

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "nf"}}, "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def download_file(self, Bucket, Key, Filename):
        self.downloads.append(Key)
        Path(Filename).write_bytes(self.objects[Key])


@pytest.fixture
def fake_s3_cls():
    return FakeS3


@pytest.fixture
def s3_client():
    """FakeS3 holding the three files of subject 100610."""
    return FakeS3({k: b"d" for k in sources.s3_keys("HCP_1200", "100610").values()})


@pytest.fixture
def make_cfg(tmp_path):
    """Build a PipelineConfig under tmp_path; keyword arguments override the defaults."""
    def factory(client=None, name="run", **kw):
        base = tmp_path / name
        d = dict(tmp_root=base / "tmp", out_root=base / "out", backup_dir=base / "bk",
                 glasser=None, yeo=None, source="s3", s3_client=client)
        d.update(kw)
        cfg = PipelineConfig(**d)
        cfg.tmp_root.mkdir(parents=True, exist_ok=True)
        return cfg
    return factory


@pytest.fixture
def stub_steps(monkeypatch):
    """Replace ET parsing, fMRI extraction, alignment and merge with tiny fakes.

    ``state.et_trs`` sets how many TRs the fake alignment returns; the fake BOLD has 3 TRs.
    """
    state = SimpleNamespace(et_trs=3, bold_trs=3)

    def et_process(asc, outdir):
        df = pd.DataFrame({"a": [1]})
        for n in ("samples_clean.csv", "events_clean.csv", "messages.csv"):
            df.to_csv(Path(outdir) / n, index=False)
        return df, df, df

    def extract_fmri(bold, glasser, yeo, outdir, **kwargs):
        cols = [f"t{i}" for i in range(state.bold_trs)]
        net = pd.DataFrame([[1.0] * state.bold_trs, [2.0] * state.bold_trs], index=["n1", "n2"], columns=cols)
        for n in ("network_timeseries.csv", "parcel_metadata.csv", "parcel_timeseries.csv"):
            net.to_csv(Path(outdir) / n)

    monkeypatch.setattr(pipeline.eyelink, "et_process", et_process)
    monkeypatch.setattr(pipeline.et_metrics, "et_process_metrics", lambda s, e: pd.DataFrame({"m": [1]}))
    monkeypatch.setattr(pipeline.cifti, "extract_fmri", extract_fmri)
    monkeypatch.setattr(pipeline.alignment, "align_et_to_tr",
                        lambda s, e, summ, msgs_df=None: pd.DataFrame({"x": range(state.et_trs)}))
    monkeypatch.setattr(pipeline.merge, "build_et_bold_aligned", lambda et_tr, net, tr=1.0: pd.DataFrame(
        {"blink_frequency": [1, 2, 3], "pupil_mean_blink_weighted": [1, 2, 3], "blink_count": [0, 1, 0]}))
    return state
