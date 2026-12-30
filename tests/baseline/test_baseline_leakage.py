"""Leakage controls: what each fit is allowed to see."""
from dataclasses import replace

import numpy as np

from hcp_et_fmri.baseline import analysis as an
from hcp_et_fmri.baseline.features import build_design


def _record(monkeypatch):
    calls = []
    orig_sel, orig_fit = an.select_alpha, an.fit_predict

    def sel(X, Y, splits, alphas):
        calls.append(["sel", X.copy()])
        return orig_sel(X, Y, splits, alphas)

    def fit(Xtr, Ytr, Xte, alpha):
        calls.append(["fit", Xtr.copy(), Xte.copy()])
        return orig_fit(Xtr, Ytr, Xte, alpha)

    monkeypatch.setattr(an, "select_alpha", sel)
    monkeypatch.setattr(an, "fit_predict", fit)
    return calls


def _rowset(X):
    return {r.tobytes() for r in np.ascontiguousarray(X)}


def test_alpha_selection_and_fit_never_see_test_rows(subjects, cfg, monkeypatch):
    calls = _record(monkeypatch)
    an.run_within(dict(list(subjects.items())[:2]), cfg)
    assert calls
    for sel, fit in zip(calls[0::2], calls[1::2]):
        assert sel[0] == "sel" and fit[0] == "fit"
        train, test = _rowset(fit[1]), _rowset(fit[2])
        assert not train & test
        assert _rowset(sel[1]) <= train


def test_loso_heldout_subject_not_in_training(subjects, cfg, monkeypatch):
    calls = _record(monkeypatch)
    an.run_across(dict(list(subjects.items())[:4]), cfg)
    fits = [c for c in calls if c[0] == "fit"]
    assert len(fits) == 4
    for f in fits:
        assert not _rowset(f[1]) & _rowset(f[2])


def test_purge_gap_in_actual_folds(subjects, cfg, monkeypatch):
    seen = []
    orig = an.block_splits

    def spy(tr, n, purge):
        for a, b in orig(tr, n, purge):
            if n == cfg.n_blocks:
                gap = np.abs(tr[a][:, None] - tr[b][None, :]).min()
                seen.append(gap)
            yield a, b

    monkeypatch.setattr(an, "block_splits", spy)
    an.run_within(dict(list(subjects.items())[:2]), cfg)
    assert seen and min(seen) > cfg.purge


def test_derived_sign_threshold_comes_from_training_rows(subjects, cfg, monkeypatch):
    cfg2 = replace(cfg, include_derived=True)
    one = dict(list(subjects.items())[:1])
    thr = []
    import hcp_et_fmri.baseline.analysis as mod
    orig = mod.build_design

    def spy(df, lags, include_derived=False, derive_threshold=None, **kw):
        if derive_threshold is not None:
            thr.append(derive_threshold)
        return orig(df, lags, include_derived, derive_threshold, **kw)

    monkeypatch.setattr(mod, "build_design", spy)
    mod.run_within(one, cfg2)
    df = next(iter(one.values()))
    full = build_design(df, cfg.lags, True)
    whole = (float(np.nanmean(full.blink_freq)), float(np.nanstd(full.blink_freq)))
    assert len(thr) == 5 and all(t != whole for t in thr)


def test_no_hrf_convolution_in_baseline_source():
    from pathlib import Path
    import hcp_et_fmri.baseline as b
    for f in Path(b.__file__).parent.glob("*.py"):
        assert "convolve_et_with_hrf" not in f.read_text(encoding="utf-8")
