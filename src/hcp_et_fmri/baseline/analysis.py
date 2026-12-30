"""Within-subject and across-subject analyses, the circular-shift null and coefficient summaries."""
from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import BaselineConfig
from .cv import block_splits, subject_group_splits
from .features import Design, build_design
from .null import circular_shift, draw_offset
from .ridge import Standardizer, fit_predict, pearson_r, r2_score, select_alpha

logger = logging.getLogger(__name__)

MIN_TRAIN_ROWS = 30


def filter_subjects(subjects: dict, cfg: BaselineConfig):
    """Keep subjects with at least ``min_valid_rows`` usable rows. Returns (kept, table of per-subject counts)."""
    kept, rows = {}, []
    for sid, df in subjects.items():
        d = build_design(df, cfg.lags, cfg.include_derived)
        ok = d.n_valid >= cfg.min_valid_rows
        rows.append({"subject": sid, "n_total": d.n_total, "n_valid": d.n_valid,
                     "n_dropped": d.n_dropped, "included": ok,
                     "reason": "" if ok else f"n_valid {d.n_valid} < {cfg.min_valid_rows}"})
        if ok:
            kept[sid] = df
    return kept, pd.DataFrame(rows)


def build_designs(subjects: dict, cfg: BaselineConfig, offsets: dict | None = None) -> dict:
    """``{id: (table, Design)}`` after the optional per-subject circular shift of the ET columns."""
    out = {}
    for sid, df in subjects.items():
        off = (offsets or {}).get(sid, 0)
        d = circular_shift(df, off) if off else df
        out[sid] = (d, build_design(d, cfg.lags, cfg.include_derived))
    return out


def _fold_X(df, design: Design, cfg: BaselineConfig, train_pos) -> np.ndarray:
    """Valid-row design for one fold; derived-sign threshold comes from the training rows only."""
    if not cfg.include_derived:
        return design.X[design.valid]
    bf = design.blink_freq[design.valid][train_pos]
    d2 = build_design(df, cfg.lags, True, derive_threshold=(float(np.nanmean(bf)), float(np.nanstd(bf))))
    return d2.X[d2.valid]


def alpha_edge_fractions(alphas, grid, targets) -> pd.DataFrame:
    """Per target: fraction of selected alphas at the lowest or highest grid value. ``alphas`` is (n_fits, q)."""
    a = np.asarray(alphas, float)
    lo, hi = min(grid), max(grid)
    return pd.DataFrame({"network": list(targets), "frac_low": (a == lo).mean(axis=0),
                         "frac_high": (a == hi).mean(axis=0)})


def _within_one(df, design: Design, cfg: BaselineConfig, alpha_log: list | None = None):
    v = design.valid
    Y, tr = design.Y[v], design.tr_index[v]
    folds = []
    for k, (a, b) in enumerate(block_splits(tr, cfg.n_blocks, cfg.purge)):
        if len(a) < MIN_TRAIN_ROWS or len(b) < 2:
            continue
        X = _fold_X(df, design, cfg, a)
        Xtr, Ytr, Xte, Yte = X[a], Y[a], X[b], Y[b]
        alphas = select_alpha(Xtr, Ytr, list(block_splits(tr[a], cfg.n_inner, cfg.purge)), cfg.alphas)
        pred, coef, ymean = fit_predict(Xtr, Ytr, Xte, alphas)
        if alpha_log is not None:
            alpha_log.append(np.asarray(alphas, float))
        folds.append((k, pearson_r(Yte, pred), r2_score(Yte, pred, ymean), coef))
    return folds


def run_within(subjects: dict, cfg: BaselineConfig, shift_offsets: dict | None = None) -> dict:
    """Blocked, purged CV inside each subject. Returns ``{"scores": DataFrame, "coefs": {id: (folds, p, q)}}``."""
    designs = build_designs(subjects, cfg, shift_offsets)
    rows, coefs, alpha_log = [], {}, []
    targets = None
    for sid, (df, d) in designs.items():
        targets = d.targets
        folds = _within_one(df, d, cfg, alpha_log)
        if not folds:
            continue
        for k, r, r2, _ in folds:
            for j, net in enumerate(d.targets):
                rows.append((sid, net, k, r[j], r2[j]))
        coefs[sid] = np.stack([f[3] for f in folds])
    scores = pd.DataFrame(rows, columns=["subject", "network", "fold", "r", "r2"])
    return {"scores": scores, "coefs": coefs, "columns": next(iter(designs.values()))[1].columns if designs else [],
            "targets": targets, "alphas": np.array(alpha_log)}


def _zscored(designs: dict):
    """Per-subject z-scored valid rows: ids, list of X, list of Y."""
    ids, Xs, Ys = [], [], []
    for sid, (_, d) in designs.items():
        ids.append(sid)
        Xs.append(Standardizer().fit_transform(d.X[d.valid]))
        Ys.append(Standardizer().fit_transform(d.Y[d.valid]))
    return ids, Xs, Ys


def _alpha_by_subject_groups(Xs, Ys, cfg):
    """Alpha per target from leave-subject-group-out over the given subjects' pooled rows."""
    label = np.concatenate([np.full(len(x), i) for i, x in enumerate(Xs)])
    X, Y = np.vstack(Xs), np.vstack(Ys)
    splits = [(np.flatnonzero(np.isin(label, a)), np.flatnonzero(np.isin(label, b)))
              for a, b in subject_group_splits(len(Xs), cfg.n_groups)]
    return X, Y, select_alpha(X, Y, splits, cfg.alphas)


def run_across(subjects: dict, cfg: BaselineConfig, shift_offsets: dict | None = None) -> dict:
    """Leave-one-subject-out. Returns ``{"scores": DataFrame, "coefs": (n_subjects, p, q)}``."""
    designs = build_designs(subjects, cfg, shift_offsets)
    ids, Xs, Ys = _zscored(designs)
    if len(ids) < 3:
        raise ValueError("across-subject analysis needs at least 3 subjects")
    targets = next(iter(designs.values()))[1].targets
    rows, coefs, alpha_log = [], [], []
    for i, sid in enumerate(ids):
        rest = [j for j in range(len(ids)) if j != i]
        Xtr, Ytr, alphas = _alpha_by_subject_groups([Xs[j] for j in rest], [Ys[j] for j in rest], cfg)
        pred, coef, ymean = fit_predict(Xtr, Ytr, Xs[i], alphas)
        r, r2 = pearson_r(Ys[i], pred), r2_score(Ys[i], pred, ymean)
        rows += [(sid, net, r[j], r2[j]) for j, net in enumerate(targets)]
        coefs.append(coef)
        alpha_log.append(np.asarray(alphas, float))
    return {"scores": pd.DataFrame(rows, columns=["subject", "network", "r", "r2"]),
            "coefs": np.stack(coefs), "columns": next(iter(designs.values()))[1].columns, "targets": targets,
            "alphas": np.array(alpha_log)}


def pooled_coefficients(subjects: dict, cfg: BaselineConfig, shift_offsets: dict | None = None) -> np.ndarray:
    """One pooled fit on all subjects (per-subject z-scored). Returns standardised coefficients (p, q)."""
    _, Xs, Ys = _zscored(build_designs(subjects, cfg, shift_offsets))
    X, Y, alphas = _alpha_by_subject_groups(Xs, Ys, cfg)
    return fit_predict(X, Y, X[:2], alphas)[1]


def group_scores(scores: pd.DataFrame, targets) -> pd.DataFrame:
    """Per network: mean over subjects of the subject mean r / R2, fraction of subjects with r > 0, sd of r."""
    per_sub = scores.groupby(["network", "subject"])[["r", "r2"]].mean().reset_index()
    g = per_sub.groupby("network")
    out = pd.DataFrame({"mean_r": g["r"].mean(), "mean_r2": g["r2"].mean(),
                        "frac_subjects_pos": g["r"].apply(lambda s: float((s > 0).mean())),
                        "sd_r": g["r"].std(ddof=0)})
    return out.reindex(list(targets))


_NULL_STATE: dict = {}


def _null_init(subjects, cfg):
    _NULL_STATE["subjects"], _NULL_STATE["cfg"] = subjects, cfg


def _null_one(b: int):
    subjects, cfg = _NULL_STATE["subjects"], _NULL_STATE["cfg"]
    offs = {sid: draw_offset(cfg.seed, b, int(sid), len(df), cfg.min_shift) for sid, df in subjects.items()}
    w = run_within(subjects, cfg, offs)
    a = run_across(subjects, cfg, offs)
    return (group_scores(w["scores"], w["targets"])["mean_r"].to_numpy(),
            group_scores(a["scores"], a["targets"])["mean_r"].to_numpy(),
            pooled_coefficients(subjects, cfg, offs))


def run_null(subjects: dict, cfg: BaselineConfig, n_perm: int | None = None) -> dict:
    """Run the whole pipeline on circularly shifted ET for each permutation.

    Returns ``{"within": (B, q), "across": (B, q), "coef_across": (B, p, q)}`` of group mean r and pooled coefficients.
    """
    B = cfg.n_perm if n_perm is None else n_perm
    if cfg.n_jobs > 1:
        with ProcessPoolExecutor(cfg.n_jobs, initializer=_null_init, initargs=(subjects, cfg)) as ex:
            res = list(ex.map(_null_one, range(B), chunksize=max(1, B // (cfg.n_jobs * 8))))
    else:
        _null_init(subjects, cfg)
        res = [_null_one(b) for b in range(B)]
    return {"within": np.stack([r[0] for r in res]), "across": np.stack([r[1] for r in res]),
            "coef_across": np.stack([r[2] for r in res])}


def net_effect(coef: np.ndarray, columns, lags) -> tuple[list[str], np.ndarray]:
    """Sum standardised coefficients over lags: (metrics, array (n_metrics, ..., q)); columns are metric-major."""
    n_lags = len(lags)
    metrics = [columns[i * n_lags].rsplit("@lag", 1)[0] for i in range(len(columns) // n_lags)]
    arr = np.asarray(coef)
    shaped = arr.reshape(arr.shape[:-2] + (len(metrics), n_lags, arr.shape[-1]))
    return metrics, shaped.sum(axis=-2)


def coefficients(within: dict, across: dict, pooled: np.ndarray, lags, null_pooled: np.ndarray | None = None) -> pd.DataFrame:
    """Long table of net (lag-summed) coefficients per analysis, network and ET metric.

    within: mean over subjects with sd and sign consistency; across: pooled fit, mean/sd across LOSO folds,
    and z of the pooled coefficient against the null when ``null_pooled`` (B, p, q) is given.
    """
    columns, targets = within["columns"], within["targets"]
    rows = []
    sub = np.stack([c.mean(axis=0) for c in within["coefs"].values()])
    metrics, w = net_effect(sub, columns, lags)                       # (S, M, q)
    for m, metric in enumerate(metrics):
        for j, net in enumerate(targets):
            mean = w[:, m, j].mean()
            rows.append({"analysis": "within", "network": net, "metric": metric, "net_coef": mean,
                         "sd": w[:, m, j].std(ddof=0), "sign_consistency": float((np.sign(w[:, m, j]) == np.sign(mean)).mean()),
                         "z_vs_null": np.nan})
    _, pooled_e = net_effect(pooled, columns, lags)                    # (M, q)
    _, folds_e = net_effect(across["coefs"], columns, lags)            # (F, M, q)
    null_e = net_effect(null_pooled, columns, lags)[1] if null_pooled is not None else None
    for m, metric in enumerate(metrics):
        for j, net in enumerate(targets):
            z = np.nan
            if null_e is not None:
                sd = null_e[:, m, j].std()
                z = (pooled_e[m, j] - null_e[:, m, j].mean()) / sd if sd > 0 else np.nan
            rows.append({"analysis": "across", "network": net, "metric": metric, "net_coef": pooled_e[m, j],
                         "sd": folds_e[:, m, j].std(ddof=0),
                         "sign_consistency": float((np.sign(folds_e[:, m, j]) == np.sign(pooled_e[m, j])).mean()),
                         "z_vs_null": z})
    return pd.DataFrame(rows)
