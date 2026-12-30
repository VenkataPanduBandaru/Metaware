"""End-to-end baseline run: select subjects, fit, null, inference, write outputs and report."""
from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from importlib import metadata

import numpy as np
import pandas as pd

from . import analysis, inference
from .config import BaselineConfig
from .data import NETWORK_COLUMNS, load_manifest, load_subject, select_subjects
from .report import ALPHA, make_figures, write_report

logger = logging.getLogger(__name__)


def _versions() -> str:
    parts = [f"python {platform.python_version()}"]
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib"):
        try:
            parts.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pass
    return ", ".join(parts)


def _summary(group: dict, null: dict, targets) -> pd.DataFrame:
    rows = []
    for a in ("within", "across"):
        g = group[a].reindex(list(targets))
        obs = g["mean_r"].to_numpy()
        nl = null[a]
        p_raw = inference.p_value(obs, nl)
        p_fwer = inference.max_stat_fwer(obs, nl)
        q = inference.bh_fdr(p_raw)
        for j, net in enumerate(targets):
            rows.append({"analysis": a, "network": net, "mean_r": obs[j], "mean_r2": g["mean_r2"].iloc[j],
                         "frac_subjects_pos": g["frac_subjects_pos"].iloc[j], "null_mean": nl[:, j].mean(),
                         "null_sd": nl[:, j].std(), "null_p95": np.percentile(nl[:, j], 95),
                         "p_raw": p_raw[j], "p_fwer": p_fwer[j], "q_bh": q[j],
                         "significant": bool(p_fwer[j] < ALPHA)})
    return pd.DataFrame(rows)


def run_baseline(cfg: BaselineConfig):
    """Run the baseline at ``cfg.threshold`` and write everything under ``cfg.out_dir``. Returns the summary table."""
    if cfg.data_root is None:
        raise ValueError("data_root is not set (use --data-root or HCP_ET_DATA_ROOT)")
    out = cfg.out_dir
    (out / "figures").mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(cfg.data_root)
    ids, rejected = select_subjects(manifest, cfg.threshold)
    logger.info("%d subjects selected at coverage >= %g", len(ids), cfg.threshold)
    subjects = {sid: load_subject(cfg.data_root, sid) for sid in ids}
    kept, counts = analysis.filter_subjects(subjects, cfg)
    counts.insert(1, "et_coverage", [float(manifest[s]["et_coverage"]) for s in counts["subject"]])
    rej = rejected.copy()
    rej["included"] = False
    table = pd.concat([counts, rej], ignore_index=True)
    table["included"] = table["included"].astype(bool)
    table.to_csv(out / "subjects.csv", index=False)
    if len(kept) < 3:
        raise ValueError(f"only {len(kept)} usable subjects; need at least 3")

    targets = list(NETWORK_COLUMNS)
    logger.info("within-subject analysis")
    within = analysis.run_within(kept, cfg)
    logger.info("across-subject analysis")
    across = analysis.run_across(kept, cfg)
    pooled = analysis.pooled_coefficients(kept, cfg)
    within["scores"].to_csv(out / "within_scores.csv", index=False)
    across["scores"].to_csv(out / "across_scores.csv", index=False)
    group = {"within": analysis.group_scores(within["scores"], targets),
             "across": analysis.group_scores(across["scores"], targets)}

    logger.info("null: %d permutations", cfg.n_perm)
    null = analysis.run_null(kept, cfg)
    np.savez_compressed(out / "null_within.npz", null=null["within"], networks=np.array(targets))
    np.savez_compressed(out / "null_across.npz", null=null["across"], networks=np.array(targets))

    summary = _summary(group, null, targets)
    summary.to_csv(out / "summary.csv", index=False)
    coefs = analysis.coefficients(within, across, pooled, cfg.lags, null["coef_across"])
    coefs.to_csv(out / "coefficients.csv", index=False)

    edge = {a: analysis.alpha_edge_fractions(r["alphas"], cfg.alphas, targets)
            for a, r in (("within", within), ("across", across))}
    pd.concat([e.assign(analysis=a) for a, e in edge.items()], ignore_index=True).to_csv(
        out / "alpha_edge.csv", index=False)

    meta = {"alpha_edge": edge, "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "versions": _versions(),
            "data_root": cfg.data_root.name, "config_json": json.dumps(cfg.to_dict(), indent=2)}
    (out / "config.json").write_text(json.dumps({**cfg.to_dict(), "utc": meta["utc"], "versions": meta["versions"]},
                                                indent=2), encoding="utf-8")
    figures = make_figures(out / "figures", summary, {"within": null["within"], "across": null["across"]},
                           within["scores"], across["scores"], coefs, targets)
    write_report(out, cfg, table, summary, coefs, figures, meta)
    logger.info("report: %s", out / "report.md")
    return summary
