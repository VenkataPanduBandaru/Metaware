"""Figures and ``report.md`` for the baseline run. Conclusions are generated from the numbers."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ALPHA = 0.05
ANALYSES = ("within", "across")
ANALYSIS_LABEL = {"within": "Within-subject (blocked CV)", "across": "Across-subject (leave-one-subject-out)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _short(names):
    return [n.replace("Cingulo-Opercular", "Cing-Oper").replace("Posterior Multimodal", "Post Multimodal")
            .replace("Ventral Multimodal", "Vent Multimodal").replace("Secondary Visual", "Second Visual")
            .replace("Orbito-Affective", "Orbito-Aff") for n in names]


def make_figures(fig_dir: Path, summary: pd.DataFrame, nulls: dict, within_scores: pd.DataFrame,
                 across_scores: pd.DataFrame, coefs: pd.DataFrame, targets) -> list[Path]:
    """Write the four figures; returns their paths."""
    plt = _plt()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    targets = list(targets)
    short = _short(targets)
    x = np.arange(len(targets))
    paths = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, a in zip(axes, ANALYSES):
        s = summary[summary.analysis == a].set_index("network").reindex(targets)
        nl = nulls[a]
        lo, hi = np.percentile(nl, [2.5, 97.5], axis=0)
        ax.fill_between(x, lo, hi, color="0.8", label="null 95% band")
        ax.plot(x, nl.mean(axis=0), color="0.5", lw=1)
        ax.scatter(x, s["mean_r"], color=np.where(s["significant"], "tab:red", "tab:blue"), zorder=3)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x, short, rotation=60, ha="right")
        ax.set_title(ANALYSIS_LABEL[a])
    axes[0].set_ylabel("mean Pearson r (red: p_fwer < 0.05)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    p = fig_dir / "r_per_network.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    for ax, (a, sc) in zip(axes, (("within", within_scores), ("across", across_scores))):
        per = sc.groupby(["network", "subject"])["r"].mean().unstack("subject").reindex(targets)
        rng = np.random.default_rng(0)
        for i, net in enumerate(targets):
            v = per.loc[net].dropna().to_numpy()
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=8, alpha=0.6, color="tab:blue")
            ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color="k")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x, short, rotation=60, ha="right")
        ax.set_title(ANALYSIS_LABEL[a])
    axes[0].set_ylabel("per-subject r")
    fig.tight_layout()
    p = fig_dir / "subject_r_strips.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, a in zip(axes, ANALYSES):
        c = coefs[coefs.analysis == a].pivot(index="network", columns="metric", values="net_coef").reindex(targets)
        v = np.nanmax(np.abs(c.to_numpy())) or 1.0
        im = ax.imshow(c.to_numpy(), cmap="coolwarm", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(c.shape[1]), c.columns, rotation=60, ha="right")
        ax.set_yticks(range(len(targets)), short)
        ax.set_title(f"{ANALYSIS_LABEL[a]}: standardised coefficient (sum over lags)")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    p = fig_dir / "coef_heatmap.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, a in zip(axes, ANALYSES):
        s = summary[summary.analysis == a].set_index("network").reindex(targets)
        j = int(np.nanargmax(s["mean_r"].to_numpy()))
        ax.hist(nulls[a][:, j], bins=30, color="0.7")
        ax.axvline(s["mean_r"].iloc[j], color="tab:red")
        ax.set_title(f"{ANALYSIS_LABEL[a]}\nbest network: {targets[j]}")
        ax.set_xlabel("group mean r (null histogram, observed in red)")
    fig.tight_layout()
    p = fig_dir / "null_hist_best.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    return paths


def _md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else format(v, floatfmt.get(c, ".3f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def top_predictors(coefs: pd.DataFrame, analysis: str, network: str, k: int = 3) -> pd.DataFrame:
    c = coefs[(coefs.analysis == analysis) & (coefs.network == network)].copy()
    c["abs"] = c["net_coef"].abs()
    return c.sort_values("abs", ascending=False).head(k)


def conclusions(summary: pd.DataFrame, n_subjects: int, n_perm: int, n_pass_coverage: int | None = None,
                threshold: float | None = None, min_valid_rows: int | None = None) -> list[str]:
    """Plain-language statements derived only from the numbers in ``summary``."""
    out = []
    if n_pass_coverage is not None and n_pass_coverage > n_subjects:
        out.append(f"Cohort: {n_pass_coverage} subjects pass the coverage >= {threshold:g} rule, but the analysis "
                   f"uses {n_subjects}. The other {n_pass_coverage - n_subjects} were dropped by a second rule "
                   f"(fewer than {min_valid_rows} rows with every predictor present after removing missing values), "
                   "so the cohort is not selected by coverage alone.")
    for a in ANALYSES:
        s = summary[summary.analysis == a].sort_values("mean_r", ascending=False)
        sig = s[s.significant]
        best = s.iloc[0]
        label = "within subjects" if a == "within" else "across subjects (leave-one-subject-out)"
        if len(sig):
            names = ", ".join(f"{r.network} (r = {r.mean_r:.3f}, p_fwer = {r.p_fwer:.3f})" for r in sig.itertuples())
            out.append(f"{label.capitalize()}: {len(sig)} of {len(s)} networks beat the circular-shift null at "
                       f"p_fwer < {ALPHA}: {names}.")
        else:
            out.append(f"{label.capitalize()}: no network beats the circular-shift null at p_fwer < {ALPHA}. "
                       f"The best is {best.network} (mean r = {best.mean_r:.3f}, p_raw = {best.p_raw:.3f}, "
                       f"p_fwer = {best.p_fwer:.3f}).")
        out.append(f"{label.capitalize()}: the highest mean r is {best.mean_r:.3f} ({best.network}), "
                   f"positive in {best.frac_subjects_pos * 100:.0f}% of the {n_subjects} subjects; its mean R2 is "
                   f"{best.mean_r2:.3f}. The mean r over all networks is {s.mean_r.mean():.3f}.")
        neg = s[s.mean_r2 <= 0]
        if len(neg):
            out.append(f"{label.capitalize()}: mean R2 is not above 0 for {len(neg)} of {len(s)} networks "
                       f"({', '.join(neg.network)}) and its maximum is {s.mean_r2.max():.3f}. For these networks the "
                       "ET metrics rank time points in the right direction but do not predict the BOLD level; "
                       "a significant r is not a large effect.")
        if len(sig) and (sig.mean_r2 <= 0).all():
            out.append(f"{label.capitalize()}: R2 is not above 0 for the significant networks, so the ET metrics "
                       "rank time points in the right direction but do not predict the BOLD level in absolute terms.")
    w = summary[summary.analysis == "within"].set_index("network")
    ac = summary[summary.analysis == "across"].set_index("network")
    both = [n for n in w.index if w.loc[n, "significant"] and ac.loc[n, "significant"]]
    if both:
        out.append("Significant in both analyses: " + ", ".join(both) + ". One ET-to-network equation therefore "
                   "transfers to unseen subjects for these networks. This is not stimulus-free: all subjects watch "
                   "the same movie, so the across-subject result also reflects shared stimulus-locked structure "
                   "(the shift null breaks that alignment), not only subject-independent eye-brain coupling.")
    else:
        out.append("No network is significant in both analyses.")
    out.append(f"With {n_perm} permutations the smallest possible p is {1 / (n_perm + 1):.4f}. A significant "
               "result shows that ET carries information about the network beyond chance alignment of two "
               "autocorrelated series. It does not show that eye behaviour causes the activity (see limitations).")
    return out


LIMITATIONS = [
    "Shared drivers: the movie drives both eye behaviour and brain activity, and global signal or arousal can "
    "move both. A positive r is not evidence of a direct eye-to-network effect. No stimulus regressors are used.",
    "Small sample: the subject count is the one listed above, so group estimates are noisy and per-subject spread is large.",
    "HRF start-up: the ET columns are already HRF-convolved; the first ~32 TRs use a truncated kernel.",
    "Collinearity: fix_count and sacc_count are nearly identical, so ridge splits weight between them and their "
    "individual coefficients should not be read alone.",
    "Structural NaNs: fix_dur_mean_ms and sacc_vel_mean are undefined when no fixation or saccade occurred. Rows "
    "with any missing lagged predictor are dropped (no imputation); drop counts are in the subject table.",
    "`sacc_vel_mean` comes from the saccade amplitude field of the EyeLink ESACC line, not peak velocity (see README).",
    "Per-subject normalisation: the across-subject analysis z-scores each subject with its own statistics. This does "
    "not change Pearson r; it only sets the scale used for R2.",
    "Null design: the circular shift keeps autocorrelation and the internal structure of the ET table but breaks its "
    "alignment with BOLD, including the stimulus phase relation. The max-statistic FWER correction is conservative.",
]

OPEN_DECISIONS = [
    "Second model (network A = ET + other networks, lagged): designed for in `features.py` but not built. It needs "
    "a decision, because the research plan warns that the structural form lets the other networks absorb the ET coefficients.",
    "Stimulus-confound comparison: the 7T movie stimuli are in `s3://hcp-openaccess/HCP_Resources/7T_Movies` "
    "(`movie_stimulus.zip`, about 11 GB) with clip timing in `HCP_7T_Movie_Clip_Timing`. They are not downloaded. "
    "They would allow brightness/motion/cut regressors and a stimulus-only model to compare with the ET-only model. "
    "A free proxy is the across-subject mean BOLD time course of the training subjects.",
    "Structural-NaN rule: keep dropping rows with a missing predictor (current), or drop the two columns "
    "fix_dur_mean_ms and sacc_vel_mean. A sensitivity check is not run.",
]


def _alpha_edge_lines(edge: dict | None) -> list[str]:
    """Report how often the selected ridge alpha sits at the edge of the grid."""
    if not edge:
        return []
    out = []
    for a in ANALYSES:
        e = edge[a]
        low, high = float(e.frac_low.mean()), float(e.frac_high.mean())
        worst = e.assign(t=e.frac_low + e.frac_high).sort_values("t", ascending=False).iloc[0]
        out.append(f"- Alpha at the grid edge ({a}): {low * 100:.0f}% of selected alphas are at the lowest grid value "
                   f"and {high * 100:.0f}% at the highest (mean over networks); the largest share is "
                   f"{worst.t * 100:.0f}% for {worst.network}. A high share means the grid may be too narrow "
                   "(per-network values in `alpha_edge.csv`).")
    return out


def write_report(out_dir: Path, cfg, subjects_table: pd.DataFrame, summary: pd.DataFrame, coefs: pd.DataFrame,
                 figures: list[Path], meta: dict) -> Path:
    """Write ``report.md`` into ``out_dir``."""
    out_dir = Path(out_dir)
    inc = subjects_table[subjects_table.included.astype(bool)]
    exc = subjects_table[~subjects_table.included.astype(bool)]
    targets = list(summary[summary.analysis == "within"].network)
    L = []
    L.append(f"# Baseline ET -> network model, coverage >= {cfg.threshold:g}\n")
    L.append("## Run info and configuration\n")
    L.append(f"- Generated (UTC): {meta['utc']}")
    L.append(f"- Subjects included: {len(inc)}; excluded or rejected: {len(exc)}")
    L.append(f"- Permutations: {cfg.n_perm}; seed: {cfg.seed}; data root folder: `{meta['data_root']}`")
    L.append(f"- Versions: {meta['versions']}")
    L.append("\n```json\n" + meta["config_json"] + "\n```\n")

    L.append("## Included subjects\n")
    cols = ["subject", "et_coverage", "n_total", "n_valid", "n_dropped"]
    inc_t = inc[cols].copy()
    for c in ("n_total", "n_valid", "n_dropped"):
        inc_t[c] = inc_t[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
    L.append(_md_table(inc_t, {"et_coverage": ".3f"}))
    L.append("")
    few = exc[exc["reason"].astype(str).str.contains("n_valid")] if len(exc) else exc
    if len(few):
        L.append(f"Note: {len(few)} subject(s) passed the coverage threshold but were skipped because fewer than "
                 f"{cfg.min_valid_rows} rows had every predictor present ({', '.join(map(str, few['subject']))}). "
                 "Their fix_dur_mean_ms and sacc_vel_mean are undefined in many TRs (no fixation or saccade).\n")
    L.append("## Excluded subjects\n")
    if len(exc):
        L.append(_md_table(exc[["subject", "reason"]]))
    else:
        L.append("None.")
    L.append("")

    L.append("## Methods\n")
    L += [
        "- Predictors: 11 HRF-convolved ET metrics (already convolved in `et_bold_aligned.csv`, not convolved again), "
        f"each at lags {list(cfg.lags)} TRs. Targets: 13 network BOLD time courses.",
        "- Rows with any missing predictor or target are dropped (no imputation).",
        f"- Model: ridge regression, one alpha per network chosen by nested blocked CV on the training rows only "
        f"(grid of {len(cfg.alphas)} values, {min(cfg.alphas):g} to {max(cfg.alphas):g}).",
        *_alpha_edge_lines(meta.get("alpha_edge")),
        f"- Within subject: {cfg.n_blocks} contiguous blocks; training rows are at least {cfg.purge} TRs "
        "away from the test block; scaler and alpha use training rows only.",
        "- Across subjects: leave-one-subject-out; each subject z-scored with its own statistics.",
        f"- Null: each subject's ET table is circularly shifted by a random offset (at least {cfg.min_shift} TRs) "
        f"and the whole pipeline is rerun, {cfg.n_perm} times.",
        "- p_raw = (1 + #{null >= observed}) / (1 + B), one-sided. p_fwer: max-statistic over the 13 networks. "
        "q_bh: Benjamini-Hochberg.",
        "- Coefficients: standardised, summed over lags. Within: mean over subjects. Across: one pooled fit; "
        "z is relative to the coefficient null from the shifted runs.",
        "- Derived columns (`blink_frequency`, `pupil_mean_blink_weighted`) are "
        + ("recomputed inside the folds (include-derived on)." if cfg.include_derived else "excluded."),
        "",
    ]

    L.append("## Per-network results\n")
    for a in ANALYSES:
        s = summary[summary.analysis == a][["network", "mean_r", "mean_r2", "frac_subjects_pos", "null_mean",
                                            "null_sd", "p_raw", "p_fwer", "q_bh", "significant"]].copy()
        s["significant"] = s["significant"].map({True: "yes", False: "no"})
        L.append(f"### {ANALYSIS_LABEL[a]}\n")
        L.append(_md_table(s, {"p_raw": ".4f", "p_fwer": ".4f", "q_bh": ".4f"}))
        L.append("")

    L.append("## Top ET predictors per network\n")
    L.append("Top 3 by absolute lag-summed standardised coefficient. `z_null` is the pooled coefficient against "
             "its null (across analysis only); `sign_cons` is the fraction of subjects (within) or LOSO folds "
             "(across) with the same sign.\n")
    for a in ANALYSES:
        rows = []
        for net in targets:
            t = top_predictors(coefs, a, net)
            desc = "; ".join(f"{r.metric} ({r.net_coef:+.3f}, sign_cons {r.sign_consistency:.2f}"
                             + (f", z_null {r.z_vs_null:.1f}" if not np.isnan(r.z_vs_null) else "") + ")"
                             for r in t.itertuples())
            rows.append({"network": net, "top predictors": desc})
        L.append(f"### {ANALYSIS_LABEL[a]}\n")
        L.append(_md_table(pd.DataFrame(rows)))
        L.append("")

    L.append("## Figures\n")
    for f in figures:
        L.append(f"![{f.stem}](figures/{f.name})\n")

    L.append("## Conclusions (generated from the numbers above)\n")
    for c in conclusions(summary, len(inc), cfg.n_perm, len(inc) + len(few), cfg.threshold, cfg.min_valid_rows):
        L.append(f"- {c}")
    L.append("")
    L.append("## Limitations\n")
    L += [f"- {x}" for x in LIMITATIONS]
    if (inc["subject"].astype(str) == "971160").any():
        L.append("- Subject 971160 has valid_frac < 1 in most TRs although its coverage passes the threshold. "
                 "It is kept because it has enough rows with every predictor present.")
    if cfg.include_derived:
        L.append("- With include-derived on, the across-subject analysis computes the blink-sign threshold from each "
                 "subject's whole run, including the held-out subject, so that analysis is not strictly leak-free "
                 "for the derived columns. The within-subject analysis fits the threshold on training rows only.")
    L.append("")
    L.append("## Open decisions\n")
    L += [f"- {x}" for x in OPEN_DECISIONS]
    L.append("")
    path = out_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
