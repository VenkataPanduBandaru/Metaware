"""Command line: ``python -m hcp_et_fmri.baseline --threshold 0.9``."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import DATA_ROOT_ENV, BaselineConfig

DEFAULT_DATA_ROOT = Path("data") / "S1200"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m hcp_et_fmri.baseline",
                                description="Baseline model: ET metrics -> network BOLD (ridge, blocked CV, circular-shift null).")
    p.add_argument("--threshold", type=float, default=0.9, help="minimum ET coverage, inclusive (default 0.9)")
    p.add_argument("--data-root", type=Path, default=None,
                   help=f"folder with hcp_manifest.json and fMRI/ (default: ${DATA_ROOT_ENV}, then {DEFAULT_DATA_ROOT})")
    p.add_argument("--out-root", type=Path, default=Path("results"), help="output root (default results)")
    p.add_argument("--n-perm", type=int, default=1000, help="null permutations (default 1000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lags", type=int, nargs="+", default=[0, 2, 4], help="lags in TRs (default 0 2 4)")
    p.add_argument("--n-blocks", type=int, default=5, help="within-subject CV blocks (default 5)")
    p.add_argument("--purge", type=int, default=32, help="TRs purged around each test block (default 32)")
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes for the null (default 1)")
    p.add_argument("--include-derived", action="store_true",
                   help="add blink_frequency and pupil_mean_blink_weighted, recomputed inside the folds")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # one grid-edge warning per ridge fit would flood the log (thousands of fits in the null)
    ridge_log = logging.getLogger("hcp_et_fmri.baseline.ridge")
    old_level = ridge_log.level
    ridge_log.setLevel(logging.ERROR)
    cfg = BaselineConfig.from_env(threshold=args.threshold, data_root=args.data_root, out_root=args.out_root,
                                  n_perm=args.n_perm, seed=args.seed, lags=tuple(args.lags),
                                  n_blocks=args.n_blocks, purge=args.purge, n_jobs=args.n_jobs,
                                  include_derived=args.include_derived)
    if cfg.data_root is None:
        cfg.data_root = DEFAULT_DATA_ROOT
    from .pipeline import run_baseline
    try:
        run_baseline(cfg)
    finally:
        ridge_log.setLevel(old_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
