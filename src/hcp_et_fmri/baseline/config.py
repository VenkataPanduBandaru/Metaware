"""Configuration of the baseline ET -> network model."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_ROOT_ENV = "HCP_ET_DATA_ROOT"


def _default_alphas() -> tuple[float, ...]:
    return tuple(float(a) for a in np.logspace(-1, 4, 11))


@dataclass
class BaselineConfig:
    """All parameters of one baseline run.

    ``threshold`` is the minimum ET coverage (inclusive). ``purge`` (TRs) is the gap kept between
    a test block and the training rows, equal to the HRF kernel length. ``min_shift`` is the
    smallest circular shift used by the null.
    """

    threshold: float = 0.9
    data_root: Path | None = None
    out_root: Path = Path("results")
    lags: tuple[int, ...] = (0, 2, 4)
    n_blocks: int = 5
    n_inner: int = 4
    n_groups: int = 5
    purge: int = 32
    n_perm: int = 1000
    min_shift: int = 60
    seed: int = 0
    alphas: tuple[float, ...] = field(default_factory=_default_alphas)
    n_jobs: int = 1
    min_valid_rows: int = 300
    include_derived: bool = False

    def __post_init__(self) -> None:
        self.lags = tuple(int(x) for x in self.lags)
        self.alphas = tuple(float(a) for a in self.alphas)
        if self.data_root is not None:
            self.data_root = Path(self.data_root)
        self.out_root = Path(self.out_root)

    @classmethod
    def from_env(cls, **kwargs) -> "BaselineConfig":
        """Build a config; ``data_root`` falls back to the ``HCP_ET_DATA_ROOT`` environment variable."""
        if kwargs.get("data_root") is None:
            env = os.environ.get(DATA_ROOT_ENV)
            kwargs["data_root"] = Path(env) if env else None
        return cls(**kwargs)

    @property
    def out_dir(self) -> Path:
        return self.out_root / f"baseline_cov{self.threshold:g}"

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "data_root": self.data_root.name if self.data_root else None,
            "lags": list(self.lags), "n_blocks": self.n_blocks, "n_inner": self.n_inner,
            "n_groups": self.n_groups, "purge": self.purge, "n_perm": self.n_perm,
            "min_shift": self.min_shift, "seed": self.seed, "alphas": list(self.alphas),
            "n_jobs": self.n_jobs, "min_valid_rows": self.min_valid_rows,
            "include_derived": self.include_derived,
        }
