"""Baseline model: predict each brain network's BOLD from lagged, HRF-convolved eye-tracking metrics.

Ridge regression, blocked/purged CV within subjects, leave-subject-out across subjects and a
circular-shift null. See README ("Baseline model").
"""
from .config import BaselineConfig
from .data import (ET_PREDICTORS, EXCLUDED_SUBJECTS, NETWORK_COLUMNS, load_manifest, load_subject,
                   select_subjects)

__all__ = ["BaselineConfig", "ET_PREDICTORS", "EXCLUDED_SUBJECTS", "NETWORK_COLUMNS",
           "load_manifest", "load_subject", "select_subjects"]
