"""Compatibility shim: the code now lives in the ``hcp_et_fmri`` package.

Kept so ``import et_proccess as et`` in existing notebooks still works.
"""
from hcp_et_fmri.et_metrics import et_process_metrics
from hcp_et_fmri.eyelink import et_process, isnum, parse_asc

__all__ = ["isnum", "et_process", "et_process_metrics", "parse_asc"]
