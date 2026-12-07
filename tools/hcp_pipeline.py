#!/usr/bin/env python3
"""Run the HCP 7T eye-tracking + fMRI pipeline from a source checkout (see the root README.md).

Equivalent to ``hcp-et-fmri`` / ``python -m hcp_et_fmri`` once the package is installed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hcp_et_fmri.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
