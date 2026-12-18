"""Shared settings used by every script.

Folder layout (relative to the folder that contains code/):
  data/raw/            Open e-commerce 1.0 files: amazon-purchases.csv, survey.csv          [read only]
  data/processed/      output of 00_preprocess_beauty_categories.ps1                        [read only]
  data/external/       user-collected inputs: Google Trends, Amazon Reviews 2023 matches,
                       CosIng and retailer lists (see README.md)                             [read only]
  data/analysis/       intermediate files written by the scripts
  outputs/             tables, figures, logs, and manuscript files

To use other locations, set the environment variables
  REPRO_DATA_ROOT  folder that contains raw/, processed/, and external/
  REPRO_WORK_ROOT  folder in which data/analysis/ and outputs/ are written
The scripts never write to the read-only input folders.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("REPRO_DATA_ROOT", ROOT / "data")).resolve()
WORK = Path(os.environ.get("REPRO_WORK_ROOT", ROOT)).resolve()

RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"

# where new results are written
ANALYSIS = WORK / "data" / "analysis"
OUTPUTS = WORK / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
LOGS = OUTPUTS / "logs"

READ_ONLY_DIRS = (RAW, PROCESSED, EXTERNAL)

# ---------------------------------------------------------------- study period
START_DATE = "2018-01-01"          # Monday of the first week
END_DATE = "2022-12-31"            # end of the original period (Saturday)
EXTENDED_END_DATE = "2023-01-01"   # includes Sunday 2023-01-01 so that the last week has 7 days
FIRST_WEEK = "2018-01-01"
LAST_WEEK = "2022-12-26"
N_WEEKS = 261

BEAUTY_GROUPS = [
    "skincare", "haircare", "makeup", "nail",
    "fragrance", "bath_body", "general_beauty",
]

# ---------------------------------------------------------------- reproducibility
SEED = 20261118


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------- common tools
def ensure_dirs() -> None:
    for d in (ANALYSIS, FIGURES, TABLES, LOGS):
        d.mkdir(parents=True, exist_ok=True)


def safe_output_path(path: Path) -> Path:
    """Stop immediately if a script tries to write into a read-only input folder."""
    p = Path(path).resolve()
    for d in READ_ONLY_DIRS:
        if d.resolve() in p.parents or p == d.resolve():
            raise PermissionError(f"Read-only source folder, refusing to write: {p}")
    return p


def rel(path: Path) -> str:
    """Path for logs and tables, relative to the work, data, or project folder."""
    p = Path(path).resolve()
    for base in (WORK, DATA, ROOT):
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            continue
    return p.as_posix()


class StepLogger:
    """Prints messages and writes them to outputs/logs/<name>.log."""

    def __init__(self, name: str):
        ensure_dirs()
        self.path = LOGS / f"{name}.log"
        self._f = open(self.path, "w", encoding="utf-8")

    def __call__(self, *parts) -> None:
        msg = " ".join(str(p) for p in parts)
        print(msg, flush=True)
        self._f.write(msg + "\n")
        self._f.flush()

    def section(self, title: str) -> None:
        self("")
        self("=" * 70)
        self(title)
        self("=" * 70)

    def close(self) -> None:
        self._f.close()


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
