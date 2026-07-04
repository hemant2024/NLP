"""
src/utils.py — Shared utilities: output paths, CSV saving, seed management.
"""

import os
import csv
import random
import numpy as np

# ── Global output directories (set by main.py) ────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR  = os.path.join(BASE_DIR, 'outputs', 'figures')
TABLES_DIR   = os.path.join(BASE_DIR, 'outputs', 'tables')
REPORT_DIR   = os.path.join(BASE_DIR, 'report')


def make_output_dirs():
    """Create all output directories."""
    for d in (FIGURES_DIR, TABLES_DIR, REPORT_DIR,
              os.path.join(BASE_DIR, 'data')):
        os.makedirs(d, exist_ok=True)


def set_seeds(seed: int = 42):
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def fig_path(name: str) -> str:
    """Return absolute path for a figure file."""
    return os.path.join(FIGURES_DIR, name)


def tbl_path(name: str) -> str:
    """Return absolute path for a table CSV file."""
    return os.path.join(TABLES_DIR, name)


def save_csv(rows: list, headers: list, filename: str):
    """
    Save rows to a CSV file in outputs/tables/.

    Args:
        rows    : list of lists/tuples (one per data row)
        headers : list of column header strings
        filename: CSV filename (e.g. 'top10_freq.csv')
    """
    path = tbl_path(filename)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"    Saved table: {path}")
    return path
