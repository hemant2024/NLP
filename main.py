"""
main.py — NLP Assignment 1 Entry Point
IIT Jodhpur | Brown Corpus + HMM POS Tagger

Usage:
    python main.py

Runs all three parts end-to-end and generates:
  outputs/figures/  ← all PNG plots
  outputs/tables/   ← all CSV tables
  report/report.docx
  report/report.pdf
"""

import os
import sys
import time
import nltk

# ── Resolve project root so imports work regardless of CWD ────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Fixed random seed ─────────────────────────────────────────────────────────
SEED = 42

# ── NLTK data ─────────────────────────────────────────────────────────────────
_NLTK_PACKAGES = [
    ('corpora/brown',                         'brown'),
    ('tokenizers/punkt',                      'punkt'),
    ('tokenizers/punkt_tab',                  'punkt_tab'),
    ('taggers/averaged_perceptron_tagger',     'averaged_perceptron_tagger'),
    ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
    ('corpora/universal_tagset',               'universal_tagset'),
]


def ensure_nltk():
    """Download any missing NLTK data packages."""
    for path, pkg in _NLTK_PACKAGES:
        try:
            nltk.data.find(path)
        except LookupError:
            print(f"  Downloading NLTK: {pkg} …")
            nltk.download(pkg, quiet=True)


def banner(msg: str):
    w = 68
    print()
    print("=" * w)
    print(f"  {msg}")
    print("=" * w)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    banner("NLP ASSIGNMENT 1  |  IIT Jodhpur  |  Brown Corpus")

    # Setup
    from src.utils import make_output_dirs, set_seeds
    make_output_dirs()
    set_seeds(SEED)

    print("\n  [Setup] Ensuring NLTK data …")
    ensure_nltk()

    # ── Part 1 ────────────────────────────────────────────────────────────────
    banner("PART 1 — ZIPF'S LAW & CORPUS ANALYSIS  [Q1–Q5]")
    from src.corpus_analysis import run_corpus_analysis
    r1 = run_corpus_analysis()

    # ── Part 2 ────────────────────────────────────────────────────────────────
    banner("PART 2 — LANGUAGE MODEL  [Q6–Q10]")
    from src.language_model import run_language_model
    r2 = run_language_model(r1['sentences'])

    # ── Part 3 ────────────────────────────────────────────────────────────────
    banner("PART 3 — HMM POS TAGGER (VITERBI FROM SCRATCH)  [Q11–Q14]")
    from src.hmm import run_hmm_tagger
    r3 = run_hmm_tagger()

    # ── Report ────────────────────────────────────────────────────────────────
    banner("GENERATING REPORT  (report.docx + report.pdf)")
    from report.generate_report import generate_all
    generate_all(r1, r2, r3)

    banner("GENERATING IEEE-FORMAT REPORT  (report_ieee.pdf)")
    from report.generate_ieee_report import generate_ieee_report
    generate_ieee_report(r1, r2, r3)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    banner(f"ALL DONE  ({elapsed:.1f}s)")
    from src.utils import BASE_DIR, FIGURES_DIR, TABLES_DIR, REPORT_DIR
    print(f"  Figures : {FIGURES_DIR}")
    print(f"  Tables  : {TABLES_DIR}")
    print(f"  Report  : {REPORT_DIR}")
    print()


if __name__ == '__main__':
    main()
