"""
src/corpus_analysis.py — Part 1: Zipf's Law & Corpus Analysis (Q1–Q5)

Corpus : Brown Corpus (NLTK), all 15 categories, ~1.16 M tokens.
Outputs : figures/zipf_plot.png, figures/ttr_plot.png, figures/mattr_ttr_combined.png
          tables/q1_top10.csv, tables/q3_top20.csv, tables/q3_bottom20.csv,
          tables/q4_ttr.csv
"""

import os
import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter, deque
from scipy import stats
import nltk

from src.utils import fig_path, save_csv


# ─────────────────────────────────────────────────────────────────────────────
# Corpus loading
# ─────────────────────────────────────────────────────────────────────────────

def load_corpus():
    """
    Load the Brown Corpus (all categories) from NLTK.
    Returns:
        tokens    : flat list of lowercased words
        sentences : list[list[str]], each sentence is a word list
    """
    from nltk.corpus import brown
    print("  Loading Brown Corpus (all 15 categories) …")
    raw_sents = list(brown.sents())
    sentences = [[w.lower() for w in s] for s in raw_sents]
    tokens    = [w for s in sentences for w in s]
    n_types   = len(set(tokens))
    print(f"  Corpus: {len(tokens):,} tokens | {len(sentences):,} sentences | "
          f"{n_types:,} unique word types")
    return tokens, sentences


# ─────────────────────────────────────────────────────────────────────────────
# Q1 — Word frequency table
# ─────────────────────────────────────────────────────────────────────────────

def compute_frequencies(tokens):
    """
    Rank all word types by frequency.
    Returns (Counter, list of (word, freq) sorted by descending freq).
    """
    freq        = Counter(tokens)
    sorted_freq = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    return freq, sorted_freq


def report_top10(sorted_freq, total):
    """Print top-10 and save CSV."""
    rows = [(i+1, w, f, f'{100*f/total:.4f}%')
            for i, (w, f) in enumerate(sorted_freq[:10])]
    print(f"\n  Q1 — Top-10 most frequent words:")
    print(f"  {'Rank':>4}  {'Word':<15}  {'Frequency':>10}  {'% Corpus':>9}")
    print("  " + "─" * 44)
    for rank, word, freq, pct in rows:
        print(f"  {rank:>4}  {word:<15}  {freq:>10,}  {pct:>9}")
    save_csv(rows, ['Rank', 'Word', 'Frequency', 'Pct_Corpus'], 'q1_top10.csv')
    return [(w, f) for _, w, f, _ in rows]


# ─────────────────────────────────────────────────────────────────────────────
# Q2 — Zipf's Law: log-log plot + linear regression
# ─────────────────────────────────────────────────────────────────────────────

def plot_zipf(sorted_freq):
    """
    Plot log10(rank) vs log10(frequency), fit linear regression.
    Zipf's Law predicts slope ≈ -1.
    """
    ranks = np.arange(1, len(sorted_freq) + 1, dtype=float)
    freqs = np.array([f for _, f in sorted_freq], dtype=float)
    log_r = np.log10(ranks)
    log_f = np.log10(freqs)

    slope, intercept, r_val, _, _ = stats.linregress(log_r, log_f)
    r2 = r_val ** 2

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(log_r, log_f, s=1, alpha=0.3, color='steelblue', label='Word types')
    x_line = np.array([log_r.min(), log_r.max()])
    ax.plot(x_line, slope * x_line + intercept, 'r-', lw=2,
            label=f'Regression: y = {slope:.3f}x + {intercept:.3f}\n$R^2$ = {r2:.4f}')
    ax.set_xlabel('log₁₀(Rank)', fontsize=13)
    ax.set_ylabel('log₁₀(Frequency)', fontsize=13)
    ax.set_title("Q2 — Zipf's Law (Brown Corpus)", fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = fig_path('zipf_plot.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  Q2 — Zipf plot saved: {path}")
    print(f"       Slope = {slope:.4f}  (Zipf predicts ≈ -1)  R² = {r2:.4f}")
    verdict = "CONFIRMS" if abs(slope + 1) < 0.15 else "DEVIATES FROM"
    print(f"       Corpus {verdict} Zipf's Law.")
    return float(slope), float(intercept), float(r2)


# ─────────────────────────────────────────────────────────────────────────────
# Q3 — Top-20 / Bottom-20 words with POS & open/closed class
# ─────────────────────────────────────────────────────────────────────────────

# POS tag → (simplified category, open/closed class)
_TAG_INFO = {
    'CC':  ('Conjunction',    'Closed'), 'CD': ('Numeral',      'Open'),
    'DT':  ('Determiner',     'Closed'), 'EX': ('Existential',  'Closed'),
    'FW':  ('Foreign Word',   'Open'),   'IN': ('Preposition',  'Closed'),
    'JJ':  ('Adjective',      'Open'),   'JJR':('Adjective',    'Open'),
    'JJS': ('Adjective',      'Open'),   'LS': ('List Marker',  'Closed'),
    'MD':  ('Modal',          'Closed'),
    'NN':  ('Noun',           'Open'),   'NNS': ('Noun',        'Open'),
    'NNP': ('Proper Noun',    'Open'),   'NNPS':('Proper Noun', 'Open'),
    'PDT': ('Pre-Determiner', 'Closed'), 'POS': ('Possessive',  'Closed'),
    'PRP': ('Pronoun',        'Closed'), 'PRP$':('Pronoun',     'Closed'),
    'RB':  ('Adverb',         'Open'),   'RBR': ('Adverb',      'Open'),
    'RBS': ('Adverb',         'Open'),   'RP':  ('Particle',    'Closed'),
    'SYM': ('Symbol',         'Closed'), 'TO':  ('Particle',    'Closed'),
    'UH':  ('Interjection',   'Open'),
    'VB':  ('Verb',           'Open'),   'VBD': ('Verb',        'Open'),
    'VBG': ('Verb',           'Open'),   'VBN': ('Verb',        'Open'),
    'VBP': ('Verb',           'Open'),   'VBZ': ('Verb',        'Open'),
    'WDT': ('Wh-Determiner',  'Closed'), 'WP':  ('Wh-Pronoun', 'Closed'),
    'WP$': ('Wh-Pronoun',     'Closed'), 'WRB': ('Wh-Adverb',  'Closed'),
    ',':   ('Punctuation',    'Closed'), '.':   ('Punctuation', 'Closed'),
    ':':   ('Punctuation',    'Closed'), '(':   ('Punctuation', 'Closed'),
    ')':   ('Punctuation',    'Closed'),
}


def _tag_words(words):
    tagged = nltk.pos_tag(words)
    result = []
    for w, tag in tagged:
        cat, cls = _TAG_INFO.get(tag, ('Other', 'Open'))
        result.append((w, tag, cat, cls))
    return result


def analyse_top_bottom(sorted_freq, freq):
    """Tag top-20 and bottom-20 words and save CSVs."""
    top20_words    = [w for w, _ in sorted_freq[:20]]
    bottom20_words = [w for w, _ in sorted_freq[-20:]]

    top20_tagged    = _tag_words(top20_words)
    bottom20_tagged = _tag_words(bottom20_words)

    top20_rows    = [(i+1, w, freq[w], tag, cat, cls)
                     for i, (w, tag, cat, cls) in enumerate(top20_tagged)]
    bottom20_rows = [(i+1, w, freq[w], tag, cat, cls)
                     for i, (w, tag, cat, cls) in enumerate(bottom20_tagged)]

    hdrs = ['Rank', 'Word', 'Frequency', 'POS_Tag', 'Category', 'Class']
    save_csv(top20_rows,    hdrs, 'q3_top20.csv')
    save_csv(bottom20_rows, hdrs, 'q3_bottom20.csv')

    print("\n  Q3 — Top-20 words:")
    print(f"  {'#':>2}  {'Word':<16}  {'Freq':>8}  {'POS':<6}  {'Category':<16}  Class")
    print("  " + "─" * 62)
    for rank, w, f, tag, cat, cls in top20_rows:
        print(f"  {rank:>2}  {w:<16}  {f:>8,}  {tag:<6}  {cat:<16}  {cls}")

    print("\n  Q3 — Bottom-20 words (hapax legomena region):")
    print(f"  {'#':>2}  {'Word':<20}  {'Freq':>5}  {'POS':<6}  {'Category':<16}  Class")
    print("  " + "─" * 62)
    for rank, w, f, tag, cat, cls in bottom20_rows:
        print(f"  {rank:>2}  {w:<20}  {f:>5}  {tag:<6}  {cat:<16}  {cls}")

    return top20_rows, bottom20_rows


# ─────────────────────────────────────────────────────────────────────────────
# Q4 — Type-Token Ratio at fixed sizes
# ─────────────────────────────────────────────────────────────────────────────

TTR_SIZES = [10_000, 50_000, 100_000, 500_000, 1_000_000]


def compute_ttr(tokens):
    """Compute TTR at each size in TTR_SIZES (truncates to corpus length)."""
    sizes, ttrs = [], []
    for sz in TTR_SIZES:
        actual = min(sz, len(tokens))
        subset = tokens[:actual]
        ttr    = len(set(subset)) / actual
        sizes.append(actual)
        ttrs.append(ttr)
    return sizes, ttrs


def plot_ttr(sizes, ttrs):
    """Plot corpus size vs TTR and save."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([s/1000 for s in sizes], ttrs, 'o-',
            color='steelblue', lw=2, ms=9, zorder=3)
    for s, t in zip(sizes, ttrs):
        ax.annotate(f'{t:.4f}', xy=(s/1000, t), xytext=(4, 6),
                    textcoords='offset points', fontsize=9, color='navy')
    ax.set_xlabel('Corpus Size (×1,000 tokens)', fontsize=12)
    ax.set_ylabel('Type-Token Ratio (TTR)', fontsize=12)
    ax.set_title('Q4 — Type-Token Ratio vs. Corpus Size', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = fig_path('ttr_plot.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  Q4 — TTR plot saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Q5 — MATTR: moving-average TTR (O(N) sliding window)
#      Combined plot: raw TTR per 1000-token chunk vs MATTR
# ─────────────────────────────────────────────────────────────────────────────

def compute_mattr(tokens, window: int = 1000):
    """
    Moving-Average TTR using a sliding window of fixed size W.
    Algorithm: maintain a deque + Counter for O(N) operation.
    Returns list of TTR values, one per window position.
    """
    counts  = Counter()
    dq      = deque()
    n_types = 0
    ttr_list = []

    for token in tokens:
        if counts[token] == 0:
            n_types += 1
        counts[token] += 1
        dq.append(token)

        if len(dq) > window:
            old = dq.popleft()
            counts[old] -= 1
            if counts[old] == 0:
                n_types -= 1
                del counts[old]

        if len(dq) == window:
            ttr_list.append(n_types / window)

    return ttr_list


def compute_raw_chunk_ttr(tokens, chunk_size: int = 1000):
    """
    Raw TTR for each non-overlapping chunk of chunk_size tokens.
    Returns list of TTR values (one per chunk).
    """
    chunks = [tokens[i:i+chunk_size]
              for i in range(0, len(tokens) - chunk_size + 1, chunk_size)]
    return [len(set(c)) / chunk_size for c in chunks if len(c) == chunk_size]


def plot_mattr_combined(raw_ttrs, mattr_list, window: int = 1000):
    """
    Q5: Plot raw TTR and MATTR on the SAME graph.
    X-axis: chunk index (each = window tokens).
    """
    n = min(len(raw_ttrs), len(mattr_list))
    xs = [(i + 1) * window / 1000 for i in range(n)]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(xs, raw_ttrs[:n], color='tomato',   lw=0.8, alpha=0.5,
            label='Raw chunk TTR')
    ax.plot(xs, mattr_list[:n], color='steelblue', lw=1.5,
            label=f'MATTR (window={window:,})')
    mattr_mean = float(np.mean(mattr_list))
    ax.axhline(mattr_mean, color='navy', ls='--', lw=1.2,
               label=f'MATTR mean = {mattr_mean:.4f}')

    ax.set_xlabel('Corpus Position (×1,000 tokens)', fontsize=12)
    ax.set_ylabel('TTR', fontsize=12)
    ax.set_title('Q5 — Raw TTR vs. MATTR (Moving-Average TTR)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = fig_path('mattr_ttr_combined.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Q5 — MATTR combined plot saved: {path}")
    return mattr_mean


# ─────────────────────────────────────────────────────────────────────────────
# Main Part-1 runner
# ─────────────────────────────────────────────────────────────────────────────

def run_corpus_analysis():
    """
    Execute Q1–Q5 and return a results dict.
    The dict is passed to Part 2 (contains sentences + tokens).
    """
    tokens, sentences = load_corpus()
    total = len(tokens)
    freq, sorted_freq = compute_frequencies(tokens)

    # Q1
    top10 = report_top10(sorted_freq, total)

    # Q2
    slope, intercept, r2 = plot_zipf(sorted_freq)

    # Q3
    top20_rows, bottom20_rows = analyse_top_bottom(sorted_freq, freq)

    # Q4
    sizes, ttrs = compute_ttr(tokens)
    ttr_rows = [(s, int(t*s), round(t, 5)) for s, t in zip(sizes, ttrs)]
    save_csv(ttr_rows, ['Corpus_Size', 'Types', 'TTR'], 'q4_ttr.csv')
    print("\n  Q4 — TTR values:")
    for s, types, ttr in ttr_rows:
        print(f"    {s:>9,} tokens → {types:>6,} types → TTR = {ttr:.5f}")
    plot_ttr(sizes, ttrs)

    # Q5 — MATTR + combined plot
    print("  Q5 — Computing MATTR (window=1000) …")
    mattr_list = compute_mattr(tokens, window=1000)
    raw_ttrs   = compute_raw_chunk_ttr(tokens, chunk_size=1000)
    mattr_mean = plot_mattr_combined(raw_ttrs, mattr_list, window=1000)
    print(f"       Mean MATTR = {mattr_mean:.5f}")

    results = {
        'corpus':       'Brown Corpus (NLTK, all 15 categories)',
        'n_tokens':     total,
        'n_sentences':  len(sentences),
        'n_types':      len(freq),
        'top10':        top10,
        'top20_rows':   top20_rows,
        'bottom20_rows':bottom20_rows,
        'zipf_slope':   slope,
        'zipf_intercept': intercept,
        'zipf_r2':      r2,
        'ttr_sizes':    sizes,
        'ttr_values':   ttrs,
        'mattr_mean':   mattr_mean,
        # Passed to Part 2:
        'sentences':    sentences,
        'tokens':       tokens,
    }
    print("  [Part 1] Done.")
    return results
