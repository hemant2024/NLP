"""
src/language_model.py — Part 2: N-gram Language Models (Q6–Q10)

Q6  : MLE Unigram + MLE Bigram
Q7  : Laplace (Add-1) smoothing for Bigram; explain MLE failure
Q8  : Perplexity of Unigram, Bigram (Laplace), Trigram (Laplace) on test set
Q9  : 5 sentences via Bigram ancestral sampling
Q10 : Trigram model; perplexity comparison table; data sparsity discussion
"""

import os
import math
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

from src.utils import fig_path, save_csv


# ─────────────────────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────────────────────

def split_sentences(sentences, train_ratio: float = 0.8, seed: int = 42):
    """80/20 split respecting sentence boundaries (no mid-sentence cut)."""
    rng  = random.Random(seed)
    idxs = list(range(len(sentences)))
    rng.shuffle(idxs)
    cut   = int(len(idxs) * train_ratio)
    train = [sentences[i] for i in sorted(idxs[:cut])]
    test  = [sentences[i] for i in sorted(idxs[cut:])]
    print(f"  Split: {len(train):,} train / {len(test):,} test sentences")
    return train, test


def add_sentence_boundaries(sents):
    """Wrap each sentence with <s> … </s> tokens."""
    return [['<s>'] + s + ['</s>'] for s in sents]


def build_vocab(train_sents, min_count: int = 2):
    """
    Vocabulary = words appearing >= min_count times in training.
    Always includes <s>, </s>, <UNK>.
    """
    counts = Counter(w for s in train_sents for w in s)
    vocab  = {w for w, c in counts.items() if c >= min_count}
    vocab |= {'<s>', '</s>', '<UNK>'}
    return vocab


def replace_unk(sents, vocab):
    """Replace out-of-vocabulary words with <UNK>."""
    return [[w if w in vocab else '<UNK>' for w in s] for s in sents]


# ─────────────────────────────────────────────────────────────────────────────
# Q6 — MLE Unigram
# ─────────────────────────────────────────────────────────────────────────────

def build_unigram_mle(train_sents):
    """
    Formula: P_MLE(w) = count(w) / N
    Returns (prob_dict, count_dict, N).
    """
    counts = Counter(w for s in train_sents for w in s)
    N      = sum(counts.values())
    prob   = {w: c / N for w, c in counts.items()}
    return prob, counts, N


def perplexity_unigram(prob, test_sents):
    """
    PP = exp( -1/N_test * sum log P(w) )
    Skips <s>; maps OOV to P(<UNK>).
    """
    unk_p   = prob.get('<UNK>', 1e-10)
    log_sum = 0.0
    N       = 0
    for sent in test_sents:
        for w in sent:
            if w == '<s>':
                continue
            log_sum += math.log(prob.get(w, unk_p))
            N       += 1
    return math.exp(-log_sum / N) if N else float('inf')


# ─────────────────────────────────────────────────────────────────────────────
# Q6/Q7 — MLE Bigram + Laplace Bigram
# ─────────────────────────────────────────────────────────────────────────────

def build_bigram_counts(train_sents):
    """Return (bigram_counts Counter, unigram_counts Counter)."""
    uni = Counter(w for s in train_sents for w in s)
    bi  = Counter()
    for s in train_sents:
        for i in range(len(s) - 1):
            bi[(s[i], s[i+1])] += 1
    return bi, uni


def bigram_prob_mle(w1, w2, bi, uni):
    """P_MLE(w2|w1) = c(w1,w2)/c(w1).  Returns 0 if unseen."""
    d = uni.get(w1, 0)
    return bi.get((w1, w2), 0) / d if d else 0.0


def bigram_prob_laplace(w1, w2, bi, uni, V):
    """
    P_Laplace(w2|w1) = (c(w1,w2) + 1) / (c(w1) + V)
    Never returns zero.
    """
    return (bi.get((w1, w2), 0) + 1) / (uni.get(w1, 0) + V)


def perplexity_bigram_laplace(bi, uni, V, test_sents):
    """Perplexity of Laplace-smoothed bigram on test set."""
    log_sum = 0.0
    N       = 0
    for sent in test_sents:
        for i in range(1, len(sent)):
            w1, w2 = sent[i-1], sent[i]
            if w2 == '<s>':
                continue
            log_sum += math.log(bigram_prob_laplace(w1, w2, bi, uni, V))
            N       += 1
    return math.exp(-log_sum / N) if N else float('inf')


# ─────────────────────────────────────────────────────────────────────────────
# Q9 — Ancestral sampling from Bigram
# ─────────────────────────────────────────────────────────────────────────────

def generate_sentences(bi, uni, vocab, V, n: int = 5,
                        max_len: int = 30, seed: int = 42):
    """
    Ancestral sampling algorithm:
      1. Start from <s>
      2. Sample next word from P_Laplace(w | prev)
      3. Stop at </s> or max_len tokens
    """
    np.random.seed(seed)
    vocab_list = sorted(vocab - {'<s>'})

    sentences = []
    for _ in range(n):
        tokens = ['<s>']
        for _ in range(max_len):
            prev  = tokens[-1]
            probs = np.array([bigram_prob_laplace(prev, w, bi, uni, V)
                              for w in vocab_list], dtype=float)
            probs /= probs.sum()          # normalise (rounding correction)
            nxt   = np.random.choice(vocab_list, p=probs)
            tokens.append(nxt)
            if nxt == '</s>':
                break
        inner = [t for t in tokens if t not in ('<s>', '</s>')]
        sentences.append(' '.join(inner) if inner else '(empty)')
    return sentences


# ─────────────────────────────────────────────────────────────────────────────
# Q10 — Laplace Trigram
# ─────────────────────────────────────────────────────────────────────────────

def build_trigram_counts(train_sents):
    """Return Counter of (w1, w2, w3) trigrams."""
    tri = Counter()
    for s in train_sents:
        for i in range(len(s) - 2):
            tri[(s[i], s[i+1], s[i+2])] += 1
    return tri


def trigram_prob_laplace(w1, w2, w3, tri, bi, V):
    """
    P_Laplace(w3|w1,w2) = (c(w1,w2,w3) + 1) / (c(w1,w2) + V)
    """
    return (tri.get((w1, w2, w3), 0) + 1) / (bi.get((w1, w2), 0) + V)


def perplexity_trigram_laplace(tri, bi, V, test_sents):
    """Perplexity of Laplace-smoothed trigram on test set."""
    log_sum = 0.0
    N       = 0
    for sent in test_sents:
        if len(sent) < 3:
            continue
        for i in range(2, len(sent)):
            w1, w2, w3 = sent[i-2], sent[i-1], sent[i]
            if w3 == '<s>':
                continue
            log_sum += math.log(trigram_prob_laplace(w1, w2, w3, tri, bi, V))
            N       += 1
    return math.exp(-log_sum / N) if N else float('inf')


# ─────────────────────────────────────────────────────────────────────────────
# Perplexity bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_perplexity(pp_uni, pp_bi, pp_tri):
    """Bar chart comparing perplexity of three models (log scale)."""
    models = ['Unigram\n(MLE)', 'Bigram\n(Laplace)', 'Trigram\n(Laplace)']
    vals   = [pp_uni, pp_bi, pp_tri]
    colors = ['#E07070', '#70A0E0', '#70C070']

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, vals, color=colors, edgecolor='black', width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.03,
                f'{v:,.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_yscale('log')
    ax.set_ylabel('Perplexity (log scale, lower = better)', fontsize=12)
    ax.set_title('Q8/Q10 — Language Model Perplexity on Test Set',
                 fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = fig_path('perplexity_bar.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Perplexity bar chart saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Part-2 runner
# ─────────────────────────────────────────────────────────────────────────────

def run_language_model(sentences):
    """
    Execute Q6–Q10 and return results dict.
    `sentences` comes from run_corpus_analysis().
    """
    print("\n  [Part 2] Preparing data …")
    train_raw, test_raw = split_sentences(sentences)
    train_bd = add_sentence_boundaries(train_raw)
    test_bd  = add_sentence_boundaries(test_raw)

    vocab = build_vocab(train_bd)
    V     = len(vocab)
    print(f"  Vocabulary size V = {V:,}")

    train = replace_unk(train_bd, vocab)
    test  = replace_unk(test_bd,  vocab)

    # ── Q6 — Unigram MLE ────────────────────────────────────────────────────
    print("\n  [Q6] Unigram MLE …")
    uni_prob, uni_cnt, N_train = build_unigram_mle(train)
    bi_cnt, uni_cnt_bg = build_bigram_counts(train)
    n_bigrams = len(bi_cnt)

    top5_uni = sorted(uni_prob.items(), key=lambda x: -x[1])[:5]
    print("  Top-5 unigram probabilities:")
    for w, p in top5_uni:
        print(f"    P({w}) = {p:.6f}")

    top5_bi = sorted(bi_cnt.items(), key=lambda x: -x[1])[:5]
    print(f"  Distinct bigrams: {n_bigrams:,}")
    print("  Top-5 bigram counts & MLE probabilities:")
    for (w1, w2), c in top5_bi:
        p = bigram_prob_mle(w1, w2, bi_cnt, uni_cnt_bg)
        print(f"    P({w2}|{w1}) = {c}/{uni_cnt_bg[w1]} = {p:.5f}")

    # ── Q8 — Perplexity ─────────────────────────────────────────────────────
    print("\n  [Q8] Computing perplexities …")
    pp_uni = perplexity_unigram(uni_prob, test)
    pp_bi  = perplexity_bigram_laplace(bi_cnt, uni_cnt_bg, V, test)
    print(f"    Unigram (MLE)          : {pp_uni:>12,.2f}")
    print(f"    Bigram  (Laplace)      : {pp_bi:>12,.2f}")

    # ── Q9 — Sentence generation ────────────────────────────────────────────
    print("\n  [Q9] Generating 5 sentences (bigram ancestral sampling) …")
    gen_sents = generate_sentences(bi_cnt, uni_cnt_bg, vocab, V, n=5, seed=42)
    for i, s in enumerate(gen_sents, 1):
        print(f"    [{i}] {s}")

    # ── Q10 — Trigram ───────────────────────────────────────────────────────
    print("\n  [Q10] Building trigram model …")
    tri_cnt   = build_trigram_counts(train)
    n_trigrams = len(tri_cnt)
    pp_tri    = perplexity_trigram_laplace(tri_cnt, bi_cnt, V, test)
    print(f"    Trigram (Laplace)      : {pp_tri:>12,.2f}")
    print(f"    Distinct trigrams      : {n_trigrams:,}")

    # Print + save perplexity table
    pp_rows = [
        ('Unigram',  'MLE',              f'{pp_uni:,.2f}'),
        ('Bigram',   'Add-1 (Laplace)',   f'{pp_bi:,.2f}'),
        ('Trigram',  'Add-1 (Laplace)',   f'{pp_tri:,.2f}'),
    ]
    print(f"\n  ┌──────────────────────────────────────────────┐")
    print(f"  │         PERPLEXITY TABLE (test set)          │")
    print(f"  ├──────────────────────────────────────────────┤")
    for model, smooth, pp in pp_rows:
        print(f"  │  {model:<8}  {smooth:<18}  {pp:>10}  │")
    print(f"  └──────────────────────────────────────────────┘")
    save_csv(pp_rows, ['Model', 'Smoothing', 'Perplexity'], 'q8_q10_perplexity.csv')

    plot_perplexity(pp_uni, pp_bi, pp_tri)

    results = {
        'n_train_sents':    len(train_raw),
        'n_test_sents':     len(test_raw),
        'vocab_size':       V,
        'n_unigrams':       len(uni_prob),
        'n_bigrams':        n_bigrams,
        'n_trigrams':       n_trigrams,
        'perplexity': {
            'unigram': pp_uni,
            'bigram':  pp_bi,
            'trigram': pp_tri,
        },
        'generated_sentences': gen_sents,
        'top5_unigram': [(w, float(p)) for w, p in top5_uni],
    }
    print("\n  [Part 2] Done.")
    return results
