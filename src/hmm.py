"""
src/hmm.py — Part 3: HMM POS Tagger (Q11–Q14)

Q11 : Train HMM — transition A + emission B via MLE + Add-1 smoothing
Q12 : Viterbi decoding (in src/viterbi.py — called here)
Q13 : Evaluate accuracy: overall, seen-word, OOV
Q14 : 10 mis-tagged token analysis
"""

import os
import math
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

from src.viterbi import viterbi
from src.utils   import fig_path, save_csv


# ─────────────────────────────────────────────────────────────────────────────
# Corpus loading
# ─────────────────────────────────────────────────────────────────────────────

def load_tagged_corpus():
    """
    Load Brown Corpus with Universal tagset (12 coarse tags):
      ADJ, ADP, ADV, CONJ, DET, NOUN, NUM, PRON, PRT, PUNCT, VERB, X
    Returns:
        sents    : list of sentences, each a list of (word, tag) tuples
        all_tags : sorted list of unique tags
    """
    from nltk.corpus import brown
    print("  [Part 3] Loading Brown Corpus (universal tagset) …")
    raw   = list(brown.tagged_sents(tagset='universal'))
    sents = [[(w.lower(), t) for w, t in s] for s in raw]
    all_tags = sorted({t for s in sents for _, t in s})
    n_tok    = sum(len(s) for s in sents)
    print(f"  {len(sents):,} sentences | {n_tok:,} tokens | {len(all_tags)} tags")
    return sents, all_tags


def split_tagged(sents, train_ratio: float = 0.8, seed: int = 42):
    """80/20 split preserving sentence boundaries."""
    rng  = random.Random(seed)
    idxs = list(range(len(sents)))
    rng.shuffle(idxs)
    cut   = int(len(idxs) * train_ratio)
    train = [sents[i] for i in sorted(idxs[:cut])]
    test  = [sents[i] for i in sorted(idxs[cut:])]
    print(f"  Train: {len(train):,} sents | Test: {len(test):,} sents")
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# Q11 — Train HMM: transition A + emission B
# ─────────────────────────────────────────────────────────────────────────────

def train_hmm(train_sents, all_tags, all_words):
    """
    Estimate:
      A[i,j] = P(tag_j | tag_i) = (count(tag_i → tag_j) + 1) / (count(tag_i) + |T|)
      B[t,w] = P(word_w | tag_t) = (count(tag_t, word_w) + 1) / (count(tag_t) + |V|)
    Both use Add-1 (Laplace) smoothing.
    Sentence boundaries modelled via virtual tags <s> and </s>.

    Returns:
        log_A, log_init, log_end, log_B  (numpy arrays, all log-space)
        plus raw count dicts for Q11 reporting
    """
    T = len(all_tags)
    V = len(all_words)
    tag_idx  = {t: i for i, t in enumerate(all_tags)}
    word_idx = {w: i for i, w in enumerate(all_words)}

    # ── Count transitions and emissions ──────────────────────────────────────
    trans_counts = defaultdict(Counter)   # trans_counts[t1][t2]
    emit_counts  = defaultdict(Counter)   # emit_counts[tag][word]
    tag_totals   = Counter()              # total tokens per tag

    for sent in train_sents:
        prev = '<s>'
        for word, tag in sent:
            trans_counts[prev][tag] += 1
            emit_counts[tag][word]  += 1
            tag_totals[tag]         += 1
            prev = tag
        trans_counts[prev]['</s>'] += 1   # end-of-sentence arc

    # ── Build extended tag set for transition matrix ──────────────────────────
    ext_tags = ['<s>'] + all_tags + ['</s>']
    ET       = len(ext_tags)
    et_idx   = {t: i for i, t in enumerate(ext_tags)}

    log_A_full = np.zeros((ET, ET))
    for i, t1 in enumerate(ext_tags):
        denom = sum(trans_counts[t1].values()) + ET
        for j, t2 in enumerate(ext_tags):
            num = trans_counts[t1].get(t2, 0) + 1
            log_A_full[i, j] = math.log(num / denom)

    # ── Emission matrix ───────────────────────────────────────────────────────
    log_B = np.zeros((T, V))
    for i, tag in enumerate(all_tags):
        denom = tag_totals[tag] + V
        for j, word in enumerate(all_words):
            num = emit_counts[tag].get(word, 0) + 1
            log_B[i, j] = math.log(num / denom)

    # ── Convenience slices ────────────────────────────────────────────────────
    s_idx    = et_idx['<s>']
    end_idx  = et_idx['</s>']
    log_init = log_A_full[s_idx,  1:-1]   # (T,) P(first_tag | <s>)
    log_end  = log_A_full[1:-1, end_idx]  # (T,) P(</s> | last_tag)
    log_A    = log_A_full[1:-1, 1:-1]     # (T,T) inner transitions

    return (log_A, log_init, log_end, log_B,
            trans_counts, emit_counts, tag_totals,
            tag_idx, word_idx, T, V)


def report_q11(trans_counts, emit_counts, tag_totals, T, V, all_tags):
    """Print and save top-5 transitions from NOUN and top-5 emissions from VERB."""

    # Top-5 NOUN transitions
    noun_trans = sorted(trans_counts['NOUN'].items(), key=lambda x: -x[1])[:5]
    rows_trans = []
    print("\n  Q11 — Top-5 transitions FROM NOUN:")
    for t2, c in noun_trans:
        denom = sum(trans_counts['NOUN'].values()) + (T + 2)
        p = (c + 1) / denom
        print(f"    NOUN → {t2:<10}  count={c:>5,}  P={p:.5f}")
        rows_trans.append(('NOUN', t2, c, round(p, 6)))
    save_csv(rows_trans,
             ['From_Tag', 'To_Tag', 'Count', 'Prob_Laplace'],
             'q11_noun_transitions.csv')

    # Top-5 VERB emissions
    verb_emit = sorted(emit_counts['VERB'].items(), key=lambda x: -x[1])[:5]
    rows_emit = []
    print("\n  Q11 — Top-5 emissions FROM VERB:")
    for w, c in verb_emit:
        denom = tag_totals['VERB'] + V
        p = (c + 1) / denom
        print(f"    VERB → {w:<15}  count={c:>5,}  P={p:.7f}")
        rows_emit.append(('VERB', w, c, round(p, 7)))
    save_csv(rows_emit,
             ['Tag', 'Word', 'Count', 'Prob_Laplace'],
             'q11_verb_emissions.csv')

    return noun_trans, verb_emit


# ─────────────────────────────────────────────────────────────────────────────
# Q13 — Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(test_sents, log_A, log_init, log_end, log_B,
             all_tags, word_idx, T, train_vocab, max_sents: int = 1500):
    """
    Run Viterbi on test_sents[:max_sents] and compute:
      - overall token accuracy
      - accuracy on seen words (in train vocabulary)
      - accuracy on OOV words

    Also collect up to 500 mis-tagged examples for Q14.
    """
    total = correct = 0
    seen_tot = seen_cor = 0
    oov_tot  = oov_cor  = 0
    errors   = []

    eval_sents = test_sents[:max_sents]
    n_eval     = len(eval_sents)

    for idx, sent in enumerate(eval_sents):
        if idx % 300 == 0:
            print(f"    Evaluating {idx}/{n_eval} …", end='\r')

        words     = [w for w, _ in sent]
        gold_tags = [t for _, t in sent]
        pred_idxs = viterbi(words, log_A, log_init, log_end, log_B, word_idx, T)
        pred_tags = [all_tags[i] for i in pred_idxs]

        for w, g, p in zip(words, gold_tags, pred_tags):
            total   += 1
            correct += (g == p)
            in_vocab = (w in train_vocab)
            if in_vocab:
                seen_tot += 1
                seen_cor += (g == p)
            else:
                oov_tot  += 1
                oov_cor  += (g == p)
            if g != p and len(errors) < 500:
                errors.append((w, g, p))

    print()
    div = lambda a, b: a / b if b else 0.0
    return (div(correct, total),
            div(seen_cor, seen_tot),
            div(oov_cor,  oov_tot),
            total, seen_tot, oov_tot, errors)


def plot_accuracy_bars(acc_overall, acc_seen, acc_oov):
    """Save accuracy bar chart."""
    labels = ['Overall', 'Seen Words', 'OOV Words']
    vals   = [v * 100 for v in (acc_overall, acc_seen, acc_oov)]
    colors = ['#4C72B0', '#55A868', '#C44E52']

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, vals, color=colors, edgecolor='black', width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{v:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 108)
    ax.set_ylabel('Token-level Accuracy (%)', fontsize=12)
    ax.set_title('Q13 — HMM Viterbi POS Tagger Accuracy',
                 fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = fig_path('hmm_accuracy.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Accuracy chart saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Q14 — 10 mis-tagged token analysis
# ─────────────────────────────────────────────────────────────────────────────

# Reason map for common (gold, predicted) confusion pairs
_REASONS = {
    ('NOUN', 'VERB'): "Lexical ambiguity — word is both noun and verb (e.g., 'run', 'back')",
    ('VERB', 'NOUN'): "Lexical ambiguity — verb form used as noun; low verb emission",
    ('ADJ',  'NOUN'): "Attributive adjective context; NOUN dominates transition",
    ('NOUN', 'ADJ'):  "Noun with adjective-like suffix; sparse context",
    ('ADV',  'ADJ'):  "Flat morphology — adverb and adjective share surface form",
    ('ADJ',  'ADV'):  "Predicative adjective misread as adverb",
    ('DET',  'PRON'): "Closed-class confusion — sparse transition probability",
    ('PRON', 'DET'):  "Pronoun used as determiner in context",
    ('VERB', 'ADJ'):  "Past participle (-ed) used adjectivally",
    ('ADJ',  'VERB'): "Participial adjective mis-labelled VERB",
    ('ADP',  'PRT'):  "Preposition vs. particle distinction (e.g., 'up', 'out')",
    ('PRT',  'ADP'):  "Particle mis-classified as preposition",
    ('NUM',  'NOUN'): "Number-word used as noun; sparse NUM emission count",
    ('NOUN', 'NUM'):  "Numerical noun; model conflates with NUM tag",
}
_OOV_REASON  = "OOV word — uniform emission → path determined by transitions only"
_DEFAULT_RSN = "Sparse count — low emission or transition count"


def analyse_errors(errors, train_vocab):
    """
    Select 10 representative mis-tagged tokens:
    - Up to 3 OOV examples
    - Remaining: diverse (gold, pred) pairs from seen words
    Returns list of (word, gold, pred, reason).
    """
    oov_errs  = [(w, g, p) for w, g, p in errors if w not in train_vocab]
    seen_errs = [(w, g, p) for w, g, p in errors if w in train_vocab]

    selected   = list(oov_errs[:3])
    seen_pairs = set()
    for item in seen_errs:
        w, g, p = item
        if (g, p) not in seen_pairs:
            selected.append(item)
            seen_pairs.add((g, p))
        if len(selected) >= 10:
            break
    # Pad if still short
    for item in seen_errs:
        if len(selected) >= 10:
            break
        if item not in selected:
            selected.append(item)

    analysis = []
    for w, g, p in selected[:10]:
        if w not in train_vocab:
            reason = _OOV_REASON
        else:
            reason = _REASONS.get((g, p), _DEFAULT_RSN)
        analysis.append((w, g, p, reason))
    return analysis


# ─────────────────────────────────────────────────────────────────────────────
# Main Part-3 runner
# ─────────────────────────────────────────────────────────────────────────────

def run_hmm_tagger():
    """Execute Q11–Q14 and return results dict."""

    tagged_sents, all_tags = load_tagged_corpus()
    train_sents, test_sents = split_tagged(tagged_sents)

    # Only words seen in training form the emission vocabulary
    all_words = sorted({w for s in train_sents for w, _ in s})

    # Q11 — Train
    print("\n  [Q11] Training HMM (MLE + Add-1 smoothing) …")
    (log_A, log_init, log_end, log_B,
     trans_counts, emit_counts, tag_totals,
     tag_idx, word_idx, T, V) = train_hmm(train_sents, all_tags, all_words)

    noun_trans, verb_emit = report_q11(
        trans_counts, emit_counts, tag_totals, T, V, all_tags)

    # Q12 — Viterbi (runs inside evaluate)
    # Q13 — Evaluate
    train_vocab = {w for s in train_sents for w, _ in s}
    print(f"\n  [Q12/Q13] Running Viterbi on first 1,500 test sentences …")
    (acc_overall, acc_seen, acc_oov,
     total, seen_tot, oov_tot, errors) = evaluate(
        test_sents, log_A, log_init, log_end, log_B,
        all_tags, word_idx, T, train_vocab, max_sents=1500)

    print(f"\n  Q13 — Token-level Accuracy:")
    acc_rows = [
        ('Overall',     total,    round(acc_overall * 100, 2)),
        ('Seen Words',  seen_tot, round(acc_seen    * 100, 2)),
        ('OOV Words',   oov_tot,  round(acc_oov     * 100, 2)),
    ]
    print(f"  ┌─────────────────────────────────────────────────┐")
    for cat, tok, pct in acc_rows:
        print(f"  │  {cat:<12}  {tok:>8,} tokens  {pct:>7.2f}%  │")
    print(f"  └─────────────────────────────────────────────────┘")
    save_csv(acc_rows, ['Category', 'Tokens', 'Accuracy_Pct'], 'q13_accuracy.csv')
    plot_accuracy_bars(acc_overall, acc_seen, acc_oov)

    # Q14 — Error analysis
    analysis = analyse_errors(errors, train_vocab)
    if not analysis:
        analysis = [('(none)', 'N/A', 'N/A', 'No errors found')]

    print(f"\n  Q14 — 10 Mis-tagged Tokens:")
    print(f"  {'#':>2}  {'Token':<20}  {'Gold':<6}  {'Pred':<6}  Reason")
    print("  " + "─" * 80)
    for i, (w, g, p, r) in enumerate(analysis, 1):
        oov = " [OOV]" if w not in train_vocab else ""
        print(f"  {i:>2}  {w+oov:<20}  {g:<6}  {p:<6}  {r}")
    save_csv([(i+1, w, g, p, r) for i, (w, g, p, r) in enumerate(analysis)],
             ['#', 'Token', 'Gold_Tag', 'Pred_Tag', 'Reason'],
             'q14_error_analysis.csv')

    # Top confusion pairs
    pair_ctr = Counter((g, p) for _, g, p in errors)
    top5_conf = pair_ctr.most_common(5)
    print(f"\n  Top-5 confusion pairs:")
    conf_rows = []
    for (g, p), c in top5_conf:
        print(f"    {g} → {p}  ({c:,} tokens)")
        conf_rows.append((g, p, c))
    save_csv(conf_rows, ['Gold_Tag', 'Pred_Tag', 'Count'], 'q14_confusion_pairs.csv')

    results = {
        'n_train_sents': len(train_sents),
        'n_test_sents':  len(test_sents),
        'n_tags':        T,
        'tags':          all_tags,
        'vocab_size':    V,
        'acc_overall':   acc_overall,
        'acc_seen':      acc_seen,
        'acc_oov':       acc_oov,
        'total_tokens':  total,
        'seen_tokens':   seen_tot,
        'oov_tokens':    oov_tot,
        'noun_transitions': [(t2, int(c)) for t2, c in noun_trans],
        'verb_emissions':   [(w,  int(c)) for w,  c in verb_emit],
        'error_analysis':   analysis,
        'top5_confusion':   [((g, p), int(c)) for (g, p), c in top5_conf],
    }
    print("\n  [Part 3] Done.")
    return results
