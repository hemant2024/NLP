"""
src/viterbi.py — Q12: Viterbi Algorithm FROM SCRATCH

Implements the Viterbi dynamic-programming algorithm for HMM decoding.
NO external NLP library is used for the algorithm itself.

Algorithm Overview
──────────────────
Given:
  log_A     (T×T) : log transition probabilities, log_A[i,j] = log P(tag_j | tag_i)
  log_init  (T,)  : log P(first_tag | <s>)
  log_end   (T,)  : log P(</s> | last_tag)
  log_B     (T×V) : log emission probabilities, log_B[t,w] = log P(word_w | tag_t)
  word_idx  dict  : word → column index in log_B
  T         int   : number of tags

The algorithm maintains:
  score[j, t]   = log-probability of the BEST path up to position t ending in tag j
  backptr[j, t] = tag at position t-1 that led to the best score at (j, t)

Three phases:
  1. Initialisation (t=0)
  2. Recursion      (t=1…N-1)  — vectorised with numpy broadcasting
  3. Termination + Backtracking
"""

import math
import numpy as np


def _emission_column(word: str, log_B: np.ndarray, word_idx: dict, T: int) -> np.ndarray:
    """
    Return log-emission vector of shape (T,) for one word.
    OOV words → uniform log-probability (no tag information).
    """
    idx = word_idx.get(word)
    if idx is not None:
        return log_B[:, idx]                         # seen word: exact column
    return np.full(T, -math.log(max(len(word_idx), 1)))  # OOV: uniform


def viterbi(sentence: list,
            log_A:    np.ndarray,
            log_init: np.ndarray,
            log_end:  np.ndarray,
            log_B:    np.ndarray,
            word_idx: dict,
            T:        int) -> list:
    """
    Viterbi decoder using log-probabilities throughout (avoids underflow).

    Args:
        sentence  : list of word strings, length N
        log_A     : (T, T) ndarray — log transition matrix
        log_init  : (T,)   ndarray — log initial probabilities from <s>
        log_end   : (T,)   ndarray — log final probabilities to </s>
        log_B     : (T, V) ndarray — log emission matrix
        word_idx  : dict mapping word → int (column in log_B)
        T         : int — number of POS tags

    Returns:
        List of tag indices (ints), length N.
    """
    N = len(sentence)
    if N == 0:
        return []

    # ── Allocate DP matrices ──────────────────────────────────────────────────
    score   = np.full((T, N), -np.inf)   # score[j, t] = best log-prob to (j, t)
    backptr = np.zeros((T, N), dtype=np.int32)  # backptr[j, t] = argmax predecessor

    # ── Phase 1: Initialisation (t = 0) ──────────────────────────────────────
    # score[j, 0] = log P(tag_j | <s>) + log P(word_0 | tag_j)
    emit0       = _emission_column(sentence[0], log_B, word_idx, T)
    score[:, 0] = log_init + emit0

    # ── Phase 2: Recursion (t = 1 … N-1) ─────────────────────────────────────
    for t in range(1, N):
        emit = _emission_column(sentence[t], log_B, word_idx, T)  # (T,)

        # combined[i, j] = score[i, t-1] + log P(tag_j | tag_i)
        # Broadcast: score[:, t-1] reshaped (T, 1) + log_A shaped (T, T)
        combined = score[:, t-1, np.newaxis] + log_A  # → (T, T)

        # For each tag j: pick best predecessor i
        backptr[:, t] = np.argmax(combined, axis=0)          # (T,)
        score[:, t]   = np.max(combined,   axis=0) + emit    # (T,)

    # ── Phase 3: Termination ─────────────────────────────────────────────────
    # Add log P(</s> | last tag) and pick the best final state
    final_scores = score[:, N-1] + log_end                  # (T,)
    best_last    = int(np.argmax(final_scores))

    # ── Phase 4: Backtracking ─────────────────────────────────────────────────
    # Follow backptr from position N-1 back to 0
    path = [best_last]
    for t in range(N - 1, 0, -1):
        path.append(int(backptr[path[-1], t]))
    path.reverse()

    return path
