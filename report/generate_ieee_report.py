"""
report/generate_ieee_report.py
Generates report_ieee.pdf — an IEEE conference-style, two-column PDF report
from the results dicts produced by the three pipeline modules.

Uses fpdf2's text_columns() for automatic two-column / multi-page flow, and
renders every data table as a small matplotlib image (for clean grid
alignment) that is embedded inline in the column flow alongside the plots.
"""

import os

from src.utils import FIGURES_DIR, REPORT_DIR, fig_path


AUTHOR_NAME  = "Hemant Pandey"
AUTHOR_DEPT  = "Department of Computer Science and Engineering"
AUTHOR_ORG   = "Indian Institute of Technology Jodhpur, India"
AUTHOR_EMAIL = "pandey1.hemant@gmail.com"

_REFERENCES = [
    "W. N. Francis and H. Kucera, Brown Corpus Manual, Department of "
    "Linguistics, Brown University, Providence, RI, 1979.",
    "S. Bird, E. Loper, and E. Klein, Natural Language Processing with "
    "Python. Sebastopol, CA: O'Reilly Media, 2009.",
    "S. Petrov, D. Das, and R. McDonald, \"A universal part-of-speech "
    "tagset,\" in Proc. LREC, 2012.",
    "D. Jurafsky and J. H. Martin, Speech and Language Processing, 3rd ed. "
    "draft, Stanford Univ., 2023. [Online]. Available: "
    "https://web.stanford.edu/~jurafsky/slp3/",
    "L. R. Rabiner, \"A tutorial on hidden Markov models and selected "
    "applications in speech recognition,\" Proc. IEEE, vol. 77, no. 2, "
    "pp. 257-286, Feb. 1989.",
    "C. R. Harris et al., \"Array programming with NumPy,\" Nature, "
    "vol. 585, pp. 357-362, 2020.",
]

_IEEE_TABLES_DIR = os.path.join(FIGURES_DIR, 'ieee_tables')


def _ensure_dirs():
    os.makedirs(_IEEE_TABLES_DIR, exist_ok=True)


def _table_image(headers, rows, name, fontsize=7.5, header_color='#1F497D'):
    """Render a compact table as a PNG so it sits cleanly in a 2-column PDF."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n_rows = len(rows)
    fig_w = 3.6
    row_h = 0.185
    fig_h = row_h * (n_rows + 1) + 0.12

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis('off')
    tbl = ax.table(cellText=rows, colLabels=headers, cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1, 1.25)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#999999')
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(weight='bold', color='white')
        elif r % 2 == 0:
            cell.set_facecolor('#EBF2FA')
        else:
            cell.set_facecolor('white')
    plt.tight_layout(pad=0.15)
    path = os.path.join(_IEEE_TABLES_DIR, name)
    plt.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return path


def _sanitize(text: str) -> str:
    """Replace non-Latin-1 characters with ASCII equivalents for PDF core fonts."""
    replacements = {
        '—': ' - ', '–': '-', '’': "'", '‘': "'", '“': '"', '”': '"',
        '≥': '>=', '≤': '<=', '≈': '~', '∞': 'inf', '→': '->', '←': '<-',
        '−': '-',
        'α': 'alpha', 'β': 'beta', '∝': 'prop to', '≠': '!=',
        '²': '^2', '³': '^3', '¹': '^1', '₁': '_1', '₀': '_0', '₂': '_2',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode('latin-1', errors='replace').decode('latin-1')


def _img_wh(path, target_w):
    """Compute (width, height) for a target width, preserving aspect ratio."""
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        nw, nh = im.size
    return target_w, target_w * nh / nw


def generate_ieee_pdf(r1: dict, r2: dict, r3: dict, out_path: str):
    from fpdf import FPDF

    _ensure_dirs()

    PAGE_W, MARGIN, GUTTER = 215.9, 15, 6   # US Letter, mm
    COL_W = (PAGE_W - 2 * MARGIN - GUTTER) / 2

    pdf = FPDF(orientation='P', unit='mm', format='Letter')
    pdf.set_margins(MARGIN, 19, MARGIN)
    pdf.set_auto_page_break(True, margin=20)
    pdf.set_font('Times', size=10)

    def img(cols, name, caption, w_mm=COL_W):
        # NOTE: fpdf2's text_columns() cannot span an image across both
        # columns -- a width wider than the current column overflows into
        # the neighboring column's text. All images are kept to one
        # column's width.
        path = fig_path(name) if not os.path.isabs(name) else name
        w, h = _img_wh(path, w_mm)
        cols.image(path, width=w, height=h)
        cols.ln()
        pdf.set_font('Times', 'I', 8)
        cols.write(text=_sanitize(caption))
        pdf.set_font('Times', size=10)
        cols.ln()

    def table(cols, headers, rows, name, caption, fontsize=7.5):
        path = _table_image(headers, rows, name, fontsize=fontsize)
        img(cols, path, caption)

    def h1(cols, text):
        pdf.set_font('Times', 'B', 12)
        cols.write(text=_sanitize(text))
        cols.ln()
        pdf.set_font('Times', size=10)

    def h2(cols, text):
        pdf.set_font('Times', 'BI', 10.5)
        cols.write(text=_sanitize(text))
        cols.ln()
        pdf.set_font('Times', size=10)

    def para(cols, text):
        cols.write(text=_sanitize(text))
        cols.ln()

    # ── Page 1 header: title + authors (single column, full width) ─────────
    pdf.add_page()
    pdf.set_font('Times', 'B', 17)
    pdf.set_xy(MARGIN, 19)
    pdf.multi_cell(0, 6.5,
        "Corpus Analysis, N-gram Language Modeling, and HMM-Based "
        "Part-of-Speech Tagging on the Brown Corpus",
        align='C')
    pdf.ln(2)

    pdf.set_font('Times', size=11)
    pdf.multi_cell(0, 5.5,
        f"{AUTHOR_NAME}\n{AUTHOR_DEPT}\n{AUTHOR_ORG}\nEmail: {AUTHOR_EMAIL}",
        align='C')
    pdf.ln(3)

    # ── Abstract + Index Terms (single column block) ────────────────────────
    pp = r2['perplexity']
    abstract = (
        f"Abstract—This paper presents an empirical study of the Brown "
        f"Corpus ({r1['n_tokens']:,} tokens, {r1['n_sentences']:,} sentences, "
        f"{r1['n_types']:,} word types) spanning three areas of natural "
        f"language processing. First, corpus-level statistics are analyzed "
        f"through Zipf's Law (log-log rank-frequency slope of "
        f"{r1['zipf_slope']:.3f}, R² = {r1['zipf_r2']:.3f}) and lexical "
        f"diversity via Type-Token Ratio and its moving-average variant "
        f"(MATTR mean = {r1['mattr_mean']:.3f}). Second, unigram, bigram, and "
        f"trigram language models are estimated with maximum-likelihood and "
        f"Add-1 (Laplace) smoothing; on a held-out test set the unsmoothed "
        f"unigram model achieves the lowest perplexity ({pp['unigram']:,.1f}), "
        f"ahead of the Laplace-smoothed bigram ({pp['bigram']:,.1f}) and "
        f"trigram ({pp['trigram']:,.1f}) models, illustrating how additive "
        f"smoothing over-flattens probability mass as context size grows "
        f"relative to vocabulary size. Third, a Hidden Markov Model "
        f"part-of-speech tagger with Add-1-smoothed transition and emission "
        f"probabilities is decoded with a from-scratch, numpy-vectorized "
        f"Viterbi algorithm, reaching {r3['acc_overall']*100:.2f}% overall "
        f"token accuracy ({r3['acc_seen']*100:.2f}% on in-vocabulary words, "
        f"{r3['acc_oov']*100:.2f}% on out-of-vocabulary words). Results are "
        f"discussed with reference to the sparsity-smoothing trade-off and "
        f"the limits of lexical-only tagging for unseen words."
    )
    index_terms = (
        "Index Terms—Zipf's Law, type-token ratio, n-gram language "
        "models, Laplace smoothing, perplexity, hidden Markov model, "
        "Viterbi algorithm, part-of-speech tagging."
    )
    pdf.set_font('Times', size=9)
    pdf.set_x(MARGIN + 6)
    pdf.multi_cell(2 * COL_W + GUTTER - 12, 4.3, _sanitize(abstract), align='J')
    pdf.ln(1)
    pdf.set_x(MARGIN + 6)
    pdf.multi_cell(2 * COL_W + GUTTER - 12, 4.3, _sanitize(index_terms), align='J')
    pdf.ln(3)
    pdf.set_font('Times', size=10)

    # ── Two-column body ──────────────────────────────────────────────────────
    with pdf.text_columns(ncols=2, gutter=GUTTER, text_align='J') as cols:

        # I. INTRODUCTION
        h1(cols, "I. Introduction")
        para(cols,
            "Understanding the statistical structure of natural language "
            "text underlies most tasks in NLP, from language modeling to "
            "sequence labeling. This work uses the Brown Corpus, a "
            "balanced, general-purpose English corpus, as a common test bed "
            "for three classical analyses: (i) corpus-level frequency "
            "statistics and lexical diversity, (ii) n-gram language models "
            "with smoothing, and (iii) a Hidden Markov Model (HMM) "
            "part-of-speech (POS) tagger decoded with the Viterbi "
            "algorithm implemented from first principles. All experiments "
            "use a fixed random seed (42) for reproducibility.")

        # II. METHODOLOGY
        h1(cols, "II. Methodology")

        h2(cols, "A. Corpus and Preprocessing")
        para(cols,
            "All tokens are lowercased; sentence boundaries are preserved "
            "throughout. For the language-model and HMM experiments the "
            f"corpus is split {int(0.8*100)}/{int(0.2*100)} by sentence "
            "(not by token), so no sentence spans the train/test boundary.")

        h2(cols, "B. Zipf's Law and Lexical Diversity")
        para(cols,
            "Word types are ranked by descending frequency and a linear "
            "regression is fit to log10(rank) vs. log10(frequency); Zipf's "
            "Law predicts a slope near −1. Type-Token Ratio (TTR = "
            "|V|/N) is computed at five corpus sizes, and a Moving-Average "
            "TTR (MATTR) with a 1,000-token sliding window (O(N) via a "
            "deque and running counter) is used to obtain a size-invariant "
            "diversity estimate.")

        h2(cols, "C. N-gram Language Models")
        para(cols,
            "Unigram probabilities are estimated by maximum likelihood, "
            "P(w) = count(w)/N. Bigram and trigram probabilities use "
            "Add-1 (Laplace) smoothing, P(w_n|w_{n-1}) = "
            "(c(w_{n-1},w_n)+1) / (c(w_{n-1})+|V|), which guarantees no "
            "zero probabilities at the cost of shifting probability mass "
            "toward unseen events. Model quality is measured by perplexity, "
            "PP = exp(-(1/N) sum log P(w_i)), on the held-out test set, and "
            "five sentences are sampled from the bigram model by ancestral "
            "sampling.")

        h2(cols, "D. HMM POS Tagger and Viterbi Decoding")
        para(cols,
            "The HMM uses the 12-tag Universal tagset. Transition "
            "probabilities A[i,j] = P(tag_j|tag_i) and emission "
            "probabilities B[t,w] = P(w|t) are estimated with MLE and "
            "Add-1 smoothing, with virtual <s>/</s> tags marking sentence "
            "boundaries. Decoding uses the Viterbi dynamic-programming "
            "algorithm, implemented from scratch with numpy broadcasting "
            "(no NLTK/spaCy Viterbi call): the recursion "
            "score[j,t] = max_i(score[i,t-1] + log A[i,j]) + log B[j,w_t] "
            "is vectorized over all tag pairs at each time step, giving "
            "O(T²N) cost per sentence. Out-of-vocabulary (OOV) words "
            "receive a uniform log-emission, so their tag is determined "
            "purely by the transition model.")

        # III. RESULTS
        h1(cols, "III. Results")

        h2(cols, "A. Corpus Statistics and Zipf's Law")
        para(cols,
            f"The corpus contains {r1['n_tokens']:,} tokens across "
            f"{r1['n_sentences']:,} sentences and {r1['n_types']:,} unique "
            "word types. Table I lists the ten most frequent words.")
        top10_rows = [(i+1, w, f'{c:,}', f'{100*c/r1["n_tokens"]:.3f}%')
                      for i, (w, c) in enumerate(r1['top10'])]
        table(cols, ['#', 'Word', 'Freq.', '% Corpus'], top10_rows,
              'ieee_q1_top10.png', "TABLE I. TOP-10 MOST FREQUENT WORDS")

        verdict = "confirms" if abs(r1['zipf_slope'] + 1) < 0.15 else "deviates from"
        para(cols,
            f"Fitting log10(rank) vs. log10(frequency) gives a slope of "
            f"{r1['zipf_slope']:.4f} (R² = {r1['zipf_r2']:.4f}), which "
            f"{verdict} the slope of −1 predicted by Zipf's Law "
            "(Fig. 1); minor deviation at the tail is expected because "
            "many word types share a frequency of exactly one.")
        img(cols, 'zipf_plot.png',
            f"Fig. 1. Zipf plot (slope = {r1['zipf_slope']:.4f}).")

        h2(cols, "B. Frequency Extremes and Part of Speech")
        para(cols,
            "The 20 most and 20 least frequent word types were tagged "
            "with a POS tagger and classified as open- or closed-class "
            "(Tables II-III). High-frequency words are almost entirely "
            "closed-class function words (determiners, prepositions, "
            "conjunctions); low-frequency words (hapax legomena) are "
            "entirely open-class content words.")
        table(cols, ['#', 'Word', 'Freq.', 'POS', 'Category', 'Class'],
              [(r, w, f'{f:,}', t, c, cl) for r, w, f, t, c, cl in r1['top20_rows']],
              'ieee_q3_top20.png', "TABLE II. TOP-20 MOST FREQUENT WORDS", fontsize=6.3)
        table(cols, ['#', 'Word', 'Freq.', 'POS', 'Category', 'Class'],
              [(r, w, f'{f:,}', t, c, cl) for r, w, f, t, c, cl in r1['bottom20_rows']],
              'ieee_q3_bottom20.png', "TABLE III. BOTTOM-20 LEAST FREQUENT WORDS", fontsize=6.3)

        h2(cols, "C. Type-Token Ratio and MATTR")
        ttr_rows = [(f'{s:,}', f'{int(t*s):,}', f'{t:.5f}')
                    for s, t in zip(r1['ttr_sizes'], r1['ttr_values'])]
        table(cols, ['Corpus Size', 'Types', 'TTR'], ttr_rows,
              'ieee_q4_ttr.png', "TABLE IV. TYPE-TOKEN RATIO BY CORPUS SIZE")
        para(cols,
            "TTR decreases monotonically with corpus size because rare "
            "types accumulate sub-linearly (Heaps' Law), so raw TTR is not "
            "comparable across corpora of different sizes (Fig. 2). The "
            f"window-normalized MATTR stabilizes around "
            f"{r1['mattr_mean']:.4f} (Fig. 3), giving a size-invariant "
            "diversity measure.")
        img(cols, 'ttr_plot.png', "Fig. 2. TTR vs. corpus size.")
        img(cols, 'mattr_ttr_combined.png',
            "Fig. 3. Raw chunk TTR vs. MATTR (window = 1,000 tokens).")

        h2(cols, "D. Language Model Perplexity")
        pp_rows = [
            ('Unigram', 'MLE', f"{pp['unigram']:,.1f}"),
            ('Bigram', 'Add-1', f"{pp['bigram']:,.1f}"),
            ('Trigram', 'Add-1', f"{pp['trigram']:,.1f}"),
        ]
        table(cols, ['Model', 'Smoothing', 'Perplexity'], pp_rows,
              'ieee_q8_perplexity.png', "TABLE V. TEST-SET PERPLEXITY")
        para(cols,
            f"With vocabulary size V = {r2['vocab_size']:,}, perplexity "
            f"rises with n-gram order (Unigram {pp['unigram']:,.0f} < "
            f"Bigram {pp['bigram']:,.0f} < Trigram {pp['trigram']:,.0f}, "
            "Fig. 4) because the Add-1 correction adds a fixed +V mass to "
            "every context; higher-order contexts are observed far fewer "
            "times in training, so the smoothing term dominates and "
            "over-flattens the estimate. This is an expected weakness of "
            "Laplace smoothing at this vocabulary size rather than an "
            "implementation defect — Kneser-Ney or back-off smoothing "
            "would be required for higher-order models to improve on the "
            "unigram baseline.")
        img(cols, 'perplexity_bar.png',
            "Fig. 4. Perplexity by model (log scale).")
        para(cols,
            "Sentences sampled from the bigram model by ancestral "
            "sampling reproduce locally plausible bigrams but lack "
            "long-range coherence, since the model conditions on only one "
            "preceding word:")
        pdf.set_font('Times', 'I', 9)
        for i, s in enumerate(r2['generated_sentences'], 1):
            cols.write(text=_sanitize(f"  [{i}] {s}"))
            cols.ln()
        pdf.set_font('Times', size=10)

        h2(cols, "E. HMM Transition and Emission Probabilities")
        noun_rows = [(t2, f'{c:,}') for t2, c in r3['noun_transitions']]
        table(cols, ['To Tag', 'Count'], noun_rows,
              'ieee_q11_noun.png', "TABLE VI. TOP-5 TRANSITIONS FROM NOUN")
        verb_rows = [(w, f'{c:,}') for w, c in r3['verb_emissions']]
        table(cols, ['Word', 'Count'], verb_rows,
              'ieee_q11_verb.png', "TABLE VII. TOP-5 EMISSIONS FROM VERB")

        h2(cols, "F. Tagging Accuracy")
        acc_rows = [
            ('Overall', f"{r3['total_tokens']:,}", f"{r3['acc_overall']*100:.2f}%"),
            ('Seen', f"{r3['seen_tokens']:,}", f"{r3['acc_seen']*100:.2f}%"),
            ('OOV', f"{r3['oov_tokens']:,}", f"{r3['acc_oov']*100:.2f}%"),
        ]
        table(cols, ['Category', 'Tokens', 'Accuracy'], acc_rows,
              'ieee_q13_accuracy.png', "TABLE VIII. VITERBI TAGGING ACCURACY")
        para(cols,
            "OOV accuracy is markedly lower because unknown words receive "
            "a uniform emission distribution (Fig. 5); the Viterbi path "
            "for such tokens is governed purely by transition "
            "probabilities, which tends to default to the most common tag "
            "in context (frequently NOUN).")
        img(cols, 'hmm_accuracy.png',
            "Fig. 5. Accuracy by word category.")

        h2(cols, "G. Error Analysis")
        err_rows = [(i+1, w, g, p) for i, (w, g, p, _) in enumerate(r3['error_analysis'])]
        table(cols, ['#', 'Token', 'Gold', 'Pred'], err_rows,
              'ieee_q14_errors.png', "TABLE IX. SAMPLE MIS-TAGGED TOKENS", fontsize=7)
        if r3.get('top5_confusion'):
            conf_rows = [(f"{g}→{p}", str(c)) for (g, p), c in r3['top5_confusion']]
            table(cols, ['Confusion', 'Count'], conf_rows,
                  'ieee_q14_confusion.png', "TABLE X. TOP CONFUSION PAIRS")
        para(cols,
            "The dominant error types are lexical ambiguity between NOUN "
            "and VERB readings of the same surface form (e.g., words that "
            "function as both) and OOV words defaulting to the "
            "transition-preferred tag. Suffix-based emission features, "
            "morphological analysis, or a neural sequence tagger would be "
            "natural extensions to close this gap.")

        # IV. DISCUSSION
        h1(cols, "IV. Discussion")
        para(cols,
            "Two recurring themes connect the three parts of this study. "
            "First, sparsity dominates behaviour once the event space "
            "grows large relative to the training sample: raw TTR falls "
            "because rare types accumulate sub-linearly, and Laplace "
            "perplexity rises with n-gram order for the same underlying "
            "reason — a fixed additive correction becomes "
            "proportionally larger as individual contexts are observed "
            "less often. Second, purely lexical/statistical models degrade "
            "gracefully but noticeably on unseen items: OOV words in the "
            "HMM tagger are handled only through transition structure, "
            "and OOV words in the language models are absorbed by a "
            "single <UNK> probability mass. Both observations point to the "
            "same remedy — smoothing and back-off strategies that are "
            "sensitive to how much evidence actually supports an "
            "estimate, rather than a flat additive constant.")

        # V. CONCLUSION
        h1(cols, "V. Conclusion")
        para(cols,
            f"The Brown Corpus closely follows Zipf's Law (slope = "
            f"{r1['zipf_slope']:.3f}, R² = {r1['zipf_r2']:.3f}). "
            "Add-1-smoothed higher-order language models underperform the "
            "unsmoothed unigram baseline on this vocabulary size, "
            "highlighting the need for smoothing methods that scale with "
            f"context sparsity. The from-scratch Viterbi HMM tagger "
            f"reaches {r3['acc_overall']*100:.2f}% overall accuracy "
            f"({r3['acc_seen']*100:.2f}% seen, {r3['acc_oov']*100:.2f}% "
            "OOV), with the seen/OOV gap identifying lexical coverage as "
            "the main bottleneck. Future work includes Kneser-Ney or "
            "interpolated smoothing, morphological emission features for "
            "OOV words, and comparison against neural sequence taggers.")

        # REFERENCES
        h1(cols, "References")
        pdf.set_font('Times', size=9)
        for i, ref in enumerate(_REFERENCES, 1):
            cols.write(text=_sanitize(f"[{i}]  {ref}"))
            cols.ln()
        pdf.set_font('Times', size=10)

    pdf.output(out_path)
    print(f"  report_ieee.pdf saved: {out_path}")


def generate_ieee_report(r1: dict, r2: dict, r3: dict):
    """Generate the IEEE-format PDF report."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    out_path = os.path.join(REPORT_DIR, 'report_ieee.pdf')
    print("  Generating report_ieee.pdf ...")
    generate_ieee_pdf(r1, r2, r3, out_path)
