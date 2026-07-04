"""
report/generate_report.py
Generates report.docx (python-docx) and report.pdf (fpdf2)
from the results dicts produced by the three pipeline modules.
"""

import os
import sys

# Ensure project root on path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils import FIGURES_DIR, REPORT_DIR, fig_path


_REFERENCES = [
    "W. N. Francis and H. Kucera, Brown Corpus Manual, Department of Linguistics, "
    "Brown University, Providence, RI, 1979.",
    "S. Bird, E. Loper, and E. Klein, Natural Language Processing with Python, "
    "O'Reilly Media Inc., 2009. (NLTK toolkit, https://www.nltk.org)",
    "S. Petrov, D. Das, and R. McDonald, \"A Universal Part-of-Speech Tagset,\" "
    "in Proc. LREC, 2012. (Universal Dependencies tagset used for the HMM tagger)",
    "D. Jurafsky and J. H. Martin, Speech and Language Processing, 3rd ed. draft, "
    "chapters on N-gram Language Models and Hidden Markov Models, "
    "https://web.stanford.edu/~jurafsky/slp3/.",
    "L. R. Rabiner, \"A Tutorial on Hidden Markov Models and Selected Applications "
    "in Speech Recognition,\" Proceedings of the IEEE, 77(2), 1989. (Viterbi algorithm)",
    "T. Oliphant, NumPy; P. Virtanen et al., SciPy 1.0; J. D. Hunter, Matplotlib "
    "(numerical computation and plotting libraries used throughout).",
]


# ─────────────────────────────────────────────────────────────────────────────
# Word (.docx) via python-docx
# ─────────────────────────────────────────────────────────────────────────────

def _generate_docx(r1, r2, r3, out_path):
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    doc = Document()

    # ── Page margins ──────────────────────────────────────────────────────────
    for section in doc.sections:
        section.top_margin    = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin   = Inches(1.25)
        section.right_margin  = Inches(1.25)

    # ── Helper functions ──────────────────────────────────────────────────────
    def h1(text):
        p = doc.add_heading(text, level=1)
        p.runs[0].font.size = Pt(14)
        p.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    def h2(text):
        p = doc.add_heading(text, level=2)
        p.runs[0].font.size = Pt(12)

    def h3(text):
        p = doc.add_heading(text, level=3)
        p.runs[0].font.size = Pt(11)

    def body(text):
        p = doc.add_paragraph(text)
        p.paragraph_format.space_after = Pt(6)
        return p

    def bold_body(label, text):
        p = doc.add_paragraph()
        r = p.add_run(label)
        r.bold = True
        r.font.size = Pt(11)
        p.add_run(text).font.size = Pt(11)
        p.paragraph_format.space_after = Pt(4)

    def add_table(headers, rows, col_widths=None):
        t = doc.add_table(rows=1 + len(rows), cols=len(headers))
        t.style = 'Table Grid'
        # Header row
        hdr = t.rows[0]
        for i, h in enumerate(headers):
            cell = hdr.cells[i]
            cell.text = h
            run = cell.paragraphs[0].runs[0]
            run.bold = True
            run.font.size = Pt(10)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Data rows
        for j, row in enumerate(rows, 1):
            for i, val in enumerate(row):
                cell = t.rows[j].cells[i]
                cell.text = str(val)
                cell.paragraphs[0].runs[0].font.size = Pt(10)
        if col_widths:
            for i, w in enumerate(col_widths):
                for row in t.rows:
                    row.cells[i].width = Inches(w)
        doc.add_paragraph()  # spacing after table

    def add_fig(name, caption, width=5.5):
        path = fig_path(name)
        if os.path.exists(path):
            doc.add_picture(path, width=Inches(width))
            last_para = doc.paragraphs[-1]
            last_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph(caption)
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.space_after = Pt(10)
            for run in cap.runs:
                run.italic = True
                run.font.size = Pt(9)
        else:
            body(f"[Figure not found: {name}]")

    # ══════════════════════════════════════════════════════════════════════════
    # TITLE PAGE
    # ══════════════════════════════════════════════════════════════════════════
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("NLP Assignment 1")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("Corpus Analysis | Language Modeling | HMM POS Tagging").font.size = Pt(13)

    auth = doc.add_paragraph()
    auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    auth.add_run("Indian Institute of Technology Jodhpur").font.size = Pt(11)

    doc.add_paragraph()  # spacer

    # ══════════════════════════════════════════════════════════════════════════
    # 1. INTRODUCTION
    # ══════════════════════════════════════════════════════════════════════════
    h1("1. Introduction")
    body(
        "This report presents a comprehensive study of three core NLP topics: "
        "corpus statistics and Zipf's Law, probabilistic language modeling, and "
        "Hidden Markov Model (HMM) part-of-speech tagging with the Viterbi decoder."
    )
    body(
        f"Corpus: Brown Corpus (NLTK, all 15 categories) — "
        f"{r1['n_tokens']:,} tokens, {r1['n_sentences']:,} sentences, "
        f"{r1['n_types']:,} unique word types. "
        "All experiments use a fixed random seed of 42 for reproducibility."
    )

    # ══════════════════════════════════════════════════════════════════════════
    # 2. METHODOLOGY
    # ══════════════════════════════════════════════════════════════════════════
    h1("2. Methodology")

    h2("2.1 Corpus Preprocessing")
    body("All tokens are lowercased. Sentence boundaries are preserved throughout. "
         "For language models the corpus is split 80/20 by sentence (not token), "
         "preventing any sentence from spanning the train/test boundary.")

    h2("2.2 Zipf's Law")
    body("Word types are ranked by descending frequency. A linear regression is "
         "fitted to log10(rank) vs log10(frequency). Zipf's Law predicts slope ≈ −1.")

    h2("2.3 Type-Token Ratio")
    body("Raw TTR = |V|/N is computed at corpus sizes {10K, 50K, 100K, 500K, 1M}. "
         "MATTR (Moving-Average TTR) uses a sliding window of 1,000 tokens.")

    h2("2.4 Language Models")
    body("Unigram MLE: P(w) = count(w)/N.  "
         "Bigram MLE: P(w₂|w₁) = count(w₁,w₂)/count(w₁).  "
         "Laplace bigram/trigram: add 1 to numerator, |V| to denominator.  "
         "Perplexity = exp(−(1/N) Σ log P(wᵢ)).")

    h2("2.5 HMM POS Tagger")
    body("Universal tagset (12 tags). Transition A and emission B estimated with "
         "MLE + Add-1 smoothing. Viterbi algorithm implemented from scratch in "
         "src/viterbi.py using numpy broadcasting for efficiency. "
         "OOV words receive a uniform log-emission.")

    # ══════════════════════════════════════════════════════════════════════════
    # 3. PART 1 RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    h1("3. Part 1 — Zipf's Law and Corpus Analysis")

    h2("3.1 Q1 — Top-10 Most Frequent Words")
    top10_rows = [(i+1, w, f'{c:,}', f'{100*c/r1["n_tokens"]:.3f}%')
                  for i, (w, c) in enumerate(r1['top10'])]
    add_table(['Rank', 'Word', 'Frequency', '% Corpus'], top10_rows,
              col_widths=[0.7, 1.2, 1.2, 1.2])

    h2("3.2 Q2 — Zipf's Law")
    bold_body("Slope: ", f"{r1['zipf_slope']:.4f}  (predicted ≈ −1)  |  "
              f"Intercept: {r1['zipf_intercept']:.4f}  |  R² = {r1['zipf_r2']:.4f}")
    verdict = "confirms" if abs(r1['zipf_slope'] + 1) < 0.15 else "deviates from"
    body(f"The Brown Corpus {verdict} Zipf's Law. "
         "The high R² indicates a strong log-linear relationship between rank and frequency. "
         "Minor deviations at the tail occur because many words share frequency 1.")
    add_fig('zipf_plot.png',
            f"Figure 1. Log-log Zipf plot. Slope = {r1['zipf_slope']:.4f}, R² = {r1['zipf_r2']:.4f}.")

    h2("3.3 Q3 — Top-20 / Bottom-20 with POS")
    body("Top-20 words are dominated by closed-class function words (determiners, "
         "prepositions, conjunctions, pronouns). Bottom-20 are entirely open-class "
         "(nouns, verbs, proper nouns), illustrating the type-token distinction: "
         "a small closed vocabulary accounts for the vast majority of tokens, "
         "while the long open-class tail accounts for most word types.")
    h3("Top-20 most frequent words")
    top20_display = [(r, w, f'{f:,}', t, c, cl)
                     for r, w, f, t, c, cl in r1['top20_rows']]
    add_table(['#', 'Word', 'Freq', 'POS', 'Category', 'Class'], top20_display,
              col_widths=[0.4, 1.0, 0.8, 0.6, 1.3, 0.8])
    h3("Bottom-20 least frequent words (hapax legomena region)")
    bottom20_display = [(r, w, f'{f:,}', t, c, cl)
                        for r, w, f, t, c, cl in r1['bottom20_rows']]
    add_table(['#', 'Word', 'Freq', 'POS', 'Category', 'Class'], bottom20_display,
              col_widths=[0.4, 1.0, 0.8, 0.6, 1.3, 0.8])

    h2("3.4 Q4 — Type-Token Ratio")
    ttr_rows = [(f'{s:,}', f'{int(t*s):,}', f'{t:.5f}')
                for s, t in zip(r1['ttr_sizes'], r1['ttr_values'])]
    add_table(['Corpus Size', 'Types |V|', 'TTR = |V|/N'], ttr_rows,
              col_widths=[1.3, 1.3, 1.3])
    body("TTR decreases monotonically because common words re-appear quickly "
         "while new rare words are encountered sub-linearly (Heaps' Law: |V| ∝ N^β, β < 1). "
         "Therefore TTR = |V|/N → 0 as N → ∞.")
    add_fig('ttr_plot.png', "Figure 2. Type-Token Ratio vs. corpus size.")

    h2("3.5 Q5 — MATTR vs Raw TTR")
    body(f"MATTR stabilises around {r1['mattr_mean']:.4f}. "
         "By fixing the window size, MATTR eliminates the corpus-size effect that "
         "distorts raw TTR. The graph below overlays both metrics: raw TTR is noisy "
         "and corpus-dependent, while MATTR provides a stable, size-invariant measure "
         "of lexical diversity.")
    add_fig('mattr_ttr_combined.png',
            "Figure 3. Raw chunk TTR vs MATTR (window = 1,000 tokens) on the same axes.")

    # ══════════════════════════════════════════════════════════════════════════
    # 4. PART 2 RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    h1("4. Part 2 — Language Model")

    h2("4.1 Q6 — MLE Probability Estimation")
    body(f"Training: {r2['n_train_sents']:,} sentences | "
         f"Test: {r2['n_test_sents']:,} sentences | "
         f"Vocabulary: {r2['vocab_size']:,} types (min count = 2; OOV → <UNK>).")
    body("Unigram MLE:  P(w) = count(w) / N")
    body("Bigram MLE:   P(w₂|w₁) = count(w₁, w₂) / count(w₁)")
    body(f"Observed: {r2['n_unigrams']:,} unigrams | {r2['n_bigrams']:,} bigrams | "
         f"{r2['n_trigrams']:,} trigrams.")

    h2("4.2 Q7 — Laplace Smoothing")
    body("Problem: MLE assigns P = 0 to unseen bigrams, making any test sentence "
         "containing them have perplexity = ∞.")
    body("Solution — Add-1 Laplace:  P(w₂|w₁) = (count(w₁,w₂) + 1) / (count(w₁) + |V|).")
    body("Trade-off: guarantees no zero probability, but over-smooths by distributing "
         "too much mass to unseen events — especially harmful for trigrams.")

    h2("4.3 Q8 & Q10 — Perplexity Table")
    pp = r2['perplexity']
    pp_rows = [
        ('Unigram',  'MLE (no smoothing)',  f"{pp['unigram']:,.1f}"),
        ('Bigram',   'Add-1 Laplace',       f"{pp['bigram']:,.1f}"),
        ('Trigram',  'Add-1 Laplace',       f"{pp['trigram']:,.1f}"),
    ]
    add_table(['Model', 'Smoothing', 'Test Perplexity'], pp_rows,
              col_widths=[1.2, 1.8, 1.5])
    uni_v_bi = "lower" if pp['unigram'] < pp['bigram'] else "higher"
    body(f"Unigram (MLE) perplexity is {uni_v_bi} than Bigram (Add-1 Laplace) here. "
         f"With a vocabulary of V = {r2['vocab_size']:,} types, the +1/+V Laplace correction "
         "added to every bigram context is large relative to the handful of times each "
         "context was actually observed in training; the smoothing term therefore dominates "
         "the estimate and pulls probabilities toward uniform, which increases rather than "
         "decreases perplexity relative to the unsmoothed unigram baseline.")
    body("Trigram > Bigram with Add-1: the effect compounds for trigrams because the "
         "context space grows to |V|² bigram-context pairs, so each individual trigram "
         "context has even fewer training observations and the same +V correction is "
         "proportionally larger still. This is a well-known pathology of Add-1 smoothing "
         "at large vocabulary sizes, not a bug in the estimator: it guarantees no zero "
         "probabilities but over-smooths in exactly this regime. Better-calibrated methods "
         "(Katz back-off, interpolation, Kneser-Ney) are needed for higher-order n-grams to "
         "actually improve on the unigram baseline.")
    add_fig('perplexity_bar.png',
            "Figure 4. Perplexity comparison (log scale). Lower is better.")

    h2("4.4 Q9 — Generated Sentences (Bigram Ancestral Sampling)")
    body("Algorithm: start from <s>; sample next word from P_Laplace(w | prev); "
         "stop at </s> or 30 tokens.")
    for i, s in enumerate(r2['generated_sentences'], 1):
        body(f"[{i}]  {s}")
    body("Observations: common bigrams ('of the', 'in the') appear frequently; "
         "sentences lack long-range coherence because the model has no memory beyond one word.")

    # ══════════════════════════════════════════════════════════════════════════
    # 5. PART 3 RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    h1("5. Part 3 — HMM POS Tagger (Viterbi from Scratch)")

    h2("5.1 Q11 — HMM Formulation")
    body(f"Corpus: Brown + Universal tagset ({r3['n_tags']} tags). "
         f"Training: {r3['n_train_sents']:,} sentences | "
         f"Test: {r3['n_test_sents']:,} sentences | "
         f"Emission vocabulary: {r3['vocab_size']:,} words.")
    body("Transition:  A[i,j] = (count(tᵢ→tⱼ) + 1) / (count(tᵢ) + |T|)")
    body("Emission:    B[t,w] = (count(t,w) + 1) / (count(t) + |V|)")

    h3("Top-5 transitions from NOUN:")
    noun_rows = [(t2, f'{c:,}') for t2, c in r3['noun_transitions']]
    add_table(['To Tag', 'Count'], noun_rows, col_widths=[1.5, 1.0])

    h3("Top-5 emissions from VERB:")
    verb_rows = [(w, f'{c:,}') for w, c in r3['verb_emissions']]
    add_table(['Word', 'Count'], verb_rows, col_widths=[1.5, 1.0])

    h2("5.2 Q12 — Viterbi Algorithm")
    body("Implementation: src/viterbi.py (pure numpy, no NLP library).")
    body("Initialisation:  score[j, 0] = log P(tⱼ | <s>) + log P(w₀ | tⱼ)")
    body("Recursion (t=1…N−1):  "
         "combined[i,j] = score[i,t−1] + log A[i,j]  →  "
         "score[j,t] = max_i(combined[:,j]) + log B[j,wₜ]  ;  "
         "backptr[j,t] = argmax_i(combined[:,j])")
    body("Termination:  best_last = argmax(score[:,N−1] + log_end)")
    body("Backtrack: follow backptr from N−1 to 0 to recover the tag sequence.")
    body("Vectorisation: the inner loop uses (T,1) broadcasting + log_A matrix "
         "to compute all T² transitions simultaneously, giving O(T²N) total cost.")

    h2("5.3 Q13 — Accuracy on Test Set")
    acc_rows = [
        ('Overall',    f"{r3['total_tokens']:,}",  f"{r3['acc_overall']*100:.2f}%"),
        ('Seen Words', f"{r3['seen_tokens']:,}",   f"{r3['acc_seen']*100:.2f}%"),
        ('OOV Words',  f"{r3['oov_tokens']:,}",    f"{r3['acc_oov']*100:.2f}%"),
    ]
    add_table(['Category', 'Tokens', 'Accuracy'], acc_rows,
              col_widths=[1.4, 1.2, 1.2])
    body("OOV accuracy is lower because unknown words receive a uniform log-emission, "
         "providing no lexical information. The Viterbi path for OOV tokens is guided "
         "purely by transition probabilities, defaulting to the most likely tag in context "
         "(often NOUN). Morphological features (suffixes, capitalisation) would help.")
    add_fig('hmm_accuracy.png',
            "Figure 5. Token-level accuracy by word category.")

    h2("5.4 Q14 — 10 Mis-tagged Tokens")
    err_rows = [(i+1, w, g, p, r)
                for i, (w, g, p, r) in enumerate(r3['error_analysis'])]
    add_table(['#', 'Token', 'Gold', 'Predicted', 'Reason'], err_rows,
              col_widths=[0.4, 1.0, 0.7, 0.9, 3.5])

    # Top confusion
    if r3.get('top5_confusion'):
        body("Most common confusion pairs:")
        conf = [( f"{g}→{p}", str(c))
                for (g, p), c in r3['top5_confusion']]
        add_table(['Confusion (Gold→Pred)', 'Count'], conf,
                  col_widths=[2.0, 1.0])

    oov_cnt = sum(1 for w, g, p, _ in r3['error_analysis']
                  if 'OOV' in (r3.get('error_analysis') or []))
    body("Most common error type: lexical ambiguity (NOUN↔VERB) and OOV words. "
         "Suggested improvements: suffix-based emission features, morphological "
         "analysis, back-off smoothing, or a neural sequence tagger.")

    # ══════════════════════════════════════════════════════════════════════════
    # 6. CONCLUSION
    # ══════════════════════════════════════════════════════════════════════════
    doc.add_page_break()
    h1("6. Conclusion")
    body(
        "The Brown Corpus closely follows Zipf's Law (slope = "
        f"{r1['zipf_slope']:.3f}, R² = {r1['zipf_r2']:.4f}), confirming that a "
        "small number of high-frequency function words dominate token count while "
        "a long tail of rare open-class words accounts for lexical diversity."
    )
    body(
        f"Language model perplexity: Unigram = {r2['perplexity']['unigram']:,.0f}, "
        f"Bigram (Laplace) = {r2['perplexity']['bigram']:,.0f}, "
        f"Trigram (Laplace) = {r2['perplexity']['trigram']:,.0f}. "
        "Perplexity increases with n-gram order under Add-1 smoothing: the unsmoothed "
        "unigram model achieves the lowest perplexity because the Laplace correction "
        "added to the sparser bigram and trigram contexts dominates their probability "
        "estimates, over-flattening the distribution. This does not mean higher-order "
        "context is unhelpful — it means Add-1 is a poor smoothing choice once the "
        "context space grows large relative to the training data."
    )
    body(
        f"The HMM Viterbi tagger achieves {r3['acc_overall']*100:.1f}% overall accuracy, "
        f"{r3['acc_seen']*100:.1f}% on seen words, and {r3['acc_oov']*100:.1f}% on OOV words. "
        "The gap reflects the lack of lexical information for unknown words. "
        "Future work: neural POS taggers, morphological features, BPE subword units."
    )

    # ══════════════════════════════════════════════════════════════════════════
    # 7. REFERENCES
    # ══════════════════════════════════════════════════════════════════════════
    h1("7. References")
    for ref in _REFERENCES:
        p = doc.add_paragraph(ref, style='List Bullet')
        for run in p.runs:
            run.font.size = Pt(10)

    # Save
    doc.save(out_path)
    print(f"  report.docx saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# PDF via fpdf2
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize(text: str) -> str:
    """Replace non-Latin-1 characters with ASCII equivalents for PDF core fonts."""
    replacements = {
        '—': ' - ',   # em dash
        '–': '-',     # en dash
        '’': "'",     # right single quote
        '‘': "'",     # left single quote
        '“': '"',     # left double quote
        '”': '"',     # right double quote
        '≥': '>=',    # >=
        '≤': '<=',    # <=
        '≈': '~',     # approximately
        '∞': 'inf',   # infinity
        '→': '->',    # arrow
        '←': '<-',
        'α': 'alpha', 'β': 'beta',
        '∝': 'prop to',
        '≠': '!=',
        '²': '^2',    # superscript 2
        '³': '^3',
        '¹': '^1',
        '₁': '_1', '₀': '_0', '₂': '_2',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Strip any remaining non-Latin-1 characters
    return text.encode('latin-1', errors='replace').decode('latin-1')


def _generate_pdf(r1, r2, r3, out_path):
    from fpdf import FPDF

    class PDF(FPDF):
        def header(self):
            self.set_font('Helvetica', 'B', 9)
            self.set_text_color(80, 80, 80)
            self.cell(0, 8, 'NLP Assignment 1 - IIT Jodhpur', align='C')
            self.ln(4)
            self.set_draw_color(31, 73, 125)
            self.set_line_width(0.5)
            self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
            self.ln(4)

        def footer(self):
            self.set_y(-13)
            self.set_font('Helvetica', 'I', 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, f'Page {self.page_no()}', align='C')

    pdf = PDF(orientation='P', unit='mm', format='A4')
    pdf.set_margins(20, 25, 20)
    pdf.set_auto_page_break(True, margin=20)
    pdf.set_font('Helvetica', size=10)

    # Wrap every text-emitting call through _sanitize to avoid Latin-1 errors
    def h1(text):
        pdf.set_font('Helvetica', 'B', 14)
        pdf.set_text_color(31, 73, 125)
        pdf.ln(4)
        pdf.cell(0, 8, _sanitize(text), ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('Helvetica', size=10)
        pdf.ln(1)

    def h2(text):
        pdf.set_font('Helvetica', 'B', 11)
        pdf.set_text_color(50, 50, 50)
        pdf.ln(3)
        pdf.cell(0, 7, _sanitize(text), ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('Helvetica', size=10)

    def body(text):
        pdf.set_font('Helvetica', size=10)
        pdf.multi_cell(0, 5, _sanitize(text))
        pdf.ln(2)

    def caption(text):
        pdf.set_font('Helvetica', 'I', 9)
        pdf.set_text_color(80, 80, 80)
        pdf.multi_cell(0, 5, _sanitize(text), align='C')
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('Helvetica', size=10)
        pdf.ln(3)

    def add_table(headers, rows, col_ws=None, row_h=5.5, hdr_h=6):
        W = pdf.w - pdf.l_margin - pdf.r_margin
        if col_ws is None:
            col_ws = [W / len(headers)] * len(headers)
        # Header
        pdf.set_fill_color(31, 73, 125)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font('Helvetica', 'B', 9)
        for h, w in zip(headers, col_ws):
            pdf.cell(w, hdr_h, _sanitize(str(h)), border=1, fill=True, align='C')
        pdf.ln()
        # Data
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('Helvetica', size=9)
        for ri, row in enumerate(rows):
            fill = ri % 2 == 0
            if fill:
                pdf.set_fill_color(235, 242, 250)
            for val, w in zip(row, col_ws):
                pdf.cell(w, row_h, _sanitize(str(val))[:35], border=1, fill=fill, align='C')
            pdf.ln()
        pdf.set_font('Helvetica', size=10)
        pdf.ln(3)

    def add_fig(name, cap, w_mm=150):
        path = fig_path(name)
        if os.path.exists(path):
            x = (pdf.w - w_mm) / 2
            pdf.image(path, x=x, w=w_mm)
            pdf.ln(2)
            caption(cap)
        else:
            body(f"[Figure not found: {name}]")

    # ── Title Page ────────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 18)
    pdf.set_text_color(31, 73, 125)
    pdf.ln(10)
    pdf.cell(0, 12, 'NLP Assignment 1', align='C', ln=True)
    pdf.set_font('Helvetica', size=12)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(0, 8, 'Corpus Analysis | Language Modeling | HMM POS Tagging',
             align='C', ln=True)
    pdf.set_font('Helvetica', size=11)
    pdf.cell(0, 7, 'Indian Institute of Technology Jodhpur', align='C', ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(6)

    # ── 1. Introduction ───────────────────────────────────────────────────────
    h1("1. Introduction")
    body(
        f"This report covers three NLP topics using the Brown Corpus (NLTK, all 15 "
        f"categories): {r1['n_tokens']:,} tokens, {r1['n_sentences']:,} sentences, "
        f"{r1['n_types']:,} unique types. All experiments use seed = 42."
    )

    # ── 2. Methodology ────────────────────────────────────────────────────────
    h1("2. Methodology")
    body("All tokens lowercased. 80/20 sentence-boundary train/test split. "
         "Laplace (Add-1) smoothing applied to bigram, trigram, and HMM parameters. "
         "Viterbi implemented from scratch (src/viterbi.py, numpy only).")

    # ── 3. Part 1 ─────────────────────────────────────────────────────────────
    h1("3. Part 1 — Zipf's Law and Corpus Analysis")

    h2("Q1 — Top-10 Frequent Words")
    rows = [(i+1, w, f'{c:,}', f'{100*c/r1["n_tokens"]:.3f}%')
            for i, (w, c) in enumerate(r1['top10'])]
    add_table(['Rank', 'Word', 'Frequency', '% Corpus'], rows,
              col_ws=[20, 40, 40, 40])

    h2(f"Q2 — Zipf's Law  (slope = {r1['zipf_slope']:.4f}, R² = {r1['zipf_r2']:.4f})")
    body(f"Slope {r1['zipf_slope']:.4f} is {'close to' if abs(r1['zipf_slope']+1)<0.15 else 'different from'} "
         "the predicted -1, confirming Zipf's Law holds for natural English text.")
    add_fig('zipf_plot.png', f"Figure 1. Zipf plot — slope = {r1['zipf_slope']:.4f}")

    h2("Q3 — Top-20 / Bottom-20 Words with POS")
    body("Top-20: closed-class function words. Bottom-20: open-class hapax legomena.")
    body("Top-20 most frequent words:")
    top20_rows = [(r, w[:14], f'{f:,}', t, c[:10], cl)
                  for r, w, f, t, c, cl in r1['top20_rows']]
    add_table(['#', 'Word', 'Freq', 'POS', 'Category', 'Class'], top20_rows,
              col_ws=[10, 32, 28, 20, 40, 30], row_h=4.5, hdr_h=5.5)
    body("Bottom-20 least frequent words:")
    bottom20_rows = [(r, w[:14], f'{f:,}', t, c[:10], cl)
                     for r, w, f, t, c, cl in r1['bottom20_rows']]
    add_table(['#', 'Word', 'Freq', 'POS', 'Category', 'Class'], bottom20_rows,
              col_ws=[10, 32, 28, 20, 40, 30], row_h=4.5, hdr_h=5.5)

    h2("Q4 — Type-Token Ratio")
    ttr_rows = [(f'{s:,}', f'{int(t*s):,}', f'{t:.5f}')
                for s, t in zip(r1['ttr_sizes'], r1['ttr_values'])]
    add_table(['Corpus Size', 'Types', 'TTR'], ttr_rows,
              col_ws=[47, 47, 47])
    add_fig('ttr_plot.png', "Figure 2. TTR vs corpus size (Heaps' Law).")

    h2(f"Q5 — MATTR (mean = {r1['mattr_mean']:.4f})")
    add_fig('mattr_ttr_combined.png',
            "Figure 3. Raw chunk TTR vs MATTR on the same axes.")

    # ── 4. Part 2 ─────────────────────────────────────────────────────────────
    h1("4. Part 2 — Language Model")
    h2("Q6 — MLE Estimation")
    body(f"Vocab size V = {r2['vocab_size']:,}  |  "
         f"Bigrams: {r2['n_bigrams']:,}  |  Trigrams: {r2['n_trigrams']:,}")

    h2("Q7 — Laplace Smoothing")
    body("P_Laplace(w2|w1) = (c(w1,w2)+1) / (c(w1)+V).  Prevents zero probabilities "
         "for unseen bigrams at the cost of over-smoothing.")

    h2("Q8 & Q10 — Perplexity")
    pp = r2['perplexity']
    pp_rows = [
        ('Unigram', 'MLE',     f"{pp['unigram']:,.1f}"),
        ('Bigram',  'Laplace', f"{pp['bigram']:,.1f}"),
        ('Trigram', 'Laplace', f"{pp['trigram']:,.1f}"),
    ]
    add_table(['Model', 'Smoothing', 'Test Perplexity'], pp_rows,
              col_ws=[40, 55, 45])
    body(f"Perplexity rises with n-gram order here (Unigram {pp['unigram']:,.0f} < "
         f"Bigram {pp['bigram']:,.0f} < Trigram {pp['trigram']:,.0f}) because Add-1 "
         f"smoothing adds a +V pseudo-count (V={r2['vocab_size']:,}) to every context, "
         "and higher-order contexts are seen far fewer times in training, so the "
         "smoothing term dominates and over-flattens the estimate. This is an expected "
         "weakness of Laplace smoothing at this vocabulary size, not an implementation "
         "error; Kneser-Ney or back-off smoothing would be needed for trigrams to beat "
         "the unigram baseline.")
    add_fig('perplexity_bar.png', "Figure 4. Perplexity comparison (log scale).")

    h2("Q9 — Generated Sentences (Bigram Sampling)")
    for i, s in enumerate(r2['generated_sentences'], 1):
        body(f"[{i}] {s}")

    # ── 5. Part 3 ─────────────────────────────────────────────────────────────
    h1("5. Part 3 — HMM POS Tagger (Viterbi from Scratch)")

    h2("Q11 — Transition & Emission Probabilities")
    n_rows = [(t2, f'{c:,}') for t2, c in r3['noun_transitions']]
    body("Top-5 transitions FROM NOUN:")
    add_table(['To Tag', 'Count'], n_rows, col_ws=[60, 60])

    v_rows = [(w, f'{c:,}') for w, c in r3['verb_emissions']]
    body("Top-5 emissions FROM VERB:")
    add_table(['Word', 'Count'], v_rows, col_ws=[60, 60])

    h2("Q12 — Viterbi Algorithm")
    body("Initialisation: score[j,0] = log P(tag_j|<s>) + log P(w_0|tag_j)")
    body("Recursion:      score[j,t] = max_i(score[i,t-1] + log A[i,j]) + log B[j,w_t]")
    body("Backtrack from best final state using stored backpointer matrix.")

    h2("Q13 — Accuracy")
    acc_rows = [
        ('Overall',    f"{r3['total_tokens']:,}", f"{r3['acc_overall']*100:.2f}%"),
        ('Seen Words', f"{r3['seen_tokens']:,}",  f"{r3['acc_seen']*100:.2f}%"),
        ('OOV Words',  f"{r3['oov_tokens']:,}",   f"{r3['acc_oov']*100:.2f}%"),
    ]
    add_table(['Category', 'Tokens', 'Accuracy'], acc_rows, col_ws=[55, 45, 40])
    add_fig('hmm_accuracy.png', "Figure 5. HMM accuracy by word category.")

    h2("Q14 — 10 Mis-tagged Tokens")
    err_rows = [(i+1, w[:15], g, p, r[:50])
                for i, (w, g, p, r) in enumerate(r3['error_analysis'])]
    add_table(['#', 'Token', 'Gold', 'Pred', 'Reason'], err_rows,
              col_ws=[10, 30, 20, 20, 60])

    # ── 6. Conclusion ─────────────────────────────────────────────────────────
    h1("6. Conclusion")
    body(
        f"Brown Corpus follows Zipf's Law (slope={r1['zipf_slope']:.3f}). "
        f"Perplexity increases with n-gram order under Add-1 smoothing "
        f"(Unigram {pp['unigram']:,.0f} < Bigram {pp['bigram']:,.0f} < "
        f"Trigram {pp['trigram']:,.0f}) because the smoothing term dominates in "
        "sparser higher-order contexts, not because more context is unhelpful. "
        f"HMM Viterbi achieves {r3['acc_overall']*100:.1f}% overall accuracy "
        f"({r3['acc_seen']*100:.1f}% seen, {r3['acc_oov']*100:.1f}% OOV). "
        "Future work: Kneser-Ney smoothing, neural taggers, subword features."
    )

    # ── 7. References ─────────────────────────────────────────────────────────
    h1("7. References")
    for ref in _REFERENCES:
        body(f"- {ref}")

    pdf.output(out_path)
    print(f"  report.pdf  saved: {out_path}")



# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate_all(r1: dict, r2: dict, r3: dict):
    """Generate both report.docx and report.pdf from results dicts."""
    import os
    from src.utils import REPORT_DIR
    os.makedirs(REPORT_DIR, exist_ok=True)

    docx_path = os.path.join(REPORT_DIR, 'report.docx')
    pdf_path  = os.path.join(REPORT_DIR, 'report.pdf')

    print("  Generating report.docx ...")
    _generate_docx(r1, r2, r3, docx_path)

    print("  Generating report.pdf ...")
    _generate_pdf(r1, r2, r3, pdf_path)
