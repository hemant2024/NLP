# NLP Assignment 1 — IIT Jodhpur

**Corpus Analysis | Language Modeling | HMM POS Tagging**

---

## Project Structure

```
NLP_Assignment/
├── data/                   # Corpus data (loaded from NLTK automatically)
├── src/
│   ├── utils.py            # Shared utilities: output paths, CSV helpers, seeds
│   ├── corpus_analysis.py  # Part 1 — Zipf's Law, TTR, MATTR  (Q1–Q5)
│   ├── language_model.py   # Part 2 — Unigram/Bigram/Trigram LM (Q6–Q10)
│   ├── viterbi.py          # Part 3 — Viterbi algorithm from scratch (Q12)
│   └── hmm.py              # Part 3 — HMM training + evaluation (Q11, Q13–Q14)
├── outputs/
│   ├── figures/            # All generated plots (PNG)
│   └── tables/             # All generated tables (CSV)
├── report/
│   ├── generate_report.py  # Report generation script
│   ├── report.docx         # Generated Word document
│   └── report.pdf          # Generated PDF
├── requirements.txt
├── README.md
└── main.py                 # Entry point — run everything
```

---

## Setup

```bash
pip install -r requirements.txt
python main.py
```

On first run, NLTK will automatically download the Brown Corpus and required taggers (~15 MB). An internet connection is required for the first run only.

---

## What Gets Generated

| Output | Description |
|--------|-------------|
| `outputs/figures/zipf_plot.png` | Q2 — Log-log Zipf plot with regression line |
| `outputs/figures/ttr_plot.png` | Q4 — TTR vs corpus size |
| `outputs/figures/mattr_ttr_combined.png` | Q5 — Raw TTR + MATTR on same axes |
| `outputs/figures/perplexity_bar.png` | Q8/Q10 — Perplexity bar chart (log scale) |
| `outputs/figures/hmm_accuracy.png` | Q13 — HMM accuracy by word category |
| `outputs/tables/q1_top10.csv` | Q1 — Top-10 word frequency table |
| `outputs/tables/q3_top20.csv` | Q3 — Top-20 words with POS & class |
| `outputs/tables/q3_bottom20.csv` | Q3 — Bottom-20 words with POS & class |
| `outputs/tables/q4_ttr.csv` | Q4 — TTR at each corpus size |
| `outputs/tables/q8_q10_perplexity.csv` | Q8/Q10 — Perplexity comparison |
| `outputs/tables/q11_noun_transitions.csv` | Q11 — Top-5 NOUN transitions |
| `outputs/tables/q11_verb_emissions.csv` | Q11 — Top-5 VERB emissions |
| `outputs/tables/q13_accuracy.csv` | Q13 — Accuracy table |
| `outputs/tables/q14_error_analysis.csv` | Q14 — 10 mis-tagged token analysis |
| `outputs/tables/q14_confusion_pairs.csv` | Q14 — Top confusion pairs |
| `report/report.docx` | Full Word report with embedded figures |
| `report/report.pdf` | PDF version of the report |

---

## Corpus

**Brown Corpus** (NLTK, all 15 categories)  
~1.16 million tokens | 57,340 sentences | ~49,000 unique word types

---

## Implementation Notes

- **Random seed**: 42 (set globally for reproducibility)
- **Train/test split**: 80/20 by sentence boundary (not mid-sentence)
- **Viterbi**: Implemented from scratch in `src/viterbi.py` using numpy broadcasting — no NLTK/spaCy/sklearn Viterbi used
- **OOV handling**: Uniform log-emission in Viterbi; `<UNK>` token in language model
- **Smoothing**: Add-1 (Laplace) for all n-gram models and HMM parameters
- **MATTR window**: 1,000 tokens
- **HMM tagset**: Universal Dependencies (12 coarse tags)
- **Evaluation**: First 1,500 test sentences for speed (full test set available)

---

## Expected Runtime

| Task | Time (approx.) |
|------|----------------|
| Part 1 (corpus analysis) | ~30 seconds |
| Part 2 (language models) | ~2 minutes |
| Part 3 (HMM + Viterbi) | ~3 minutes |
| Report generation | ~10 seconds |
| **Total** | **~6 minutes** |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `nltk` | Brown Corpus, tokenisation, POS tagger (for Q3) |
| `numpy` | Numerical arrays, vectorised Viterbi |
| `scipy` | Linear regression for Zipf's Law |
| `matplotlib` | All plots |
| `python-docx` | Word document report generation |
| `fpdf2` | PDF report generation |
