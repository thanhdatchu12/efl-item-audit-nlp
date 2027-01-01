# efl-item-audit-nlp

An open, reproducible linguistic profiling and quality-audit pipeline for secondary-level English as a Foreign Language (EFL) multiple-choice assessment items. The repository compares human-authored exam preparation items against prompt-matched AI-assisted drafts (`N = 154`, CEFR B2+ to C1) using lexical, syntactic, and distractor-balance metrics alongside a two-pass blind failure-mode audit.

## Research Motivation

Teachers preparing Grade 9 learners for competitive specialised high school entrance examinations increasingly use large language models (LLMs) to draft vocabulary and grammar items. In classroom review, however, AI-assisted drafts often exhibit recurring quality issues such as implausible distractors or formulaic sentence stems, whilst human-authored items are not immune to ambiguous keys or uneven difficulty.

This project translates those practical assessment observations into a transparent computational workflow:
1. Extract reproducible lexical, structural, epistemic-stance, and distractor-balance features from anonymised items.
2. Test distributional differences between human-authored and AI-assisted items using non-parametric statistics (Mann-Whitney U).
3. Quantify four recurring item-writing failure modes (`obvious_distractor`, `uniform_ai_phrasing`, `multiple_valid_keys`, `misaligned_difficulty`) under a two-pass blind audit protocol.

## Repository Structure

```text
efl-item-audit-nlp/
├── data/
│   └── processed/
│       ├── items_clean.csv            # 154 anonymised items (77 human, 77 AI-assisted)
│       ├── items_clean.json           # JSON export of the cleaned dataset
│       ├── items_features.csv         # Extracted linguistic & distractor features
│       ├── llm_judge_pass1.csv        # Blind audit Pass 1 (n = 50, shuffled)
│       ├── llm_judge_pass2.csv        # Blind audit Pass 2 (n = 50, independently shuffled)
│       ├── mann_whitney_results.csv   # Non-parametric comparison table
│       └── audit_summary.json         # Consolidated metrics and reliability summary
├── src/
│   ├── extract_features.py            # Feature extraction (with optional spaCy enrichment)
│   ├── audit_reliability.py           # Mann-Whitney U, Cohen's Kappa, and Fleiss' Kappa helper
│   └── generate_figures.py            # Exports 300-DPI PNG visualisations
├── notebooks/
│   ├── 01_linguistic_profiling.ipynb  # Descriptive & statistical profiling notebook
│   └── 02_ai_failure_mode_audit.ipynb # Failure-mode audit & error examples notebook
├── figures/
│   ├── fig1_feature_distributions.png
│   ├── fig2_distractor_length_balance.png
│   └── fig3_failure_modes_comparison.png
├── requirements.txt
└── README.md
```

## Dataset & Methodology

- **Matched corpus (`N = 154`)**: 77 human-authored items compiled from four Grade 9 advanced vocabulary and grammar practice sets (after removing 3 exact duplicates) and 77 AI-assisted items generated with a single documented prompt targeting the same CEFR band (B2+ to C1) and exact item-type split (58 `mcq_vocab` and 19 `mcq_grammar` per group). Answer keys in the AI-assisted set were randomly balanced across options A-D (`A: 19, B: 19, C: 20, D: 19`).
- **Linguistic profiling (`src/extract_features.py`)**: Computes stem word count, character length, mean word length, type-token ratio (TTR), content-word ratio, long-word ratio (`>= 7` characters), a clause-complexity proxy, epistemic-stance marker counts, option-length coefficient of variation (`opt_len_cv`), and key-to-distractor length ratio. When `spaCy` (`en_core_web_sm`) is installed, the script also appends mean dependency distance and POS ratios.
- **Statistical comparison (`src/audit_reliability.py`)**: Uses two-sided Mann-Whitney U tests with rank-biserial correlation ($r$) to avoid normality assumptions on bounded linguistic ratios.
- **Phase 1 blind audit (`n = 50`)**: A stratified sample (25 human, 25 AI-assisted; 19 vocabulary and 6 grammar items per group) was shuffled independently into two blind passes with `source_type` hidden. Phase 1 reports **LLM-as-a-Judge test-retest reliability (Cohen's Kappa)** across the two passes. The codebase includes `compute_fleiss_kappa()` so multi-rater human EFL teacher annotations can be integrated in Phase 2 without altering the pipeline.

## Key Findings

### 1. Linguistic Profiles & Distractor Balance (`N = 154`)

| Feature | Human Median (IQR) | AI-Assisted Median (IQR) | Mann-Whitney U | *p*-value | Effect Size (*r*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mean word length (chars) | 4.43 (1.06) | 5.40 (0.93) | 1153.0 | < 0.001 | 0.611 |
| Long-word ratio (`>= 7` chars) | 0.177 (0.175) | 0.333 (0.167) | 1314.5 | < 0.001 | 0.557 |
| Content-word ratio | 0.500 (0.127) | 0.583 (0.115) | 1951.5 | < 0.001 | 0.342 |
| Stem word count | 14.0 (5.0) | 13.0 (2.0) | 3708.5 | 0.007 | -0.251 |
| Clause-complexity proxy | 2.0 (2.0) | 1.0 (1.0) | 3788.0 | 0.001 | -0.278 |
| Option length CV | 0.167 (0.128) | 0.095 (0.085) | 4502.5 | < 0.001 | -0.519 |
| Key-to-distractor length ratio | 0.964 (0.285) | 1.031 (0.207) | 2289.5 | 0.015 | 0.228 |

AI-assisted stems pack noticeably longer, denser vocabulary into a narrow length band (IQR = 2.0 words vs. 5.0 for human items), reflecting formulaic single-clause phrasing. Their four options show tighter length uniformity overall, yet the keyed option tends to be slightly longer than the distractors.

![Linguistic feature distributions](figures/fig1_feature_distributions.png)

![Distractor length balance](figures/fig2_distractor_length_balance.png)

### 2. Failure-Mode Audit (`n = 50`, Two-Pass Blind Consensus)

Across the two shuffled LLM-as-a-Judge passes, mean test-retest **Cohen's Kappa was 0.91** (mean exact agreement **97.0%**; range $\kappa = 0.88$ to $0.95$).

| Failure Mode | Pass 1-2 Cohen's Kappa | Exact Agreement | Human Consensus (`n = 25`) | AI-Assisted Consensus (`n = 25`) |
| :--- | :---: | :---: | :---: | :---: |
| `obvious_distractor` | 0.955 | 98.0% | 8.0% (2) | 56.0% (14) |
| `uniform_ai_phrasing` | 0.876 | 94.0% | 0.0% (0) | 76.0% (19) |
| `multiple_valid_keys` | 0.898 | 98.0% | 16.0% (4) | 4.0% (1) |
| `misaligned_difficulty` | 0.898 | 98.0% | 16.0% (4) | 4.0% (1) |

The two item sources show complementary weakness profiles: AI-assisted drafts struggle primarily with formulaic phrasing and semantically implausible distractors, whereas human-authored drafts more frequently contain competing valid keys or archaic phrasing misaligned with Grade 9 learners.

![Failure-mode prevalence comparison](figures/fig3_failure_modes_comparison.png)

## How to Reproduce

```bash
git clone https://github.com/<your-username>/efl-item-audit-nlp.git
cd efl-item-audit-nlp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 src/extract_features.py && python3 src/audit_reliability.py && python3 src/generate_figures.py
```

Both notebooks in `notebooks/` can also be opened directly in Google Colab without local installation.

## Limitations & Next Steps

- **Sample scope**: The dataset (`N = 154`) covers vocabulary and grammar MCQs from one secondary exam preparation context; findings should not be generalised to reading comprehension or open-ended writing tasks.
- **Automated Phase 1 audit & self-preference risk**: Phase 1 uses LLM-as-a-Judge test-retest auditing rather than human raters. Because automated judges can exhibit self-preference or stylistic bias, Phase 2 will recruit 3-4 practising EFL teachers to annotate the blind sample independently and evaluate inter-rater agreement using `compute_fleiss_kappa()`.
- **Psychometric validation**: Future work will pair linguistic features with real student response data (item facility and discrimination indices) to test whether automated distractor metrics predict empirical item performance.
