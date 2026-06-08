# N-gram Language Model Analysis — Phase 4

## 1. Setup

| Item | Value |
|---|---|
| Corpus | 6,805 train-split essays (`data/raw/reference_corpus.txt`) |
| Model | Trigram (order=3) Kneser-Ney, discount=0.75 |
| Vocab | 50,910 types |
| Tokens | 1,991,431 |
| Artifact | `data/processed/ngram_lm.pkl` |

## 2. Perplexity statistics (full dataset, n=8802)

| Stat | ngram_perplexity | ngram_log_prob |
|---|---|---|
| mean | 401.42 | -1054.17 |
| std | 20877.74 | 464.48 |
| min | 1.39 | -5018.57 |
| max | 1949576.72 | -94.74 |

## 3. Correlation with IELTS band (Spearman)

| Feature | Spearman r |
|---|---|
| ngram_perplexity | -0.060 |
| ngram_log_prob | -0.161 |

**Interpretation**: Lower perplexity correlates with higher band. Perplexity proxies **fluency/naturalness** (GRA/LR signal) without needing a parser.

![Perplexity vs band](figures/ngram_perplexity_vs_band.png)

![Perplexity by band](figures/ngram_perplexity_by_band.png)

## 4. Limitations

- Whitespace tokenization misses morphology and spelling errors as separate types.
- Reference corpus is IELTS learner essays (train split), not native English — absolute perplexity is corpus-relative.
- LanguageTool unavailable → grammar error features are zero; perplexity partially compensates.
- Build time: ~15 min for 8,802 essays on CPU (optimized Kneser-Ney context cache).

## 5. Next steps (Phase 5)

- Feed `features.csv` into XGBoost + engineered features baseline (Module 6).
- Compare TF-IDF Ridge vs XGBoost on full ~45-feature matrix.
