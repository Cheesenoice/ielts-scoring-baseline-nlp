# Classical Baseline Results — Phase 5 (Module 6)

## 1. Setup

| Item | Value |
|---|---|
| Dataset | 8,802 essays (train=6805, val=839, test=1158) |
| CV | 5-fold stratified on train+val (7644 rows) |
| Models | TF-IDF+Ridge, TF-IDF+Ordinal LogReg (mord), XGBoost+features |
| Seed | 42 |
| Artifacts | `outputs/module06/` |

## 2. Results summary

| Model | CV QWK | CV MAE | Test QWK | Test MAE | Test exact | Test ±0.5 | Test ±1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ridge | 0.389 ± 0.010 | 0.999 | 0.357 | 1.016 | 0.112 | 0.408 | 0.672 |
| ordinal | 0.427 ± 0.010 | 1.008 | 0.387 | 1.036 | 0.140 | 0.410 | 0.661 |
| xgb | 0.544 ± 0.010 | 0.917 | 0.485 | 0.935 | 0.131 | 0.417 | 0.712 |

> **XGBoost** dùng `features.csv` sau Phase 6 back-fill (embedding + sentence sim Word2Vec). Ridge/Ordinal không đổi (không dùng `features.csv`).

![Test QWK comparison](figures/classical_baselines_qwk.png)

**Key findings:**
- **XGBoost** beats TF-IDF baselines on test QWK (**0.485** vs Ridge 0.357).
- **Ordinal LogReg** beats Ridge (0.387 vs 0.357) — ordinal-aware training helps.
- Ridge is the zero-GPU sanity-check baseline.

## 3. XGBoost — trước vs sau back-fill embedding (2026-06-03)

| Metric | Trước back-fill (stub `embedding_*` = 0, Jaccard sentence sim) | Sau back-fill |
|---|---:|---:|
| CV QWK | 0.541 | **0.544** |
| Test QWK | **0.503** | 0.485 |
| Test MAE | 0.926 | 0.935 |

**Diễn giải:** CV hơi tốt; test QWK giảm nhẹ. Embedding features có Spearman r rất thấp với band (~0.02–0.09); `sentence_to_sentence_similarity` sau back-fill gần 0.86 cho hầu hết essay → ít phân biệt band. Bar cho Phase 7+ vẫn ~**0.50 test QWK** (lần chạy tốt nhất trước back-fill: 0.503).

## 4. XGBoost feature importance (top 10, sau back-fill)

| Rank | Feature | Importance |
|---|---|---:|
| 1 | `word_count` | 0.2109 |
| 2 | `paragraph_count` | 0.1086 |
| 3 | `example_marker_count` | 0.0777 |
| 4 | `discourse_unique_count` | 0.0721 |
| 5 | `has_conclusion` | 0.0609 |
| 6 | `hapax_ratio` | 0.0249 |
| 7 | `content_function_ratio` | 0.0213 |
| 8 | `avg_paragraph_length` | 0.0196 |
| 9 | `comma_count` | 0.0186 |
| 10 | `unique_word_count` | 0.0183 |

Embedding trong XGBoost: `sentence_to_sentence_similarity` 0.013, `embedding_cosine_sim` 0.013, `embedding_prompt_coverage` ~0.

![XGBoost feature importance](figures/xgb_feature_importance_top20.png)

## 5. Per-band MAE (XGBoost, test split)

| Band | MAE |
|---|---:|
| 3.5 | 0.635 |
| 4.0 | 1.375 |
| 4.5 | 1.293 |
| 5.0 | 1.111 |
| 5.5 | 0.752 |
| 6.0 | 0.504 |
| 6.5 | 0.399 |
| 7.0 | 0.714 |
| 7.5 | 1.058 |
| 8.0 | 1.447 |
| 8.5 | 1.952 |
| 9.0 | 2.333 |

Hardest band to predict: **9.0** (MAE=2.333).

## 6. Limitations & next steps

- Ordinal model uses TF-IDF max_features=5000 (mord segfaults at 20k on this hardware).
- LanguageTool grammar features are zero → XGBoost relies on POS/dep/discourse + LM perplexity.
- Phase 7–9 neural models should beat XGBoost test QWK ~0.50.
