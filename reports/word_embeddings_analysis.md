# Word Embeddings Analysis — Phase 6 (Module 7)

## 1. Word2Vec training stats

| Item | Value |
|---|---|
| Artifact | `data/processed/word2vec_ielts.kv` |
| Vocab size | 12,785 |
| Vector size | 300 |
| Train corpus | 6,805 essays (train split only) |
| Algorithm | Skip-gram + negative sampling (Gensim) |
| Test OOV rate | 1.2% |

## 2. Nearest neighbors (IELTS Word2Vec)

**school** → schools (0.72), academy (0.69), secondary (0.65), academies (0.64), seminary (0.64)

**essay** → eassy (0.66), discuss (0.66), passage (0.66), outline (0.66), discourse (0.66)

## 3. Analogy task (built-in set, top-5)

Accuracy: **16.7%** (1/6)

| a − b + c ≈ ? | Expected | Predicted | OK |
|---|---|---|---|
| paris − france + tokyo | japan | qaboos | ✗ |
| king − man + woman | queen | childbirth | ✗ |
| big − bigger + small | smaller | accepting | ✓ |
| good − better + bad | worse | terrible | ✗ |
| student − school + patient | hospital | offend | ✗ |
| computer − keyboard + phone | screen | — | ✗ |

> IELTS-trained Word2Vec is small-vocab; analogy accuracy is lower than GloVe. Production semantic features can swap in GloVe via `scripts/load_glove.py`.

## 4. Embedding baseline vs TF-IDF Ridge (test split)

| Model | QWK | MAE | Exact |
|---|---:|---:|---:|
| TF-IDF + Ridge (Module 6) | 0.357 | 1.016 | 0.112 |
| Mean-pool Word2Vec + Ridge | 0.225 | 1.097 | 0.118 |

## 5. t-SNE visualization

![t-SNE top 200 words](../outputs/module07/tsne_top200.png)

Academic/topic words (education, government, technology) tend to cluster separately from function-word regions when trained on learner essays.

## 6. Phase 4 back-fill

**Done (2026-06-03):** `scripts/build_features.py` with `word2vec_ielts.kv` — 8,802 rows updated.

| Feature | Nonzero | Spearman r vs band |
|---|---|---|
| `embedding_cosine_sim` | 8,802/8,802 | +0.023 |
| `embedding_prompt_coverage` | 8,801/8,802 | +0.091 |
| `sentence_to_sentence_similarity` | 8,788/8,802 | +0.014 (Word2Vec cosine; Jaccard trước đó ~0.09) |

## 7. XGBoost re-train sau back-fill

`python scripts/train_classical_baseline.py --model xgb --cv 5`

| Metric | Trước back-fill | Sau back-fill |
|---|---:|---:|
| CV QWK | 0.541 | 0.544 |
| Test QWK | **0.503** | 0.485 |
| Test MAE | 0.926 | 0.935 |

Chi tiết: `reports/classical_baseline_results.md` §3. Kết luận: back-fill đúng pipeline; **không cải thiện rõ test QWK** — phù hợp corpus Word2Vec nhỏ.
