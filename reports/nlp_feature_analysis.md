# NLP Feature Analysis — Phase 2 (Library Path)

Tài liệu này tổng hợp các quan sát thu được từ pipeline annotation Phase 2 (spaCy `en_core_web_sm` + curated discourse markers, không có LanguageTool). Đây là **đường library-based** dùng cho extract feature production; đường **from-scratch** (HMM POS, arc-standard parser, BPE) thuộc Phase 3.

## 1. Tóm tắt pipeline

```text
data/processed/essays_base.csv  (8,802 essays)
      ↓
scripts/annotate_essays.py
      ↓
data/annotations/essays_annotated.jsonl  (8,802 records)
      ↓
data/annotations/essays_features_phase2.csv  (8,802 rows × 29 features)
```

Mỗi record annotated chứa:

- `id, word_count, num_sentences, sentences[]`
- `pos_stats` — phân bố UPOS, đếm modal, đếm nominalization, content/function ratio.
- `dep_stats` — `max_tree_depth`, `avg_tree_depth`, subordinate/relative/passive/coordination/modal counts, `complex_sentence_ratio`.
- `discourse_stats` — 8 chức năng cohesive device, total/unique/density.
- `grammar_stats` — LanguageTool errors (đang `available=False` vì Java chưa được setup).

Throughput: **26.2 essays/sec** trên CPU (Apple Silicon M-series, no Java).

Tổng thời gian annotation: **5 phút 36 giây** cho 8,802 essays.

## 2. Hai bugs đã sửa trong Phase 2

| Bug | Phát hiện | Sửa |
|---|---|---|
| `token_depth` trả về sai (mọi token cùng giá trị) | Test đầu trên essay band 7.5: `max_depth=2` dù câu có nhiều mệnh đề lồng nhau | Đổi check root từ `head is not current` (Python identity, không work với spaCy vì property trả wrapper mới mỗi lần) sang `head.i == current.i` (so sánh chỉ số trong doc) — fix trong `src/.../nlp/dependency.py` |
| `_stable_id` collisions | Phase 1 hash chỉ `prompt[:100] + essay[:200]`; merge `annotations ↔ essays_base` ra 8,870 dòng (dư 68) | Đổi sang hash full content; 0 collisions trên 8,802 essays; thêm test regression `test_stable_id_no_collisions.py` |

Hai bug này không thể phát hiện được nếu chỉ ingest và build features; phải tới khi annotate full dataset + cross-check mới thấy. Đây là lý do cô khó muốn thấy **pipeline đầu cuối**, không phải code rời rạc.

## 3. Top features tương quan với IELTS band (Pearson r)

![NLP features vs band](figures/nlp_features_correlation.png)

| Rank | Feature | Pearson r với band | Diễn giải IELTS rubric |
|---|---|---|---|
| 1 | `discourse_unique` | **+0.370** | Số marker **khác nhau** — đo "range of cohesive devices" trong CC |
| 2 | `discourse_total` | +0.313 | Tổng marker — đo "use of cohesive devices" |
| 3 | `word_count` | +0.311 | Essay dài hơn = thường band cao hơn (đủ 250 từ trở lên) |
| 4 | `disc_example` | +0.261 | Marker ví dụ: "for example", "for instance" — TR rubric "supporting ideas" |
| 5 | `disc_conclusion` | +0.244 | Marker kết luận: "in conclusion", "to sum up" — CC rubric "logical paragraphing" |
| 6 | `discourse_density` | +0.191 | Marker / 100 từ |
| 7 | `num_sentences` | +0.190 | Tương quan tự nhiên với word_count |
| 8 | `disc_cause_effect` | +0.155 | "therefore", "as a result" |
| 9 | `disc_contrast` | +0.142 | "however", "on the other hand" |
| 10 | `modal_count` | +0.139 | Modal verbs (can, could, should, may, might) — hedging, được thưởng trong CC và TR |
| 11 | `num_passive` | +0.124 | Passive voice — formal register, marker của academic English |
| 12 | `complex_sentence_ratio` | +0.085 | Tỉ lệ câu có ≥ 1 mệnh đề phụ thuộc |
| 13 | `max_tree_depth` | +0.084 | Độ sâu cây dependency lớn nhất |

### 3.1. Features có r ≈ 0 (đáng chú ý)

| Feature | r | Nhận định |
|---|---|---|
| `avg_sentence_length` | -0.001 | Chiều dài câu trung bình **không discriminate** giữa các band — band 3.5 cũng viết câu dài (nhưng sai), band 9.0 viết câu **ngắn rõ** |
| `subordinate_per_sentence` | -0.012 | Số mệnh đề phụ thuộc/câu **không discriminate** — học viên band thấp cũng cố viết complex sentences nhưng làm sai |
| `verb_ratio` | -0.019 | POS distribution gần như identical across bands |
| `disc_concession` | +0.017 | Marker nhượng bộ ("admittedly", "of course") quá hiếm để có signal |

**Bài học**: Pure-syntax features (chiều dài câu, độ sâu cây, số mệnh đề phụ thuộc) **không đủ** để chấm IELTS. Tín hiệu mạnh nhất nằm ở **discourse markers** — đúng với rubric IELTS chú trọng "range of cohesive devices" trong tiêu chí Coherence and Cohesion (CC).

Đây cũng là motivation cho:

- Phase 4: thêm n-gram LM perplexity feature (đo fluency, không cần parser chính xác).
- Phase 5: TF-IDF classical baseline (lexical signals, không cần syntax).
- Phase 6+: word embeddings + transformer để capture semantic, không phụ thuộc syntax brittle của learner English.

## 4. Features theo band (boxplots)

![NLP features by band](figures/nlp_features_by_band.png)

Quan sát chính từ boxplots:

1. **`avg_sentence_length`**: median ≈ 24 từ across mọi band — không tách được.
2. **`avg_tree_depth`**: tăng nhẹ từ band 3.5 (5.6) đến band 7-8 (6.0), sau đó giảm ở band 9.0 (5.8). Band cao **không** dùng cây sâu hơn — họ dùng cây vừa phải nhưng **chính xác**.
3. **`subordinate_per_sentence`**: median ≈ 1.4 across mọi band — học viên ở mọi level đều cố viết complex sentences.
4. **`nominalization_ratio`**: tăng đều từ 4.2% (band 3.5) đến 5.0% (band 9.0) — academic register dần thiết lập.
5. **`discourse_density`** (markers / 100 từ): tăng từ 2.78 (band 3.5) đến 3.74 (band 8.5) — tín hiệu rõ ràng nhất.
6. **`discourse_unique`**: từ 4.5 markers/essay (band 3.5) đến **10.6 markers/essay** (band 9.0) — gấp **2.4x**. Đây là feature mạnh nhất.

## 5. Giải thích thuật toán (cho phần defense)

### 5.1. POS tagging (spaCy = neural transition-based)

`en_core_web_sm` dùng một **transition-based parser + tagger** train cùng nhau. Với mỗi token, mô hình dự đoán nhãn UPOS (NOUN, VERB, ...) và Penn Treebank fine tag (NN, VBZ, MD, ...). Trong Phase 3 ta sẽ implement **HMM/Viterbi tagger** from scratch để đối chiếu accuracy và explain bản chất.

### 5.2. Dependency parsing (arc-eager / arc-standard)

spaCy dùng `parser` component (transition-based) sản xuất head + dep label cho mỗi token. Trong Phase 3 ta sẽ implement **arc-standard parser** trên synthetic data để giải thích cơ chế shift/left-arc/right-arc.

**Token depth algorithm** (chúng ta tự viết): với mỗi token, lặp `current = current.head` đến khi gặp ROOT (`head.i == current.i`). Đếm số edge. Đây là DFS đơn giản, complexity O(depth) ≤ O(n).

### 5.3. Discourse marker detection (regex priority matching)

Bài toán: tìm tất cả marker không overlap, ưu tiên match dài nhất ("on the other hand" trước "on").

Algorithm:

1. Sort marker theo độ dài giảm dần.
2. Build một regex `(longest|...|shortest)` với word boundary `(?<![A-Za-z])` và `(?![A-Za-z])`.
3. `re.finditer` trả về match không overlap, ưu tiên alternative đầu (= dài nhất).
4. Map mỗi marker về chức năng (8 categories).

Complexity: O(n × m) với n = length text, m = số markers. Trong implementation 50+ markers chỉ tốn 1 regex compilation.

### 5.4. Tại sao bỏ stemming + stopword removal

AGENTS.md nói rõ:

> Excluded NLP techniques. Do not implement as core project features: stemming, stopword removal, sentiment analysis, aggressive grammar/spelling correction.

Lý do cụ thể cho IELTS scoring:

- **Stopwords** (the, a, in, of, ...) chiếm 40-50% từ. Trong IELTS, dùng stopwords đúng cách là **chính dấu hiệu của band cao**. Bỏ stopwords = mất signal.
- **Stemming** (running → run) phá hủy thông tin morphology (tense, agreement). GRA rubric đánh giá đúng những thứ này.
- **Sentiment analysis** không liên quan tới TR/CC/LR/GRA.

## 6. Tiếp theo

- **Phase 3**: Notebook from-scratch cho HMM POS + arc-standard parser + BPE tokenizer (lý do cô khó hỏi).
- **Phase 4**: Thêm n-gram LM perplexity + clause-based GRA features từ annotation hiện tại.
- **Phase 5**: TF-IDF + Ridge / Ordinal Logistic Regression baseline — sẽ là baseline đối chứng cho mọi model deep sau này.

LanguageTool grammar errors có thể được thêm vào sau khi cài Java (`brew install openjdk`). Hiện `grammar_stats.available = False`, các feature grammar đếm = 0 — báo cáo này không nói gì về grammar features cho tới khi LT chạy.
---

## 7. Phase 4 — Extended feature matrix (`features.csv`)

Pipeline:

```text
essays_base.csv + essays_annotated.jsonl + ngram_lm.pkl
      ↓
scripts/build_features.py
      ↓
data/processed/features.csv  (8802 rows × 45 features + metadata)
```

![Phase 4 feature correlations](figures/phase4_features_correlation.png)

### Top 10 Spearman correlations with band (Phase 4 full matrix)

| Rank | Feature | Spearman r |
|---|---|---|
| 16 | `discourse_unique_count` | **+0.335** |
| 21 | `unique_lemma_count` | **+0.299** |
| 20 | `unique_word_count` | **+0.299** |
| 18 | `transition_diversity` | **+0.294** |
| 15 | `discourse_marker_count` | **+0.287** |
| 13 | `has_conclusion` | **+0.273** |
| 11 | `example_marker_count` | **+0.268** |
| 1 | `word_count` | **+0.264** |
| 8 | `comma_count` | **+0.253** |
| 14 | `avg_paragraph_length` | **+0.229** |

**New signals vs Phase 2-only features**:
- `ngram_perplexity` (r=-0.060) — fluency proxy from trigram LM.
- Lexical features (`academic_word_ratio`, `hapax_ratio`, `rare_word_ratio`) capture LR range.
- TR markers (`example_marker_count`, `has_conclusion`) align with rubric structure.

See also: `reports/ngram_lm_analysis.md` for LM training details and perplexity plots.
