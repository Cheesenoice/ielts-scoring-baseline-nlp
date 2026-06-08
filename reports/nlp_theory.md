	# NLP Theory — From-Scratch Algorithms (Phase 3)

Tài liệu này là nguồn math + intuition cho các thuật toán core NLP được implement from-scratch trong Phase 3. Mỗi thuật toán có (a) code library path (Phase 2), (b) from-scratch path (Phase 3), (c) write-up tại đây.

---

## 1. Hidden Markov Model (HMM) cho POS Tagging

### 1.1. Bài toán

Cho câu gồm các từ $w_1, w_2, \ldots, w_T$, gán nhãn POS $t_1, \ldots, t_T$ sao cho xác suất posterior lớn nhất:

$$\hat{\mathbf{t}} = \arg\max_{\mathbf{t}} P(\mathbf{t} \mid \mathbf{w})$$

Áp dụng Bayes và bỏ mẫu số (vì $\mathbf{w}$ cố định khi decode):

$$\hat{\mathbf{t}} = \arg\max_{\mathbf{t}} P(\mathbf{w} \mid \mathbf{t}) \, P(\mathbf{t})$$

### 1.2. Giả định Markov (bigram tag model)

Xác suất chuỗi tag được factorize:

$$P(\mathbf{t}) = P(t_1) \prod_{i=2}^{T} P(t_i \mid t_{i-1})$$

Xác suất phát xạ (emission):

$$P(\mathbf{w} \mid \mathbf{t}) = \prod_{i=1}^{T} P(w_i \mid t_i)$$

HMM POS tagger coi mỗi tag là **trạng thái ẩn**, mỗi từ là **quan sát**. Ma trận chuyển trạng thái = $P(t_i \mid t_{i-1})$, ma trận phát xạ = $P(w_i \mid t_i)$.

### 1.3. Smoothing

Trên corpus nhỏ (10 câu IELTS fixture), nhiều cặp (tag, word) chưa thấy → xác suất 0 → Viterbi gãy. Dùng **add-one smoothing (Laplace)**:

$$P(w \mid t) = \frac{\text{count}(t, w) + 1}{\text{count}(t) + |V| + 1}$$

tương tự cho transition. Từ ngoài từ vựng map vào bucket `<UNK>`.

### 1.4. Intuition cho IELTS

- Tag `NOUN`/`VERB`/`ADJ` ratio là proxy cho register học thuật (Module 5 features).
- HMM **không** hiểu ngữ cảnh dài — chỉ nhìn tag trước + từ hiện tại. Learner English ("many student") sẽ bị tag sai `NOUN` thay vì phát hiện lỗi agreement — đúng với thực tế spaCy cũng khó trên learner text.
- Phase 2 dùng spaCy (neural); notebook 01 chứng minh baseline generative để **defend** trước cô: "Em hiểu Viterbi DP, không chỉ gọi API."

**Implementation:** `src/ielts_essay_scoring/nlp/hmm_viterbi.py`  
**Notebook:** `notebooks/01_hmm_viterbi_pos.ipynb`

---

## 2. Viterbi Decoding

### 2.1. Dynamic Programming

Define $V[t, s]$ = log xác suất cao nhất của prefix $w_1..w_t$ kết thúc ở tag $s$:

$$V[t, s] = \max_{s'} \left( V[t-1, s'] + \log P(s \mid s') + \log P(w_t \mid s) \right)$$

Khởi tạo: $V[1, s] = \log P(s \mid \text{START}) + \log P(w_1 \mid s)$.

Backpointer $\text{bp}[t, s] = \arg\max_{s'} (\ldots)$ để trace path.

### 2.2. Log-space

Nhân nhiều xác suất $<1$ → underflow float64. Cộng log-prob thay vì nhân prob. $\log(ab) = \log a + \log b$.

### 2.3. Complexity

$O(T \cdot |S|^2)$ với $|S|$ = số POS tags (~12–45 tùy tagset). Trên câu 30 từ, $|S|=12$ → ~10k phép/so sánh — CPU tức thì.

### 2.4. Textbook example (J&M Ch.8)

States `R`/`S` (Rainy/Sunny), observations `walk/shop/clean`. Viterbi path cho `[walk, shop, clean]` là `[S, R, R]` — verified trong `tests/test_hmm_viterbi.py`.

**Intuition:** Viterbi là **shortest path trong DAG** (trellis): mỗi cột là thời điểm, mỗi hàng là state, cạnh weighted bởi transition+emission.

---

## 3. Arc-Standard Dependency Parsing

### 3.1. Cấu hình

$(\sigma, \beta, A)$:
- $\sigma$ (stack): các token đang xử lý, luôn bắt đầu bằng ROOT (index 0).
- $\beta$ (buffer): input còn lại.
- $A$: tập arc $(h, d, \ell)$ — head $h$, dependent $d$, label $\ell$.

### 3.2. Ba transition

| Transition | Precondition | Effect |
|---|---|---|
| **SHIFT** | $\beta \neq \emptyset$ | push $\beta[0]$ lên $\sigma$, advance buffer |
| **LEFT-ARC$_\ell$** | $|\sigma| \geq 2$ | arc $(\beta[0] \rightarrow \sigma[-1])_\ell$, pop $\sigma[-1]$ |
| **RIGHT-ARC$_\ell$** | $|\sigma| \geq 1$ | arc $(\sigma[-1] \rightarrow \beta[0])_\ell$, pop $\sigma[-1]$, push $\beta[0]$ |

Terminal: $\sigma = [\text{ROOT}]$, $\beta = \emptyset$.

### 3.3. Projectivity

Arc-standard chỉ parse được cây **projective** (không có arc chéo). Câu IELTS phức tạp ("Although X, Y") có thể non-projective → spaCy dùng hệ phức tạp hơn (arc-hybrid / arc-eager).

Phase 3 dùng **BFS oracle** trên cây ≤6 token để tìm chuỗi transition tái tạo gold tree — phục vụ demo và unit test, không phải production parser.

### 3.4. Intuition cho IELTS / GRA

- **Tree depth** = số edge từ token lên ROOT → proxy độ phức tạp cú pháp.
- **Subordinate clauses** (`advcl`, `ccomp`, `relcl` deps) → GRA band cao nếu dùng đúng.
- Phase 2 `dependency.py` extract các feature này từ spaCy tree; notebook 06 trace **từng bước SHIFT/ARC** để giải thích trước hội đồng.

**Implementation:** `src/ielts_essay_scoring/nlp/arc_standard_parser.py`  
**Notebook:** `notebooks/06_arc_standard_parser.ipynb`

---

## 4. Byte-Pair Encoding (BPE)

### 4.1. Motivation

Word-level vocabulary không scale (hàng trăm nghìn types), OOV ("biodiversity", "unhappiness") thành `<UNK>`. BPE học merge subword từ character level → mọi từ mới decompose được từ pieces đã thấy.

### 4.2. Algorithm (Sennrich et al., 2016)

1. Split mỗi word thành ký tự + marker kết thúc từ `</w>`.
2. Đếm frequency mọi cặp symbol liền kề (weighted by word frequency).
3. Merge cặp frequency cao nhất thành symbol mới; tie-break lexicographic.
4. Lặp $N$ lần.

Tokenize word mới: áp dụng merges **theo thứ tự đã học** (longest applicable first vì merge list ordered).

### 4.3. Toy corpus canonical

Corpus: `lower`, `lowest`, `newer`, `widest`.

Merge đầu tiên: `(w, e)` — xuất hiện 3 lần (trong lower, lowest, newer). Verified bit-exact trong `tests/test_bpe.py`.

### 4.4. Intuition cho IELTS

- Learner misspell `enviroment` → BPE vẫn có thể match `enviro` + `ment` thay vì UNK.
- Transformer Phase 9 (RoBERTa) dùng BPE variant (Byte-Level BPE / WordPiece tương tự). Hiểu BPE = hiểu tại sao `"don't"` thành `"do" + "n't"` hoặc `"don" + "'t"`.
- BPE **không** hiểu nghĩa — chỉ compression. Semantic do embedding/transformer xử lý (Phase 6–9).

**Implementation:** `src/ielts_essay_scoring/lm/bpe.py`  
**Notebook:** `notebooks/04_bpe_tokenization.ipynb`

---

## 5. Defense checklist (Phase 3)

| Algorithm | From-scratch file | Unit test | Notebook verify |
|---|---|---|---|
| HMM + Viterbi | `nlp/hmm_viterbi.py` | `test_hmm_viterbi.py` | vs spaCy POS |
| Arc-standard | `nlp/arc_standard_parser.py` | `test_arc_standard_parser.py` | UAS on fixtures |
| BPE | `lm/bpe.py` | `test_bpe.py` | vs `tokenizers` (optional) |

Tất cả tests chạy CPU, không network, <5 giây.
