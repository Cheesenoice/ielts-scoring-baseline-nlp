# IELTS Writing Task 2 - Automated Essay Scoring (Classical NLP & ML Baseline)

Dự án xây dựng hệ thống chấm điểm tự động bài luận IELTS Writing Task 2 sử dụng các kỹ thuật trích xuất đặc trưng NLP cổ điển (Feature Engineering) kết hợp với các thuật toán học máy truyền thống (Ridge Regression, XGBoost).

Dự án này tập trung vào phần **Baseline và lý thuyết nền tảng NLP** để phục vụ việc học tập, thực hành và vấn đáp môn học.

---

## 📂 Cấu trúc thư mục dự án

```text
baseline/
├── configs/            # Cấu hình tham số mô hình (default.yaml)
├── data/
│   ├── raw/            # Dữ liệu gốc Hugging Face (chillies_hf_*) và reference corpus
│   └── processed/      # Dữ liệu sau khi làm sạch và trích xuất đặc trưng
├── outputs/            # Nơi lưu trữ trọng số mô hình đã huấn luyện (joblib)
├── reports/            # Tài liệu lý thuyết NLP và kết quả thử nghiệm (.md)
├── scripts/
│   ├── demo/           # Các script chạy mô phỏng thuật toán step-by-step phục vụ vấn đáp
│   └── *.py            # Các CLI script thực thi từng bước trong pipeline
├── src/
│   └── ielts_essay_scoring/ # Mã nguồn chính (data, embeddings, features, nlp, models)
├── tests/              # Bộ Unit tests kiểm thử tính đúng đắn của thuật toán
├── README.md           # Tài liệu hướng dẫn này
└── run_pipeline.ps1    # Kịch bản PowerShell chạy toàn bộ quy trình tự động
```

---

## 🛠️ Hướng dẫn cài đặt môi trường

Chạy các lệnh sau tại thư mục gốc `baseline/`:

```powershell
# 1. Khởi tạo môi trường ảo Python
python -m venv .venv

# 2. Kích hoạt môi trường ảo
# Trên Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Trên macOS/Linux:
source .venv/bin/activate

# 3. Cài đặt các thư viện cần thiết
pip install -e ".[dev,nlp,stats,ngram,embedding]"

# 4. Tải mô hình ngôn ngữ tiếng Anh của spaCy
python -m spacy download en_core_web_sm
```

---

## 🚀 Quy trình thực thi Pipeline (Từ đầu)

Để huấn luyện mô hình và đánh giá từ dữ liệu thô ban đầu, hãy thực thi lần lượt các lệnh sau:

### Bước 1: Chuẩn hóa & Chia dữ liệu
Làm sạch ký tự lạ, chuẩn hóa thang điểm IELTS về dạng half-band (0.0 - 9.0, bước nhảy 0.5) và chia tập dữ liệu tránh rò rỉ đề bài (group by prompt):
```powershell
python scripts/ingest_datasets.py --hf-path data/raw/chillies_hf_train.csv --output data/processed/essays_base.csv
```

### Bước 2: Huấn luyện N-gram Language Model
Huấn luyện mô hình ngôn ngữ 3-gram để tính toán độ hỗn loạn (Perplexity) của bài viết học sinh so với tiếng Anh chuẩn:
```powershell
python scripts/train_ngram_lm.py
```

### Bước 3: Huấn luyện Word2Vec Embeddings
Huấn luyện mô hình biểu diễn từ Word2Vec Skip-gram trên tập ngữ liệu IELTS:
```powershell
python scripts/train_word2vec.py
```

### Bước 4: Tạo nhãn cú pháp, ngữ pháp bằng thư viện
Chạy phân tích cú pháp, từ loại spaCy và đếm lỗi chính tả/ngữ pháp:
*(Thêm tham số `--no-grammar` nếu máy bạn chưa cài đặt Java/LanguageTool)*
```powershell
python scripts/annotate_essays.py
```

### Bước 5: Trích xuất đặc trưng NLP (Feature Engineering)
Trích xuất ~40 đặc trưng số học (độ dài, lỗi sai, độ đa dạng từ vựng, perplexity, từ nối...):
```powershell
python scripts/build_features.py --essays data/processed/essays_base.csv --output data/processed/features.csv
```

### Bước 6: Huấn luyện mô hình ML Baseline
Huấn luyện Ridge Regression và XGBoost Regressor sử dụng K-Fold Cross Validation:
```powershell
python scripts/train_classical_baseline.py --model ridge
python scripts/train_classical_baseline.py --model xgb
```

### Bước 7: Đánh giá mô hình trên tập Test
Đo lường độ chính xác sử dụng các chỉ số: MAE, RMSE, và QWK (Quadratic Weighted Kappa):
```powershell
python scripts/evaluate_classical_baseline.py --model-path outputs/module06/ridge_model.joblib --output-path outputs/module06/ridge_eval.json
python scripts/evaluate_classical_baseline.py --model-path outputs/module06/xgb_model.joblib --output-path outputs/module06/xgb_eval.json
```

---

## 🖥️ Hướng dẫn sử dụng Scripts Demo vấn đáp (`scripts/demo/`)

Các script này in ra chi tiết tính toán lý thuyết để bạn giải thích cơ chế hoạt động của thuật toán với giảng viên:

1. **Chấm điểm bài luận tương tác**: Cho phép nhập/dán bài viết mới và chạy chấm điểm trực quan:
   ```powershell
   python scripts/demo/demo_scoring.py
   ```
2. **Quy hoạch động Viterbi (POS Tagging)**: Xem cách tính ma trận Viterbi:
   ```powershell
   python scripts/demo/demo_hmm_viterbi.py
   ```
3. **Phân tích cú pháp Arc-Standard**: Xem diễn biến Stack, Buffer và các hành động SHIFT/REDUCE:
   ```powershell
   python scripts/demo/demo_arc_standard.py
   ```
4. **Byte Pair Encoding (BPE)**: Xem cách merge các cặp ký tự kề nhau:
   ```powershell
   python scripts/demo/demo_bpe.py
   ```
5. **Tính toán TF-IDF**: Cách tính TF, IDF chuẩn Scikit-Learn và chuẩn hóa L2 Norm:
   ```powershell
   python scripts/demo/demo_tfidf.py
   ```
6. **Word2Vec Skip-gram**: Xem cách tạo mẫu dương (Positive) và lấy mẫu âm (Negative Sampling):
   ```powershell
   python scripts/demo/demo_word2vec.py
   ```

---

## 💡 Tài liệu vấn đáp: Bản chất thuật toán Baseline

### 1. Tại sao Baseline phân biệt được "Bài tốt" và "Bài tệ"?
Baseline sử dụng bộ **Đặc trưng thủ công (Engineered Features)** để học sự tương quan:
* **Độ dài bài viết (Word Count)**: Tương quan thuận mạnh mẽ với điểm (học sinh viết quá ngắn $\to$ điểm thấp).
* **Mật độ lỗi sai (Error Rate)**: Bài viết kém thường có nhiều lỗi sai chính tả/ngữ pháp.
* **Độ phong phú từ vựng (Type-Token Ratio)**: Tỷ lệ từ độc bản giúp phân biệt bài dùng từ đơn điệu với bài dùng từ vựng phong phú.
* **Liên từ mạch lạc (Discourse Markers)**: Bài tốt dùng nhiều từ nối hợp lý như *however, furthermore, in conclusion*.

### 2. Giới hạn của Baseline - Tại sao điểm số dự đoán cụ thể lại có sai lệch?
* **Lỗi Co cụm trung bình (Regression to the Mean)**: Tập dữ liệu IELTS bị mất cân bằng lớp (đa số tập trung ở band 5.5 - 7.0). Thuật toán tối ưu hóa MAE/RMSE xu hướng dự đoán co về dải trung bình này để giảm lỗi, dẫn đến việc khó dự đoán đúng điểm cực trị (như band 3.5 hoặc 9.0).
* **Không hiểu ngữ nghĩa & Logic**: Baseline chỉ đếm từ hoặc so khớp từ khóa chính xác (TF-IDF). Nếu học sinh viết đúng cấu trúc, không sai ngữ pháp nhưng nội dung **lạc đề hoàn toàn** hoặc các câu ghép lại **vô nghĩa**, mô hình Baseline vẫn chấm điểm cao (vì word count nhiều, error rate thấp).
