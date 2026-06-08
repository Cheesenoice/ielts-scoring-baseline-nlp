# -*- coding: utf-8 -*-
"""
Inference script to score a new IELTS essay using Ridge and XGBoost models.
For presentation / oral defense.
"""
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Thêm đường dẫn src vào python path
sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))

from ielts_essay_scoring.models.classical_training import load_model, _predict_xgb_pipeline
from ielts_essay_scoring.data.label_normalization import round_to_half
from ielts_essay_scoring.nlp.annotator import SpacyAnnotator
from ielts_essay_scoring.features.build_features import extract_all_features
from ielts_essay_scoring.lm.ngram_lm import NgramLanguageModel
from ielts_essay_scoring.embeddings.word2vec_trainer import load_keyed_vectors

def run_demo():
    print("==================================================")
    print("DEMO: Chấm điểm bài luận IELTS (Inference)")
    print("==================================================")

    # 1. Định nghĩa bài luận mẫu dự phòng
    default_prompt = "Some people think that universities should provide graduates with the knowledge and skills needed in the workplace. Others think that the true function of a university should be to give access to knowledge for its own sake, regardless of whether the course is useful to an employer."
    
    default_essay = (
        "In modern society, there is a growing debate about the role of universities. Some people believes "
        "that higher education should focus on practical skills for jobs. However, others think that "
        "universities should teach pure knowledge for interest. In my opinion, both of them are important "
        "because students need to get job but also want to learn something interesting.\n\n"
        "On the one hand, learning job skills is very useful. Many student go to university to get a good job. "
        "If university only teaches theory, students will find it difficult to work when they graduate. For example, "
        "computer science students must write code. Medical students must practice in hospital. Therefore, practical "
        "skills helps them a lot.\n\n"
        "On the other hand, accessing to knowledge is also great. People study science or history just because they "
        "like it. This helps human brain develop and makes people happy. It is not always about money and job.\n\n"
        "In conclusion, I think university should balance both sides. This is the best way to help students."
    )

    print("\n[Hỏi đáp tương tác]")
    user_prompt = input("Nhập Prompt câu hỏi (Nhấn Enter để dùng mặc định): ").strip()
    if not user_prompt:
        user_prompt = default_prompt
        print(f"-> Sử dụng Prompt mặc định: '{user_prompt[:80]}...'")

    print("\nNhập hoặc dán bài viết Essay của bạn (Nhấn Enter, gõ 'DONE' trên một dòng mới và Enter để hoàn tất):")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "DONE":
            break
        lines.append(line)
    user_essay = "\n".join(lines).strip()
    
    if not user_essay:
        user_essay = default_essay
        print("-> Không nhận được đầu vào. Sử dụng bài Essay mặc định.")

    print("\n--------------------------------------------------")
    print(f"Prompt hiện tại: {user_prompt[:120]}...")
    print(f"Essay đầu vào (Độ dài: {len(user_essay)} ký tự)")
    print("--------------------------------------------------")

    # 2. Khởi tạo các helper models
    print("\n[2] Khởi tạo bộ trích xuất đặc trưng NLP...")
    
    # Check if files exist
    lm_path = Path("data/processed/ngram_lm.pkl")
    kv_path = Path("data/processed/word2vec_ielts.kv")
    awl_path = Path("tests/fixtures/academic_word_list.txt")
    
    lm = NgramLanguageModel.load(lm_path) if lm_path.exists() else None
    kv = load_keyed_vectors(kv_path) if kv_path.exists() else None
    
    # Khởi tạo spaCy annotator
    try:
        annotator = SpacyAnnotator(enable_grammar=False)
        print("  - Khởi tạo spaCy NLP thành công!")
    except Exception as e:
        print(f"  - Lỗi khởi tạo spaCy: {e}")
        print("  - Vui lòng chạy lệnh: python -m spacy download en_core_web_sm")
        return

    # 3. Trích xuất đặc trưng
    print("\n[3] Tiến hành phân tích cấu trúc bài luận...")
    annotation = annotator.annotate_essay(user_essay, essay_id="demo_id")
    
    print(f"  - Số lượng từ: {annotation['word_count']}")
    print(f"  - Số lượng câu: {annotation['num_sentences']}")
    print(f"  - Các liên từ phát hiện (Discourse): {list(annotation['discourse_stats'].keys())[:5]}")
    
    feats = extract_all_features(
        prompt=user_prompt,
        essay=user_essay,
        annotation=annotation,
        lm=lm,
        awl_path=awl_path,
        kv=kv
    )
    print(f"  - Trích xuất tổng cộng: {len(feats)} đặc trưng.")

    # 4. Load Models & Dự đoán
    print("\n[4] Tải mô hình đã huấn luyện & chấm điểm...")
    print("--------------------------------------------------")
    
    ridge_path = Path("outputs/module06/ridge_model.joblib")
    xgb_path = Path("outputs/module06/xgb_model.joblib")

    # A. Chấm điểm bằng Ridge (TF-IDF + Ridge)
    if ridge_path.exists():
        ridge_pipeline, _ = load_model(ridge_path)
        ridge_pred_raw = ridge_pipeline.predict([user_essay])[0]
        ridge_score = round_to_half(ridge_pred_raw)
        print(f"  * Mô hình Ridge (TF-IDF):")
        print(f"    - Điểm dự đoán thô (raw): {ridge_pred_raw:.3f}")
        print(f"    => Điểm IELTS chuẩn hóa (rounded): {ridge_score}")
    else:
        print("  * Mô hình Ridge chưa được huấn luyện. Vui lòng chạy scripts/train_classical_baseline.py --model ridge")

    # B. Chấm điểm bằng XGBoost
    if xgb_path.exists():
        xgb_pipeline, metadata = load_model(xgb_path)
        feat_cols = metadata.get("feature_columns", [])
        
        # Sắp xếp các đặc trưng theo đúng thứ tự cột khi train
        feat_vector = [feats.get(col, 0.0) for col in feat_cols]
        feat_array = np.array([feat_vector], dtype=float)
        
        xgb_pred_raw = _predict_xgb_pipeline(xgb_pipeline, feat_array)[0]
        xgb_score = round_to_half(xgb_pred_raw)
        print(f"\n  * Mô hình XGBoost (Engineered Features):")
        print(f"    - Điểm dự đoán thô (raw): {xgb_pred_raw:.3f}")
        print(f"    => Điểm IELTS chuẩn hóa (rounded): {xgb_score}")
    else:
        print("\n  * Mô hình XGBoost chưa được huấn luyện. Vui lòng chạy scripts/train_classical_baseline.py --model xgb")

if __name__ == "__main__":
    run_demo()
