# -*- coding: utf-8 -*-
"""
TF-IDF calculation by hand step-by-step.
For presentation / oral defense.
"""
import math

def run_demo():
    print("==================================================")
    print("DEMO: TF-IDF Step-by-Step Calculation")
    print("==================================================")

    # 1. Định nghĩa Corpus nhỏ
    documents = [
        "students write essays",
        "students write exams",
        "teachers read essays"
    ]
    
    print("\n[1] Tập văn bản mẫu (Corpus):")
    for idx, doc in enumerate(documents):
        print(f"  Doc {idx+1}: '{doc}'")

    # 2. Tokenize & tạo từ điển
    vocab = sorted(list(set([word for doc in documents for word in doc.split()])))
    print(f"\n[2] Từ điển từ vựng (Vocabulary): {vocab}")

    # 3. Tính Document Frequency (DF) & Inverse Document Frequency (IDF)
    # Công thức: IDF(t) = log( (N + 1) / (DF(t) + 1) ) + 1 (Chuẩn Scikit-Learn)
    N = len(documents)
    df = {}
    idf = {}
    
    for word in vocab:
        count = sum(1 for doc in documents if word in doc.split())
        df[word] = count
        # Công thức chuẩn của sklearn:
        idf[word] = math.log((N + 1) / (count + 1)) + 1

    print("\n[3] Tính DF và IDF (Theo công thức chuẩn của Scikit-Learn):")
    print("--------------------------------------------------")
    print("Công thức: IDF(t) = ln( (N + 1) / (DF(t) + 1) ) + 1")
    print(f"Với N = {N} (số tài liệu):")
    for word in vocab:
        print(f"  - Từ '{word}': DF = {df[word]}")
        print(f"    => IDF = ln( ({N} + 1) / ({df[word]} + 1) ) + 1 = ln( 4 / {df[word] + 1} ) + 1 = {idf[word]:.4f}")

    # 4. Tính TF và TF-IDF cho từng tài liệu
    print("\n[4] Tính TF-IDF cho tài liệu Doc 1 ('students write essays'):")
    print("--------------------------------------------------")
    doc1 = documents[0].split()
    tf_doc1 = {}
    tfidf_doc1 = {}
    
    for word in vocab:
        # TF = Tần số xuất hiện của từ trong Doc 1
        tf_doc1[word] = doc1.count(word)
        tfidf_doc1[word] = tf_doc1[word] * idf[word]

    print("Bước 1: Tính TF * IDF:")
    for word in vocab:
        if tf_doc1[word] > 0:
            print(f"  - Từ '{word}': TF = {tf_doc1[word]}, IDF = {idf[word]:.4f}")
            print(f"    => TF*IDF = {tf_doc1[word]} * {idf[word]:.4f} = {tfidf_doc1[word]:.4f}")

    # L2 Normalization (chuẩn L2)
    # L2_norm = tfidf / sqrt(sum(tfidf^2))
    sum_sq = sum(val**2 for val in tfidf_doc1.values())
    l2_norm = math.sqrt(sum_sq)
    
    print(f"\nBước 2: L2 Normalization (Chuẩn hóa vector về độ dài 1):")
    print(f"  - Tổng bình phương các trị số TF*IDF = {sum_sq:.4f}")
    print(f"  - Căn bậc hai (L2 Norm) = {l2_norm:.4f}")
    
    normalized_tfidf = {}
    for word in vocab:
        normalized_tfidf[word] = tfidf_doc1[word] / l2_norm
        print(f"  - Từ '{word}': Vector TF-IDF chuẩn hóa = {tfidf_doc1[word]:.4f} / {l2_norm:.4f} = {normalized_tfidf[word]:.4f}")

if __name__ == "__main__":
    run_demo()
