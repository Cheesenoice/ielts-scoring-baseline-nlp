# -*- coding: utf-8 -*-
"""
Word2Vec Skip-gram context window & Negative Sampling generator trace.
For presentation / oral defense.
"""
import random

def run_demo():
    print("==================================================")
    print("DEMO: Word2Vec Skip-gram & Negative Sampling")
    print("==================================================")

    # 1. Định nghĩa câu mẫu và từ điển
    sentence = ["students", "write", "essays", "for", "school"]
    vocab = sorted(list(set(sentence)))
    
    print(f"\n[1] Câu mẫu: {' '.join(sentence)}")
    print(f"- Từ điển từ vựng (Vocabulary): {vocab}")

    # 2. Tạo cặp Context với Cửa sổ (Window Size = 2)
    window_size = 2
    print(f"\n[2] Tạo các cặp Skip-gram (Cửa sổ ngữ cảnh window_size = {window_size}):")
    print("--------------------------------------------------")
    print("Mục tiêu: Với mỗi từ trung tâm, tìm các từ ngữ cảnh nằm trong khoảng cách <= window_size")
    
    pos_pairs = []
    for center_idx, center_word in enumerate(sentence):
        # Xác định phạm vi cửa sổ
        start = max(0, center_idx - window_size)
        end = min(len(sentence), center_idx + window_size + 1)
        
        contexts = []
        for context_idx in range(start, end):
            if context_idx != center_idx:
                contexts.append(sentence[context_idx])
                pos_pairs.append((center_word, sentence[context_idx]))
        print(f"  - Từ trung tâm (Center): '{center_word}' at index {center_idx}")
        print(f"    => Từ ngữ cảnh (Contexts): {contexts}")

    # 3. Tạo mẫu âm (Negative Sampling)
    print("\n[3] Minh họa lấy mẫu âm (Negative Sampling):")
    print("--------------------------------------------------")
    print("Quy tắc: Với mỗi cặp mẫu dương (Center, Context), ta chọn ngẫu nhiên K từ nằm ngoài cửa sổ ngữ cảnh làm mẫu âm.")
    print("Để nhãn huấn luyện: Mẫu dương = 1, Mẫu âm = 0.")
    
    # Số lượng mẫu âm K = 2
    K = 2
    random.seed(42)  # Cố định ngẫu nhiên để demo ổn định
    
    # Lấy ngẫu nhiên 3 cặp mẫu dương để demo
    sample_pos = pos_pairs[:3]
    for center, context in sample_pos:
        print(f"\n* Cặp mẫu dương (Positive Pair): Center='{center}', Context='{context}' -> Nhãn (Label) = 1")
        
        # Lấy mẫu âm từ các từ trong từ điển KHÔNG PHẢI là context
        neg_candidates = [word for word in vocab if word != center and word != context]
        neg_samples = random.sample(neg_candidates, K)
        
        for neg in neg_samples:
            print(f"  => Cặp mẫu âm sinh ra (Negative Pair): Center='{center}', Negative='{neg}' -> Nhãn (Label) = 0")

if __name__ == "__main__":
    run_demo()
