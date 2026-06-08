# -*- coding: utf-8 -*-
"""
HMM Viterbi POS Tagging step-by-step calculation trace.
For presentation / oral defense.
"""

def run_demo():
    print("==================================================")
    print("DEMO: HMM & Viterbi POS Tagging Step-by-Step")
    print("==================================================")

    # 1. Định nghĩa HMM parameters
    states = ["Noun (Danh từ)", "Verb (Động từ)"]
    vocab = ["student", "study"]
    
    # Pi (Xác suất khởi tạo)
    pi = {"Noun (Danh từ)": 0.8, "Verb (Động từ)": 0.2}
    
    # Transition matrix A (Xác suất chuyển trạng thái)
    # A[i][j] = P(state_j | state_i)
    A = {
        "Noun (Danh từ)": {"Noun (Danh từ)": 0.3, "Verb (Động từ)": 0.7},
        "Verb (Động từ)": {"Noun (Danh từ)": 0.6, "Verb (Động từ)": 0.4}
    }
    
    # Emission matrix B (Xác suất phát xạ từ)
    # B[i][word] = P(word | state_i)
    B = {
        "Noun (Danh từ)": {"student": 0.9, "study": 0.1},
        "Verb (Động từ)": {"student": 0.0, "study": 1.0}
    }

    print("\n[1] HMM Parameters:")
    print(f"- Trạng thái (States): {states}")
    print(f"- Xác suất khởi tạo (Pi): {pi}")
    print("- Ma trận chuyển trạng thái (A):")
    for s_from, targets in A.items():
        for s_to, p in targets.items():
            print(f"  P({s_to} | {s_from}) = {p}")
            
    print("- Ma trận phát xạ từ (B):")
    for s, words in B.items():
        for w, p in words.items():
            print(f"  P('{w}' | {s}) = {p}")

    # 2. Câu đầu vào
    sentence = ["student", "study"]
    print(f"\n[2] Câu đầu vào: {' '.join(sentence)}")

    # 3. Chạy thuật toán Viterbi bằng tay & hiển thị từng bước tính toán
    # T = 0: "student"
    print("\n[3] Viterbi Tracing:")
    print("--------------------------------------------------")
    print("Bước t = 0: Từ = 'student'")
    
    viterbi = [{} for _ in range(len(sentence))]
    backpointer = [{} for _ in range(len(sentence))]
    
    for s in states:
        p_init = pi[s]
        p_emit = B[s].get("student", 0.0)
        viterbi[0][s] = p_init * p_emit
        backpointer[0][s] = None
        print(f"  V_0({s}) = Pi({s}) * B({s}|'student')")
        print(f"           = {p_init} * {p_emit} = {viterbi[0][s]:.4f}")

    # T = 1: "study"
    print("\nBước t = 1: Từ = 'study'")
    for s in states:
        viterbi[1][s] = -1
        best_prev = None
        print(f"  Tính V_1({s}):")
        for prev_s in states:
            trans_p = A[prev_s][s]
            emit_p = B[s].get("study", 0.0)
            score = viterbi[0][prev_s] * trans_p * emit_p
            print(f"    - Đi từ {prev_s}: V_0({prev_s}) * A({prev_s}->{s}) * B({s}|'study')")
            print(f"      = {viterbi[0][prev_s]:.4f} * {trans_p} * {emit_p} = {score:.4f}")
            if score > viterbi[1][s]:
                viterbi[1][s] = score
                best_prev = prev_s
        backpointer[1][s] = best_prev
        print(f"    => Giá trị lớn nhất: V_1({s}) = {viterbi[1][s]:.4f} (đi từ {best_prev})")

    # 4. Tìm đường đi tốt nhất (Backtracking)
    best_path = []
    # Lấy trạng thái cuối cùng tốt nhất
    best_final_state = max(viterbi[-1], key=viterbi[-1].get)
    best_path.append(best_final_state)
    
    # Traceback
    curr = best_final_state
    for t in range(len(sentence) - 1, 0, -1):
        curr = backpointer[t][curr]
        best_path.insert(0, curr)

    print("\n[4] Kết quả tìm đường đi tối ưu (Backtracking):")
    print("--------------------------------------------------")
    for t, word in enumerate(sentence):
        print(f"Từ: '{word}' -> Nhãn dự đoán: {best_path[t]}")

if __name__ == "__main__":
    run_demo()
