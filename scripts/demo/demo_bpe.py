# -*- coding: utf-8 -*-
"""
BPE (Byte Pair Encoding) Tokenizer demo step-by-step.
For presentation / oral defense.
"""
from collections import defaultdict

def get_stats(vocab):
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols)-1):
            pairs[symbols[i], symbols[i+1]] += freq
    return pairs

def merge_vocab(pair, v_in):
    v_out = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word in v_in:
        w_out = word.replace(bigram, replacement)
        v_out[w_out] = v_in[word]
    return v_out

def run_demo():
    print("==================================================")
    print("DEMO: Byte Pair Encoding (BPE) Step-by-Step")
    print("==================================================")

    # 1. Toy corpus vocabulary
    vocab = {
        'l o w e r </w>': 5,
        'l o w e s t </w>': 2,
        'n e w e r </w>': 6,
        'w i d e s t </w>': 3
    }
    
    print("\n[1] Từ điển ký tự ban đầu (Tần suất xuất hiện):")
    for w, freq in vocab.items():
        print(f"  - '{w}': {freq} lần")

    # 2. Tiến hành 5 bước merge cặp ký tự xuất hiện nhiều nhất
    num_merges = 5
    merges = []
    
    print("\n[2] Bắt đầu quá trình Merge BPE:")
    print("--------------------------------------------------")
    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        vocab = merge_vocab(best, vocab)
        merges.append(best)
        
        print(f"Bước {i+1}:")
        print(f"  - Thống kê các cặp ký tự kề nhau: {dict(list(pairs.items())[:6])}...")
        print(f"  - Cặp xuất hiện nhiều nhất: {best} ({pairs[best]} lần)")
        print(f"  => Tiến hành gộp: '{best[0]}' + '{best[1]}' -> '{best[0]+best[1]}'")
        print("  - Từ điển mới:")
        for w, freq in vocab.items():
            print(f"    * '{w}': {freq} lần")
        print()

    # 3. Kết quả bảng Merge
    print("[3] Bảng thứ tự Merge thu được:")
    print("--------------------------------------------------")
    for idx, pair in enumerate(merges):
        print(f"Merge #{idx+1}: {pair[0]} + {pair[1]} -> {pair[0]+pair[1]}")

if __name__ == "__main__":
    run_demo()
