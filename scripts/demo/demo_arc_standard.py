# -*- coding: utf-8 -*-
"""
Arc-Standard transition-based parser trace.
For presentation / oral defense.
"""

def run_demo():
    print("==================================================")
    print("DEMO: Arc-Standard Shift-Reduce Parser Tracing")
    print("==================================================")

    # Đầu vào
    sentence = ["ROOT", "students", "write", "essays"]
    # ROOT ở chỉ mục 0, các từ còn lại 1, 2, 3
    
    # Khởi tạo Stack và Buffer
    stack = [0]  # ROOT
    buffer = [1, 2, 3] # [students, write, essays]
    relations = []

    print("\n[1] Khởi tạo:")
    print(f"Stack: {['ROOT']}")
    print(f"Buffer: {['students', 'write', 'essays']}")
    print("--------------------------------------------------")

    # Các từ tương ứng
    words = {0: "ROOT", 1: "students", 2: "write", 3: "essays"}

    # Định nghĩa quan hệ đúng làm mục tiêu (Gold dependencies)
    # write -> nsubj -> students
    # write -> dobj -> essays
    # ROOT -> root -> write

    step = 1
    while len(buffer) > 0 or len(stack) > 1:
        print(f"\n[Bước {step}]")
        print(f"  - Stack hiện tại: {[words[idx] for idx in stack]}")
        print(f"  - Buffer hiện tại: {[words[idx] for idx in buffer]}")

        # Kiểm tra điều kiện áp dụng các hành động
        # Luật Arc-Standard:
        # LEFT-ARC: stack[-2] <- stack[-1] (stack[-2] phụ thuộc vào stack[-1], xóa stack[-2] khỏi stack). Chỉ được dùng khi stack[-2] không phải ROOT.
        # RIGHT-ARC: stack[-2] -> stack[-1] (stack[-1] phụ thuộc vào stack[-2], xóa stack[-1] khỏi stack).
        # SHIFT: Đưa buffer[0] vào stack.
        
        action = ""
        # 1. SHIFT: Đưa 'students' vào stack
        if len(stack) == 1 and len(buffer) > 0:
            action = "SHIFT"
            idx = buffer.pop(0)
            stack.append(idx)
        # 2. Stack có ROOT, 'students'. Buffer có 'write', 'essays'.
        # Cần SHIFT 'write' để tạo quan hệ với 'students'.
        elif len(stack) == 2 and stack[-1] == 1 and len(buffer) > 0:
            action = "SHIFT"
            idx = buffer.pop(0)
            stack.append(idx)
        # 3. Stack có ROOT, 'students', 'write'.
        # Có thể LEFT-ARC vì 'students' (nsubj) phụ thuộc vào 'write'.
        elif len(stack) >= 2 and stack[-2] == 1 and stack[-1] == 2:
            action = "LEFT-ARC (nsubj)"
            child = stack.pop(-2) # Xóa 'students'
            relations.append((words[stack[-1]], "nsubj", words[child]))
        # 4. Stack có ROOT, 'write'. Buffer có 'essays'.
        # Cần SHIFT 'essays' vào stack.
        elif len(stack) == 2 and stack[-1] == 2 and len(buffer) > 0:
            action = "SHIFT"
            idx = buffer.pop(0)
            stack.append(idx)
        # 5. Stack có ROOT, 'write', 'essays'.
        # Có thể RIGHT-ARC vì 'essays' (dobj) phụ thuộc vào 'write'.
        elif len(stack) >= 2 and stack[-2] == 2 and stack[-1] == 3:
            action = "RIGHT-ARC (dobj)"
            child = stack.pop(-1) # Xóa 'essays'
            relations.append((words[stack[-1]], "dobj", words[child]))
        # 6. Stack có ROOT, 'write'. Buffer rỗng.
        # ROOT -> root -> write. Thực hiện RIGHT-ARC.
        elif len(stack) == 2 and stack[-2] == 0 and stack[-1] == 2:
            action = "RIGHT-ARC (root)"
            child = stack.pop(-1) # Xóa 'write'
            relations.append((words[stack[-1]], "root", words[child]))
        else:
            print("Lỗi bế tắc (Deadlock)!")
            break

        print(f"  => Hành động quyết định: {action}")
        if relations:
            print("  - Các quan hệ đã tìm thấy:")
            for head, rel, dep in relations:
                print(f"    * {head} --({rel})--> {dep}")
        step += 1

    print("\n[2] Kết quả phân tích cú pháp hoàn tất:")
    print("--------------------------------------------------")
    for head, rel, dep in relations:
        print(f"Quan hệ: {head} -> {rel} -> {dep}")

if __name__ == "__main__":
    run_demo()
