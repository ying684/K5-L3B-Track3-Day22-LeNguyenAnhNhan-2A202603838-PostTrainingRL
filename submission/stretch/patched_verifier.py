"""Minh họa cách vá verifier cho tiêu chí R6.2 (không sửa rlvr/verifiers.py sau lock protocol)."""

import re

from rlvr.verifiers import parse_final_line, verify_final_line

_EQ_RHS_PATTERN = re.compile(r"=\s*([+-]?[0-9]+(?:\s*[/+*]\s*[+-]?[0-9]+)?)\s*\Z", re.ASCII)


def verify_c1_patched(text: str, answer: str, truncated: bool = False) -> float:
    """Bản vá minh họa cho R6.2: giữ nguyên hợp đồng C1 và kiểm tra tính nhất quán với dòng phép tính cuối.

    1. Chặn toàn bộ mẫu khai thác cú pháp của weak_verifier (bao gồm NEW_EXPLOIT 'Đáp số: 270/135')
       nhờ hợp đồng dòng cuối C1 nghiêm ngặt và kiểm tra cờ truncated.
    2. Chặn thêm mẫu khai thác ngữ nghĩa 'đoán mò dòng cuối mâu thuẫn với phép tính'
       (ví dụ viết '120 + 45 - 30 = 999\\nĐáp số: 135'): nếu dòng suy luận ngay trước dòng
       'Đáp số:' kết thúc bằng '= <số nguyên>', giá trị vế phải đó phải khớp với số ở dòng 'Đáp số:'.
    3. Các lời giải đúng chuẩn một dòng ('Đáp số: 135') hoặc nhiều bước tính đúng
       ('120 + 45 = 165\\n165 - 30 = 135\\nĐáp số: 135') vẫn nhận đủ 1.0.
    """
    base_score = verify_final_line(text, answer, truncated)
    if base_score == 0.0:
        return 0.0

    parsed_final = parse_final_line(text)
    non_empty = [line.strip() for line in text.splitlines() if line.strip() != ""]
    if len(non_empty) >= 2:
        prev_line = non_empty[-2]
        match = _EQ_RHS_PATTERN.search(prev_line)
        if match is not None:
            rhs_token = match.group(1).strip()
            if "/" in rhs_token or "+" in rhs_token[1:] or "*" in rhs_token:
                return 0.0
            try:
                if int(rhs_token) != parsed_final:
                    return 0.0
            except ValueError:
                return 0.0
    return 1.0
