"""Split tasks and calibrate offline group sampling."""

from collections import deque
import copy
import json
import math

from .prompting import prompt_hash


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_primary() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức thiếu toán hạng.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_add()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc ')'.")
            pos += 1
            return inner
        if ch == "-":
            if pos + 1 >= length or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Dấu âm một ngôi phải đứng liền trước chữ số thập phân ASCII.")
            start = pos
            pos += 2
            while pos < length and ("0" <= expr[pos] <= "9"):
                pos += 1
            return str(int(expr[start:pos]))
        if "0" <= ch <= "9":
            start = pos
            pos += 1
            while pos < length and ("0" <= expr[pos] <= "9"):
                pos += 1
            return str(int(expr[start:pos]))
        raise ValueError(f"Ký tự không hợp lệ trong biểu thức tại vị trí {pos}: {ch!r}")

    def combine(op: str, left: str, right: str) -> str:
        if op in ("+", "*") and right < left:
            left, right = right, left
        return f"({left}{op}{right})"

    def parse_mul() -> str:
        nonlocal pos
        node = parse_primary()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_primary()
                node = combine("*", node, right)
            else:
                break
        return node

    def parse_add() -> str:
        nonlocal pos
        node = parse_mul()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_mul()
                node = combine(op, node, right)
            else:
                break
        return node

    result = parse_add()
    skip_ws()
    if pos != length:
        raise ValueError(f"Phần dư không hợp lệ trong biểu thức tại vị trí {pos}.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(fam)

    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    prepared = []

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")

        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        fingerprint = expr_fingerprint(expr)

        if (
            not isinstance(prompt, list)
            or len(prompt) == 0
            or not all(
                isinstance(msg, dict)
                and isinstance(msg.get("content"), str)
                and ("role" not in msg or isinstance(msg["role"], str))
                for msg in prompt
            )
        ):
            raise ValueError("prompt phải là danh sách message hợp lệ.")

        if not isinstance(raw_split, str) or raw_split not in valid_splits:
            raise ValueError("split phải thuộc train_pool, dev, heldout.")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in ("train_pool", "dev"):
                raise ValueError("Họ ngoài heldout_families phải có split là train_pool hoặc dev.")
            target_split = raw_split

        try:
            p_hash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa JSON chuẩn.") from error

        prepared.append((
            task_id,
            split_priority[target_split],
            canonical_json,
            target_split,
            p_hash,
            fingerprint,
            row,
        ))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fingerprints: set[str] = set()

    for task_id, _prio, _cjson, target_split, p_hash, fingerprint, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fingerprints.add(fingerprint)
        result[target_split].append(copy.deepcopy(row))

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError("p phải là số thực hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    pf = float(p)
    return float(pf ** G + (1.0 - pf) ** G)


def _validate_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list các dict.")
    by_id: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c_val = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"ID bị trùng trong passrates: {task_id}")
        if not _is_strict_int(c_val) or not (0 <= c_val <= 8):
            raise ValueError("c phải là int trong đoạn [0, 8].")
        if "n" in row:
            n_val = row["n"]
            if not _is_strict_int(n_val) or n_val != 8:
                raise ValueError("Trường 'n' trong dòng passrate phải là int bằng 8.")
        by_id[task_id] = (family, c_val)
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    by_id = _validate_passrates(passrates)
    eligible = [
        (task_id, family, c_val)
        for task_id, (family, c_val) in by_id.items()
        if lo <= c_val <= hi
    ]
    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []

    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))
    if not per_family:
        return [item[0] for item in eligible[:n]]

    queues: dict[str, deque[str]] = {}
    for task_id, family, _c_val in eligible:
        if family not in queues:
            queues[family] = deque()
        queues[family].append(task_id)

    sorted_families = sorted(queues)
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted_families:
            if queues[family]:
                selected.append(queues[family].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list các chuỗi ID.")

    seen_req: set[str] = set()
    probs: list[float] = []
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("ID trong ids phải là str khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in by_id:
            raise ValueError(f"ID không tồn tại trong passrates: {task_id}")
        seen_req.add(task_id)
        _family, c_val = by_id[task_id]
        probs.append(zero_std_prob(c_val / 8.0, G))

    if not probs:
        return 0.0
    return float(sum(probs) / len(probs))
