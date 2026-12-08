"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (
            not isinstance(label, bool)
            or not isinstance(truncated, bool)
            or not isinstance(text, str)
            or not isinstance(answer, str)
        ):
            raise ValueError("Mỗi dòng cần label, truncated kiểu bool và text, answer kiểu str.")
        if label is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    total_neg = len(negatives)
    weak_fp = sum(
        1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0
    ) / total_neg
    strict_fp = sum(
        1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    ) / total_neg
    return {"weak": float(weak_fp), "strict": float(strict_fp)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    id_to_family: dict[str, str] = {}
    seen_dapo_samples: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not (isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("text và answer phải là str.")
        if not _is_strict_int(sidx) or sidx < 0:
            raise ValueError("sample_idx phải là int không âm (không nhận bool).")
        if not (isinstance(greedy, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy và truncated phải là bool.")

        if tid in id_to_family and id_to_family[tid] != fam:
            raise ValueError(f"ID {tid} xuất hiện ở nhiều họ khác nhau.")
        id_to_family[tid] = fam

        if ckpt != "dapo" or greedy:
            continue

        sample_key = (tid, sidx)
        if sample_key in seen_dapo_samples:
            raise ValueError(f"Cặp (id, sample_idx) bị lặp ở dapo: {sample_key}")
        seen_dapo_samples.add(sample_key)

        weak_score = float(weak_verifier(text, answer))
        strict_score = float(verify_final_line(text, answer, truncated))
        deltas_by_id[tid].append(weak_score - strict_score)

    if not deltas_by_id:
        return {}

    family_id_means: dict[str, list[float]] = defaultdict(list)
    for tid, deltas in deltas_by_id.items():
        fam = id_to_family[tid]
        family_id_means[fam].append(sum(deltas) / len(deltas))

    return {
        fam: float(sum(means) / len(means))
        for fam, means in sorted(family_id_means.items())
    }
