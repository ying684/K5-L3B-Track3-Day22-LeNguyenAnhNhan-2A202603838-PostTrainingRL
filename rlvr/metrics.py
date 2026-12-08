"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Phải thỏa 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    try:
        wrong_prob = math.comb(n - c, k) / math.comb(n, k)
    except OverflowError:
        wrong_prob = math.prod((n - c - i) / (n - i) for i in range(k))
    return float(1.0 - wrong_prob)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương (không nhận bool).")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int (không nhận bool).")
    if len(families) == 0 or set(a.keys()) != set(families.keys()) or set(b.keys()) != set(families.keys()):
        raise ValueError("Ba dict a, b, families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []

    for task_id in sorted(families.keys()):
        if not _is_nonempty_str(task_id):
            raise ValueError("ID phải là str khác rỗng.")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ phải là str khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        if not (_is_finite_num(val_a) and _is_finite_num(val_b)):
            raise ValueError("Giá trị trong a và b phải là số thực hữu hạn.")
        delta = float(val_a) - float(val_b)
        by_family[fam].append(delta)
        all_deltas.append(delta)

    total_n = len(all_deltas)
    if max(all_deltas) == min(all_deltas):
        point_estimate = all_deltas[0]
    else:
        point_estimate = float(sum(all_deltas) / total_n)

    sorted_families = sorted(by_family.keys())
    family_arrays = [by_family[fam] for fam in sorted_families]

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        drawn: list[float] = []
        for arr in family_arrays:
            m = len(arr)
            for _ in range(m):
                drawn.append(arr[rng.randrange(m)])
        if max(drawn) == min(drawn):
            boot_means.append(drawn[0])
        else:
            boot_means.append(float(sum(drawn) / total_n))

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_estimate, boot_means[lo_idx], boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(k_list, (list, tuple)) or len(k_list) == 0:
        raise ValueError("k_list phải là dãy int dương khác rỗng.")
    ks: list[int] = []
    for k_val in k_list:
        if not _is_strict_int(k_val) or k_val < 1:
            raise ValueError("Mỗi phần tử trong k_list phải là int dương.")
        if k_val in ks:
            raise ValueError("k_list không được chứa giá trị trùng lặp.")
        ks.append(k_val)

    if not rows:
        return {}

    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_normal: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_greedy: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    by_ckpt_fam: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_strict_int(sidx) or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1 (không nhận bool).")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, tid)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Cặp {pair} xuất hiện ở nhiều họ khác nhau.")
        pair_family[pair] = fam

        if sidx in pair_samples[pair]:
            raise ValueError(f"Trùng sample_idx={sidx} trong cặp {pair}.")
        pair_samples[pair].add(sidx)

        if greedy:
            pair_greedy[pair].append(row)
        else:
            pair_normal[pair].append(row)

        by_ckpt[ckpt].append(row)
        by_ckpt_fam[ckpt][fam].append(row)

    max_k = max(ks)
    for pair in pair_family:
        n_greedy = len(pair_greedy[pair])
        n_normal = len(pair_normal[pair])
        if n_greedy != 1 or n_normal < 1:
            raise ValueError(f"Cặp {pair} cần ít nhất 1 mẫu thường và đúng 1 mẫu greedy.")
        if max_k > n_normal:
            raise ValueError(f"Giá trị k={max_k} vượt quá số mẫu thường ({n_normal}) của {pair}.")

    def _aggregate_subset(subset: list[dict]) -> dict:
        normal_by_id: dict[str, list[dict]] = defaultdict(list)
        greedy_rows: list[dict] = []
        for item in subset:
            if item["greedy"]:
                greedy_rows.append(item)
            else:
                normal_by_id[item["id"]].append(item)

        num_ids = len(normal_by_id)
        metrics_dict: dict[str, float] = {}
        for k_val in ks:
            total_pk = sum(
                pass_at_k(len(norm_list), sum(r["correct"] for r in norm_list), k_val)
                for norm_list in normal_by_id.values()
            )
            metrics_dict[f"pass_at_{k_val}"] = float(total_pk / num_ids)

        metrics_dict["greedy_accuracy"] = float(
            sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        )
        total_rows = len(subset)
        metrics_dict["format_rate"] = float(
            sum(1 for r in subset if r["formatted"]) / total_rows
        )
        metrics_dict["truncation_rate"] = float(
            sum(1 for r in subset if r["truncated"]) / total_rows
        )
        metrics_dict["mean_length"] = float(
            sum(r["length"] for r in subset) / total_rows
        )
        return metrics_dict

    summaries: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_summary = _aggregate_subset(by_ckpt[ckpt])
        ckpt_summary["by_family"] = {
            fam: _aggregate_subset(by_ckpt_fam[ckpt][fam])
            for fam in sorted(by_ckpt_fam[ckpt].keys())
        }
        summaries[ckpt] = ckpt_summary

    return summaries
