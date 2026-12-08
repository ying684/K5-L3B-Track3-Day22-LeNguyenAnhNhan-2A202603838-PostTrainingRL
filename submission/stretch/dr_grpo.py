"""Bonus S4: Biến thể hàm mục tiêu Dr. GRPO (unbiased length & difficulty) và Sequence-level IS."""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Tính advantage không chia cho độ lệch chuẩn nhóm (Dr. GRPO, Liu et al., 2025).

    Việc bỏ chia cho (std_g + eps) loại bỏ thiên lệch độ khó câu hỏi (question-level difficulty bias):
    các nhóm có phương sai nhỏ (ví dụ đúng 7/8 câu) không bị phóng đại gradient quá mức so với
    nhóm có phương sai tối đa (đúng 4/8 câu).
    """
    if not isinstance(rewards, list) or not _is_strict_int(G) or G < 1:
        raise ValueError("Tham số đầu vào không hợp lệ.")
    vals: list[float] = []
    for item in rewards:
        if not _is_finite_num(item):
            raise ValueError("Reward phải là số thực hữu hạn.")
        vals.append(float(item))
    if len(vals) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not vals:
        return ([], 0.0)

    num_groups = len(vals) // G
    zero_std = 0
    advantages: list[float] = []
    for g_idx in range(num_groups):
        group = vals[g_idx * G : (g_idx + 1) * G]
        if max(group) == min(group):
            zero_std += 1
            advantages.extend([0.0] * G)
            continue
        mean_g = math.fsum(group) / G
        if G > 1:
            std_g = math.sqrt(math.fsum((x - mean_g) ** 2 for x in group) / (G - 1))
            if std_g <= 1e-8:
                zero_std += 1
        for x in group:
            diff = x - mean_g
            advantages.append(0.0 if diff == 0.0 else float(diff))
    return (advantages, float(zero_std / num_groups))


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Gộp loss kiểu Dr. GRPO: chia tổng loss của từng completion cho hằng số max_len, rồi trung bình batch.

    So sánh ba cách gộp trên ví dụ tính tay với max_len = 4,
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]], mask = [[1], [1, 1, 1, 0]]:
    - GRPO: trung bình từng chuỗi ((-1)/1 = -1.0; (1+1+1)/3 = 1.0) -> trung bình 2 chuỗi = 0.0
      (thiên lệch độ dài: chuỗi ngắn 1 token có trọng số token gấp 3 lần chuỗi 3 token).
    - DAPO: tổng token hợp lệ (-1 + 1 + 1 + 1 = 2.0) chia tổng số token hợp lệ (1 + 3 = 4) -> 0.5
      (mẫu số phụ thuộc tổng độ dài ngẫu nhiên của batch hiện tại).
    - Dr. GRPO: chia cho hằng số cố định B * max_len = 2 * 4 = 8 -> 2.0 / 8 = 0.25
      (vừa bỏ thiên lệch độ dài giữa các completion trong một nhóm, vừa giữ mẫu số cố định không phụ thuộc độ dài batch).
    """
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")
    if not per_token:
        return 0.0

    kept_sum = 0.0
    for t_row, m_row in zip(per_token, mask, strict=True):
        if not isinstance(t_row, list) or not isinstance(m_row, list) or len(t_row) != len(m_row):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        if len(m_row) > max_len:
            raise ValueError("Độ dài hàng vượt quá max_len.")
        for tok_loss, m_val in zip(t_row, m_row, strict=True):
            if not _is_finite_num(tok_loss):
                raise ValueError("Token loss phải là số thực hữu hạn.")
            if not _is_strict_int(m_val) or m_val not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m_val == 1:
                kept_sum += float(tok_loss)

    denom = len(per_token) * max_len
    ans = kept_sum / denom
    return 0.0 if ans == 0.0 else float(ans)


def sequence_is_clipped_loss(
    log_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Sequence-level Importance Sampling với trung bình hình học theo token (GSPO-style).

    Với các token hợp lệ (mask=1), tỷ số tầm quan trọng mức chuỗi được chuẩn hóa theo độ dài:
        r_seq = exp( (1 / |T|) * sum_{t in T} log(pi_new(a_t) / pi_old(a_t)) )
    Sau đó áp dụng surrogate loss có clip:
        L_seq = -min(r_seq * adv, clip(r_seq, 1 - eps_low, 1 + eps_high) * adv)
    Nếu chuỗi không có token hợp lệ nào (|T| = 0), trả 0.0.
    """
    if not isinstance(log_ratios, list) or not isinstance(mask, list) or len(log_ratios) != len(mask):
        raise ValueError("log_ratios và mask phải là hai list cùng độ dài.")
    if not _is_finite_num(adv) or not _is_finite_num(eps_low) or eps_low < 0.0:
        raise ValueError("adv hoặc eps_low không hợp lệ.")
    high_f = float(eps_low) if eps_high is None else float(eps_high)
    if not _is_finite_num(high_f) or high_f < 0.0:
        raise ValueError("eps_high không hợp lệ.")

    kept_logs: list[float] = []
    for lr, m_val in zip(log_ratios, mask, strict=True):
        if not _is_finite_num(lr):
            raise ValueError("log_ratio phải là số thực hữu hạn.")
        if not _is_strict_int(m_val) or m_val not in (0, 1):
            raise ValueError("Mask phải là int 0 hoặc 1.")
        if m_val == 1:
            kept_logs.append(float(lr))

    if not kept_logs:
        return 0.0

    mean_log_ratio = math.fsum(kept_logs) / len(kept_logs)
    seq_ratio = math.exp(mean_log_ratio)
    clipped_ratio = min(max(seq_ratio, 1.0 - float(eps_low)), 1.0 + high_f)
    adv_f = float(adv)
    loss = -min(seq_ratio * adv_f, clipped_ratio * adv_f)
    return 0.0 if loss == 0.0 else float(loss)
