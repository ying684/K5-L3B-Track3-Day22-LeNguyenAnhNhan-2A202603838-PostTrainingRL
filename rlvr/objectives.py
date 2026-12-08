"""Scalar exercises for grouped policy objectives."""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if max(values) == min(values):
        return values[0], 0.0
    mean_val = math.fsum(values) / n
    if n == 1:
        return mean_val, 0.0
    var_val = math.fsum((x - mean_val) ** 2 for x in values) / (n - 1)
    return mean_val, math.sqrt(var_val)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list các số thực hữu hạn.")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    if not isinstance(scale, str) or scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc {'group', 'batch', 'none'}.")
    if not _is_finite_num(eps) or eps < 0.0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    float_rewards: list[float] = []
    for val in rewards:
        if not _is_finite_num(val):
            raise ValueError("Mỗi phần tử trong rewards phải là số hữu hạn (không nhận bool).")
        float_rewards.append(float(val))

    if len(float_rewards) % G != 0:
        raise ValueError("Độ dài rewards phải chia hết cho G.")
    if not float_rewards:
        return ([], 0.0)

    eps_f = float(eps)
    batch_std = _mean_and_sample_std(float_rewards)[1] if scale == "batch" else 0.0

    num_groups = len(float_rewards) // G
    zero_std_groups = 0
    advantages: list[float] = []

    for g_idx in range(num_groups):
        group = float_rewards[g_idx * G : (g_idx + 1) * G]
        mean_g, std_g = _mean_and_sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0

        for r_val in group:
            if denom == 0.0 or std_g == 0.0:
                advantages.append(0.0)
            else:
                adv = (r_val - mean_g) / denom
                advantages.append(0.0 if adv == 0.0 else float(adv))

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_num(ratio) or ratio < 0.0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_num(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_num(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        high_f = float(eps_low)
    else:
        if not _is_finite_num(eps_high) or eps_high < 0.0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        high_f = float(eps_high)

    ratio_f = float(ratio)
    adv_f = float(adv)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + high_f
    clipped = min(max(ratio_f, lo), hi)
    loss = -min(ratio_f * adv_f, clipped * adv_f)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(loss_type, str) or loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")

    kept_per_row: list[list[float]] = []
    for t_row, m_row in zip(per_token, mask, strict=True):
        if not isinstance(t_row, list) or not isinstance(m_row, list) or len(t_row) != len(m_row):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        row_kept: list[float] = []
        for tok_loss, m_val in zip(t_row, m_row, strict=True):
            if not _is_finite_num(tok_loss):
                raise ValueError("Mỗi token loss phải là số thực hữu hạn.")
            if not _is_strict_int(m_val) or m_val not in (0, 1):
                raise ValueError("Mỗi phần tử mask phải là int 0 hoặc 1 (không nhận bool).")
            if m_val == 1:
                row_kept.append(float(tok_loss))
        kept_per_row.append(row_kept)

    if not kept_per_row:
        return 0.0

    if loss_type == "grpo":
        row_means = [(math.fsum(row) / len(row)) if row else 0.0 for row in kept_per_row]
        ans = math.fsum(row_means) / len(kept_per_row)
        return 0.0 if ans == 0.0 else float(ans)

    total_tokens = sum(len(row) for row in kept_per_row)
    if total_tokens == 0:
        return 0.0
    total_loss = math.fsum(val for row in kept_per_row for val in row)
    ans = total_loss / total_tokens
    return 0.0 if ans == 0.0 else float(ans)
