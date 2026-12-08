"""Bonus S3: Strict JSON verifier cho trường net_quantity."""

import json
import re

_C0_PATTERN = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Phát hiện khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def _reject_invalid_constant(token: str) -> None:
    raise ValueError(f"Không chấp nhận hằng số JSON ngoài chuẩn: {token!r}")


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Chấm đầu ra JSON có trường 'net_quantity' (Bonus S3).

    Quy tắc hợp đồng:
    - truncated phải là bool và bằng False; answer là chuỗi số nguyên chuẩn C0.
    - Toàn bộ text (sau khi bỏ whitespace ở hai đầu) phải là đúng một JSON object hợp lệ
      (không nhận markdown code fence hay văn bản thừa xung quanh).
    - Chặn khóa trùng (duplicate keys) ở mọi cấp JSON bằng object_pairs_hook.
    - Chặn hằng số NaN / Infinity.
    - Giá trị của 'net_quantity' bắt buộc là int nguyên bản (loại bool True/False, float 12.0, str '12').
    - Mặc định chỉ cho phép khóa duy nhất 'net_quantity' (trừ khi allow_extra_keys=True).
    """
    if (
        not isinstance(text, str)
        or not isinstance(answer, str)
        or not isinstance(truncated, bool)
        or truncated
        or _C0_PATTERN.fullmatch(answer) is None
    ):
        return 0.0

    raw = text.strip()
    if not (raw.startswith("{") and raw.endswith("}")):
        return 0.0

    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_invalid_constant,
        )
    except ValueError:
        return 0.0

    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return 0.0
    if not allow_extra_keys and set(payload.keys()) != {"net_quantity"}:
        return 0.0

    val = payload["net_quantity"]
    if isinstance(val, bool) or not isinstance(val, int):
        return 0.0

    return 1.0 if str(val) == answer else 0.0
