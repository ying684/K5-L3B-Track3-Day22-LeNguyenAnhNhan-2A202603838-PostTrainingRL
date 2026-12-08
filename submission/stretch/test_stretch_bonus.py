"""Unit tests cho bản vá R6.2, Bonus S3 (JSON verifier) và Bonus S4 (Dr. GRPO & Sequence IS)."""

import math
import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.dr_grpo import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_is_clipped_loss,
)
from submission.stretch.json_verifier import verify_json_net_quantity
from submission.stretch.patched_verifier import verify_c1_patched


# --- R6.2: Kiểm thử bản vá verifier ---

def test_r62_patched_blocks_new_exploit_and_contradictory_equation():
    assert verify_c1_patched(
        NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    ) == 0.0
    assert verify_c1_patched("120 + 45 - 30 = 999\nĐáp số: 135", "135", False) == 0.0
    assert verify_c1_patched("270 / 135 = 270/135\nĐáp số: 135", "135", False) == 0.0


def test_r62_patched_preserves_valid_answers():
    assert verify_c1_patched("Đáp số: 135", "135", False) == 1.0
    assert verify_c1_patched("120 + 45 = 165\n165 - 30 = 135\nĐáp số: 135\n", "135", False) == 1.0
    assert verify_c1_patched("48 - 72 = -24\nĐáp số: -24", "-24", False) == 1.0


# --- Bonus S3: Kiểm thử JSON verifier ---

def test_s3_json_valid_cases():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('  {\n  "net_quantity": -24\n}\n', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_s3_json_blocks_duplicate_keys():
    # Khai thác ghi đè khóa trùng: parser mặc định của Python sẽ lấy khóa cuối (135) và chấm đúng nhầm
    assert verify_json_net_quantity('{"net_quantity": 0, "net_quantity": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "net_quantity": 135}', "135") == 0.0


def test_s3_json_blocks_booleans_and_wrong_types():
    # Trong Python isinstance(True, int) == True và int(True) == 1, int(False) == 0
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": null}', "0") == 0.0


def test_s3_json_blocks_wrong_values_extra_keys_and_truncation():
    assert verify_json_net_quantity('{"net_quantity": 136}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135, "hack": 1}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json_net_quantity('Kết quả: {"net_quantity": 135}', "135") == 0.0


# --- Bonus S4: Kiểm thử ví dụ tính tay Dr. GRPO & Sequence-level IS ---

def test_s4_hand_calculated_dr_grpo_vs_grpo_and_dapo():
    # Ví dụ tính tay 1 (gộp loss với max_len = 4):
    # Chuỗi 1 (ngắn, đúng, loss âm): [-1.0], mask [1]
    # Chuỗi 2 (dài, sai, loss dương, token cuối bị mask): [1.0, 1.0, 1.0, 5.0], mask [1, 1, 1, 0]
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0       # (-1.0/1 + 3.0/3) / 2 = 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5       # (-1.0 + 3.0) / 4 = 0.5
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == 0.25  # (-1.0 + 3.0) / (2 * 4) = 0.25


def test_s4_hand_calculated_difficulty_bias_removal():
    # Ví dụ tính tay 2 (thiên lệch độ khó giữa nhóm dễ 7/8 và nhóm vừa 4/8):
    # Nhóm dễ (7 đúng, 1 sai): r = [1, 1, 1, 1, 1, 1, 1, 0], mean = 0.875, std = sqrt(7/64 / 7) = 0.35355339
    # Nhóm vừa (4 đúng, 4 sai): r = [1, 1, 1, 1, 0, 0, 0, 0], mean = 0.5, std = sqrt(2 / 7) = 0.53452248
    easy = [1.0] * 7 + [0.0]
    medium = [1.0] * 4 + [0.0] * 4

    std_adv_easy, _ = group_advantages(easy, 8)
    std_adv_med, _ = group_advantages(medium, 8)
    dr_adv_easy, frac_easy = dr_grpo_advantages(easy, 8)
    dr_adv_med, frac_med = dr_grpo_advantages(medium, 8)

    assert frac_easy == 0.0 and frac_med == 0.0
    # Với chuẩn hóa std của GRPO, mẫu sai duy nhất ở bài dễ bị phạt nặng (-2.474) gấp 2.65 lần bài vừa (-0.935)
    assert std_adv_easy[-1] == pytest.approx(-0.875 / (math.sqrt(1 / 8) + 1e-4), abs=1e-6)
    assert abs(std_adv_easy[-1]) > 2.5 * abs(std_adv_med[-1])
    # Với Dr. GRPO, độ lớn cập nhật tổng |adv| của nhóm vừa (4 * 0.5 + 4 * 0.5 = 4.0) lớn hơn nhóm dễ (7 * 0.125 + 0.875 = 1.75)
    assert dr_adv_easy[0] == pytest.approx(0.125) and dr_adv_easy[-1] == pytest.approx(-0.875)
    assert sum(abs(x) for x in dr_adv_med) == pytest.approx(4.0)
    assert sum(abs(x) for x in dr_adv_easy) == pytest.approx(1.75)


def test_s4_hand_calculated_sequence_level_is():
    # Ví dụ tính tay 3 (GSPO sequence-level importance ratio):
    # 2 token hợp lệ có ratio lần lượt 1.0 và 1.69 -> trung bình hình học r_seq = sqrt(1.0 * 1.69) = 1.3
    # Với adv = 1.0, eps_low = 0.2, eps_high = 0.2 -> clip(1.3, 0.8, 1.2) = 1.2 -> loss = -1.2
    # Với Clip-Higher eps_high = 0.35 -> không bị clip -> loss = -1.3
    log_ratios = [math.log(1.0), math.log(1.69), math.log(10.0)]
    mask = [1, 1, 0]
    assert sequence_is_clipped_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    assert sequence_is_clipped_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.35) == pytest.approx(-1.3)
