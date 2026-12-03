"""Bài 4.4: Bảng phân phối rời rạc (EX, DX, ModX, MedX) và so sánh rủi ro."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validate_and_consolidate_discrete(
    x_values: ArrayLike,
    probabilities: ArrayLike,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra bảng phân phối rời rạc, tự động gộp các giá trị trùng và sắp xếp tăng dần."""
    x = np.asarray(x_values, dtype=float)
    p = np.asarray(probabilities, dtype=float)

    if x.ndim != 1 or p.ndim != 1:
        raise ValueError("x_values và probabilities phải là mảng 1 chiều.")
    if x.size == 0 or x.size != p.size:
        raise ValueError("x_values và probabilities phải khác rỗng và cùng độ dài.")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(p)):
        raise ValueError("x_values và probabilities phải hữu hạn.")
    if np.any(p < -1e-15):
        raise ValueError("Xác suất p_i không được âm.")
    p = np.maximum(p, 0.0)
    if abs(float(np.sum(p)) - 1.0) > tol:
        raise ValueError(f"Tổng xác suất phải bằng 1, nhận được {np.sum(p):.10f}.")

    # Gộp các giá trị x trùng nhau và sắp xếp theo thứ tự tăng dần
    unique_x, inverse_idx = np.unique(x, return_inverse=True)
    consolidated_p = np.zeros_like(unique_x, dtype=float)
    np.add.at(consolidated_p, inverse_idx, p)
    consolidated_p /= np.sum(consolidated_p)
    return unique_x, consolidated_p


def discrete_summary(x_values: ArrayLike, probabilities: ArrayLike) -> dict[str, float | list[float]]:
    """Tính kỳ vọng EX, phương sai DX, mốt ModX và trung vị MedX từ bảng phân phối rời rạc."""
    x, p = _validate_and_consolidate_discrete(x_values, probabilities)

    ex = float(np.dot(x, p))
    dx = float(np.dot((x - ex) ** 2, p))
    std = float(np.sqrt(max(dx, 0.0)))

    # Mốt: tất cả các giá trị x_i đạt xác suất lớn nhất (xử lý đa mốt)
    max_p = float(np.max(p))
    modes = [float(val) for val, prob in zip(x, p) if abs(prob - max_p) <= 1e-12]

    # Trung vị rời rạc: nếu tồn tại k sao cho F(x_k) == 0.5 và p_{k+1} > 0, lấy trung bình đối xứng
    # (x_k + x_{k+1}) / 2; ngược lại lấy x_k nhỏ nhất có F(x_k) >= 0.5
    active_mask = p > 1e-15
    x_act = x[active_mask]
    p_act = p[active_mask]
    cdf = np.cumsum(p_act)

    idx_half = np.where(np.abs(cdf - 0.5) <= 1e-12)[0]
    if idx_half.size > 0 and idx_half[0] + 1 < x_act.size:
        k_idx = int(idx_half[0])
        med = 0.5 * float(x_act[k_idx] + x_act[k_idx + 1])
    else:
        k_idx = int(np.searchsorted(cdf, 0.5 - 1e-12, side="left"))
        med = float(x_act[min(k_idx, x_act.size - 1)])

    return {
        "EX": ex,
        "DX": dx,
        "std": std,
        "ModX": modes,
        "MedX": med,
    }


def compare_equal_mean_risk(
    x_a: ArrayLike,
    p_a: ArrayLike,
    x_b: ArrayLike,
    p_b: ArrayLike,
    mean_tol: float = 1e-7,
) -> dict[str, object]:
    """So sánh rủi ro của hai phương án A và B có cùng kỳ vọng nhưng khác phương sai.

    Ngoài phương sai DX và độ lệch chuẩn, hàm còn tính xác suất thua lỗ P(X < 0) và kỳ vọng
    hữu dụng lõm E[ln(100 + X)] (minh họa bất đẳng thức Jensen cho nhà đầu tư ngại rủi ro).
    """
    xa, pa = _validate_and_consolidate_discrete(x_a, p_a)
    xb, pb = _validate_and_consolidate_discrete(x_b, p_b)

    sum_a = discrete_summary(xa, pa)
    sum_b = discrete_summary(xb, pb)

    if abs(float(sum_a["EX"]) - float(sum_b["EX"])) > mean_tol:
        raise ValueError(
            f"Hai phương án phải có cùng kỳ vọng để so sánh chuẩn tắc "
            f"(EA = {sum_a['EX']}, EB = {sum_b['EX']})."
        )

    safer = "A" if float(sum_a["DX"]) < float(sum_b["DX"]) else ("B" if float(sum_b["DX"]) < float(sum_a["DX"]) else "Equal")
    loss_prob_a = float(np.sum(pa[xa < 0.0]))
    loss_prob_b = float(np.sum(pb[xb < 0.0]))

    # Minh họa Jensen với hàm hữu dụng lõm u(w) = sqrt(w_0 + x) trên vốn gốc đủ lớn
    min_val = min(float(np.min(xa)), float(np.min(xb)))
    wealth_base = abs(min_val) + 50.0
    eu_a = float(np.dot(np.sqrt(wealth_base + xa), pa))
    eu_b = float(np.dot(np.sqrt(wealth_base + xb), pb))

    return {
        "summary_A": sum_a,
        "summary_B": sum_b,
        "safer_option": safer,
        "loss_prob_A": loss_prob_a,
        "loss_prob_B": loss_prob_b,
        "expected_concave_utility_A": eu_a,
        "expected_concave_utility_B": eu_b,
    }
