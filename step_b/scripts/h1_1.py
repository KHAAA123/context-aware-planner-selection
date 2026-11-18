#!/usr/bin/env python3
"""Bộ chọn H1.1 (đăng ký trước: step_b/PREREG_H1_1.md).

H1.1 = H1 với hai thay đổi: tiêu chí thứ ba là tổng độ cong K (thay n_turn) và tiêu chí độ dài là độ dài kỳ vọng
L / P̂(d_min), trong đó P̂ là xác suất tới đích theo khoảng hở nhỏ nhất của đường vạch, hiệu chuẩn riêng từng bản đồ
(logistic một biến) trên dữ liệu phát triển của bản đồ đó. Tách thành phần: H1-K (chỉ K), H1-P (chỉ L / P̂).
    python3 step_b/scripts/h1_1.py --calib step_b/results          # in tham số hiệu chuẩn
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

P_MIN, P_MAX = 0.05, 0.999


def fit_success(outcomes):
    """Logistic P(thành công | d_min), hợp lý cực đại bằng Newton–Raphson -> (a, b, tỷ lệ thành công chung, số lượt)."""
    d = outcomes[outcomes.d_min.notna()]
    x, y = d.d_min.to_numpy(float), d.success.to_numpy(float)
    X = np.c_[np.ones_like(x), x]
    w = np.zeros(2)
    for _ in range(200):
        p = 1 / (1 + np.exp(-X @ w))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - p))
        w += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(w[0]), float(w[1]), float(y.mean()), len(y)


class SuccessModel:
    """P̂(d_min) của một bản đồ, hiệu chuẩn trên outcomes.csv của thư mục phát triển."""

    def __init__(self, calib_dir):
        self.a, self.b, self.base, self.n = fit_success(pd.read_csv(Path(calib_dir) / 'outcomes.csv'))

    def p(self, d_min):
        if self.b <= 0:                       # không tăng theo d_min -> hằng số (không đổi thứ hạng)
            return float(np.clip(self.base, P_MIN, P_MAX))
        return float(np.clip(1 / (1 + np.exp(-(self.a + self.b * d_min))), P_MIN, P_MAX))

    def d_at(self, prob):
        """d_min ứng với P̂ = prob (mô tả)."""
        return (np.log(prob / (1 - prob)) - self.a) / self.b if self.b > 0 else float('nan')


def rows(planned, pid, cands, model=None, use_k=False):
    """Hàng tiêu chí cho ContextSelector.select: H1 (mặc định), H1-K (use_k), H1-P (model), H1.1 (cả hai).
    Khoá 'n_turn' mang tiêu chí thứ ba (K khi use_k) để giữ đúng vị trí và trọng số AHP."""
    out = {}
    for p in cands:
        r = planned.loc[(pid, p)]
        out[p] = {'L': r['L'] / model.p(r['d_min']) if model is not None else r['L'], 'd_min': r['d_min'],
                  'd_mean': r['d_mean'], 'n_turn': r['K'] if use_k else r['n_turn']}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', nargs='+', required=True)
    args = ap.parse_args()
    for c in args.calib:
        m = SuccessModel(c)
        print(f'{c}: {m.n} lượt, a = {m.a:.3f}, b = {m.b:.3f}, thành công chung {m.base:.3f}; '
              f'P̂(0,33) = {m.p(0.33):.3f}, P̂(0,40) = {m.p(0.40):.3f}, P̂(0,50) = {m.p(0.50):.3f}; d_min ứng P̂ = 0,9: '
              f'{m.d_at(0.9):.3f} m')


if __name__ == '__main__':
    main()
