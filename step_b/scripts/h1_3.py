#!/usr/bin/env python3
"""Bộ chọn H1.3 (đăng ký trước: step_b/PREREG_H1_3.md).

H1.3 = H1.2, cộng một luật neo FM2 cho chuyến KHẨN (u > 0): nếu planner H1.2 chọn khác FM2, đường FM2 qua bộ lọc cứng
(d_min ≥ d_safe), và xác suất tới đích ước lượng theo planner của lựa chọn thấp hơn của FM2 quá δ:
    P̂_pl(chọn, d_min) < P̂_pl(FM2, d_min_FM2) − δ   ->  dùng FM2.
Các bối cảnh không khẩn (u = 0) giữ nguyên H1.2.

P̂_pl: logistic có hệ số chặn riêng cho từng ứng viên và một hệ số chung cho d_min,
    logit P̂ = a_planner + b · d_min,
khớp (hợp lý cực đại, Newton–Raphson, ridge 1e-6) trên các lượt của 3 ứng viên trong tập PHÁT TRIỂN của từng bản đồ
(cùng thư mục với h1_1.SuccessModel); cắt [0,05; 0,999]; d_min thiếu -> 0,05.
δ = 0,02. Luật, δ và mô hình được chọn THĂM DÒ trên dữ liệu đã thấy (analysis/KET_QUA_THAM_DO.md).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_contexts import ALL
from h1_1 import P_MAX, P_MIN
from h1_2 import TAU, gated

DELTA = 0.02
ANCHOR = 'FM2'


class PlannerSuccessModel:
    """P̂(tới đích | planner, d_min) của một bản đồ, hiệu chuẩn trên outcomes.csv của thư mục phát triển."""

    def __init__(self, calib_dir, cands):
        df = pd.read_csv(Path(calib_dir) / 'outcomes.csv')
        d = df[df.planner.isin(cands) & df.d_min.notna()]
        self.cands, self.n = list(cands), len(d)
        Z = np.c_[np.array([(d.planner == p).to_numpy(float) for p in self.cands]).T, d.d_min.to_numpy(float)]
        y = d.success.to_numpy(float)
        b = np.zeros(Z.shape[1])
        for _ in range(200):
            pr = 1 / (1 + np.exp(-Z @ b))
            H = (Z * (pr * (1 - pr))[:, None]).T @ Z + 1e-6 * np.eye(len(b))
            step = np.linalg.solve(H, Z.T @ (y - pr))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        self.coef = b
        self.base = {p: float(d[d.planner == p].success.mean()) for p in self.cands}

    def p(self, planner, d_min):
        if d_min is None or (isinstance(d_min, float) and math.isnan(d_min)):
            return P_MIN
        z = self.coef[self.cands.index(planner)] + self.coef[-1] * d_min
        return float(np.clip(1 / (1 + np.exp(-z)), P_MIN, P_MAX))


def choose_one(d, i, model, pmodel, ctx, delta=DELTA, tau=TAU):
    """(planner H1.3, có ghi đè lựa chọn H1.2 không) cho cặp i (MapData) ở bối cảnh ctx = (u, f, rho)."""
    ch = d.sel.select(gated(d, i, model, tau)[0], *ctx)['chosen']
    if ctx[0] <= 0 or ch == ANCHOR:
        return ch, False
    raw = d.rows(i)
    if not raw[ANCHOR]['d_min'] >= d.sel.d_safe:        # FM2 không qua bộ lọc cứng (hoặc không có đường)
        return ch, False
    if pmodel.p(ch, raw[ch]['d_min']) < pmodel.p(ANCHOR, raw[ANCHOR]['d_min']) - delta:
        return ANCHOR, True
    return ch, False


def choose(d, model, pmodel, ctx, delta=DELTA, tau=TAU):
    """Chỉ số (vào ALL) planner H1.3 chọn cho mọi cặp ở bối cảnh ctx."""
    return np.array([ALL.index(choose_one(d, i, model, pmodel, ctx, delta, tau)[0]) for i in range(len(d))])


def override_rate(d, model, pmodel, ctx, delta=DELTA, tau=TAU):
    """Tỷ lệ cặp mà luật neo đổi lựa chọn của H1.2 (mô tả)."""
    return float(np.mean([choose_one(d, i, model, pmodel, ctx, delta, tau)[1] for i in range(len(d))]))
