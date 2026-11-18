#!/usr/bin/env python3
"""Bộ chọn H1.2 (đăng ký trước: step_b/PREREG_H1_2.md).

H1.2 = H1 + phạt rủi ro CÓ CỔNG: nếu trong cặp có ứng viên P̂(d_min) < τ (rủi ro không tới đích đáng kể), tiêu chí độ dài
của MỌI ứng viên thành độ dài kỳ vọng L / P̂(d_min); ngược lại giữ đúng H1 (n_turn, trọng số AHP, lọc d_safe như cũ).
P̂: logistic một biến theo d_min, hiệu chuẩn trên tập phát triển của từng bản đồ (h1_1.SuccessModel). τ = 0,70 (chọn ở
bao_cao_3_ban_do/thamdo_H1_2.md trên dữ liệu đã thấy, cố định trước khi kiểm trên cặp mới).
"""
import numpy as np

from evaluate_contexts import ALL

TAU = 0.70


def gated(d, i, model, tau=TAU):
    """Hàng tiêu chí của cặp i (MapData) cho H1.2 và cổng có mở không."""
    r = d.rows(i)
    p = {k: model.p(v['d_min']) for k, v in r.items()}
    opened = min(p.values()) < tau
    if opened:
        for k in r:
            r[k]['L'] = r[k]['L'] / p[k]
    return r, opened


def choose(d, model, ctx, tau=TAU):
    """Chỉ số (vào ALL) planner H1.2 chọn cho mọi cặp ở bối cảnh ctx = (u, f, rho)."""
    return np.array([ALL.index(d.sel.select(gated(d, i, model, tau)[0], *ctx)['chosen']) for i in range(len(d))])


def choose_h11(d, model, ctx):
    """H1.1 (PREREG_H1_1.md) trên MapData: K thay n_turn, L / P̂ cho mọi cặp — chỉ để so sánh."""
    out = []
    for i in range(len(d)):
        r = d.rows(i)
        for j, k in enumerate(d.cands):
            r[k]['L'] = r[k]['L'] / model.p(r[k]['d_min'])
            r[k]['n_turn'] = d.F[i, j, 4]
        out.append(ALL.index(d.sel.select(r, *ctx)['chosen']))
    return np.array(out)
