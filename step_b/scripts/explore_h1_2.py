#!/usr/bin/env python3
"""THĂM DÒ (không phải kiểm định) cho thiết kế H1.2 = H1 + phạt rủi ro có cổng: tiêu chí độ dài dùng L / P̂(d_min) chỉ khi
trong cặp có ứng viên P̂ < τ (môi trường/cặp có rủi ro thật); ngược lại giữ đúng H1. τ = 0 -> H1; τ = 1 -> H1-P.
Dữ liệu đã thấy (phát triển + độc lập của 3 bản đồ); P̂ hiệu chuẩn trên tập phát triển của từng bản đồ. Chọn τ ở đây rồi
đăng ký trước và kiểm trên cặp MỚI (PREREG_H1_2.md).
    python3 step_b/scripts/explore_h1_2.py --out bao_cao_3_ban_do/thamdo_H1_2.md
"""
import argparse

import numpy as np

from evaluate_contexts import ALL, CONTEXTS
from h1_1 import SuccessModel
from offline_data import MAPS, P, MapData

TAUS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]


def choose_gated(d, model, tau, ctx):
    out = []
    for i in range(len(d)):
        r = d.rows(i)
        p = {k: model.p(v['d_min']) for k, v in r.items()}
        if min(p.values()) < tau:
            for k in r:
                r[k]['L'] = r[k]['L'] / p[k]
        out.append(ALL.index(d.sel.select(r, *ctx)['chosen']))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    lines = ['# Thăm dò H1.2 (phạt rủi ro có cổng τ) — dữ liệu đã thấy, KHÔNG phải kiểm định', '',
             'Khoảng cách tới oracle TB 4 bối cảnh; P̂ hiệu chuẩn trên tập phát triển của từng bản đồ. Cột "tỷ lệ cặp mở cổng" = '
             'phần cặp có ứng viên P̂ < τ.', '',
             '| τ | ' + ' | '.join(f'bản đồ {m} {s}' for m in (1, 2, 3) for s in ('PT', 'ĐL')) + ' | TB 6 | TB ĐL | mở cổng (ĐL) |',
             '|---|' + '---|' * 9]
    res = {}
    for m in (1, 2, 3):
        model = SuccessModel(P / MAPS[m][0]['dev'])
        for tag in ('dev', 'hold'):
            d = MapData(m, (tag,))
            base = d.anchor_choices()
            for tau in TAUS:
                ch = dict(base)
                ch['H1.2'] = {c: choose_gated(d, model, tau, v) for c, v in CONTEXTS.items()}
                g = d.gaps(ch)
                opened = np.mean([min(model.p(x) for x in d.F[i, :, 1]) < tau for i in range(len(d))])
                res[(m, tag, tau)] = (g['H1.2'], opened, g['H1'], g['bảng tra'], g['luôn FM2'])
    for tau in TAUS:
        cells = [res[(m, t, tau)][0] for m in (1, 2, 3) for t in ('dev', 'hold')]
        hold = [res[(m, 'hold', tau)][0] for m in (1, 2, 3)]
        op = [res[(m, 'hold', tau)][1] for m in (1, 2, 3)]
        lines.append(f'| {tau:.2f} | ' + ' | '.join(f'{x:.3f}' for x in cells) + f' | {np.mean(cells):.3f} | '
                     f'{np.mean(hold):.3f} | ' + ' / '.join(f'{x:.0%}' for x in op) + ' |')
    lines += ['', 'Mốc: ' + '; '.join(f'bản đồ {m} {t}: H1 {res[(m, t, 0.0)][2]:.3f}, bảng tra {res[(m, t, 0.0)][3]:.3f}, '
                                       f'luôn FM2 {res[(m, t, 0.0)][4]:.3f}' for m in (1, 2, 3) for t in ('dev', 'hold'))]
    for m in (1, 2, 3):
        mo = SuccessModel(P / MAPS[m][0]['dev'])
        lines.append(f'- P̂ bản đồ {m}: a = {mo.a:.3f}, b = {mo.b:.3f}; P̂(0,33) = {mo.p(0.33):.3f}, P̂(0,5) = {mo.p(0.5):.3f}')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
