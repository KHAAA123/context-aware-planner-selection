#!/usr/bin/env python3
"""Kiểm định step_b/PREREG_H1_2.md trên cặp MỚI (seed 2028) của 3 bản đồ + mô tả chuyến dài bản đồ 3 (seed 2029).

Q1 (chính): Δ = TB 3 bản đồ của [khoảng cách(H1.2) − khoảng cách(H1)] < 0. Q2 (không kém, từng bản đồ 1 và 3): cận trên
97,5% của hiệu < +0,02. Q3 (lặp lại lần 3): TB 3 bản đồ của [khoảng cách(H1) − khoảng cách(bảng tra)] < 0. Bootstrap ghép
cặp phân tầng theo bản đồ, 10 000 mẫu, seed 2028; một phía α = 0,025.
    python3 step_b/scripts/test_h1_2.py --out bao_cao_3_ban_do/kiem_dinh_H1_2.md [--sets dev]   # --sets dev: kiểm mã
"""
import argparse

import numpy as np

from evaluate_contexts import CONTEXTS
from h1_1 import SuccessModel
from h1_2 import TAU, choose, choose_h11, gated
from offline_data import MAPS, P, MapData

N_BOOT, SEED, MARGIN = 10000, 2028, 0.02
STRATS = ['H1.2', 'H1', 'H1.1', 'bảng tra', 'luôn FM2', 'cố định']


def build(m, tag):
    d = MapData(m, (tag,))
    model = SuccessModel(P / MAPS[m][0]['dev'])
    ch = d.anchor_choices()
    ch['H1.2'] = {c: choose(d, model, v) for c, v in CONTEXTS.items()}
    ch['H1.1'] = {c: choose_h11(d, model, v) for c, v in CONTEXTS.items()}
    opened = np.mean([gated(d, i, model)[1] for i in range(len(d))])
    return d, ch, opened


def boot(sets, rng):
    """G[b, tập, chiến lược]; b = 0 là ước lượng trên mẫu gốc."""
    G = np.zeros((N_BOOT + 1, len(sets), len(STRATS)))
    for b in range(N_BOOT + 1):
        for i, (d, ch, _) in enumerate(sets):
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = d.gaps(ch, idx)
            G[b, i] = [g[k] for k in STRATS]
    return G


def ci(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return x[0], lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--sets', default='h12', help="'h12' (kiểm định) hoặc 'dev' (kiểm mã trên dữ liệu đã thấy)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    sets = [build(m, args.sets) for m in (1, 2, 3)]
    G = boot(sets, rng)
    k = {s: STRATS.index(s) for s in STRATS}
    q1 = (G[:, :, k['H1.2']] - G[:, :, k['H1']]).mean(1)
    q3 = (G[:, :, k['H1']] - G[:, :, k['bảng tra']]).mean(1)
    lines = [f'# Kiểm định H1.2 (PREREG_H1_2.md), tập "{args.sets}"', '',
             f'τ = {TAU}; bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}. Δ < 0: vế trái tốt hơn.', '']
    for m, (d, _, op) in zip((1, 2, 3), sets):
        lines.append(f'- Bản đồ {m}: {len(d)} cặp đủ 4 planner; cổng mở ở {op:.0%} cặp')
    lines += ['', '| giả thuyết | ước lượng | khoảng 95% | cận trên 97,5% | kết luận |', '|---|---|---|---|---|']
    for lab, x in (('Q1: H1.2 − H1 (TB 3 bản đồ)', q1), ('Q3: H1 − bảng tra (TB 3 bản đồ)', q3)):
        e, lo, hi = ci(x)
        lines.append(f'| {lab} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {hi:+.3f} | {"**ủng hộ**" if hi < 0 else "không ủng hộ"} |')
    for i, m in ((0, 1), (2, 3)):
        e, lo, hi = ci(G[:, i, k['H1.2']] - G[:, i, k['H1']])
        lines.append(f'| Q2: H1.2 − H1 bản đồ {m} (không kém, lề +{MARGIN}) | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {hi:+.3f} | '
                     f'{"**không kém**" if hi < MARGIN else "chưa chứng minh không kém"} |')
    lines += ['', '## Theo bản đồ (mô tả)', '', '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    for s in STRATS:
        lines.append(f'| {s} | ' + ' | '.join(f'{G[0, i, k[s]]:.3f}' for i in range(3)) + ' |')
    lines += ['', '| hiệu theo bản đồ [95%] | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    for a, b in (('H1.2', 'H1'), ('H1.2', 'bảng tra'), ('H1.2', 'luôn FM2'), ('H1', 'bảng tra'), ('H1', 'luôn FM2')):
        cells = []
        for i in range(3):
            e, lo, hi = ci(G[:, i, k[a]] - G[:, i, k[b]])
            cells.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        lines.append(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')
    if args.sets == 'h12' and (P / MAPS[3][0]['long'] / 'outcomes.csv').exists():
        d, ch, op = build(3, 'long')
        g = d.gaps(ch)
        L = d.F[:, :, 0].min(1)
        lines += ['', f'## Chuyến dài bản đồ 3 (mô tả, {len(d)} cặp, L ngắn nhất {L.min():.0f}–{L.max():.0f} m; cổng mở {op:.0%})', '',
                  '| ' + ' | '.join(STRATS) + ' |', '|' + '---|' * len(STRATS),
                  '| ' + ' | '.join(f'{g[s]:.3f}' for s in STRATS) + ' |']
        Gl = boot([(d, ch, op)], np.random.default_rng(SEED))
        for a, b in (('H1', 'bảng tra'), ('H1', 'luôn FM2'), ('H1.2', 'H1')):
            e, lo, hi = ci(Gl[:, 0, k[a]] - Gl[:, 0, k[b]])
            lines.append(f'- {a} − {b}: {e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
