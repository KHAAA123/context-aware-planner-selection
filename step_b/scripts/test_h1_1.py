#!/usr/bin/env python3
"""Kiểm định xác nhận P1, P2 của step_b/PREREG_H1_1.md trên tập cặp độc lập của 3 bản đồ.

P1: H1.1 có khoảng cách tới oracle nhỏ hơn H1; P2: H1 nhỏ hơn bảng tra. Thống kê Δ = trung bình 3 bản đồ của hiệu
khoảng cách (trung bình 4 bối cảnh, cùng cách tính với evaluate_contexts.py, bản D1). Bootstrap ghép cặp phân tầng theo
bản đồ, 10 000 mẫu, seed 2027; mỗi giả thuyết một phía α = 0,025: ủng hộ nếu cận trên 97,5% của Δ < 0.
    python3 step_b/scripts/test_h1_1.py --out bao_cao_3_ban_do/kiem_dinh_H1_1.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'step_a_screening' / 'scripts'))
from common import GridMap  # noqa: E402
from context_selector import ContextSelector  # noqa: E402
from evaluate_contexts import ALL, CONTEXTS, LOOKUP, OUTCOME, context_scores, dominant  # noqa: E402
from h1_1 import SuccessModel  # noqa: E402
from h1_1 import rows as h11_rows  # noqa: E402

P = Path(__file__).resolve().parents[2]
MAPS = [('Bản đồ 1', 'step_b/results_holdout', 'step_b/results', 'step_a_screening/maps/hospital.yaml'),
        ('Bản đồ 2', 'map2_clinic/results_holdout', 'map2_clinic/results_stepB', 'map2_clinic/maps/clinic.yaml'),
        ('Bản đồ 3', 'map3_hospital/results_holdout', 'map3_hospital/results_stepB', 'map3_hospital/maps/hospital3.yaml')]
N_BOOT, SEED = 10000, 2027
STRATS = [f'luôn {p}' for p in ALL] + ['bảng tra', 'H1', 'H1.1', 'oracle']


def map_values(hold, calib, map_yaml):
    """Mảng giá trị (chiến lược × bối cảnh × cặp) trên tập độc lập của một bản đồ."""
    df = pd.read_csv(P / hold / 'outcomes.csv')
    pr = pd.read_csv(P / hold / 'pairs_H.csv').set_index('pair_id')
    sel, gm, model = ContextSelector(), GridMap(P / map_yaml), SuccessModel(P / calib)
    pairs = sorted(set(df.pair_id))
    invalid = [p for p in pairs if min(gm.clearance(pr.loc[p, 'sx'], pr.loc[p, 'sy'])[0],
                                       gm.clearance(pr.loc[p, 'gx'], pr.loc[p, 'gy'])[0]) < sel.d_safe]
    full = [p for p in pairs if p not in invalid and set(ALL) <= set(df[df.pair_id == p].planner)]
    df = df[df.pair_id.isin(full)]
    sc, planned, cands = context_scores(df), df.set_index(['pair_id', 'planner']), sel.candidates
    V = np.zeros((len(STRATS), len(CONTEXTS), len(full)))
    for j, (ctx, c) in enumerate(CONTEXTS.items()):
        hi = True if ctx == 'S0 bình thường' else OUTCOME[ctx][1]
        for i, pid in enumerate(full):
            val = {p: sc.loc[(pid, p), ctx] for p in ALL}
            ch = {'H1': sel.select(h11_rows(planned, pid, cands), *c)['chosen'],
                  'H1.1': sel.select(h11_rows(planned, pid, cands, model, True), *c)['chosen'],
                  'bảng tra': LOOKUP[dominant(*c)],
                  'oracle': (max if hi else min)(cands, key=lambda p: val[p])}
            for k, s in enumerate(STRATS):
                V[k, j, i] = val[s[5:]] if s.startswith('luôn ') else val[ch[s]]
    return V, len(full), invalid, model


def gaps(means):
    """means: (chiến lược × bối cảnh) -> khoảng cách chuẩn hoá tới oracle, trung bình 4 bối cảnh, theo chiến lược."""
    out = np.zeros(len(STRATS))
    singles = [STRATS.index(f'luôn {p}') for p in ALL]
    o = STRATS.index('oracle')
    for j, ctx in enumerate(CONTEXTS):
        hi = True if ctx == 'S0 bình thường' else OUTCOME[ctx][1]
        sv = means[singles, j]
        sv = sv[~np.isnan(sv)]
        worst = sv.min() if hi else sv.max()
        den = abs(means[o, j] - worst)
        out += np.abs(means[o, j] - means[:, j]) / den if den > 0 else 0.0
    return out / len(CONTEXTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--dev', action='store_true',
                    help='kiểm tra mã trên dữ liệu PHÁT TRIỂN (phải khớp evaluate_contexts.py), không phải kiểm định')
    args = ap.parse_args()
    data = [(name, *map_values(c if args.dev else h, c, m)) for name, h, c, m in MAPS]
    rng = np.random.default_rng(SEED)
    k1, k11, kl = STRATS.index('H1'), STRATS.index('H1.1'), STRATS.index('bảng tra')
    G = np.zeros((N_BOOT + 1, len(data), len(STRATS)))
    for b in range(N_BOOT + 1):
        for m, (_, V, n, _, _) in enumerate(data):
            idx = np.arange(n) if b == 0 else rng.integers(n, size=n)
            G[b, m] = gaps(V[:, :, idx].mean(axis=2))
    d1 = (G[:, :, k11] - G[:, :, k1]).mean(axis=1)
    d2 = (G[:, :, k1] - G[:, :, kl]).mean(axis=1)
    lines = ['# Kiểm định xác nhận H1.1 trên tập cặp độc lập (PREREG_H1_1.md)', '',
             f'Bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}. Δ < 0: vế trái tốt hơn.', '']
    for name, _, n, invalid, model in data:
        lines.append(f'- {name}: {n} cặp đủ 4 planner (loại không hợp lệ: {invalid}); hiệu chuẩn P̂: a = {model.a:.3f}, '
                     f'b = {model.b:.3f} ({model.n} lượt phát triển), d_min ứng P̂ = 0,9: {model.d_at(0.9):.3f} m')
    lines += ['', '| giả thuyết | Δ (TB 3 bản đồ) | khoảng 95% | cận trên 97,5% | kết luận |', '|---|---|---|---|---|']
    for lab, d in (('P1: H1.1 − H1', d1), ('P2: H1 − bảng tra', d2)):
        lo, hi = np.percentile(d[1:], [2.5, 97.5])
        lines.append(f'| {lab} | {d[0]:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {hi:+.3f} | '
                     f'{"**ủng hộ**" if hi < 0 else "không ủng hộ"} |')
    lines += ['', '## Theo từng bản đồ (mô tả)', '', '| chiến lược | ' + ' | '.join(n for n, *_ in data) + ' |',
              '|---|' + '---|' * len(data)]
    for k, s in enumerate(STRATS):
        lines.append(f'| {s} | ' + ' | '.join(f'{G[0, m, k]:.3f}' for m in range(len(data))) + ' |')
    lines += ['', '| hiệu theo bản đồ | ' + ' | '.join(n for n, *_ in data) + ' |', '|---|' + '---|' * len(data)]
    for lab, a, b_ in (('H1.1 − H1', k11, k1), ('H1 − bảng tra', k1, kl), ('H1.1 − bảng tra', k11, kl)):
        cells = []
        for m in range(len(data)):
            d = G[:, m, a] - G[:, m, b_]
            lo, hi = np.percentile(d[1:], [2.5, 97.5])
            cells.append(f'{d[0]:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        lines.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
