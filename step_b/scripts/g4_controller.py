#!/usr/bin/env python3
"""G4 (step_b/PREREG_G4.md): lợi thế của H1 khi đổi bộ điều khiển bám đường RPP -> MPPI, trên cùng cặp mỗi bản đồ.

G4-P1: Δ = TB 3 bản đồ của [khoảng cách(H1) − khoảng cách(bảng tra)] dưới MPPI; bootstrap ghép cặp phân tầng theo bản đồ
(10 000 mẫu, seed 2027; cùng mẫu cặp cho hai bộ điều khiển); ủng hộ nếu cận trên 97,5% < 0. Phần còn lại là mô tả.
    python3 step_b/scripts/g4_controller.py --out bao_cao_3_ban_do/G4_bo_dieu_khien_MPPI.md
"""
import argparse

import numpy as np
import pandas as pd

from offline_data import CTX, MAPS, P, MapData

N_BOOT, SEED = 10000, 2027
STRATS = ['H1', 'bảng tra', 'luôn FM2', 'cố định']
CTRL = ('RPP', 'MPPI')


def paired(m):
    """MapData của hai bộ điều khiển và chỉ số của các cặp chung (đủ 4 planner ở cả hai)."""
    d = {'RPP': MapData(m, ('dev',)), 'MPPI': MapData(m, ('mppi',))}
    pos = {c: {k.split(':')[1]: i for i, k in enumerate(d[c].keys)} for c in CTRL}
    common = sorted(set(pos['RPP']) & set(pos['MPPI']), key=int)
    idx = {c: np.array([pos[c][p] for p in common]) for c in CTRL}
    return d, idx, [int(p) for p in common]


def outcome_table(m, pairs):
    rows = []
    for c, tag in zip(CTRL, ('dev', 'mppi')):
        df = pd.read_csv(P / MAPS[m][0][tag] / 'outcomes.csv')
        df = df[df.pair_id.isin(pairs)]
        g = df.groupby('planner').agg(success=('success', 'mean'), time_s=('time_s', 'median'),
                                      acc_rms=('acc_rms', 'median'), clr=('exec_clr_mean_m', 'median'))
        for pl, r in g.iterrows():
            rows.append(f'| {m} | {c} | {pl} | {r.success:.0%} | {r.time_s:.1f} | {r.acc_rms:.3f} | {r.clr:.3f} |')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    maps = (1, 2, 3)
    data = {m: paired(m) for m in maps}
    ch = {m: {c: data[m][0][c].anchor_choices() for c in CTRL} for m in maps}
    # G[b, bản đồ, bộ điều khiển, chiến lược]
    G = np.zeros((N_BOOT + 1, len(maps), len(CTRL), len(STRATS)))
    for b in range(N_BOOT + 1):
        for i, m in enumerate(maps):
            d, idx, pairs = data[m]
            s = np.arange(len(pairs)) if b == 0 else rng.integers(len(pairs), size=len(pairs))
            for j, c in enumerate(CTRL):
                g = d[c].gaps(ch[m][c], idx[c][s])
                G[b, i, j] = [g[k] for k in STRATS]
    h1, lk, fm = (STRATS.index(k) for k in ('H1', 'bảng tra', 'luôn FM2'))
    p1 = (G[:, :, 1, h1] - G[:, :, 1, lk]).mean(1)
    fm2 = (G[:, :, 1, h1] - G[:, :, 1, fm]).mean(1)
    inter = ((G[:, :, 1, h1] - G[:, :, 1, lk]) - (G[:, :, 0, h1] - G[:, :, 0, lk])).mean(1)
    rpp = (G[:, :, 0, h1] - G[:, :, 0, lk]).mean(1)

    def ci(x):
        lo, hi = np.percentile(x[1:], [2.5, 97.5])
        return f'{x[0]:+.3f} [{lo:+.3f}; {hi:+.3f}]', hi

    lines = ['# G4. Bộ điều khiển thứ hai (MPPI) — PREREG_G4.md', '',
             f'Bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}; cùng mẫu cặp cho RPP và MPPI. '
             'Khoảng cách chuẩn hoá tới oracle, TB 4 bối cảnh (nhỏ hơn tốt hơn).', '']
    for m in maps:
        d, idx, pairs = data[m]
        dl = np.abs(d['MPPI'].F[idx['MPPI'], :, 0] - d['RPP'].F[idx['RPP'], :, 0]).max()
        lines.append(f'- Bản đồ {m}: {len(pairs)} cặp chung; |L_MPPI − L_RPP| lớn nhất {dl:.3f} m')
    txt, hi = ci(p1)
    lines += ['', '| giả thuyết | Δ (TB 3 bản đồ) [95%] | cận trên 97,5% | kết luận |', '|---|---|---|---|',
              f'| G4-P1: H1 − bảng tra (MPPI) | {txt} | {hi:+.3f} | {"**ủng hộ**" if hi < 0 else "không ủng hộ"} |',
              '', '## Mô tả', '',
              f'- H1 − luôn FM2 (MPPI): {ci(fm2)[0]}',
              f'- H1 − bảng tra (RPP, cùng cặp): {ci(rpp)[0]}',
              f'- Tương tác [H1 − bảng tra]_MPPI − [H1 − bảng tra]_RPP: {ci(inter)[0]}', '',
              '| bản đồ | bộ điều khiển | ' + ' | '.join(STRATS) + ' | H1 − bảng tra [95%] |', '|---|---|' + '---|' * (len(STRATS) + 1)]
    for i, m in enumerate(maps):
        for j, c in enumerate(CTRL):
            dd = G[:, i, j, h1] - G[:, i, j, lk]
            lines.append(f'| {m} | {c} | ' + ' | '.join(f'{G[0, i, j, k]:.3f}' for k in range(len(STRATS))) +
                         f' | {ci(dd)[0]} |')
    lines += ['', '### Planner tốt nhất (oracle) giống nhau giữa RPP và MPPI', '',
              '| bản đồ | ' + ' | '.join(CTX) + ' |', '|---|' + '---|' * len(CTX)]
    for m in maps:
        d, idx, pairs = data[m]
        same = [np.mean(ch[m]['RPP']['oracle'][c][idx['RPP']] == ch[m]['MPPI']['oracle'][c][idx['MPPI']]) for c in CTX]
        lines.append(f'| {m} | ' + ' | '.join(f'{x:.0%}' for x in same) + ' |')
    lines += ['', '### Theo planner × bộ điều khiển (cùng cặp)', '',
              '| bản đồ | bộ điều khiển | planner | tới đích | thời gian trung vị (s) | gia tốc ngang RMS (m/s²) | '
              'khoảng hở thật TB (m) |', '|---|---|---|---|---|---|---|']
    for m in maps:
        lines += outcome_table(m, data[m][2])
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
