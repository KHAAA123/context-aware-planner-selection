#!/usr/bin/env python3
"""Kiểm định B1 (step_b/PREREG_B1.md): bộ chọn so với quy tắc cố định khi bố cục hẹp dần (bản đồ 3, mức L0–L3), và so với
FM2 chỉnh chi phí theo bối cảnh trên cặp hoàn toàn mới.

Dữ liệu: 100 cặp seed 2031 (map3_hospital/results_b1/pairs_H_khoa.csv) × 4 mức × 5 planner (AStar, ThetaStar, FM2, Voronoi,
FM2_s250), giao thức lập một lần như lượt chính. Thư mục map3_hospital/results_b1/L{k}/ (gộp hai nửa).
Mô hình và bảng KHÔNG khớp lại: H1.3 / H1.2 dùng P̂ của tập phát triển bản đồ 3 (L0); DL = bảng học trên tập phát triển bản đồ
3; FV, CW-tuned như test_b6.py (CW-tuned bản đồ 3: S0 2,5 / S1 1,0 / S2 1,0 / S3 2,5, chọn trên seed 2030 không vạch lại).
Chấm như test_b6.py, trong từng mức (oracle, mẫu số theo mức). Phân tích trên các cặp đủ 4 planner chuẩn ở CẢ bốn mức;
bootstrap ghép theo cặp (cùng cặp ở mọi mức), 10 000 mẫu, seed 2031; một phía α = 0,025; mỗi họ thứ tự cố định.
  Họ A  (lặp lại trên cặp mới, L0): A1 khoảng cách H1.3 − luôn FM2 < 0
  Họ N  (TB L1–L3):                 N1 H1.3 − FV < +0,02 -> N2 H1.3 − DL < +0,02 -> N3 H1.3 − luôn FM2 < 0
  Họ CW (TB L0–L3):                 CW1 H1.3 − CW-tuned < +0,02 -> CW2 H1.3 − CW-tuned < 0
    python3 step_b/scripts/test_b1.py --out bao_cao_3_ban_do/kiem_dinh_B1.md
    python3 step_b/scripts/test_b1.py --kiem-ma   # kiểm mã: 4 "mức" giả = seed 2030 bản đồ 3 không vạch lại (h13 + b2)
"""
import argparse
import shutil

import numpy as np
import pandas as pd

import test_b6
from evaluate_contexts import ALL, CONTEXTS, dominant
from offline_data import MAPS, P
from test_b2 import sgaps
from test_h1_3 import N_BOOT, build, ci
from test_h1_3_phu_luc import MARGIN, dev_tables, filtered

SEED = 2031
LEVELS = (0, 1, 2, 3)
VAR = 'FM2_s250'
S_TUNED = test_b6.S_TUNED[3]
STRATS = ['H1.3', 'H1.2', 'FV', 'DL', 'CW-tuned', 'luôn FM2', 'luôn FM2_s250', 'luôn AStar', 'luôn ThetaStar',
          'luôn Voronoi']
DIFFS = ['luôn FM2', 'FV', 'DL', 'CW-tuned', 'luôn FM2_s250']


def prepare(k, kiem_ma):
    m = 30 + k
    if kiem_ma:
        MAPS[m] = ({'b1': 'map3_hospital/results_h13', 'dev': MAPS[3][0]['dev']}, MAPS[3][1])
        full = pd.concat([pd.read_csv(P / 'map3_hospital/results_h13/outcomes.csv'),
                          pd.read_csv(P / 'map3_hospital/results_b2/outcomes.csv')])
    else:
        src = P / 'map3_hospital' / 'results_b1' / f'L{k}'
        full = pd.read_csv(src / 'outcomes.csv')
        std = src / 'chuan'
        std.mkdir(exist_ok=True)
        full[full.planner.isin(ALL)].to_csv(std / 'outcomes.csv', index=False)
        shutil.copy(src / 'pairs_H.csv', std / 'pairs_H.csv')
        MAPS[m] = ({'b1': f'map3_hospital/results_b1/L{k}/chuan', 'dev': MAPS[3][0]['dev']},
                   f'map3_hospital/b1/L{k}.yaml')
    test_b6.VAR[m] = VAR
    return m, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--kiem-ma', action='store_true')
    args = ap.parse_args()
    tab, _ = dev_tables()
    lv = {}
    for k in LEVELS:
        m, full = prepare(k, args.kiem_ma)
        d, ch, binfo = build(m, 'b1')
        cols, V, dmin, okm = test_b6.extended(m, d, full)
        n, base, j = len(d), cols.index('FM2'), cols.index(VAR)
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],
               'luôn FM2_s250': {c: np.full(n, j) for c in CONTEXTS},
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2'))
                                   for i in range(n)]) for c, v in CONTEXTS.items()},
               'DL': {c: np.full(n, ALL.index(tab[3][c])) for c in CONTEXTS}}
        for p in ('AStar', 'ThetaStar', 'Voronoi'):
            sel[f'luôn {p}'] = ch[f'luôn {p}']
        cw = {}
        for c in CONTEXTS:
            if S_TUNED[c.split()[0]] == 1.0:
                cw[c] = np.full(n, base)
            else:
                fb = (~(dmin[:, j] >= d.sel.d_safe)) & (dmin[:, base] >= d.sel.d_safe)
                cw[c] = np.where(fb, base, j)
        sel['CW-tuned'] = cw
        pids = [int(x.split(':')[1]) for x in d.keys]
        lv[k] = dict(d=d, V=V, sel=sel, cc=[cols.index(p) for p in d.cands], okm=okm, cols=cols, pids=pids,
                     gate=binfo['gate'], override=binfo['override'])
    common = sorted(set.intersection(*(set(lv[k]['pids']) for k in LEVELS)))
    for k in LEVELS:
        pos = {p: i for i, p in enumerate(lv[k]['pids'])}
        lv[k]['ix'] = np.array([pos[p] for p in common])
    nc = len(common)
    rng = np.random.default_rng(SEED)
    G = np.zeros((N_BOOT + 1, len(LEVELS), len(STRATS)))
    for b in range(N_BOOT + 1):
        r = np.arange(nc) if b == 0 else rng.integers(nc, size=nc)
        for q, k in enumerate(LEVELS):
            x = lv[k]
            g = sgaps(x['V'], x['sel'], x['cc'], x['ix'][r])
            G[b, q] = [g[s] for s in STRATS]
    s_ = {s: q for q, s in enumerate(STRATS)}

    def dif(a, b_, levels):
        idx = [LEVELS.index(k) for k in levels]
        return (G[:, idx, s_[a]] - G[:, idx, s_[b_]]).mean(1)

    fams = [('A', [('A1', 'L0: khoảng cách H1.3 − luôn FM2', dif('H1.3', 'luôn FM2', (0,)), 0.0)]),
            ('N', [('N1', f'TB L1–L3: H1.3 − FV, lề +{MARGIN}', dif('H1.3', 'FV', (1, 2, 3)), MARGIN),
                   ('N2', f'TB L1–L3: H1.3 − DL, lề +{MARGIN}', dif('H1.3', 'DL', (1, 2, 3)), MARGIN),
                   ('N3', 'TB L1–L3: H1.3 − luôn FM2', dif('H1.3', 'luôn FM2', (1, 2, 3)), 0.0)]),
            ('CW', [('CW1', f'TB L0–L3: H1.3 − CW-tuned, lề +{MARGIN}', dif('H1.3', 'CW-tuned', LEVELS), MARGIN),
                    ('CW2', 'TB L0–L3: H1.3 − CW-tuned', dif('H1.3', 'CW-tuned', LEVELS), 0.0)])]
    title = 'KIỂM MÃ (4 mức giả = seed 2030 bản đồ 3 không vạch lại)' if args.kiem_ma else 'bốn mức bố cục bản đồ 3, cặp seed 2031'
    L = [f'# Kiểm định B1 (PREREG_B1.md) — {title}', '',
         f'Cặp đủ 4 planner chuẩn ở cả 4 mức: {nc}. Bootstrap ghép theo cặp, {N_BOOT} mẫu, seed {SEED}; một phía α = 0,025; '
         'mỗi họ thứ tự cố định. Khoảng cách có dấu (nhỏ hơn là tốt hơn).', '']
    for k in LEVELS:
        x = lv[k]
        L.append(f'- L{k}: {len(x["pids"])} cặp đủ; cổng H1.2 mở {x["gate"]:.0%}; luật neo H1.3 đổi {x["override"]:.0%} chuyến '
                 'khẩn; tới đích ' + ', '.join(f'{p} {v:.2f}' for p, v in zip(x['cols'], x['okm'][x['ix']].mean(0))))
    L += ['', '| họ | bước | so sánh | ước lượng | khoảng 95% | đạt khi cận trên < | kết luận |', '|---|---|---|---|---|---|---|']
    for fam, tests in fams:
        alive = True
        for code, lab, x, thr in tests:
            e, lo, hi = ci(x)
            ok = hi < thr
            verdict = ('**ủng hộ**' if ok else 'không ủng hộ') if alive else ('(mô tả) ' + ('đạt' if ok else 'không đạt'))
            L.append(f'| {fam} | {code} | {lab} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {thr:+.2f} | {verdict} |')
            alive = alive and ok
    L += ['', '## Khoảng cách theo mức (mô tả)', '', '| chiến lược | L0 | L1 | L2 | L3 |', '|---|---|---|---|---|']
    for s in STRATS:
        L.append(f'| {s} | ' + ' | '.join(f'{G[0, q, s_[s]]:+.3f}' for q in range(len(LEVELS))) + ' |')
    L += ['', '## Hiệu H1.3 − X theo mức và độ dốc theo chỉ số mức (mô tả)', '',
          '| X | L0 | L1 | L2 | L3 | độ dốc / mức [95%] |', '|---|---|---|---|---|---|']
    xs = np.array(LEVELS, float) - np.mean(LEVELS)
    for s in DIFFS:
        D = G[:, :, s_['H1.3']] - G[:, :, s_[s]]
        cells = []
        for q in range(len(LEVELS)):
            e, lo, hi = ci(D[:, q])
            cells.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        e, lo, hi = ci(D @ xs / (xs @ xs))
        L.append(f'| {s} | ' + ' | '.join(cells) + f' | {e:+.4f} [{lo:+.4f}; {hi:+.4f}] |')
    L += ['', '## Đơn vị vật lý theo bối cảnh neo (đã phạt) và tỷ lệ tới đích', '',
          '| mức | chiến lược | S1 thời gian (s) | S2 acc_rms | S3 khoảng hở (m) | tới đích S0/S1/S2/S3 |', '|---|---|---|---|---|---|']
    S1, S2, S3 = list(CONTEXTS)[1:]
    for k in LEVELS:
        x = lv[k]
        ix = x['ix']
        for s in STRATS:
            ok = '/'.join(f'{x["okm"][ix, x["sel"][s][c][ix]].mean():.2f}' for c in CONTEXTS)
            L.append(f'| L{k} | {s} | ' + ' | '.join(f'{x["V"][c][ix, x["sel"][s][c][ix]].mean():.3f}' for c in (S1, S2, S3))
                     + f' | {ok} |')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
