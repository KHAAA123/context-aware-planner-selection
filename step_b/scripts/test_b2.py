#!/usr/bin/env python3
"""Kiểm định B2 (step_b/PREREG_B2.md): chọn giữa các planner so với MỘT planner (FM2) có chi phí theo bối cảnh.

CW-FM2: FM2 với độ bão hoà s*(bản đồ, bối cảnh neo) cố định trước (S_STAR, từ hình học đường vạch của cặp phát triển,
cùng tiêu chí + trọng số + cổng rủi ro như H1.2; analysis/b2_chon_s.py). Đường của s* có d_min < d_safe
-> dùng FM2 gốc (s = 1,0) nếu FM2 gốc qua lọc. CW-FM2+: như CW-FM2, cộng luật neo của H1.3 cho chuyến khẩn (u > 0): nếu
P̂_pl(FM2, d_min(s*)) < P̂_pl(FM2, d_min(FM2 gốc)) − δ thì dùng FM2 gốc.
Giá trị của lượt biến thể chấm như mọi lượt: lượt hỏng nhận giá trị tệ nhất của cặp, tính trên 4 planner chuẩn (thời gian
×2); S0 chuẩn hoá min–max theo 4 planner chuẩn (không cắt). Khoảng cách CÓ DẤU (biến thể có thể tốt hơn oracle của bộ ba;
với chiến lược trong bộ ba, bằng khoảng cách của bài).
Họ B2, thứ tự cố định, một phía α = 0,025; bootstrap phân tầng theo bản đồ, 10 000 mẫu, seed 2030:
  B2-1 khoảng cách(REC) − khoảng cách(CW tương ứng) < 0   (REC = H1.3 & CW-FM2+ nếu H1.3 được dùng theo PREREG_H1_3 mục 5,
                                                           không thì H1.2 & CW-FM2; truyền bằng --rec)
  B2-2 khoảng cách(CW tương ứng) − khoảng cách(luôn FM2) < 0
    python3 step_b/scripts/test_b2.py --rec H1.3|H1.2 --out bao_cao_3_ban_do/kiem_dinh_B2.md
    python3 step_b/scripts/test_b2.py --rec H1.2 --sets h12 --fake-from-fm2   # kiểm mã: biến thể = FM2 gốc
"""
import argparse

import numpy as np
import pandas as pd

from evaluate_contexts import ALL, CONTEXTS, OUTCOME
from h1_3 import DELTA, PlannerSuccessModel
from offline_data import MAPS, P, higher_better
from test_h1_3 import N_BOOT, SEED, build, ci
from test_h1_3_phu_luc import filtered
from evaluate_contexts import dominant

S_STAR = {1: {'S0': 0.4, 'S1': 0.4, 'S2': 0.4, 'S3': 3.0},
          2: {'S0': 3.0, 'S1': 1.0, 'S2': 3.0, 'S3': 3.0},
          3: {'S0': 0.4, 'S1': 0.4, 'S2': 0.4, 'S3': 2.5}}
B2_DIRS = {1: 'step_b/results_b2', 2: 'map2_clinic/results_b2', 3: 'map3_hospital/results_b2'}
STRATS = ['H1.3', 'H1.2', 'CW-FM2+', 'CW-FM2', 'FV', 'luôn FM2']


def pname(s):
    return 'FM2' if s == 1.0 else f'FM2_s{int(round(s * 100)):03d}'


def extended(m, tag, d, fake):
    """Giá trị đã phạt (n, 4 + số biến thể) cho các cặp của MapData d; cột = ALL + biến thể; và d_min đường vạch."""
    std = pd.read_csv(P / MAPS[m][0][tag] / 'outcomes.csv')
    var_names = sorted({pname(s) for s in S_STAR[m].values()} - {'FM2'})
    if fake:
        var = pd.concat([std[std.planner == 'FM2'].assign(planner=v) for v in var_names])
    else:
        var = pd.read_csv(P / B2_DIRS[m] / 'outcomes.csv')
    allo = pd.concat([std, var]).set_index(['pair_id', 'planner'])
    cols = ALL + var_names
    pids = [int(k.split(':')[1]) for k in d.keys]
    V = {c: np.zeros((len(pids), len(cols))) for c in CONTEXTS}
    dmin = np.zeros((len(pids), len(cols)))
    for i, pid in enumerate(pids):
        g = allo.loc[pid].reindex(cols)
        ok = g.success == 1
        stdmask = np.array([c in ALL for c in cols])
        dmin[i] = g.d_min.to_numpy(float)
        pen = {}
        for ctx, (col, hi) in OUTCOME.items():
            v = g[col].astype(float).copy()
            ref = v[stdmask & ok.to_numpy()] if (stdmask & ok.to_numpy()).any() else v[stdmask].dropna()
            if len(ref):
                worst = ref.min() if hi else ref.max() * (2 if col == 'time_s' else 1)
                v[~ok] = worst
            pen[ctx] = v.to_numpy(float)
            V[ctx][i] = pen[ctx]
        comp = np.zeros(len(cols))
        for ctx, (col, hi) in OUTCOME.items():
            s = pen[ctx][stdmask]
            lo, span = s.min(), s.max() - s.min()
            r = (pen[ctx] - lo) / span if span > 0 else np.ones(len(cols))
            comp += r if hi else 1 - r
        V['S0 bình thường'][i] = comp / len(OUTCOME)
    return cols, V, dmin


def sgaps(V, choices, cand_cols, idx):
    """Khoảng cách có dấu tới oracle (3 ứng viên), TB 4 bối cảnh neo."""
    n = np.arange(len(idx))
    out = {k: 0.0 for k in choices}
    for c in CONTEXTS:
        v = V[c][idx]
        vc = v[:, cand_cols]
        hi = higher_better(c)
        o = v[n, np.array(cand_cols)[vc.argmax(1) if hi else vc.argmin(1)]].mean()
        singles = v[:, :4].mean(0)
        worst = singles.min() if hi else singles.max()
        den = abs(o - worst)
        for k, ch in choices.items():
            mu = v[n, ch[c][idx]].mean()
            out[k] += ((o - mu) if hi else (mu - o)) / den / len(CONTEXTS) if den > 0 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rec', required=True, choices=['H1.3', 'H1.2'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--sets', default='h13')
    ap.add_argument('--fake-from-fm2', action='store_true')
    args = ap.parse_args()
    cw = 'CW-FM2+' if args.rec == 'H1.3' else 'CW-FM2'
    sets, info = [], []
    for m in (1, 2, 3):
        d, ch, _ = build(m, args.sets)
        cols, V, dmin = extended(m, args.sets, d, args.fake_from_fm2)
        for c in CONTEXTS:   # 4 planner chuẩn phải khớp chấm điểm chính
            assert np.allclose(V[c][:, :4], d.V[c], equal_nan=True), (m, c)
        pm = PlannerSuccessModel(P / MAPS[m][0]['dev'], d.cands)
        n, base = len(d), cols.index('FM2')
        safe = d.sel.d_safe
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2')) for i in range(n)])
                      for c, v in CONTEXTS.items()}}
        cwf, cwp, n_fb, n_anchor = {}, {}, 0, 0
        for c, v in CONTEXTS.items():
            j = cols.index(pname(S_STAR[m][c.split()[0]]))
            a, b = np.full(n, j), np.full(n, j)
            for i in range(n):
                if j != base and not dmin[i, j] >= safe and dmin[i, base] >= safe:
                    a[i] = b[i] = base
                    n_fb += 1
                elif v[0] > 0 and j != base and dmin[i, base] >= safe and \
                        pm.p('FM2', dmin[i, j]) < pm.p('FM2', dmin[i, base]) - DELTA:
                    b[i] = base
                    n_anchor += 1
            cwf[c], cwp[c] = a, b
        sel['CW-FM2'], sel['CW-FM2+'] = cwf, cwp
        cand_cols = [cols.index(p) for p in d.cands]
        sets.append((d, V, sel, cand_cols))
        info.append(f'- Bản đồ {m}: {n} cặp; s* = {S_STAR[m]}; biến thể không qua lọc -> FM2 gốc: {n_fb} (cặp × bối cảnh); '
                    f'neo chuyến khẩn của CW-FM2+: {n_anchor} cặp')
    rng = np.random.default_rng(SEED)
    G = np.zeros((N_BOOT + 1, 3, len(STRATS)))
    for b in range(N_BOOT + 1):
        for i, (d, V, sel, cc) in enumerate(sets):
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = sgaps(V, sel, cc, idx)
            G[b, i] = [g[s] for s in STRATS]
    k = {s: j for j, s in enumerate(STRATS)}
    L = [f'# Kiểm định B2 (PREREG_B2.md), tập "{args.sets}"' + (' — KIỂM MÃ: biến thể = FM2 gốc' if args.fake_from_fm2 else ''),
         '', f'REC = {args.rec}, CW tương ứng = {cw}. Bootstrap phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}; một phía '
         'α = 0,025; thứ tự cố định B2-1 → B2-2. Khoảng cách có dấu (nhỏ hơn là tốt hơn).', ''] + info
    L += ['', '| bước | so sánh (TB 3 bản đồ) | ước lượng | khoảng 95% | kết luận |', '|---|---|---|---|---|']
    alive = True
    for code, a, b in (('B2-1', args.rec, cw), ('B2-2', cw, 'luôn FM2')):
        e, lo, hi = ci((G[:, :, k[a]] - G[:, :, k[b]]).mean(1))
        ok = hi < 0
        verdict = ('**ủng hộ**' if ok else 'không ủng hộ') if alive else '(mô tả) ' + ('đạt' if ok else 'không đạt')
        L.append(f'| {code} | {a} − {b} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {verdict} |')
        alive = alive and ok
    L += ['', '## Mô tả', '', '| so sánh (TB 3 bản đồ) | ước lượng [95%] |', '|---|---|']
    for a, b in (('H1.3', 'CW-FM2+'), ('H1.2', 'CW-FM2'), ('CW-FM2+', 'CW-FM2'), ('CW-FM2', 'FV'), ('CW-FM2+', 'FV')):
        e, lo, hi = ci((G[:, :, k[a]] - G[:, :, k[b]]).mean(1))
        L.append(f'| {a} − {b} | {e:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    L += ['', '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 | TB |', '|---|---|---|---|---|']
    for s in STRATS:
        L.append(f'| {s} | ' + ' | '.join(f'{G[0, i, k[s]]:+.3f}' for i in range(3)) + f' | {G[0, :, k[s]].mean():+.3f} |')
    L += ['', '## Đơn vị vật lý theo bối cảnh neo (đã phạt) và tỷ lệ tới đích', '',
          '| bản đồ | chiến lược | S1 thời gian (s) | S2 acc_rms | S3 khoảng hở (m) |', '|---|---|---|---|---|']
    for m, (d, V, sel, _) in zip((1, 2, 3), sets):
        n = np.arange(len(d))
        for s in STRATS:
            L.append(f'| {m} | {s} | ' + ' | '.join(f'{V[c][n, sel[s][c]].mean():.3f}' for c in list(CONTEXTS)[1:]) + ' |')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
