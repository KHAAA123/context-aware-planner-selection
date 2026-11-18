#!/usr/bin/env python3
"""Kiểm định B6 (step_b/PREREG_B6.md): kết luận của H1.3 có còn đứng khi Nav2 VẠCH LẠI ĐỊNH KỲ + PHỤC HỒI (cây hành vi mặc định
navigate_to_pose_w_replanning_and_recovery), và một FM2 chỉnh chi phí theo bối cảnh (CW-tuned) có đuổi kịp H1.3 không.

Dữ liệu: 300 cặp seed 2030 đã khoá, chạy lại dưới điều kiện vạch lại (`*/results_b6`): 4 planner chuẩn + 1 biến thể FM2
(bản đồ 1, 2: FM2_s300; bản đồ 3: FM2_s250). Bộ chọn (H1.3, H1.2, FV, DL) chọn MỘT LẦN ở đầu chuyến, từ đường ban đầu, với
mô hình và hệ số đã khoá (không khớp lại); planner được chọn dùng cho mọi lần vạch lại.
CW-tuned: s theo (bản đồ, bối cảnh neo) = s tốt nhất trên dữ liệu seed 2030 KHÔNG vạch lại (KET_QUA_CHINH_THUC.md mục 5.1);
đường của s không qua lọc d_min -> FM2 gốc (như CW-FM2).
Chấm điểm: như test_b2.py (lượt biến thể phạt theo 4 planner chuẩn, khoảng cách có dấu; với chiến lược trong bộ ba bằng
khoảng cách của bài). Bootstrap ghép cặp phân tầng theo bản đồ, 10 000 mẫu, seed 2030; một phía α = 0,025.
  Họ B6 (thứ tự cố định): B6-1 khoảng cách H1.3 − luôn FM2 < 0
                          B6-2 khoảng hở chuyến đông người H1.3 − FM2 > 0 m
                          B6-3 thời gian chuyến khẩn H1.3 − FM2 < +1,5 s (không kém)
  Họ CW (riêng):          CW-1 H1.3 − CW-tuned < +0,02 (không kém) -> CW-2 H1.3 − CW-tuned < 0 (tốt hơn)
  Họ P6 (riêng):          P6-1 H1.3 − FV < +0,02 -> P6-2 H1.3 − DL < +0,02
    python3 step_b/scripts/test_b6.py --out bao_cao_3_ban_do/kiem_dinh_B6.md
    python3 step_b/scripts/test_b6.py --kiem-ma      # kiểm mã trên seed 2030 KHÔNG vạch lại (results_h13 + results_b2)
"""
import argparse
import shutil

import numpy as np
import pandas as pd

from evaluate_contexts import ALL, CONTEXTS, OUTCOME, dominant
from offline_data import MAPS, P, higher_better
from test_b2 import sgaps
from test_h1_3 import MARGIN_S, N_BOOT, SEED, build, ci
from test_h1_3_phu_luc import MARGIN, dev_tables, filtered

B6_DIRS = {1: 'step_b/results_b6', 2: 'map2_clinic/results_b6', 3: 'map3_hospital/results_b6'}
H13_DIRS = {1: 'step_b/results_h13', 2: 'map2_clinic/results_h13', 3: 'map3_hospital/results_h13'}
B2_DIRS = {1: 'step_b/results_b2', 2: 'map2_clinic/results_b2', 3: 'map3_hospital/results_b2'}
VAR = {1: 'FM2_s300', 2: 'FM2_s300', 3: 'FM2_s250'}
S_TUNED = {1: {'S0': 3.0, 'S1': 3.0, 'S2': 1.0, 'S3': 3.0},      # KET_QUA_CHINH_THUC.md mục 5.1 (CW-best)
           2: {'S0': 1.0, 'S1': 1.0, 'S2': 1.0, 'S3': 3.0},
           3: {'S0': 2.5, 'S1': 1.0, 'S2': 1.0, 'S3': 2.5}}
STRATS = ['H1.3', 'H1.2', 'CW-tuned', 'FV', 'DL', 'luôn FM2', 'luôn biến thể FM2', 'luôn AStar', 'luôn ThetaStar',
          'luôn Voronoi']
S0, S1, S2, S3 = list(CONTEXTS)


def prepare(m, kiem_ma):
    """Đăng ký tập 'b6' cho MapData (chỉ 4 planner chuẩn) và trả về outcomes đầy đủ (chuẩn + biến thể)."""
    if kiem_ma:
        MAPS[m][0]['b6'] = H13_DIRS[m]
        full = pd.concat([pd.read_csv(P / H13_DIRS[m] / 'outcomes.csv'),
                          pd.read_csv(P / B2_DIRS[m] / 'outcomes.csv')])
    else:
        src = P / B6_DIRS[m]
        full = pd.read_csv(src / 'outcomes.csv')
        std = src / 'chuan'                       # MapData đọc <dir>/outcomes.csv: chỉ 4 planner chuẩn
        std.mkdir(exist_ok=True)
        full[full.planner.isin(ALL)].to_csv(std / 'outcomes.csv', index=False)
        shutil.copy(src / 'pairs_H.csv', std / 'pairs_H.csv')
        MAPS[m][0]['b6'] = f'{B6_DIRS[m]}/chuan'
    return full


def extended(m, d, full):
    """Như test_b2.extended: giá trị đã phạt (n, 5) cột ALL + biến thể; d_min đường ban đầu."""
    cols = ALL + [VAR[m]]
    allo = full[full.planner.isin(cols)].set_index(['pair_id', 'planner'])
    pids = [int(k.split(':')[1]) for k in d.keys]
    V = {c: np.zeros((len(pids), len(cols))) for c in CONTEXTS}
    dmin = np.zeros((len(pids), len(cols)))
    okm = np.zeros((len(pids), len(cols)))
    stdmask = np.array([c in ALL for c in cols])
    for i, pid in enumerate(pids):
        g = allo.loc[pid].reindex(cols)
        ok = (g.success == 1).to_numpy()
        dmin[i] = g.d_min.to_numpy(float)
        okm[i] = ok
        pen = {}
        for ctx, (col, hi) in OUTCOME.items():
            v = g[col].astype(float).copy()
            ref = v[stdmask & ok] if (stdmask & ok).any() else v[stdmask].dropna()
            if len(ref):
                v[~ok] = ref.min() if hi else ref.max() * (2 if col == 'time_s' else 1)
            pen[ctx] = v.to_numpy(float)
            V[ctx][i] = pen[ctx]
        comp = np.zeros(len(cols))
        for ctx, (col, hi) in OUTCOME.items():
            s = pen[ctx][stdmask]
            lo, span = s.min(), s.max() - s.min()
            r = (pen[ctx] - lo) / span if span > 0 else np.ones(len(cols))
            comp += r if hi else 1 - r
        V[S0][i] = comp / len(OUTCOME)
    for c in CONTEXTS:
        assert np.allclose(V[c][:, :4], d.V[c], equal_nan=True), (m, c)
    return cols, V, dmin, okm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--kiem-ma', action='store_true')
    args = ap.parse_args()
    tab, _ = dev_tables()
    sets, info = [], []
    for m in (1, 2, 3):
        full = prepare(m, args.kiem_ma)
        d, ch, binfo = build(m, 'b6')
        cols, V, dmin, okm = extended(m, d, full)
        n, base, j = len(d), cols.index('FM2'), cols.index(VAR[m])
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],
               'luôn biến thể FM2': {c: np.full(n, j) for c in CONTEXTS},
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2'))
                                   for i in range(n)]) for c, v in CONTEXTS.items()},
               'DL': {c: np.full(n, ALL.index(tab[m][c])) for c in CONTEXTS}}
        for p in ('AStar', 'ThetaStar', 'Voronoi'):
            sel[f'luôn {p}'] = ch[f'luôn {p}']
        cw, n_fb = {}, 0
        for c in CONTEXTS:
            if S_TUNED[m][c.split()[0]] == 1.0:
                cw[c] = np.full(n, base)
            else:
                fb = (~(dmin[:, j] >= d.sel.d_safe)) & (dmin[:, base] >= d.sel.d_safe)
                cw[c] = np.where(fb, base, j)
                n_fb += int(fb.sum())
        sel['CW-tuned'] = cw
        sets.append((d, V, sel, [cols.index(p) for p in d.cands], okm))
        info.append(f'- Bản đồ {m}: {n} cặp đủ 4 planner chuẩn + {VAR[m]}; s CW-tuned {S_TUNED[m]}; CW-tuned rơi về FM2 '
                    f'gốc do lọc: {n_fb} (cặp × bối cảnh); cổng H1.2 mở {binfo["gate"]:.0%}; luật neo H1.3 đổi lựa chọn '
                    f'{binfo["override"]:.0%} chuyến khẩn; tỷ lệ tới đích: '
                    + ', '.join(f'{p} {v:.2f}' for p, v in zip(cols, okm.mean(0))))
    extra = [('H1.3', S1), ('luôn FM2', S1), ('H1.3', S3), ('luôn FM2', S3)]
    rng = np.random.default_rng(SEED)
    X = np.zeros((N_BOOT + 1, 3, len(STRATS) + len(extra)))
    for b in range(N_BOOT + 1):
        for i, (d, V, sel, cc, _) in enumerate(sets):
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = sgaps(V, sel, cc, idx)
            X[b, i] = [g[s] for s in STRATS] + [V[c][idx, sel[s][c][idx]].mean() for s, c in extra]
    k = {s: q for q, s in enumerate(STRATS)}
    ns = len(STRATS)
    t13, tfm, c13, cfm = (X[:, :, ns + q] for q in range(4))
    dif = lambda a, b: (X[:, :, k[a]] - X[:, :, k[b]]).mean(1)  # noqa: E731
    fams = [('Họ B6', [('B6-1', 'khoảng cách H1.3 − luôn FM2', dif('H1.3', 'luôn FM2'), 'upper', 0.0),
                       ('B6-2', 'khoảng hở chuyến đông người H1.3 − FM2 (m)', (c13 - cfm).mean(1), 'lower', 0.0),
                       ('B6-3', f'thời gian chuyến khẩn H1.3 − FM2 (s), lề +{MARGIN_S}', (t13 - tfm).mean(1), 'upper',
                        MARGIN_S)]),
            ('Họ CW', [('CW-1', f'khoảng cách H1.3 − CW-tuned, lề +{MARGIN}', dif('H1.3', 'CW-tuned'), 'upper', MARGIN),
                       ('CW-2', 'khoảng cách H1.3 − CW-tuned', dif('H1.3', 'CW-tuned'), 'upper', 0.0)]),
            ('Họ P6', [('P6-1', f'khoảng cách H1.3 − FV, lề +{MARGIN}', dif('H1.3', 'FV'), 'upper', MARGIN),
                       ('P6-2', f'khoảng cách H1.3 − DL, lề +{MARGIN}', dif('H1.3', 'DL'), 'upper', MARGIN)])]
    title = 'KIỂM MÃ trên seed 2030 KHÔNG vạch lại (results_h13 + results_b2)' if args.kiem_ma else 'điều kiện vạch lại + phục hồi'
    L = [f'# Kiểm định B6 (PREREG_B6.md) — {title}', '',
         f'Bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}; một phía α = 0,025; mỗi họ thứ tự cố định. '
         'Khoảng cách có dấu (nhỏ hơn là tốt hơn).', ''] + info
    L += ['', '| họ | bước | so sánh (TB 3 bản đồ) | ước lượng | khoảng 95% | cận dùng để kiểm | kết luận |',
          '|---|---|---|---|---|---|---|']
    for fam, tests in fams:
        alive = True
        for code, lab, x, side, thr in tests:
            e, lo, hi = ci(x)
            ok = hi < thr if side == 'upper' else lo > thr
            bound = hi if side == 'upper' else lo
            verdict = ('**ủng hộ**' if ok else 'không ủng hộ') if alive else ('(mô tả) ' + ('đạt' if ok else 'không đạt'))
            L.append(f'| {fam} | {code} | {lab} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {bound:+.3f} | {verdict} |')
            alive = alive and ok
    L += ['', '## Khoảng cách theo bản đồ (mô tả)', '', '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 | TB |',
          '|---|---|---|---|---|']
    for s in STRATS:
        L.append(f'| {s} | ' + ' | '.join(f'{X[0, i, k[s]]:+.3f}' for i in range(3)) + f' | {X[0, :, k[s]].mean():+.3f} |')
    L += ['', '| hiệu theo bản đồ [95%] | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    for a, b in (('H1.3', 'luôn FM2'), ('H1.3', 'CW-tuned'), ('H1.3', 'FV'), ('H1.3', 'H1.2'),
                 ('CW-tuned', 'luôn FM2')):
        cells = []
        for i in range(3):
            e, lo, hi = ci(X[:, i, k[a]] - X[:, i, k[b]])
            cells.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        L.append(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Đơn vị vật lý theo bối cảnh neo (đã phạt) và tỷ lệ tới đích', '',
          '| bản đồ | chiến lược | S1 thời gian (s) | S2 acc_rms | S3 khoảng hở (m) | tới đích S0/S1/S2/S3 |',
          '|---|---|---|---|---|---|']
    for m, (d, V, sel, _, okm) in zip((1, 2, 3), sets):
        nn = np.arange(len(d))
        for s in STRATS:
            ok = '/'.join(f'{okm[nn, sel[s][c]].mean():.2f}' for c in CONTEXTS)
            L.append(f'| {m} | {s} | ' + ' | '.join(f'{V[c][nn, sel[s][c]].mean():.3f}' for c in (S1, S2, S3))
                     + f' | {ok} |')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
