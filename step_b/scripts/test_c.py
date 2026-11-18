#!/usr/bin/env python3
"""Hướng C (step_b/PREREG_C.md): độ nhạy của các kết luận theo cấu hình bản đồ chi phí / bộ điều khiển.

Cấu hình: K0 = cấu hình khoá (nav2_step_b.yaml; lượt seed 2030 có sẵn ở */results_h13, chỉ dùng 50 cặp đầu),
C1 = RPP bật giảm tốc theo chi phí (nav2_step_c_c1.yaml), C2 = độ phình 1.0 m (nav2_step_c_c2.yaml).
Cặp: 50 cặp seed 2030 đầu mỗi bản đồ, lấy giao của các cặp hợp lệ ở K0, C1, C2 (ghép cặp giữa cấu hình).

  C-1 (mỗi cấu hình C1, C2 là một họ riêng; một phía α = 0,025): Δ = khoảng cách(H1.3) − khoảng cách(luôn FM2) < 0
       (TB không trọng số 3 bản đồ; bootstrap ghép cặp phân tầng theo bản đồ, 10 000 mẫu, seed 2050; ủng hộ nếu cận trên 97,5% < 0).
  C-2 (mô tả): bộ lập đường đơn có khoảng cách nhỏ nhất ở từng bản đồ, dưới K0, C1, C2.
  C-3 (mô tả): Δ(H1.3 − FV), Δ(H1.3 − DL) kèm khoảng 95%.
  C-4 (mô tả): tỷ lệ tới đích theo bộ lập đường; cơ chế thất bại (phân loại nhật ký như huong1_b0.py), K0 / C1 / C2.
  Luật diễn giải đặt trước: C-1 đạt ở cả C1 và C2 VÀ FM2 tốt nhất ở ≥ 2/3 bản đồ dưới cả C1 và C2
       -> "kết luận chính giữ nguyên trong phạm vi cấu hình đã kiểm"; ngược lại bài phải nêu kết luận nào đổi, ở cấu hình nào.

    python3 test_c.py --out bao_cao_3_ban_do/kiem_dinh_C.md          (cwd step_b/scripts, trong container)
    python3 test_c.py --kiem-ma                                        (kiểm mã: dùng K0 thay cho C1, C2; không phải kiểm định)
"""
import argparse
import math
import sys
from collections import Counter

import numpy as np

from evaluate_contexts import ALL, CONTEXTS, dominant
from offline_data import MAPS, P
from test_h1_3 import build, ci
from test_h1_3_phu_luc import dev_tables, filtered

sys.path.insert(0, str(P / 'analysis'))
import huong1_b0 as HB  # noqa: E402

N_BOOT, SEED = 10000, 2050
D = {1: 'step_b', 2: 'map2_clinic', 3: 'map3_hospital'}
for _c in ('c1', 'c2'):
    for _m, _d in D.items():
        MAPS[_m][0].setdefault(_c, f'{_d}/results_{_c}')
STRATS = ['H1.3', 'FV', 'DL', 'luôn FM2', 'luôn AStar', 'luôn ThetaStar', 'luôn Voronoi']
SINGLE = ['luôn AStar', 'luôn ThetaStar', 'luôn FM2', 'luôn Voronoi']
NPAIR = 50


def prepare(tag, tab):
    out = {}
    for m in (1, 2, 3):
        d, ch, _ = build(m, tag)
        assert d.cands == ['ThetaStar', 'FM2', 'Voronoi']
        n = len(d)
        ch['FV'] = {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2')) for i in range(n)])
                    for c, v in CONTEXTS.items()}
        ch['DL'] = {c: np.full(n, ALL.index(tab[m][c])) for c in CONTEXTS}
        pid = np.array([int(k.split(':')[1]) for k in d.keys])
        out[m] = dict(d=d, ch={s: ch[s] for s in STRATS + ['oracle']}, pid=pid)
    return out


def boot(sets, common, seed):
    rng = np.random.default_rng(seed)
    X = np.zeros((N_BOOT + 1, 3, len(STRATS)))
    pos = {m: np.array([int(np.nonzero(sets[m]['pid'] == p)[0][0]) for p in common[m]]) for m in (1, 2, 3)}
    for b in range(N_BOOT + 1):
        for i, m in enumerate((1, 2, 3)):
            base = pos[m]
            idx = base if b == 0 else base[rng.integers(len(base), size=len(base))]
            g = sets[m]['d'].gaps(sets[m]['ch'], idx)
            X[b, i] = [g[s] for s in STRATS]
    return X, pos


def mechanisms(tag, keep):
    """Đếm cơ chế thất bại theo phân loại huong1_b0 cho các cặp trong keep[m]."""
    cnt = {m: Counter() for m in (1, 2, 3)}
    for m in (1, 2, 3):
        base = P / MAPS[m][0][tag]
        oc = HB.pd.read_csv(base / 'outcomes.csv').set_index(['pair_id', 'planner'])
        for part in sorted(base.glob('part[AB]')):
            for pid, pl, status, seg in HB.part_runs(part):
                if pid not in keep[m] or int(oc.loc[(pid, pl)].success):
                    continue
                mech = ('k' if status == 'no_plan' else 't' if status == 'timeout' else 'g' if status == 'succeeded'
                        else HB.classify_abort(seg) if status == 'aborted' else 'x')
                cnt[m][mech] += 1
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--kiem-ma', action='store_true', help='dùng K0 cho cả C1, C2 (kiểm mã, không phải kiểm định)')
    args = ap.parse_args()
    tab, _ = dev_tables()
    cfgs = {'K0': 'h13', 'C1': 'h13' if args.kiem_ma else 'c1', 'C2': 'h13' if args.kiem_ma else 'c2'}
    S = {k: prepare(t, tab) for k, t in cfgs.items()}
    common = {m: sorted(set.intersection(*[set(int(p) for p in S[k][m]['pid'] if p < NPAIR) for k in S])) for m in (1, 2, 3)}
    X, POS = {}, {}
    for j, k in enumerate(S):
        X[k], POS[k] = boot(S[k], common, SEED + j)
    q = {s: i for i, s in enumerate(STRATS)}

    def dif(k, a, b):
        tb = X[k].mean(1)
        return ci(tb[:, q[a]] - tb[:, q[b]])
    L = ['# Hướng C (PREREG_C.md) — độ nhạy theo cấu hình' + (' — KIỂM MÃ, không phải kiểm định' if args.kiem_ma else ''), '',
         'Cặp dùng (giao K0, C1, C2; 50 cặp seed 2030 đầu): ' + ' / '.join(str(len(common[m])) for m in (1, 2, 3))
         + f' (bản đồ 1 / 2 / 3). Bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED} (K0), {SEED + 1} (C1), '
         f'{SEED + 2} (C2).', '',
         '## C-1 (mỗi cấu hình một họ; ủng hộ nếu cận trên 97,5% < 0)', '',
         '| cấu hình | Δ khoảng cách H1.3 − luôn FM2 (TB 3 bản đồ) | khoảng 95% | kết luận |', '|---|---|---|---|']
    c1ok = {}
    for k in S:
        e, lo, hi = dif(k, 'H1.3', 'luôn FM2')
        c1ok[k] = hi < 0
        lab = '(tham chiếu, mô tả)' if k == 'K0' else ('**ủng hộ**' if hi < 0 else 'không ủng hộ')
        L.append(f'| {k} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {lab} |')
    L += ['', '## C-2 (mô tả): khoảng cách của bộ lập đường đơn theo bản đồ; * = nhỏ nhất', '',
          '| cấu hình | bản đồ | luôn A* | luôn Theta* | luôn FM2 | luôn Voronoi |', '|---|---|---|---|---|---|']
    fm2best = {}
    for k in S:
        nb = 0
        for i, m in enumerate((1, 2, 3)):
            v = [X[k][0, i, q[s]] for s in SINGLE]
            j = int(np.argmin(v))
            nb += SINGLE[j] == 'luôn FM2'
            L.append(f'| {k} | {m} | ' + ' | '.join(f'{x:.3f}' + ('*' if t == j else '') for t, x in enumerate(v)) + ' |')
        fm2best[k] = nb
    L += ['', '## C-3 (mô tả)', '', '| cấu hình | H1.3 − FV | H1.3 − DL | FV − luôn FM2 |', '|---|---|---|---|']
    for k in S:
        cells = []
        for a, b in (('H1.3', 'FV'), ('H1.3', 'DL'), ('FV', 'luôn FM2')):
            e, lo, hi = dif(k, a, b)
            cells.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        L.append(f'| {k} | ' + ' | '.join(cells) + ' |')
    L += ['', '## Khoảng cách theo bản đồ (mô tả)', '', '| cấu hình | chiến lược | bản đồ 1 / 2 / 3 / TB |', '|---|---|---|']
    for k in S:
        for s in STRATS:
            L.append(f'| {k} | {s} | ' + ' / '.join(f'{X[k][0, i, q[s]]:.3f}' for i in range(3)) + f' / {X[k][0, :, q[s]].mean():.3f} |')
    L += ['', '## C-4 (mô tả): tỷ lệ tới đích theo bộ lập đường', '', '| cấu hình | bản đồ | A* | Theta* | FM2 | Voronoi |',
          '|---|---|---|---|---|---|']
    for k in S:
        for m in (1, 2, 3):
            d, pos = S[k][m]['d'], POS[k][m]
            L.append(f'| {k} | {m} | ' + ' | '.join(f'{d.ok[pos, ALL.index(p)].mean():.3f}' for p in ALL) + ' |')
    L += ['', '## C-4 (mô tả): cơ chế thất bại (số lượt hỏng; v = huỷ sau kiểm va chạm phía trước, g = lệch đích > 0,5 m)', '',
          '| cấu hình | bản đồ | số lượt hỏng | v | g | khác | tỷ phần v |', '|---|---|---|---|---|---|---|']
    keep = {m: set(common[m]) for m in (1, 2, 3)}
    for k, t in cfgs.items():
        cnt = mechanisms(t, keep)
        for m in (1, 2, 3):
            c = cnt[m]
            n = sum(c.values())
            L.append(f'| {k} | {m} | {n} | {c["v"]} | {c["g"]} | {n - c["v"] - c["g"]} | '
                     + (f'{c["v"] / n:.3f}' if n else '—') + ' |')
    rule = c1ok['C1'] and c1ok['C2'] and fm2best['C1'] >= 2 and fm2best['C2'] >= 2
    L += ['', '## Luật diễn giải đặt trước', '',
          f'C-1 đạt: C1 {"có" if c1ok["C1"] else "không"}, C2 {"có" if c1ok["C2"] else "không"}; FM2 tốt nhất ở số bản đồ: '
          f'K0 {fm2best["K0"]}, C1 {fm2best["C1"]}, C2 {fm2best["C2"]}. → '
          + ('"kết luận chính giữ nguyên trong phạm vi cấu hình đã kiểm"' if rule
             else 'bài phải nêu kết luận nào đổi, ở cấu hình nào')]
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
