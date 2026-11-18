#!/usr/bin/env python3
"""Kiểm định step_b/PREREG_H1_3.md trên cặp MỚI seed 2030 (100 cặp/bản đồ, 3 bản đồ).

Thứ tự cố định (fixed-sequence), mỗi bước một phía α = 0,025; một bước không đạt thì các bước sau chỉ là mô tả:
  R1  khoảng cách(H1.2) − khoảng cách(luôn FM2) < 0           (TB 3 bản đồ; H1.2 đúng như bài)
  R2a khoảng cách(H1.3) − khoảng cách(luôn FM2) < 0
  R2b khoảng hở thực thi chuyến đông người: H1.3 − FM2 > 0 m   (cận dưới 2,5% > 0)
  R2c thời gian chuyến khẩn (đã phạt thất bại): H1.3 − FM2 < +1,5 s (không kém; cận trên 97,5% < lề)
  R3  khoảng cách(H1.3) − khoảng cách(H1.2) < 0
Họ riêng (lặp lại lần bốn): R4 khoảng cách(H1) − khoảng cách(bảng tra) < 0.
Bootstrap ghép cặp phân tầng theo bản đồ, 10 000 mẫu, seed 2030.
    python3 step_b/scripts/test_h1_3.py --out bao_cao_3_ban_do/kiem_dinh_H1_3.md [--sets dev|hold|h12]  # khác h13: kiểm mã
"""
import argparse

import numpy as np

from evaluate_contexts import ALL, CONTEXTS
from h1_1 import SuccessModel
from h1_2 import gated
from h1_2 import choose as choose_h12
from h1_3 import DELTA, PlannerSuccessModel, choose, override_rate
from offline_data import MAPS, P, MapData

N_BOOT, SEED, MARGIN_S = 10000, 2030, 1.5
H13_DIRS = {1: 'step_b/results_h13', 2: 'map2_clinic/results_h13', 3: 'map3_hospital/results_h13'}
for _m, _d in H13_DIRS.items():
    MAPS[_m][0].setdefault('h13', _d)
STRATS = ['H1.3', 'H1.2', 'H1', 'bảng tra', 'luôn FM2', 'luôn AStar', 'luôn ThetaStar', 'luôn Voronoi', 'cố định']
S0, S1, S2, S3 = list(CONTEXTS)
PHYS = [('S1 thời gian (s, đã phạt)', S1), ('S2 gia tốc RMS (m/s², đã phạt)', S2), ('S3 khoảng hở TB (m, đã phạt)', S3)]


def build(m, tag):
    d = MapData(m, (tag,))
    dev = P / MAPS[m][0]['dev']
    model, pmodel = SuccessModel(dev), PlannerSuccessModel(dev, d.cands)
    ch = d.anchor_choices()
    for p in ALL:
        ch[f'luôn {p}'] = {c: np.full(len(d), ALL.index(p)) for c in CONTEXTS}
    ch['H1.2'] = {c: choose_h12(d, model, v) for c, v in CONTEXTS.items()}
    ch['H1.3'] = {c: choose(d, model, pmodel, v) for c, v in CONTEXTS.items()}
    info = {'gate': np.mean([gated(d, i, model)[1] for i in range(len(d))]),
            'override': override_rate(d, model, pmodel, CONTEXTS[S1]), 'pmodel': pmodel, 'model': model}
    return d, ch, info


def mean_val(d, ch, s, c, idx):
    return d.V[c][idx, ch[s][c][idx]].mean()


def boot(sets, rng):
    """X[b, bản đồ, đại lượng]; b = 0 là ước lượng trên mẫu gốc. Đại lượng: khoảng cách của STRATS, rồi 4 giá trị vật lý."""
    extra = [('H1.3', S1), ('H1.2', S1), ('luôn FM2', S1), ('H1.3', S3), ('luôn FM2', S3)]
    X = np.zeros((N_BOOT + 1, len(sets), len(STRATS) + len(extra)))
    for b in range(N_BOOT + 1):
        for i, (d, ch, _) in enumerate(sets):
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = d.gaps(ch, idx)
            X[b, i] = [g[k] for k in STRATS] + [mean_val(d, ch, s, c, idx) for s, c in extra]
    return X


def ci(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return x[0], lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--sets', default='h13', help="'h13' (kiểm định) hoặc tập đã thấy 'dev' / 'hold' / 'h12' (kiểm mã)")
    args = ap.parse_args()
    sets = [build(m, args.sets) for m in (1, 2, 3)]
    X = boot(sets, np.random.default_rng(SEED))
    k = {s: j for j, s in enumerate(STRATS)}
    n = len(STRATS)
    t13, t12, tfm, c13, cfm = (X[:, :, n + j] for j in range(5))
    tests = [('R1', 'khoảng cách H1.2 − luôn FM2', (X[:, :, k['H1.2']] - X[:, :, k['luôn FM2']]).mean(1), 'upper', 0.0),
             ('R2a', 'khoảng cách H1.3 − luôn FM2', (X[:, :, k['H1.3']] - X[:, :, k['luôn FM2']]).mean(1), 'upper', 0.0),
             ('R2b', 'khoảng hở chuyến đông người H1.3 − FM2 (m)', (c13 - cfm).mean(1), 'lower', 0.0),
             ('R2c', f'thời gian chuyến khẩn H1.3 − FM2 (s), lề +{MARGIN_S}', (t13 - tfm).mean(1), 'upper', MARGIN_S),
             ('R3', 'khoảng cách H1.3 − H1.2', (X[:, :, k['H1.3']] - X[:, :, k['H1.2']]).mean(1), 'upper', 0.0)]
    lines = [f'# Kiểm định H1.3 (PREREG_H1_3.md), tập "{args.sets}"', '',
             f'δ = {DELTA}; bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}; một phía α = 0,025; '
             'thứ tự cố định R1 → R2a → R2b → R2c → R3. Khoảng cách: nhỏ hơn là tốt hơn.', '']
    for m, (d, _, info) in zip((1, 2, 3), sets):
        lines.append(f'- Bản đồ {m}: {len(d)} cặp đủ 4 planner; cổng H1.2 mở ở {info["gate"]:.0%} cặp; '
                     f'luật neo đổi lựa chọn ở {info["override"]:.0%} chuyến khẩn (bối cảnh neo S1)')
    lines += ['', '| bước | so sánh (TB 3 bản đồ) | ước lượng | khoảng 95% | cận dùng để kiểm | kết luận |', '|---|---|---|---|---|---|']
    alive = True
    for code, lab, x, side, thr in tests:
        e, lo, hi = ci(x)
        ok = hi < thr if side == 'upper' else lo > thr
        bound = hi if side == 'upper' else lo
        verdict = ('**ủng hộ**' if ok else 'không ủng hộ') if alive else ('(mô tả) ' + ('đạt' if ok else 'không đạt'))
        lines.append(f'| {code} | {lab} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {bound:+.3f} | {verdict} |')
        alive = alive and ok
    e, lo, hi = ci((X[:, :, k['H1']] - X[:, :, k['bảng tra']]).mean(1))
    lines.append(f'| R4 (họ riêng) | khoảng cách H1 − bảng tra | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {hi:+.3f} | '
                 f'{"**ủng hộ**" if hi < 0 else "không ủng hộ"} |')
    e, lo, hi = ci((t13 - tfm).mean(1) / tfm.mean(1) * 100)
    lines.append(f'\nR2c theo tỷ lệ: {e:+.2f}% thời gian chuyến khẩn của FM2 [95%: {lo:+.2f}; {hi:+.2f}]')

    lines += ['', '## Khoảng cách tới oracle theo bản đồ (mô tả)', '', '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 | TB |',
              '|---|---|---|---|---|']
    for s in STRATS:
        lines.append(f'| {s} | ' + ' | '.join(f'{X[0, i, k[s]]:.3f}' for i in range(3)) + f' | {X[0, :, k[s]].mean():.3f} |')
    lines += ['', '| hiệu theo bản đồ [95%] | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    for a, b in (('H1.2', 'luôn FM2'), ('H1.3', 'luôn FM2'), ('H1.3', 'H1.2'), ('H1', 'bảng tra'), ('H1.2', 'H1')):
        cells = []
        for i in range(3):
            e, lo, hi = ci(X[:, i, k[a]] - X[:, i, k[b]])
            cells.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        lines.append(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')
    for lab, x in (('thời gian chuyến khẩn H1.3 − FM2 (s)', t13 - tfm), ('thời gian chuyến khẩn H1.2 − FM2 (s)', t12 - tfm),
                   ('khoảng hở chuyến đông người H1.3 − FM2 (m)', c13 - cfm)):
        cells = []
        for i in range(3):
            e, lo, hi = ci(x[:, i])
            cells.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
        lines.append(f'| {lab} | ' + ' | '.join(cells) + ' |')

    lines += ['', '## Đơn vị vật lý theo bối cảnh neo (mô tả; giá trị đã phạt thất bại như khi chấm, và tỷ lệ tới đích)', '']
    for m, (d, ch, _) in zip((1, 2, 3), sets):
        idx = np.arange(len(d))
        lines += [f'### Bản đồ {m}', '', '| chiến lược | ' + ' | '.join(lab for lab, _ in PHYS)
                  + ' | S1 thời gian chỉ chuyến tới đích (s) | tới đích S0/S1/S2/S3 |', '|---' * (len(PHYS) + 3) + '|']
        for s in STRATS:
            vals = [f'{mean_val(d, ch, s, c, idx):.3f}' for _, c in PHYS]
            pick = ch[s][S1]
            okm = d.ok[idx, pick].astype(bool)
            t_ok = d.V[S1][idx, pick][okm].mean()
            arr = '/'.join(f'{d.ok[idx, ch[s][c]].mean():.2f}' for c in CONTEXTS)
            lines.append(f'| {s} | ' + ' | '.join(vals) + f' | {t_ok:.2f} | {arr} |')
        lines.append('')

    lines += ['## Hiệu chuẩn P̂ theo planner trên tập này (mô tả: dự đoán TB / tỷ lệ tới đích thực, 3 ứng viên)', '']
    for m, (d, _, info) in zip((1, 2, 3), sets):
        pm, cells = info['pmodel'], []
        for j, p in enumerate(d.cands):
            pred = np.mean([pm.p(p, d.F[i, j, 1]) for i in range(len(d))])
            cells.append(f'{p} {pred:.2f}/{d.ok[:, ALL.index(p)].mean():.2f}')
        coef = ', '.join(f'a_{p} {c:+.2f}' for p, c in zip(pm.cands, pm.coef[:-1])) + f', b {pm.coef[-1]:+.2f}'
        lines.append(f'- Bản đồ {m} ({pm.n} lượt hiệu chuẩn; {coef}): ' + '; '.join(cells))
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
