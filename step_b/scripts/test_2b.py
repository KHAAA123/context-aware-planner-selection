#!/usr/bin/env python3
"""Kiểm định bước 2b (step_b/PREREG_2B.md) trên cặp MỚI seed 2032 (tập '2b').

Thứ tự cố định (chỉ kết luận bước sau khi mọi bước trước đạt; còn lại chỉ mô tả):
  2B-1  khoảng cách(H1.3 đặt tay) − khoảng cách(luôn FM2) < 0          (cận trên 97,5% < 0; lặp lại kết luận chính)
  2B-2  khoảng cách(H1.3-RC) − khoảng cách(luôn FM2) < 0               (cận trên 97,5% < 0)
  2B-3  tỷ lệ gây hại của H1.3-RC trên chuyến khẩn < 0,05, gộp 3 bản đồ (p = P(Bin(N, 0,05) ≤ K) ≤ 0,025)
  2B-4  khoảng cách(H1.3-RC) − khoảng cách(H1.3 đặt tay) < +0,02        (cận trên 97,5% < +0,02; không kém)
Khoảng cách = khoảng cách chuẩn hoá tới oracle, TB 4 bối cảnh neo, TB không trọng số 3 bản đồ; bootstrap ghép cặp phân tầng theo
bản đồ, 10 000 mẫu, seed 2034.
    python3 test_2b.py --out bao_cao_3_ban_do/kiem_dinh_2B.md        (cwd step_b/scripts, trong container)
    python3 test_2b.py --sets h13                                      (kiểm mã trên tập đã thấy, không phải kiểm định)
"""
import argparse
import math

import numpy as np
from scipy.stats import beta

import h1_3_rc as RC
from evaluate_contexts import ALL, CONTEXTS
from h1_3 import choose as choose13
from offline_data import MAPS
from test_h1_3 import build, ci, mean_val

N_BOOT, SEED, MARGIN, ALPHA = 10000, 2034, 0.02, 0.05
DIRS = {1: 'step_b/results_2b', 2: 'map2_clinic/results_2b', 3: 'map3_hospital/results_2b'}
for _m, _d in DIRS.items():
    MAPS[_m][0].setdefault('2b', _d)
DELTA_FILE = 'step_b/config/delta_2b.json'
CTX = list(CONTEXTS)
S1, S3 = CTX[1], CTX[3]
FM2 = ALL.index('FM2')
STRATS = ['H1.3', 'H1.3-RC', 'H1.2', 'luôn FM2', 'luôn AStar', 'luôn ThetaStar', 'luôn Voronoi', 'oracle']


def prepare(m, tag, delta):
    d, ch, info = build(m, tag)
    rc = dict(ch['H1.3'])
    rc[S1] = choose13(d, info['model'], info['pmodel'], CONTEXTS[S1], delta=delta)
    ch['H1.3-RC'] = rc
    n = np.arange(len(d))
    harm = {s: (1 - d.ok[n, ch[s][S1]]) * d.ok[:, FM2] for s in ('H1.3', 'H1.3-RC', 'H1.2')}
    fail = {s: 1 - d.ok[n, ch[s][S1]] for s in ('H1.3', 'H1.3-RC', 'H1.2', 'luôn FM2')}
    over = {s: float(np.mean(ch[s][S1] != ch['H1.2'][S1])) for s in ('H1.3', 'H1.3-RC')}
    return dict(d=d, ch=ch, harm=harm, fail=fail, over=over)


def cp_upper(k, n, conf=0.95):
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--sets', default='2b', help="'2b' (kiểm định) hoặc tập đã thấy 'h13' (kiểm mã)")
    args = ap.parse_args()
    delta = RC.load_delta(DELTA_FILE)
    sets = {m: prepare(m, args.sets, delta[m]) for m in (1, 2, 3)}
    extra = [('H1.3-RC', S1), ('H1.3', S1), ('luôn FM2', S1), ('H1.3-RC', S3), ('H1.3', S3), ('luôn FM2', S3)]
    rng = np.random.default_rng(SEED)
    X = np.zeros((N_BOOT + 1, 3, len(STRATS) + len(extra)))
    for b in range(N_BOOT + 1):
        for i, m in enumerate((1, 2, 3)):
            d, ch = sets[m]['d'], sets[m]['ch']
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = d.gaps({s: ch[s] for s in STRATS}, idx)
            X[b, i] = [g[s] for s in STRATS] + [mean_val(d, ch, s, c, idx) for s, c in extra]
    k = {s: q for q, s in enumerate(STRATS)}
    ns = len(STRATS)
    tb = X.mean(1)

    def diff(a, bname):
        return ci(tb[:, k[a]] - tb[:, k[bname]])
    tests = []
    e, lo, hi = diff('H1.3', 'luôn FM2')
    tests.append(('2B-1', 'khoảng cách H1.3 (đặt tay) − luôn FM2', e, lo, hi, hi < 0, '< 0'))
    e, lo, hi = diff('H1.3-RC', 'luôn FM2')
    tests.append(('2B-2', 'khoảng cách H1.3-RC − luôn FM2', e, lo, hi, hi < 0, '< 0'))
    K = int(round(sum(sets[m]['harm']['H1.3-RC'].sum() for m in (1, 2, 3))))
    N = sum(len(sets[m]['d']) for m in (1, 2, 3))
    p3 = RC.binom_cdf(K, N, ALPHA)
    tests.append(('2B-3', f'tỷ lệ gây hại chuyến khẩn H1.3-RC (gộp 3 bản đồ) = {K}/{N} = {K / N:.3f}; '
                  f'p = P(Bin({N}, 0.05) ≤ {K}) = {p3:.4f}; cận trên 95% Clopper–Pearson {cp_upper(K, N):.3f}',
                  K / N, float('nan'), cp_upper(K, N), p3 <= 0.025, 'p ≤ 0,025'))
    e, lo, hi = diff('H1.3-RC', 'H1.3')
    tests.append(('2B-4', 'khoảng cách H1.3-RC − H1.3 (đặt tay), lề +0,02', e, lo, hi, hi < MARGIN, '< +0,02'))
    L = [f'# Bước 2b (PREREG_2B.md) — tập "{args.sets}"' + ('' if args.sets == '2b' else ' — KIỂM MÃ, không phải kiểm định'), '',
         f'δ̂ (neo khẩn, {DELTA_FILE}): ' + ' / '.join('∞' if delta[m] == math.inf else f'{delta[m]:.2f}' for m in (1, 2, 3))
         + ' (bản đồ 1 / 2 / 3). Số cặp: ' + ' / '.join(str(len(sets[m]['d'])) for m in (1, 2, 3))
         + f'. Bootstrap phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}.', '',
         '| bước | so sánh (TB 3 bản đồ) | ước lượng | khoảng 95% / cận | đạt khi | kết luận (thứ tự cố định) |', '|---|---|---|---|---|---|']
    alive = True
    for code, lab, e, lo, hi, ok, rule in tests:
        v = ('**ủng hộ**' if ok else 'không ủng hộ') if alive else '(mô tả) ' + ('đạt' if ok else 'không đạt')
        rng_txt = f'[{lo:+.3f}; {hi:+.3f}]' if not math.isnan(lo) else f'cận trên {hi:.3f}'
        L.append(f'| {code} | {lab} | {e:+.3f} | {rng_txt} | {rule} | {v} |')
        alive = alive and ok
    L += ['', '## Khoảng cách theo bản đồ (mô tả)', '', '| chiến lược | bản đồ 1 / 2 / 3 / TB |', '|---|---|']
    for s in STRATS[:-1]:
        L.append(f'| {s} | ' + ' / '.join(f'{X[0, i, k[s]]:.3f}' for i in range(3)) + f' / {tb[0, k[s]]:.3f} |')
    L += ['', '## Chuyến khẩn theo bản đồ (mô tả): gây hại, hỏng, đổi lựa chọn so với H1.2', '',
          '| bản đồ | n | gây hại H1.3 / H1.3-RC / H1.2 | cận trên 95% gây hại H1.3-RC | hỏng H1.3 / H1.3-RC / H1.2 / luôn FM2 | '
          'tỷ lệ neo đổi lựa chọn H1.3 / H1.3-RC |', '|---|---|---|---|---|---|']
    for m in (1, 2, 3):
        s = sets[m]
        n = len(s['d'])
        kr = int(round(s['harm']['H1.3-RC'].sum()))
        L.append(f'| {m} | {n} | ' + ' / '.join(f'{s["harm"][x].mean():.3f}' for x in ('H1.3', 'H1.3-RC', 'H1.2'))
                 + f' | {cp_upper(kr, n):.3f} | ' + ' / '.join(f'{s["fail"][x].mean():.3f}' for x in ('H1.3', 'H1.3-RC', 'H1.2', 'luôn FM2'))
                 + ' | ' + ' / '.join(f'{s["over"][x]:.3f}' for x in ('H1.3', 'H1.3-RC')) + ' |')
    j = {f'{s}|{c}': ns + q for q, (s, c) in enumerate(extra)}
    L += ['', '## Đơn vị thật (mô tả, TB 3 bản đồ, đã phạt thất bại)', '']
    for a, bname, c, unit in (('H1.3-RC', 'luôn FM2', S1, 's'), ('H1.3', 'luôn FM2', S1, 's'), ('H1.3-RC', 'H1.3', S1, 's'),
                              ('H1.3-RC', 'luôn FM2', S3, 'm'), ('H1.3', 'luôn FM2', S3, 'm')):
        e, lo, hi = ci(tb[:, j[f'{a}|{c}']] - tb[:, j[f'{bname}|{c}']])
        L.append(f'- {c}: {a} − {bname} = {e:+.3f} {unit} [{lo:+.3f}; {hi:+.3f}]')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (RC.P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
