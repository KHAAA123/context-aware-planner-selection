#!/usr/bin/env python3
"""MÔ TẢ (sau khi H1.2 được ủng hộ ở PREREG_H1_2.md): H1.2 trên các tập dữ liệu ĐÃ THẤY và lợi ích bằng đơn vị thật trên tập
kiểm định (cặp mới seed 2028). Không phải kiểm định: các tập cũ đã được dùng khi thiết kế H1.2 hoặc trong các kiểm định khác.
    python3 step_b/scripts/h1_2_mo_ta.py --out bao_cao_3_ban_do/H1_2_mo_ta.md
"""
import argparse
from contextlib import contextmanager

import numpy as np

import evaluate_contexts as ec
from evaluate_contexts import CONTEXTS
from h1_1 import SuccessModel
from h1_2 import choose
from offline_data import CTX, MAPS, P, MapData

N_BOOT, SEED = 2000, 2026
STRATS = ['H1.2', 'H1', 'bảng tra', 'luôn FM2', 'oracle']
UNIT = {'S0 bình thường': ('điểm 0–1', '↑'), 'S1 khẩn cấp': ('s', '↓'), 'S2 hàng dễ đổ': ('m/s²', '↓'),
        'S3 đông người': ('m', '↑')}
SETS = [('dev', 'phát triển (RPP)', (1, 2, 3)), ('hold', 'độc lập H1.1 (RPP)', (1, 2, 3)),
        ('h12', 'cặp mới seed 2028 (RPP) — tập kiểm định', (1, 2, 3)), ('long', 'chuyến dài 30–80 m (RPP)', (3,)),
        ('mppi', 'MPPI, cặp 0–49', (1, 2, 3)), ('crowd', 'có người đi bộ, S3 = khoảng hở tĩnh', (1, 3)),
        ('crowd*', 'có người đi bộ, S3 = thời gian người trong vùng cá nhân', (1, 3))]


@contextmanager
def human_s3(on):
    old = ec.OUTCOME['S3 đông người']
    if on:
        ec.OUTCOME['S3 đông người'] = ('hum_t_personal_s', False)
    try:
        yield
    finally:
        ec.OUTCOME['S3 đông người'] = old


def build(m, tag):
    with human_s3(tag.endswith('*')):
        d = MapData(m, (tag.rstrip('*'),))
    model = SuccessModel(P / MAPS[m][0]['dev'])
    ch = d.anchor_choices()
    ch['H1.2'] = {c: choose(d, model, v) for c, v in CONTEXTS.items()}
    return d, ch


def ci(rng, d, ch, a, b):
    n = len(d)
    xs = []
    for _ in range(N_BOOT):
        idx = rng.integers(n, size=n)
        g = d.gaps(ch, idx)
        xs.append(g[a] - g[b])
    g = d.gaps(ch)
    lo, hi = np.percentile(xs, [2.5, 97.5])
    return f'{g[a] - g[b]:+.3f} [{lo:+.3f}; {hi:+.3f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    lines = ['# H1.2 trên mọi tập dữ liệu (MÔ TẢ) + lợi ích bằng đơn vị thật trên tập kiểm định', '',
             'Khoảng cách chuẩn hoá tới oracle, TB 4 bối cảnh (nhỏ hơn tốt hơn); hiệu kèm khoảng 95% bootstrap theo cặp '
             f'({N_BOOT} mẫu). Chỉ tập "cặp mới seed 2028" là kiểm định xác nhận (kiem_dinh_H1_2.md); các tập khác đã thấy.', '',
             '| tập | bản đồ | cặp | H1.2 | H1 | bảng tra | luôn FM2 | H1.2 − H1 | H1.2 − bảng tra | H1.2 − luôn FM2 |',
             '|---|---|---|---|---|---|---|---|---|---|']
    built = {}
    for tag, label, maps in SETS:
        for m in maps:
            d, ch = build(m, tag)
            built[(tag, m)] = (d, ch)
            g = d.gaps(ch)
            lines.append(f'| {label} | {m} | {len(d)} | ' + ' | '.join(f'{g[s]:.3f}' for s in STRATS[:4]) + ' | ' +
                         ' | '.join(ci(rng, d, ch, 'H1.2', b) for b in ('H1', 'bảng tra', 'luôn FM2')) + ' |')
    lines += ['', '## Lợi ích bằng đơn vị thật trên tập kiểm định (cặp mới seed 2028)', '',
              'Giá trị TB trên cặp (lượt thất bại nhận giá trị tệ nhất của cặp, thời gian ×2). "Tới đích": tỷ lệ cặp mà planner '
              'được chọn tới đích.', '']
    for m in (1, 2, 3):
        d, ch = built[('h12', m)]
        n = len(d)
        lines += [f'### Bản đồ {m} ({n} cặp)', '',
                  '| bối cảnh | ' + ' | '.join(STRATS) + ' | H1.2 − bảng tra | H1.2 − luôn FM2 | tới đích: H1.2 / bảng tra / FM2 |',
                  '|---|' + '---|' * (len(STRATS) + 3)]
        for c in CTX:
            v = d.V[c]
            vals = {k: v[np.arange(n), ch[k][c]] for k in STRATS}
            diffs = []
            for other in ('bảng tra', 'luôn FM2'):
                dd = vals['H1.2'] - vals[other]
                lo, hi = np.percentile([dd[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)], [2.5, 97.5])
                diffs.append(f'{dd.mean():+.3f} [{lo:+.3f}; {hi:+.3f}]')
            okr = [d.ok[np.arange(n), ch[k][c]].mean() for k in ('H1.2', 'bảng tra', 'luôn FM2')]
            unit, arrow = UNIT[c]
            lines.append(f'| {c} ({unit}, {arrow}) | ' + ' | '.join(f'{vals[k].mean():.3f}' for k in STRATS) + ' | ' +
                         ' | '.join(diffs) + ' | ' + ' / '.join(f'{x:.0%}' for x in okr) + ' |')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
