#!/usr/bin/env python3
"""G1 (PREREG_ngoai_tuyen.md): lợi ích của H1 bằng đơn vị thật, từng bản đồ × tập (phát triển / độc lập) × bối cảnh neo.
    python3 step_b/scripts/abs_gains.py --out bao_cao_3_ban_do/G1_loi_ich_don_vi_that.md
"""
import argparse

import numpy as np

from offline_data import CTX, P, MapData

UNIT = {'S0 bình thường': ('điểm 0–1', '↑'), 'S1 khẩn cấp': ('s', '↓'), 'S2 hàng dễ đổ': ('m/s²', '↓'),
        'S3 đông người': ('m', '↑')}
STRATS = ['H1', 'bảng tra', 'luôn FM2', 'cố định', 'oracle']
N_BOOT, SEED = 2000, 2026


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    lines = ['# G1. Lợi ích của H1 bằng đơn vị thật', '',
             'Giá trị trung bình trên các cặp (lượt thất bại nhận giá trị tệ nhất của cặp, thời gian ×2); hiệu kèm khoảng 95% '
             f'bootstrap theo cặp ({N_BOOT} mẫu). "Tới đích": tỷ lệ cặp mà planner được chọn tới đích (≤ 0,5 m).', '']
    for m in (1, 2, 3):
        for tag, name in (('dev', 'phát triển'), ('hold', 'độc lập')):
            d = MapData(m, (tag,))
            ch = d.anchor_choices()
            n = len(d)
            lines += [f'## Bản đồ {m}, tập {name} ({n} cặp)', '',
                      '| bối cảnh | ' + ' | '.join(STRATS) + ' | H1 − bảng tra | H1 − luôn FM2 | tới đích: H1 / bảng tra / FM2 |',
                      '|---|' + '---|' * (len(STRATS) + 3)]
            for c in CTX:
                v = d.V[c]
                vals = {k: v[np.arange(n), ch[k][c]] for k in STRATS}
                cells = [f'{vals[k].mean():.3f}' for k in STRATS]
                diffs = []
                for other in ('bảng tra', 'luôn FM2'):
                    dd = vals['H1'] - vals[other]
                    boot = [dd[rng.integers(n, size=n)].mean() for _ in range(N_BOOT)]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    diffs.append(f'{dd.mean():+.3f} [{lo:+.3f}; {hi:+.3f}]')
                okr = [d.ok[np.arange(n), ch[k][c]].mean() for k in ('H1', 'bảng tra', 'luôn FM2')]
                unit, arrow = UNIT[c]
                lines.append(f'| {c} ({unit}, {arrow}) | ' + ' | '.join(cells) + ' | ' + ' | '.join(diffs) +
                             ' | ' + ' / '.join(f'{x:.0%}' for x in okr) + ' |')
            lines.append('')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
