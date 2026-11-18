#!/usr/bin/env python3
"""Độ lặp lại của Bước B: chạy lại cùng (cặp, planner) với cùng cấu hình, so với lần chạy gốc.

Thiết kế đặt trước khi chạy lại (GHI_NHO mục 3h): bản đồ 1, cặp 0–24 × A*, ThetaStar, FM2, Voronoi.
Báo cáo: tỷ lệ lượt cùng kết quả thành công/thất bại; với lượt thành công ở cả hai lần: chênh lệch tuyệt đối (trung vị,
P90) của thời gian, gia tốc ngang RMS, khoảng hở thật trung bình; so với độ chênh giữa các planner trong cùng cặp
(nhiễu chạy lại nhỏ hơn khác biệt giữa planner thì kết luận so sánh mới đáng tin).
    python3 step_b/scripts/repeatability.py --a step_b/results --b step_b/results_repeat
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = [('time_s', 's'), ('acc_rms', 'm/s²'), ('exec_clr_mean_m', 'm')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='kết quả gốc (outcomes.csv)')
    ap.add_argument('--b', required=True, help='kết quả chạy lại (outcomes.csv)')
    args = ap.parse_args()
    a = pd.read_csv(Path(args.a) / 'outcomes.csv')
    b = pd.read_csv(Path(args.b) / 'outcomes.csv')
    m = a.merge(b, on=['pair_id', 'planner'], suffixes=('_a', '_b'))
    lines = [f'# Độ lặp lại Bước B ({len(m)} lượt chạy lại, {m.pair_id.nunique()} cặp)', '',
             f'- Cùng kết quả thành công/thất bại: {np.mean(m.success_a == m.success_b):.1%} '
             f'(gốc {m.success_a.mean():.1%} thành công, chạy lại {m.success_b.mean():.1%})', '']
    ok = m[(m.success_a == 1) & (m.success_b == 1)]
    lines += ['| thước đo | chênh lệch chạy lại: trung vị | P90 | chênh giữa planner trong cặp (lần gốc): trung vị |',
              '|---|---|---|---|']
    for c, unit in COLS:
        d = (ok[f'{c}_a'] - ok[f'{c}_b']).abs()
        g = a[a.pair_id.isin(ok.pair_id) & (a.success == 1)].groupby('pair_id')[c]
        spread = (g.max() - g.min())
        lines.append(f'| {c} ({unit}) | {d.median():.3f} | {d.quantile(0.9):.3f} | {spread.median():.3f} |')
    # thứ hạng planner trong cặp có giữ nguyên không (theo từng thước đo, chỉ cặp mà cả 4 thành công ở cả hai lần)
    full = ok.groupby('pair_id').planner.nunique()
    full = full[full == ok.planner.nunique()].index
    lines += ['', f'Thứ hạng planner trong cặp ({len(full)} cặp đủ 4 planner thành công ở cả hai lần):']
    for c, _ in COLS:
        same = [ok[ok.pair_id == p].set_index('planner')[f'{c}_a'].idxmin() ==
                ok[ok.pair_id == p].set_index('planner')[f'{c}_b'].idxmin() for p in full]
        lines.append(f'- {c}: planner nhỏ nhất giữ nguyên ở {np.mean(same):.0%} cặp' if same else f'- {c}: -')
    out = Path(args.b) / 'repeatability.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
