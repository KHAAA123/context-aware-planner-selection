#!/usr/bin/env python3
"""THĂM DÒ sau G2b (ngoài đăng ký): mỗi lần chỉ rút ngẫu nhiên (giữ thứ tự) trọng số của MỘT tình huống neo, ba tình huống
còn lại giữ trọng số tài liệu -> tình huống nào làm lợi thế của H1 nhạy với độ lớn trọng số.
    python3 step_b/scripts/smaa_per_anchor.py --out bao_cao_3_ban_do/G2b_thamdo_tung_tinh_huong.md
"""
import argparse
import copy

import numpy as np

from offline_data import CONTEXTS, P, MapData
from smaa_order import ORDER

N, SEED = 500, 2032


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    data = {m: MapData(m) for m in (1, 2, 3)}
    ref = {m: d.anchor_choices() for m, d in data.items()}
    lit = {m: d.gaps(ref[m]) for m, d in data.items()}
    base = dict(data[1].sel.anchor_w)
    rng = np.random.default_rng(SEED)
    lines = ['# Thăm dò: độ nhạy theo từng tình huống neo (giữ thứ tự, các tình huống khác theo tài liệu)', '',
             f'{N} mẫu mỗi tình huống, seed {SEED}. Ô: tỷ lệ mẫu H1 < bảng tra (trung vị khoảng cách tới oracle).', '',
             '| tình huống rút ngẫu nhiên | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    for k, order in ORDER.items():
        res = {m: [] for m in data}
        for _ in range(N):
            x = rng.dirichlet(np.ones(3))
            if order is not None:
                y = np.empty(3)
                y[order] = np.sort(x)[::-1]
                x = y
            w = dict(base)
            w[k] = x
            for m, d in data.items():
                sel = copy.copy(d.sel)
                sel.anchor_w = w
                ch = dict(ref[m])
                ch['H1'] = {c: d.choose_h1(sel, v) for c, v in CONTEXTS.items()}
                res[m].append(d.gaps(ch)['H1'])
        lines.append(f'| {k} | ' + ' | '.join(f'{np.mean(np.array(res[m]) < lit[m]["bảng tra"]):.0%} '
                                                f'({np.median(res[m]):.3f})' for m in data) + ' |')
    h1 = ' / '.join('%.3f' % lit[m]['H1'] for m in data)
    lk = ' / '.join('%.3f' % lit[m]['bảng tra'] for m in data)
    lines.append(f'\nTrọng số tài liệu: H1 {h1}; bảng tra {lk}.')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
