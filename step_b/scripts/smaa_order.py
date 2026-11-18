#!/usr/bin/env python3
"""G2b (step_b/PREREG_G2b_SMAA.md): độ bền của H1 khi chỉ giữ thứ tự ưu tiên từ tài liệu (SMAA thứ tự).
    python3 step_b/scripts/smaa_order.py --out bao_cao_3_ban_do/G2b_SMAA_thu_tu.md
"""
import argparse
import copy

import numpy as np

from offline_data import CONTEXTS, P, MapData

N, SEED = 2000, 2031
# thứ tự chỉ số tiêu chí [L, d_mean, n_turn] từ lớn tới nhỏ; None = không ràng buộc
ORDER = {'S0': None, 'S1': [0, 1, 2], 'S2': [2, 1, 0], 'S3': [1, 2, 0]}


def draw(rng, constrained):
    w = {}
    for k, order in ORDER.items():
        x = rng.dirichlet(np.ones(3))
        if constrained and order is not None:
            y = np.empty(3)
            y[order] = np.sort(x)[::-1]
            x = y
        w[k] = x
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    data = {m: MapData(m) for m in (1, 2, 3)}
    ref = {m: d.anchor_choices() for m, d in data.items()}
    lit = {m: d.gaps(ref[m]) for m, d in data.items()}
    rng = np.random.default_rng(SEED)
    lines = ['# G2b. Độ bền của H1 khi chỉ giữ thứ tự ưu tiên từ tài liệu (SMAA)', '',
             f'{N} mẫu mỗi kiểu (seed {SEED}); khoảng cách tới oracle TB 4 bối cảnh, toàn bộ cặp (phát triển + độc lập). '
             'Thứ tự: khẩn cấp L > d_mean > n_turn; hàng dễ đổ n_turn > d_mean > L; đông người d_mean > n_turn > L; '
             'bình thường không ràng buộc.', '',
             '| kiểu | bản đồ | H1 trọng số tài liệu | H1: trung vị [5%; 95%] | tỷ lệ mẫu H1 < bảng tra | tỷ lệ mẫu H1 < luôn FM2 | '
             'trọng số tài liệu tốt hơn % mẫu |', '|---|---|---|---|---|---|---|']
    verdict = {}
    for constrained, label in ((True, 'giữ thứ tự tài liệu'), (False, 'mốc: không ràng buộc')):
        res = {m: [] for m in data}
        for _ in range(N):
            w = draw(rng, constrained)
            for m, d in data.items():
                sel = copy.copy(d.sel)
                sel.anchor_w = w
                ch = dict(ref[m])
                ch['H1'] = {c: d.choose_h1(sel, v) for c, v in CONTEXTS.items()}
                res[m].append(d.gaps(ch)['H1'])
        for m in data:
            g = np.array(res[m])
            share = np.mean(g < lit[m]['bảng tra'])
            if constrained:
                verdict[m] = share
            lines.append(f'| {label} | {m} | {lit[m]["H1"]:.3f} | {np.median(g):.3f} [{np.percentile(g, 5):.3f}; '
                         f'{np.percentile(g, 95):.3f}] | {share:.0%} | {np.mean(g < lit[m]["luôn FM2"]):.0%} | '
                         f'{np.mean(g > lit[m]["H1"]):.0%} |')
    ok = all(v >= 0.8 for v in verdict.values())
    lk = ' / '.join(f'{lit[m]["bảng tra"]:.3f}' for m in data)
    fm = ' / '.join(f'{lit[m]["luôn FM2"]:.3f}' for m in data)
    lines += ['', f'Mốc: bảng tra {lk}; luôn FM2 {fm} (bản đồ 1 / 2 / 3).', '',
              f'**Tiêu chí định trước (≥ 80% mẫu có thứ tự cho H1 < bảng tra ở cả 3 bản đồ): '
              f'{"ĐẠT" if ok else "KHÔNG ĐẠT"}** ({" / ".join(f"{v:.0%}" for v in verdict.values())}).']
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
