#!/usr/bin/env python3
"""G2 (PREREG_ngoai_tuyen.md): độ nhạy của H1 với phán đoán AHP của 4 tình huống neo.

Dịch phán đoán trên thang Saaty rời rạc: (a) ±1 bậc, (b) ±2 bậc, (c) rút ngẫu nhiên toàn thang (mốc). 1000 mẫu mỗi kiểu,
seed 2026, bỏ mẫu có CR > 0,10. Đánh giá H1 trên toàn bộ cặp (phát triển + độc lập) của từng bản đồ.
    python3 step_b/scripts/ahp_sensitivity.py --out bao_cao_3_ban_do/G2_do_nhay_AHP.md
"""
import argparse
import copy

import numpy as np
import yaml

from context_selector import CONFIG, ahp_weights, pairwise_matrix
from offline_data import CONTEXTS, P, MapData

N, SEED = 1000, 2026
SCALE = [1 / (9 - i) for i in range(8)] + [1.0] + [float(i) for i in range(2, 10)]   # 1/9 … 1 … 9 (17 bậc)


def to_idx(v):
    return int(np.argmin([abs(np.log(v) - np.log(s)) for s in SCALE]))


def sample(base, kind, rng):
    """base: {neo: {phán đoán: giá trị}} -> bản dịch chuyển."""
    out = copy.deepcopy(base)
    for a in out.values():
        for k, v in a.items():
            if kind == 'c':
                a[k] = SCALE[int(rng.integers(len(SCALE)))]
            else:
                step = 1 if kind == 'a' else 2
                a[k] = SCALE[int(np.clip(to_idx(v) + rng.integers(-step, step + 1), 0, len(SCALE) - 1))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    crit = cfg['criteria']
    base = {name.split('_')[0]: a['respondents']['literature'] for name, a in cfg['anchors'].items()}
    data = {m: MapData(m) for m in (1, 2, 3)}
    ref = {m: d.anchor_choices() for m, d in data.items()}
    lit = {m: d.gaps(ref[m]) for m, d in data.items()}
    rng = np.random.default_rng(SEED)
    lines = ['# G2. Độ nhạy của H1 với trọng số AHP', '',
             f'{N} mẫu mỗi kiểu (seed {SEED}); bỏ mẫu có CR > 0,10. Khoảng cách tới oracle TB 4 bối cảnh, toàn bộ cặp '
             '(phát triển + độc lập). Trọng số tài liệu: ' +
             '; '.join(f'bản đồ {m}: H1 {lit[m]["H1"]:.3f}, bảng tra {lit[m]["bảng tra"]:.3f}, luôn FM2 {lit[m]["luôn FM2"]:.3f}'
                       for m in data), '',
             '| kiểu | mẫu giữ lại | bản đồ | H1: trung vị [5%; 95%] | tỷ lệ mẫu H1 < bảng tra | tỷ lệ mẫu H1 < luôn FM2 |',
             '|---|---|---|---|---|---|']
    for kind, label in (('a', '±1 bậc'), ('b', '±2 bậc'), ('c', 'ngẫu nhiên toàn thang (mốc)')):
        res = {m: [] for m in data}
        kept = 0
        for _ in range(N):
            j = sample(base, kind, rng)
            w, ok = {}, True
            for k, jj in j.items():
                ww, cr = ahp_weights(pairwise_matrix(jj, crit))
                w[k] = ww
                ok &= cr <= 0.10
            if not ok:
                continue
            kept += 1
            for m, d in data.items():
                sel = copy.copy(d.sel)
                sel.anchor_w = w
                ch = dict(ref[m])
                ch['H1'] = {c: d.choose_h1(sel, ctxv) for c, ctxv in CONTEXTS.items()}
                res[m].append(d.gaps(ch)['H1'])
        for m in data:
            g = np.array(res[m])
            lines.append(f'| {label} | {kept}/{N} | {m} | {np.median(g):.3f} [{np.percentile(g, 5):.3f}; '
                         f'{np.percentile(g, 95):.3f}] | {np.mean(g < lit[m]["bảng tra"]):.0%} | '
                         f'{np.mean(g < lit[m]["luôn FM2"]):.0%} |')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
