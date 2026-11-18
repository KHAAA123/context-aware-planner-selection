#!/usr/bin/env python3
"""Độ bất định của khoảng cách chuẩn hoá tới oracle (TB 4 bối cảnh) bằng bootstrap theo cặp (sau khi có kết quả, mô tả).

Lấy lại mẫu các CẶP có hoàn lại (2000 lần); mỗi mẫu tính lại trung bình từng chiến lược trong từng bối cảnh, rồi khoảng
cách chuẩn hoá như evaluate_contexts.py (0 = oracle, 1 = planner đơn tệ nhất) và trung bình 4 bối cảnh. Báo cáo khoảng
95% của H1 − bảng tra, H1 − luôn FM2, H1 − bộ chọn cố định, và tỷ lệ mẫu mà H1 có khoảng cách nhỏ nhất (trừ oracle).
Lựa chọn của bộ chọn lấy từ selector_choices.csv (do evaluate_contexts.py ghi), giá trị từ outcomes.csv (cùng luật phạt).
    python3 step_b/scripts/bootstrap_regret.py --results map3_hospital/results_stepB
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_contexts import ALL, CONTEXTS, LOOKUP, OUTCOME, context_scores, dominant  # noqa: E402

N_BOOT, SEED = 2000, 2026


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    args = ap.parse_args()
    res = Path(args.results)
    df = pd.read_csv(res / 'outcomes.csv')
    ch = pd.read_csv(res / 'selector_choices.csv')
    pairs = sorted(set(ch.pair_id))
    df = df[df.pair_id.isin(pairs)]
    sc = context_scores(df)
    names = [f'luôn {p}' for p in ALL] + ['bảng tra', 'cố định (S0)', 'H1', 'H1 (vector)', 'oracle']
    # V[ctx][name] = mảng giá trị theo thứ tự pairs
    V = {}
    for ctx, c in CONTEXTS.items():
        g = ch[ch.context == ctx].set_index('pair_id').loc[pairs]
        val = {p: np.array([sc.loc[(pid, p), ctx] for pid in pairs]) for p in ALL}
        V[ctx] = {**{f'luôn {p}': val[p] for p in ALL},
                  'bảng tra': val[LOOKUP[dominant(*c)]],
                  'cố định (S0)': np.array([val[p][i] for i, p in enumerate(g.fixed)]),
                  'H1': np.array([val[p][i] for i, p in enumerate(g.H1)]),
                  'H1 (vector)': np.array([val[p][i] for i, p in enumerate(g.H1_vector)]),
                  'oracle': np.array([val[p][i] for i, p in enumerate(g.oracle)])}
    rng = np.random.default_rng(SEED)
    n = len(pairs)
    reg = {k: [] for k in names}
    for b in range(N_BOOT + 1):
        idx = np.arange(n) if b == 0 else rng.integers(n, size=n)
        acc = {k: [] for k in names}
        for ctx in CONTEXTS:
            hi = True if ctx == 'S0 bình thường' else OUTCOME[ctx][1]
            mean = {k: V[ctx][k][idx].mean() for k in names}
            singles = [mean[f'luôn {p}'] for p in ALL]
            worst = min(singles) if hi else max(singles)
            den = abs(mean['oracle'] - worst)
            for k in names:
                acc[k].append(abs(mean['oracle'] - mean[k]) / den if den > 0 else 0.0)
        for k in names:
            reg[k].append(np.mean(acc[k]))
    reg = {k: np.array(v) for k, v in reg.items()}
    lines = [f'# Bootstrap khoảng cách tới oracle ({res}, {n} cặp, {N_BOOT} mẫu, seed {SEED})', '',
             '| chiến lược | ước lượng | khoảng 95% |', '|---|---|---|']
    for k in names:
        lo, hi_ = np.percentile(reg[k][1:], [2.5, 97.5])
        lines.append(f'| {k} | {reg[k][0]:.3f} | [{lo:.3f}; {hi_:.3f}] |')
    lines += ['', '| hiệu | ước lượng | khoảng 95% | tỷ lệ mẫu hiệu < 0 (H1 tốt hơn) |', '|---|---|---|---|']
    for other in ('bảng tra', 'luôn FM2', 'cố định (S0)'):
        d = reg['H1'] - reg[other]
        lo, hi_ = np.percentile(d[1:], [2.5, 97.5])
        lines.append(f'| H1 − {other} | {d[0]:+.3f} | [{lo:+.3f}; {hi_:+.3f}] | {np.mean(d[1:] < 0):.1%} |')
    others = [k for k in names if k not in ('oracle', 'H1')]
    best = np.mean([all(reg['H1'][b] <= reg[k][b] for k in others) for b in range(1, N_BOOT + 1)])
    lines += ['', f'- Tỷ lệ mẫu bootstrap mà H1 có khoảng cách nhỏ nhất trong mọi chiến lược (trừ oracle): {best:.1%}']
    out = res / 'bootstrap_regret.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
