"""Thiết kế kiểm định H1.3 (TRƯỚC khi sinh cặp seed 2030): ước tính độ rộng khoảng bootstrap của từng phép so sánh trên
dữ liệu ĐÃ THẤY (tập độc lập + cặp mới, 100 cặp/bản đồ — đúng cỡ của tập kiểm định), để đặt biên không kém và thứ tự
kiểm định. Không phải kết quả; chỉ dùng cho thiết kế.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phan_tich_lib import ANCH, CANDS, P, SETS, Logit, SetData, base_choices, select  # noqa: E402
from tham_do_rui_ro_planner_lib import LogitPP  # noqa: E402

DELTA = 0.02


def h13(mod, model):
    def fn(f, c, pid, _pr):
        q = {p: model.p(f[p]['d_min']) for p in CANDS}
        g = {p: dict(f[p], L=f[p]['L'] / q[p]) for p in CANDS} if min(q.values()) < 0.70 else f
        ch = select(g, c)
        if ch == 'FM2' or c[0] == 0 or not f['FM2']['d_min'] >= 0.33:
            return ch
        return 'FM2' if mod.p(ch, f[ch]['d_min']) < mod.p('FM2', f['FM2']['d_min']) - DELTA else ch
    return fn


def stats(d, ch, idx):
    pairs = [d.pairs[i] for i in idx]
    g, _ = d.gaps(ch, idx)
    t = {s: np.mean([d.val[(p, 'S1')][ch['S1'][s][p]] for p in pairs]) for s in ('H1.3', 'always FM2', 'H1.2')}
    c = {s: np.mean([d.val[(p, 'S3')][ch['S3'][s][p]] for p in pairs]) for s in ('H1.3', 'always FM2')}
    return [g['H1.2'] - g['always FM2'], g['H1.3'] - g['H1.2'], g['H1.3'] - g['always FM2'], g['H1'] - g['lookup'],
            t['H1.3'] - t['always FM2'], t['H1.2'] - t['always FM2'], c['H1.3'] - c['always FM2'], t['always FM2']]


LAB = ['gap H1.2 − FM2', 'gap H1.3 − H1.2', 'gap H1.3 − FM2', 'gap H1 − lookup', 'S1 time H1.3 − FM2 (s)',
       'S1 time H1.2 − FM2 (s)', 'S3 clr H1.3 − FM2 (m)', 'S1 time FM2 (s)']
rng = np.random.default_rng(1)
for tag in ('hold', 'new'):
    sets = []
    for m, s in SETS.items():
        dev = SetData(s['dev'])
        d = SetData(s[tag])
        mod = LogitPP(pd.read_csv(P / s['dev'] / 'outcomes.csv'))
        sets.append((d, base_choices(d, Logit(dev.df), {'H1.3': h13(mod, Logit(dev.df))})))
    B = []
    for b in range(2001):
        B.append(np.mean([stats(d, ch, np.arange(len(d.pairs)) if b == 0 else rng.integers(len(d.pairs), size=len(d.pairs)))
                          for d, ch in sets], axis=0))
    B = np.array(B)
    print(f'\n## tập {tag} (n = {[len(d.pairs) for d, _ in sets]}), TB 3 bản đồ, bootstrap 2000')
    for j, lab in enumerate(LAB):
        lo, hi = np.percentile(B[1:, j], [2.5, 97.5])
        print(f'{lab:26s} {B[0, j]:+8.3f}  [{lo:+.3f}; {hi:+.3f}]  nửa độ rộng {(hi - lo) / 2:.3f}')
