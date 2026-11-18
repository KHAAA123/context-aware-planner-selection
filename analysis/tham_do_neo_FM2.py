"""Thăm dò (dữ liệu đã thấy, KHÔNG phải kiểm định): bộ chọn "neo FM2" — giữ lựa chọn của H1.2 trừ khi nó rủi ro hơn FM2.

P̂ theo bản đồ và planner (logistic d_min + hệ số chặn planner, khớp trên tập phát triển). Quy tắc:
  chọn c = H1.2; nếu c ≠ FM2 và P̂(c) < P̂(FM2) − δ thì dùng FM2.
Biến thể: áp cho mọi bối cảnh (ANCH-all) hoặc chỉ khi u > 0 (khẩn).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phan_tich_lib import ANCH, CANDS, P, SETS, Logit, SetData, base_choices, select  # noqa: E402
from tham_do_rui_ro_planner_lib import LogitPP  # noqa: E402

pp = {m: LogitPP(pd.read_csv(P / s['dev'] / 'outcomes.csv')) for m, s in SETS.items()}


def make(m, model):
    mod = pp[m]

    def h12(f, c):
        q = {p: model.p(f[p]['d_min']) for p in CANDS}
        if min(q.values()) < 0.70:
            f = {p: dict(f[p], L=f[p]['L'] / q[p]) for p in CANDS}
        return select(f, c)

    def anchored(delta, urgent_only):
        def fn(f, c, pid, _pr):
            ch = h12(f, c)
            if ch == 'FM2' or (urgent_only and c[0] == 0) or f['FM2']['d_min'] < 0.33:
                return ch
            return 'FM2' if mod.p(ch, f[ch]['d_min']) < mod.p('FM2', f['FM2']['d_min']) - delta else ch
        return fn

    return {'neo δ=0 (mọi bối cảnh)': anchored(0.0, False), 'neo δ=0.02 (mọi bối cảnh)': anchored(0.02, False),
            'neo δ=0 (chỉ khẩn)': anchored(0.0, True), 'neo δ=0.02 (chỉ khẩn)': anchored(0.02, True)}


rows = []
for m, sets in SETS.items():
    dev = SetData(sets['dev'])
    model = Logit(dev.df)
    for tag in ('dev', 'hold', 'new'):
        d = dev if tag == 'dev' else SetData(sets[tag])
        ch = base_choices(d, model, make(m, model))
        g, per = d.gaps(ch)
        rows.append((m, tag, g, per, d, ch))
names = ['always FM2', 'H1.2'] + list(make(1, None).keys())
print('| tập | ' + ' | '.join(names) + ' |')
for m, tag, g, per, d, ch in rows:
    print(f'| map {m} {tag} | ' + ' | '.join(f'{g[n]:.3f}' for n in names) + ' |')
print()
for n in names:
    v = [r[2][n] for r in rows]
    win = sum(r[2][n] < r[2]['always FM2'] - 1e-9 for r in rows)
    ctx = {k: sum(r[3][n][k] <= r[3]['always FM2'][k] + 1e-9 for r in rows) for k in ANCH}
    s1 = np.mean([r[4].mean_val(r[5], 'S1', n) - r[4].mean_val(r[5], 'S1', 'always FM2') for r in rows])
    s3 = np.mean([r[4].mean_val(r[5], 'S3', n) - r[4].mean_val(r[5], 'S3', 'always FM2') for r in rows])
    arr = np.mean([np.mean([r[4].arrival(r[5], k, n) for k in ANCH]) for r in rows])
    print(f'{n:28s} TB {np.mean(v):.3f} | thắng FM2 {win}/9 | không kém FM2 theo bối cảnh {ctx} | '
          f'khẩn − FM2 {s1:+.2f} s | đông người − FM2 {s3:+.3f} m | tới đích TB {arr:.3f}')
