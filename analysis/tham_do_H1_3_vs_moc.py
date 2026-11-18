"""Thăm dò (dữ liệu đã thấy): H1.3 so với các mốc A2 (FV, DL, DLg, LF) trên dev / hold / new. KHÔNG phải kiểm định."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ngoai_tuyen_lib import CI_, CTX, HIB, Arr, counts, fmt, gaps_boot  # noqa: E402
from phan_tich_lib import CANDS, P, SETS, Logit, select  # noqa: E402
from tham_do_rui_ro_planner_lib import LogitPP  # noqa: E402


def extra(m, dev):
    mod, model = LogitPP(dev.df), Logit(dev.df)

    def h13(f, c, pid, _pr):
        q = {p: model.p(f[p]['d_min']) for p in CANDS}
        g = {p: dict(f[p], L=f[p]['L'] / q[p]) for p in CANDS} if min(q.values()) < 0.70 else f
        ch = select(g, c)
        if ch == 'FM2' or c[0] == 0 or not f['FM2']['d_min'] >= 0.33:
            return ch
        return 'FM2' if mod.p(ch, f[ch]['d_min']) < mod.p('FM2', f['FM2']['d_min']) - 0.02 else ch
    return {'H1.3': h13}


arrs = {(m, t): Arr(m, t, extra) for m in SETS for t in ('dev', 'hold', 'new')}
dl, pooled = {}, {k: [] for k in CTX}
for m in SETS:
    V = arrs[(m, 'dev')].values()
    dl[m] = {k: CANDS[int(V[k][:, CI_].mean(0).argmax() if HIB[k] else V[k][:, CI_].mean(0).argmin())] for k in CTX}
    for k in CTX:
        pooled[k].append(V[k][:, CI_])
dlg = {k: CANDS[int(np.vstack(pooled[k]).mean(0).argmax() if HIB[k] else np.vstack(pooled[k]).mean(0).argmin())] for k in CTX}
rng = np.random.default_rng(2026)
S = ['H1.3', 'H1.2', 'FV', 'DL', 'DLg', 'LF', 'always FM2']
for t in ('dev', 'hold', 'new'):
    per = []
    for m in SETS:
        a = arrs[(m, t)]
        a.add_const('DL', dl[m]); a.add_const('DLg', dlg)
        per.append(gaps_boot(a, a.values(), counts(a.n, 2000, rng), S))
    g = {s: np.mean([p[s] for p in per], 0) for s in S}
    print(t, ' '.join(f'{s} {g[s][0]:.3f}' for s in S))
    for s in ('FV', 'DL', 'DLg', 'LF', 'always FM2'):
        print(f'   H1.3 − {s}: {fmt(g["H1.3"] - g[s])}')
    print('   per map H1.3/FV/DL:', [(round(p['H1.3'][0], 3), round(p['FV'][0], 3), round(p['DL'][0], 3)) for p in per])
