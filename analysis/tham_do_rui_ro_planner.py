"""Thăm dò tiếp (dữ liệu đã thấy, KHÔNG phải kiểm định): P̂ hiệu chuẩn theo bản đồ VÀ planner.

Mô hình: logistic(tới đích ~ d_min + hệ số chặn riêng cho mỗi planner ứng viên), khớp trên tập phát triển của bản đồ.
Bộ chọn thử:
  H1.2pp   = H1.2 nhưng P̂ có hệ số chặn theo planner (τ = 0,70);
  ETpp     = thành phần khẩn (u) dùng độ dài kỳ vọng theo đúng luật chấm (thất bại -> 2 × L dài nhất), các thành phần khác như H1.2pp.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phan_tich_lib import ANCH, CANDS, P, SETS, Logit, SetData, base_choices, select  # noqa: E402


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else float('nan')


class LogitPP:
    """logit P = a_planner + b · d_min (Newton–Raphson, ridge rất nhỏ)."""

    def __init__(self, df):
        d = df[df.planner.isin(CANDS) & df.d_min.notna()]
        Z = np.c_[[(d.planner == p).to_numpy(float) for p in CANDS]].T
        Z = np.c_[Z, d.d_min.to_numpy(float)]
        y = d.success.to_numpy(float)
        b = np.zeros(Z.shape[1])
        for _ in range(200):
            pr = 1 / (1 + np.exp(-Z @ b))
            H = (Z * (pr * (1 - pr))[:, None]).T @ Z + 1e-6 * np.eye(len(b))
            step = np.linalg.solve(H, Z.T @ (y - pr))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        self.b = b

    def p(self, planner, d_min):
        if np.isnan(d_min):
            return 0.05
        z = self.b[CANDS.index(planner)] + self.b[-1] * d_min
        return float(np.clip(1 / (1 + np.exp(-z)), 0.05, 0.999))


print('## Mô hình P̂ theo planner: khớp trên tập phát triển, đánh giá trên tập độc lập + cặp mới (chỉ 3 ứng viên)')
pp = {}
for m, sets in SETS.items():
    dev = pd.read_csv(P / sets['dev'] / 'outcomes.csv')
    test = pd.concat([pd.read_csv(P / sets[t] / 'outcomes.csv') for t in ('hold', 'new')])
    test = test[test.planner.isin(CANDS) & test.d_min.notna()]
    one, mod = Logit(dev), LogitPP(dev)
    pp[m] = mod
    y = test.success.to_numpy(float)
    for name, pr in (('d_min (bài)', np.array([one.p(v) for v in test.d_min])),
                     ('d_min + planner', np.array([mod.p(pl, v) for pl, v in zip(test.planner, test.d_min)]))):
        ll = -np.mean(y * np.log(pr) + (1 - y) * np.log(1 - pr))
        cal = '; '.join(f'{pl} {pr[test.planner.to_numpy() == pl].mean():.2f}/{y[test.planner.to_numpy() == pl].mean():.2f}' for pl in CANDS)
        print(f'map {m} {name:16s} log-loss {ll:.3f} AUC {auc(y, pr):.3f} | dự đoán/thật: {cal}')


def make(m):
    mod = pp[m]

    def q(f):
        return {p: mod.p(p, f[p]['d_min']) for p in CANDS}

    def h12pp(f, c, pid, _pr, tau=0.70):
        r = q(f)
        if min(r.values()) < tau:
            f = {p: dict(f[p], L=f[p]['L'] / r[p]) for p in CANDS}
        return select(f, c)

    def etpp(f, c, pid, _pr, tau=0.70):
        r = q(f)
        lmax = max(f[p]['L'] for p in CANDS)
        gate = min(r.values()) < tau
        g = {}
        for p in CANDS:
            el = r[p] * f[p]['L'] + (1 - r[p]) * 2 * lmax
            base = f[p]['L'] / r[p] if gate else f[p]['L']
            g[p] = dict(f[p], L=c[0] * el + (1 - c[0]) * base)
        return select(g, c)

    return {'H1.2pp': h12pp, 'ETpp': etpp}


print('\n## Bộ chọn (độ chênh TB 4 bối cảnh) và theo bối cảnh so với luôn-FM2')
rows = []
for m, sets in SETS.items():
    dev = SetData(sets['dev'])
    model = Logit(dev.df)
    for tag in ('dev', 'hold', 'new'):
        d = dev if tag == 'dev' else SetData(sets[tag])
        ch = base_choices(d, model, make(m))
        g, per = d.gaps(ch)
        rows.append((m, tag, g, per))
        print(f'map {m} {tag}: FM2 {g["always FM2"]:.3f} | H1.2 {g["H1.2"]:.3f} | H1.2pp {g["H1.2pp"]:.3f} | ETpp {g["ETpp"]:.3f}')
        for n in ('always FM2', 'H1.2', 'ETpp'):
            print(f'    {n:11s} ' + ' '.join(f'{k} {per[n][k]:.3f}' for k in ANCH)
                  + f' | khẩn: {d.mean_val(ch, "S1", n):.2f} s, tới đích {d.arrival(ch, "S1", n):.2f}'
                  + f' | thường: tới đích {d.arrival(ch, "S0", n):.2f}')
print('\n## Tổng 9 ô')
for n in ('always FM2', 'lookup', 'H1', 'H1.2', 'H1.2pp', 'ETpp'):
    v = [r[2][n] for r in rows]
    win = sum(r[2][n] < r[2]['always FM2'] - 1e-9 for r in rows)
    ctx_win = {k: sum(r[3][n][k] <= r[3]['always FM2'][k] + 1e-9 for r in rows) for k in ANCH}
    print(f'{n:11s} TB {np.mean(v):.3f} | thắng FM2 {win}/9 ô | không kém FM2 theo bối cảnh: {ctx_win}')
