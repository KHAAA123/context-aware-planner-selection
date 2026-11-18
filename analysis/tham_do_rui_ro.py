"""Thăm dò (dữ liệu đã thấy, KHÔNG phải kiểm định): mô hình rủi ro không tới đích tốt hơn + tiêu chí thời gian kỳ vọng cho chuyến khẩn.

1. P̂ theo đặc trưng đường vạch: chỉ d_min (như bài) so với d_min + d_mean (+ L, n). Khớp trên tập phát triển của từng bản đồ,
   đo log-loss và AUC trên tập độc lập + cặp mới (ngoài mẫu khớp).
2. Các biến thể bộ chọn, so với H1.2 và luôn-FM2 trên dev / hold / new, theo từng bối cảnh.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phan_tich_lib import ALL, ANCH, CANDS, P, SETS, SetData, base_choices, blend, select  # noqa: E402


class LogitX:
    """Logistic nhiều biến (Newton–Raphson, chuẩn hoá đặc trưng), cắt [0,05; 0,999]."""

    def __init__(self, df, cols):
        d = df.dropna(subset=cols)
        self.cols = cols
        X = d[cols].to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        y = d.success.to_numpy(float)
        b = np.zeros(Z.shape[1])
        for _ in range(100):
            p = 1 / (1 + np.exp(-Z @ b))
            H = (Z * (p * (1 - p))[:, None]).T @ Z + 1e-6 * np.eye(len(b))
            step = np.linalg.solve(H, Z.T @ (y - p))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        self.b = b

    def p_row(self, feat):
        x = np.array([feat[c] for c in self.cols], float)
        if np.any(np.isnan(x)):
            return 0.05
        z = np.r_[1.0, (x - self.mu) / self.sd]
        return float(np.clip(1 / (1 + np.exp(-z @ self.b)), 0.05, 0.999))


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


SPECS = {'d_min': ['d_min'], 'd_min+d_mean': ['d_min', 'd_mean'], 'd_min+d_mean+L': ['d_min', 'd_mean', 'L'],
         'd_min+d_mean+L+n': ['d_min', 'd_mean', 'L', 'n_turn']}

print('## 1. Mô hình rủi ro: khớp trên tập phát triển, đánh giá trên tập độc lập + cặp mới')
models = {}
for m, sets in SETS.items():
    dev = pd.read_csv(P / sets['dev'] / 'outcomes.csv')
    test = pd.concat([pd.read_csv(P / sets[t] / 'outcomes.csv') for t in ('hold', 'new')])
    models[m] = {}
    for name, cols in SPECS.items():
        mod = LogitX(dev, cols)
        models[m][name] = mod
        t = test.dropna(subset=cols)
        p = np.array([mod.p_row(r) for r in t[cols].to_dict('records')])
        y = t.success.to_numpy(float)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        print(f'map {m} {name:18s} log-loss {ll:.3f}  AUC {auc(y, p):.3f}')
    # hiệu chuẩn theo planner (mô hình d_min và d_min+d_mean) trên tập ngoài mẫu
    for name in ('d_min', 'd_min+d_mean'):
        mod = models[m][name]
        rows = []
        for pl in CANDS:
            t = test[(test.planner == pl)].dropna(subset=SPECS[name])
            p = np.array([mod.p_row(r) for r in t[SPECS[name]].to_dict('records')])
            rows.append(f'{pl}: dự đoán {p.mean():.2f} / thật {t.success.mean():.2f}')
        print(f'   {name}: ' + '; '.join(rows))


def variants(m, d):
    mods = models[m]

    def pr(f, name):
        return {p: mods[name].p_row(f[p]) for p in CANDS}

    def h12x(f, c, pid, _pr, name='d_min+d_mean', tau=0.70):
        q = pr(f, name)
        if min(q.values()) < tau:
            f = {p: dict(f[p], L=f[p]['L'] / q[p]) for p in CANDS}
        return select(f, c)

    def exp_time(f, c, pid, _pr, name='d_min+d_mean'):
        """Độ dài kỳ vọng kiểu đánh giá: thành công -> L, thất bại -> 2 × L dài nhất của cặp; áp cho thành phần khẩn (u)."""
        q = pr(f, name)
        lmax = max(f[p]['L'] for p in CANDS)
        u = c[0]
        g = {}
        for p in CANDS:
            el = q[p] * f[p]['L'] + (1 - q[p]) * 2 * lmax
            g[p] = dict(f[p], L=u * el + (1 - u) * f[p]['L'])
        return select(g, c)

    def exp_time_gate(f, c, pid, _pr, name='d_min+d_mean'):
        """Như exp_time cho thành phần khẩn, cộng cổng H1.2 (τ = 0,70) cho các bối cảnh khác."""
        q = pr(f, name)
        lmax = max(f[p]['L'] for p in CANDS)
        u = c[0]
        gate = min(q.values()) < 0.70
        g = {}
        for p in CANDS:
            el = q[p] * f[p]['L'] + (1 - q[p]) * 2 * lmax
            base = f[p]['L'] / q[p] if gate else f[p]['L']
            g[p] = dict(f[p], L=u * el + (1 - u) * base)
        return select(g, c)

    def exp_time_dmin(f, c, pid, _pr):
        return exp_time(f, c, pid, _pr, name='d_min')

    return {'H1.2x (P̂ d_min+d_mean)': h12x, 'ET (thời gian kỳ vọng, P̂ 2 biến)': exp_time,
            'ET+cổng': exp_time_gate, 'ET (P̂ chỉ d_min)': exp_time_dmin}


print('\n## 2. Biến thể bộ chọn (độ chênh TB 4 bối cảnh; theo bối cảnh S0/S1/S2/S3)')
summary = []
for m, sets in SETS.items():
    dev = SetData(sets['dev'])
    from phan_tich_lib import Logit  # noqa: E402
    model = Logit(dev.df)
    for tag in ('dev', 'hold', 'new'):
        d = dev if tag == 'dev' else SetData(sets[tag])
        ch = base_choices(d, model, variants(m, d))
        g, per = d.gaps(ch)
        names = ['always FM2', 'lookup', 'H1', 'H1.2'] + list(variants(m, d))
        line = ' | '.join(f'{n} {g[n]:.3f}' for n in names)
        print(f'map {m} {tag}: {line}')
        for n in ['always FM2', 'H1.2', 'ET (thời gian kỳ vọng, P̂ 2 biến)', 'ET+cổng']:
            print(f'     {n:34s} ' + ' '.join(f'{k} {per[n][k]:.3f}' for k in ANCH)
                  + f' | S1 thời gian {d.mean_val(ch, "S1", n):.2f} s, tới đích {d.arrival(ch, "S1", n):.2f}')
        summary.append((m, tag, {n: g[n] for n in names}))
print('\n## Tổng: TB qua 9 ô (3 bản đồ × 3 tập)')
for n in summary[0][2]:
    v = [s[2][n] for s in summary]
    beats = sum(s[2][n] < s[2]['always FM2'] - 1e-9 for s in summary)
    print(f'{n:34s} TB {np.mean(v):.3f}  thắng luôn-FM2 ở {beats}/9 ô')
