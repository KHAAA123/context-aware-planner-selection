"""Thư viện phân tích ngoại tuyến độc lập (viết lại từ mô tả trong bài, không dùng mã cũ) — dùng cho các phân tích bổ sung.

Đã kiểm 28/10/2026: tái lập đúng mọi độ chênh, hiệu chuẩn, tỷ lệ cổng mở và Bảng 5 của bài. Chỉ đọc outcomes.csv.
Chạy trong container: docker exec -w /home/kha/hospital_delivery_robot hospital_nav python3 analysis/<script>.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
ALL = ['AStar', 'ThetaStar', 'FM2', 'Voronoi']
CANDS = ['ThetaStar', 'FM2', 'Voronoi']
D_SAFE = 0.33
JUDG = {'S0': (1, 1, 1), 'S1': (5, 7, 2), 'S2': (1 / 2, 1 / 5, 1 / 3), 'S3': (1 / 5, 1 / 2, 3)}
ANCH = {'S0': (0, 0, 0), 'S1': (1, 0, 0), 'S2': (0, 1, 0), 'S3': (0, 0, 1)}
OUT = {'S1': ('time_s', False), 'S2': ('acc_rms', False), 'S3': ('exec_clr_mean_m', True)}
LOOKUP = {'S0': 'FM2', 'S1': 'ThetaStar', 'S2': 'FM2', 'S3': 'Voronoi'}
TIE = ['S1', 'S3', 'S2', 'S0']
SETS = {1: {'dev': 'step_b/results', 'hold': 'step_b/results_holdout', 'new': 'step_b/results_h12',
            'mppi': 'step_b/results_mppi'},
        2: {'dev': 'map2_clinic/results_stepB', 'hold': 'map2_clinic/results_holdout', 'new': 'map2_clinic/results_h12',
            'mppi': 'map2_clinic/results_mppi'},
        3: {'dev': 'map3_hospital/results_stepB', 'hold': 'map3_hospital/results_holdout',
            'new': 'map3_hospital/results_h12', 'long': 'map3_hospital/results_long', 'mppi': 'map3_hospital/results_mppi'}}


def ahp(j):
    a, b, c = j
    m = np.array([[1, a, b], [1 / a, 1, c], [1 / b, 1 / c, 1]], float)
    vals, vecs = np.linalg.eig(m)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    return w / w.sum()


W = {k: ahp(v) for k, v in JUDG.items()}


def act(u, f, r):
    return {'S0': min(1 - u, 1 - f, 1 - r), 'S1': u, 'S2': f, 'S3': r}


def blend(c):
    a = act(*c)
    return sum(a[k] * W[k] for k in a) / sum(a.values())


def dominant(c):
    a = act(*c)
    m = max(a.values())
    return next(k for k in TIE if abs(a[k] - m) < 1e-9)


def topsis_minmax(X, w, benefit):
    X = np.asarray(X, float)
    lo, hi = X.min(0), X.max(0)
    R = np.ones_like(X)
    for j in range(X.shape[1]):
        if hi[j] > lo[j]:
            r = (X[:, j] - lo[j]) / (hi[j] - lo[j])
            R[:, j] = r if benefit[j] else 1 - r
    V = R * w
    dp = np.sqrt(((V - V.max(0)) ** 2).sum(1))
    dm = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    den = dp + dm
    return np.where(den > 0, dm / np.where(den > 0, den, 1), 1.0)


def select(feat, c, w=None, crit3='n_turn', cands=None, d_safe=D_SAFE):
    """feat: {planner: dict(L, d_min, d_mean, n_turn, K)}. Bộ lọc cứng rồi TOPSIS min–max (H1)."""
    cands = cands or CANDS
    w = blend(c) if w is None else w
    dmin = {p: (feat[p]['d_min'] if not math.isnan(feat[p]['d_min']) else -1e9) for p in cands}
    safe = [p for p in cands if dmin[p] >= d_safe]
    if not safe:
        return max(cands, key=lambda p: dmin[p])
    if len(safe) == 1:
        return safe[0]
    X = [[feat[p]['L'], feat[p]['d_mean'], feat[p][crit3]] for p in safe]
    s = topsis_minmax(X, w, [False, True, False])
    return safe[int(np.argmax(s))]


class Logit:
    """P̂(tới đích | d_min), hợp lý cực đại, cắt [0,05; 0,999]."""

    def __init__(self, df):
        d = df[df.d_min.notna()]
        x, y = d.d_min.to_numpy(float), d.success.to_numpy(float)
        X = np.c_[np.ones_like(x), x]
        b = np.zeros(2)
        for _ in range(100):
            p = 1 / (1 + np.exp(-X @ b))
            step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
            b += step
            if np.abs(step).max() < 1e-12:
                break
        self.a, self.b, self.base, self.n = b[0], b[1], y.mean(), len(y)

    def p(self, d):
        if d is None or (isinstance(d, float) and math.isnan(d)):
            return 0.05
        if self.b <= 0:
            return float(np.clip(self.base, 0.05, 0.999))
        return float(np.clip(1 / (1 + np.exp(-(self.a + self.b * d))), 0.05, 0.999))


class SetData:
    """Một tập kết quả: giá trị theo bối cảnh đã phạt thất bại (lượt hỏng = giá trị tệ nhất của cặp, thời gian ×2)."""

    def __init__(self, rel, time_mult=2.0):
        df = pd.read_csv(P / rel / 'outcomes.csv')
        self.df = df
        pairs = sorted(set(df.pair_id))
        self.pairs = [p for p in pairs if set(ALL) <= set(df[df.pair_id == p].planner)]
        self.val, self.feat, self.ok, self.raw = {}, {}, {}, {}
        for pid in self.pairs:
            g = df[df.pair_id == pid].set_index('planner').loc[ALL]
            succ = g.success.astype(int) == 1
            pen = {}
            for k, (col, hi) in OUT.items():
                v = g[col].astype(float).copy()
                ref = v[succ] if succ.any() else v.dropna()
                if len(ref):
                    worst = ref.min() if hi else ref.max() * (time_mult if col == 'time_s' else 1)
                    v[~succ] = worst
                pen[k] = v
            comp = pd.Series(0.0, index=ALL)
            for k, (col, hi) in OUT.items():
                v = pen[k]
                sp = v.max() - v.min()
                r = (v - v.min()) / sp if sp > 0 else pd.Series(1.0, index=ALL)
                comp += r if hi else 1 - r
            pen['S0'] = comp / 3
            for k in ANCH:
                self.val[(pid, k)] = pen[k].to_dict()
            self.feat[pid] = {p: {c: float(g.loc[p, c]) for c in ['L', 'd_min', 'd_mean', 'n_turn', 'K']} for p in ALL}
            self.ok[pid] = succ.to_dict()
            self.raw[pid] = {p: {c: float(g.loc[p, c]) for c in ['time_s', 'acc_rms', 'exec_clr_mean_m']} for p in ALL}

    @staticmethod
    def hib(k):
        return True if k == 'S0' else OUT[k][1]

    def gaps(self, ch, idx=None):
        """ch: {ctx: {strategy: {pair: planner}}} (phải có 'oracle' và 'always <p>') -> độ chênh TB 4 bối cảnh."""
        pairs = self.pairs if idx is None else [self.pairs[i] for i in idx]
        out, per = {}, {}
        for k in ANCH:
            hi = self.hib(k)
            means = {s: np.mean([self.val[(pid, k)][ch[k][s][pid]] for pid in pairs]) for s in ch[k]}
            singles = [means[f'always {p}'] for p in ALL]
            worst = min(singles) if hi else max(singles)
            den = abs(means['oracle'] - worst)
            for s in ch[k]:
                g = abs(means['oracle'] - means[s]) / den if den > 0 else 0
                per.setdefault(s, {})[k] = g
                out[s] = out.get(s, 0) + g / 4
        return out, per

    def mean_val(self, ch, k, s):
        return np.mean([self.val[(pid, k)][ch[k][s][pid]] for pid in self.pairs])

    def arrival(self, ch, k, s):
        return np.mean([self.ok[pid][ch[k][s][pid]] for pid in self.pairs])


def base_choices(d, model, extra=None):
    """Lựa chọn của các chiến lược chuẩn ở 4 bối cảnh neo; extra: {tên: hàm(feat, c, pid) -> planner}."""
    ch = {}
    for k, c in ANCH.items():
        hi = SetData.hib(k)
        row = {}
        for pid in d.pairs:
            f = {p: d.feat[pid][p] for p in CANDS}
            v = d.val[(pid, k)]
            pr = {p: model.p(f[p]['d_min']) for p in CANDS}
            gate = min(pr.values()) < 0.70
            f12 = {p: dict(f[p], L=f[p]['L'] / pr[p]) for p in CANDS} if gate else f
            r = {**{f'always {p}': p for p in ALL}, 'lookup': LOOKUP[dominant(c)], 'H1': select(f, c), 'H1.2': select(f12, c),
                 'oracle': (max if hi else min)(CANDS, key=lambda p: v[p])}
            for name, fn in (extra or {}).items():
                r[name] = fn(f, c, pid, pr)
            for s, pl in r.items():
                row.setdefault(s, {})[pid] = pl
        ch[k] = row
    return ch
