"""Bản véc-tơ hoá của phan_tich_lib cho A1–A3 (KE_HOACH_A1_A4.md): luật phạt và thước đo có tham số, bootstrap nhanh.

Lựa chọn của mọi chiến lược lấy từ phan_tich_lib.base_choices (chỉ phụ thuộc đặc trưng đường vạch); oracle tính lại theo
giá trị của từng biến thể. Với tham số gốc, khoảng cách khớp phan_tich_lib (đã kiểm với số đã công bố).
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phan_tich_lib import ALL, CANDS, D_SAFE, LOOKUP, SETS, Logit, SetData, base_choices, dominant  # noqa: E402

CTX = ['S0', 'S1', 'S2', 'S3']
HIB = {'S0': True, 'S1': False, 'S2': False, 'S3': True}
CI_ = [ALL.index(p) for p in CANDS]


def filt(f, p):
    """Bộ lọc cứng cho mốc bảng tra: giữ p nếu qua lọc, không thì FM2 nếu qua lọc, không thì ứng viên d_min lớn nhất."""
    def dm(q):
        v = f[q]['d_min']
        return -1e9 if math.isnan(v) else v
    if dm(p) >= D_SAFE:
        return p
    if dm('FM2') >= D_SAFE:
        return 'FM2'
    return max(CANDS, key=dm)


EXTRA = {'LF': lambda f, c, pid, pr: filt(f, LOOKUP[dominant(c)]),
         'FV': lambda f, c, pid, pr: filt(f, 'Voronoi' if dominant(c) == 'S3' else 'FM2')}


class Arr:
    """Một tập (bản đồ m, tag) dưới dạng mảng (n cặp × 4 planner theo ALL)."""

    def __init__(self, m, tag, extra=None):
        self.m, self.tag = m, tag
        d = SetData(SETS[m][tag])
        dev = d if tag == 'dev' else SetData(SETS[m]['dev'])
        self.pairs = d.pairs
        g = d.df.set_index(['pair_id', 'planner'])

        def mat(col):
            return np.array([[float(g.loc[(p, pl), col]) for pl in ALL] for p in self.pairs])
        self.raw = {c: mat(c) for c in ('time_s', 'acc_rms', 'acc_p95', 'jerk_rms', 'exec_clr_mean_m')}
        self.ok = mat('success') == 1
        ch = base_choices(d, Logit(dev.df), {**EXTRA, **(extra(m, dev) if extra else {})})
        names = [s for s in ch['S0'] if s != 'oracle']
        self.ch = {s: {k: np.array([ALL.index(ch[k][s][p]) for p in self.pairs]) for k in CTX} for s in names}
        self.n = len(self.pairs)

    def add_const(self, name, table):
        """Chiến lược hằng theo bối cảnh: table {ctx: planner}."""
        self.ch[name] = {k: np.full(self.n, ALL.index(table[k])) for k in CTX}

    def values(self, time_mult=2.0, clr_fail='worst', s2='acc_rms'):
        """{ctx: (n, 4)} giá trị đã phạt; S0 = TB min–max trong cặp của S1–S3 (1 = tốt nhất)."""
        out = {}
        for k, col, hi in (('S1', 'time_s', False), ('S2', s2, False), ('S3', 'exec_clr_mean_m', True)):
            v = self.raw[col].copy()
            ok = self.ok
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                ref = np.where(ok, v, np.nan)
                if hi:
                    w = np.where(ok.any(1), np.nanmin(ref, 1), np.nanmin(v, 1))
                else:
                    w = np.where(ok.any(1), np.nanmax(ref, 1), np.nanmax(v, 1)) * (time_mult if col == 'time_s' else 1)
            if hi and clr_fail == 'zero':
                w = np.zeros(self.n)
            fill = np.broadcast_to(w[:, None], v.shape)
            v = np.where(~ok & ~np.isnan(fill), fill, v)
            out[k] = v
        comp = np.zeros((self.n, 4))
        for k in ('S1', 'S2', 'S3'):
            v = out[k]
            lo, sp = v.min(1, keepdims=True), v.max(1, keepdims=True) - v.min(1, keepdims=True)
            r = np.where(sp > 0, (v - lo) / np.where(sp > 0, sp, 1), 1.0)
            comp += r if HIB[k] else 1 - r
        out['S0'] = comp / 3
        return out


def counts(n, B, rng):
    """Ma trận số lần xuất hiện (B+1, n); hàng 0 = mẫu gốc."""
    C = np.ones((B + 1, n))
    for b in range(1, B + 1):
        C[b] = np.bincount(rng.integers(n, size=n), minlength=n)
    return C


def gaps_boot(a, V, C, strats, weights=None, denom='worst'):
    """Khoảng cách tới oracle (B+1,) cho mỗi chiến lược, TB có trọng số qua 4 bối cảnh neo."""
    w = weights or {k: 0.25 for k in CTX}
    out = {s: 0.0 for s in strats}
    idx = np.arange(a.n)
    for k in CTX:
        v = V[k]
        vc = v[:, CI_]
        orc = np.array(CI_)[vc.argmax(1) if HIB[k] else vc.argmin(1)]
        cols = [v[idx, orc]] + [v[:, j] for j in range(4)] + [v[idx, a.ch[s][k]] for s in strats]
        M = C @ np.stack(cols, 1) / a.n
        o, singles, ms = M[:, 0], M[:, 1:5], M[:, 5:]
        if denom == 'worst':
            ref = singles.min(1) if HIB[k] else singles.max(1)
        else:
            ref = singles.mean(1)
        den = np.abs(o - ref)
        for j, s in enumerate(strats):
            out[s] = out[s] + w[k] * np.where(den > 0, np.abs(o - ms[:, j]) / np.where(den > 0, den, 1), 0.0)
    return out


def mean_boot(a, V, C, s, k):
    return C @ V[k][np.arange(a.n), a.ch[s][k]] / a.n


def ci(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return x[0], lo, hi


def fmt(x, nd=3):
    e, lo, hi = ci(x)
    star = '' if lo <= 0 <= hi else ' *'
    return f'{e:+.{nd}f} [{lo:+.{nd}f}; {hi:+.{nd}f}]{star}'
