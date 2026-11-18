#!/usr/bin/env python3
"""Bộ chọn đường theo bối cảnh (hướng H1), dùng chung cho node ROS 2 và phân tích offline.

  AHP:   ma trận so sánh cặp 3 x 3 của từng tình huống neo -> trọng số (vector riêng chính), tỷ số nhất quán CR;
         nhiều người trả lời được gộp bằng trung bình nhân từng phán đoán (AIJ).
  Fuzzy: bối cảnh c = (u, f, rho) -> độ kích hoạt a0 = min(1-u, 1-f, 1-rho), a1 = u, a2 = f, a3 = rho
         -> w(c) = sum(ak * w(Sk)) / sum(ak)   (Takagi–Sugeno bậc 0).
  Chọn:  lọc d_min >= d_safe, rồi TOPSIS (step_a_screening/scripts/selector.py) với w(c); chuẩn hoá theo
         `normalization` trong selector.yaml (minmax = chính, vector = độ nhạy).

    python3 step_b/scripts/context_selector.py          # in trọng số AHP các tình huống neo và CR
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'step_a_screening' / 'scripts'))
from selector import topsis  # noqa: E402

CONFIG = ROOT / 'step_b' / 'config' / 'selector.yaml'
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12}       # chỉ số ngẫu nhiên của Saaty
ANCHOR_VAR = {'S0': None, 'S1': 'u', 'S2': 'f', 'S3': 'rho'}


def pairwise_matrix(j, criteria):
    """j: {'A_vs_B': a} -> ma trận A[i][k] = mức quan trọng của tiêu chí i so với k."""
    n = len(criteria)
    m = np.ones((n, n))
    for i in range(n):
        for k in range(i + 1, n):
            a = float(j[f'{criteria[i]}_vs_{criteria[k]}'])
            m[i, k], m[k, i] = a, 1.0 / a
    return m


def ahp_weights(m):
    """Trọng số = vector riêng ứng với trị riêng lớn nhất; trả về (w, CR)."""
    vals, vecs = np.linalg.eig(m)
    k = int(np.argmax(vals.real))
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    n = m.shape[0]
    ci = (vals[k].real - n) / (n - 1) if n > 2 else 0.0
    cr = ci / RI[n] if RI.get(n, 0) > 0 else 0.0
    return w, cr


def aggregate(respondents, criteria):
    """Trung bình nhân từng phán đoán của mọi người trả lời (AIJ) -> một ma trận."""
    mats = [np.log(pairwise_matrix(j, criteria)) for j in respondents.values()]
    return np.exp(np.mean(mats, axis=0))


class ContextSelector:
    def __init__(self, config=CONFIG):
        with open(config, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        self.criteria = cfg['criteria']
        self.benefit = cfg['benefit']
        self.candidates = cfg['candidates']
        self.d_safe = float(cfg['d_safe_m'])
        self.norm = cfg.get('normalization', 'minmax')
        self.anchor_w, self.anchor_cr = {}, {}
        for name, a in cfg['anchors'].items():
            w, cr = ahp_weights(aggregate(a['respondents'], self.criteria))
            key = name.split('_')[0]                      # S0, S1, S2, S3
            self.anchor_w[key], self.anchor_cr[key] = w, cr

    def weights(self, u=0.0, f=0.0, rho=0.0):
        """Trọng số động w(c) theo thứ tự self.criteria."""
        alpha = {'S0': min(1 - u, 1 - f, 1 - rho), 'S1': u, 'S2': f, 'S3': rho}
        tot = sum(alpha.values())
        if tot <= 0:
            return self.anchor_w['S0']
        return sum(alpha[k] * self.anchor_w[k] for k in alpha) / tot

    def select(self, rows, u=0.0, f=0.0, rho=0.0, weights=None):
        """rows: {planner: {'L','d_min','d_mean','n_turn'}}. Trả về dict: chosen, why, weights, scores."""
        w = self.weights(u, f, rho) if weights is None else np.asarray(weights, float)
        names = [n for n in self.candidates if n in rows]
        safe = [n for n in names if rows[n]['d_min'] >= self.d_safe]
        if not safe:
            best = max(names, key=lambda n: rows[n]['d_min'])
            return {'chosen': best, 'why': 'khong_duong_an_toan', 'weights': w, 'scores': {}}
        if len(safe) == 1:
            return {'chosen': safe[0], 'why': 'chi_1_an_toan', 'weights': w, 'scores': {safe[0]: 1.0}}
        vals = [[rows[n][c] for c in self.criteria] for n in safe]
        score = topsis(vals, w, self.benefit, self.norm)
        return {'chosen': safe[int(np.argmax(score))], 'why': 'topsis', 'weights': w,
                'scores': dict(zip(safe, np.round(score, 4)))}


def main():
    s = ContextSelector()
    print('Trọng số AHP các tình huống neo (thứ tự: ' + ', '.join(s.criteria) + ')')
    for k in sorted(s.anchor_w):
        print(f'  {k}: ' + ', '.join(f'{c} {v:.3f}' for c, v in zip(s.criteria, s.anchor_w[k])) +
              f'   CR = {s.anchor_cr[k]:.3f}' + ('  (KHÔNG ĐẠT, > 0.10)' if s.anchor_cr[k] > 0.10 else ''))


if __name__ == '__main__':
    main()
