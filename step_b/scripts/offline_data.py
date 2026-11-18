#!/usr/bin/env python3
"""Nạp dữ liệu Bước B cho các phân tích ngoại tuyến (step_b/PREREG_ngoai_tuyen.md): giá trị theo bối cảnh của từng
planner (cùng luật phạt với evaluate_contexts.py), điểm chuẩn hoá trong cặp, đặc trưng đường vạch, lựa chọn của các
chiến lược và khoảng cách chuẩn hoá tới oracle.

Khoá cặp dạng 'dev:12' / 'hold:12' (bản đồ 1 có số cặp trùng nhau giữa tập phát triển và tập độc lập).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'step_a_screening' / 'scripts'))
from common import GridMap  # noqa: E402
from context_selector import ContextSelector  # noqa: E402
from evaluate_contexts import ALL, CONTEXTS, LOOKUP, OUTCOME, activations, context_scores, dominant  # noqa: E402

P = Path(__file__).resolve().parents[2]
MAPS = {1: ({'dev': 'step_b/results', 'hold': 'step_b/results_holdout', 'mppi': 'step_b/results_mppi',
             'h12': 'step_b/results_h12', 'crowd': 'step_c/results/map1', 'crowd_pilot': 'step_c/results_pilot/map1'},
            'step_a_screening/maps/hospital.yaml'),
        2: ({'dev': 'map2_clinic/results_stepB', 'hold': 'map2_clinic/results_holdout', 'mppi': 'map2_clinic/results_mppi',
             'h12': 'map2_clinic/results_h12'}, 'map2_clinic/maps/clinic.yaml'),
        3: ({'dev': 'map3_hospital/results_stepB', 'hold': 'map3_hospital/results_holdout',
             'mppi': 'map3_hospital/results_mppi', 'h12': 'map3_hospital/results_h12', 'long': 'map3_hospital/results_long',
             'crowd': 'step_c/results/map3', 'crowd_pilot': 'step_c/results_pilot/map3'},
            'map3_hospital/maps/hospital3.yaml')}   # 'mppi': G4; 'h12', 'long': G6 (PREREG_H1_2.md); 'crowd': Bước C
FEATS = ['L', 'd_min', 'd_mean', 'n_turn', 'K']
CTX = list(CONTEXTS)                                   # 4 bối cảnh neo, đúng thứ tự evaluate_contexts.py
GRID = [(u, f, r) for u in (0, 0.5, 1) for f in (0, 0.5, 1) for r in (0, 0.5, 1)]


def higher_better(ctx):
    return True if ctx == 'S0 bình thường' else OUTCOME[ctx][1]


class MapData:
    """Dữ liệu một bản đồ (một hoặc nhiều tập). V[ctx]: (n, 4) giá trị gốc đã phạt; R[ctx]: (n, 4) điểm chuẩn hoá trong
    cặp (1 = tốt nhất); F: (n, 3, đặc trưng) của 3 ứng viên; ok: (n, 4) tới đích hay không."""

    def __init__(self, m, sets=('dev', 'hold')):
        dirs, map_yaml = MAPS[m]
        sel, gm = ContextSelector(), GridMap(P / map_yaml)
        self.m, self.sel, self.cands = m, sel, sel.candidates
        keys, V, ok, feats = [], {c: [] for c in CTX}, [], []
        for tag in sets:
            res = P / dirs[tag]
            df = pd.read_csv(res / 'outcomes.csv')
            pr = pd.read_csv(res / 'pairs_H.csv').set_index('pair_id')
            pairs = sorted(set(df.pair_id))
            invalid = [p for p in pairs if min(gm.clearance(pr.loc[p, 'sx'], pr.loc[p, 'sy'])[0],
                                               gm.clearance(pr.loc[p, 'gx'], pr.loc[p, 'gy'])[0]) < sel.d_safe]
            full = [p for p in pairs if p not in invalid and set(ALL) <= set(df[df.pair_id == p].planner)]
            df = df[df.pair_id.isin(full)]
            sc, planned = context_scores(df), df.set_index(['pair_id', 'planner'])
            for p in full:
                keys.append(f'{tag}:{p}')
                for c in CTX:
                    V[c].append([sc.loc[(p, pl), c] for pl in ALL])
                ok.append([planned.loc[(p, pl), 'success'] for pl in ALL])
                feats.append([[planned.loc[(p, pl), f] for f in FEATS] for pl in self.cands])
        self.keys = keys
        self.V = {c: np.array(V[c], float) for c in CTX}
        self.ok = np.array(ok, float)
        self.F = np.array(feats, float)
        self.R = {}
        for c in CTX:
            v = self.V[c]
            span = v.max(1, keepdims=True) - v.min(1, keepdims=True)
            r = np.where(span > 0, (v - v.min(1, keepdims=True)) / np.where(span > 0, span, 1), 1.0)
            self.R[c] = r if higher_better(c) else 1 - r
        self.ci = [ALL.index(p) for p in self.cands]   # cột của 3 ứng viên trong V, R

    def __len__(self):
        return len(self.keys)

    def rows(self, i):
        return {p: {'L': self.F[i, j, 0], 'd_min': self.F[i, j, 1], 'd_mean': self.F[i, j, 2], 'n_turn': self.F[i, j, 3]}
                for j, p in enumerate(self.cands)}

    def choose_h1(self, sel=None, context=None):
        """Chỉ số (vào ALL) planner H1 chọn cho từng cặp ở bối cảnh context=(u, f, rho)."""
        sel = sel or self.sel
        return np.array([ALL.index(sel.select(self.rows(i), *context)['chosen']) for i in range(len(self))])

    def anchor_choices(self, sel=None):
        """Lựa chọn ở 4 bối cảnh neo của H1, bảng tra, luôn FM2, cố định, oracle: {chiến lược: {ctx: mảng chỉ số}}."""
        sel = sel or self.sel
        out = {'H1': {}, 'bảng tra': {}, 'luôn FM2': {}, 'cố định': {}, 'oracle': {}}
        fixed = self.choose_h1(sel, (0, 0, 0))
        for c, ctxv in CONTEXTS.items():
            out['H1'][c] = self.choose_h1(sel, ctxv)
            out['bảng tra'][c] = np.full(len(self), ALL.index(LOOKUP[dominant(*ctxv)]))
            out['luôn FM2'][c] = np.full(len(self), ALL.index('FM2'))
            out['cố định'][c] = fixed
            vc = self.V[c][:, self.ci]
            best = vc.argmax(1) if higher_better(c) else vc.argmin(1)
            out['oracle'][c] = np.array(self.ci)[best]
        return out

    def gaps(self, choices, idx=None):
        """Khoảng cách chuẩn hoá tới oracle, TB 4 bối cảnh, cho mỗi chiến lược trong choices (phải có 'oracle')."""
        idx = np.arange(len(self)) if idx is None else idx
        n = np.arange(len(idx))
        out = {k: 0.0 for k in choices}
        for c in CTX:
            v = self.V[c][idx]
            singles = v.mean(0)
            worst = singles.min() if higher_better(c) else singles.max()
            o = v[n, choices['oracle'][c][idx]].mean()
            den = abs(o - worst)
            for k, ch in choices.items():
                out[k] += abs(o - v[n, ch[c][idx]].mean()) / den if den > 0 else 0.0
        return {k: x / len(CTX) for k, x in out.items()}

    def mixed(self, choose, idx=None):
        """Điểm TB trên 27 bối cảnh trộn; choose(ctx3) -> mảng chỉ số planner (vào ALL) cho mọi cặp."""
        idx = np.arange(len(self)) if idx is None else idx
        n, tot = np.arange(len(idx)), []
        for ctx3 in GRID:
            a = activations(*ctx3)
            s = sum(a[k] * self.R[c][idx] for k, c in zip(['S0', 'S1', 'S2', 'S3'], CTX)) / sum(a.values())
            tot.append(s[n, choose(ctx3)[idx]].mean())
        return float(np.mean(tot))
