"""B2 (thiết kế): chọn s*(bản đồ, bối cảnh) cho CW-FM2 từ hình học đã lưu (b2_hinh_hoc_fm2_dev.csv), với CÙNG cơ chế của
H1.2: lọc d_min ≥ 0,33 m; nếu trong cặp có biến thể P̂(d_min) < 0,70 thì tiêu chí độ dài của mọi biến thể là L / P̂
(P̂ logistic một biến theo d_min, khớp trên tập phát triển của bản đồ, như h1_1.SuccessModel); TOPSIS min–max giữa các
biến thể, trọng số AHP neo; s* = điểm TB lớn nhất. In cả bản không cổng để so."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phan_tich_lib import D_SAFE, SETS, W, Logit, SetData, topsis_minmax  # noqa: E402

S_GRID = [0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
df = pd.read_csv(HERE / 'b2_hinh_hoc_fm2_dev.csv')
out = {}
for gate in (False, True):
    for m in SETS:
        model = Logit(SetData(SETS[m]['dev']).df)
        g = df[df['map'] == m]
        score = {k: {s: [] for s in S_GRID} for k in W}
        opened = []
        for pid, h in g.groupby('pair_id'):
            h = h.set_index('s').loc[S_GRID].copy()
            ok = (h.d_min >= D_SAFE) & h.L.notna()
            if gate:
                p = h.d_min.map(lambda d: model.p(d) if d == d else 0.05)
                op = bool((p < 0.70).any())
                opened.append(op)
                if op:
                    h['L'] = h.L / p
            for k in W:
                sc = pd.Series(0.0, index=S_GRID)
                if ok.sum() == 1:
                    sc[ok] = 1.0
                elif ok.sum() > 1:
                    sc[ok] = topsis_minmax(h.loc[ok, ['L', 'd_mean', 'n_turn']].to_numpy(), W[k], [False, True, False])
                for s in S_GRID:
                    score[k][s].append(sc[s])
        best = {k: max(S_GRID, key=lambda s: np.mean(score[k][s])) for k in W}
        out[(gate, m)] = best
        print(f'cổng={gate} bản đồ {m}: s* {best}' + (f' | cổng mở {np.mean(opened):.0%} cặp' if gate else ''))
        for k in W:
            print('    ', k, ' '.join(f'{s}:{np.mean(score[k][s]):.3f}' for s in S_GRID))
