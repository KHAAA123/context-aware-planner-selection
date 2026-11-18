#!/usr/bin/env python3
"""THĂM DÒ (KHÔNG định trước; viết 09/11 ~18:05 sau khi thấy hiện tượng ở thamdo_B1.md): điểm tổng hợp S0 chuẩn hoá min–max
theo 4 planner chuẩn của từng cặp (PREREG_B2: "không cắt") có thể cho biến thể FM2_s* giá trị rất lớn hoặc rất âm khi khoảng
của 4 planner chuẩn trong cặp rất hẹp. Kiểm xem kết luận B2 (B2-1, B2-2) và B6 (CW-1, CW-2) có đổi không khi chặn điểm chuẩn
hoá từng tiêu chí của biến thể trong [0, 1]. Dùng lại đúng hàm chuẩn bị/chọn/chấm của test_b2.py và test_b6.py (không sửa
hai tệp khoá), cùng seed, 10 000 mẫu, bootstrap phân tầng theo bản đồ như bản gốc. Planner chuẩn, oracle, mẫu số không đổi.
    python3 thamdo_chan_s0.py --out bao_cao_3_ban_do/thamdo_chan_S0.md     (cwd step_b/scripts, trong container)
"""
import argparse

import numpy as np

import test_b2 as B2
import test_b6 as B6
from evaluate_contexts import ALL, CONTEXTS, dominant
from h1_3 import DELTA, PlannerSuccessModel
from offline_data import MAPS, P
from test_h1_3 import N_BOOT, SEED, build, ci
from test_h1_3_phu_luc import MARGIN, dev_tables, filtered
from thamdo_b1 import S0, s0_comp


def sets_b2():
    """Sao đúng phần chuẩn bị của test_b2.main (REC = H1.3, tập h13)."""
    out = []
    for m in (1, 2, 3):
        d, ch, _ = build(m, 'h13')
        cols, V, dmin = B2.extended(m, 'h13', d, False)
        pm = PlannerSuccessModel(P / MAPS[m][0]['dev'], d.cands)
        n, base = len(d), cols.index('FM2')
        safe = d.sel.d_safe
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2')) for i in range(n)])
                      for c, v in CONTEXTS.items()}}
        cwf, cwp = {}, {}
        for c, v in CONTEXTS.items():
            j = cols.index(B2.pname(B2.S_STAR[m][c.split()[0]]))
            a, b = np.full(n, j), np.full(n, j)
            for i in range(n):
                if j != base and not dmin[i, j] >= safe and dmin[i, base] >= safe:
                    a[i] = b[i] = base
                elif v[0] > 0 and j != base and dmin[i, base] >= safe and \
                        pm.p('FM2', dmin[i, j]) < pm.p('FM2', dmin[i, base]) - DELTA:
                    b[i] = base
            cwf[c], cwp[c] = a, b
        sel['CW-FM2'], sel['CW-FM2+'] = cwf, cwp
        out.append((d, V, sel, [cols.index(p) for p in d.cands]))
    return out


def sets_b6():
    """Sao đúng phần chuẩn bị của test_b6.main."""
    tab, _ = dev_tables()
    out = []
    for m in (1, 2, 3):
        full = B6.prepare(m, False)
        d, ch, _ = build(m, 'b6')
        cols, V, dmin, _ = B6.extended(m, d, full)
        n, base, j = len(d), cols.index('FM2'), cols.index(B6.VAR[m])
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],
               'luôn biến thể FM2': {c: np.full(n, j) for c in CONTEXTS},
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2'))
                                   for i in range(n)]) for c, v in CONTEXTS.items()},
               'DL': {c: np.full(n, ALL.index(tab[m][c])) for c in CONTEXTS}}
        for p in ('AStar', 'ThetaStar', 'Voronoi'):
            sel[f'luôn {p}'] = ch[f'luôn {p}']
        cw = {}
        for c in CONTEXTS:
            if B6.S_TUNED[m][c.split()[0]] == 1.0:
                cw[c] = np.full(n, base)
            else:
                fb = (~(dmin[:, j] >= d.sel.d_safe)) & (dmin[:, base] >= d.sel.d_safe)
                cw[c] = np.where(fb, base, j)
        sel['CW-tuned'] = cw
        out.append((d, V, sel, [cols.index(p) for p in d.cands]))
    return out


def run(sets, strats, clip):
    """Bootstrap phân tầng theo bản đồ như test_b2/test_b6 (cùng seed, cùng thứ tự gọi rng)."""
    rng = np.random.default_rng(SEED)
    G = np.zeros((N_BOOT + 1, 3, len(strats)))
    Vs = []
    for d, V, sel, cc in sets:
        if clip:
            V = dict(V)
            V[S0] = s0_comp(V, True)
        Vs.append(V)
    for b in range(N_BOOT + 1):
        for i, (d, _, sel, cc) in enumerate(sets):
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = B2.sgaps(Vs[i], sel, cc, idx)
            G[b, i] = [g[s] for s in strats]
    return G


def section(name, sets, strats, tests, show):
    L = [f'## {name}', '']
    for i, (d, V, _, _) in enumerate(sets):
        assert np.allclose(s0_comp(V, False), V[S0], equal_nan=True)
        var = V[S0][:, 4:]
        L.append(f'- Bản đồ {i + 1}: {len(d)} cặp; cặp có điểm S0 của ít nhất một biến thể ngoài [0, 1]: '
                 f'{int(((var < 0) | (var > 1)).any(1).sum())}; nhỏ nhất {np.nanmin(var):+.3f}, lớn nhất {np.nanmax(var):+.3f}')
    k = {s: q for q, s in enumerate(strats)}
    L += ['', '| phân tích | bước | so sánh (TB 3 bản đồ) | ước lượng [95%] | đạt khi cận trên < | kết luận (thứ tự cố định) |',
          '|---|---|---|---|---|---|']
    G2 = {}
    for lab, clip in (('gốc (phải trùng bản kiểm định)', False), ('chặn r biến thể trong [0, 1]', True)):
        G = G2[clip] = run(sets, strats, clip)
        alive = True
        for code, a, b, thr in tests:
            e, lo, hi = ci((G[:, :, k[a]] - G[:, :, k[b]]).mean(1))
            ok = hi < thr
            v = ('**ủng hộ**' if ok else 'không ủng hộ') if alive else '(mô tả) ' + ('đạt' if ok else 'không đạt')
            L.append(f'| {lab} | {code} | {a} − {b} | {e:+.3f} [{lo:+.3f}; {hi:+.3f}] | {thr:+.2f} | {v} |')
            alive = alive and ok
    L += ['', '| chiến lược | gốc: bản đồ 1 / 2 / 3 / TB | chặn [0, 1]: bản đồ 1 / 2 / 3 / TB |', '|---|---|---|']
    for s in show:
        cells = [' / '.join(f'{G2[c][0, i, k[s]]:+.3f}' for i in range(3)) + f' / {G2[c][0, :, k[s]].mean():+.3f}'
                 for c in (False, True)]
        L.append(f'| {s} | {cells[0]} | {cells[1]} |')
    return L + ['']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    L = ['# THĂM DÒ (không định trước, 09/11 sau B1): chặn điểm S0 của biến thể FM2_s* trong [0, 1] — B2 và B6', '']
    L += section('B2 (seed 2030, lập một lần; REC = H1.3)', sets_b2(), B2.STRATS,
                 [('B2-1', 'H1.3', 'CW-FM2+', 0.0), ('B2-2', 'CW-FM2+', 'luôn FM2', 0.0)],
                 ['H1.3', 'CW-FM2+', 'CW-FM2', 'luôn FM2'])
    L += section('B6 (seed 2030, vạch lại 1 Hz) — họ CW', sets_b6(), B6.STRATS,
                 [('CW-1', 'H1.3', 'CW-tuned', MARGIN), ('CW-2', 'H1.3', 'CW-tuned', 0.0)],
                 ['H1.3', 'CW-tuned', 'luôn biến thể FM2', 'luôn FM2'])
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
