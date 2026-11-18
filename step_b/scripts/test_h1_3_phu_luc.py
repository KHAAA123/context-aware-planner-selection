#!/usr/bin/env python3
"""Phụ lục kế hoạch H1.3 (step_b/PREREG_H1_3_phu_luc.md): so H1.3 / H1.2 với các mốc mạnh hơn trên cặp seed 2030.

Mốc (định nghĩa như analysis/KE_HOACH_A1_A4.md, mục A2):
  FV  luôn FM2, riêng bối cảnh đông người trội -> Voronoi; planner có d_min < d_safe -> FM2 nếu FM2 qua lọc, không thì
      ứng viên d_min lớn nhất.
  LF  bảng tra của bài + cùng luật lọc.
  DL  bảng tra học từ dữ liệu: mỗi bản đồ, mỗi bối cảnh neo, ứng viên có giá trị đã phạt TB tốt nhất trên tập phát triển.
  DLg như DL, học trên tập phát triển gộp 3 bản đồ.
Họ P (thứ tự cố định, một phía α = 0,025): P1 H1.3 không kém FV (cận trên 97,5% của TB 3 bản đồ [H1.3 − FV] < +0,02);
P2 H1.3 không kém DL (cùng lề). Mô tả: các hiệu khác kèm khoảng 95%.
    python3 step_b/scripts/test_h1_3_phu_luc.py --out bao_cao_3_ban_do/kiem_dinh_H1_3_phu_luc.md [--sets dev|hold|h12]
"""
import argparse
import math

import numpy as np

from evaluate_contexts import ALL, CONTEXTS, LOOKUP, dominant
from offline_data import MAPS, P, MapData, higher_better
from test_h1_3 import N_BOOT, SEED, build, ci

MARGIN = 0.02
STRATS = ['H1.3', 'H1.2', 'H1', 'FV', 'LF', 'DL', 'DLg', 'bảng tra', 'luôn FM2']


def filtered(d, i, planner):
    dm = {p: (-1e9 if math.isnan(d.F[i, j, 1]) else d.F[i, j, 1]) for j, p in enumerate(d.cands)}
    if dm[planner] >= d.sel.d_safe:
        return planner
    if dm['FM2'] >= d.sel.d_safe:
        return 'FM2'
    return max(d.cands, key=lambda p: dm[p])


def dev_tables():
    """Bảng DL từng bản đồ và DLg gộp, học trên tập phát triển (3 ứng viên)."""
    tab, pooled = {}, {c: [] for c in CONTEXTS}
    for m in (1, 2, 3):
        d = MapData(m, ('dev',))
        cands, tab[m] = d.cands, {}
        for c in CONTEXTS:
            vc = d.V[c][:, d.ci]
            mu = vc.mean(0)
            tab[m][c] = cands[int(mu.argmax() if higher_better(c) else mu.argmin())]
            pooled[c].append(vc)
    g = {}
    for c in CONTEXTS:
        mu = np.vstack(pooled[c]).mean(0)
        g[c] = cands[int(mu.argmax() if higher_better(c) else mu.argmin())]
    return tab, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--sets', default='h13')
    args = ap.parse_args()
    tab, glob = dev_tables()
    sets = []
    for m in (1, 2, 3):
        d, ch, info = build(m, args.sets)
        assert d.cands == ['ThetaStar', 'FM2', 'Voronoi']
        n = len(d)
        ch['FV'] = {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2')) for i in range(n)])
                    for c, v in CONTEXTS.items()}
        ch['LF'] = {c: np.array([ALL.index(filtered(d, i, LOOKUP[dominant(*v)])) for i in range(n)])
                    for c, v in CONTEXTS.items()}
        ch['DL'] = {c: np.full(n, ALL.index(tab[m][c])) for c in CONTEXTS}
        ch['DLg'] = {c: np.full(n, ALL.index(glob[c])) for c in CONTEXTS}
        sets.append((d, ch, info))
    rng = np.random.default_rng(SEED)
    G = np.zeros((N_BOOT + 1, 3, len(STRATS)))
    for b in range(N_BOOT + 1):
        for i, (d, ch, _) in enumerate(sets):
            idx = np.arange(len(d)) if b == 0 else rng.integers(len(d), size=len(d))
            g = d.gaps(ch, idx)
            G[b, i] = [g[s] for s in STRATS]
    k = {s: j for j, s in enumerate(STRATS)}
    lines = [f'# Phụ lục kiểm định H1.3: so với các mốc mạnh (PREREG_H1_3_phu_luc.md), tập "{args.sets}"', '',
             f'Bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}; TB không trọng số 3 bản đồ; lề không kém '
             f'+{MARGIN}; thứ tự cố định P1 → P2.', '',
             'Bảng DL: ' + '; '.join(f'bản đồ {m}: ' + ', '.join(f'{c.split()[0]} {tab[m][c]}' for c in CONTEXTS) for m in tab),
             'Bảng DLg: ' + ', '.join(f'{c.split()[0]} {glob[c]}' for c in CONTEXTS), '',
             '| bước | so sánh | ước lượng | khoảng 95% | kết luận |', '|---|---|---|---|---|']
    alive = True
    for code, a, b in (('P1', 'H1.3', 'FV'), ('P2', 'H1.3', 'DL')):
        e, lo, hi = ci((G[:, :, k[a]] - G[:, :, k[b]]).mean(1))
        ok = hi < MARGIN
        verdict = ('**không kém**' if ok else 'chưa chứng minh không kém') if alive else '(mô tả) ' + ('đạt' if ok else 'không đạt')
        lines.append(f'| {code} | {a} − {b} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {verdict}; '
                     f'{"tốt hơn (cận trên < 0)" if hi < 0 else "không chứng minh tốt hơn"} |')
        alive = alive and ok
    lines += ['', '## Mô tả', '', '| so sánh (TB 3 bản đồ) | ước lượng [95%] |', '|---|---|']
    for a, b in (('H1.3', 'DLg'), ('H1.3', 'LF'), ('H1.2', 'FV'), ('H1.2', 'DL'), ('H1.2', 'DLg'), ('H1.2', 'LF'),
                 ('FV', 'luôn FM2'), ('DL', 'luôn FM2')):
        e, lo, hi = ci((G[:, :, k[a]] - G[:, :, k[b]]).mean(1))
        lines.append(f'| {a} − {b} | {e:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    lines += ['', '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 | TB |', '|---|---|---|---|---|']
    for s in STRATS:
        lines.append(f'| {s} | ' + ' | '.join(f'{G[0, i, k[s]]:.3f}' for i in range(3)) + f' | {G[0, :, k[s]].mean():.3f} |')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
