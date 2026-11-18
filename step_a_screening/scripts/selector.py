#!/usr/bin/env python3
"""Bộ chọn đường đa tiêu chí (dùng ở Bước B) và phân tích trước trên dữ liệu Bước A.

Với MỖI cặp đi–đến, bộ chọn nhận đường của các ứng viên (ThetaStar, FM2, Voronoi) và:
  1. Lọc an toàn cứng: bỏ đường có d_min < d_safe (0.33 m). Nếu không đường nào đạt, lấy đường có d_min lớn nhất.
  2. TOPSIS trên các đường còn lại, tiêu chí: L (càng ngắn càng tốt), d_mean (càng xa vật cản càng tốt),
     n_turn (càng ít rẽ càng tốt), trọng số w (sau này lấy từ khảo sát AHP nhân viên y tế).
Vì TOPSIS chuẩn hoá trong từng cặp, lựa chọn phụ thuộc vào ĐÁNH ĐỔI CỤ THỂ của cặp đó: ví dụ đường Voronoi chỉ
dài hơn chút mà xa vật cản hơn nhiều thì được chọn; nếu Voronoi phải đi vòng xa thì ThetaStar/FM2 thắng.

Phân tích trước (chưa có AHP): chạy bộ chọn trên đường Bước A với vài bộ trọng số giả định, xem tỷ lệ mỗi
ứng viên được chọn, theo nhóm cặp, và đặc điểm cặp nào quyết định lựa chọn.
    python3 scripts/selector.py [--results results] -> results/selector_preview.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import d_safe, params, rel  # noqa: E402

CANDIDATES = ['ThetaStar', 'FM2', 'Voronoi']
CRITERIA = [('L', False), ('d_mean', True), ('n_turn', False)]     # (cột, True nếu càng lớn càng tốt)
# trọng số GIẢ ĐỊNH cho phân tích trước; bản chính thức lấy từ AHP
WEIGHT_SETS = {
    'deu': {'L': 1 / 3, 'd_mean': 1 / 3, 'n_turn': 1 / 3},
    'uu_tien_an_toan': {'L': 0.2, 'd_mean': 0.5, 'n_turn': 0.3},
    'uu_tien_nhanh': {'L': 0.5, 'd_mean': 0.2, 'n_turn': 0.3},
    'uu_tien_em': {'L': 0.25, 'd_mean': 0.25, 'n_turn': 0.5},
}


def topsis(values, weights, benefit, norm='vector'):
    """values: ma trận (phương án x tiêu chí). Trả về hệ số gần lý tưởng C* trong [0, 1] cho từng phương án.

    norm='vector': chia cho chuẩn Euclid của cột (TOPSIS gốc); norm='minmax': đưa mỗi cột về [0, 1] trong phạm vi
    các phương án (1 = tốt nhất), nhất quán với trọng số kiểu swing (quan trọng của việc đi từ tệ nhất lên tốt nhất).
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if norm == 'minmax':
        lo, hi = v.min(axis=0), v.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        r = np.where(hi > lo, (v - lo) / span, 1.0)
        r = np.where(benefit, r, 1.0 - np.where(hi > lo, r, 0.0)) * w     # cột không phân biệt: mọi phương án = 1
        benefit = np.ones_like(np.asarray(benefit, dtype=bool))
    else:
        nrm = np.sqrt((v ** 2).sum(axis=0))
        nrm[nrm == 0] = 1.0                          # cột toàn 0 (vd. mọi đường đều 0 lần rẽ): không phân biệt
        r = v / nrm * w
    best = np.where(benefit, r.max(axis=0), r.min(axis=0))
    worst = np.where(benefit, r.min(axis=0), r.max(axis=0))
    d_best = np.sqrt(((r - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((r - worst) ** 2).sum(axis=1))
    den = d_best + d_worst
    return np.where(den > 0, d_worst / np.where(den > 0, den, 1.0), 1.0)


def select(rows, weights, ds):
    """rows: {planner: {'L','d_min','d_mean','n_turn'}} của MỘT cặp. Trả về (planner được chọn, điểm C*, lý do)."""
    names = list(rows)
    safe = [n for n in names if rows[n]['d_min'] >= ds]
    if not safe:
        return max(names, key=lambda n: rows[n]['d_min']), {}, 'khong_duong_an_toan'
    if len(safe) == 1:
        return safe[0], {safe[0]: 1.0}, 'chi_1_an_toan'
    vals = [[rows[n][c] for c, _ in CRITERIA] for n in safe]
    score = topsis(vals, [weights[c] for c, _ in CRITERIA], [b for _, b in CRITERIA])
    k = int(np.argmax(score))
    return safe[k], dict(zip(safe, score.round(4))), 'topsis'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    args = ap.parse_args()
    prm = params()
    ds = d_safe(prm)
    res = rel(args.results)
    m = pd.read_csv(res / 'metrics.csv')
    m = m[(m.found == 1) & m.planner.isin(CANDIDATES)]
    feats = pd.read_csv(res / 'pair_features.csv').set_index('pair_id')
    wide = m.pivot(index='pair_id', columns='planner', values=['L', 'd_min', 'd_mean', 'n_turn']).dropna()
    rows = []
    for wname, w in WEIGHT_SETS.items():
        for pid in wide.index:
            cand = {p: {c: wide[c][p][pid] for c in ['L', 'd_min', 'd_mean', 'n_turn']} for p in CANDIDATES}
            choice, score, why = select(cand, w, ds)
            rows.append({'weights': wname, 'pair_id': pid, 'choice': choice, 'why': why,
                         'L_vor_over_theta': cand['Voronoi']['L'] / cand['ThetaStar']['L'],
                         'L_fm2_over_theta': cand['FM2']['L'] / cand['ThetaStar']['L'],
                         'dmean_gain_vor': cand['Voronoi']['d_mean'] - cand['ThetaStar']['d_mean']})
    sel = pd.DataFrame(rows).join(feats, on='pair_id')
    sel.to_csv(res / 'selector_preview.csv', index=False)

    lines = ['# Thử bộ chọn trên đường Bước A (trọng số GIẢ ĐỊNH, chưa có AHP)', '',
             f'{wide.shape[0]} cặp có đủ đường của {", ".join(CANDIDATES)}. Lọc an toàn d_min >= {ds:.2f} m, rồi TOPSIS '
             f'trên L↓, d_mean↑, n_turn↓.', '',
             '## Tỷ lệ mỗi ứng viên được chọn', '', '| bộ trọng số (L, d_mean, n_turn) | ' + ' | '.join(CANDIDATES) +
             ' | số planner khác nhau được chọn |', '|---|' + '---|' * (len(CANDIDATES) + 1)]
    for wname, w in WEIGHT_SETS.items():
        s = sel[sel.weights == wname].choice.value_counts(normalize=True)
        lines.append(f'| {wname} ({w["L"]:.2f}, {w["d_mean"]:.2f}, {w["n_turn"]:.2f}) | ' +
                     ' | '.join(f'{s.get(c, 0):.0%}' for c in CANDIDATES) + f' | {int((s > 0).sum())} |')
    lines += ['', '## Theo nhóm cặp (trọng số đều)', '', '| nhóm | ' + ' | '.join(CANDIDATES) + ' |',
              '|---|' + '---|' * len(CANDIDATES)]
    eq = sel[sel.weights == 'deu']
    for col in [c for c in sel.columns if c.startswith('stratum_')]:
        for lab, g in eq.groupby(col):
            s = g.choice.value_counts(normalize=True)
            lines.append(f'| {col}={lab} ({len(g)} cặp) | ' + ' | '.join(f'{s.get(c, 0):.0%}' for c in CANDIDATES) + ' |')
    lines += ['', '## Đặc điểm cặp theo lựa chọn (trọng số đều, trung vị)', '',
              '| chọn | số cặp | L_Voronoi / L_ThetaStar | L_FM2 / L_ThetaStar | d_mean Voronoi − ThetaStar (m) | '
              'độ dài đoạn hẹp (m) | độ dài đường A* (m) |', '|---|---|---|---|---|---|---|']
    for c, g in eq.groupby('choice'):
        lines.append(f'| {c} | {len(g)} | {g.L_vor_over_theta.median():.3f} | {g.L_fm2_over_theta.median():.3f} | '
                     f'{g.dmean_gain_vor.median():.3f} | {g.narrow_len_m.median():.2f} | {g.ref_L_m.median():.1f} |')
    why = eq.why.value_counts().to_dict()
    lines += ['', f'Lý do quyết định (trọng số đều): {why}', '']
    out = res / 'selector_preview.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
