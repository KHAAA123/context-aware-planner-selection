#!/usr/bin/env python3
"""Việc 12: thống kê ghép cặp cho Bước A (bổ sung cho pareto.py) -> results/step_a_stats.md.

Trên các cặp mà MỌI ứng viên đều tìm được đường:
  - Friedman cho từng tiêu chí trên toàn bộ ứng viên.
  - Wilcoxon ghép cặp (hai phía) giữa các đỉnh đề xuất với nhau và với baseline A*, hiệu chỉnh Holm
    trong mỗi tiêu chí; kèm trung vị chênh lệch và tỷ lệ cặp tốt hơn / kém hơn quá eps.
  - Mặt Pareto theo kiểm định ghép cặp: a trội b nếu a tốt hơn có ý nghĩa ở >= 1 tiêu chí và không kém có
    ý nghĩa ở tiêu chí nào (Wilcoxon, Bonferroni trên mọi cặp ứng viên); bền hơn so sánh trung vị khi tiêu chí
    là số nguyên (n_turn) hoặc chênh lệch nhỏ.
  - Nhà vô địch từng tiêu chí và các planner không khác nó có ý nghĩa.
  - Pareto trong từng nhóm cặp (stratum_*) để xem bộ ba có ổn định theo loại cặp không.
  - L chia cho Geodesic (cận dưới độ dài).

    python3 scripts/step_a_stats.py [--scenarios ...] [--results results] [--vertices ThetaStar FM2 Voronoi]
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import params, rel, scenarios  # noqa: E402
from pareto import base_criteria, equivalent, pareto_front, to_markdown  # noqa: E402

BASELINE = 'AStar'


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


def paired_table(wide, pairs, crit, eps):
    rows = []
    for c, hi in crit:
        pv, block = [], []
        for a, b in pairs:
            d = wide[c][a] - wide[c][b]
            e = eps.get(c, 0.0)
            p = stats.wilcoxon(d, zero_method='zsplit').pvalue if np.any(d != 0) else 1.0
            better = (d > e) if hi else (d < -e)
            worse = (d < -e) if hi else (d > e)
            block.append({'tiêu chí': c, 'so sánh (a − b)': f'{a} − {b}',
                          'trung vị chênh': round(float(np.median(d)), 3),
                          'a tốt hơn': f'{better.mean():.0%}', 'a kém hơn': f'{worse.mean():.0%}'})
            pv.append(p)
        for row, p in zip(block, holm(np.array(pv))):
            row['p (Holm)'] = f'{p:.2g}'
            rows.append(row)
    return pd.DataFrame(rows)


def sig_dominates(wide, a, b, crit, alpha):
    better = worse = False
    for c, hi in crit:
        d = wide[c][a] - wide[c][b]
        if not np.any(d != 0) or stats.wilcoxon(d, zero_method='zsplit').pvalue >= alpha:
            continue
        good = (d.mean() > 0) if hi else (d.mean() < 0)
        better |= good
        worse |= not good
    return better and not worse


def md(df):
    lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    ap.add_argument('--config', default='H')
    ap.add_argument('--vertices', nargs=3, default=['ThetaStar', 'FM2', 'Voronoi'])
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    res = rel(args.results)
    eps = prm['pareto']['eps']
    crit = base_criteria(prm['pareto']['clearance'])
    crit_all = crit + [('d_min', True)]
    m = pd.read_csv(res / 'metrics.csv')
    m = m[m.config == args.config]
    cands = [p for p in prm['planners']['nav2'] + prm['planners']['offline'] if p in set(m.planner)]
    ok = m[m.found == 1]
    common = sorted(set.intersection(*[set(ok[ok.planner == p].pair_id) for p in cands]))
    sub = ok[ok.pair_id.isin(common)]
    wide = sub.pivot(index='pair_id', columns='planner', values=[c for c, _ in crit_all] + ['K'])
    v = args.vertices
    lines = [f'# Thống kê ghép cặp Bước A ({args.config})', '',
             f'{len(common)}/{m.pair_id.nunique()} cặp mà cả {len(cands)} ứng viên đều tìm được đường. '
             f'Đỉnh đề xuất: {", ".join(v)}; baseline: {BASELINE}. '
             f'"tốt hơn"/"kém": tỷ lệ cặp lệch quá eps ({", ".join(f"{c} ±{eps.get(c, 0)}" for c, _ in crit_all)}).', '']

    lines += ['## Friedman (toàn bộ ứng viên)', '', '| tiêu chí | χ² | p |', '|---|---|---|']
    for c, _ in crit_all:
        chi, p = stats.friedmanchisquare(*[wide[c][q].values for q in cands])
        lines.append(f'| {c} | {chi:.1f} | {p:.2g} |')

    pairs = list(itertools.combinations(v, 2)) + [(x, BASELINE) for x in v]
    lines += ['', '## Wilcoxon ghép cặp, hiệu chỉnh Holm trong từng tiêu chí', '',
              md(paired_table(wide, pairs, crit_all, eps)), '']

    alpha = 0.05 / (len(cands) * (len(cands) - 1) / 2)
    pareto_crit = [(c, hi) for c, hi in crit]
    sfront = [b for b in cands if not any(sig_dominates(wide, a, b, pareto_crit, alpha) for a in cands if a != b)]
    lines += ['## Mặt Pareto theo kiểm định ghép cặp', '',
              f'Tiêu chí: {", ".join(c for c, _ in pareto_crit)}; Wilcoxon, Bonferroni α = 0.05/{len(cands) * (len(cands) - 1) // 2}'
              f' = {alpha:.1g}. Không bị trội: **{", ".join(sfront)}**', '']
    for b in cands:
        if b not in sfront:
            by = [a for a in cands if a != b and sig_dominates(wide, a, b, pareto_crit, alpha)]
            lines.append(f'- {b} bị trội bởi: {", ".join(by)}')
    lines += ['', '| tiêu chí | vô địch (trung bình) | không khác vô địch có ý nghĩa |', '|---|---|---|']
    for c, hi in pareto_crit:
        means = wide[c][sfront].mean()
        champ = means.idxmax() if hi else means.idxmin()
        ties = [q for q in sfront if q != champ and (not np.any(wide[c][q] != wide[c][champ]) or
                stats.wilcoxon(wide[c][q] - wide[c][champ], zero_method='zsplit').pvalue >= alpha)]
        lines.append(f'| {c} | {champ} ({means[champ]:.3f}) | {", ".join(ties) or "-"} |')
    lines.append('')

    if 'Geodesic' in set(ok.planner):
        g = ok[ok.planner == 'Geodesic'].set_index('pair_id').L
        lines += ['## Độ dài so với Geodesic (cận dưới)', '', '| planner | trung vị L/L_geo | P90 |', '|---|---|---|']
        for q in cands:
            r = (wide['L'][q] / g.reindex(wide.index)).dropna()
            lines.append(f'| {q} | {r.median():.3f} | {r.quantile(0.9):.3f} |')
        lines.append('')

    feats = pd.read_csv(res / 'pair_features.csv')
    feats = feats[feats.config == args.config].set_index('pair_id')
    lines += ['## Pareto theo nhóm cặp', '']
    for col in [c for c in feats.columns if c.startswith('stratum_')]:
        for lab, ids in feats.groupby(col).groups.items():
            ids = [i for i in ids if i in set(common)]
            if len(ids) < 10:
                continue
            t = sub[sub.pair_id.isin(ids)].groupby('planner')[[c for c, _ in crit]].median().reindex(cands)
            t['found_rate'] = m[m.pair_id.isin(feats.index[feats[col] == lab])].groupby('planner').found.mean()
            front = pareto_front(t, crit + [('found_rate', True)], eps)
            kept = []
            for p in front:
                if not any(equivalent(t.loc[k], t.loc[p], crit + [('found_rate', True)], eps) for k in kept):
                    kept.append(p)
            lines.append(f'- **{col} = {lab}** ({len(ids)} cặp): không bị trội = {", ".join(kept)}')
        lines.append('')
    meds = sub.groupby('planner')[[c for c, _ in crit_all] + ['K']].median().reindex(cands)
    lines += ['## Trung vị trên các cặp chung', '', to_markdown(meds.round(3)), '']
    out = res / 'step_a_stats.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print(f'-> {out}')


if __name__ == '__main__':
    main()
