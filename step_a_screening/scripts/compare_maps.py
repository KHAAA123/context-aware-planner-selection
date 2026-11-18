#!/usr/bin/env python3
"""So sánh kết quả Bước A giữa các bản đồ: tỷ lệ tìm được đường, đường an toàn, trung vị chỉ số, mặt Pareto.

    python3 scripts/compare_maps.py --maps "Bản đồ 1=results" "Bản đồ 2=../map2_clinic/results_stepA" \
        "Bản đồ 3=../map3_hospital/results_stepA" --out ../so_sanh_buoc_A.md
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import d_safe, params, rel  # noqa: E402
from pareto import to_markdown  # noqa: E402
from step_a_stats import md  # noqa: E402

PLANNERS = ['AStar', 'ThetaStar', 'ThetaStarSafe', 'Smac2D', 'Hybrid', 'Lattice', 'FM2', 'Voronoi']


def front(md_text, pattern):
    m = re.search(pattern, md_text)
    return m.group(1).strip() if m else '?'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', nargs='+', required=True, help='"tên=thư mục kết quả" (tính từ step_a_screening/)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ds = d_safe(params())
    lines = ['# So sánh Bước A giữa các bản đồ', '']
    summary = []
    for spec in args.maps:
        name, d = spec.split('=', 1)
        res = rel(d)
        m = pd.read_csv(res / 'metrics.csv')
        m = m[m.config == 'H']
        common = m[m.found == 1].groupby('pair_id').planner.nunique()
        n_pl = m.planner.nunique()
        ok_pairs = set(common[common == n_pl].index)
        g = m[m.planner.isin(PLANNERS)].groupby('planner')
        found = g.found.mean()
        safe = m[(m.found == 1) & m.planner.isin(PLANNERS)].groupby('planner').d_min.apply(lambda s: (s >= ds - 1e-9).mean())
        med = m[m.pair_id.isin(ok_pairs) & m.planner.isin(PLANNERS)].groupby('planner')[['L', 'd_mean', 'n_turn', 'd_min']].median()
        t = m[m.planner.isin(PLANNERS)].groupby('planner').t_server_ms.median()
        pareto = (res / 'pareto_summary.md').read_text(encoding='utf-8')
        stats = (res / 'step_a_stats.md').read_text(encoding='utf-8')
        rule = front(pareto, r'\*\*Bộ ứng viên đề xuất:\*\* (.*)')
        nd = [ln.split('|')[1].strip() for ln in pareto.splitlines()
              if re.match(r'\| \w+ \| \d+ \|$', ln.strip()) and ln.split('|')[2].strip() != '0']
        paired = front(stats, r'Không bị trội: \*\*(.*?)\*\*')
        champs = re.findall(r'\| (L|d_mean|n_turn) \| (\w+) \(', stats)
        summary.append({'bản đồ': name, 'cặp chung': len(ok_pairs), 'luật trung vị (không bị trội)': ', '.join(nd),
                        'bộ đề xuất': rule, 'mặt Pareto ghép cặp': paired,
                        'vô địch': ', '.join(f'{k}={v}' for k, v in champs)})
        tab = pd.DataFrame({'tìm được': found.round(3), f'an toàn (d_min≥{ds:.2f})': safe.round(3),
                            'L': med.L.round(2), 'd_mean': med.d_mean.round(3), 'n_turn': med.n_turn,
                            'd_min': med.d_min.round(3), 't_ms': t.round(1)}).reindex(PLANNERS)
        lines += [f'## {name} (`{d}`)', '', to_markdown(tab), '']
    lines = lines[:2] + ['## Tóm tắt', '', md(pd.DataFrame(summary)), ''] + lines[2:]
    text = '\n'.join(lines)
    print(text)
    if args.out:
        rel(args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
