#!/usr/bin/env python3
"""Việc 10: sàng lọc Pareto và đề xuất 3 planner (3 đỉnh tam giác).

Với mỗi cấu hình:
  - Trung vị L, d_min, n_turn trên các cặp mà MỌI ứng viên đều tìm được đường (so sánh công bằng).
  - Tỷ lệ tìm được đường trên toàn bộ cặp; là tiêu chí thứ 4.
  - Kiểm tra độ khác biệt (quy tắc dự phòng): tỷ lệ cặp mà mọi planner cho L và d_min lệch <= 1 ô.
  - Thời gian là ĐIỀU KIỆN: loại nếu t_laptop * k > jetson_margin * jetson_threshold_ms
    (bỏ qua khi chưa có k, và không áp dụng cho bản Python).
  - Trội có ngưỡng: a trội b nếu a không kém b quá pareto.eps ở mọi tiêu chí và hơn b quá eps ở ít nhất
    một tiêu chí (lệch trong eps coi là bằng nhau, tránh "thắng" nhờ 1 mm).
  - Hai planner không bị trội mà lệch nhau trong eps ở MỌI tiêu chí là tương đương: chỉ giữ planner đứng trước
    trong danh sách planners (cấu hình mặc định trước biến thể), planner kia ghi ở cột equivalent_to.
  - Loại planner bị trội. Giữ planner không bị trội ở >= 1 cấu hình; nếu còn > 3, giữ 3 planner
    không bị trội ở nhiều cấu hình nhất.

    python3 scripts/pareto.py [--scenarios ...] [--results results] [--clearance d_min|d_mean]
--clearance chọn tiêu chí an toàn trong Pareto (mặc định pareto.clearance = d_mean). Kiểm tra độ khác biệt luôn dùng L và d_min
như quy tắc đã đặt trước. Với d_min, file kết quả có hậu tố _d_min (phân tích độ nhạy).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import params, rel, scenarios  # noqa: E402



def base_criteria(clear):
    """(tên cột, True nếu càng lớn càng tốt)."""
    return [('L', False), (clear, True), ('n_turn', False)]


def to_markdown(table):
    cols = ['planner'] + list(table.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for name, row in table.iterrows():
        cells = [str(name)] + ['' if pd.isna(v) else (f'{v:.3f}' if isinstance(v, float) else str(v)) for v in row]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def dominates(a, b, crit, eps):
    """a trội b: không kém quá eps ở mọi tiêu chí, hơn quá eps ở ít nhất một tiêu chí."""
    gain = {c: (a[c] - b[c]) if hi else (b[c] - a[c]) for c, hi in crit}
    return all(g >= -eps.get(c, 0.0) for c, g in gain.items()) and any(g > eps.get(c, 0.0) for c, g in gain.items())


def equivalent(a, b, crit, eps):
    return all(abs(a[c] - b[c]) <= eps.get(c, 0.0) for c, _ in crit)


def pareto_front(table, crit, eps):
    names = list(table.index)
    return [n for n in names
            if not any(dominates(table.loc[m], table.loc[n], crit, eps) for m in names if m != n)]


def summarize(df, config, cands, group, prm, clear):
    sub = df[(df.config == config) & df.planner.isin(cands)]
    found = sub.groupby('planner')['found'].mean().rename('found_rate')
    ok = sub[sub.found == 1]
    common = set.intersection(*[set(ok[ok.planner == p].pair_id) for p in cands if p in set(ok.planner)]) \
        if len(ok) else set()
    med = ok[ok.pair_id.isin(common)].groupby('planner')[['L', 'd_min', 'd_mean', 'n_turn', 'K']].median()
    t = sub.assign(t=sub.t_server_ms.fillna(sub.t_client_ms)).groupby('planner')['t'].median().rename('t_ms')
    impl = sub.groupby('planner')['impl'].first()
    table = pd.concat([med, found, t, impl], axis=1).reindex(cands)
    tm = prm['timing']
    k = tm.get('jetson_factor_k')
    limit = tm['jetson_margin'] * tm['jetson_threshold_ms']
    table['t_jetson_est_ms'] = table.t_ms * k if k else float('nan')
    table['time_ok'] = [True if (not k or imp != 'cpp') else bool(tj <= limit)
                        for imp, tj in zip(table.impl, table.t_jetson_est_ms)]
    crit = base_criteria(clear) + [('found_rate', True)]
    eligible = table[table.time_ok & table[['L', clear, 'n_turn']].notna().all(axis=1)]
    front = pareto_front(eligible, crit, prm['pareto']['eps']) if len(eligible) else []
    table['dominated_by'] = ['' if p in front or p not in eligible.index else
                             ', '.join(m for m in eligible.index
                                       if m != p and dominates(eligible.loc[m], eligible.loc[p], crit,
                                                               prm['pareto']['eps']))
                             for p in table.index]
    table['non_dominated'] = [p in front for p in table.index]
    kept = []
    table['equivalent_to'] = ''
    for p in front:                                   # front giữ thứ tự của cands
        twin = next((k for k in kept if equivalent(eligible.loc[k], eligible.loc[p], crit, prm['pareto']['eps'])), None)
        if twin:
            table.loc[p, 'equivalent_to'] = twin
        else:
            kept.append(p)
    table['kept'] = [p in kept for p in table.index]
    table['n_common_pairs'] = len(common)
    return table, crit, same_fraction(ok[ok.pair_id.isin(common)], prm)


def same_fraction(ok, prm):
    """Tỷ lệ cặp mà mọi planner cho đường gần như giống nhau (L và d_min lệch <= same_tol_cells ô)."""
    if ok.empty or ok.planner.nunique() < 2:
        return float('nan')
    tol = prm['pilot']['same_tol_cells'] * prm['map']['resolution_m']
    spread = ok.groupby('pair_id')[['L', 'd_min']].agg(lambda s: s.max() - s.min())
    return float(((spread.L <= tol) & (spread.d_min <= tol)).mean())


def plot(table, config, out_dir, clear, sfx):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = table.dropna(subset=['L', clear])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, row in t.iterrows():
        nd = row.non_dominated
        ax.scatter(row.L, row[clear], s=70 if nd else 40, marker='o' if nd else 'x', zorder=3,
                   color='tab:blue' if nd else 'tab:gray')
        ax.annotate(name, (row.L, row[clear]), textcoords='offset points', xytext=(6, 4), fontsize=9)
    front = t[t.non_dominated].sort_values('L')
    if len(front) > 1:
        ax.plot(front.L, front[clear], color='tab:blue', lw=1.2, zorder=2)
    ax.set_xlabel('Độ dài L, trung vị (m) - càng nhỏ càng tốt')
    ax.set_ylabel(f'{clear}, trung vị (m) - càng lớn càng tốt')
    ax.set_title(f'{config}: chiếu Pareto lên (L, {clear})')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out_dir / f'pareto_{config}{sfx}.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default='config/scenarios.yaml')
    ap.add_argument('--results', default='results')
    ap.add_argument('--clearance', choices=['d_min', 'd_mean'], default=None)
    args = ap.parse_args()
    prm, scen = params(), scenarios(args.scenarios)
    res = rel(args.results)
    clear = args.clearance or prm['pareto']['clearance']
    sfx = '' if clear == prm['pareto']['clearance'] else f'_{clear}'
    df = pd.read_csv(res / 'metrics.csv')
    cands = [p for p in prm['planners']['nav2'] + prm['planners']['offline'] if p in set(df.planner)]
    if not prm['timing'].get('jetson_factor_k'):
        print('CHÚ Ý: chưa có jetson_factor_k -> chưa áp dụng điều kiện thời gian.')
    (res / 'figures').mkdir(parents=True, exist_ok=True)
    wins = {p: 0 for p in cands}
    lines = [f'# Kết quả sàng lọc Pareto (Bước A), tiêu chí an toàn: {clear}', '']
    for config, cfg in scen['configs'].items():
        if config not in set(df.config):
            continue
        table, crit, same = summarize(df, config, cands, cfg['pairs'], prm, clear)
        table.to_csv(res / f'summary_{config}{sfx}.csv')
        for p in table.index[table.kept]:
            wins[p] += 1
        fig = plot(table, config, res / 'figures', clear, sfx)
        warn = ''
        if same == same and same >= prm['pilot']['same_fraction']:
            warn = (f' **Cảnh báo:** {same:.0%} cặp cho đường gần như giống nhau ở mọi planner '
                    f'(ngưỡng {prm["pilot"]["same_fraction"]:.0%}) -> áp dụng quy tắc dự phòng (bật H_clutter).')
        lines += [f'## {config}', '',
                  'Tiêu chí: ' + ', '.join(f'{c} ({"↑" if hi else "↓"})' for c, hi in crit) +
                  f'; số cặp chung: {int(table.n_common_pairs.iloc[0])}; '
                  f'cặp có đường giống nhau ở mọi planner: {same:.0%}; ngưỡng bằng nhau: '
                  + ', '.join(f'{c} ±{prm["pareto"]["eps"].get(c, 0)}' for c, _ in crit) + '.' + warn, '',
                  to_markdown(table), '', f'![{config}](figures/{fig.name})', '']
    ranked = sorted([p for p in cands if wins[p] > 0], key=lambda p: -wins[p])
    # chỉ rút về 3 khi số cấu hình phân định được; hoà (vd. một cấu hình) thì KHÔNG chọn theo thứ tự danh sách
    tie = len(ranked) > 3 and wins[ranked[2]] == wins[ranked[3]]
    chosen = [] if tie else ranked[:3]
    lines += ['## Kết luận', '',
              '| Planner | Số cấu hình không bị trội |', '|---|---|'] + \
             [f'| {p} | {wins[p]} |' for p in cands] + \
             ['', f'**Bộ ứng viên đề xuất:** {", ".join(chosen) if chosen else "(chưa có)"}', '']
    if tie:
        lines.append(f'Có {len(ranked)} planner không bị trội và hoà về số cấu hình: chưa rút về 3. '
                     'Xem mặt Pareto theo kiểm định ghép cặp trong step_a_stats.md.')
    elif len(ranked) > 3:
        lines.append(f'Có {len(ranked)} planner không bị trội; đã giữ 3 planner có số cấu hình cao nhất.')
    out = res / f'pareto_summary{sfx}.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines[-8:]))
    print('Chi tiết:', out)


if __name__ == '__main__':
    main()
