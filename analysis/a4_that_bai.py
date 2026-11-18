"""A4 theo KE_HOACH_A1_A4.md: robot hỏng ở đâu (mọi lượt RPP không tới đích của dev, hold, new; 4 planner; 3 bản đồ).

Mỗi lượt hỏng: trạng thái, vị trí cuối thật (Gazebo), quãng tiến dọc đường vạch, khoảng hở bản đồ tại vị trí cuối, khoảng
cách tới điểm hẹp nhất của đường vạch và tới đích. Phân loại theo thứ tự định trước: (e) không có đường; (a) gần đích ≤ 1,0 m;
(b) ≤ 1,0 m từ điểm d_min của đường; (c) khoảng hở bản đồ tại vị trí cuối < 0,45 m; (d) khác.
Mức "ngẫu nhiên" để so: nếu hỏng ở vị trí ngẫu nhiên dọc đường, xác suất rơi vào (b) = tỷ lệ điểm đường cách điểm d_min
≤ 1,0 m; vào (c) = tỷ lệ điểm đường có khoảng hở < 0,45 m (TB qua các lượt hỏng).
    docker exec -w /home/kha/hospital_delivery_robot hospital_nav python3 analysis/a4_that_bai.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'step_b' / 'scripts'))
sys.path.insert(0, str(ROOT / 'step_a_screening' / 'scripts'))
from common import GridMap, params  # noqa: E402
from outcomes import resample  # noqa: E402
from phan_tich_lib import ALL, SETS  # noqa: E402

MAPY = {1: 'step_a_screening/maps/hospital.yaml', 2: 'map2_clinic/maps/clinic.yaml', 3: 'map3_hospital/maps/hospital3.yaml'}
R_NEAR, CLR_NARROW = 1.0, 0.45
step = params()['metrics']['resample_step_m']
rows = []
for m, sets in SETS.items():
    gm = GridMap(ROOT / MAPY[m])
    for tag in ('dev', 'hold', 'new'):
        res = ROOT / sets[tag]
        runs = pd.read_csv(res / 'runs.csv').set_index(['pair_id', 'planner'])
        oc = pd.read_csv(res / 'outcomes.csv')
        for r in oc[(oc.success != 1) & oc.planner.isin(ALL)].itertuples():
            rr = runs.loc[(r.pair_id, r.planner)]
            row = {'map': m, 'set': tag, 'pair': r.pair_id, 'planner': r.planner, 'status': rr.status,
                   'path_dmin': r.d_min, 'L': r.L}
            lf = str(rr.log_file).strip()
            if rr.status == 'no_plan' or not lf or lf == 'nan':
                rows.append({**row, 'cat': 'e không có đường'})
                continue
            z = np.load(ROOT / lf)
            pts, length = resample(z['path'], step)
            clr = gm.clearance(pts[:, 0], pts[:, 1])
            pmin = pts[int(clr.argmin())]
            fin = z['gt'][-1, 1:3] if len(z['gt']) else pts[0]
            j = int(np.argmin(np.hypot(*(pts - fin).T)))
            d_goal = float(np.hypot(*(fin - z['goal'])))
            d_bot = float(np.hypot(*(fin - pmin)))
            c_fin = float(gm.clearance(fin[0], fin[1])[0])
            near_bot = np.hypot(*(pts - pmin).T) <= R_NEAR
            cat = ('a gần đích' if d_goal <= R_NEAR else 'b điểm hẹp nhất của đường' if d_bot <= R_NEAR
                   else 'c chỗ hẹp khác' if c_fin < CLR_NARROW else 'd khác')
            rows.append({**row, 'cat': cat, 'progress': j / max(len(pts) - 1, 1), 'd_goal': d_goal, 'd_bottleneck': d_bot,
                         'clr_final': c_fin, 'chance_b': float(near_bot.mean()),
                         'chance_c': float(((clr < CLR_NARROW) & ~near_bot).mean()), 'off_path': float(np.hypot(*(pts[j] - fin)))})
df = pd.DataFrame(rows)
df.to_csv(HERE / 'a4_that_bai.csv', index=False)

CATS = ['a gần đích', 'b điểm hẹp nhất của đường', 'c chỗ hẹp khác', 'd khác', 'e không có đường']
L = ['# A4: robot hỏng ở đâu (08/11/2026; dữ liệu đã thấy, mô tả)', '',
     f'Mọi lượt RPP không tới đích của tập phát triển, độc lập và cặp mới seed 2028 (4 planner). Kế hoạch `KE_HOACH_A1_A4.md`. '
     f'Phân loại theo thứ tự: (e) không có đường; (a) vị trí cuối ≤ {R_NEAR} m từ đích; (b) ≤ {R_NEAR} m từ điểm hẹp nhất '
     f'(d_min) của đường vạch; (c) khoảng hở bản đồ tại vị trí cuối < {CLR_NARROW} m; (d) khác. "Ngẫu nhiên" = tỷ lệ kỳ vọng '
     'nếu robot hỏng ở một điểm ngẫu nhiên dọc đường vạch. Bảng từng lượt: `a4_that_bai.csv`.', '',
     '| bản đồ | planner | số lượt hỏng / số lượt | (a) | (b) [ngẫu nhiên] | (c) [ngẫu nhiên] | (d) | (e) | tiến độ trung vị | '
     'khoảng hở tại chỗ hỏng, trung vị (m) | d_min đường, trung vị (m) |', '|---|---|---|---|---|---|---|---|---|---|---|']
tot = {}
for m in SETS:
    n_runs = sum(len(pd.read_csv(ROOT / SETS[m][t] / 'outcomes.csv').query('planner in @ALL')) // 4 for t in ('dev', 'hold', 'new'))
    for pl in ALL + ['tất cả']:
        g = df[(df['map'] == m) & ((df.planner == pl) if pl != 'tất cả' else True)]
        if not len(g):
            continue
        nr = n_runs * (4 if pl == 'tất cả' else 1)
        pc = {c: 100 * (g.cat == c).mean() for c in CATS}
        h = g[g.cat != 'e không có đường']
        L.append(f'| {m} | {pl} | {len(g)} / {nr} | {pc[CATS[0]]:.0f}% | {pc[CATS[1]]:.0f}% [{100 * h.chance_b.mean():.0f}%] | '
                 f'{pc[CATS[2]]:.0f}% [{100 * h.chance_c.mean():.0f}%] | {pc[CATS[3]]:.0f}% | {pc[CATS[4]]:.0f}% | '
                 f'{h.progress.median():.2f} | {h.clr_final.median():.2f} | {g.path_dmin.median():.2f} |')
L += ['', '## Trạng thái của lượt hỏng', '', '| bản đồ | ' + ' | '.join(sorted(df.status.unique())) + ' |',
      '|---' * (1 + df.status.nunique()) + '|']
for m in SETS:
    g = df[df['map'] == m]
    L.append(f'| {m} | ' + ' | '.join(str((g.status == s).sum()) for s in sorted(df.status.unique())) + ' |')
L += ['', '## Loại × trạng thái (tất cả bản đồ; "succeeded" = bộ điều khiển báo xong nhưng vị trí thật cách đích > 0,5 m)', '',
      '| loại | ' + ' | '.join(sorted(df.status.unique())) + ' |', '|---' * (1 + df.status.nunique()) + '|']
for c in CATS:
    L.append(f'| {c} | ' + ' | '.join(str(((df.cat == c) & (df.status == s)).sum()) for s in sorted(df.status.unique())) + ' |')
h = df[df.cat != 'e không có đường']
L += ['', f'Toàn bộ: {len(df)} lượt hỏng; (a)+(b)+(c) = {100 * h.cat.isin(CATS[:3]).mean():.0f}% lượt có quỹ đạo; '
      f'(b) {100 * (h.cat == CATS[1]).mean():.0f}% so với ngẫu nhiên {100 * h.chance_b.mean():.0f}%; '
      f'(c) {100 * (h.cat == CATS[2]).mean():.0f}% so với ngẫu nhiên {100 * h.chance_c.mean():.0f}%; '
      f'robot lệch khỏi đường vạch tại chỗ hỏng: trung vị {h.off_path.median():.2f} m.']
text = '\n'.join(L) + '\n'
(HERE / 'KET_QUA_A4.md').write_text(text, encoding='utf-8')
print(text)
