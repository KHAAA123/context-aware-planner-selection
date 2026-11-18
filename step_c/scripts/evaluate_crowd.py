#!/usr/bin/env python3
"""Bước C (step_c/PREREG_buoc_C.md): bộ chọn khi có người đi bộ (HuNavSim) — bản đồ 1 và 3, cặp phát triển 0–49.

S3 "đông người" được chấm bằng NGƯỜI THẬT: thời gian có người trong vùng cá nhân của robot (hum_t_personal_s, nhỏ hơn tốt
hơn; outcomes.py) thay cho khoảng hở tĩnh; S0 (điểm tổng hợp) dùng thước đo S3 mới; S1, S2 như cũ; luật phạt thất bại như cũ.
C1 (chính): Δ = TB 2 bản đồ của [khoảng cách(H1) − khoảng cách(bảng tra)] < 0; bootstrap ghép cặp phân tầng theo bản đồ,
10 000 mẫu, seed 2030; ủng hộ nếu cận trên 97,5% < 0. Còn lại: mô tả kèm khoảng 95%.
    python3 step_c/scripts/evaluate_crowd.py --out step_c/bao_cao_buoc_C.md [--set crowd]
"""
import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'step_b' / 'scripts'))
import evaluate_contexts as ec  # noqa: E402
from offline_data import ALL, CTX, MAPS, P, MapData  # noqa: E402

N_BOOT, SEED = 10000, 2030
STRATS = ['H1', 'bảng tra', 'luôn FM2', 'cố định']
S3 = 'S3 đông người'
HUMAN = ('hum_t_personal_s', False)


@contextmanager
def s3_metric(metric):
    old = ec.OUTCOME[S3]
    ec.OUTCOME[S3] = metric
    try:
        yield
    finally:
        ec.OUTCOME[S3] = old


def ci(x):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return x[0], lo, hi


def fmt(x):
    e, lo, hi = ci(x)
    return f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--set', default='crowd', help="tập kết quả trong offline_data.MAPS (mặc định 'crowd')")
    ap.add_argument('--maps', type=int, nargs='+', default=[1, 3])
    args = ap.parse_args()
    maps = args.maps
    with s3_metric(HUMAN):
        hum = {m: MapData(m, (args.set,)) for m in maps}
    stat = {m: MapData(m, (args.set,)) for m in maps}            # cùng lượt, S3 = khoảng hở tĩnh (như Bước B)
    ch = {m: hum[m].anchor_choices() for m in maps}             # lựa chọn không phụ thuộc thước đo (trừ oracle)
    chs = {m: stat[m].anchor_choices() for m in maps}
    rng = np.random.default_rng(SEED)
    G = np.zeros((N_BOOT + 1, len(maps), len(STRATS)))          # khoảng cách, S3 người
    Gs = np.zeros_like(G)                                       # khoảng cách, S3 tĩnh
    H = np.zeros((N_BOOT + 1, len(maps), 4))                    # S3: hum_t_personal của H1 − FM2 / Voronoi / ThetaStar / A*
    for b in range(N_BOOT + 1):
        for i, m in enumerate(maps):
            n = len(hum[m])
            idx = np.arange(n) if b == 0 else rng.integers(n, size=n)
            g, gs = hum[m].gaps(ch[m], idx), stat[m].gaps(chs[m], idx)
            G[b, i] = [g[k] for k in STRATS]
            Gs[b, i] = [gs[k] for k in STRATS]
            v = hum[m].V[S3][idx]
            h1 = v[np.arange(len(idx)), ch[m]['H1'][S3][idx]]
            H[b, i] = [h1.mean() - v[:, ALL.index(p)].mean() for p in ('FM2', 'Voronoi', 'ThetaStar', 'AStar')]
    c1 = (G[:, :, 0] - G[:, :, 1]).mean(1)
    e, lo, hi = ci(c1)
    lines = ['# Bước C: bộ chọn khi có người đi bộ (PREREG_buoc_C.md)', '',
             f'Bootstrap ghép cặp phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}. S3 chấm bằng thời gian có người trong '
             'vùng cá nhân (< 1,2 m bề mặt–bề mặt).', '']
    for m in maps:
        lines.append(f'- Bản đồ {m}: {len(hum[m])} cặp đủ 4 planner')
    lines += ['', '| giả thuyết | ước lượng | khoảng 95% | cận trên 97,5% | kết luận |', '|---|---|---|---|---|',
              f'| C1: H1 − bảng tra (S3 = người; TB {len(maps)} bản đồ) | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {hi:+.3f} | '
              f'{"**ủng hộ**" if hi < 0 else "không ủng hộ"} |', '',
              '## Khoảng cách tới oracle theo bản đồ (mô tả)', '',
              '| chiến lược | ' + ' | '.join(f'bản đồ {m}: S3 người' for m in maps) + ' | ' +
              ' | '.join(f'bản đồ {m}: S3 tĩnh' for m in maps) + ' |', '|---|' + '---|' * (2 * len(maps))]
    for k, s in enumerate(STRATS):
        lines.append(f'| {s} | ' + ' | '.join(f'{G[0, i, k]:.3f}' for i in range(len(maps))) + ' | ' +
                     ' | '.join(f'{Gs[0, i, k]:.3f}' for i in range(len(maps))) + ' |')
    lines += ['', f'- H1 − luôn FM2 (S3 người, TB): {fmt((G[:, :, 0] - G[:, :, 2]).mean(1))}',
              f'- H1 − bảng tra (S3 tĩnh, TB): {fmt((Gs[:, :, 0] - Gs[:, :, 1]).mean(1))}', '',
              '## S3: thời gian có người trong vùng cá nhân của planner H1 chọn ở bối cảnh đông người (s/chuyến, đã phạt thất bại)', '',
              '| so với | ' + ' | '.join(f'bản đồ {m}' for m in maps) + ' | TB |', '|---|' + '---|' * (len(maps) + 1)]
    for j, p in enumerate(('luôn FM2', 'luôn Voronoi (bảng tra)', 'luôn ThetaStar', 'luôn A*')):
        lines.append(f'| H1 − {p} | ' + ' | '.join(fmt(H[:, i, j]) for i in range(len(maps))) +
                     f' | {fmt(H[:, :, j].mean(1))} |')
    lines += ['', '## Theo planner (mô tả)', '',
              '| bản đồ | planner | tới đích | thời gian TV (s) | vạch lại (% lượt) | người trong vùng cá nhân TB (s) | '
              'khoảng cách tới người nhỏ nhất TV (m) | chạm người (%) | số người gặp (≤ 3,6 m) TB | tới đích khi KHÔNG có người (Bước B) |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for m in maps:
        res = P / MAPS[m][0][args.set]
        o = pd.read_csv(res / 'outcomes.csv')
        r = pd.read_csv(res / 'runs.csv')
        o = o.merge(r[['pair_id', 'planner', 'status_note']], on=['pair_id', 'planner'], how='left')
        o['replan'] = o.status_note.fillna('').str.contains('replan')
        st = pd.read_csv(P / MAPS[m][0]['dev'] / 'outcomes.csv')
        st = st[st.pair_id.isin(o.pair_id.unique())]
        for pl in ALL:
            q = o[o.planner == pl]
            lines.append(f'| {m} | {pl} | {q.success.mean():.0%} | {q.time_s.median():.1f} | {q.replan.mean():.0%} | '
                         f'{q.hum_t_personal_s.mean():.1f} | {q.hum_dmin_m.median():.2f} | {q.hum_collision.mean():.0%} | '
                         f'{q.hum_n_social.mean():.1f} | {st[st.planner == pl].success.mean():.0%} |')
    lines += ['', '## Khoảng hở tĩnh có dự báo được mức gần người không? (tương quan Spearman trong cặp, TB các cặp)', '']
    for m in maps:
        o = pd.read_csv(P / MAPS[m][0][args.set] / 'outcomes.csv')
        rs = {}
        for col in ('d_mean', 'exec_clr_mean_m', 'L'):
            vals = [g[col].rank().corr(g['hum_t_personal_s'].rank()) for _, g in o.groupby('pair_id')
                    if g['hum_t_personal_s'].nunique() > 1 and g[col].nunique() > 1]
            rs[col] = (np.nanmean(vals), len(vals))
        lines.append(f'- Bản đồ {m}: ' + '; '.join(f'{c}: ρ = {v:+.2f} ({k} cặp)' for c, (v, k) in rs.items()))
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
