#!/usr/bin/env python3
"""THĂM DÒ (không định trước), viết 09/11/2026 SAU khi xem kết quả B6: các kiểm định B6 có đổi không khi bỏ các cặp có ít nhất
một lượt (trong 5 planner) chạy trùng lúc RTF < 0,95? Lý do: RTF B6 trước lần tạm dừng 08/11 xuống tới 0,79 (giờ đầu, lúc
dựng/chạy thử B1 song song), sau khi chạy tiếp ≥ 0,96.
Cửa sổ thời gian thực của mỗi lượt = (thời điểm ghi .npz của lượt trước cùng ngăn; thời điểm ghi .npz của lượt này]; lượt đầu
sau khi (khởi) động ngăn: [mtime − nav_time_s − 60 s; mtime]. RTF của lượt = nhỏ nhất các mẫu rtf_log (cổng của ngăn) trong
cửa sổ; nếu không có mẫu nào, lấy mẫu gần nhất trong ±120 s. Chiến lược và chấm điểm giống hệt test_b6.py.
    python3 thamdo_b6_rtf.py --out bao_cao_3_ban_do/thamdo_B6_rtf.md        (cwd step_b/scripts, trong container)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import test_b6 as T
from evaluate_contexts import ALL, CONTEXTS, dominant
from offline_data import P
from test_b2 import sgaps
from test_h1_3 import MARGIN_S, N_BOOT, SEED, build, ci
from test_h1_3_phu_luc import MARGIN, dev_tables, filtered

PORT = {(1, 'A'): 11360, (1, 'B'): 11361, (2, 'A'): 11362, (2, 'B'): 11363, (3, 'A'): 11364, (3, 'B'): 11365}
THR = 0.95


def run_rtf(m):
    rt = pd.read_csv(P / 'step_b/results_b6/rtf_log.csv')
    rt['t'] = pd.to_datetime(rt.time_utc).astype('int64') // 10 ** 9
    out = []
    for part in 'AB':
        d = P / T.B6_DIRS[m] / f'part{part}'
        r = pd.read_csv(d / 'runs.csv')
        r = r[r.log_file.notna()].copy()
        r['mt'] = [Path(f if Path(f).is_absolute() else P / f).stat().st_mtime for f in r.log_file]
        r = r.sort_values('mt').reset_index(drop=True)
        s = rt[rt.port == PORT[(m, part)]]
        for i, row in r.iterrows():
            prev = r.mt[i - 1] if i > 0 else None
            start = prev if (prev is not None and row.mt - prev < 900) else row.mt - float(row.nav_time_s or 0) - 60
            w = s[(s.t > start) & (s.t <= row.mt)]
            if len(w) == 0:
                near = s.iloc[(s.t - row.mt).abs().argsort()[:1]]
                w = near[(near.t - row.mt).abs() <= 120]
            out.append((int(row.pair_id), row.planner, w.rtf.min() if len(w) else np.nan))
    return pd.DataFrame(out, columns=['pair_id', 'planner', 'rtf_min'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    tab, _ = dev_tables()
    sets, lines = [], []
    for m in (1, 2, 3):
        full = T.prepare(m, False)
        d, ch, binfo = build(m, 'b6')
        cols, V, dmin, okm = T.extended(m, d, full)
        n, base, j = len(d), cols.index('FM2'), cols.index(T.VAR[m])
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],      # như test_b6.py
               'luôn biến thể FM2': {c: np.full(n, j) for c in CONTEXTS},
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2'))
                                   for i in range(n)]) for c, v in CONTEXTS.items()},
               'DL': {c: np.full(n, ALL.index(tab[m][c])) for c in CONTEXTS}}
        cw = {}
        for c in CONTEXTS:
            if T.S_TUNED[m][c.split()[0]] == 1.0:
                cw[c] = np.full(n, base)
            else:
                fb = (~(dmin[:, j] >= d.sel.d_safe)) & (dmin[:, base] >= d.sel.d_safe)
                cw[c] = np.where(fb, base, j)
        sel['CW-tuned'] = cw
        rr = run_rtf(m)
        pids = [int(k.split(':')[1]) for k in d.keys]
        low = rr[rr.rtf_min < THR].pair_id.unique()
        keep = np.array([i for i, p in enumerate(pids) if p not in set(low)])
        lines.append(f'- Bản đồ {m}: {len(rr)} lượt có đường; RTF lượt nhỏ nhất {rr.rtf_min.min():.2f}; lượt RTF < {THR}: '
                     f'{int((rr.rtf_min < THR).sum())}; không gắn được mẫu RTF: {int(rr.rtf_min.isna().sum())}; '
                     f'cặp bị bỏ {len(low)}/{len(pids)} -> giữ {len(keep)}')
        sets.append((V, sel, [cols.index(p) for p in d.cands], keep))
    S1, S3 = list(CONTEXTS)[1], list(CONTEXTS)[3]
    strats = ['H1.3', 'luôn FM2', 'CW-tuned', 'FV', 'DL', 'H1.2', 'luôn biến thể FM2']
    rng = np.random.default_rng(SEED)
    X = np.zeros((N_BOOT + 1, 3, len(strats) + 4))
    for b in range(N_BOOT + 1):
        for i, (V, sel, cc, keep) in enumerate(sets):
            idx = keep if b == 0 else keep[rng.integers(len(keep), size=len(keep))]
            g = sgaps(V, sel, cc, idx)
            X[b, i] = [g[s] for s in strats] + [V[c][idx, sel[s][c][idx]].mean()
                                                for s, c in (('H1.3', S1), ('luôn FM2', S1), ('H1.3', S3), ('luôn FM2', S3))]
    k = {s: q for q, s in enumerate(strats)}
    ns = len(strats)
    dif = lambda a, b_: (X[:, :, k[a]] - X[:, :, k[b_]]).mean(1)  # noqa: E731
    rows = [('B6-1', 'H1.3 − luôn FM2', dif('H1.3', 'luôn FM2'), 'upper', 0.0),
            ('B6-2', 'khoảng hở chuyến đông người H1.3 − FM2 (m)', (X[:, :, ns + 2] - X[:, :, ns + 3]).mean(1), 'lower', 0.0),
            ('B6-3', f'thời gian chuyến khẩn H1.3 − FM2 (s), lề +{MARGIN_S}', (X[:, :, ns] - X[:, :, ns + 1]).mean(1), 'upper',
             MARGIN_S),
            ('CW-1', f'H1.3 − CW-tuned, lề +{MARGIN}', dif('H1.3', 'CW-tuned'), 'upper', MARGIN),
            ('P6-1', f'H1.3 − FV, lề +{MARGIN}', dif('H1.3', 'FV'), 'upper', MARGIN),
            ('P6-2', f'H1.3 − DL, lề +{MARGIN}', dif('H1.3', 'DL'), 'upper', MARGIN),
            ('(mô tả)', 'H1.3 − H1.2', dif('H1.3', 'H1.2'), 'upper', 0.0)]
    L = [f'# THĂM DÒ B6: bỏ các cặp có lượt chạy lúc RTF < {THR} (không định trước; viết sau khi xem kết quả)', ''] + lines
    L += ['', f'Bootstrap ghép cặp phân tầng theo bản đồ trên các cặp giữ lại, {N_BOOT} mẫu, seed {SEED}.', '',
          '| bước | so sánh (TB 3 bản đồ) | ước lượng | khoảng 95% | ngưỡng | đạt? |', '|---|---|---|---|---|---|']
    for code, lab, x, side, thr in rows:
        e, lo, hi = ci(x)
        ok = (hi < thr) if side == 'upper' else (lo > thr)
        L.append(f'| {code} | {lab} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {thr:+.2f} | {"đạt" if ok else "không đạt"} |')
    L += ['', 'Khoảng cách theo bản đồ 1 / 2 / 3 (cặp giữ lại): ' + '; '.join(
        f'{s} ' + ' / '.join(f'{X[0, i, k[s]]:+.3f}' for i in range(3)) for s in strats)]
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
