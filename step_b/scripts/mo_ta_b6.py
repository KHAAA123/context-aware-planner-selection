#!/usr/bin/env python3
"""Mô tả ĐỊNH TRƯỚC của B6 (step_b/PREREG_B6.md mục 3, đoạn "Mô tả") mà test_b6.py chưa cài. Viết 09/11/2026 SAU khi đã chạy
test_b6.py và xem kết quả kiểm định; không có kiểm định nào ở đây, chỉ mô tả, dùng đúng hàm chấm của test_b6.py:
  (a) số lần phục hồi theo planner (status_note 'rec:N' trong runs.csv của B6; 'retry' = huỷ sớm rồi thử lại 1 lần);
  (b) tỷ lệ tới đích từng planner: lập một lần (seed 2030: results_h13 + results_b2) so với vạch lại (results_b6), cùng cặp;
  (c) hiệu [H1.3 − luôn FM2]_vạch lại − [H1.3 − luôn FM2]_một lần (khoảng cách có dấu, oracle và mẫu số tính trong từng
      điều kiện), bootstrap ghép theo cặp — CÙNG chỉ số cặp ở hai điều kiện — phân tầng theo bản đồ, 10 000 mẫu, seed 2030.
Thêm (nhãn KIỂM TRA, không định trước): tỷ lệ (cặp, bối cảnh) H1.3 chọn cùng planner ở hai điều kiện; khoảng cách theo từng
bối cảnh neo của H1.3 / luôn FM2 / CW-tuned / luôn biến thể FM2; RTF trước và sau lần tạm dừng 08/11.
    python3 mo_ta_b6.py --out bao_cao_3_ban_do/mo_ta_B6.md        (cwd step_b/scripts, trong container)
"""
import argparse
import re

import numpy as np
import pandas as pd

import test_b6
from evaluate_contexts import CONTEXTS
from offline_data import MAPS, P, higher_better
from test_b2 import sgaps
from test_h1_3 import N_BOOT, SEED, build, ci

GAP_STRATS = ['H1.3', 'luôn FM2', 'CW-tuned', 'luôn biến thể FM2']


def condition(m, tag):
    if tag == 'b6':
        full = test_b6.prepare(m, False)
    else:                                         # lập một lần: như test_b6.py --kiem-ma
        MAPS[m][0][tag] = test_b6.H13_DIRS[m]
        full = pd.concat([pd.read_csv(P / test_b6.H13_DIRS[m] / 'outcomes.csv'),
                          pd.read_csv(P / test_b6.B2_DIRS[m] / 'outcomes.csv')])
    d, ch, _ = build(m, tag)
    cols, V, dmin, okm = test_b6.extended(m, d, full)
    n, base, j = len(d), cols.index('FM2'), cols.index(test_b6.VAR[m])
    cw = {}
    for c in CONTEXTS:                            # đúng như test_b6.py
        if test_b6.S_TUNED[m][c.split()[0]] == 1.0:
            cw[c] = np.full(n, base)
        else:
            fb = (~(dmin[:, j] >= d.sel.d_safe)) & (dmin[:, base] >= d.sel.d_safe)
            cw[c] = np.where(fb, base, j)
    sel = {'H1.3': ch['H1.3'], 'luôn FM2': ch['luôn FM2'], 'CW-tuned': cw,
           'luôn biến thể FM2': {c: np.full(n, j) for c in CONTEXTS}}
    pids = [int(k.split(':')[1]) for k in d.keys]
    return dict(V=V, sel=sel, cc=[cols.index(p) for p in d.cands], okm=okm, cols=cols, pids=pids)


def ctx_gaps(V, sel, cc, idx):
    """Như test_b2.sgaps nhưng trả từng bối cảnh (chưa chia 4)."""
    n = np.arange(len(idx))
    out = {k: {} for k in sel}
    for c in CONTEXTS:
        v = V[c][idx]
        hi = higher_better(c)
        o = v[n, np.array(cc)[v[:, cc].argmax(1) if hi else v[:, cc].argmin(1)]].mean()
        singles = v[:, :4].mean(0)
        den = abs(o - (singles.min() if hi else singles.max()))
        for k, ch in sel.items():
            mu = v[n, ch[c][idx]].mean()
            out[k][c] = ((o - mu) if hi else (mu - o)) / den if den > 0 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    L = ['# B6 — mô tả định trước (PREREG_B6.md mục 3) + kiểm tra; viết sau khi xem kết quả kiểm định', '',
         'Không kiểm định. (a)–(c) đúng như đoạn "Mô tả" của PREREG_B6; mục ghi KIỂM TRA không định trước. '
         f'Bootstrap ghép theo cặp, cùng chỉ số cặp ở hai điều kiện, phân tầng theo bản đồ, {N_BOOT} mẫu, seed {SEED}.', '']
    one, rep = {}, {}
    for m in (1, 2, 3):
        rep[m] = condition(m, 'b6')
        one[m] = condition(m, 'mot_lan')
        assert rep[m]['pids'] == one[m]['pids'], m
        assert rep[m]['cols'] == one[m]['cols'], m

    # (a) phục hồi
    L += ['## (a) Số lần phục hồi theo planner (điều kiện vạch lại; mọi lượt có đường ban đầu)', '',
          '| bản đồ | planner | lượt | TB số lần phục hồi | lượt có ≥ 1 phục hồi | lượt có ≥ 1 phục hồi, trong lượt tới đích | lượt thử lại (huỷ sớm) | tối đa |',
          '|---|---|---|---|---|---|---|---|']
    for m in (1, 2, 3):
        r = pd.read_csv(P / test_b6.B6_DIRS[m] / 'runs.csv')
        o = pd.read_csv(P / test_b6.B6_DIRS[m] / 'outcomes.csv')[['pair_id', 'planner', 'success']]
        r = r.merge(o, on=['pair_id', 'planner'], how='left')
        r = r[r.plan_ok == 1].copy()
        r['rec'] = r.status_note.fillna('').map(lambda s: int(re.search(r'rec:(\d+)', s).group(1)))
        r['retry'] = r.status_note.fillna('').str.contains('retry')
        for p in rep[m]['cols']:
            g = r[r.planner == p]
            gs = g[g.success == 1]
            L.append(f'| {m} | {p} | {len(g)} | {g.rec.mean():.2f} | {(g.rec > 0).mean():.2f} | '
                     f'{(gs.rec > 0).mean():.2f} | {int(g.retry.sum())} | {g.rec.max()} |')

    # (b), (c) bootstrap
    rng = np.random.default_rng(SEED)
    npl = len(rep[1]['cols'])
    G = np.zeros((N_BOOT + 1, 3, 2, 2))          # [b, bản đồ, điều kiện (0 một lần, 1 vạch lại), (H1.3, luôn FM2)]
    A = np.zeros((N_BOOT + 1, 3, 2, npl))        # tỷ lệ tới đích
    for b in range(N_BOOT + 1):
        for i, m in enumerate((1, 2, 3)):
            n = len(rep[m]['pids'])
            idx = np.arange(n) if b == 0 else rng.integers(n, size=n)
            for q, x in enumerate((one[m], rep[m])):
                g = sgaps(x['V'], {k: x['sel'][k] for k in ('H1.3', 'luôn FM2')}, x['cc'], idx)
                G[b, i, q] = [g['H1.3'], g['luôn FM2']]
                A[b, i, q] = x['okm'][idx].mean(0)
    L += ['', '## (b) Tỷ lệ tới đích từng planner: lập một lần → vạch lại (cùng cặp) [hiệu, 95%]', '',
          '| bản đồ | ' + ' | '.join(rep[1]['cols'][:4]) + ' | biến thể FM2 (s300 / s300 / s250) |', '|---|---|---|---|---|---|']
    for i, m in enumerate((1, 2, 3)):
        cells = []
        for j in range(npl):
            e, lo, hi = ci(A[:, i, 1, j] - A[:, i, 0, j])
            cells.append(f'{A[0, i, 0, j]:.2f} → {A[0, i, 1, j]:.2f} ({e:+.2f} [{lo:+.2f}; {hi:+.2f}])')
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    cells = []
    for j in range(npl):
        e, lo, hi = ci((A[:, :, 1, j] - A[:, :, 0, j]).mean(1))
        cells.append(f'{A[0, :, 0, j].mean():.2f} → {A[0, :, 1, j].mean():.2f} ({e:+.2f} [{lo:+.2f}; {hi:+.2f}])')
    L.append('| TB 3 bản đồ | ' + ' | '.join(cells) + ' |')

    L += ['', '## (c) Hiệu [H1.3 − luôn FM2]: vạch lại so với lập một lần (khoảng cách có dấu)', '',
          '| | lập một lần | vạch lại | vạch lại − một lần |', '|---|---|---|---|']
    for i, m in enumerate((1, 2, 3)):
        d0, d1 = G[:, i, 0, 0] - G[:, i, 0, 1], G[:, i, 1, 0] - G[:, i, 1, 1]
        c0, c1, c2 = ci(d0), ci(d1), ci(d1 - d0)
        L.append(f'| bản đồ {m} | {c0[0]:+.3f} [{c0[1]:+.3f}; {c0[2]:+.3f}] | {c1[0]:+.3f} [{c1[1]:+.3f}; {c1[2]:+.3f}] | '
                 f'{c2[0]:+.3f} [{c2[1]:+.3f}; {c2[2]:+.3f}] |')
    d0 = (G[:, :, 0, 0] - G[:, :, 0, 1]).mean(1)
    d1 = (G[:, :, 1, 0] - G[:, :, 1, 1]).mean(1)
    c0, c1, c2 = ci(d0), ci(d1), ci(d1 - d0)
    L.append(f'| TB 3 bản đồ | {c0[0]:+.3f} [{c0[1]:+.3f}; {c0[2]:+.3f}] | {c1[0]:+.3f} [{c1[1]:+.3f}; {c1[2]:+.3f}] | '
             f'{c2[0]:+.3f} [{c2[1]:+.3f}; {c2[2]:+.3f}] |')
    L += ['', 'Khoảng cách từng chiến lược (mẫu gốc), một lần / vạch lại: ' + '; '.join(
        f'bản đồ {m}: H1.3 {G[0, i, 0, 0]:+.3f} / {G[0, i, 1, 0]:+.3f}, luôn FM2 {G[0, i, 0, 1]:+.3f} / {G[0, i, 1, 1]:+.3f}'
        for i, m in enumerate((1, 2, 3)))]

    # KIỂM TRA
    L += ['', '## KIỂM TRA (không định trước)', '', '### Lựa chọn của H1.3 ở hai điều kiện (cùng cặp, cùng bối cảnh)', '']
    for m in (1, 2, 3):
        same = np.mean([np.mean(rep[m]['sel']['H1.3'][c] == one[m]['sel']['H1.3'][c]) for c in CONTEXTS])
        L.append(f'- bản đồ {m}: chọn cùng planner {same:.3f} (TB 4 bối cảnh)')
    L += ['', '### Khoảng cách theo từng bối cảnh neo (mẫu gốc; TB 4 cột = khoảng cách của bài)', '',
          '| điều kiện | bản đồ | chiến lược | ' + ' | '.join(c.split()[0] for c in CONTEXTS) + ' | TB |',
          '|---|---|---|---|---|---|---|---|']
    for name, X in (('một lần', one), ('vạch lại', rep)):
        for m in (1, 2, 3):
            x = X[m]
            idx = np.arange(len(x['pids']))
            cg = ctx_gaps(x['V'], x['sel'], x['cc'], idx)
            tot = sgaps(x['V'], x['sel'], x['cc'], idx)
            for s in GAP_STRATS:
                mean4 = np.mean([cg[s][c] for c in CONTEXTS])
                assert abs(mean4 - tot[s]) < 1e-12, (name, m, s)
                L.append(f'| {name} | {m} | {s} | ' + ' | '.join(f'{cg[s][c]:+.3f}' for c in CONTEXTS) + f' | {mean4:+.3f} |')

    L += ['', '### RTF (gz stats mỗi 60 s, `step_b/results_b6/rtf_log.csv`, giờ UTC)', '']
    rt = pd.read_csv(P / 'step_b/results_b6/rtf_log.csv')
    rt['t'] = pd.to_datetime(rt.time_utc)
    cut = pd.Timestamp('2026-11-08 20:00:00')
    for lab, g in (('trước tạm dừng (08/11)', rt[rt.t < cut]), ('sau khi chạy tiếp (09/11)', rt[rt.t >= cut]), ('tất cả', rt)):
        L.append(f'- {lab}: {len(g)} mẫu, nhỏ nhất {g.rtf.min():.2f}, trung vị {g.rtf.median():.2f}, '
                 f'< 0,98: {(g.rtf < 0.98).sum()} ({(g.rtf < 0.98).mean():.1%}), < 0,95: {(g.rtf < 0.95).sum()}; '
                 f'{g.time_utc.min()} → {g.time_utc.max()}')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
