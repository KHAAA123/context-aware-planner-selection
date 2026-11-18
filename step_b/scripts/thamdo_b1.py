#!/usr/bin/env python3
"""THĂM DÒ B1 (KHÔNG định trước; viết 09/11 ~18:00 SAU KHI xem bao_cao_3_ban_do/kiem_dinh_B1.md).

Câu hỏi: vì sao CW-tuned và luôn FM2_s250 có khoảng cách +4,1 ở L1 (làm CW1 có khoảng rất rộng), và CW1/CW2 đổi thế nào khi
(a) chặn điểm chuẩn hoá từng tiêu chí của biến thể FM2_s250 trong [0, 1] khi tính điểm tổng hợp S0 (biến thể không được điểm
tệ hơn planner chuẩn tệ nhất hay tốt hơn planner chuẩn tốt nhất của chính cặp đó), (b) bỏ các cặp có điểm S0 của biến thể nằm
ngoài [0, 1] ở bất kỳ mức nào. Không sửa test_b1.py (khoá); dùng lại đúng hàm chuẩn bị, chọn và chấm của nó; bootstrap cùng
seed 2031, 10 000 mẫu, ghép theo cặp. Các planner chuẩn, oracle (3 ứng viên chuẩn) và mẫu số không đổi, nên H1.3, H1.2, FV, DL,
luôn FM2 không đổi; chỉ CW-tuned và luôn FM2_s250 đổi.
    python3 thamdo_b1.py --out bao_cao_3_ban_do/thamdo_B1.md      (cwd step_b/scripts, trong container)
"""
import argparse

import numpy as np

import test_b1 as T
import test_b6
from evaluate_contexts import ALL, CONTEXTS, OUTCOME, dominant
from offline_data import P, higher_better
from test_b2 import sgaps
from test_h1_3 import N_BOOT, build, ci
from test_h1_3_phu_luc import MARGIN, dev_tables, filtered

S0 = list(CONTEXTS)[0]


def setup():
    """Sao đúng phần chuẩn bị của test_b1.main (dòng 63–91)."""
    tab, _ = dev_tables()
    lv = {}
    for k in T.LEVELS:
        m, full = T.prepare(k, False)
        d, ch, binfo = build(m, 'b1')
        cols, V, dmin, okm = test_b6.extended(m, d, full)
        n, base, j = len(d), cols.index('FM2'), cols.index(T.VAR)
        sel = {'H1.3': ch['H1.3'], 'H1.2': ch['H1.2'], 'luôn FM2': ch['luôn FM2'],
               'luôn FM2_s250': {c: np.full(n, j) for c in CONTEXTS},
               'FV': {c: np.array([ALL.index(filtered(d, i, 'Voronoi' if dominant(*v) == 'S3' else 'FM2'))
                                   for i in range(n)]) for c, v in CONTEXTS.items()},
               'DL': {c: np.full(n, ALL.index(tab[3][c])) for c in CONTEXTS}}
        for p in ('AStar', 'ThetaStar', 'Voronoi'):
            sel[f'luôn {p}'] = ch[f'luôn {p}']
        cw = {}
        for c in CONTEXTS:
            if T.S_TUNED[c.split()[0]] == 1.0:
                cw[c] = np.full(n, base)
            else:
                fb = (~(dmin[:, j] >= d.sel.d_safe)) & (dmin[:, base] >= d.sel.d_safe)
                cw[c] = np.where(fb, base, j)
        sel['CW-tuned'] = cw
        pids = [int(x.split(':')[1]) for x in d.keys]
        lv[k] = dict(d=d, V=V, sel=sel, cc=[cols.index(p) for p in d.cands], okm=okm, cols=cols, pids=pids)
    common = sorted(set.intersection(*(set(lv[k]['pids']) for k in T.LEVELS)))
    for k in T.LEVELS:
        pos = {p: i for i, p in enumerate(lv[k]['pids'])}
        lv[k]['ix'] = np.array([pos[p] for p in common])
    return lv, common


def s0_comp(V, clip):
    """Điểm tổng hợp S0 như test_b6.extended (min/khoảng theo 4 planner chuẩn của từng cặp); clip=True chặn r trong [0, 1]."""
    comp = np.zeros_like(V[S0])
    for ctx, (_, hi) in OUTCOME.items():
        pen = V[ctx]
        lo = pen[:, :4].min(1, keepdims=True)
        span = pen[:, :4].max(1, keepdims=True) - lo
        r = np.where(span > 0, (pen - lo) / np.where(span > 0, span, 1.0), 1.0)
        if clip:
            r = np.clip(r, 0.0, 1.0)
        comp += r if hi else 1 - r
    return comp / len(OUTCOME)


def boot(lv, Vkey, rows):
    """Như vòng bootstrap của test_b1.main, trên tập vị trí cặp `rows` (chỉ số trong danh sách cặp chung)."""
    rng = np.random.default_rng(T.SEED)
    nc = len(rows)
    G = np.zeros((N_BOOT + 1, len(T.LEVELS), len(T.STRATS)))
    for b in range(N_BOOT + 1):
        r = np.arange(nc) if b == 0 else rng.integers(nc, size=nc)
        for q, k in enumerate(T.LEVELS):
            x = lv[k]
            g = sgaps(x[Vkey], x['sel'], x['cc'], x['ix'][rows][r])
            G[b, q] = [g[s] for s in T.STRATS]
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    lv, common = setup()
    for k in T.LEVELS:
        x = lv[k]
        assert np.allclose(s0_comp(x['V'], False), x['V'][S0], equal_nan=True), k
        x['Vc'] = dict(x['V'])
        x['Vc'][S0] = s0_comp(x['V'], True)
    s_ = {s: q for q, s in enumerate(T.STRATS)}
    L = ['# THĂM DÒ B1 (không định trước, sau khi xem kiem_dinh_B1.md) — điểm S0 của biến thể FM2_s250', '']

    # 1. Chẩn đoán: cặp đóng góp lớn nhất vào khoảng cách của CW-tuned (mẫu đầy đủ)
    L += ['## 1. Cặp đóng góp lớn nhất vào khoảng cách CW-tuned (mẫu đầy đủ, 100 cặp)', '',
          'Đóng góp = (giá trị chọn − oracle) / mẫu số / 4 bối cảnh / số cặp (tổng các đóng góp = khoảng cách ở mức đó).', '',
          '| mức | cặp | bối cảnh | đóng góp | S0 biến thể | tới đích AStar/ThetaStar/FM2/Voronoi/FM2_s250 | time_s 4 chuẩn | time_s biến thể (đã phạt) |',
          '|---|---|---|---|---|---|---|---|']
    rows_out = []
    for k in T.LEVELS:
        x = lv[k]
        ix = x['ix']
        n = np.arange(len(ix))
        for c in CONTEXTS:
            v = x['V'][c][ix]
            vc = v[:, x['cc']]
            hi = higher_better(c)
            orc = v[n, np.array(x['cc'])[vc.argmax(1) if hi else vc.argmin(1)]]
            singles = v[:, :4].mean(0)
            den = abs(orc.mean() - (singles.min() if hi else singles.max()))
            mu = v[n, x['sel']['CW-tuned'][c][ix]]
            contrib = ((orc - mu) if hi else (mu - orc)) / den / len(CONTEXTS) / len(ix)
            for i in np.argsort(-np.abs(contrib))[:2]:
                rows_out.append((abs(contrib[i]), k, common[i], c, contrib[i], ix[i]))
    rows_out.sort(reverse=True)
    S1 = list(CONTEXTS)[1]
    for _, k, pid, c, cb, i in rows_out[:6]:
        x = lv[k]
        ok = '/'.join(f'{int(o)}' for o in x['okm'][i])
        t = x['V'][S1][i]
        L.append(f'| L{k} | {pid} | {c} | {cb:+.3f} | {x["V"][S0][i, 4]:+.3f} | {ok} | '
                 + ' / '.join(f'{v:.2f}' for v in t[:4]) + f' | {t[4]:.2f} |')
    out01 = sorted({common[q] for k in T.LEVELS for q in range(len(common))
                    if not (0.0 <= lv[k]['V'][S0][lv[k]['ix'][q], 4] <= 1.0)})
    L += ['', f'Cặp có điểm S0 của biến thể ngoài [0, 1] ở ít nhất một mức: {len(out01)} ({", ".join(map(str, out01))}).', '']

    # 2. Bootstrap: gốc (tái tạo kiem_dinh_B1.md), chặn [0, 1], bỏ cặp ngoài [0, 1]
    allrows = np.arange(len(common))
    keep = np.array([q for q, p in enumerate(common) if p not in out01])
    variants = [('gốc (phải trùng kiem_dinh_B1.md)', 'V', allrows), ('(a) chặn r biến thể trong [0, 1]', 'Vc', allrows),
                (f'(b) bỏ {len(out01)} cặp, S0 gốc', 'V', keep)]
    L += ['## 2. CW1 / CW2 và khoảng cách theo mức', '',
          '| phân tích | cặp | CW1/CW2: TB L0–L3 H1.3 − CW-tuned [95%] | CW1 (cận trên < +0,02) | CW2 (cận trên < 0) | '
          'H1.3 − CW-tuned L0 / L1 / L2 / L3 | khoảng cách CW-tuned L0 / L1 / L2 / L3 | khoảng cách luôn FM2_s250 L0 / L1 / L2 / L3 | H1.3 L0 / L1 / L2 / L3 |',
          '|---|---|---|---|---|---|---|---|---|']
    for lab, key, rows in variants:
        G = boot(lv, key, rows)
        D = G[:, :, s_['H1.3']] - G[:, :, s_['CW-tuned']]
        e, lo, hi = ci(D.mean(1))
        per = ' / '.join('{:+.3f} [{:+.3f}; {:+.3f}]'.format(*ci(D[:, q])) for q in range(len(T.LEVELS)))
        gcw = ' / '.join(f'{G[0, q, s_["CW-tuned"]]:+.3f}' for q in range(len(T.LEVELS)))
        gv = ' / '.join(f'{G[0, q, s_["luôn FM2_s250"]]:+.3f}' for q in range(len(T.LEVELS)))
        gh = ' / '.join(f'{G[0, q, s_["H1.3"]]:+.3f}' for q in range(len(T.LEVELS)))
        L.append(f'| {lab} | {len(rows)} | {e:+.3f} [{lo:+.3f}; {hi:+.3f}] | {"đạt" if hi < MARGIN else "không đạt"} | '
                 f'{"đạt" if hi < 0 else "không đạt"} | {per} | {gcw} | {gv} | {gh} |')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
