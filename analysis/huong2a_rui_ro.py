#!/usr/bin/env python3
"""Bước 2a (analysis/KE_HOACH_2A.md): THĂM DÒ kiểm soát rủi ro có bảo đảm (Learn then Test) cho ba ngưỡng đặt tay
của H1.3 (δ neo khẩn, τ cổng, d_safe lọc cứng), trên dữ liệu đã thấy. Chỉ đọc; không chạy lượt mới.
    docker exec -w /home/kha/hospital_delivery_robot/step_b/scripts hospital_nav \
        python3 ../../analysis/huong2a_rui_ro.py --out bao_cao_3_ban_do/thamdo_2a_rui_ro.md
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'step_b' / 'scripts'))
import test_h1_3  # noqa: E402  (đăng ký tập 'h13' vào MAPS)
from evaluate_contexts import ALL, CONTEXTS  # noqa: E402
from h1_1 import SuccessModel  # noqa: E402
from h1_2 import TAU  # noqa: E402
from h1_3 import DELTA, PlannerSuccessModel  # noqa: E402
from h1_3 import choose as choose13  # noqa: E402
from offline_data import MAPS, P, MapData  # noqa: E402

CTX = list(CONTEXTS)
S1 = CTX[1]
FM2 = ALL.index('FM2')
ALPHAS = (0.05, 0.02)
D_LTT = 0.10
GRID = {'F1': [round(0.01 * k, 2) for k in range(31)] + [math.inf],
        'F2': [round(1 - 0.05 * k, 2) for k in range(21)],
        'F3': [round(0.50 - 0.01 * k, 2) for k in range(28)]}
HAND = {'F1': DELTA, 'F2': TAU, 'F3': 0.33}
NAME = {'F1': 'δ (neo khẩn)', 'F2': 'τ (cổng rủi ro)', 'F3': 'd_safe (lọc cứng, m)'}
PUBLISHED_H13 = {1: 0.178, 2: 0.174, 3: 0.175}       # kiem_dinh_H1_3.md (KET_QUA mục 4.1)


def load(m, sets):
    d = MapData(m, sets)
    dev = P / MAPS[m][0]['dev']
    return d, SuccessModel(dev), PlannerSuccessModel(dev, d.cands)


def choices(d, model, pm, ctxs, delta=DELTA, tau=TAU, ds=0.33):
    old = d.sel.d_safe
    d.sel.d_safe = ds
    try:
        return {c: choose13(d, model, pm, CONTEXTS[c], delta, tau) for c in ctxs}
    finally:
        d.sel.d_safe = old


def harm(d, ch, ctxs):
    """Mất mát theo cặp: TB trên ctxs của 1[lựa chọn hỏng VÀ FM2 tới đích]."""
    n = np.arange(len(d))
    ok = d.ok
    return np.mean([(1 - ok[n, ch[c]]) * ok[:, FM2] for c in ctxs], 0)


def fail(d, ch, ctxs):
    n = np.arange(len(d))
    return float(np.mean([1 - d.ok[n, ch[c]] for c in ctxs]))


def gap(d, ch, oracle):
    return d.gaps({'oracle': oracle, 'X': ch})['X']


def binom_cdf(k, n, p):
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(0, max(k, -1) + 1))


def p_binom(loss, alpha):
    return binom_cdf(int(round(loss.sum())), len(loss), alpha)


def p_hb(loss, alpha):
    n, r = len(loss), float(loss.mean())
    a = min(r, alpha)

    def h(x, y):
        return (x * math.log(x / y) if x > 0 else 0.0) + ((1 - x) * math.log((1 - x) / (1 - y)) if x < 1 else 0.0)
    return min(math.exp(-n * h(a, alpha)), math.e * binom_cdf(math.ceil(n * r - 1e-12), n, alpha), 1.0)


def fmt(lam):
    return '∞' if lam == math.inf else f'{lam:.2f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    L = ['# Bước 2a (KE_HOACH_2A.md) — THĂM DÒ kiểm soát rủi ro có bảo đảm (Learn then Test), dữ liệu đã thấy', '',
         f'Rủi ro = tỷ lệ gây hại (lựa chọn hỏng VÀ FM2 tới đích trên cùng cặp). α chính 0.05, phụ 0.02; độ tin cậy {1 - D_LTT:.2f}. '
         'Hiệu chuẩn: hold ∪ h12; thử: h13 (seed 2030). F1 chỉ chuyến khẩn (p-value nhị thức); F2, F3 TB 4 bối cảnh (p-value '
         'Hoeffding–Bentkus).', '']
    R = {}                                                   # R[(họ, m)] = dict
    bad = 0
    L += ['## Kiểm mã', '']
    for m in (1, 2, 3):
        cal, test = load(m, ('hold', 'h12')), load(m, ('h13',))
        assert abs(cal[0].sel.d_safe - HAND['F3']) < 1e-12 and abs(test[0].sel.d_safe - HAND['F3']) < 1e-12
        orc = {k: s[0].anchor_choices()['oracle'] for k, s in (('cal', cal), ('test', test))}
        base = {k: choices(*s, CTX) for k, s in (('cal', cal), ('test', test))}
        ref = test_h1_3.build(m, 'h13')[1]['H1.3']
        same = all((base['test'][c] == ref[c]).all() for c in CTX)
        g = round(gap(test[0], base['test'], orc['test']), 3)
        bad += (not same) or g != PUBLISHED_H13[m]
        L.append(f'- bản đồ {m}: lựa chọn đặt tay trên h13 {"trùng" if same else "KHÁC"} H1.3 của test_h1_3; độ chênh '
                 f'{g:.3f} (công bố {PUBLISHED_H13[m]:.3f}); n hiệu chuẩn {len(cal[0])}, n thử {len(test[0])}')
        for fam in ('F1', 'F2', 'F3'):
            ctxs = [S1] if fam == 'F1' else CTX
            rows = []
            for lam in GRID[fam]:
                out = {}
                for k, (d, model, pm) in (('cal', cal), ('test', test)):
                    if fam == 'F1':
                        ch = dict(base[k])
                        ch[S1] = choices(d, model, pm, [S1], delta=lam)[S1]
                    elif fam == 'F2':
                        ch = choices(d, model, pm, CTX, tau=lam)
                    else:
                        ch = choices(d, model, pm, CTX, ds=lam)
                    hl = harm(d, ch, ctxs)
                    out[k] = dict(harm=float(hl.mean()), loss=hl, fail=fail(d, ch, ctxs), gap=gap(d, ch, orc[k]),
                                  fm2=float(1 - d.ok[:, FM2].mean()))
                pf = p_binom if fam == 'F1' else p_hb
                out['p'] = {a: pf(out['cal']['loss'], a) for a in ALPHAS}
                rows.append((lam, out))
            hand = dict(rows)[HAND[fam]] if HAND[fam] in dict(rows) else None
            sel = {}
            for a in ALPHAS:
                lam_hat = None
                for lam, out in rows:
                    if out['p'][a] <= D_LTT:
                        lam_hat = lam
                    else:
                        break
                sel[a] = lam_hat
            R[(fam, m)] = dict(rows=rows, hand=hand, sel=sel)
    if bad:
        print('\n'.join(L))
        sys.exit('Kiểm mã KHÔNG đạt -> dừng (KE_HOACH_2A).')

    def r3(x):
        return f'{x:.3f}'
    for fam in ('F1', 'F2', 'F3'):
        L += ['', f'## Họ {fam}: {NAME[fam]} — đặt tay {fmt(HAND[fam])}', '',
              '| bản đồ | FM2 hỏng (hc / thử) | đặt tay: gây hại hc, p(0.05), p(0.02) | đặt tay: gây hại thử / hỏng thử / độ chênh thử | '
              'λ̂(0.05) | λ̂(0.05): gây hại thử / hỏng thử / độ chênh thử | λ̂(0.02) | λ̂(0.02): gây hại thử / hỏng thử / độ chênh thử |',
              '|---|---|---|---|---|---|---|---|']
        for m in (1, 2, 3):
            x = R[(fam, m)]
            h = x['hand']
            rd = dict(x['rows'])

            def trio(lam):
                if lam is None:
                    return 'không chứng nhận được'
                t = rd[lam]['test']
                return f'{r3(t["harm"])} / {r3(t["fail"])} / {r3(t["gap"])}'
            L.append(f'| {m} | {r3(h["cal"]["fm2"])} / {r3(h["test"]["fm2"])} | {r3(h["cal"]["harm"])}, {h["p"][0.05]:.3f}, '
                     f'{h["p"][0.02]:.3f} | {r3(h["test"]["harm"])} / {r3(h["test"]["fail"])} / {r3(h["test"]["gap"])} | '
                     f'{"—" if x["sel"][0.05] is None else fmt(x["sel"][0.05])} | {trio(x["sel"][0.05])} | '
                     f'{"—" if x["sel"][0.02] is None else fmt(x["sel"][0.02])} | {trio(x["sel"][0.02])} |')
        L += ['', f'Đường cong trên tập hiệu chuẩn (gây hại / độ chênh; p(0.05)), theo thứ tự kiểm:', '',
              '| ' + NAME[fam] + ' | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
        for j, lam in enumerate(GRID[fam]):
            cells = []
            for m in (1, 2, 3):
                o = R[(fam, m)]['rows'][j][1]
                cells.append(f'{r3(o["cal"]["harm"])} / {r3(o["cal"]["gap"])}; {o["p"][0.05]:.3f}')
            L.append(f'| {fmt(lam)} | ' + ' | '.join(cells) + ' |')

    # Tiêu chí "hứa hẹn" (KE_HOACH_2A §6), α = 0.05
    L += ['', '## Tiêu chí hứa hẹn (KE_HOACH_2A §6, α = 0.05)', '']
    any_ok = False
    for fam in ('F1', 'F2', 'F3'):
        sel = [R[(fam, m)]['sel'][0.05] for m in (1, 2, 3)]
        c1 = all(s is not None for s in sel)
        if c1:
            t = [dict(R[(fam, m)]['rows'])[sel[m - 1]]['test'] for m in (1, 2, 3)]
            hd = [R[(fam, m)]['hand']['test'] for m in (1, 2, 3)]
            c2 = all(x['harm'] <= 0.05 for x in t)
            dgap = np.mean([x['gap'] for x in t]) - np.mean([x['gap'] for x in hd])
            dharm = np.mean([x['harm'] for x in hd]) - np.mean([x['harm'] for x in t])
            c3 = dgap <= 0.02 or dharm >= 0.02
            L.append(f'- {fam}: (i) chứng nhận cả 3 bản đồ: có ({", ".join(fmt(s) for s in sel)}); (ii) gây hại thử ≤ 0.05 mọi bản đồ: '
                     f'{"có" if c2 else "không"} ({", ".join(r3(x["harm"]) for x in t)}); (iii) độ chênh TB λ̂ − đặt tay '
                     f'{dgap:+.3f}, gây hại TB đặt tay − λ̂ {dharm:+.3f}: {"có" if c3 else "không"} -> '
                     f'{"ĐẠT" if (c2 and c3) else "không đạt"}')
            any_ok = any_ok or (c2 and c3)
        else:
            L.append(f'- {fam}: (i) không chứng nhận được ở bản đồ ' +
                     ', '.join(str(m) for m in (1, 2, 3) if sel[m - 1] is None) + ' -> không đạt')
    L.append(f'- Kết luận theo §6: {"HỨA HẸN -> đề xuất bước 2b" if any_ok else "KHÔNG hứa hẹn -> không làm 2b; ghi là kết quả thăm dò / giới hạn"}')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
