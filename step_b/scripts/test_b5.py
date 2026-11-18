#!/usr/bin/env python3
"""B5 (step_b/PREREG_B5.md): nhiễu giữa các lần chạy lặp và ảnh hưởng của nó tới thước đo khoảng cách tới oracle.

Dữ liệu: 30 cặp đầu (pair_id 0–29) của seed 2030 mỗi bản đồ, 4 planner chuẩn, giao thức lập một lần: lần 1 = lượt chính
(`*/results_h13`), lần 2, 3 = `*/results_b5/rep2`, `rep3` (chạy lại y hệt). Planner tất định nên đường và lựa chọn của mọi
chiến lược giống nhau ở mọi lần; chỉ kết quả thực thi khác.
Đại lượng (mỗi bản đồ, rồi TB 3 bản đồ):
  - độ lặp lại: tỷ lệ (cặp, planner) cùng kết quả tới đích ở cả 3 lần; độ lệch chuẩn giữa các lần của thời gian và khoảng
    hở (chỉ các (cặp, planner) tới đích cả 3 lần);
  - khoảng cách của từng chiến lược tính trên MỘT lần (TB qua 3 lần) và trên giá trị TB 3 lần (giá trị đã phạt trong từng lần);
  - sàn nhiễu của oracle: oracle chọn theo lần r, chấm trên lần r' ≠ r (TB 6 cặp lần), khoảng cách chuẩn hoá như bài;
Kiểm định duy nhất (B5-1): khoảng cách H1.3 − luôn FM2 tính trên giá trị TB 3 lần < 0 (bootstrap phân tầng theo bản đồ,
10 000 mẫu, seed 2032, một phía α = 0,025).
    python3 step_b/scripts/test_b5.py --out bao_cao_3_ban_do/kiem_dinh_B5.md
    python3 step_b/scripts/test_b5.py --kiem-ma    # 3 "lần" = cùng một lần (results_h13): mọi hiệu = 0, độ lặp lại = 1
"""
import argparse
import copy
import shutil

import numpy as np
import pandas as pd

from evaluate_contexts import ALL, CONTEXTS
from offline_data import MAPS, P, higher_better
from test_h1_3 import N_BOOT, build, ci

SEED, NPAIR = 2032, 30
H13 = {1: 'step_b/results_h13', 2: 'map2_clinic/results_h13', 3: 'map3_hospital/results_h13'}
B5 = {1: 'step_b/results_b5', 2: 'map2_clinic/results_b5', 3: 'map3_hospital/results_b5'}
STRATS = ['H1.3', 'H1.2', 'luôn FM2', 'luôn AStar', 'luôn ThetaStar', 'luôn Voronoi']


def rep_dirs(m, kiem_ma):
    """Đăng ký 3 tập 'r1', 'r2', 'r3' (chỉ cặp 0–29) cho MapData."""
    out = []
    for r in (1, 2, 3):
        src = P / (H13[m] if (r == 1 or kiem_ma) else f'{B5[m]}/rep{r}')
        dst = P / B5[m] / f'phan_tich_r{r}'
        dst.mkdir(parents=True, exist_ok=True)
        o = pd.read_csv(src / 'outcomes.csv')
        o[o.pair_id < NPAIR].to_csv(dst / 'outcomes.csv', index=False)
        pr = pd.read_csv(P / H13[m] / 'pairs_H_khoa.csv')
        pr[pr.pair_id < NPAIR].to_csv(dst / 'pairs_H.csv', index=False)
        MAPS[m][0][f'r{r}'] = str(dst.relative_to(P))
        out.append(f'r{r}')
    return out


def gaps_on(d, ch, V, idx, oracle=None):
    """Khoảng cách chuẩn hoá (như MapData.gaps) với ma trận giá trị V thay thế; oracle mặc định = tốt nhất trong 3 ứng viên
    theo chính V."""
    n = np.arange(len(idx))
    out = {k: 0.0 for k in STRATS}
    orc = 0.0
    for c in CONTEXTS:
        v = V[c][idx]
        vc = v[:, d.ci]
        hi = higher_better(c)
        best = np.array(d.ci)[vc.argmax(1) if hi else vc.argmin(1)]
        o = v[n, best].mean()
        singles = v.mean(0)
        den = abs(o - (singles.min() if hi else singles.max()))
        for k in STRATS:
            out[k] += abs(o - v[n, ch[k][c][idx]].mean()) / den / len(CONTEXTS) if den > 0 else 0.0
        if oracle is not None:
            orc += abs(o - v[n, oracle[c][idx]].mean()) / den / len(CONTEXTS) if den > 0 else 0.0
    return out, orc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--kiem-ma', action='store_true')
    args = ap.parse_args()
    sets, rep_lines = [], []
    for m in (1, 2, 3):
        tags = rep_dirs(m, args.kiem_ma)
        reps = [build(m, t) for t in tags]
        keys = [set(k.split(':')[1] for k in r[0].keys) for r in reps]
        common = sorted(set.intersection(*keys), key=int)
        idxs = [np.array([[k.split(':')[1] for k in r[0].keys].index(p) for p in common]) for r in reps]
        d0, ch0, _ = reps[0]
        for (d, ch, _), ix in zip(reps[1:], idxs[1:]):     # lựa chọn phải trùng giữa các lần (planner tất định)
            for s in ('H1.3', 'H1.2'):
                for c in CONTEXTS:
                    assert (ch[s][c][ix] == ch0[s][c][idxs[0]]).all(), (m, s, c)
        Vr = [{c: r[0].V[c][ix] for c in CONTEXTS} for r, ix in zip(reps, idxs)]
        okr = [r[0].ok[ix] for r, ix in zip(reps, idxs)]
        Vavg = {c: np.mean([v[c] for v in Vr], 0) for c in CONTEXTS}
        ch = {s: {c: ch0[s][c][idxs[0]] for c in CONTEXTS} for s in STRATS}
        orc = []
        for r in range(3):
            v = Vr[r]
            orc.append({c: np.array(d0.ci)[(v[c][:, d0.ci].argmax(1) if higher_better(c) else v[c][:, d0.ci].argmin(1))]
                        for c in CONTEXTS})
        dd = copy.copy(d0)
        sets.append((dd, ch, Vr, Vavg, orc))
        same = np.mean(np.all([okr[0] == okr[r] for r in (1, 2)], 0))
        allok = np.all([o == 1 for o in okr], 0)
        S1, S3 = list(CONTEXTS)[1], list(CONTEXTS)[3]
        sd_t = np.nanmean(np.where(allok, np.std([v[S1] for v in Vr], 0, ddof=1), np.nan))
        sd_c = np.nanmean(np.where(allok, np.std([v[S3] for v in Vr], 0, ddof=1), np.nan))
        rep_lines.append(f'| {m} | {len(common)} | {same:.3f} | ' +
                         ' / '.join(f'{np.mean(np.all([o[:, j] == okr[0][:, j] for o in okr], 0)):.2f}' for j in range(4))
                         + f' | {sd_t:.2f} | {sd_c:.3f} |')
    rng = np.random.default_rng(SEED)
    # X[b, map, :] = [gap 1 lần TB 3 lần cho STRATS..., gap trên TB 3 lần cho STRATS..., sàn nhiễu oracle]
    ns = len(STRATS)
    X = np.zeros((N_BOOT + 1, 3, 2 * ns + 1))
    for b in range(N_BOOT + 1):
        for i, (d, ch, Vr, Vavg, orc) in enumerate(sets):
            n = len(Vr[0][list(CONTEXTS)[0]])
            idx = np.arange(n) if b == 0 else rng.integers(n, size=n)
            single = np.mean([[gaps_on(d, ch, Vr[r], idx)[0][s] for s in STRATS] for r in range(3)], 0)
            avg = [gaps_on(d, ch, Vavg, idx)[0][s] for s in STRATS]
            floor = np.mean([gaps_on(d, ch, Vr[r2], idx, oracle=orc[r1])[1]
                             for r1 in range(3) for r2 in range(3) if r1 != r2])
            X[b, i] = list(single) + avg + [floor]
    k = {s: q for q, s in enumerate(STRATS)}
    L = ['# B5 (PREREG_B5.md) — nhiễu chạy lặp' + (' — KIỂM MÃ (3 lần = cùng một lần)' if args.kiem_ma else ''), '',
         f'30 cặp đầu seed 2030 mỗi bản đồ × 4 planner × 3 lần (lần 1 = lượt chính). Bootstrap phân tầng theo bản đồ, {N_BOOT} '
         f'mẫu, seed {SEED}.', '', '## Độ lặp lại', '',
         '| bản đồ | cặp | cùng tới đích/không ở cả 3 lần | theo planner AStar / ThetaStar / FM2 / Voronoi | SD thời gian (s) | SD khoảng hở chuyến đông người (m) |',
         '|---|---|---|---|---|---|'] + rep_lines
    e, lo, hi = ci((X[:, :, ns + k['H1.3']] - X[:, :, ns + k['luôn FM2']]).mean(1))
    L += ['', '## Kiểm định', '', '| bước | so sánh (TB 3 bản đồ, giá trị TB 3 lần) | ước lượng | khoảng 95% | kết luận |',
          '|---|---|---|---|---|',
          f'| B5-1 | khoảng cách H1.3 − luôn FM2 | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {"**ủng hộ**" if hi < 0 else "không ủng hộ"} |']
    L += ['', '## Khoảng cách: một lần (TB 3 lần) so với giá trị TB 3 lần (mô tả)', '',
          '| chiến lược | một lần: bản đồ 1 / 2 / 3 / TB | TB 3 lần: bản đồ 1 / 2 / 3 / TB |', '|---|---|---|']
    for s in STRATS:
        a = ' / '.join(f'{X[0, i, k[s]]:.3f}' for i in range(3)) + f' / {X[0, :, k[s]].mean():.3f}'
        bb = ' / '.join(f'{X[0, i, ns + k[s]]:.3f}' for i in range(3)) + f' / {X[0, :, ns + k[s]].mean():.3f}'
        L.append(f'| {s} | {a} | {bb} |')
    e, lo, hi = ci(X[:, :, -1].mean(1))
    L += ['', f'Sàn nhiễu của oracle (oracle chọn theo một lần, chấm trên lần khác), TB 3 bản đồ: {e:.3f} [{lo:.3f}; {hi:.3f}]; '
          'theo bản đồ ' + ' / '.join(f'{X[0, i, -1]:.3f}' for i in range(3))]
    for a, bname in (('H1.3', 'luôn FM2'), ('H1.3', 'H1.2')):
        e1, lo1, hi1 = ci((X[:, :, k[a]] - X[:, :, k[bname]]).mean(1))
        e2, lo2, hi2 = ci((X[:, :, ns + k[a]] - X[:, :, ns + k[bname]]).mean(1))
        L.append(f'- {a} − {bname}: một lần {e1:+.3f} [{lo1:+.3f}; {hi1:+.3f}]; TB 3 lần {e2:+.3f} [{lo2:+.3f}; {hi2:+.3f}]')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')
    if not args.kiem_ma:
        return
    for m in (1, 2, 3):
        for r in (1, 2, 3):
            shutil.rmtree(P / B5[m] / f'phan_tich_r{r}', ignore_errors=True)


if __name__ == '__main__':
    main()
