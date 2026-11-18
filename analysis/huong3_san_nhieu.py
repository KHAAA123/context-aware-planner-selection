#!/usr/bin/env python3
"""Hướng 3 (analysis/KE_HOACH_HUONG3.md): độ chênh hiệu chỉnh nhiễu trên dữ liệu B5 (đã thấy). MÔ TẢ, không
phải kiểm định. Chỉ đọc: dùng các thư mục */results_b5/phan_tich_r{1,2,3} do test_b5.py tạo, không ghi lại chúng.
    docker exec -w /home/kha/hospital_delivery_robot/step_b/scripts hospital_nav \
        python3 ../../analysis/huong3_san_nhieu.py --out bao_cao_3_ban_do/huong3_do_chenh_hieu_chinh.md
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'step_b' / 'scripts'))
import test_b5 as T  # noqa: E402
from evaluate_contexts import CONTEXTS  # noqa: E402
from offline_data import MAPS, P, higher_better  # noqa: E402
from test_h1_3 import N_BOOT, build, ci  # noqa: E402

SEED = 2033
STRATS = T.STRATS
CTX = list(CONTEXTS)
NS = len(STRATS)
# Số B5 đã công bố (bao_cao_3_ban_do/kiem_dinh_B5.md, bff314d7e91b) để kiểm mã
B5_ONE = {'H1.3': 0.259, 'H1.2': 0.266, 'luôn FM2': 0.365, 'luôn AStar': 0.543, 'luôn ThetaStar': 0.622, 'luôn Voronoi': 0.772}
B5_FLOOR = (0.156, 0.223, 0.182, 0.187)


def prepare(m):
    """Sao đúng phần chuẩn bị của test_b5.main, nhưng chỉ đăng ký (không ghi lại) các thư mục phan_tich_r*."""
    tags = []
    for r in (1, 2, 3):
        dst = P / T.B5[m] / f'phan_tich_r{r}'
        assert (dst / 'outcomes.csv').exists() and (dst / 'pairs_H.csv').exists(), dst
        MAPS[m][0][f'r{r}'] = str(dst.relative_to(P))
        tags.append(f'r{r}')
    reps = [build(m, t) for t in tags]
    keys = [set(k.split(':')[1] for k in r[0].keys) for r in reps]
    common = sorted(set.intersection(*keys), key=int)
    idxs = [np.array([[k.split(':')[1] for k in r[0].keys].index(p) for p in common]) for r in reps]
    d0, ch0, _ = reps[0]
    for (d, ch, _), ix in zip(reps[1:], idxs[1:]):
        for s in ('H1.3', 'H1.2'):
            for c in CONTEXTS:
                assert (ch[s][c][ix] == ch0[s][c][idxs[0]]).all(), (m, s, c)
    Vr = [{c: r[0].V[c][ix] for c in CONTEXTS} for r, ix in zip(reps, idxs)]
    ch = {s: {c: ch0[s][c][idxs[0]] for c in CONTEXTS} for s in STRATS}
    return d0, ch, Vr


def argbest(d, v, c):
    vc = v[:, d.ci]
    return np.array(d.ci)[vc.argmax(1) if higher_better(c) else vc.argmin(1)]


def per_run(d, V, idx):
    """Từng bối cảnh: (giá trị đã lấy lại mẫu, o = TB oracle trong lần, mẫu số như MapData.gaps / test_b5.gaps_on)."""
    out = {}
    n = np.arange(len(idx))
    for c in CTX:
        v = V[c][idx]
        hi = higher_better(c)
        o = v[n, argbest(d, v, c)].mean()
        singles = v.mean(0)
        den = abs(o - (singles.min() if hi else singles.max()))
        out[c] = (v, o, den, hi)
    return out


def mv(v, choice_full, idx):
    return v[np.arange(len(idx)), choice_full[idx]].mean()


def gap_abs(pr, choice, idx):
    """Độ chênh gốc của một lựa chọn (như bài): TB 4 bối cảnh |o − m| / den."""
    return sum(abs(o - mv(v, choice[c], idx)) / den / len(CTX) if den > 0 else 0.0 for c, (v, o, den, hi) in pr.items())


def gap_signed(pr, choice, ref, idx):
    """Độ chênh CÓ DẤU của lựa chọn so với lựa chọn tham chiếu ref (dương = kém hơn ref), cùng mẫu số."""
    tot = 0.0
    for c, (v, o, den, hi) in pr.items():
        if den <= 0:
            continue
        diff = mv(v, choice[c], idx) - mv(v, ref[c], idx)
        tot += (-diff if hi else diff) / den / len(CTX)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    sets = []
    for m in (1, 2, 3):
        d, ch, Vr = prepare(m)
        orc1 = [{c: argbest(d, Vr[r][c], c) for c in CTX} for r in range(3)]          # oracle trong từng lần (đủ mẫu)
        orc2 = []                                                                       # oracle chọn theo TB 2 lần còn lại
        for r in range(3):
            a, b = [q for q in range(3) if q != r]
            orc2.append({c: argbest(d, (Vr[a][c] + Vr[b][c]) / 2, c) for c in CTX})
        sets.append((d, ch, Vr, orc1, orc2))

    # X[b, bản đồ, :] = [G (6), Gc2 (6), Gc1 (6), F1, F2]
    rng = np.random.default_rng(SEED)
    X = np.zeros((N_BOOT + 1, 3, 3 * NS + 2))
    pairs_r = [(r1, r2) for r1, r2 in itertools.permutations(range(3), 2)]
    for b in range(N_BOOT + 1):
        for i, (d, ch, Vr, orc1, orc2) in enumerate(sets):
            n = len(Vr[0][CTX[0]])
            idx = np.arange(n) if b == 0 else rng.integers(n, size=n)
            prs = [per_run(d, Vr[r], idx) for r in range(3)]
            G = [np.mean([gap_abs(prs[r], ch[s], idx) for r in range(3)]) for s in STRATS]
            Gc2 = [np.mean([gap_signed(prs[r], ch[s], orc2[r], idx) for r in range(3)]) for s in STRATS]
            Gc1 = [np.mean([gap_signed(prs[r2], ch[s], orc1[r1], idx) for r1, r2 in pairs_r]) for s in STRATS]
            F1 = np.mean([gap_abs(prs[r2], orc1[r1], idx) for r1, r2 in pairs_r])
            F2 = np.mean([gap_abs(prs[r], orc2[r], idx) for r in range(3)])
            X[b, i] = G + Gc2 + Gc1 + [F1, F2]
    k = {s: q for q, s in enumerate(STRATS)}
    iG, iC2, iC1, iF1, iF2 = 0, NS, 2 * NS, 3 * NS, 3 * NS + 1
    tb = X.mean(1)                                                                      # TB 3 bản đồ, từng mẫu bootstrap

    L = ['# Hướng 3 (KE_HOACH_HUONG3.md) — độ chênh hiệu chỉnh nhiễu trên dữ liệu B5 (đã thấy; MÔ TẢ, không phải kiểm định)', '',
         f'30 cặp đầu seed 2030 mỗi bản đồ × 4 planner × 3 lần. Bootstrap phân tầng theo bản đồ (cùng chỉ số cặp cho cả 3 lần), '
         f'{N_BOOT} mẫu, seed {SEED}. Độ chênh có dấu: dương = kém oracle tham chiếu.', '', '## Kiểm mã (Q3)', '']
    bad = 0
    for s, want in B5_ONE.items():
        got = round(tb[0, iG + k[s]], 3)
        bad += got != want
        L.append(f'- độ chênh một lần {s}: tính lại {got:.3f}, B5 {want:.3f} — {"khớp" if got == want else "LỆCH"}')
    fl = [round(X[0, i, iF1], 3) for i in range(3)] + [round(tb[0, iF1], 3)]
    bad += tuple(fl) != B5_FLOOR
    L.append(f'- sàn nhiễu B5 bản đồ 1 / 2 / 3 / TB: tính lại {" / ".join(f"{v:.3f}" for v in fl)}, B5 '
             f'{" / ".join(f"{v:.3f}" for v in B5_FLOOR)} — {"khớp" if tuple(fl) == B5_FLOOR else "LỆCH"}')
    dev = np.abs(X[:, :, iC1:iC1 + NS] - (X[:, :, iG:iG + NS] - X[:, :, iF1:iF1 + 1]))
    inc = [k[s] for s in STRATS if s != 'luôn AStar']                                  # chiến lược chọn trong 3 ứng viên
    ident = dev[:, :, inc].max()
    bad += ident > 1e-9
    L.append(f'- đồng nhất thức "chọn theo 1 lần khác" = "gốc − sàn nhiễu B5" (5 chiến lược trong ứng viên), mọi mẫu bootstrap: '
             f'lệch lớn nhất {ident:.1e} — {"đạt" if ident <= 1e-9 else "KHÔNG ĐẠT"}')
    L.append(f'- luôn AStar (ngoài ứng viên, chỉ báo cáo): lệch lớn nhất {dev[:, :, k["luôn AStar"]].max():.1e}; '
             f'mẫu gốc {dev[0, :, k["luôn AStar"]].max():.1e}')
    if bad:
        print('\n'.join(L))
        sys.exit('Kiểm mã KHÔNG đạt -> dừng, không báo cáo (KE_HOACH_HUONG3 mục 2, Q3).')

    def cell(arr):
        return '{:+.3f} [{:+.3f}; {:+.3f}]'.format(*ci(arr))

    L += ['', '## Độ chênh theo chiến lược (TB 3 bản đồ) [95%]', '',
          '| chiến lược | gốc, một lần (như bài) | hiệu chỉnh: oracle chọn theo 1 lần khác (= gốc − sàn nhiễu B5) | '
          'hiệu chỉnh Q1: oracle chọn theo TB 2 lần còn lại |', '|---|---|---|---|']
    for s in STRATS:
        L.append(f'| {s} | {cell(tb[:, iG + k[s]])} | {cell(tb[:, iC1 + k[s]])} | {cell(tb[:, iC2 + k[s]])} |')
    L += ['', '## Sàn nhiễu (Q2) [95%]', '',
          '| oracle chọn theo | bản đồ 1 | bản đồ 2 | bản đồ 3 | TB 3 bản đồ |', '|---|---|---|---|---|']
    for lab, j in (('1 lần khác (như B5)', iF1), ('TB 2 lần còn lại (Q2)', iF2)):
        L.append(f'| {lab} | ' + ' | '.join(cell(X[:, i, j]) for i in range(3)) + f' | {cell(tb[:, j])} |')
    L += ['', '## Q1 theo bản đồ (oracle chọn theo TB 2 lần còn lại) [95%]', '',
          '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    for s in STRATS:
        L.append(f'| {s} | ' + ' | '.join(cell(X[:, i, iC2 + k[s]]) for i in range(3)) + ' |')
    dG = tb[:, iG + k['H1.3']] - tb[:, iG + k['luôn FM2']]
    dC = tb[:, iC2 + k['H1.3']] - tb[:, iC2 + k['luôn FM2']]
    L += ['', '## Q4: hiệu H1.3 − luôn FM2 không đổi theo cách chấm', '',
          f'- gốc (một lần): {cell(dG)}', f'- hiệu chỉnh Q1: {cell(dC)}',
          f'- lệch lớn nhất giữa hai cách chấm trên mọi mẫu bootstrap: {np.abs(dG - dC).max():.1e}',
          '- (Khoảng tin cậy chính thức của hiệu này là của kiem_dinh_B5.md, seed 2032; ở đây seed 2033.)']
    L += ['', '## Q5: oracle trong lần đổi lựa chọn giữa 3 lần chạy (mẫu đầy đủ)', '',
          '| bản đồ | tỷ lệ (cặp, bối cảnh) có lựa chọn oracle không giống nhau ở cả 3 lần | theo bối cảnh ' +
          ' / '.join(c.split()[0] for c in CTX) + ' |', '|---|---|---|']
    allr = []
    for i, (d, ch, Vr, orc1, orc2) in enumerate(sets):
        per = [np.mean(~((orc1[0][c] == orc1[1][c]) & (orc1[1][c] == orc1[2][c]))) for c in CTX]
        allr.append(np.mean(per))
        L.append(f'| {i + 1} | {np.mean(per):.3f} | ' + ' / '.join(f'{v:.2f}' for v in per) + ' |')
    L.append(f'| TB 3 bản đồ | {np.mean(allr):.3f} | |')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
