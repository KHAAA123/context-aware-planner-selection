"""A1–A3 theo KE_HOACH_A1_A4.md (độ vững trên dữ liệu đã thấy; KHÔNG phải kiểm định).

    docker exec -w /home/kha/hospital_delivery_robot hospital_nav python3 analysis/a1_a3_do_vung.py
-> analysis/KET_QUA_A1_A3.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ngoai_tuyen_lib import CI_, CTX, HIB, Arr, counts, fmt, gaps_boot, mean_boot  # noqa: E402
from phan_tich_lib import ALL, CANDS, SETS, SetData, base_choices, Logit  # noqa: E402

B, SEED = 2000, 2026
TAGS = ('dev', 'hold', 'new')
OUT = Path(__file__).resolve().parent / 'KET_QUA_A1_A3.md'
COMP = [('C1 H1.2 − luôn FM2', 'H1.2', 'always FM2'), ('C2 H1.2 − H1', 'H1.2', 'H1'), ('C3 H1 − bảng tra', 'H1', 'lookup')]

arrs = {(m, t): Arr(m, t) for m in SETS for t in TAGS}

# Kiểm: với tham số gốc, khoảng cách khớp phan_tich_lib
for (m, t), a in arrs.items():
    d = SetData(SETS[m][t])
    ref, _ = d.gaps(base_choices(d, Logit(SetData(SETS[m]['dev']).df)))
    g = gaps_boot(a, a.values(), np.ones((1, a.n)), ['H1.2', 'H1', 'lookup', 'always FM2'])
    for s in g:
        assert abs(g[s][0] - ref[s]) < 1e-9, (m, t, s, g[s][0], ref[s])

# DL / DLg: bảng tra học trên tập phát triển (giá trị gốc), chỉ 3 ứng viên
dl, pooled = {}, {k: [] for k in CTX}
for m in SETS:
    V = arrs[(m, 'dev')].values()
    dl[m] = {}
    for k in CTX:
        mu = V[k][:, CI_].mean(0)
        dl[m][k] = CANDS[int(mu.argmax() if HIB[k] else mu.argmin())]
        pooled[k].append(V[k][:, CI_])
dlg = {k: CANDS[int(np.vstack(pooled[k]).mean(0).argmax() if HIB[k] else np.vstack(pooled[k]).mean(0).argmin())]
       for k in CTX}
for (m, t), a in arrs.items():
    a.add_const('DL', dl[m])
    a.add_const('DLg', dlg)

rng = np.random.default_rng(SEED)
C = {key: counts(a.n, B, rng) for key, a in arrs.items()}
STR = ['H1.2', 'H1', 'lookup', 'always FM2', 'always ThetaStar', 'LF', 'FV', 'DL', 'DLg']


def pooled_gaps(tag, **kw):
    """TB không trọng số 3 bản đồ (B+1,) cho mỗi chiến lược."""
    vk = {x: kw.pop(x) for x in ('time_mult', 'clr_fail', 's2') if x in kw}
    per = [gaps_boot(arrs[(m, tag)], arrs[(m, tag)].values(**vk), C[(m, tag)], STR, **kw) for m in SETS]
    return {s: np.mean([p[s] for p in per], 0) for s in STR}


L = ['# A1–A3: độ vững của các kết luận theo thiết kế thước đo và mốc so sánh (08/11/2026)', '',
     'Dữ liệu ĐÃ THẤY (KHÔNG phải kiểm định); kế hoạch `KE_HOACH_A1_A4.md` (băm 5eb4098a40d9) lập trước khi tính. '
     f'Bootstrap ghép cặp phân tầng theo bản đồ, {B} mẫu, seed {SEED}; TB không trọng số 3 bản đồ. Hiệu < 0: vế trái tốt '
     'hơn. Dấu * = khoảng 95% không chứa 0. Với tham số gốc, mọi khoảng cách khớp số đã công bố (đã kiểm trong mã).', '']

# A1
variants = [('gốc (phạt thời gian ×2, khoảng hở = nhỏ nhất tới đích, mẫu số = planner đơn tệ nhất, tỷ trọng đều)', {}),
            ('A1.1 phạt thời gian ×1,5', {'time_mult': 1.5}), ('A1.1 phạt thời gian ×3', {'time_mult': 3.0}),
            ('A1.2 khoảng hở lượt hỏng = 0 m', {'clr_fail': 'zero'}), ('A1.3 mẫu số = TB 4 planner đơn', {'denom': 'mean'}),
            ('A1.4 thường nhiều (S0 0,55)', {'weights': {'S0': .55, 'S1': .15, 'S2': .15, 'S3': .15}}),
            ('A1.4 khẩn nhiều (S1 0,55)', {'weights': {'S0': .15, 'S1': .55, 'S2': .15, 'S3': .15}}),
            ('A1.4 dễ đổ nhiều (S2 0,55)', {'weights': {'S0': .15, 'S1': .15, 'S2': .55, 'S3': .15}}),
            ('A1.4 đông người nhiều (S3 0,55)', {'weights': {'S0': .15, 'S1': .15, 'S2': .15, 'S3': .55}})]
L += ['## A1. Độ nhạy của thước đo (C1–C3 theo tập)', '']
for lab, kw in variants:
    L += [f'### {lab}', '', '| so sánh | dev | hold | new |', '|---|---|---|---|']
    res = {t: pooled_gaps(t, **dict(kw)) for t in TAGS}
    for name, a_, b_ in COMP:
        L.append(f'| {name} | ' + ' | '.join(fmt(res[t][a_] - res[t][b_]) for t in TAGS) + ' |')
    L.append('| khoảng cách H1.2 / H1 / luôn FM2 | ' + ' | '.join(
        f'{res[t]["H1.2"][0]:.3f} / {res[t]["H1"][0]:.3f} / {res[t]["always FM2"][0]:.3f}' for t in TAGS) + ' |')
    L.append('')

# A1.5 tách chuyến khẩn + hiệu vật lý
L += ['### A1.5 Đơn vị vật lý (giá trị đã phạt) và tách chuyến khẩn', '',
      '| so sánh | tập | S1 thời gian (s) | S2 acc_rms (m/s²) | S3 khoảng hở (m) | tới đích S1 (vế trái / vế phải) | '
      'S1 thời gian khi cả hai tới đích (s) |', '|---|---|---|---|---|---|---|']
for name, a_, b_ in COMP:
    for t in TAGS:
        cells, arr_l, arr_r, both = [], [], [], []
        for k in ('S1', 'S2', 'S3'):
            x = np.mean([mean_boot(arrs[(m, t)], arrs[(m, t)].values(), C[(m, t)], a_, k)
                         - mean_boot(arrs[(m, t)], arrs[(m, t)].values(), C[(m, t)], b_, k) for m in SETS], 0)
            cells.append(fmt(x, 3 if k != 'S1' else 2))
        for m in SETS:
            a = arrs[(m, t)]
            i = np.arange(a.n)
            okl, okr = a.ok[i, a.ch[a_]['S1']], a.ok[i, a.ch[b_]['S1']]
            arr_l.append(okl.mean())
            arr_r.append(okr.mean())
            mask = (okl & okr).astype(float)
            dt = a.raw['time_s'][i, a.ch[a_]['S1']] - a.raw['time_s'][i, a.ch[b_]['S1']]
            dt = np.where(mask > 0, dt, 0.0)
            both.append((C[(m, t)] @ dt) / (C[(m, t)] @ mask))
        L.append(f'| {name} | {t} | ' + ' | '.join(cells) + f' | {np.mean(arr_l):.3f} / {np.mean(arr_r):.3f} | '
                 f'{fmt(np.mean(both, 0), 2)} |')
L.append('')

# A2
L += ['## A2. Mốc so sánh công bằng hơn', '',
      f'Bảng DL (học trên tập phát triển từng bản đồ): ' + '; '.join(f'bản đồ {m}: ' + ', '.join(f'{k} {dl[m][k]}' for k in CTX)
                                                                       for m in SETS),
      f'Bảng DLg (gộp 3 bản đồ): ' + ', '.join(f'{k} {dlg[k]}' for k in CTX), '',
      '| mốc | khoảng cách dev / hold / new | H1.2 − mốc: dev | hold | new |', '|---|---|---|---|---|']
res = {t: pooled_gaps(t) for t in TAGS}
for s, lab in (('lookup', 'bảng tra (bài)'), ('LF', 'LF bảng tra + lọc'), ('FV', 'FV FM2, đông người -> Voronoi'),
               ('DL', 'DL bảng tra học từ dev (từng bản đồ; dev = trong mẫu)'), ('DLg', 'DLg bảng tra học từ dev gộp'),
               ('always FM2', 'luôn FM2')):
    L.append(f'| {lab} | ' + ' / '.join(f'{res[t][s][0]:.3f}' for t in TAGS) + ' | '
             + ' | '.join(fmt(res[t]['H1.2'] - res[t][s]) for t in TAGS) + ' |')
L.append('')
L += ['Theo bản đồ (mô tả, hold và new):', '', '| bản đồ | tập | H1.2 | LF | FV | DL | DLg | luôn FM2 |', '|---|---|---|---|---|---|---|---|']
for m in SETS:
    for t in ('hold', 'new'):
        a = arrs[(m, t)]
        g = gaps_boot(a, a.values(), np.ones((1, a.n)), ['H1.2', 'LF', 'FV', 'DL', 'DLg', 'always FM2'])
        L.append(f'| {m} | {t} | ' + ' | '.join(f'{g[s][0]:.3f}' for s in ['H1.2', 'LF', 'FV', 'DL', 'DLg', 'always FM2']) + ' |')
L.append('')

# A3
L += ['## A3. Thước đo hàng dễ đổ', '']
for s2 in ('acc_rms', 'acc_p95', 'jerk_rms'):
    res = {t: pooled_gaps(t, s2=s2) for t in TAGS}
    L += [f'### S2 = {s2}' + (' (gốc)' if s2 == 'acc_rms' else ''), '', '| so sánh | dev | hold | new |', '|---|---|---|---|']
    for name, a_, b_ in COMP + [('H1.2 − luôn Theta*', 'H1.2', 'always ThetaStar')]:
        L.append(f'| {name} | ' + ' | '.join(fmt(res[t][a_] - res[t][b_]) for t in TAGS) + ' |')
    L.append('')
L += ['### Các planner có phân biệt được ở S2 không (lượt tới đích; TB và hiệu ghép cặp Theta* − FM2 trên cặp cả hai tới đích)', '',
      '| thước đo | bản đồ | A* | Theta* | FM2 | Voronoi | Theta* − FM2 [95%] | (hiệu)/TB FM2 |', '|---|---|---|---|---|---|---|---|']
rng2 = np.random.default_rng(SEED)
for col in ('acc_rms', 'acc_p95', 'jerk_rms'):
    for m in SETS:
        raw = np.vstack([arrs[(m, t)].raw[col] for t in TAGS])
        ok = np.vstack([arrs[(m, t)].ok for t in TAGS])
        mus = [np.nanmean(np.where(ok[:, j], raw[:, j], np.nan)) for j in range(4)]
        both = ok[:, 1] & ok[:, 2] & ~np.isnan(raw[:, 1]) & ~np.isnan(raw[:, 2])
        dif = raw[both, 1] - raw[both, 2]
        bs = [dif[rng2.integers(len(dif), size=len(dif))].mean() for _ in range(B)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        L.append(f'| {col} | {m} | ' + ' | '.join(f'{x:.3f}' for x in mus)
                 + f' | {dif.mean():+.4f} [{lo:+.4f}; {hi:+.4f}] | {dif.mean() / mus[2] * 100:+.1f}% |')
text = '\n'.join(L) + '\n'
OUT.write_text(text, encoding='utf-8')
print(text)
