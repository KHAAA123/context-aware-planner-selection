"""B2 — THĂM DÒ (không định trước, lập SAU khi xem kết quả B2 ngày 08/11): cận trên lạc quan của "một FM2 chỉnh chi phí
theo bối cảnh".

Câu hỏi: nếu độ bão hoà s của FM2 được chọn TỐT NHẤT có thể cho từng (bản đồ, bối cảnh neo) — chọn ngay trên chính dữ liệu
seed 2030 dùng để đánh giá (trong mẫu, lạc quan) — thì một planner chỉnh chi phí có đuổi kịp H1.3 không?
Các s có sẵn (đã chạy): bản đồ 1 {0,4; 1,0; 3,0}; bản đồ 2 {1,0; 3,0}; bản đồ 3 {0,4; 1,0; 2,5}. Lưới hữu hạn -> đây vẫn
chỉ là cận trên trên lưới đó.
  CW-best   : s tốt nhất theo từng (bản đồ, bối cảnh), lọc d_min như CW-FM2 (đường không qua lọc -> FM2 gốc).
  CW-best1  : một s tốt nhất cho mỗi bản đồ (mọi bối cảnh).
Bootstrap phân tầng theo bản đồ (10 000 mẫu, seed 2030) CHỌN LẠI s trong từng mẫu (tính cả phần lạc quan do chọn).
Khoảng cách có dấu như test_b2.py.
    docker exec -w /home/kha/hospital_delivery_robot/step_b/scripts hospital_nav \
        python3 ../../analysis/b2_can_tren.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'step_b' / 'scripts'))
from evaluate_contexts import CONTEXTS  # noqa: E402
from offline_data import higher_better  # noqa: E402
from test_b2 import extended, pname  # noqa: E402
from test_h1_3 import N_BOOT, SEED, build, ci  # noqa: E402

S_AVAIL = {1: [0.4, 1.0, 3.0], 2: [1.0, 3.0], 3: [0.4, 1.0, 2.5]}
OUT = Path(__file__).resolve().parent / 'KET_QUA_B2_CAN_TREN.md'


def terms(V, cols, cand_cols, choice_cols_by_ctx, idx):
    """Khoảng cách có dấu theo từng bối cảnh (chưa chia 4) cho lựa chọn dạng mảng cột theo cặp."""
    n = np.arange(len(idx))
    out = {}
    for c in CONTEXTS:
        v = V[c][idx]
        vc = v[:, cand_cols]
        hi = higher_better(c)
        o = v[n, np.array(cand_cols)[vc.argmax(1) if hi else vc.argmin(1)]].mean()
        singles = v[:, :4].mean(0)
        den = abs(o - (singles.min() if hi else singles.max()))
        mu = v[n, choice_cols_by_ctx[c][idx]].mean()
        out[c] = (((o - mu) if hi else (mu - o)) / den) if den > 0 else 0.0
    return out


def main():
    sets = []
    info = []
    for m in (1, 2, 3):
        d, ch, _ = build(m, 'h13')
        cols, V, dmin = extended(m, 'h13', d, False)
        base, safe, n = cols.index('FM2'), d.sel.d_safe, len(d)
        cand_cols = [cols.index(p) for p in d.cands]
        per_s = {}
        for s in S_AVAIL[m]:
            j = cols.index(pname(s))
            a = np.full(n, j)
            fb = (~(dmin[:, j] >= safe)) & (dmin[:, base] >= safe) if j != base else np.zeros(n, bool)
            a[fb] = base
            per_s[s] = a
        h13 = ch['H1.3']
        sets.append((d, V, cols, cand_cols, per_s, h13, ch['luôn FM2']))
        info.append(f'- Bản đồ {m}: {n} cặp; s có sẵn {S_AVAIL[m]}')

    def evaluate(idx_list):
        res = []
        for (d, V, cols, cc, per_s, h13, fm2), idx in zip(sets, idx_list):
            t_s = {s: terms(V, cols, cc, {c: a for c in CONTEXTS}, idx) for s, a in per_s.items()}
            best = {c: min(t_s, key=lambda s: t_s[s][c]) for c in CONTEXTS}
            cwb = sum(t_s[best[c]][c] for c in CONTEXTS) / len(CONTEXTS)
            tot = {s: sum(t_s[s].values()) / len(CONTEXTS) for s in t_s}
            s1 = min(tot, key=tot.get)
            th = terms(V, cols, cc, h13, idx)
            tf = terms(V, cols, cc, fm2, idx)
            res.append((sum(th.values()) / 4, cwb, tot[s1], sum(tf.values()) / 4, best, s1))
        return res

    full = evaluate([np.arange(len(s[0])) for s in sets])
    rng = np.random.default_rng(SEED)
    G = np.zeros((N_BOOT + 1, 3, 4))
    G[0] = [r[:4] for r in full]
    for b in range(1, N_BOOT + 1):
        idx = [rng.integers(len(s[0]), size=len(s[0])) for s in sets]
        G[b] = [r[:4] for r in evaluate(idx)]
    names = ['H1.3', 'CW-best', 'CW-best1', 'luôn FM2']
    L = ['# B2 — THĂM DÒ: cận trên lạc quan của FM2 chỉnh chi phí theo bối cảnh (KHÔNG định trước)', '',
         'Lập sau khi xem kết quả B2 (08/11). s chọn trong mẫu trên chính cặp seed 2030; bootstrap phân tầng theo bản đồ, '
         f'{N_BOOT} mẫu, seed {SEED}, chọn lại s trong từng mẫu. Khoảng cách có dấu, nhỏ hơn là tốt hơn.', ''] + info
    L += ['', '## s được chọn (trên toàn bộ cặp)', '', '| bản đồ | ' + ' | '.join(CONTEXTS) + ' | một s cho cả bản đồ |',
          '|---' * (len(CONTEXTS) + 2) + '|']
    for m, r in zip((1, 2, 3), full):
        L.append(f'| {m} | ' + ' | '.join(str(r[4][c]) for c in CONTEXTS) + f' | {r[5]} |')
    L += ['', '## Khoảng cách theo bản đồ', '', '| chiến lược | bản đồ 1 | bản đồ 2 | bản đồ 3 | TB |', '|---|---|---|---|---|']
    for k, nm in enumerate(names):
        L.append(f'| {nm} | ' + ' | '.join(f'{G[0, i, k]:+.3f}' for i in range(3)) + f' | {G[0, :, k].mean():+.3f} |')
    L += ['', '## Hiệu (TB 3 bản đồ) [95%]', '', '| so sánh | ước lượng | khoảng 95% |', '|---|---|---|']
    for a, b in ((0, 1), (0, 2), (1, 3)):
        e, lo, hi = ci((G[:, :, a] - G[:, :, b]).mean(1))
        L.append(f'| {names[a]} − {names[b]} | {e:+.3f} | [{lo:+.3f}; {hi:+.3f}] |')
    L += ['', '| hiệu H1.3 − CW-best theo bản đồ [95%] | bản đồ 1 | bản đồ 2 | bản đồ 3 |', '|---|---|---|---|']
    row = []
    for i in range(3):
        e, lo, hi = ci(G[:, i, 0] - G[:, i, 1])
        row.append(f'{e:+.3f} [{lo:+.3f}; {hi:+.3f}]')
    L.append('| H1.3 − CW-best | ' + ' | '.join(row) + ' |')
    text = '\n'.join(L) + '\n'
    OUT.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
