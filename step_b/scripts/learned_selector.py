#!/usr/bin/env python3
"""G3 (PREREG_ngoai_tuyen.md): bộ chọn học có giám sát làm mốc cho H1.

Mỗi bối cảnh neo một mô hình hồi quy điểm chuẩn hoá trong cặp r_k(ứng viên) từ đặc trưng đường vạch; chọn ứng viên có
r̂_k lớn nhất (bối cảnh trộn: tổng trọng số theo độ kích hoạt). Kiểm chéo (i) bỏ một bản đồ, (ii) phát triển -> độc lập.
    python3 step_b/scripts/learned_selector.py --out bao_cao_3_ban_do/G3_bo_chon_hoc_may.md
"""
import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from offline_data import ALL, CTX, LOOKUP, P, MapData, activations, dominant

N_BOOT, SEED = 2000, 2026
MODELS = {
    'ML (GBR)': lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                      min_samples_leaf=20, random_state=2026),
    'ML (Ridge)': lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
}


def features(d):
    """(n × 3 ứng viên, 13 đặc trưng): tuyệt đối, tương đối trong cặp, mã planner."""
    F = d.F                                            # (n, 3, [L, d_min, d_mean, n_turn, K])
    rel = np.stack([F[:, :, 0] / F[:, :, 0].min(1, keepdims=True),
                    F[:, :, 1] - F[:, :, 1].max(1, keepdims=True),
                    F[:, :, 2] - F[:, :, 2].max(1, keepdims=True),
                    F[:, :, 3] - F[:, :, 3].min(1, keepdims=True),
                    F[:, :, 4] - F[:, :, 4].min(1, keepdims=True)], axis=2)
    onehot = np.broadcast_to(np.eye(3), (len(d), 3, 3))
    return np.concatenate([F, rel, onehot], axis=2).reshape(len(d) * 3, -1)


def targets(d, c):
    return d.R[c][:, d.ci].reshape(-1)


def fit_predict(train, test, make):
    """{ctx: r̂ (n_test, 3)} — mô hình học trên các tập train (danh sách MapData)."""
    X = np.vstack([features(t) for t in train])
    Xt = features(test)
    out = {}
    for c in CTX:
        model = make().fit(X, np.concatenate([targets(t, c) for t in train]))
        out[c] = model.predict(Xt).reshape(len(test), 3)
    return out


def evaluate(test, pred, rng):
    ch = test.anchor_choices()
    ml = {c: np.array(test.ci)[pred[c].argmax(1)] for c in CTX}
    ch['ML'] = ml
    g = test.gaps(ch)
    n = len(test)
    boot = []
    for _ in range(N_BOOT):
        idx = rng.integers(n, size=n)
        gb = test.gaps(ch, idx)
        boot.append(gb['ML'] - gb['H1'])
    lo, hi = np.percentile(boot, [2.5, 97.5])

    def ml_mixed(ctx3):
        a = activations(*ctx3)
        s = sum(a[k] * pred[c] for k, c in zip(['S0', 'S1', 'S2', 'S3'], CTX)) / sum(a.values())
        return np.array(test.ci)[s.argmax(1)]
    mix = {'ML': test.mixed(ml_mixed), 'H1': test.mixed(lambda c3: test.choose_h1(None, c3)),
           'bảng tra': test.mixed(lambda c3: np.full(n, ALL.index(LOOKUP[dominant(*c3)]))),
           'luôn FM2': test.mixed(lambda c3: np.full(n, ALL.index('FM2')))}
    return g, (g['ML'] - g['H1'], lo, hi), mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    full = {m: MapData(m) for m in (1, 2, 3)}
    dev = {m: MapData(m, ('dev',)) for m in (1, 2, 3)}
    hold = {m: MapData(m, ('hold',)) for m in (1, 2, 3)}
    schemes = [(f'(i) bỏ bản đồ {m}: học trên bản đồ {", ".join(str(k) for k in full if k != m)}, thử trên bản đồ {m}',
                [full[k] for k in full if k != m], full[m]) for m in full]
    schemes += [(f'(ii) bản đồ {m}: học trên tập phát triển, thử trên tập độc lập', [dev[m]], hold[m]) for m in full]
    lines = ['# G3. Bộ chọn học có giám sát so với H1', '',
             'Khoảng cách tới oracle TB 4 bối cảnh trên tập thử (nhỏ hơn tốt hơn); điểm TB 27 bối cảnh trộn (lớn hơn tốt hơn); '
             f'hiệu ML − H1 kèm khoảng 95% bootstrap theo cặp ({N_BOOT} mẫu; âm = ML tốt hơn).', '']
    for mname, make in MODELS.items():
        lines += [f'## {mname}', '',
                  '| kiểm chéo | cặp thử | ML | H1 | bảng tra | luôn FM2 | ML − H1 [95%] | trộn: ML / H1 / bảng tra / FM2 |',
                  '|---|---|---|---|---|---|---|---|']
        for label, train, test in schemes:
            g, (dlt, lo, hi), mix = evaluate(test, fit_predict(train, test, make), rng)
            lines.append(f'| {label} | {len(test)} | {g["ML"]:.3f} | {g["H1"]:.3f} | {g["bảng tra"]:.3f} | '
                         f'{g["luôn FM2"]:.3f} | {dlt:+.3f} [{lo:+.3f}; {hi:+.3f}] | '
                         f'{mix["ML"]:.3f} / {mix["H1"]:.3f} / {mix["bảng tra"]:.3f} / {mix["luôn FM2"]:.3f} |')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    if args.out:
        (P / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
