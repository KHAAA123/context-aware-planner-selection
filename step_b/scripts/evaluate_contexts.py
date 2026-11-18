#!/usr/bin/env python3
"""Đánh giá bộ chọn theo bối cảnh trên kết quả CHẠY THẬT của Bước B (outcomes.csv).

Với giao thức "lập đường một lần" trong môi trường tĩnh, kết quả của bộ chọn trên một cặp = kết quả của planner
nó chọn. Bộ chọn chỉ thấy chỉ số của ĐƯỜNG ĐÃ VẠCH (L, d_min, d_mean, n_turn); ta chấm bằng KẾT QUẢ CHẠY THẬT,
mỗi bối cảnh một thước đo (đặt trước khi xem kết quả):
  S1 khẩn cấp   : time_s            (nhỏ hơn tốt hơn)
  S2 hàng dễ đổ : acc_rms           (gia tốc ngang trên khay, nhỏ hơn tốt hơn)
  S3 đông người : exec_clr_mean_m   (khoảng hở thật trung bình, lớn hơn tốt hơn)
  S0 bình thường: trung bình 3 thước đo trên, mỗi thước chuẩn hoá min-max trong cặp (lớn hơn tốt hơn)
Lượt thất bại (success = 0) nhận giá trị tệ nhất của cặp đó (thời gian: gấp đôi lâu nhất).

Chiến lược so sánh: luôn A*, luôn ThetaStar, luôn FM2, luôn Voronoi; bộ chọn trọng số cố định (S0); bộ chọn theo
bối cảnh H1 (chuẩn hoá minmax = chính, vector = độ nhạy); oracle (tốt nhất trong 3 ứng viên, biết trước kết quả).
    python3 step_b/scripts/evaluate_contexts.py --results step_b/results_pilot
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'step_a_screening' / 'scripts'))
from common import GridMap  # noqa: E402
from context_selector import ContextSelector  # noqa: E402
from h1_1 import SuccessModel  # noqa: E402
from h1_1 import rows as h11_rows  # noqa: E402

CONTEXTS = {'S0 bình thường': (0, 0, 0), 'S1 khẩn cấp': (1, 0, 0), 'S2 hàng dễ đổ': (0, 1, 0), 'S3 đông người': (0, 0, 1)}
OUTCOME = {'S1 khẩn cấp': ('time_s', False), 'S2 hàng dễ đổ': ('acc_rms', False),
           'S3 đông người': ('exec_clr_mean_m', True)}
ALL = ['AStar', 'ThetaStar', 'FM2', 'Voronoi']
# Baseline bảng tra: mỗi tình huống neo dùng planner vô địch tiêu chí chính của nó ở Bước A
# (L → ThetaStar, d_mean → Voronoi, n_turn → FM2 (Hybrid không thuộc bộ ba), bình thường → FM2 thoả hiệp).
LOOKUP = {'S0': 'FM2', 'S1': 'ThetaStar', 'S2': 'FM2', 'S3': 'Voronoi'}
TIE_ORDER = ['S1', 'S3', 'S2', 'S0']          # hoà độ kích hoạt: khẩn trước, rồi đông người, dễ đổ, bình thường


def activations(u, f, rho):
    return {'S0': min(1 - u, 1 - f, 1 - rho), 'S1': u, 'S2': f, 'S3': rho}


def dominant(u, f, rho):
    a = activations(u, f, rho)
    m = max(a.values())
    return next(k for k in TIE_ORDER if abs(a[k] - m) < 1e-9)


def penalize(g, col, higher):
    """Lượt thất bại nhận giá trị tệ nhất của cặp.

    Sửa sau đăng ký trước (2026-10-22, ghi trong GHI_NHO mục 3f): cặp mà KHÔNG planner nào thành công thì mọi lượt
    nhận cùng giá trị tệ nhất trong các lượt có số liệu (cặp trung tính) - bản đăng ký để nguyên giá trị thô và để NaN
    ở lượt không vạch được đường, làm NaN lan sang bảng khoảng cách chuẩn hoá."""
    v = g[col].astype(float).copy()
    ok = g.success == 1
    ref = v[ok] if ok.any() else v.dropna()
    if len(ref):
        worst = ref.min() if higher else (ref.max() * (2 if col == 'time_s' else 1))
        v[~ok] = worst
    return v


def context_scores(df):
    """Bảng (pair, planner) -> giá trị thước đo của từng bối cảnh (đã phạt thất bại)."""
    out = []
    for pid, g in df.groupby('pair_id'):
        g = g.set_index('planner')
        row = {}
        for ctx, (col, hi) in OUTCOME.items():
            row[ctx] = penalize(g.reset_index(), col, hi).values
        # S0: trung bình 3 thước đo chuẩn hoá min-max trong cặp (1 = tốt nhất)
        comp = np.zeros(len(g))
        for ctx, (col, hi) in OUTCOME.items():
            v = row[ctx]
            span = v.max() - v.min()
            r = (v - v.min()) / span if span > 0 else np.ones_like(v)
            comp += r if hi else 1 - r
        row['S0 bình thường'] = comp / len(OUTCOME)
        for i, p in enumerate(g.index):
            out.append({'pair_id': pid, 'planner': p, **{k: row[k][i] for k in row}})
    return pd.DataFrame(out).set_index(['pair_id', 'planner'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--calib', default=None,
                    help='thư mục phát triển của bản đồ để hiệu chuẩn P̂ -> thêm H1.1, H1-P (PREREG_H1_1.md)')
    ap.add_argument('--map', default=str(Path(__file__).resolve().parents[2] / 'step_a_screening' / 'maps' / 'hospital.yaml'),
                    help='bản đồ thí nghiệm (mặc định bản đồ 1) để loại cặp không hợp lệ')
    args = ap.parse_args()
    res = Path(args.results)
    df = pd.read_csv(res / 'outcomes.csv')
    pairs = sorted(set(df.pair_id))
    # cặp không hợp lệ trên bản đồ hiện tại (điểm đi/đến cách vật cản < d_safe, vd. nằm trên vùng không có sàn)
    gm = GridMap(args.map)
    pr = pd.read_csv(res / 'pairs_H.csv').set_index('pair_id')
    sel0 = ContextSelector()
    invalid = [p for p in pairs if min(gm.clearance(pr.loc[p, 'sx'], pr.loc[p, 'sy'])[0],
                                       gm.clearance(pr.loc[p, 'gx'], pr.loc[p, 'gy'])[0]) < sel0.d_safe]
    full = [p for p in pairs if p not in invalid and set(ALL) <= set(df[df.pair_id == p].planner)]
    missing = [p for p in pairs if p not in invalid and p not in full]
    df = df[df.pair_id.isin(full)]
    sc = context_scores(df)
    sel = ContextSelector()
    sel_vec = ContextSelector()
    sel_vec.norm = 'vector'
    sel_d40 = ContextSelector()      # phân tích phụ H1-d40 (GHI_NHO mục 3i): lọc cứng d_min >= 0,40 m
    sel_d40.d_safe = 0.40
    model = SuccessModel(args.calib) if args.calib else None   # H1.1, H1-P (PREREG_H1_1.md)
    planned = df.set_index(['pair_id', 'planner'])
    cands = sel.candidates
    has_k = 'K' in df.columns         # phân tích phụ H1-K (GHI_NHO mục 3g): tiêu chí thứ ba = K thay cho n_turn

    def rows_k(pid):
        return {p: {'L': planned.loc[(pid, p), 'L'], 'd_min': planned.loc[(pid, p), 'd_min'],
                    'd_mean': planned.loc[(pid, p), 'd_mean'], 'n_turn': planned.loc[(pid, p), 'K']} for p in cands}

    lines = [f'# Đánh giá bộ chọn trên kết quả chạy thật ({len(full)} cặp đủ 4 planner)', '',
             f'Loại: cặp không hợp lệ trên bản đồ hiện tại {invalid}; cặp chưa đủ 4 planner {missing}.', '',
             'Thước đo: S1 thời gian (s, ↓); S2 gia tốc ngang RMS trên khay (m/s², ↓); S3 khoảng hở thật trung bình '
             '(m, ↑); S0 điểm tổng hợp 0–1 (↑). Lượt thất bại nhận giá trị tệ nhất của cặp.', '']
    summary = []
    choice_log = []
    regret_rows = []
    for ctx, c in CONTEXTS.items():
        hi = True if ctx == 'S0 bình thường' else OUTCOME[ctx][1]
        strat = {f'luôn {p}': {} for p in ALL}
        strat.update({'bảng tra (bối cảnh → planner)': {}, 'bộ chọn cố định (S0)': {}, 'bộ chọn H1 (minmax)': {},
                      'bộ chọn H1 (vector)': {}, 'oracle (3 ứng viên)': {}})
        if has_k:
            strat['H1-K (phân tích phụ)'] = {}
        strat['H1-d40 (phân tích phụ)'] = {}
        if model is not None:
            strat['H1.1 (L/P̂ + K)'] = {}
            strat['H1-P (L/P̂)'] = {}
        for pid in full:
            rows = {p: {k: planned.loc[(pid, p), k] for k in ['L', 'd_min', 'd_mean', 'n_turn']} for p in cands}
            val = {p: sc.loc[(pid, p), ctx] for p in ALL}
            for p in ALL:
                strat[f'luôn {p}'][pid] = val[p]
            ch_fixed = sel.select(rows, 0, 0, 0)['chosen']
            ch_h1 = sel.select(rows, *c)['chosen']
            ch_vec = sel_vec.select(rows, *c)['chosen']
            best = (max if hi else min)(cands, key=lambda p: val[p])
            strat['bảng tra (bối cảnh → planner)'][pid] = val[LOOKUP[dominant(*c)]]
            strat['bộ chọn cố định (S0)'][pid] = val[ch_fixed]
            strat['bộ chọn H1 (minmax)'][pid] = val[ch_h1]
            strat['bộ chọn H1 (vector)'][pid] = val[ch_vec]
            strat['oracle (3 ứng viên)'][pid] = val[best]
            if has_k:
                strat['H1-K (phân tích phụ)'][pid] = val[sel.select(rows_k(pid), *c)['chosen']]
            strat['H1-d40 (phân tích phụ)'][pid] = val[sel_d40.select(rows, *c)['chosen']]
            if model is not None:
                strat['H1.1 (L/P̂ + K)'][pid] = val[sel.select(h11_rows(planned, pid, cands, model, True), *c)['chosen']]
                strat['H1-P (L/P̂)'][pid] = val[sel.select(h11_rows(planned, pid, cands, model, False), *c)['chosen']]
            choice_log.append({'context': ctx, 'pair_id': pid, 'H1': ch_h1, 'H1_vector': ch_vec, 'fixed': ch_fixed,
                               'oracle': best})
        mean = {k: np.mean(list(v.values())) for k, v in strat.items()}
        singles = {k: mean[k] for k in mean if k.startswith('luôn ') and k != 'luôn AStar'}
        best_single = (max if hi else min)(singles, key=singles.get)
        def cmp(other, a='bộ chọn H1 (minmax)', alternative='two-sided'):
            d = np.array([strat[a][p] - strat[other][p] for p in full])
            pv = stats.wilcoxon(d, zero_method='zsplit', alternative=alternative).pvalue if np.any(d != 0) else 1.0
            better = np.mean(d > 1e-9) if hi else np.mean(d < -1e-9)
            worse = np.mean(d < -1e-9) if hi else np.mean(d > 1e-9)
            return f'{np.mean(d):+.4f} (tốt hơn ở {better:.0%} cặp, kém ở {worse:.0%}; Wilcoxon p = {pv:.2g})'
        lg = pd.DataFrame([x for x in choice_log if x['context'] == ctx])
        share = lg.H1.value_counts(normalize=True)
        lines += [f'## {ctx} ({"↑" if hi else "↓"})', '', '| chiến lược | trung bình |', '|---|---|']
        lines += [f'| {k} | {v:.4f} |' for k, v in mean.items()]
        lines += ['', f'- Planner đơn tốt nhất ở bối cảnh này (trong 3 ứng viên): **{best_single}**.',
                  f'- H1 − bộ chọn cố định: {cmp("bộ chọn cố định (S0)")}',
                  f'- H1 − luôn FM2: {cmp("luôn FM2")}',
                  f'- H1 − {best_single}: {cmp(best_single)}',
                  f'- H1 − oracle: {cmp("oracle (3 ứng viên)")}',
                  '- H1 chọn: ' + ', '.join(f'{p} {share.get(p, 0):.0%}' for p in cands) +
                  f'; trùng oracle ở {np.mean(lg.H1 == lg.oracle):.0%} cặp.']
        if has_k:   # phân tích phụ đăng ký trước (mục 3g): một phía "H1-K tốt hơn H1"
            lines.append(f'- (phụ) H1-K − H1: {cmp("bộ chọn H1 (minmax)", a="H1-K (phân tích phụ)", alternative="greater" if hi else "less")}'
                         ' (p một phía: H1-K tốt hơn)')
        lines.append(f'- (phụ) H1-d40 − H1: {cmp("bộ chọn H1 (minmax)", a="H1-d40 (phân tích phụ)", alternative="greater" if hi else "less")}'
                     ' (p một phía: H1-d40 tốt hơn)')
        if model is not None:
            lines.append(f'- (H1.1) H1.1 − H1: {cmp("bộ chọn H1 (minmax)", a="H1.1 (L/P̂ + K)", alternative="greater" if hi else "less")}'
                         ' (p một phía: H1.1 tốt hơn)')
        lines.append('')
        summary.append({'bối cảnh': ctx, 'planner đơn tốt nhất': best_single, 'H1 trùng oracle': np.mean(lg.H1 == lg.oracle)})
        # khoảng cách chuẩn hoá tới oracle: 0 = bằng oracle, 1 = bằng chiến lược "luôn một planner" tệ nhất
        worst = (min if hi else max)(mean[k] for k in mean if k.startswith('luôn ') and not np.isnan(mean[k]))
        den = abs(mean['oracle (3 ứng viên)'] - worst)
        regret_rows.append({k: abs(mean['oracle (3 ứng viên)'] - v) / den if den > 0 else 0.0 for k, v in mean.items()})
    # ---- Bối cảnh trộn: lưới u, f, rho ∈ {0, 0.5, 1} (27 bối cảnh, đặt trước khi chạy) ----
    # Thước đo trộn của một cặp = sum(alpha_k * điểm chuẩn hoá của bối cảnh k) / sum(alpha_k), điểm chuẩn hoá min-max
    # trong cặp (1 = tốt nhất trong 4 planner), S0 dùng điểm tổng hợp của nó.
    norm = {}
    for ctx in CONTEXTS:
        hi_c = True if ctx == 'S0 bình thường' else OUTCOME[ctx][1]
        for pid in full:
            v = np.array([sc.loc[(pid, p), ctx] for p in ALL])
            span = v.max() - v.min()
            r = (v - v.min()) / span if span > 0 else np.ones_like(v)
            norm[(ctx, pid)] = dict(zip(ALL, r if hi_c else 1 - r))
    key = dict(zip(['S0', 'S1', 'S2', 'S3'], CONTEXTS))
    grid = [(u, f, r) for u in (0, 0.5, 1) for f in (0, 0.5, 1) for r in (0, 0.5, 1)]
    mix_rows = []
    for c in grid:
        a = activations(*c)
        tot = sum(a.values())
        names = [f'luôn {p}' for p in ALL] + ['bảng tra (bối cảnh → planner)', 'bộ chọn cố định (S0)',
                                               'bộ chọn H1 (minmax)', 'bộ chọn H1 (vector)', 'oracle (3 ứng viên)']
        if has_k:
            names.append('H1-K (phân tích phụ)')
        names.append('H1-d40 (phân tích phụ)')
        if model is not None:
            names += ['H1.1 (L/P̂ + K)', 'H1-P (L/P̂)']
        acc = {n: [] for n in names}
        for pid in full:
            score = {p: sum(a[k] * norm[(key[k], pid)][p] for k in a) / tot for p in ALL}
            rows = {p: {k: planned.loc[(pid, p), k] for k in ['L', 'd_min', 'd_mean', 'n_turn']} for p in cands}
            for p in ALL:
                acc[f'luôn {p}'].append(score[p])
            acc['bảng tra (bối cảnh → planner)'].append(score[LOOKUP[dominant(*c)]])
            acc['bộ chọn cố định (S0)'].append(score[sel.select(rows, 0, 0, 0)['chosen']])
            acc['bộ chọn H1 (minmax)'].append(score[sel.select(rows, *c)['chosen']])
            acc['bộ chọn H1 (vector)'].append(score[sel_vec.select(rows, *c)['chosen']])
            acc['oracle (3 ứng viên)'].append(max(score[p] for p in cands))
            if has_k:
                acc['H1-K (phân tích phụ)'].append(score[sel.select(rows_k(pid), *c)['chosen']])
            acc['H1-d40 (phân tích phụ)'].append(score[sel_d40.select(rows, *c)['chosen']])
            if model is not None:
                acc['H1.1 (L/P̂ + K)'].append(score[sel.select(h11_rows(planned, pid, cands, model, True), *c)['chosen']])
                acc['H1-P (L/P̂)'].append(score[sel.select(h11_rows(planned, pid, cands, model, False), *c)['chosen']])
        mix_rows.append({'u': c[0], 'f': c[1], 'rho': c[2], **{n: np.mean(v) for n, v in acc.items()},
                         **{f'_pairs_{n}': v for n, v in acc.items()}})
    mix = pd.DataFrame(mix_rows)
    cols = [c for c in mix.columns if not c.startswith('_') and c not in ('u', 'f', 'rho')]
    lines += ['## Bối cảnh trộn (lưới u, f, rho ∈ {0; 0,5; 1}, 27 bối cảnh)', '',
              'Điểm trộn 0–1 (lớn hơn tốt hơn), trung bình trên các cặp rồi trên 27 bối cảnh; cột cuối: số bối cảnh mà '
              'chiến lược đạt điểm cao nhất (không tính oracle).', '', '| chiến lược | điểm trung bình | thắng |',
              '|---|---|---|']
    nonor = [c for c in cols if c not in ('oracle (3 ứng viên)', 'H1-K (phân tích phụ)', 'H1-d40 (phân tích phụ)',
                                          'H1.1 (L/P̂ + K)', 'H1-P (L/P̂)')]   # số lần thắng: chỉ phân tích chính
    wins = mix[nonor].idxmax(axis=1).value_counts()
    for c in cols:
        lines.append(f'| {c} | {mix[c].mean():.4f} | {wins.get(c, 0) if c in nonor else "-"} |')
    # kiểm định: H1 so với bảng tra, gộp mọi (bối cảnh, cặp)
    d = np.concatenate([np.array(r['_pairs_bộ chọn H1 (minmax)']) - np.array(r['_pairs_bảng tra (bối cảnh → planner)'])
                        for r in mix_rows])
    pv = stats.wilcoxon(d, zero_method='zsplit').pvalue if np.any(d != 0) else 1.0
    lines += ['', f'- H1 − bảng tra trên mọi (bối cảnh, cặp): trung bình {d.mean():+.4f}, H1 tốt hơn ở '
              f'{np.mean(d > 1e-9):.0%}, kém ở {np.mean(d < -1e-9):.0%}; Wilcoxon p = {pv:.2g} '
              '(các (bối cảnh, cặp) không độc lập: p chỉ để tham khảo).', '']
    mix[['u', 'f', 'rho'] + cols].to_csv(res / 'mixed_contexts.csv', index=False)
    reg = pd.DataFrame(regret_rows, index=list(CONTEXTS))
    lines += ['## Tổng hợp khi nhiệm vụ xen kẽ 4 bối cảnh', '',
              'Khoảng cách chuẩn hoá tới oracle trong từng bối cảnh (0 = bằng oracle, 1 = bằng planner đơn tệ nhất), '
              'và trung bình 4 bối cảnh (nhỏ hơn tốt hơn).', '',
              '| chiến lược | ' + ' | '.join(reg.index) + ' | **trung bình** |', '|---|' + '---|' * (len(reg.index) + 1)]
    for k in reg.columns:
        lines.append(f'| {k} | ' + ' | '.join(f'{reg.loc[c, k]:.3f}' for c in reg.index) + f' | **{reg[k].mean():.3f}** |')
    lines.append('')
    pd.DataFrame(choice_log).to_csv(res / 'selector_choices.csv', index=False)
    out = res / 'evaluation.md'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
