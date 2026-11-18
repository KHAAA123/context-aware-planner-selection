#!/usr/bin/env python3
"""Hướng 1 — bước 0 theo analysis/KE_HOACH_HUONG1_B0.md (THĂM DÒ, dữ liệu đã thấy, không phải kiểm định).

Q1 cơ chế hỏng (ghép stack.log theo thứ tự lần gửi FollowPath); Q2 vị trí hỏng (như A4); Q3 dư địa của việc đổi planner (thô trên
h13 ∪ 2b; sau khi trừ nhiễu trên B5); Q4 dự báo hỏng từ hình học (d_min so với thêm đặc trưng cơ chế); luật chọn khung bài.
    docker exec -w /home/kha/hospital_delivery_robot hospital_nav python3 analysis/huong1_b0.py \
        --out bao_cao_3_ban_do/huong1_b0_co_che.md
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'step_b' / 'scripts'))
sys.path.insert(0, str(ROOT / 'step_a_screening' / 'scripts'))
from common import GridMap, params  # noqa: E402
from outcomes import resample  # noqa: E402

MAPY = {1: 'step_a_screening/maps/hospital.yaml', 2: 'map2_clinic/maps/clinic.yaml', 3: 'map3_hospital/maps/hospital3.yaml'}
D = {1: 'step_b', 2: 'map2_clinic', 3: 'map3_hospital'}
TRAIN = {1: ['step_b/results', 'step_b/results_holdout', 'step_b/results_h12'],
         2: ['map2_clinic/results_stepB', 'map2_clinic/results_holdout', 'map2_clinic/results_h12'],
         3: ['map3_hospital/results_stepB', 'map3_hospital/results_holdout', 'map3_hospital/results_h12']}
TEST = ['results_h13', 'results_2b']
ALL = ['AStar', 'ThetaStar', 'FM2', 'Voronoi']
CANDS = ['ThetaStar', 'FM2', 'Voronoi']
PREF = [CANDS.index('FM2'), CANDS.index('ThetaStar'), CANDS.index('Voronoi')]      # thứ tự ưu tiên khi hoà (Q3 ii)
R_NEAR, CLR_NARROW, WIN = 1.0, 0.45, 1.0
STEP = params()['metrics']['resample_step_m']
N_BOOT, SEED_Q3, SEED_Q4, LAM = 2000, 2035, 2036, 1e-3
GAIN_MIN, DAUC_MIN = 0.05, 0.05
GOAL_LINE = 'Received a goal, begin computing control effort'
PAT, COLL, PROG = 'Controller patience exceeded', 'detected collision ahead', 'Failed to make progress'
PLAN0 = re.compile(r'Resulting plan has 0 poses')
MECH = {'k': 'không có đường (no_plan)', 't': 'hết giờ', 'g': 'báo tới đích nhưng lệch > 0,5 m',
        'v': 'RPP "collision ahead" → hết kiên nhẫn', 'p': '"plan has 0 poses" → hết kiên nhẫn',
        'o': 'ngoại lệ khác → hết kiên nhẫn', 'n': 'không tiến (progress checker)', 'x': 'huỷ, không rõ thông báo'}
LOC = ['a gần đích', 'b điểm hẹp nhất của đường', 'c chỗ hẹp khác', 'd khác']
FEATS = ['d_min', 'nar_len', 'n_nar', 'nar_turn', 'L']


# ---------- Q1: ghép log theo thứ tự lần gửi FollowPath ----------
def segments(path):
    lines = path.read_text(errors='replace').splitlines()
    idx = [i for i, ln in enumerate(lines) if GOAL_LINE in ln]
    return [lines[a:b] for a, b in zip(idx, idx[1:] + [len(lines)])]


def part_runs(part):
    runs = pd.read_csv(part / 'runs.csv', dtype=str, keep_default_na=False)
    segs = segments(part / 'stack.log')
    k, out = 0, []
    for r in runs.itertuples():
        seg = None
        if r.status != 'no_plan':
            n = 2 if 'retry' in r.status_note else 1
            seg = segs[k + n - 1]
            k += n
        out.append((int(r.pair_id), r.planner, r.status, seg))
    if k != len(segs):
        raise SystemExit(f'{part}: {k} lần gửi nhưng {len(segs)} đoạn log — dừng, không ghép được')
    return out


def classify_abort(seg):
    ip = next((i for i, ln in enumerate(seg) if PAT in ln), None)
    if ip is None:
        return 'n' if any(PROG in ln for ln in seg) else 'x'
    warns = [ln for ln in seg[:ip] if '[controller_server]' in ln and '[WARN]' in ln
             and 'Aborting handle' not in ln and 'Control loop missed' not in ln]
    if not warns:
        return 'o'
    return 'v' if COLL in warns[-1] else 'p' if PLAN0.search(warns[-1]) else 'o'


# ---------- Q2: vị trí hỏng (như a4_that_bai.py) ----------
def location(gm, npz):
    z = np.load(npz)
    pts, _ = resample(z['path'], STEP)
    clr = gm.clearance(pts[:, 0], pts[:, 1])
    pmin = pts[int(clr.argmin())]
    fin = z['gt'][-1, 1:3] if len(z['gt']) else pts[0]
    d_goal = float(np.hypot(*(fin - z['goal'])))
    d_bot = float(np.hypot(*(fin - pmin)))
    c_fin = float(gm.clearance(fin[0], fin[1])[0])
    near_bot = np.hypot(*(pts - pmin).T) <= R_NEAR
    loc = LOC[0] if d_goal <= R_NEAR else LOC[1] if d_bot <= R_NEAR else LOC[2] if c_fin < CLR_NARROW else LOC[3]
    return {'vitri': loc, 'chance_b': float(near_bot.mean()), 'chance_c': float(((clr < CLR_NARROW) & ~near_bot).mean())}


def d1_table():
    rows = []
    for m in (1, 2, 3):
        gm = GridMap(ROOT / MAPY[m])
        for tag in TEST:
            base = ROOT / D[m] / tag
            oc = pd.read_csv(base / 'outcomes.csv').set_index(['pair_id', 'planner'])
            rn = pd.read_csv(base / 'runs.csv', dtype={'log_file': str}, keep_default_na=False).set_index(['pair_id', 'planner'])
            for part in sorted(base.glob('part[AB]')):
                for pid, pl, status, seg in part_runs(part):
                    succ = int(oc.loc[(pid, pl)].success)
                    row = {'map': m, 'set': tag, 'pair': pid, 'planner': pl, 'status': status, 'success': succ,
                           'n_coll': sum(COLL in ln for ln in seg) if seg else 0}
                    if not succ:
                        row['mech'] = ('k' if status == 'no_plan' else 't' if status == 'timeout' else
                                       'g' if status == 'succeeded' else classify_abort(seg) if status == 'aborted' else 'x')
                        lf = str(rn.loc[(pid, pl)].log_file).strip()
                        if lf:
                            row.update(location(gm, ROOT / lf))
                    rows.append(row)
    return pd.DataFrame(rows)


# ---------- Q3 (ii): dư địa sau khi trừ nhiễu trên B5 ----------
def b5_matrix(m):
    reps = [ROOT / D[m] / 'results_h13', ROOT / D[m] / 'results_b5' / 'rep2', ROOT / D[m] / 'results_b5' / 'rep3']
    S = np.zeros((30, len(CANDS), 3))
    for r, d in enumerate(reps):
        oc = pd.read_csv(d / 'outcomes.csv').set_index(['pair_id', 'planner'])
        for i in range(30):
            for c, pl in enumerate(CANDS):
                S[i, c, r] = oc.loc[(i, pl)].success
    return S


def achievable(S):
    fm2 = CANDS.index('FM2')
    gains, raws = [], []
    for r in range(3):
        tr = [q for q in range(3) if q != r]
        mu = S[:, :, tr].mean(2)
        sel = [S[i, next(c for c in PREF if mu[i, c] == mu[i].max()), r] for i in range(len(S))]
        gains.append(np.mean(sel) - S[:, fm2, r].mean())
        raws.append(S[:, :, r].max(1).mean() - S[:, fm2, r].mean())
    return float(np.mean(gains)), float(np.mean(raws)), float(S[:, fm2, :].mean())


# ---------- Q4: dự báo hỏng từ hình học ----------
def path_feats(gm, npz):
    z = np.load(npz)
    pts, _ = resample(z['path'], STEP)
    clr = gm.clearance(pts[:, 0], pts[:, 1])
    nar = clr < CLR_NARROW
    th = np.unwrap(np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0]))) if len(pts) > 1 else np.zeros(1)
    th = np.r_[th, th[-1]]
    half = max(1, int(round(WIN / 2 / STEP)))
    turn = 0.0
    for i in np.flatnonzero(nar):
        a, b = max(i - half, 0), min(i + half, len(th) - 1)
        turn = max(turn, float(abs(th[b] - th[a])))
    return float(nar.sum() * STEP), int(np.sum(np.diff(np.r_[0, nar.astype(int)]) == 1)), turn


def q4_data(m, dirs):
    gm = GridMap(ROOT / MAPY[m])
    rows = []
    for d in dirs:
        oc = pd.read_csv(ROOT / d / 'outcomes.csv')
        rn = pd.read_csv(ROOT / d / 'runs.csv', dtype={'log_file': str}, keep_default_na=False).set_index(['pair_id', 'planner'])
        for o in oc[oc.planner.isin(CANDS) & oc.d_min.notna()].itertuples():
            lf = str(rn.loc[(o.pair_id, o.planner)].log_file).strip()
            if not lf:
                continue
            nl, nn, tu = path_feats(gm, ROOT / lf)
            rows.append({'set': d, 'pair': o.pair_id, 'planner': o.planner, 'y': int(o.success), 'd_min': o.d_min,
                         'L': o.L, 'nar_len': nl, 'n_nar': nn, 'nar_turn': tu})
    return pd.DataFrame(rows)


def design(df, cols, mu, sd):
    dummies = np.array([(df.planner == p).to_numpy(float) for p in CANDS]).T
    return np.c_[dummies, ((df[cols] - mu[cols]) / sd[cols]).to_numpy(float)]


def fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(200):
        p = 1 / (1 + np.exp(-X @ b))
        H = (X * (p * (1 - p))[:, None]).T @ X + LAM * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - LAM * b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def q4(m, rng):
    tr, te = q4_data(m, TRAIN[m]), q4_data(m, [f'{D[m]}/{t}' for t in TEST])
    mu, sd = tr[FEATS].mean(), tr[FEATS].std().replace(0, 1)
    res = {'n_train': len(tr), 'n_test': len(te)}
    probs = {}
    for name, cols in (('base', ['d_min']), ('mech', FEATS)):
        b = fit(design(tr, cols, mu, sd), tr.y.to_numpy(float))
        p = 1 / (1 + np.exp(-design(te, cols, mu, sd) @ b))
        probs[name] = p
        res[f'auc_{name}'] = roc_auc_score(te.y, p)
        res[f'll_{name}'] = log_loss(te.y, np.clip(p, 1e-3, 1 - 1e-3))
        if name == 'mech':
            res['coef'] = dict(zip(CANDS + cols, np.round(b, 2)))
    cl = te['set'] + ':' + te['pair'].astype(str)
    groups = {g: np.flatnonzero(cl.to_numpy() == g) for g in cl.unique()}
    keys = list(groups)
    y = te.y.to_numpy()
    d = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], probs['mech'][idx]) - roc_auc_score(y[idx], probs['base'][idx]))
    res['dauc'] = res['auc_mech'] - res['auc_base']
    res['dauc_lo'], res['dauc_hi'] = np.percentile(d, [2.5, 97.5])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    df = d1_table()
    df.to_csv(HERE / 'huong1_b0_tung_luot.csv', index=False)
    f = df[df.success == 0]
    L = ['# Hướng 1 — bước 0: cơ chế hỏng, dư địa đổi planner, chọn khung bài (THĂM DÒ; dữ liệu đã thấy; không phải kiểm định)', '',
         'Kế hoạch `analysis/KE_HOACH_HUONG1_B0.md` (khoá trước khi tính). D1 = h13 ∪ 2b (RPP, lập một lần, '
         f'{len(df)} lượt); D2 = B5 (30 cặp × 3 lần); D3 = huấn luyện dev ∪ hold ∪ h12, kiểm h13 ∪ 2b. Bảng từng lượt: '
         '`analysis/huong1_b0_tung_luot.csv`.', '',
         '## Q1. Cơ chế của lượt không tới đích (D1)', '',
         '| bản đồ | planner | lượt hỏng / lượt | ' + ' | '.join(f'({k}) {v}' for k, v in MECH.items()) + ' |',
         '|---' * (3 + len(MECH)) + '|']
    for m in (1, 2, 3):
        for pl in ALL + ['tất cả']:
            g = df[(df['map'] == m) & ((df.planner == pl) if pl != 'tất cả' else True)]
            h = g[g.success == 0]
            L.append(f'| {m} | {pl} | {len(h)} / {len(g)} | '
                     + ' | '.join(f'{100 * (h.mech == k).mean():.0f}%' if len(h) else '—' for k in MECH) + ' |')
    ab = f[f.status == 'aborted']
    L += ['', f'Tất cả 3 bản đồ: {len(f)} lượt hỏng / {len(df)} lượt; trong {len(ab)} lượt aborted: (v) {100 * (ab.mech == "v").mean():.1f}%, '
          f'(p) {100 * (ab.mech == "p").mean():.1f}%, (o) {100 * (ab.mech == "o").mean():.1f}%, (n) {100 * (ab.mech == "n").mean():.1f}%, '
          f'(x) {100 * (ab.mech == "x").mean():.1f}%.', '',
          'Cảnh báo "collision ahead" thoáng qua trong lượt VẪN tới đích (dưới failure_tolerance 0,3 s):', '',
          '| bản đồ | planner | lượt tới đích | có ≥ 1 cảnh báo | TB số dòng cảnh báo / lượt |', '|---|---|---|---|---|']
    for m in (1, 2, 3):
        for pl in ALL:
            s = df[(df['map'] == m) & (df.planner == pl) & (df.success == 1)]
            L.append(f'| {m} | {pl} | {len(s)} | {100 * (s.n_coll > 0).mean():.0f}% | {s.n_coll.mean():.1f} |')
    h = f[f['vitri'].notna()] if 'vitri' in f.columns else f.iloc[0:0]
    L += ['', '## Q2. Vị trí hỏng (D1; như A4) và bảng chéo với cơ chế', '',
          '| bản đồ | lượt hỏng có quỹ đạo | ' + ' | '.join(LOC) + ' | ngẫu nhiên (b) / (c) |', '|---' * (3 + len(LOC)) + '|']
    for m in (1, 2, 3):
        g = h[h['map'] == m]
        L.append(f'| {m} | {len(g)} | ' + ' | '.join(f'{100 * (g["vitri"] == c).mean():.0f}%' for c in LOC)
                 + f' | {100 * g.chance_b.mean():.0f}% / {100 * g.chance_c.mean():.0f}% |')
    L.append(f'| tất cả | {len(h)} | ' + ' | '.join(f'{100 * (h["vitri"] == c).mean():.0f}%' for c in LOC)
             + f' | {100 * h.chance_b.mean():.0f}% / {100 * h.chance_c.mean():.0f}% |')
    L += ['', '| cơ chế \\ vị trí (3 bản đồ) | ' + ' | '.join(LOC) + ' | tổng |', '|---' * (2 + len(LOC)) + '|']
    for k in MECH:
        g = h[h.mech == k]
        if len(g):
            L.append(f'| ({k}) {MECH[k]} | ' + ' | '.join(str(int((g["vitri"] == c).sum())) for c in LOC) + f' | {len(g)} |')
    v = h[h.mech == 'v']
    L += ['', f'Trong lượt (v) có quỹ đạo: tại điểm hẹp (b) hoặc chỗ hẹp khác (c) = '
          f'{100 * v["vitri"].isin(LOC[1:3]).mean():.1f}% ({int(v["vitri"].isin(LOC[1:3]).sum())}/{len(v)}).', '',
          '## Q3. Đổi planner có cứu được không', '', '(i) D1, số thô (3 ứng viên; TB hai tập h13, 2b):', '',
          '| bản đồ | tới đích luôn FM2 | tới đích "tốt nhất trong 3 theo kết quả" | cặp FM2 hỏng | trong đó ứng viên khác tới đích |',
          '|---|---|---|---|---|']
    for m in (1, 2, 3):
        g = df[(df['map'] == m) & df.planner.isin(CANDS)]
        pv = g.pivot_table(index=['set', 'pair'], columns='planner', values='success')
        fm = pv['FM2']
        rescue = int(((fm == 0) & (pv[['ThetaStar', 'Voronoi']].max(1) == 1)).sum())
        L.append(f'| {m} | {fm.mean():.3f} | {pv[CANDS].max(1).mean():.3f} | {int((fm == 0).sum())} | {rescue} |')
    rng = np.random.default_rng(SEED_Q3)
    Ss = {m: b5_matrix(m) for m in (1, 2, 3)}
    est = {m: achievable(Ss[m]) for m in (1, 2, 3)}
    boot = np.zeros((N_BOOT, 3))
    for b in range(N_BOOT):
        for j, m in enumerate((1, 2, 3)):
            boot[b, j] = achievable(Ss[m][rng.integers(30, size=30)])[0]
    L += ['', '(ii) D2 (B5), sau khi trừ nhiễu — chọn theo 2 lần, chấm lần thứ 3, TB 3 cách chia; bootstrap theo cặp '
          f'({N_BOOT} mẫu, seed {SEED_Q3}):', '',
          '| bản đồ | tới đích luôn FM2 (TB 3 lần) | dư địa khả đạt so với FM2 [95%] | mức thô (chọn theo chính lần chấm) |',
          '|---|---|---|---|']
    A = {}
    for j, m in enumerate((1, 2, 3)):
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        A[m] = est[m][0] >= GAIN_MIN and lo > 0
        L.append(f'| {m} | {est[m][2]:.3f} | {est[m][0]:+.3f} [{lo:+.3f}; {hi:+.3f}] | {est[m][1]:+.3f} |')
    pooled = np.mean([est[m][0] for m in (1, 2, 3)])
    plo, phi = np.percentile(boot.mean(1), [2.5, 97.5])
    L.append(f'| TB 3 bản đồ | {np.mean([est[m][2] for m in (1, 2, 3)]):.3f} | {pooled:+.3f} [{plo:+.3f}; {phi:+.3f}] | '
             f'{np.mean([est[m][1] for m in (1, 2, 3)]):+.3f} |')
    rng4 = np.random.default_rng(SEED_Q4)
    L += ['', '## Q4. Dự báo hỏng từ hình học (D3; 3 ứng viên; khớp riêng từng bản đồ)', '',
          f'Cơ sở: hệ số chặn theo ứng viên + d_min (như P̂ của H1.3). Cơ chế: + {", ".join(FEATS[1:])} (khoảng hở < {CLR_NARROW} m, '
          f'cửa sổ {WIN} m). Phạt {LAM}. ΔAUC: bootstrap theo cặp ({N_BOOT} mẫu, seed {SEED_Q4}).', '',
          '| bản đồ | lượt huấn luyện / kiểm | AUC cơ sở | AUC cơ chế | ΔAUC [95%] | log-loss cơ sở / cơ chế | hệ số mô hình cơ chế (chuẩn hoá) |',
          '|---|---|---|---|---|---|---|']
    B = {}
    for m in (1, 2, 3):
        r = q4(m, rng4)
        B[m] = r['dauc'] >= DAUC_MIN
        L.append(f'| {m} | {r["n_train"]} / {r["n_test"]} | {r["auc_base"]:.3f} | {r["auc_mech"]:.3f} | {r["dauc"]:+.3f} '
                 f'[{r["dauc_lo"]:+.3f}; {r["dauc_hi"]:+.3f}] | {r["ll_base"]:.3f} / {r["ll_mech"]:.3f} | '
                 + ', '.join(f'{k} {v:+.2f}' for k, v in r['coef'].items()) + ' |')
    ok_a = [m for m in (1, 2, 3) if A[m] and B[m]]
    L += ['', '## Luật chọn khung (KE_HOACH_HUONG1_B0.md, định trước)', '',
          '- (A) dư địa Q3(ii) ≥ +0.05 với cận dưới 95% > 0: ' + ', '.join(f'bản đồ {m} {"đạt" if A[m] else "không"}' for m in (1, 2, 3)),
          '- (B) ΔAUC ≥ 0.05: ' + ', '.join(f'bản đồ {m} {"đạt" if B[m] else "không"}' for m in (1, 2, 3)),
          f'- Kết luận: **khung {"(a) đáng thử ở bản đồ " + ", ".join(map(str, ok_a)) if ok_a else "(b)"}**.',
          f'- (v) chiếm đa số lượt aborted: {"có" if (ab.mech == "v").mean() > 0.5 else "không"} '
          f'({100 * (ab.mech == "v").mean():.1f}%) -> '
          + ('ghi giả thuyết "sửa ở mức bộ điều khiển" cho bước sau (không kiểm ở bước 0).' if (ab.mech == 'v').mean() > 0.5
             else 'không ghi giả thuyết sửa ở mức bộ điều khiển.')]
    text = '\n'.join(L) + '\n'
    print(text)
    (ROOT / args.out).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
