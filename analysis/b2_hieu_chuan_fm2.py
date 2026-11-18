"""B2 (thiết kế): hiệu chuẩn độ bão hoà FM2 theo bối cảnh neo CHỈ từ hình học đường vạch của các cặp PHÁT TRIỂN.

CW-FM2 = một planner duy nhất (FM2, planner đơn tốt nhất) mà hàm chi phí đổi theo bối cảnh: tốc độ lan truyền
V = clip((edt − r) / (s − r), 0,01, 1); s nhỏ -> đường ngắn, s lớn -> xa vật cản. Với mỗi bản đồ và mỗi bối cảnh neo k,
s*(k) = giá trị trên lưới S_GRID có điểm gần lý tưởng TOPSIS trung bình lớn nhất trên các cặp phát triển, dùng ĐÚNG tiêu
chí của bộ chọn (L, d_mean, n_turn), trọng số AHP neo W[k], min–max trong cặp giữa các biến thể, lọc d_min ≥ 0,33 m
(biến thể không qua lọc nhận điểm 0). Không dùng kết quả chạy vòng kín nào. FM2 Python (scikit-fmm) = bản tham chiếu
đã kiểm khớp plugin C++.
    docker exec -w /home/kha/hospital_delivery_robot hospital_nav nice -n 19 python3 analysis/b2_hieu_chuan_fm2.py
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'step_a_screening' / 'scripts'))
from common import GridMap, params  # noqa: E402
from fm2_planner import FM2Planner  # noqa: E402
from metrics import resample, turn_stats  # noqa: E402
from phan_tich_lib import D_SAFE, SETS, W, topsis_minmax  # noqa: E402

S_GRID = [0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
MAPY = {1: 'step_a_screening/maps/hospital.yaml', 2: 'map2_clinic/maps/clinic.yaml', 3: 'map3_hospital/maps/hospital3.yaml'}
PRM = params()


def feats(path, gm):
    mp = PRM['metrics']
    pts, length = resample(path, mp['resample_step_m'])
    clr = gm.clearance(pts[:, 0], pts[:, 1])
    n_turn, _ = turn_stats(pts, mp['resample_step_m'], mp['turn_window_m'], mp['turn_threshold_deg'])
    return length, float(clr.min()), float(clr.mean()), n_turn


def job(arg):
    m, s = arg
    gm = GridMap(ROOT / MAPY[m])
    f = PRM['fm2']
    pl = FM2Planner(gm, PRM['robot']['inscribed_radius_m'], s, f['min_speed'], f['step_cells'])
    res = ROOT / SETS[m]['dev']
    pairs = pd.read_csv(res / 'pairs_H.csv')
    used = set(pd.read_csv(res / 'outcomes.csv').pair_id)
    out = []
    for r in pairs[pairs.pair_id.isin(used)].itertuples():
        p = pl.plan(r.sx, r.sy, r.gx, r.gy)
        out.append((m, s, r.pair_id) + (feats(p, gm) if p is not None else (np.nan,) * 4))
    print(f'xong bản đồ {m}, s = {s}: {len(out)} cặp', flush=True)
    return out


if __name__ == '__main__':
    with Pool(1) as pool:
        rows = [x for part in pool.imap(job, [(m, s) for m in SETS for s in S_GRID]) for x in part]
    df = pd.DataFrame(rows, columns=['map', 's', 'pair_id', 'L', 'd_min', 'd_mean', 'n_turn'])
    df.to_csv(HERE / 'b2_hinh_hoc_fm2_dev.csv', index=False)
    L = ['# B2: hiệu chuẩn độ bão hoà FM2 theo bối cảnh (chỉ hình học đường vạch, cặp phát triển)', '',
         f'Lưới s (m): {S_GRID}. Điểm = TOPSIS min–max trong cặp giữa các biến thể qua lọc d_min ≥ {D_SAFE} m, trọng số AHP neo.',
         '', '| bản đồ | s | L TB (m) | d_min TB | d_mean TB | n_turn TB | qua lọc | điểm S0 | S1 | S2 | S3 |', '|---' * 11 + '|']
    best = {}
    for m in SETS:
        g = df[df['map'] == m]
        score = {k: {s: [] for s in S_GRID} for k in W}
        for pid, h in g.groupby('pair_id'):
            h = h.set_index('s').loc[S_GRID]
            ok = (h.d_min >= D_SAFE) & h.L.notna()
            for k in W:
                sc = pd.Series(0.0, index=S_GRID)
                if ok.sum() == 1:
                    sc[ok] = 1.0
                elif ok.sum() > 1:
                    sc[ok] = topsis_minmax(h.loc[ok, ['L', 'd_mean', 'n_turn']].to_numpy(), W[k], [False, True, False])
                for s in S_GRID:
                    score[k][s].append(sc[s])
        best[m] = {k: max(S_GRID, key=lambda s: np.mean(score[k][s])) for k in W}
        for s in S_GRID:
            h = g[g.s == s]
            L.append(f'| {m} | {s} | {h.L.mean():.2f} | {h.d_min.mean():.3f} | {h.d_mean.mean():.3f} | {h.n_turn.mean():.2f} | '
                     f'{(h.d_min >= D_SAFE).mean():.2f} | ' + ' | '.join(f'{np.mean(score[k][s]):.3f}' for k in W) + ' |')
    L += ['', '## s*(bối cảnh) theo bản đồ', '', '| bản đồ | S0 | S1 | S2 | S3 |', '|---|---|---|---|---|']
    for m in SETS:
        L.append(f'| {m} | ' + ' | '.join(str(best[m][k]) for k in W) + ' |')
    text = '\n'.join(L) + '\n'
    (HERE / 'B2_HIEU_CHUAN.md').write_text(text, encoding='utf-8')
    print(text)
