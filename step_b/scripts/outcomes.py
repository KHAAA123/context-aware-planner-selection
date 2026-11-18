#!/usr/bin/env python3
"""Kết quả từng lượt chạy Bước B (từ runs.csv + runs/<planner>/<pair>.npz) -> outcomes.csv.

Chỉ số của ĐƯỜNG ĐÃ VẠCH (đầu vào của bộ chọn, cùng cách tính như Bước A): L, d_min, d_mean, n_turn.
Kết quả CHẠY THẬT (pose thật từ Gazebo, IMU trên khay hàng):
  success          tới đích (controller báo xong và pose THẬT cách đích <= 0.5 m)
  time_s           thời gian từ lúc gửi đường tới lúc xong (giây mô phỏng)
  exec_len_m       quãng đường thật
  exec_clr_min_m, exec_clr_mean_m   khoảng hở thật nhỏ nhất / trung bình của tâm robot (bản đồ v2)
  acc_rms, acc_p95 gia tốc ngang |a_xy| trên khay (m/s²), đã lọc trung bình trượt 0.1 s
  jerk_rms         độ giật ngang (m/s³) = đạo hàm của a_xy đã lọc
  yaw_rate_rms     tốc độ quay (rad/s)
  contact          1 nếu khoảng hở thật nhỏ nhất < bán kính nội tiếp (0.23 m): thân robot có thể chạm vật cản
Bước C (khi lượt có ghi người đi bộ): khoảng cách bề mặt robot–người d = |p_robot − p_người| − 0.284 (bán kính ngoại
tiếp robot) − 0.25 (bán kính thân người = trụ va chạm), vùng gần gũi d < 0.45 m, vùng cá nhân d < 1.2 m (Hall; như
HuNavSim):
  hum_dmin_m       d nhỏ nhất với mọi người trong cả lượt
  hum_t_personal_s, hum_t_intimate_s   thời gian có ít nhất một người trong vùng cá nhân / gần gũi
  hum_n_personal   số người khác nhau từng vào vùng cá nhân
  hum_n_social     số người khác nhau từng ở trong 3.6 m (mức tiếp xúc của lượt)
  hum_collision    1 nếu d <= 0 (chạm người)

    python3 step_b/scripts/outcomes.py --results step_b/results_pilot
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'step_a_screening' / 'scripts'))
from common import GridMap, params  # noqa: E402
from metrics import resample, turn_stats  # noqa: E402

GOAL_TOL = 0.5     # dung sai đích của controller 0.25 m (theo AMCL) + sai số định vị
HUMAN_R, INTIMATE, PERSONAL, SOCIAL = 0.25, 0.45, 1.2, 3.6


def smooth(x, n):
    if len(x) < n or n < 2:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode='same')


def run_outcome(npz, gm, prm):
    d = np.load(npz)
    mp = prm['metrics']
    out = {}
    pts, length = resample(d['path'], mp['resample_step_m'])
    clr = gm.clearance(pts[:, 0], pts[:, 1])
    n_turn, k_tot = turn_stats(pts, mp['resample_step_m'], mp['turn_window_m'], mp['turn_threshold_deg'])
    # K (tổng |đổi hướng|, rad): thêm cho phân tích phụ H1-K (GHI_NHO mục 3g); các cột khác giữ nguyên
    out.update({'L': length, 'd_min': float(clr.min()), 'd_mean': float(clr.mean()), 'n_turn': n_turn, 'K': k_tot})
    gt = d['gt']
    if len(gt) > 2:
        xy = gt[:, 1:3]
        out['exec_len_m'] = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        c = gm.clearance(xy[:, 0], xy[:, 1])
        out['exec_clr_min_m'] = float(c.min())
        out['exec_clr_mean_m'] = float(c.mean())
        out['yaw_rate_rms'] = float(np.sqrt(np.mean(gt[:, 6] ** 2)))
        out['contact'] = int(c.min() < prm['robot']['inscribed_radius_m'])
    if 'people' in d.files and len(d['people']) and len(gt) > 2:
        out.update(human_outcome(gt, d['people'], prm['robot']['circumscribed_radius_m']))
    imu = d['imu']
    if len(imu) > 20:
        # bước thời gian: trung vị các khoảng dương (bản ghi cũ có mốc trùng nhau khi nhiều bản tin tới cùng lúc)
        dts = np.diff(imu[:, 0])
        dt = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 0.01
        n = max(int(round(0.1 / dt)), 1)
        ax, ay = smooth(imu[:, 1], n), smooth(imu[:, 2], n)
        a = np.hypot(ax, ay)
        out['acc_rms'] = float(np.sqrt(np.mean(a ** 2)))
        out['acc_p95'] = float(np.percentile(a, 95))
        jx, jy = np.gradient(ax, dt), np.gradient(ay, dt)
        out['jerk_rms'] = float(np.sqrt(np.mean(jx ** 2 + jy ** 2)))
    return out


def human_outcome(gt, people, robot_r):
    """Chỉ số tương tác với người: vị trí mỗi người lấy ở bản tin gần nhất (lệch <= 0.5 s) với từng mẫu pose robot."""
    t = gt[:, 0]
    dt = np.diff(t, append=t[-1])
    D = []
    for pid in np.unique(people[:, 1]):
        q = people[people[:, 1] == pid]
        q = q[np.argsort(q[:, 0])]
        j = np.clip(np.searchsorted(q[:, 0], t), 1, len(q) - 1) if len(q) > 1 else np.zeros(len(t), int)
        if len(q) > 1:
            j = np.where(np.abs(q[j - 1, 0] - t) < np.abs(q[j, 0] - t), j - 1, j)
        d = np.hypot(q[j, 2] - gt[:, 1], q[j, 3] - gt[:, 2]) - robot_r - HUMAN_R
        D.append(np.where(np.abs(q[j, 0] - t) <= 0.5, d, np.inf))
    D = np.array(D)                                         # (số người, số mẫu)
    dmin = D.min(0)
    return {'hum_dmin_m': float(dmin.min()) if np.isfinite(dmin.min()) else np.nan,
            'hum_t_personal_s': float(dt[dmin < PERSONAL].sum()), 'hum_t_intimate_s': float(dt[dmin < INTIMATE].sum()),
            'hum_n_personal': int((D.min(1) < PERSONAL).sum()), 'hum_n_social': int((D.min(1) < SOCIAL).sum()),
            'hum_collision': int(dmin.min() <= 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--map', default=str(ROOT / 'step_a_screening' / 'maps' / 'hospital.yaml'),
                    help='bản đồ thí nghiệm để tính khoảng hở thật (mặc định bản đồ 1)')
    args = ap.parse_args()
    prm = yaml_params()
    gm = GridMap(args.map)
    res = Path(args.results)
    runs = pd.read_csv(res / 'runs.csv')
    rows = []
    for r in runs.itertuples(index=False):
        row = {'pair_id': r.pair_id, 'planner': r.planner, 'status': r.status, 'time_s': r.nav_time_s,
               'final_dist_m': r.final_dist_m}
        row['success'] = int(r.status == 'succeeded' and pd.notna(r.final_dist_m) and r.final_dist_m <= GOAL_TOL)
        if isinstance(r.log_file, str) and r.log_file:
            f = Path(r.log_file)
            row.update(run_outcome(f if f.is_absolute() else ROOT / f, gm, prm))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(res / 'outcomes.csv', index=False)
    cols = ['success', 'time_s', 'L', 'exec_len_m', 'd_mean', 'exec_clr_mean_m', 'exec_clr_min_m', 'n_turn',
            'acc_rms', 'jerk_rms', 'contact', 'hum_dmin_m', 'hum_t_personal_s', 'hum_n_social', 'hum_collision']
    print(df.groupby('planner')[[c for c in cols if c in df]].agg(
        {c: ('mean' if c in ('success', 'contact') else 'median') for c in cols if c in df}).round(3).to_string())


def yaml_params():
    return params()


if __name__ == '__main__':
    main()
