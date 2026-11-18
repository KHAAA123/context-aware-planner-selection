#!/usr/bin/env python3
"""Mô tả trạng thái lượt B5 (lần 1 = results_h13 cặp 0–29; lần 2, 3 = results_b5/rep2, rep3). Chỉ đọc runs.csv.
    docker exec hospital_nav python3 /home/kha/hospital_delivery_robot/analysis/trang_thai_b5.py > analysis/trang_thai_b5.log
"""
import pandas as pd
H='/home/kha/hospital_delivery_robot/'
for m in ('step_b','map2_clinic','map3_hospital'):
    for r, f in ((1, f'{H}{m}/results_h13/runs.csv'), (2, f'{H}{m}/results_b5/rep2/runs.csv'), (3, f'{H}{m}/results_b5/rep3/runs.csv')):
        d = pd.read_csv(f); d = d[d.pair_id < 30]
        t = d.groupby('planner').status.value_counts().unstack(fill_value=0)
        npl = d[d.plan_ok == 0][['pair_id', 'planner']].values.tolist()
        print(m, 'lần', r, 'lượt', len(d), '|', ' ; '.join(f'{p}: ' + ','.join(f'{s}={int(v)}' for s, v in row.items() if v) for p, row in t.iterrows()), '| plan_ok=0', npl)
