#!/usr/bin/env python3
"""Hướng C (step_b/PREREG_C.md): tạo cấu hình C1, C2 từ nav2_step_b.yaml và tệp 50 cặp seed 2030 đầu mỗi bản đồ.
   docker exec -i -w /home/kha/hospital_delivery_robot hospital_nav python3 - < analysis/tao_cau_hinh_c.py"""
import copy
import os

import pandas as pd
import yaml

src = 'step_b/config/nav2_step_b.yaml'
base = yaml.safe_load(open(src))
c1 = copy.deepcopy(base)
fp = c1['controller_server']['ros__parameters']['FollowPath']
fp['use_cost_regulated_linear_velocity_scaling'] = True
fp['cost_scaling_dist'], fp['cost_scaling_gain'], fp['inflation_cost_scaling_factor'] = 0.6, 1.0, 3.0
c2 = copy.deepcopy(base)
for cm in ('global_costmap', 'local_costmap'):
    c2[cm][cm]['ros__parameters']['inflation_layer']['inflation_radius'] = 1.0
hdr = {'c1': '# Hướng C, cấu hình C1 (step_b/PREREG_C.md): bản sao nav2_step_b.yaml, CHỈ đổi RPP use_cost_regulated_linear_velocity_scaling '
             '= true\n# (đặt rõ mặc định RPP: cost_scaling_dist 0.6, cost_scaling_gain 1.0, inflation_cost_scaling_factor 3.0).\n',
       'c2': '# Hướng C, cấu hình C2 (step_b/PREREG_C.md): bản sao nav2_step_b.yaml, CHỈ đổi inflation_radius 0.55 -> 1.0 m '
             'ở global và local costmap.\n'}
for k, d in (('c1', c1), ('c2', c2)):
    with open(f'step_b/config/nav2_step_c_{k}.yaml', 'w') as f:
        f.write(hdr[k])
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)


def flat(d, p=''):
    if not isinstance(d, dict):
        return {p: d}
    o = {}
    for k, v in d.items():
        o.update(flat(v, p + '/' + str(k)))
    return o


fb = flat(base)
for k in ('c1', 'c2'):
    fc = flat(yaml.safe_load(open(f'step_b/config/nav2_step_c_{k}.yaml')))
    print(k, 'khác cấu hình gốc:', {x: (fb.get(x), fc.get(x)) for x in sorted(set(fb) | set(fc)) if fb.get(x) != fc.get(x)})
D = {1: 'step_b', 2: 'map2_clinic', 3: 'map3_hospital'}
for m, dd in D.items():
    p = pd.read_csv(f'{dd}/results_h13/pairs_H_khoa.csv')
    assert p.equals(pd.read_csv(f'{dd}/results_h13/pairs_H.csv')), m
    sub = p[p.pair_id < 50]
    assert len(sub) == 50
    for k in ('c1', 'c2'):
        os.makedirs(f'{dd}/results_{k}/partA', exist_ok=True)
        sub.to_csv(f'{dd}/results_{k}/pairs_H_khoa.csv', index=False)
        sub.to_csv(f'{dd}/results_{k}/partA/pairs_H.csv', index=False)
print('xong')
