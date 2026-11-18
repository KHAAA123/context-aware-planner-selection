#!/usr/bin/env python3
"""Gộp các phần quét song song của auto_map3d.py (--part K/N) thành một bản đồ.

Mọi số đếm (tia chạm trong dải, bằng chứng sàn, lượt chạm/xuyên của LiDAR phẳng) cộng dồn theo điểm lưới, nên gộp
các phần cho ĐÚNG kết quả của một lần quét tất cả các điểm.

    python3 scripts/merge_counts.py --parts A.counts.npz B.counts.npz --seed-map S.yaml --out X_raw.yaml --out-loc Y_raw.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from auto_map3d import localization_map, planning_map  # noqa: E402
from common import GridMap, rel, save_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', required=True)
    ap.add_argument('--seed-map', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--out-loc', required=True)
    args = ap.parse_args()
    seed = GridMap(args.seed_map)
    parts = [np.load(rel(p)) for p in args.parts]
    band, floor, hits, miss = (sum(p[k] for p in parts) for k in ('band', 'floor', 'loc_hits', 'loc_miss'))
    zmin = np.minimum.reduce([p['zmin'] for p in parts])
    free, occ = planning_map(band, floor, miss)
    out = save_map(free, occ, seed.meta, args.out)
    lfree, locc = localization_map(hits, miss)
    out_loc = save_map(lfree, locc, seed.meta, args.out_loc)
    pts = np.concatenate([p['points'] for p in parts])
    skipped = np.concatenate([p['skipped'].reshape(-1, 2) for p in parts])
    why = np.concatenate([p['skipped_why'] for p in parts]) if all('skipped_why' in p for p in parts) else np.array([])
    np.savez_compressed(rel(args.out).with_suffix('.counts.npz'), band=band, floor=floor, loc_hits=hits, loc_miss=miss,
                        zmin=zmin, points=pts, skipped=skipped, skipped_why=why, parts=np.array(args.parts))
    a = seed.res ** 2
    print(f'Gộp {len(parts)} phần: dùng {len(pts) - len(skipped)}/{len(pts)} điểm')
    print(f'  lập kế hoạch -> {out}: trống {free.sum() * a:.1f} m², vật cản {int(occ.sum())} ô')
    print(f'  định vị (0.355 m) -> {out_loc}: trống {lfree.sum() * a:.1f} m², vật cản {int(locc.sum())} ô')


if __name__ == '__main__':
    main()
