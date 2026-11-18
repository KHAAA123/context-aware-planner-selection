#!/usr/bin/env python3
"""Gộp kết quả Bước B của nhiều ngăn chạy song song (mỗi ngăn một phần cặp điểm) vào một thư mục kết quả.

Ghép runs.csv và pairs_H.csv; đường dẫn log_file (tệp .npz) giữ nguyên nên không chép tệp. Báo lỗi nếu một
(cặp, planner) xuất hiện ở hai ngăn.
    python3 step_b/scripts/merge_runs.py --parts map2_clinic/results_stepB/partA map2_clinic/results_stepB/partB \
        --out map2_clinic/results_stepB
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    runs = pd.concat([pd.read_csv(Path(p) / 'runs.csv') for p in args.parts], ignore_index=True)
    pairs = pd.concat([pd.read_csv(Path(p) / 'pairs_H.csv') for p in args.parts], ignore_index=True)
    dup = runs.duplicated(['pair_id', 'planner'], keep=False)
    if dup.any():
        raise SystemExit(f'Trùng (cặp, planner) giữa các ngăn: {runs[dup][["pair_id", "planner"]].values.tolist()[:10]}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.sort_values(['pair_id', 'planner']).to_csv(out / 'runs.csv', index=False)
    pairs.drop_duplicates('pair_id').sort_values('pair_id').to_csv(out / 'pairs_H.csv', index=False)
    print(f'{len(runs)} lượt, {pairs.pair_id.nunique()} cặp từ {len(args.parts)} ngăn -> {out}')
    print(runs.groupby('planner').status.value_counts().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main()
