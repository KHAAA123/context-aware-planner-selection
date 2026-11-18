"""Chẩn đoán: H1.2 thua / thắng luôn-FM2 ở bối cảnh nào, vì sao (dữ liệu đã có, mô tả)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phan_tich_lib import ANCH, CANDS, SETS, Logit, SetData, base_choices  # noqa: E402

for m, sets in SETS.items():
    dev = SetData(sets['dev'])
    model = Logit(dev.df)
    for tag in ('dev', 'hold', 'new'):
        d = dev if tag == 'dev' else SetData(sets[tag])
        ch = base_choices(d, model)
        g, per = d.gaps(ch)
        print(f'\n== map {m} {tag}: TB H1.2 {g["H1.2"]:.3f} | FM2 {g["always FM2"]:.3f} | H1 {g["H1"]:.3f}')
        for k in ANCH:
            share = {p: round(100 * np.mean([ch[k]["H1.2"][pid] == p for pid in d.pairs])) for p in CANDS}
            print(f'  {k}: gap H1.2 {per["H1.2"][k]:.3f} FM2 {per["always FM2"][k]:.3f} | value H1.2 {d.mean_val(ch, k, "H1.2"):.3f} '
                  f'FM2 {d.mean_val(ch, k, "always FM2"):.3f} | arrival H1.2 {d.arrival(ch, k, "H1.2"):.2f} '
                  f'FM2 {d.arrival(ch, k, "always FM2"):.2f} | H1.2 picks {share}')
