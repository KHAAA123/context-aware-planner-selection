#!/usr/bin/env python3
"""H1.3-RC (step_b/PREREG_2B.md): H1.3 với ngưỡng neo khẩn δ hiệu chuẩn theo Learn then Test (Angelopoulos et al., Ann. Appl.
Stat. 2025) cho từng bản đồ, thay δ = 0,02 đặt tay. Mọi thứ khác giữ nguyên H1.3 (τ = 0,70, d_safe = 0,33 m, P̂ từ tập dev).

Rủi ro kiểm soát: tỷ lệ gây hại trên chuyến khẩn (bối cảnh neo S1) = P(lựa chọn hỏng VÀ FM2 tới đích trên cùng cặp).
Lưới δ = 0,00; 0,01; …; 0,30; ∞ (= H1.2), kiểm theo thứ tự đó (fixed-sequence); bác H0 "rủi ro > α" khi p ≤ 0,10 với
p = P(Bin(n, α) ≤ k); δ̂ = giá trị cuối cùng bị bác trước giá trị đầu tiên không bác được; α = 0,05. Không chứng nhận được giá trị
nào -> δ̂ = 0,00 (thận trọng nhất), ghi rõ là không có bảo đảm.
Hiệu chuẩn (chỉ dữ liệu ĐÃ THẤY, chạy RPP lập một lần): hold ∪ h12 ∪ h13 của từng bản đồ.
    python3 h1_3_rc.py --out bao_cao_3_ban_do/hieu_chinh_2B.md --json config/delta_2b.json   (cwd step_b/scripts, container)
"""
import argparse
import json
import math

import numpy as np

import test_h1_3  # noqa: F401  (đăng ký tập 'h13' vào MAPS)
from evaluate_contexts import ALL, CONTEXTS
from h1_1 import SuccessModel
from h1_3 import PlannerSuccessModel
from h1_3 import choose as choose13
from offline_data import MAPS, P, MapData

S1 = list(CONTEXTS)[1]
FM2 = ALL.index('FM2')
GRID = [round(0.01 * k, 2) for k in range(31)] + [math.inf]
ALPHA, D_LTT = 0.05, 0.10
CALIB_SETS = ('hold', 'h12', 'h13')


def binom_cdf(k, n, p):
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(0, k + 1)) if k >= 0 else 0.0


def harm_urgent(d, choice):
    n = np.arange(len(d))
    return (1 - d.ok[n, choice]) * d.ok[:, FM2]


def calibrate(d, model, pm):
    """(δ̂ hoặc None, các hàng (δ, k, n, p)) theo thứ tự kiểm cố định."""
    rows, lam_hat, stop = [], None, False
    for lam in GRID:
        ch = choose13(d, model, pm, CONTEXTS[S1], delta=lam)
        k = int(round(harm_urgent(d, ch).sum()))
        p = binom_cdf(k, len(d), ALPHA)
        rows.append((lam, k, len(d), p))
        if not stop:
            if p <= D_LTT:
                lam_hat = lam
            else:
                stop = True
    return lam_hat, rows


def load_delta(path):
    """Đọc δ̂ đã khoá: {bản đồ: δ} (chuỗi 'inf' -> ∞)."""
    raw = json.loads((P / path).read_text(encoding='utf-8'))
    return {int(m): (math.inf if v['delta'] == 'inf' else float(v['delta'])) for m, v in raw.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None)
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    L = ['# Hiệu chuẩn δ (neo khẩn) cho H1.3-RC — PREREG_2B.md', '',
         f'Learn then Test, α = {ALPHA}, độ tin cậy {1 - D_LTT:.2f}, p-value nhị thức chính xác; dữ liệu hiệu chuẩn '
         f'{" ∪ ".join(CALIB_SETS)} (đã thấy).', '']
    out = {}
    for m in (1, 2, 3):
        d = MapData(m, CALIB_SETS)
        dev = P / MAPS[m][0]['dev']
        lam_hat, rows = calibrate(d, SuccessModel(dev), PlannerSuccessModel(dev, d.cands))
        cert = lam_hat is not None
        use = lam_hat if cert else 0.0
        out[m] = {'delta': 'inf' if use == math.inf else use, 'certified': cert, 'n': len(d)}
        L.append(f'## Bản đồ {m}: n = {len(d)}; δ̂ = {"∞" if use == math.inf else f"{use:.2f}"}'
                 f'{"" if cert else " (KHÔNG chứng nhận được giá trị nào -> dùng 0,00, không có bảo đảm)"}')
        L += ['', '| δ | số chuyến khẩn gây hại k | n | p = P(Bin(n, 0.05) ≤ k) |', '|---|---|---|---|']
        for lam, k, n, p in rows:
            L.append(f'| {"∞" if lam == math.inf else f"{lam:.2f}"} | {k} | {n} | {p:.4f} |')
        L.append('')
    text = '\n'.join(L)
    print(text)
    if args.out:
        (P / args.out).write_text(text + '\n', encoding='utf-8')
    if args.json:
        (P / args.json).write_text(json.dumps({str(m): v for m, v in out.items()}, ensure_ascii=False, indent=1) + '\n',
                                   encoding='utf-8')


if __name__ == '__main__':
    main()
