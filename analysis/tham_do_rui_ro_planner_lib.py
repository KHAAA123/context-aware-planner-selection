"""LogitPP: P̂(tới đích) = logistic(hệ số chặn theo planner + b · d_min), tách từ tham_do_rui_ro_planner.py."""
import numpy as np

from phan_tich_lib import CANDS


class LogitPP:
    """logit P = a_planner + b · d_min (Newton–Raphson, ridge rất nhỏ)."""

    def __init__(self, df):
        d = df[df.planner.isin(CANDS) & df.d_min.notna()]
        Z = np.c_[[(d.planner == p).to_numpy(float) for p in CANDS]].T
        Z = np.c_[Z, d.d_min.to_numpy(float)]
        y = d.success.to_numpy(float)
        b = np.zeros(Z.shape[1])
        for _ in range(200):
            pr = 1 / (1 + np.exp(-Z @ b))
            H = (Z * (pr * (1 - pr))[:, None]).T @ Z + 1e-6 * np.eye(len(b))
            step = np.linalg.solve(H, Z.T @ (y - pr))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        self.b = b

    def p(self, planner, d_min):
        if np.isnan(d_min):
            return 0.05
        z = self.b[CANDS.index(planner)] + self.b[-1] * d_min
        return float(np.clip(1 / (1 + np.exp(-z)), 0.05, 0.999))
