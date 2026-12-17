"""metrics.py - every metric is a function of a 4x4 confusion matrix C (rows = true grade, cols = predicted).
Works on arrays of shape [..., 4, 4]."""
import numpy as np

K = 4
D = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]).astype(float)       # |i-j|
DMAX_CLASS = np.maximum(np.arange(K), K - 1 - np.arange(K)).astype(float)      # per-grade max distance: 3,2,2,3
NAMES = ["macro_f1", "f1_G0", "f1_G1", "f1_G2", "f1_G3", "acc", "swmm", "macro_swmm",
         "err_d1", "err_d2", "err_d3", "dist2plus_rate", "normal_severe_rate"]


def metrics(C):
    C = np.asarray(C, float)
    n = C.sum((-1, -2))
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    sup, prd = C.sum(-1), C.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec, rec = tp / prd, tp / sup
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
        f1 = np.where(sup > 0, f1, np.nan)                     # grades absent from the (re)sample are skipped
        swmm = 1 - (C * D).sum((-1, -2)) / (n * (K - 1))        # 1 - MAE/3  (pooled)
        per_cls = 1 - (C * D).sum(-1) / (sup * DMAX_CLASS)      # per true grade, own max distance
        per_cls = np.where(sup > 0, per_cls, np.nan)
        out = {"macro_f1": np.nanmean(f1, -1), "acc": tp.sum(-1) / n, "swmm": swmm,
               "macro_swmm": np.nanmean(per_cls, -1),
               "err_d1": (C * (D == 1)).sum((-1, -2)), "err_d2": (C * (D == 2)).sum((-1, -2)),
               "err_d3": (C * (D == 3)).sum((-1, -2)),
               "dist2plus_rate": (C * (D >= 2)).sum((-1, -2)) / n,
               "normal_severe_rate": (C[..., 0, 3] + C[..., 3, 0]) / n}
        for k in range(K):
            out[f"f1_G{k}"] = f1[..., k]
    return out
