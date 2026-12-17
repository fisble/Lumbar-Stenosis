"""split.py - patient-level, grade-stratified splits. No patient is ever in two splits."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def make_split(records, protocol="holdout", split_seed=42, fold=0):
    """protocol='holdout': 80/10/10 train/val/test.  protocol='cv5': fold `fold` is the test set,
    10% of the remaining patients' foramina are validation, the rest train.
    Returns (train_idx, val_idx, test_idx) as index arrays into `records`."""
    y = np.array([r["grade"] for r in records])
    g = np.array([r["patient_id"] for r in records])
    idx = np.arange(len(records))
    n_outer, n_inner = (5, 8) if protocol == "cv5" else (10, 9)
    if protocol == "holdout":
        fold = 0
    outer = list(StratifiedGroupKFold(n_outer, shuffle=True, random_state=split_seed).split(idx, y, g))
    trainval, test = outer[fold]
    tr, va = next(iter(StratifiedGroupKFold(n_inner, shuffle=True, random_state=split_seed + 1)
                       .split(trainval, y[trainval], g[trainval])))
    train, val = trainval[tr], trainval[va]
    pats = [set(g[s]) for s in (train, val, test)]
    assert not (pats[0] & pats[1] or pats[0] & pats[2] or pats[1] & pats[2]), "patient leakage between splits"
    assert len(train) + len(val) + len(test) == len(records)
    return train, val, test
