"""make_figures.py - figures that need the raw predictions (run on your PC after analyze.py):
   confusion matrices (summed over seeds) and per-seed macro-F1 dots.   python make_figures.py --runs runs --out results"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="results"); a = ap.parse_args()
out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
CFG = [c for c in ["ce", "ord", "fat", "both", "corn"] if (Path(a.runs) / c).exists()]
LAB = {"ce": "CE (baseline)", "ord": "+ severity loss", "fat": "+ fat branch", "both": "Full method", "corn": "CORN (ordinal)"}
COL = {"ce": "#6b7280", "ord": "#2563eb", "fat": "#d97706", "both": "#059669", "corn": "#7c3aed"}
G = ["G0", "G1", "G2", "G3"]; cms, per = {}, {}
for c in CFG:
    cm = np.zeros((4, 4), int); per[c] = {}
    for f in sorted((Path(a.runs) / c).glob("seed*/fold*/pred_test.csv")):
        d = pd.read_csv(f); s = int(f.parts[-3][4:])
        cm += confusion_matrix(d.true, d.pred, labels=range(4))
        per.setdefault(c, {}).setdefault(s, []).append(d)
    cms[c] = cm
    per[c] = {s: f1_score(pd.concat(v).true, pd.concat(v).pred, average="macro", labels=range(4), zero_division=0) for s, v in per[c].items()}
f, ax = plt.subplots(1, len(CFG), figsize=(2.6 * len(CFG), 2.7))
for a_, c in zip(np.atleast_1d(ax), CFG):
    cm = cms[c]; rn = cm / cm.sum(1, keepdims=True)
    a_.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            a_.text(j, i, f"{cm[i,j]}\n{rn[i,j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if rn[i, j] > .5 else "black")
    a_.set_xticks(range(4)); a_.set_xticklabels(G, fontsize=7); a_.set_yticks(range(4)); a_.set_yticklabels(G, fontsize=7)
    a_.set_title(LAB[c], fontsize=8); a_.set_xlabel("Predicted", fontsize=7)
np.atleast_1d(ax)[0].set_ylabel("True", fontsize=7)
f.suptitle("Test confusion matrices, summed over seeds (count / row-normalised)", fontsize=8); f.tight_layout(); f.savefig(out / "fig_confusion.png", dpi=200); f.savefig(out / "fig_confusion.pdf")
f, a_ = plt.subplots(figsize=(3.6, 2.4))
for i, c in enumerate(CFG):
    v = np.array(list(per[c].values())); a_.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color=COL[c], s=14)
    a_.hlines(v.mean(), i - .25, i + .25, color="k", lw=1)
a_.set_xticks(range(len(CFG))); a_.set_xticklabels([LAB[c].replace(" ", "\n", 1) for c in CFG], fontsize=7); a_.set_ylabel("Test macro F1 (one dot per seed)")
f.tight_layout(); f.savefig(out / "fig_per_seed.png", dpi=200); f.savefig(out / "fig_per_seed.pdf")
pd.DataFrame([dict(config=c, seed=s, macro_f1=v) for c in CFG for s, v in per[c].items()]).to_csv(out / "per_seed_macro_f1.csv", index=False)
print("wrote", [p.name for p in out.glob("fig_*")])
