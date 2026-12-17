"""analyze.py - bootstrap CIs, paired differences, error-by-distance, seed mean +/- SD.

Layout read:  runs/<config>/seed<S>/fold<F>/pred_test.csv   (folds of one seed are pooled: out-of-fold predictions)
Bootstrap:    patients are resampled with replacement (cluster bootstrap, B=1000); all metrics are computed from the
              resampled confusion matrix. For several seeds, each replicate averages the metric over seeds, so the CI
              reflects patient sampling; seed-to-seed variability is reported separately as SD.
"""
import argparse, json, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty-class bootstrap resamples give NaN, skipped on purpose
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import K, NAMES, metrics

PRIMARY = ["macro_f1", "f1_G1", "f1_G2", "f1_G3", "swmm", "macro_swmm", "dist2plus_rate"]
LABEL = {"macro_f1": "Macro F1", "f1_G1": "Mild F1", "f1_G2": "Moderate F1", "f1_G3": "Severe F1", "swmm": "SWMM",
         "macro_swmm": "macro-SWMM", "dist2plus_rate": "Errors >=2 grades (rate)", "acc": "Accuracy"}


def load(runs_dir):
    """-> {config: {seed: DataFrame of out-of-fold predictions}}"""
    res = {}
    for f in sorted(Path(runs_dir).glob("*/seed*/fold*/pred_test.csv")):
        cfg, seed = f.parts[-4], int(f.parts[-3].replace("seed", ""))
        cj = json.load(open(f.with_name("run.json"), encoding="utf-8"))
        assert cj["selection_split"] == "validation", f"{f}: checkpoint not selected on validation"
        res.setdefault(cfg, {}).setdefault(seed, []).append(pd.read_csv(f, dtype={"patient_id": str}))
    out = {}
    for cfg, d in res.items():
        out[cfg] = {}
        for s, dfs in d.items():
            df = pd.concat(dfs, ignore_index=True)
            assert not df["rec_id"].duplicated().any(), f"{cfg} seed{s}: a foramen predicted twice"
            out[cfg][s] = df
    return out


def patient_cms(df, patients):
    """[P,4,4] confusion matrix per patient, in the order of `patients`."""
    idx = {p: i for i, p in enumerate(patients)}
    C = np.zeros((len(patients), K, K))
    np.add.at(C, (df["patient_id"].map(idx).to_numpy(), df["true"].to_numpy(), df["pred"].to_numpy()), 1)
    return C


def build(res):
    pats = sorted({p for d in res.values() for df in d.values() for p in df["patient_id"].unique()})
    return pats, {c: {s: patient_cms(df, pats) for s, df in d.items()} for c, d in res.items()}


def boot_idx(P, B, seed=12345):
    return np.random.RandomState(seed).randint(0, P, size=(B, P))


def boot_metric(PC, idx, chunk=100):
    """PC: [S,P,4,4]. Returns {metric: [B]} averaged over seeds (patients are shared across seeds)."""
    outs = {m: [] for m in NAMES}
    for a in range(0, idx.shape[0], chunk):
        ii = idx[a:a + chunk]                                  # [b,P]
        Cb = PC[:, ii].sum(2)                                  # [S,b,4,4]
        mm = metrics(Cb)
        for m in NAMES:
            outs[m].append(np.nanmean(mm[m], 0))
    return {m: np.concatenate(v) for m, v in outs.items()}


def fmt(x, lo=None, hi=None, sd=None, d=3):
    s = f"{x:.{d}f}"
    if sd is not None and not np.isnan(sd): s += f" ± {sd:.{d}f}"
    if lo is not None: s += f" [{lo:.{d}f}, {hi:.{d}f}]"
    return s


def summarize(runs_dir, out_dir, ref="ce", B=1000):
    res = load(runs_dir)
    pats, cms = build(res)
    idx = boot_idx(len(pats), B)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    point, boot, seeds = {}, {}, {}
    for c, d in cms.items():
        seeds[c] = sorted(d)
        PC = np.stack([d[s] for s in seeds[c]])                # [S,P,4,4]
        per_seed = metrics(PC.sum(1))                          # [S] per metric
        point[c] = {m: per_seed[m] for m in NAMES}
        boot[c] = boot_metric(PC, idx)
    lines = ["# Results (patient-level bootstrap, B=%d, 95%% percentile CI)\n" % B]
    lines.append("Cells: mean over seeds ± SD across seeds [95% CI over patients of the seed-averaged metric].\n")
    # Table 1: main metrics
    lines.append("## Main metrics\n")
    lines.append("| Config | seeds | " + " | ".join(LABEL[m] for m in PRIMARY[:-1]) + " |")
    lines.append("|---|---|" + "---|" * (len(PRIMARY) - 1))
    for c in cms:
        row = []
        for m in PRIMARY[:-1]:
            v = point[c][m]; lo, hi = np.nanpercentile(boot[c][m], [2.5, 97.5])
            row.append(fmt(np.nanmean(v), lo, hi, np.nanstd(v, ddof=1) if len(v) > 1 else None))
        lines.append(f"| {c} | {len(seeds[c])} | " + " | ".join(row) + " |")
    # Table 2: paired differences
    if ref in cms:
        lines.append(f"\n## Paired difference vs `{ref}` (same patients resampled for both)\n")
        lines.append("| Config | " + " | ".join("Δ " + LABEL[m] for m in PRIMARY) + " | P(Δ macro F1 > 0) |")
        lines.append("|---|" + "---|" * (len(PRIMARY) + 1))
        for c in cms:
            if c == ref: continue
            common = sorted(set(seeds[c]) & set(seeds[ref]))
            if not common: continue
            PCc = np.stack([cms[c][s] for s in common]); PCr = np.stack([cms[ref][s] for s in common])
            bc, br = boot_metric(PCc, idx), boot_metric(PCr, idx)
            pc, pr = metrics(PCc.sum(1)), metrics(PCr.sum(1))
            row = []
            for m in PRIMARY:
                dpt = np.nanmean(pc[m] - pr[m]); sd = np.nanstd(pc[m] - pr[m], ddof=1) if len(common) > 1 else None
                lo, hi = np.nanpercentile(bc[m] - br[m], [2.5, 97.5])
                row.append(fmt(dpt, lo, hi, sd))
            pgt = float(np.mean((bc["macro_f1"] - br["macro_f1"]) > 0))
            lines.append(f"| {c} | " + " | ".join(row) + f" | {pgt:.2f} |")
        lines.append("\nA CI that contains 0 means the difference cannot be distinguished from patient-sampling noise.")
    # Table 3: error by grade distance
    lines.append("\n## Errors by grade distance (counts, mean over seeds)\n")
    lines.append("| Config | N | errors | 1 grade | 2 grades | 3 grades | Normal↔Severe | ≥2-grade rate [95% CI] |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for c in cms:
        PC = np.stack([cms[c][s] for s in seeds[c]]); mm = metrics(PC.sum(1)); n = PC.sum((1, 2, 3)).mean()
        ns = (PC.sum(1)[:, 0, 3] + PC.sum(1)[:, 3, 0]).mean()
        err = mm["err_d1"] + mm["err_d2"] + mm["err_d3"]
        lo, hi = np.nanpercentile(boot[c]["dist2plus_rate"], [2.5, 97.5])
        lines.append(f"| {c} | {n:.0f} | {err.mean():.1f} | {mm['err_d1'].mean():.1f} | {mm['err_d2'].mean():.1f} | "
                     f"{mm['err_d3'].mean():.1f} | {ns:.1f} | {np.nanmean(mm['dist2plus_rate']):.3f} [{lo:.3f}, {hi:.3f}] |")
    txt = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(txt, encoding="utf-8")
    # machine-readable
    rows = [dict(config=c, seed=s, **{m: float(point[c][m][i]) for m in NAMES}) for c in cms for i, s in enumerate(seeds[c])]
    pd.DataFrame(rows).to_csv(out_dir / "per_seed_metrics.csv", index=False)
    print(txt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs"); p.add_argument("--out", default="results")
    p.add_argument("--ref", default="ce"); p.add_argument("--B", type=int, default=1000)
    a = p.parse_args()
    summarize(a.runs, a.out, a.ref, a.B)
