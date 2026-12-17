"""run_grid.py - run configs x seeds (x folds) sequentially; skips finished runs (resume-safe).
Example (holdout, 5 seeds, 4 configs):
  python run_grid.py --data "lab data/Foramina_Detection" --configs ce,ord,fat,both --seeds 0,1,2,3,4
Example (5-fold CV, 3 seeds):
  python run_grid.py --data ... --protocol cv5 --seeds 0,1,2
Extra train.py flags can be appended after '--', e.g.  -- --epochs 50 --lam2 0.5
"""
import argparse, subprocess, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--runs", default="runs")
p.add_argument("--configs", default="ce,ord,fat,both")
p.add_argument("--seeds", default="0,1,2,3,4")
p.add_argument("--protocol", default="holdout", choices=["holdout", "cv5"])
p.add_argument("--dry_run", action="store_true")
a, extra = p.parse_known_args()
extra = [e for e in extra if e != "--"]
folds = range(5) if a.protocol == "cv5" else [0]
jobs = [(c, int(s), f) for c in a.configs.split(",") for s in a.seeds.split(",") for f in folds]
print(f"{len(jobs)} runs")
for c, s, f in jobs:
    out = Path(a.runs) / c / f"seed{s}" / f"fold{f}"
    if (out / "run.json").exists():
        print("skip", out); continue
    cmd = [sys.executable, str(Path(__file__).with_name("train.py")), "--data", a.data, "--config", c, "--seed", str(s),
           "--fold", str(f), "--protocol", a.protocol, "--out", str(out)] + extra
    print(" ".join(cmd))
    if not a.dry_run:
        subprocess.run(cmd, check=True)
