"""gradcam_new.py - Grad-CAM figure from the NEW runs (CE vs Full, same seed, best-validation checkpoints).

Needs best.pt files, so train the two runs with --save_ckpt, e.g.
  python train.py --data <Foramina_Detection> --config ce   --seed 0 --epochs 50 --save_ckpt --out runs_cam\\ce\\seed0\\fold0
  python train.py --data <Foramina_Detection> --config both --seed 0 --epochs 50 --lam2 0.5 --save_ckpt --out runs_cam\\both\\seed0\\fold0
then
  python gradcam_new.py --data <Foramina_Detection> --ce runs_cam\\ce\\seed0\\fold0 --full runs_cam\\both\\seed0\\fold0 --out results\\gradcam

SAMPLE RULE (fixed, no cherry-picking): test foramina are sorted by (patient_id, slice_name, side, level); for each grade the
FIRST TWO that BOTH models classify correctly are used. Row (a) = first one, row (b) = second one. Same 8 samples for CE and Full.
Grad-CAM: target layer = last block of the last ConvNeXt stage (features[-1][-1]); target class = the model's predicted class;
map = ReLU(sum_c mean(grad_c) * act_c), min-max normalised to [0,1], upsampled to the crop size, jet, alpha 0.45.
The CAM is computed on the 224x224 crop (box + 5 px), then pasted back at the crop's true position inside the context window.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from data import CropDataset, build_records, load_crops
from model import Net
from split import make_split

GN = ["NORMAL", "MILD", "MODERATE", "SEVERE"]


def load_model(run_dir, dev):
    cfg = json.load(open(Path(run_dir) / "run.json", encoding="utf-8"))
    a = cfg["args"]
    m = Net(a["backbone"], a["config"] in ("fat", "both"), pretrained=False, k=3 if a["config"] == "corn" else 4)
    m.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location="cpu"))
    return m.to(dev).eval(), cfg


@torch.no_grad()
def predict_all(model, ds, dev):
    out = []
    for b in DataLoader(ds, 32, shuffle=False):
        out.append(model(b["image"].to(dev))[0].float().argmax(1).cpu())
    return torch.cat(out).numpy()


def gradcam(model, x, dev):
    """x: [1,3,H,W]. Returns (cam [H,W] in [0,1], predicted class). Needs convnext_t (torchvision)."""
    layer = model.features[-1][-1]
    store = {}
    def fwd_hook(module, inp, out):          # must return None, otherwise it would replace the layer output
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))
    h1 = layer.register_forward_hook(fwd_hook)
    model.zero_grad()
    with torch.enable_grad():
        logits, _ = model(x.to(dev))
        cls = int(logits.argmax(1))
        logits[0, cls].backward()
    h1.remove()
    w = store["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.cpu().numpy(), cls


def window(rec, factor=2.5, size=224, aspect=2.0, pad=5):
    """Context window: height = factor*max(w,h) of the box, width = aspect*height (the panels of the figure are wide),
    kept inside the slice, resized by ONE scale factor to (aspect*size) x size. Returns the window image and the bbox /
    crop rectangles in window pixel coordinates (same scale on both axes, so nothing is distorted)."""
    img = Image.open(rec["png_path"]).convert("L"); W, H = img.size
    x0, y0, x1, y1 = rec["bbox"]
    Sh = min(int(round(factor * max(x1 - x0, y1 - y0))), H); Sw = min(int(round(aspect * Sh)), W)
    wx = int(np.clip((x0 + x1) / 2 - Sw / 2, 0, W - Sw)); wy = int(np.clip((y0 + y1) / 2 - Sh / 2, 0, H - Sh))
    f = size / Sh
    win = img.crop((wx, wy, wx + Sw, wy + Sh)).resize((int(round(Sw * f)), size), Image.BILINEAR)
    box = ((x0 - wx) * f, (y0 - wy) * f, (x1 - wx) * f, (y1 - wy) * f)
    cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)   # same as load_crops
    crop = ((cx0 - wx) * f, (cy0 - wy) * f, (cx1 - wx) * f, (cy1 - wy) * f)
    return np.asarray(win), box, crop


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc, cfg_c = load_model(a.ce, dev); mf, cfg_f = load_model(a.full, dev)
    ac, af = cfg_c["args"], cfg_f["args"]
    for k in ("seed", "split_seed", "protocol", "fold", "backbone", "size", "max_patients"):
        assert ac[k] == af[k], f"CE and Full runs differ in '{k}': {ac[k]} vs {af[k]}"
    assert ac["backbone"] == "convnext_t", "Grad-CAM layer choice is written for torchvision ConvNeXt-T"
    print(f"[models] seed {ac['seed']} | CE: {Path(a.ce) / 'best.pt'} | Full: {Path(a.full) / 'best.pt'}")

    recs = build_records(a.data)                                   # same record construction as train.py
    if ac["max_patients"]:
        keep = sorted({r["patient_id"] for r in recs})[: ac["max_patients"]]
        recs = [dict(r, rec_id=i) for i, r in enumerate([r for r in recs if r["patient_id"] in keep])]
    tr, va, te = make_split(recs, ac["protocol"], ac["split_seed"], ac["fold"])
    grades = np.array([r["grade"] for r in recs])
    print(f"[split] test {len(te)} | grades {np.bincount(grades[te], minlength=4).tolist()}")
    imgs = load_crops(recs, ac["size"])
    ds = CropDataset(imgs[te], grades[te], None, train=False)

    # ---- check: each checkpoint must reproduce its own test result ----
    preds = {}
    for name, m, d in (("CE", mc, a.ce), ("Full", mf, a.full)):
        p = predict_all(m, ds, dev); preds[name] = p
        saved = pd.read_csv(Path(d) / "pred_test.csv").set_index("rec_id")
        ids = [recs[j]["rec_id"] for j in te]
        f1_now = f1_score(grades[te], p, labels=[0, 1, 2, 3], average="macro", zero_division=0)
        f1_saved = f1_score(saved.loc[ids, "true"], saved.loc[ids, "pred"], labels=[0, 1, 2, 3], average="macro", zero_division=0)
        same = float((saved.loc[ids, "pred"].to_numpy() == p).mean())
        print(f"[check] {name}: macro-F1 from checkpoint {f1_now:.4f} | from saved pred_test.csv {f1_saved:.4f} | identical predictions {same:.1%}")
        if abs(f1_now - f1_saved) > 1e-6:
            raise SystemExit(f"STOP: {name} checkpoint does not reproduce its test macro-F1. Not drawing the figure.")

    # ---- fixed sample rule ----
    tab = pd.DataFrame({"j": range(len(te)), "patient_id": [recs[i]["patient_id"] for i in te], "slice": [recs[i]["slice_name"] for i in te],
                        "side": [recs[i]["side"] for i in te], "level": [recs[i]["level"] for i in te], "true": grades[te],
                        "ce_pred": preds["CE"], "full_pred": preds["Full"]})
    tab = tab.sort_values(["patient_id", "slice", "side", "level"], kind="stable")
    ok = tab[(tab.ce_pred == tab.true) & (tab.full_pred == tab.true)]
    pick = []
    for g in range(4):
        s = ok[ok["true"] == g].head(2)
        if len(s) < 2:
            if not a.smoke:
                raise SystemExit(f"STOP: fewer than 2 test foramina of grade {g} are classified correctly by both models.")
            s = tab[tab["true"] == g].head(2)
        pick.append(s)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = pd.concat(pick)
    sel.drop(columns="j").rename(columns={"true": "true_grade", "ce_pred": "CE_prediction", "full_pred": "Full_prediction"}) \
       .to_csv(out / "samples.csv", index=False)
    print(sel.drop(columns="j").to_string(index=False))

    # ---- figure: columns = grades, rows = (a) CE, (a) Full, (b) CE, (b) Full ----
    fig, axs = plt.subplots(4, 4, figsize=(7.0, 3.4), gridspec_kw=dict(wspace=0.03, hspace=0.03, left=0.07, right=0.995, top=0.93, bottom=0.005))
    for col, g in enumerate(range(4)):
        axs[0, col].set_title(GN[g], fontsize=7, fontweight="bold", pad=2)
        for k in range(2):
            row_s = pick[g].iloc[k]; j = int(row_s.j); rec = recs[te[j]]
            win, box, crop = window(rec, size=a.panel, aspect=a.aspect)
            pw, ph = win.shape[1], win.shape[0]
            x = ds[j]["image"][None]
            for r, (name, m) in enumerate((("CE", mc), ("Full", mf))):
                ax = axs[2 * k + r, col]
                cam, cls = gradcam(m, x, dev)
                ax.imshow(win, cmap="gray", vmin=0, vmax=255, extent=(0, pw, ph, 0))
                ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1, extent=(crop[0], crop[2], crop[3], crop[1]), interpolation="bilinear")
                ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec="#00ff00", lw=0.8))
                ax.set_xlim(0, pw); ax.set_ylim(ph, 0); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values(): sp.set_visible(False)
                if col == 0:
                    ax.set_ylabel(f"({'ab'[k]}) {name}", fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"grad_cam_new.{ext}", dpi=300)
    print("[saved]", out / "grad_cam_new.png", "|", out / "samples.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--ce", required=True, help="run dir of the CE run (has best.pt)")
    p.add_argument("--full", required=True, help="run dir of the Full ('both') run, SAME seed"); p.add_argument("--out", default="results/gradcam")
    p.add_argument("--panel", type=int, default=224, help="window height in pixels")
    p.add_argument("--aspect", type=float, default=2.0, help="window width / height (panels are wide so that 4x4 fits 7.0 x 3.4 in)")
    p.add_argument("--smoke", action="store_true", help="pipeline test only: ignore the both-correct rule (never for the paper)")
    main(p.parse_args())
