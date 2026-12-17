"""train.py - one run = one (config, seed, fold).

Checkpoint rule (enforced by construction): the checkpoint is chosen ONLY by validation macro-F1.
The test split is predicted once, after training has finished, with that checkpoint.
Outputs in --out: pred_test.csv, pred_val.csv, run.json
"""
import argparse, copy, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import CropDataset, build_records, load_crops, pseudo_mask
from losses import class_weights, cost_matrix, total_loss
from model import Net
from split import make_split


def corn_utils():
    """CORN loss / decoding from the coral-pytorch package (pip install coral-pytorch)."""
    from coral_pytorch.losses import corn_loss
    from coral_pytorch.dataset import corn_label_from_logits
    return corn_loss, corn_label_from_logits


def corn_probs(logits):
    """P(y=k) implied by CORN's conditional binary tasks: P(y>k) = prod_{j<=k} sigmoid(l_j)."""
    c = torch.cumprod(torch.sigmoid(logits), 1)                 # [N,3] = P(y>0), P(y>1), P(y>2)
    one, zero = torch.ones_like(c[:, :1]), torch.zeros_like(c[:, :1])
    gt = torch.cat([one, c, zero], 1)                           # P(y>-1)=1 ... P(y>3)=0
    return gt[:, :-1] - gt[:, 1:]                               # [N,4]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device, corn=False):
    """-> class probabilities [N,4], sample indices [N], predicted grades [N]"""
    model.eval()
    probs, idxs, labs = [], [], []
    for b in loader:
        logits, _ = model(b["image"].to(device))
        logits = logits.float()
        if corn:
            _, to_label = corn_utils()
            probs.append(corn_probs(logits).cpu()); labs.append(to_label(logits).cpu())
        else:
            probs.append(logits.softmax(1).cpu()); labs.append(logits.argmax(1).cpu())
        idxs.append(b["idx"])
    return torch.cat(probs).numpy(), torch.cat(idxs).numpy(), torch.cat(labs).numpy()


def macro_f1(y, p):
    return f1_score(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0)


def main(a):
    set_seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    recs = build_records(a.data)
    if a.max_patients:
        keep = sorted({r["patient_id"] for r in recs})[: a.max_patients]
        recs = [dict(r, rec_id=i) for i, r in enumerate([r for r in recs if r["patient_id"] in keep])]
    tr, va, te = make_split(recs, a.protocol, a.split_seed, a.fold)
    grades = np.array([r["grade"] for r in recs])
    print(f"[split] train {len(tr)} val {len(va)} test {len(te)} | test grades {np.bincount(grades[te], minlength=4).tolist()}")

    imgs = load_crops(recs, a.size)
    use_fat = a.config in ("fat", "both")
    masks = None
    if use_fat:
        masks = np.stack([pseudo_mask(im, a.mask_pct) for im in imgs])
        if a.mask_mode == "shuffled":                        # control: mask taken from a random other training crop
            rng = np.random.RandomState(a.seed)
            perm = masks.copy()
            perm[tr] = masks[rng.permutation(tr)]
            masks = perm
    mk = lambda ids, train: CropDataset(imgs[ids], grades[ids], masks[ids] if (use_fat and train) else None,
                                         train=train, seed=a.seed)
    cw = class_weights(grades[tr]).to(dev)
    if a.sampler == "weighted":
        sw = class_weights(grades[tr])[torch.as_tensor(grades[tr])].double()
        sampler = WeightedRandomSampler(sw, len(tr), replacement=True,
                                        generator=torch.Generator().manual_seed(a.seed))
        tl = DataLoader(mk(tr, True), a.batch_size, sampler=sampler, num_workers=a.workers)
    else:
        tl = DataLoader(mk(tr, True), a.batch_size, shuffle=True, num_workers=a.workers)
    vl = DataLoader(mk(va, False), a.batch_size, shuffle=False, num_workers=a.workers)

    corn = a.config == "corn"
    model = Net(a.backbone, use_fat, pretrained=not a.no_pretrained, k=3 if corn else 4).to(dev)
    corn_loss = corn_utils()[0] if corn else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    W = cost_matrix(4, a.beta).to(dev)

    best_f1, best_ep, best_state = -1.0, 0, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for b in tl:
            x, y = b["image"].to(dev), b["grade"].to(dev)
            m = b["mask"].to(dev) if "mask" in b else None
            opt.zero_grad()
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logits, fat = model(x)
            if corn:   # CORN: 3 logits, no class weights, no severity penalty, no fat branch (weighted sampler kept)
                loss = corn_loss(logits.float(), y, num_classes=4)
            else:
                loss, _ = total_loss(logits, fat, y, m, cw, W, a.config, a.lam1, a.lam2)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        pv, iv, lv = predict(model, vl, dev, corn)            # validation only
        f1 = macro_f1(grades[va][iv], lv)
        if f1 > best_f1:                                      # selection on VALIDATION macro-F1
            best_f1, best_ep, best_state = f1, ep, copy.deepcopy(model.state_dict())
        print(f"ep {ep:02d}/{a.epochs} loss {tot/len(tl):.4f} val_macroF1 {f1:.4f} best {best_f1:.4f}@{best_ep} "
              f"[{time.time()-t0:.0f}s]", flush=True)

    # ---- test set touched exactly once, after selection ----
    model.load_state_dict(best_state)
    tl_test = DataLoader(mk(te, False), a.batch_size, shuffle=False, num_workers=a.workers)
    pt, it, lt = predict(model, tl_test, dev, corn)
    pv, iv, lv = predict(model, vl, dev, corn)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def table(ids, p, i, lab):
        sel = ids[i]
        df = pd.DataFrame({"rec_id": [recs[j]["rec_id"] for j in sel], "patient_id": [recs[j]["patient_id"] for j in sel],
                           "slice_name": [recs[j]["slice_name"] for j in sel], "side": [recs[j]["side"] for j in sel],
                           "level": [recs[j]["level"] for j in sel], "true": grades[sel], "pred": lab})
        for k in range(4):
            df[f"p{k}"] = p[:, k]
        return df

    table(te, pt, it, lt).to_csv(out / "pred_test.csv", index=False)
    table(va, pv, iv, lv).to_csv(out / "pred_val.csv", index=False)
    if a.save_ckpt:                                           # needed for Grad-CAM (gradcam_new.py)
        torch.save(best_state, out / "best.pt")
    test_f1 = macro_f1(grades[te][it], lt)
    json.dump(dict(args=vars(a), selection_split="validation", best_epoch=best_ep, best_val_macro_f1=best_f1,
                   test_macro_f1_at_selected_checkpoint=test_f1, n_train=len(tr), n_val=len(va), n_test=len(te),
                   train_patients=len({recs[j]["patient_id"] for j in tr}),
                   test_patients=len({recs[j]["patient_id"] for j in te})), open(out / "run.json", "w"), indent=1)
    print(f"[done] best val F1 {best_f1:.4f} @ep{best_ep} | test macro-F1 {test_f1:.4f} | saved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="path to lab data/Foramina_Detection")
    p.add_argument("--config", choices=["ce", "ord", "fat", "both", "corn"], required=True)
    p.add_argument("--backbone", default="convnext_t", choices=["convnext_t", "convnextv2_t", "resnet18", "resnet50"])
    p.add_argument("--protocol", choices=["holdout", "cv5"], default="holdout")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--lam1", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=1.5)
    p.add_argument("--lam2", type=float, default=0.5, help="PLACEHOLDER: set to the value used in the paper")
    p.add_argument("--mask_pct", type=float, default=70)
    p.add_argument("--mask_mode", choices=["own", "shuffled"], default="own")
    p.add_argument("--sampler", choices=["weighted", "none"], default="weighted")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--save_ckpt", action="store_true", help="save the best-validation weights as <out>/best.pt")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--max_patients", type=int, default=0, help="smoke tests only")
    p.add_argument("--out", required=True)
    main(p.parse_args())
