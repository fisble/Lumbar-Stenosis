"""losses.py - class-weighted CE, severity-weighted penalty (Eq. 1-2 of the paper), fat auxiliary BCE."""
import torch
import torch.nn.functional as F


def class_weights(grades, k=4):
    g = torch.as_tensor(grades)
    counts = torch.bincount(g, minlength=k).float().clamp(min=1)
    return g.numel() / (k * counts)          # N / (K * N_k), as in the original scripts


def cost_matrix(k=4, beta=1.5):
    d = (torch.arange(k).view(-1, 1) - torch.arange(k).view(1, -1)).abs().float()
    return d ** beta                            # w(y,k)=|y-k|^beta, zero on the diagonal


def total_loss(logits, fat_logits, y, mask, cw, W, cfg, lam1=0.5, lam2=0.5):
    """cfg in {ce, ord, fat, both}. Returns (loss, dict of components)."""
    logits = logits.float()                     # autocast gives fp16 logits; compute losses in fp32
    cw = cw.float() if cw is not None else None
    ce = F.cross_entropy(logits, y, weight=cw)
    loss, parts = ce, {"ce": ce.item()}
    if cfg in ("ord", "both"):
        p = logits.softmax(1)
        lo = (p * W[y]).sum(1).mean()           # expected distance cost of the predicted distribution
        loss = loss + lam1 * lo
        parts["ord"] = lo.item()
    if cfg in ("fat", "both"):
        lf = F.binary_cross_entropy_with_logits(fat_logits.squeeze(1).float(), mask)
        loss = loss + lam2 * lf
        parts["fat"] = lf.item()
    return loss, parts
