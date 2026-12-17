"""data.py - records, crops, pseudo-masks, datasets (same XML parsing rules as the original dataset.py)."""
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from scipy import ndimage as ndi
from torch.utils.data import Dataset

LEVELS = {"L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build_records(root, verbose=True):
    """One record per annotated foramen. Boxes whose PNG is missing are skipped and counted."""
    root, recs, missing = Path(root), [], 0
    for xml_path in sorted(root.rglob("*.xml")):
        try:
            r = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        slice_name = r.findtext("filename", "").replace(".png", "")
        png = xml_path.parent / f"{slice_name}.png"
        for obj in r.findall("object"):
            name, level = obj.findtext("name", ""), obj.findtext("level", "")
            if len(name) < 4 or name[3] not in "0123" or level not in LEVELS:
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                bbox = tuple(int(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            except (TypeError, ValueError):
                continue
            if not png.exists():
                missing += 1
                continue
            recs.append(dict(patient_id=xml_path.parent.name, slice_name=slice_name,
                             side=name[:3], level=level, grade=int(name[3]),
                             bbox=bbox, png_path=str(png)))
    if not recs:   # fail loudly instead of crashing later in the splitter
        n_xml = len(list(root.rglob("*.xml"))) if root.exists() else 0
        kids = sorted(p.name for p in root.iterdir())[:8] if root.is_dir() else []
        raise FileNotFoundError(
            f"No annotated foramina found under: {root}\n"
            f"  folder exists: {root.exists()} | .xml files found: {n_xml} | first entries: {kids}\n"
            f"  --data must point at the folder that contains the patient folders 0001, 0002, ... "
            f"(each with IM*.png and IM*.xml).")
    for i, r in enumerate(recs):
        r["rec_id"] = i
    if verbose:
        print(f"[data] {len(recs)} foramina, {len({r['patient_id'] for r in recs})} patients, "
              f"{missing} boxes skipped (PNG missing)")
    return recs


def load_crops(records, size, pad=5):
    """Crop each box (+pad px), resize once to size x size (bilinear), return uint8 [N,size,size]."""
    out = np.zeros((len(records), size, size), np.uint8)
    cache_path, cache_img = None, None
    for i, r in enumerate(records):
        if r["png_path"] != cache_path:
            cache_img, cache_path = Image.open(r["png_path"]).convert("L"), r["png_path"]
        w, h = cache_img.size
        x0, y0, x1, y1 = r["bbox"]
        crop = cache_img.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
        out[i] = np.asarray(crop.resize((size, size), Image.BILINEAR))
    return out


def pseudo_mask(img_u8, pct=70, k=5):
    """Bright-tissue prior: pixels >= pct-th intensity percentile of the crop, then k x k closing.
    (Edge-padded so closing does not erode the mask at the crop border.)"""
    m = img_u8 >= np.percentile(img_u8, pct)
    p = k // 2
    m = np.pad(m, p, mode="edge")
    m = ndi.binary_closing(m, structure=np.ones((k, k), bool))[p:-p, p:-p]
    return m.astype(np.uint8)


class CropDataset(Dataset):
    """Returns image tensor, grade, index (and a fat pseudo-mask when masks are given).
    Augmentation (train only): h-flip, rotation +-5 deg (applied to image AND mask), brightness/contrast jitter."""

    def __init__(self, imgs, grades, masks=None, train=False, seed=0):
        self.imgs, self.grades, self.masks, self.train = imgs, grades, masks, train
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = Image.fromarray(self.imgs[i])
        mask = Image.fromarray(self.masks[i] * 255) if self.masks is not None else None
        if self.train:
            if self.rng.random() < 0.5:
                img = ImageOps.mirror(img)
                mask = ImageOps.mirror(mask) if mask is not None else None
            ang = self.rng.uniform(-5, 5)
            img = img.rotate(ang, resample=Image.BILINEAR)
            mask = mask.rotate(ang, resample=Image.NEAREST) if mask is not None else None
            img = ImageEnhance.Brightness(img).enhance(self.rng.uniform(0.8, 1.2))
            img = ImageEnhance.Contrast(img).enhance(self.rng.uniform(0.8, 1.2))
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0).repeat(3, 1, 1)
        item = {"image": (x - MEAN) / STD, "grade": int(self.grades[i]), "idx": i}
        if mask is not None:
            item["mask"] = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))
        return item
