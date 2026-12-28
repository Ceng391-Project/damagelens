import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .. import DATA_DIR

CLASSES = ["background", "no-damage", "minor", "major", "destroyed"]  # mask value 255 = un-classified building
HAZARD = {
    "mexico-earthquake": "earthquake", "palu-tsunami": "tsunami", "sunda-tsunami": "tsunami",
    "midwest-flooding": "flood", "nepal-flooding": "flood",
    "hurricane-harvey": "hurricane", "hurricane-florence": "hurricane", "hurricane-michael": "hurricane", "hurricane-matthew": "hurricane",
    "joplin-tornado": "tornado", "moore-tornado": "tornado", "tuscaloosa-tornado": "tornado",
    "socal-fire": "fire", "santa-rosa-wildfire": "fire", "woolsey-fire": "fire", "portugal-wildfire": "fire", "pinery-bushfire": "fire",
    "guatemala-volcano": "volcano", "lower-puna-volcano": "volcano",
}


def load_xbd512(split: str, root: Path = DATA_DIR / "xbd512"):
    # written by experiments/multi-hazard/xbd_prep.py; x = pre RGB + post RGB (N, 512, 512, 6)
    x = np.load(root / f"{split}_x.npy", mmap_mode="r")
    y = np.load(root / f"{split}_y.npy", mmap_mode="r")
    return x, y, json.load(open(root / f"{split}_events.json"))


# ---- full-resolution xBD (#10) -------------------------------------------------------------------------------
# data/xbd_full/<split>/<k>_{pre,post,mask}.png hold the parquet bytes unchanged (no resize, no re-encode);
# data/xbd_full/index.json lists every sample with its split, event and position inside that split.
FULL_ROOT = DATA_DIR / "xbd_full"
SPLITS = ("train", "tier3", "hold", "test")


def event_of(image_name: str) -> str:
    return image_name.split("/")[-1].rsplit("_", 1)[0]


def prep_full(src: Path = DATA_DIR / "xbd", dst: Path = FULL_ROOT, splits=SPLITS, log=print) -> list[dict]:
    import pyarrow.parquet as pq
    index = []
    for split in splits:
        (dst / split).mkdir(parents=True, exist_ok=True); k = 0
        for f in sorted(src.glob(f"{split}-*.parquet")):  # same file and row order as experiments/multi-hazard/xbd_prep.py
            for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["image_name", "t1_image", "t2_image", "t2_mask"]):
                for r in b.to_pylist():
                    base = dst / split / f"{k:05d}"
                    for key, suffix in (("t1_image", "pre"), ("t2_image", "post"), ("t2_mask", "mask")):
                        out = base.parent / f"{base.name}_{suffix}.png"
                        if not out.exists():
                            out.write_bytes(r[key]["bytes"])
                    index.append(dict(id=f"{split}/{k:05d}", split=split, k=k, name=r["image_name"], event=event_of(r["image_name"])))
                    k += 1
            log(f"{split} {f.name} {k}")
    json.dump(index, open(dst / "index.json", "w"))
    return index


def tier3_parts(events: list[str]) -> np.ndarray:
    # 0 train, 1 val, 2 test; per event, deterministic (sorted events, fixed seed): the same split as xbd_train.py after #21
    rng = np.random.default_rng(0)
    part = np.zeros(len(events), np.int8)
    for e in sorted(set(events)):
        idx = np.array([i for i, x in enumerate(events) if x == e]); rng.shuffle(idx)
        n = len(idx); part[idx[: int(.2 * n)]] = 2; part[idx[int(.2 * n): int(.3 * n)]] = 1
    return part


def full_split(which: str, root: Path = FULL_ROOT) -> list[dict]:
    """train = train + 70% tier3, val = hold + 10% tier3, test = test + 20% tier3 (per event)."""
    index = json.load(open(root / "index.json"))
    t3 = [r for r in index if r["split"] == "tier3"]
    part = tier3_parts([r["event"] for r in t3])
    own = {"train": "train", "val": "hold", "test": "test"}[which]
    want = {"train": 0, "val": 1, "test": 2}[which]
    return [r for r in index if r["split"] == own] + [r for r, p in zip(t3, part, strict=True) if p == want]


def read_full(rec: dict, root: Path = FULL_ROOT, downsample: int = 1):
    """(pre+post uint8 HxWx6, mask uint8 HxW with 0-4 and 255 = un-classified). downsample=2 reproduces the 512 px prep."""
    def img(suffix, mask=False):
        im = Image.open(io.BytesIO((root / f"{rec['id']}_{suffix}.png").read_bytes()))
        im = im if mask else im.convert("RGB")
        if downsample > 1:
            size = (im.width // downsample, im.height // downsample)
            im = im.resize(size, Image.NEAREST if mask else Image.BOX)
        return np.array(im, dtype=np.uint8)
    return np.concatenate([img("pre"), img("post")], -1), img("mask", mask=True)
