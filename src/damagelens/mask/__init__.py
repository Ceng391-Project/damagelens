from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class MaskParams:
    bright: int = 150     # every channel above this
    grey: int = 20        # max - min channel below this: snow and cloud are almost colourless
    smooth: float = 0.08  # local std of the grey level (0..1) below this: roofs and rubble have edges, snow fields and cloud do not
    min_area: int = 1600  # px; at 0.5 m GSD 400 m², larger than most single white roofs
    grow: int = 0         # px; widens the mask over the soft edges of snow patches and cloud

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT = MaskParams()  # chosen by damagelens-mask calibrate, see docs/snow-cloud-mask.md


def missing_mask(rgb: np.ndarray) -> np.ndarray:
    # mosaics leave pixels outside every scene at (0, 0, 0)
    return np.asarray(rgb).max(-1) == 0


def local_std(grey: np.ndarray, size: int = 7) -> np.ndarray:
    mean = ndimage.uniform_filter(grey, size); sq = ndimage.uniform_filter(grey * grey, size)
    return np.sqrt(np.clip(sq - mean * mean, 0, None))


def features(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(rgb)
    lo, hi = rgb.min(-1).astype(np.int16), rgb.max(-1).astype(np.int16)
    return lo, hi - lo, local_std(rgb.astype(np.float32).mean(-1) / 255)


def mask_from_features(lo, spread, std, p: MaskParams = DEFAULT) -> np.ndarray:
    m = (lo > p.bright) & (spread < p.grey) & (std < p.smooth)
    m = ndimage.binary_closing(m, iterations=2, border_value=1)  # border 1: the default would erode masks touching the tile edge
    if p.min_area > 1:
        lab, n = ndimage.label(m)
        if n:
            keep = np.bincount(lab.ravel(), minlength=n + 1) >= p.min_area; keep[0] = False
            m = keep[lab]
    if p.grow:
        m = ndimage.binary_dilation(m, iterations=p.grow)
    return m


def snow_cloud_mask(rgb: np.ndarray, p: MaskParams = DEFAULT) -> np.ndarray:
    return mask_from_features(*features(rgb), p)


def unusable(pre: np.ndarray | None, post: np.ndarray, p: MaskParams = DEFAULT, use_pre: bool = False) -> np.ndarray:
    # True where a pixel must be left out of prediction and evaluation; the pre date is usually a snow-free summer image,
    # so its mask is off by default and only its missing pixels count
    m = missing_mask(post) | snow_cloud_mask(post, p)
    if pre is not None:
        m |= missing_mask(pre)
        if use_pre:
            m |= snow_cloud_mask(pre, p)
    return m
