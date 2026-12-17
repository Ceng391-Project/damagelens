import numpy as np
from scipy.ndimage import shift as nd_shift
from skimage.color import rgb2gray
from skimage.filters import window as make_window
from skimage.registration import phase_cross_correlation


def estimate_shift(reference: np.ndarray, moving: np.ndarray, upsample: int = 4, window: bool = False) -> np.ndarray:
    # returns the (dy, dx) that moves `moving` onto `reference`.
    # window=True tapers both images with a Hann window first: without it the tile borders dominate the spectrum and the
    # correlation peak often snaps onto an axis (dx = 0 or dy = 0), see docs/alignment.md
    a, b = rgb2gray(reference), rgb2gray(moving)
    if window:
        w = make_window("hann", a.shape); a, b = a * w, b * w
    return phase_cross_correlation(a, b, upsample_factor=upsample)[0]


def apply_shift(img: np.ndarray, shift: np.ndarray) -> np.ndarray:
    s = (shift[0], shift[1]) + (0,) * (img.ndim - 2)
    return np.clip(nd_shift(img.astype(np.float32), s, order=1, mode="nearest"), 0, 255).astype(img.dtype)


def register_phase(reference: np.ndarray, moving: np.ndarray, max_shift: float = 40.0, window: bool = False):
    # shifts above max_shift are almost always a wrong correlation peak, not real misregistration
    sh = estimate_shift(reference, moving, window=window)
    if float(np.hypot(*sh)) > max_shift:
        return moving, np.zeros(2), False
    return apply_shift(moving, sh), sh, True
