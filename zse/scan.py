"""Detect isolated, very low contrast printing. This measures pixels, never reads text."""
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d


def faint_print(image):
    """Find faint ink on near-white stock away from ordinary dark print rows.

    A heuristic for review only. Pale watermarks can trigger it. It cannot tell
    a malicious instruction from a legitimate footnote.
    """
    grey = np.asarray(image.convert("L"))
    h, w = grey.shape
    if min(w, h) < 300:
        return False
    # Faint strokes should occupy several lines of pixels without dark edges.
    dark = np.count_nonzero(grey < 211, axis=1) > max(2, w*.003)
    pale = np.count_nonzero((grey >= 220) & (grey <= 247), axis=1)
    white = np.count_nonzero(grey >= 251, axis=1)
    gap = maximum_filter1d(dark, size=max(3, (h//180)*2+1))
    candidate = (~gap) & (white >= .65*w) & (pale > w*.025)
    return bool(np.any(np.convolve(candidate.astype(int), np.ones(6, int), mode="valid") >= 4))


def scan_file(path):
    with Image.open(path) as im:
        return faint_print(im)
