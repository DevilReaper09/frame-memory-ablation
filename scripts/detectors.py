"""Project thumbnail detections; source pin 821c67ec278123fbc7f0245620c3126f695d00fe8212a33a129a3ac45cdcdf15."""
import numpy as np
from scipy import ndimage

COLOURS = ("red", "green", "blue")

MAX_LABEL_DIST = 3.0

TOP = 12

def _blobs(m, min_size):
    lab, n = ndimage.label(m)
    if n == 0:
        return np.zeros((0, 2))
    cs = np.array(ndimage.center_of_mass(m, lab, range(1, n + 1)))
    sz = np.array(ndimage.sum(m, lab, range(1, n + 1)))
    return cs[sz >= min_size].reshape(-1, 2)

def whites(f):
    im = f.astype(int)
    m = (im.min(-1) > 150) & (im.max(-1) - im.min(-1) < 40)
    m[:TOP] = False
    return _blobs(ndimage.binary_closing(m, iterations=1), 4)

def colour_blob(f, c):
    im = f.astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    m = [(r > 120) & (g < 70) & (b < 70), (g > r + 20) & (g > b + 20), (b > r + 40) & (b > g + 20)][c]
    m[:6] = False
    bs = _blobs(m, 2)
    return bs[0] if len(bs) else None
