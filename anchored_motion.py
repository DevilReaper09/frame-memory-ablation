"""Project-authored Anchored Motion selector. No simulator or reader imports."""
import numpy as np


def select(history, budget):
    """Return sorted, distinct zero-based history indices, excluding the query.

    Input: uint8 RGB array with shape (H, 64, 64, 3). Budget is 8 or 16.
    Uses the whole supplied prefix; this is not a streaming writer.
    """
    history = np.asarray(history)
    if history.dtype != np.uint8 or history.ndim != 4 or history.shape[1:] != (64, 64, 3):
        raise ValueError("expected uint8 history of shape (H,64,64,3)")
    h = len(history)
    if budget not in (8, 16) or h < budget:
        raise ValueError("expected budget 8 or 16 and at least budget history frames")
    gray = history.astype(np.float32).mean(axis=-1)
    gray[:, :12] = 0
    motion = np.zeros(h)
    motion[1:] = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))
    weights = (motion > np.median(motion)).astype(float) + 1e-6

    interior = np.arange(1, h-1)
    mass = np.cumsum(weights[interior], dtype=float)
    pivots = interior[np.searchsorted(mass, (np.arange(budget-2) + 0.5)*mass[-1]/(budget-2))]
    available = np.ones(len(interior), dtype=bool)
    chosen = [0, h-1]
    for pivot in pivots:
        candidates = interior[available]   # increasing: argmin breaks ties toward the earlier frame
        choice = candidates[np.argmin(np.abs(candidates-pivot))]
        available[choice-1] = False
        chosen.append(int(choice))
    return tuple(sorted(chosen))


def self_test():
    # Six draw targets all fall at one transition; earlier available index wins distance ties.
    h = np.zeros((20,64,64,3), dtype=np.uint8)
    h[10:,12:] = 255
    expected = (0, 7, 8, 9, 10, 11, 12, 19)
    if select(h, 8) != expected:
        raise AssertionError("transition / duplicate-pivot tie fixture")
    h[:, :12] = np.arange(len(h), dtype=np.uint8)[:,None,None,None]
    if select(h, 8) != expected:
        raise AssertionError("cropped strip changed the choice")
    still = np.zeros_like(h)
    if select(still, 8) != (0,2,5,8,11,14,17,19):
        raise AssertionError("all-static fallback fixture")
    unique = select(h, 16)
    if len(set(unique)) != 16 or unique[0] != 0 or unique[-1] != 19:
        raise AssertionError("K16 exact unique endpoints")
    try:
        select(h[:7], 8)
    except ValueError:
        pass
    else:
        raise AssertionError("short history accepted")
    print("PASS: synthetic transition, tie, crop, static, K16, and short-input fixtures")


if __name__ == "__main__":
    self_test()
