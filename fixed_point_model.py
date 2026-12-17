"""Integer arithmetic for CWC, IDG, fusion and the frame threshold.

Use golden_model.evaluate for the deployed detector.

All arithmetic in this file is integer. Rounding is floor or nearest-half-up.
Output integer / 2**fo is the physical saliency. Intermediate products retain
all bits; only top-N means, IDG means and final output are rounded.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Format:
    name: str
    fb: int
    ft: int
    fo: int
    rounding: str = "nearest"


Q8 = Format("q8", 8, 8, 8)


def divide(n, d, rounding="nearest", reciprocal=True):
    """Exact small-divisor integer division via reciprocal and one correction.

    For n<2**P, ceil(2**P/d) produces floor(n/d) or one more. P=32 here;
    RTL can reduce P to the proven numerator width. d=1 is a bypass.
    """
    n = np.asarray(n, dtype=np.uint64)
    d = np.asarray(d, dtype=np.uint64)
    if np.any(d == 0):
        raise ValueError("zero divisor")
    if rounding == "nearest":
        n = n + d // 2
    elif rounding != "floor":
        raise ValueError(rounding)
    if np.any(n >= 2**32):
        raise ValueError("small-divider numerator exceeds contract")
    if not reciprocal:
        return n // d
    recip = ((np.uint64(1) << np.uint64(32)) + d - 1) // d
    q = (n * recip) >> np.uint64(32)
    return q - (q * d > n).astype(np.uint64)


def image8(image):
    a = np.asarray(image)
    if a.ndim != 2 or np.any(a < 0) or np.any(a > 255) or np.any(a != np.floor(a)):
        raise ValueError("8-bit nonnegative integer image required")
    return a.astype(np.int64)


def bs_stats(image, cell, n1, n2, margin):
    a = image8(image)
    if (
        cell % 2 != 1
        or cell < 1
        or not (1 <= n1 <= cell * cell and 1 <= n2 <= cell * cell)
    ):
        raise ValueError("cell/Top-N")
    if margin < (3 * cell - 1) // 2:
        raise ValueError("BS margin")
    patches = np.lib.stride_tricks.sliding_window_view(a, (cell, cell))
    if n1 == n2 == 1:
        csum = bsum = patches.max(axis=(-2, -1))
    else:
        flat = patches.reshape(*patches.shape[:2], cell * cell)
        top = np.partition(flat, cell * cell - max(n1, n2), axis=-1)[
            ..., -max(n1, n2) :
        ]
        top.sort(axis=-1)
        csum = top[..., -n1:].sum(axis=-1)
        bsum = top[..., -n2:].sum(axis=-1)
    start = margin - cell // 2
    h, w = a.shape[0] - 2 * margin, a.shape[1] - 2 * margin

    def take(arr, dy, dx):
        return arr[start + dy : start + dy + h, start + dx : start + dx + w]

    c = take(csum, 0, 0)
    b = np.maximum.reduce(
        [
            take(bsum, dy, dx)
            for dy, dx in ((cell, 0), (-cell, 0), (0, cell), (0, -cell))
        ]
    )
    return c.astype(np.uint64), b.astype(np.uint64)


def tc_stats(image, size, margin):
    a = image8(image)
    rad = size // 2
    if size < 3 or size % 2 != 1 or margin < rad:
        raise ValueError("TC size/margin")
    h, w = a.shape[0] - 2 * margin, a.shape[1] - 2 * margin
    sums = np.zeros((4, h, w), np.uint64)
    counts = np.zeros((4, h, w), np.uint64)

    def pix(y, x):
        return a[margin + y : margin + y + h, margin + x : margin + x + w]

    for y in range(-rad, rad + 1):
        for x in range(-rad, rad + 1):
            if x == y == 0:
                continue
            if abs(x) >= abs(y):
                sector = 0 if x > 0 else 2
                ny, nx = y, x + (-1 if x > 0 else 1)
            else:
                sector = 1 if y < 0 else 3
                ny, nx = y + (1 if y < 0 else -1), x
            g = np.maximum(pix(ny, nx) - pix(y, x), 0)
            sums[sector] += (g * g).astype(np.uint64)
            counts[sector] += (g > 0).astype(np.uint64)
    return sums, counts


def from_stats(bstats, tstats, n1, n2, fmt, reciprocal=True):
    csum, bsum = bstats
    sums, counts = tstats
    c = divide(csum << np.uint64(fmt.fb), n1, fmt.rounding, reciprocal)
    b = divide(bsum << np.uint64(fmt.fb), n2, fmt.rounding, reciprocal)
    delta = np.maximum(c.astype(np.int64) - b.astype(np.int64), 0).astype(np.uint64)
    bs = c * delta  # 2*fb fractional bits
    means = divide(
        sums << np.uint64(fmt.ft), np.maximum(counts, 1), fmt.rounding, reciprocal
    )
    tc = means.sum(axis=0, dtype=np.uint64)
    product = bs * tc
    if np.any(bs > 65025 * (1 << (2 * fmt.fb))) or np.any(tc > 260100 * (1 << fmt.ft)):
        raise AssertionError("stage bound exceeded")
    shift = 2 * fmt.fb + fmt.ft - fmt.fo
    if shift > 0:
        if fmt.rounding == "nearest":
            product = product + np.uint64(1 << (shift - 1))
        result = product >> np.uint64(shift)
    elif shift < 0:
        result = product << np.uint64(-shift)
    else:
        result = product
    if np.any(result > 16913002500 * (1 << fmt.fo)):
        raise AssertionError("output bound exceeded")
    return result


def threshold_table(s):
    """Thresholds in descending k order, from 256/256 to 0/256."""
    s = np.asarray(s, dtype=np.uint64)
    selected = s[s > 0]
    if not selected.size:
        return np.ones(257, np.uint64)
    count = np.uint64(selected.size)
    mean = (selected.sum(dtype=np.uint64) + count // 2) // count
    k = np.arange(256, -1, -1, dtype=np.uint64)
    return (k * s.max() + (256 - k) * mean + 255) >> np.uint64(8)
