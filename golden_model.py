"""Deployed SBG, CWC, IDG, DSW and frame-adaptive threshold (FATD)."""

import numpy as np
from fixed_point_model import Q8, bs_stats, from_stats, tc_stats, threshold_table

MARGIN = 16
K_NUMERATOR = 107
K_DENOMINATOR = 256
Q0 = 23 / 125
Q16 = 65536
OFFSETS = np.array([(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)])
dy, dx = np.mgrid[-10:11, -10:11]
ring = (dx * dx + dy * dy >= 49) & (dx * dx + dy * dy <= 100)
RING_Y, RING_X = dy[ring], dx[ring]


def _b_map(image, margin=MARGIN):
    flat = (
        np.lib.stride_tricks.sliding_window_view(image, (3, 3))
        .reshape(image.shape[0] - 2, image.shape[1] - 2, 9)
        .astype(np.int16)
    )
    h, w = image.shape[0] - 2 * margin, image.shape[1] - 2 * margin
    start = margin - 1

    def take(a, dy, dx):
        return a[start + dy : start + dy + h, start + dx : start + dx + w]

    maximum = flat.max(axis=-1)
    centre = take(flat, 0, 0)
    background = np.maximum.reduce(
        [take(maximum, y, x) for y, x in ((-3, 0), (3, 0), (0, -3), (0, 3))]
    )
    limit = 2 * background + np.maximum(centre.max(axis=-1) - background, 0)
    support = (2 * centre > limit[..., None]).sum(axis=-1).astype(np.uint8)
    rank = np.select(
        (support == 0, support <= 2, support <= 4, support <= 6),
        (9, 1, 3, 5),
        default=9,
    ).astype(np.uint8)
    texture = tc_stats(image, 5, margin)
    score = np.zeros((h, w), np.uint64)
    for n in (1, 3, 5, 9):
        candidate = from_stats(bs_stats(image, 3, n, n, margin), texture, n, n, Q8)
        score[rank == n] = candidate[rank == n]
    return score, support, rank


def q3_map(image, score, margin=MARGIN):
    q = np.full(score.shape, np.nan)
    y, x = np.nonzero(score)
    gy, gx = y + margin, x + margin
    if not len(y):
        return q
    patches = image[gy[:, None] + OFFSETS[:, 0], gx[:, None] + OFFSETS[:, 1]]
    best = patches.argmax(axis=1)
    ay, ax = gy + OFFSETS[best, 0], gx + OFFSETS[best, 1]
    width = image.shape[1]
    anchors, inverse = np.unique(ay * width + ax, return_inverse=True)
    ay, ax = anchors // width, anchors % width
    background = np.median(image[ay[:, None] + RING_Y, ax[:, None] + RING_X], axis=1)
    patch = image[ay[:, None] + OFFSETS[:, 0], ax[:, None] + OFFSETS[:, 1]].astype(
        float
    )
    energy = np.maximum(patch - background[:, None], 0)
    total = energy.sum(axis=1)
    centre = energy[:, 4]
    value = np.full(len(anchors), np.nan)
    np.divide(total - centre, total, out=value, where=total > 0)
    q[y, x] = value[inverse]
    return q


def weight_map(score, q):
    ramp = np.minimum(np.nan_to_num(q, nan=Q0) / Q0, 1)
    weights = np.floor(Q16 * (0.125 + 0.875 * ramp) + 0.5).astype(np.uint64)
    value = (score * weights + Q16 // 2) // Q16
    return np.where(score > 0, np.maximum(value, 1), 0).astype(np.uint64), weights


def _validate(image, native=False):
    a = np.asarray(image)
    if a.dtype != np.uint8:
        raise TypeError("Expected uint8 grayscale pixels in [0, 255].")
    if not native and a.shape != (256, 256):
        raise ValueError("The deployed detector requires shape (256, 256).")
    if a.ndim != 2 or min(a.shape) <= 2 * MARGIN:
        raise ValueError("Expected a 2-D frame with both dimensions above 32.")
    # Keep the Q8 frame sum and mean rounding term inside uint64.
    if (a.shape[0] - 32) * (a.shape[1] - 32) > 2**22:
        raise ValueError("Too many pixels for the uint64 accumulator.")
    return a


def _evaluate(image):
    base, support, rank = _b_map(image)
    weighted, weights = weight_map(base, q3_map(image, base))
    threshold = int(threshold_table(weighted)[K_DENOMINATOR - K_NUMERATOR])
    return weighted, threshold, base, support, rank, weights


def evaluate(image):
    """Return Q8 scores, Q8 threshold, Q8 base, support, N and Q16 weights.

    Input is a 256 by 256 uint8 grayscale frame. Output (0, 0) corresponds
    to input (16, 16). A pixel is retained when score >= threshold.
    """
    return _evaluate(_validate(image))


def evaluate_native(image):
    """Software-only evaluation at native resolution with a 16-pixel border."""
    return _evaluate(_validate(image, native=True))


def ablation_maps(image):
    """Table IV. Keep the same IDG window and ROI in every configuration."""
    image = _validate(image)
    weighted, threshold, base, *_ = _evaluate(image)
    fixed = from_stats(
        bs_stats(image, 3, 1, 1, MARGIN), tc_stats(image, 5, MARGIN), 1, 1, Q8
    )
    fixed_dsw, _ = weight_map(fixed, q3_map(image, fixed))
    return (fixed, fixed_dsw, base, weighted), threshold
