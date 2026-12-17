"""Continuous float64 reference for Table IX. No fixed-point helpers are used."""

import numpy as np

PATCH = np.array([(y, x) for y in range(-1, 2) for x in range(-1, 2)])
RING = np.array(
    [
        (y, x)
        for y in range(-10, 11)
        for x in range(-10, 11)
        if 49 <= x * x + y * y <= 100
    ]
)


def _contrast(a):
    # The 224x224 ROI needs three more cell centers on each side.
    cells = np.stack([a[13 + y : 243 + y, 13 + x : 243 + x] for y, x in PATCH], axis=2)
    ranked = np.sort(cells, axis=2)[:, :, ::-1]

    def cell(y, x):
        return ranked[3 + y : 227 + y, 3 + x : 227 + x]

    center = cell(0, 0)
    around = [cell(3, 0), cell(-3, 0), cell(0, 3), cell(0, -3)]
    b = np.maximum.reduce([p[:, :, 0] for p in around])
    limit = b + 0.5 * np.maximum(center[:, :, 0] - b, 0)
    support = (center > limit[:, :, None]).sum(axis=2)
    n = np.array([9, 1, 1, 3, 3, 5, 5, 9, 9, 9])[support]
    yy, xx = np.indices(n.shape)

    def mean(p):
        return np.cumsum(p, dtype=np.int32, axis=2)[yy, xx, n - 1] / n

    level = mean(center)
    return level * np.maximum(level - np.maximum.reduce(list(map(mean, around))), 0)


def _gradient(a):
    def view(y, x):
        return a[16 + y : 240 + y, 16 + x : 240 + x]

    out = np.zeros((224, 224), np.float64)
    for dy, dx in [(0, 1), (-1, 0), (0, -1), (1, 0)]:
        total = np.zeros_like(out)
        count = np.zeros_like(out)
        for d in (1, 2):
            # Diagonals belong to the left and right sectors.
            radius = d - abs(dy)
            for offset in range(-radius, radius + 1):
                y, x = dy * d + abs(dx) * offset, dx * d + abs(dy) * offset
                grad = view(y - dy, x - dx) - view(y, x)
                total += np.maximum(grad, 0) ** 2
                count += grad > 0
        out += total / np.maximum(count, 1)
    return out


def continuous(image):
    """Return physical scores and threshold for a deployed-size image."""
    if image.dtype != np.uint8 or image.shape != (256, 256):
        raise ValueError("Expected a 256 by 256 uint8 image.")
    a = image.astype(np.int32)
    response = _contrast(a) * _gradient(a)
    y, x = np.nonzero(response)
    if not len(y):
        return response, 1 / 256
    y0, x0 = y + 16, x + 16
    search = np.stack([a[y0 + dy, x0 + dx] for dy, dx in PATCH])
    dy, dx = PATCH[search.argmax(axis=0)].T
    anchors, back = np.unique((y0 + dy) * 256 + x0 + dx, return_inverse=True)
    ay, ax = divmod(anchors[:, None], 256)
    pixels = a[ay + RING[:, 0], ax + RING[:, 1]]
    pixels.partition((85, 86), axis=1)
    median = (pixels[:, 85] + pixels[:, 86]) * 0.5
    energy = np.maximum(a[ay + PATCH[:, 0], ax + PATCH[:, 1]] - median[:, None], 0)
    total = energy.sum(axis=1)
    q = np.divide(total - energy[:, 4], total, out=np.ones_like(total), where=total > 0)
    response[y, x] *= (0.125 + 0.875 * np.minimum(1, q / 0.184))[back]
    threshold = (107 * response.max() + 149 * response[y, x].mean()) / 256
    return response, threshold
