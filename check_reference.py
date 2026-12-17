"""Run the synthetic fixture and boundary checks, including under python -O."""

from pathlib import Path

import numpy as np
from fixed_point_model import divide, threshold_table
from golden_model import RING_X, RING_Y, evaluate, evaluate_native, q3_map, weight_map


def check(ok, name):
    if not ok:
        raise ValueError(f"Failed: {name}")


def compare(actual, expected, name):
    check(actual.shape == expected.shape, f"{name} shape")
    diff = np.argwhere(actual != expected)
    if len(diff):
        at = tuple(map(int, diff[0]))
        raise ValueError(
            f"{name}: {len(diff)} differences, first at {at}, "
            f"expected {expected[at]}, got {actual[at]}"
        )


def check_fixture():
    with np.load(Path(__file__).with_name("fixture.npz"), allow_pickle=False) as v:
        scores, t, *_ = evaluate(v["image"])
        compare(scores, v["score"], "fixture scores")
        expected = int(v["threshold"])
        check(t == expected, f"fixture threshold expected {expected}, got {t}")
        compare(scores >= t, v["mask"], "fixture mask")


def check_frames():
    frame = np.zeros((256, 256), np.uint8)
    for image, error in [
        (frame / 255, TypeError),
        (frame.astype(int) - 1, TypeError),
        (frame.astype(int) + 256, TypeError),
        (frame[:-1], ValueError),
        (frame[..., None], ValueError),
    ]:
        try:
            evaluate(image)
        except error:
            continue
        raise ValueError("Invalid deployment input accepted")
    check(evaluate_native(frame[:-1])[0].shape == (223, 224), "native ROI")
    for image in (frame, 255 - frame):
        scores, t, *_ = evaluate(image)
        check(t == 1 and not scores.any(), "flat frame")

    for count, expected in enumerate([9, 1, 1, 3, 3, 5, 5, 9, 9, 9]):
        frame[127:130, 127:130].flat[:count] = 255
        _, _, _, support, rank, _ = evaluate(frame)
        check(
            (support[112, 112], rank[112, 112]) == (count, expected), f"support {count}"
        )

    frame.fill(0)
    frame[128, 128] = 255
    score, t, base, _, _, weights = evaluate(frame)
    peak = 65025 * 260100 * 256
    check(base[112, 112] == peak and weights[112, 112] == 8192, "isolated peak")
    check(
        score[112, 112] == peak // 8 and score[112, 112] >= t,
        "attenuation and decision",
    )
    check(t == threshold_table(score)[149], "deployed coefficient")

    probe = np.zeros_like(score)
    probe[112, 112] = 1
    frame[128, 128] = 100
    frame[128, 127] = 10
    frame[128 + RING_Y[:86], 128 + RING_X[:86]] = 1
    check(q3_map(frame, probe)[112, 112] == 19 / 218, "half-level median")
    frame.fill(0)
    frame[128, [127, 129, 126]] = [100, 100, 10]
    check(q3_map(frame, probe)[112, 112] == 10 / 110, "row-major tie")


def check_arithmetic():
    for d in range(1, 10):
        bound = d * (65025 if d <= 8 else 255)
        numerators = np.arange(bound + 1, dtype=np.uint64) * 256
        compare(
            divide(numerators, d), (numerators + d // 2) // d, f"Q8 division by {d}"
        )
        n = np.array([0, 1, d // 2, d - 1, d, 2**32 - 1 - d // 2], dtype=np.uint64)
        check(np.array_equal(divide(n, d), (n + d // 2) // d), f"division by {d}")
    q = np.array([0.0, 0.092, 0.184, np.nan, 1.0])
    out, w = weight_map(np.ones(q.shape, np.uint64), q)
    check(np.array_equal(w, [8192, 36864, 65536, 65536, 65536]), "weight boundaries")
    check(np.all(out == 1), "positive score floor")

    # A half-level median makes doubled center and neighbor energies integers.
    neighbors = np.arange(4081, dtype=np.uint64)
    scores = np.full_like(neighbors, 65025 * 260100 * 256)
    for center in range(511):
        total = center + neighbors
        q = np.divide(
            neighbors, total, out=np.full(total.shape, np.nan), where=total != 0
        )
        out, w = weight_map(scores, q)
        den = 23 * total
        exact = np.where(
            125 * neighbors >= den,
            65536,
            8192 + (7168000 * neighbors + den // 2) // np.maximum(den, 1),
        )
        check(np.array_equal(w, exact), "Q16 rational weight")
        check(
            np.array_equal(out, (scores * exact + 32768) // 65536),
            "rounded weighted score",
        )


if __name__ == "__main__":
    check_fixture()
    check_frames()
    check_arithmetic()
    print("Passed fixture, input, SBG, DSW, threshold and arithmetic checks.")
