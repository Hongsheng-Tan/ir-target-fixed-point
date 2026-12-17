"""Rebuild Table IV, the Fig. 14 interval data and Table IX from the original BMPs."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from fixed_point_model import threshold_table
from float_reference import continuous
from golden_model import K_NUMERATOR, ablation_maps
from PIL import Image

CAL = {f"data{i}": 399 for i in range(6, 10)}
TEST = {"data5": 3000, "data16": 499, "data19": 1599}
NAMES = ("fixed1", "fixed1_dsw", "sbg", "sbg_dsw")
POLICIES = ("fixed_k107", "calibrated")
SEED = 20261206
Y, X = np.ogrid[16:240, 16:240]


def labels(root, seq, n):
    with ZipFile(root / "data_label.zip") as archive:
        lines = archive.read(seq + ".txt").decode("utf-8-sig").splitlines()[1:]
    if len(lines) != n:
        raise ValueError(f"Expected {n} frame labels for {seq}, got {len(lines)}")
    result = []
    for i, line in enumerate(lines):
        fields = line.split()
        if fields[0] != f"frame:{i}":
            raise ValueError(f"Unexpected label order in {seq} at {i}")
        point = None
        if int(fields[1]) == 1:
            x, y = map(int, fields[3:5])
            if 19 <= x <= 236 and 19 <= y <= 236:
                point = (x, y)
        result.append((i, point))
    return result


def counts(mask, disk):
    """One annotation. One intersecting component can match, every other is false."""
    remaining = set(zip(*np.nonzero(mask)))
    components = 0
    while remaining:
        stack = [remaining.pop()]
        components += 1
        while stack:
            y, x = stack.pop()
            for row in (y - 1, y, y + 1):
                for col in (x - 1, x, x + 1):
                    if (row, col) in remaining:
                        remaining.remove((row, col))
                        stack.append((row, col))
    matched = int(mask[disk].any())
    return matched, components - matched, int(np.count_nonzero(mask & ~disk))


def quantization(image, score, threshold, disk, fixed_counts):
    ref, ref_t = continuous(image)
    diff = np.abs(score / 256.0 - ref)
    mask = ref >= ref_t
    return [
        float(ref.max()),
        float(diff.max()),
        float(diff.sum()),
        float((diff**2).sum()),
        abs(threshold / 256 - ref_t),
        int(np.count_nonzero(mask != (score >= threshold))),
        int(counts(mask, disk)[:2] != fixed_counts[:2]),
    ]


def batch(job):
    root, seq, rows, fitted = job
    grid = np.zeros((4, 2, 257), dtype=np.int64)
    frames = []
    with ZipFile(root / (seq + ".zip")) as archive:
        for i, target in rows:
            with archive.open(f"{seq}/{i}.bmp") as f, Image.open(f) as im:
                image = np.array(im.convert("L"))
            if fitted is None and target is None:
                continue
            maps, threshold = ablation_maps(image)
            if fitted is not None:
                digest = hashlib.sha256(
                    maps[3].astype("<u8", copy=False).tobytes()
                ).hexdigest()
                frames.append([seq, i, threshold, digest, [], []])
            if target is None:
                continue
            x, y = target
            disk = (X - x) ** 2 + (Y - y) ** 2 <= 9
            for j, score in enumerate(maps):
                # Index by the numerator 0..256, in increasing order.
                ts = threshold_table(score)[::-1]
                if fitted is None:
                    grid[j, 0] += score[disk].max() >= ts
                    bg = np.sort(score[~disk])
                    grid[j, 1] += bg.size - np.searchsorted(bg, ts, side="left")
                else:
                    for k in (K_NUMERATOR, fitted[j]):
                        frames[-1][4].append(counts(score >= ts[k], disk))
            if fitted is not None:
                frames[-1][5] = quantization(
                    image, maps[3], threshold, disk, frames[-1][4][6]
                )
    return grid, frames


def sequence(pool, root, seq, n, fitted=None):
    rows = labels(root, seq, n)
    jobs = [(root, seq, rows[i : i + 32], fitted) for i in range(0, n, 32)]
    grid = np.zeros((4, 2, 257), dtype=np.int64)
    frames = []
    for part, group in pool.map(batch, jobs):
        grid += part
        frames.extend(group)
    valid = sum(target is not None for _, target in rows)
    print(f"{seq}: {valid}/{n} eligible", flush=True)
    return valid, grid, frames


def calibrate(pool, root):
    rates, allowed = [], []
    for seq, n in CAL.items():
        valid, grid, _ = sequence(pool, root, seq, n)
        if valid != n:
            raise ValueError(f"Expected {n} eligible calibration frames for {seq}")
        rates.append(grid[:, 0] / valid)
        allowed.append(grid[:, 1] * 10000 <= valid * (224 * 224 - 29))
    macro = np.where(np.all(allowed, axis=0), np.mean(rates, axis=0), -1)
    numerators = []
    for name, curve in zip(NAMES, macro):
        if curve.max() < 0:
            raise ValueError(f"No feasible threshold for {name}")
        numerators.append(int(np.flatnonzero(curve == curve.max())[-1]))
    print("Refitted k numerators", dict(zip(NAMES, numerators)), flush=True)
    return numerators


def intervals(groups):
    """Sample contiguous 50-frame blocks within each sequence, keeping its weight."""
    rng = np.random.default_rng(SEED)
    draws = np.zeros((10000, 8, 2))
    n = 0
    for group in groups:
        m = len(group)
        n += m
        starts = np.arange(0, m, 50)
        sizes = np.minimum(50, m - starts)
        blocks = np.add.reduceat(group[:, :, :2], starts, axis=0)
        b = len(starts)
        sample = rng.multinomial(b, np.full(b, 1 / b), size=len(draws))
        sums = sample @ blocks.reshape(b, -1)
        draws += (sums * m / (sample @ sizes)[:, None]).reshape(draws.shape)
    pd = 100 * draws[:, :, 0] / n
    pf = 100 * draws[:, :, 1] / draws.sum(axis=2)
    return np.column_stack(
        [np.quantile(a, level, axis=0) for a in (pd, pf) for level in (0.025, 0.975)]
    )


def save_results(out, frames, fitted):
    groups = [np.array([r[4] for r in frames if r[0] == seq and r[4]]) for seq in TEST]
    eligible = list(map(len, groups))
    if eligible != [3000, 470, 1362]:
        raise ValueError(f"Unexpected eligible frame counts {eligible}")
    n = sum(eligible)
    totals = np.concatenate(groups).sum(axis=0)
    bounds = intervals(groups)
    with (out / "ablation_rebuilt.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "variant",
                "SBG",
                "DSW",
                "threshold_policy",
                "k_numerator",
                "k_denominator",
                "Ra",
                "Rd",
                "Ef",
                "Ea",
                "false_pixels",
                "background_pixels",
                "Pd_percent",
                "Pf_percent",
                "Pd_low95",
                "Pd_high95",
                "Pf_low95",
                "Pf_high95",
            ]
        )
        for i, (rd, ef, bad) in enumerate(totals):
            j, policy = divmod(i, 2)
            k = fitted[j] if policy else K_NUMERATOR
            writer.writerow(
                [
                    NAMES[j],
                    j // 2,
                    j % 2,
                    POLICIES[policy],
                    k,
                    256,
                    n,
                    rd,
                    ef,
                    rd + ef,
                    bad,
                    n * (224 * 224 - 29),
                    100 * rd / n,
                    100 * ef / (rd + ef),
                    *bounds[i],
                ]
            )
    with (out / "frame_checks.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["sequence", "frame", "threshold_q8", "sha256_scores_le_u64", "eligible"]
        )
        writer.writerows([*r[:4], int(bool(r[4]))] for r in frames)
    errors = np.array([r[5] for r in frames if r[5]])
    pixels = n * 224 * 224
    summary = {
        "frames": n,
        "pixels": pixels,
        "score_mae": errors[:, 2].sum() / pixels,
        "score_rmse": np.sqrt(errors[:, 3].sum() / pixels),
        "max_score_error": errors[:, 1].max(),
        "max_threshold_error": errors[:, 4].max(),
        "max_score_error_over_global_peak": errors[:, 1].max() / errors[:, 0].max(),
        "changed_pixels": int(errors[:, 5].sum()),
        "frames_with_changed_counts": int(errors[:, 6].sum()),
    }
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "quantization.json").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Folder of original ZIP archives"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = args.data_dir
    for name in ("data_label", *CAL, *TEST):
        if not (root / (name + ".zip")).is_file():
            parser.error(f"Missing {name}.zip in {root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    with ProcessPoolExecutor(args.workers) as pool:
        fitted = calibrate(pool, root)
        for seq, n in TEST.items():
            _, _, group = sequence(pool, root, seq, n, fitted)
            frames.extend(group)
    save_results(args.output_dir, frames, fitted)


if __name__ == "__main__":
    main()
