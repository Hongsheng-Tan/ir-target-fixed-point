"""Recompute Table IV from counts or verify a full run against the paper."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

NAMES = ("fixed1", "fixed1_dsw", "sbg", "sbg_dsw")
POLICIES = ("fixed_k107", "calibrated")
FRAME_SHA256 = "a849d787c68bd4e4f2773c251964e7f71a7bc13a47dced4fb2593739b9960d4a"
COLUMNS = [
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


def load(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Unexpected columns in {path}")
        for r in reader:
            name, policy = r["variant"], r["threshold_policy"]
            key = (name, policy)
            j = NAMES.index(name)
            k = (107, (110, 110, 107, 103)[j])[POLICIES.index(policy)]
            if key in rows or None in r:
                raise ValueError(f"Duplicate or malformed row {key}")
            flags = tuple(
                int(r[c]) for c in ("SBG", "DSW", "k_numerator", "k_denominator")
            )
            if flags != (j // 2, j % 2, k, 256):
                raise ValueError(f"Unexpected configuration {key}")
            ra, rd, ef, ea, bad, bg = (int(r[c]) for c in COLUMNS[6:12])
            if not (
                ra == 4832
                and 0 <= rd <= ra
                and ef >= 0
                and 0 < ea == rd + ef
                and 0 <= bad <= bg == ra * 50147
            ):
                raise ValueError(f"Inconsistent counts {key}")
            pd, pf, far = 100 * rd / ra, 100 * ef / ea, 1e6 * bad / bg
            for metric, value in (("Pd", pd), ("Pf", pf)):
                lo, hi = float(r[metric + "_low95"]), float(r[metric + "_high95"])
                if not (
                    abs(float(r[metric + "_percent"]) - value) < 1e-9
                    and 0 <= lo <= value <= hi <= 100
                ):
                    raise ValueError(f"Invalid {metric} or interval {key}")
            rows[key] = (
                k,
                rd,
                ef,
                bad,
                pd,
                pf,
                far,
                *(float(r[c]) for c in COLUMNS[14:]),
            )
    if len(rows) != 8:
        raise ValueError("Expected eight distinct ablation rows")
    return rows


def verify(folder, expected):
    actual = load(folder / "ablation_rebuilt.csv")
    for key in expected:
        if any(abs(a - b) > 1e-9 for a, b in zip(actual[key], expected[key])):
            raise ValueError(f"Rebuilt statistics differ for {key}")
    # Digest of the ordered frame IDs, thresholds, score hashes and eligibility.
    if (
        hashlib.sha256((folder / "frame_checks.csv").read_bytes()).hexdigest()
        != FRAME_SHA256
    ):
        raise ValueError("Frame hashes, thresholds or eligibility differ")
    q = json.loads((folder / "quantization.json").read_text(encoding="utf-8"))
    if (
        q["frames"],
        q["pixels"],
        q["changed_pixels"],
        q["frames_with_changed_counts"],
    ) != (4832, 242450432, 0, 0):
        raise ValueError("Table IX counts differ")
    for field, value, digits in [
        ("score_mae", 2.971625, 6),
        ("score_rmse", 75.781816, 6),
        ("max_score_error", 52550.351, 3),
        ("max_threshold_error", 21969.045, 3),
        ("max_score_error_over_global_peak", 1.818061e-5, 11),
    ]:
        if round(q[field], digits) != value:
            raise ValueError(f"Table IX mismatch for {field}")
    print("Verified 5,098 frames, eight rows and intervals, and Table IX.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-results", type=Path, metavar="DIR")
    args = parser.parse_args()
    rows = load(Path(__file__).with_name("ablation_counts_and_intervals.csv"))
    print("Variant      Threshold policy  k         Pd (%)   Pf (%)  FAR (x10^-6)")
    for policy in POLICIES:
        for name in NAMES:
            k, _, _, _, pd, pf, far, *_ = rows[name, policy]
            print(
                f"{name:<12} {policy:<17} {k:>3}/256   {pd:>7.2f} {pf:>8.2f} {far:>12.2f}"
            )
    if args.verify_results:
        verify(args.verify_results, rows)


if __name__ == "__main__":
    main()
