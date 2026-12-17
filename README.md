# Infrared small-target detection | PC fixed-point reference

Version **1.0.0-rc2** reproduces the deployed pixel scores and decisions, the eight single-target configurations in Table IV, the interval endpoints in Fig. 14, and the quantization comparison in Table IX. The examples below run from the directory containing this file.

## Quick check with the synthetic frame

Use Python 3.12. The tested environment used Python 3.12.16, NumPy 2.3.5 and Pillow 13.0.0. Create a virtual environment with `python -m venv .venv` and activate it using `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

    python -m pip install -r requirements.txt
    python check_reference.py
    python recompute_ablation_table.py

The self-test compares all 50,176 Q8 scores, the frame threshold and the mask against the frozen outputs in `fixture.npz`. It exercises all support counts, uniform frames, an isolated peak, tied anchors, a half-level median, invalid inputs and rounding boundaries. It checks the Q8 means against direct division and Q16 weights against an integer formula over all 511 × 4,081 doubled center and neighbor energy pairs. A failed check exits with an error even with Python optimization enabled.

The last command validates the eight rows in `ablation_counts_and_intervals.csv` and prints metrics from the stored counts. Use the next section to compute the counts and intervals from images.

## Rebuild from the public images

Obtain the [Hui et al. dataset on Science Data Bank](https://doi.org/10.11922/sciencedb.902) under its own terms. Put these **original ZIP archives** together in a directory named `data`, or replace `data` below with its path.

    data_label.zip   data6.zip   data7.zip   data8.zip   data9.zip
    data5.zip        data16.zip  data19.zip

The script reads entries such as `data5/0.bmp` and the corresponding `data5.txt` in the label archive. Frame IDs start at zero. Pillow converts each image to grayscale with `convert("L")`. Some channels differ in data16, so taking only the first channel changes the results.

    python run_experiments.py --data-dir data --output-dir results --workers 4
    python recompute_ablation_table.py --verify-results results

Use a separate output folder to preserve an earlier run. Reduce the worker count to limit memory use. The first command computes all results from the images and labels without reading the stored ablation CSV. The second checks the three outputs.

* **ablation_rebuilt.csv** contains the eight counts, rates and 95% interval pairs. Each variant has one row for the shared coefficient and one for separate calibration. With SBG and DSW enabled at 107/256, expect 4,709 matches and 1,580 false candidates (97.45% detection and 25.12% target-level false-alarm proportion).
* **frame_checks.csv** lists the sequence, frame ID, Q8 threshold, score digest and eligibility for 5,098 frames. Each digest covers a 224 × 224 row-major array of little-endian unsigned 64-bit scores. The check compares the SHA-256 of the ordered CSV, including CRLF line endings, with the frozen digest checked against the archived board results.
* **quantization.json** compares the independent continuous equations in `float_reference.py` with Q8 scores and thresholds divided by 256. Among 242,450,432 evaluated pixels, expect a score MAE of 2.971625, RMSE of 75.781816 and zero changed decisions. The maximum relative error in Table IX uses the global floating-point peak as denominator. The check uses the reported precision for Table IX and an absolute tolerance of 1e-9 percentage points for intervals.

### Evaluation protocol

1. Cross fixed N = 1 and support-based guidance (SBG) with the diffusion weight disabled or enabled (DSW). All four use a 5 × 5 inward directional gradient window. On data6 through data9 (399 frames each), search all 257 values j/256. Require pixel FAR ≤ 0.0001 in each sequence, maximize the unweighted mean of the four detection rates and break ties toward larger j. The numerators for fixed1, fixed1_dsw, sbg and sbg_dsw are 110, 110, 107 and 103. The deployed coefficient 107/256 comes from SBG before DSW. Recompute the absolute threshold for each score map.
2. Evaluate data5, data16 and data19 in that order. Keep single-target labels whose radius-three disk fits inside the valid region (both zero-based x and y from 19 through 236). The eligible counts are 3,000, 470 and 1,362. One 8-connected candidate intersecting the disk can match. All remaining candidates count as false. Detection is Rd/Ra and the target-level false-alarm proportion is Ef/Ea, where Ra counts targets, Rd matches, Ef false candidates and Ea all candidates. Pixel FAR divides the retained pixels outside the disk by 50,147 background pixels per eligible frame, aggregated over the evaluation set.
3. Partition each sequence chronologically into nonoverlapping blocks of 50 eligible frames, keeping the last partial block. Draw the original number of blocks with replacement within each sequence. Use the same draws for all variants and rescale to the original sequence sizes. Report the 2.5th and 97.5th percentiles of 10,000 replicates from NumPy default_rng with seed 20261206.

## Evaluate one frame

    import numpy as np
    from golden_model import evaluate

    with np.load("fixture.npz", allow_pickle=False) as sample:
        scores, threshold, base, support, rank, weights = evaluate(sample["image"])
    mask = scores >= threshold

Pass a 256 × 256 uint8 grayscale array. Output (0, 0) maps to input (16, 16). Normalized floats and other sizes are rejected. For software-only native-size trials, `evaluate_native` takes a 2-D uint8 array with both dimensions above 32 and at most 2²² valid pixels after removing 16 pixels on every side. It does not reproduce a separate FPGA configuration.

The support counts 0 through 9 select N = 9, 1, 1, 3, 3, 5, 5, 9, 9, 9. Top-N and gradient means and stored scores have eight fractional bits. The first brightest pixel in row-major order within the 3 × 3 search window is the anchor. The PC model computes the median of the 172 samples at squared distances 49 through 100 and the positive-energy ratio in double precision. It quantizes the weight with 16 fractional bits (unity = 65,536). At zero total energy the weight is one. Otherwise it rises from 1/8 to unity at q₀ = 23/125. A positive score retains at least one Q8 unit. Attenuation can lower the threshold as well, so an isolated peak may remain detectable.

The nonzero mean rounds to nearest with halves up. The frame threshold rounds upward. An all-zero map returns threshold 1. The per-pixel weight array uses unity for zero input scores. The integer containers in the PC model need not have the same widths as the hardware registers.

## Scope

This software reference covers the experiments listed above. The FPGA RTL, bitstream, board tools, image archives, other methods and remaining paper experiments are outside the package. The source dataset is distributed separately by its authors. File checksums are in `SHA256SUMS.txt` and citation metadata are in `CITATION.cff`.

