import numpy as np
import os

v_diffs = []

for l in range(0, 181, 5):
    file1 = f"convolved_spectrum_l{l}_b0.0.txt"
    file2 = f"glat0_final_spectrum_gl{l}.txt"

    if not os.path.exists(file1) or not os.path.exists(file2):
        print(f"Skipping l={l}: missing files")
        continue

    # Try loading with comma delimiter; fallback to whitespace
    try:
        data1 = np.genfromtxt(file1, delimiter=",", skip_header=1)
    except ValueError:
        data1 = np.genfromtxt(file1, skip_header=1)
    try:
        data2 = np.genfromtxt(file2, delimiter=",", skip_header=1)
    except ValueError:
        data2 = np.genfromtxt(file2, skip_header=1)

    # Remove any rows with NaNs
    data1 = data1[~np.isnan(data1).any(axis=1)]
    data2 = data2[~np.isnan(data2).any(axis=1)]

    # Skip if data invalid
    if data1.size == 0 or data2.size == 0:
        print(f"Skipping l={l}: file contains only NaNs or no valid data")
        continue

    v1, T1 = data1[:, 0], data1[:, 1]
    v2, T2 = data2[:, 0], data2[:, 1]

    # Find velocity corresponding to peak T
    v_peak1 = v1[np.argmax(T1)]
    v_peak2 = v2[np.argmax(T2)]
    v_diff = v_peak1 - v_peak2

    print(f"l={l:3d}: V1={v_peak1:.3f}, V2={v_peak2:.3f}, ΔV={v_diff:.3f}")
    v_diffs.append(v_diff)

if v_diffs:
    v_diffs = np.array(v_diffs)
    print(f"\nMean ΔV = {v_diffs.mean():.3f}")
    print(f"Std Dev ΔV = {v_diffs.std():.3f}")
else:
    print("No valid file pairs found.")
