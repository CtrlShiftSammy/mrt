#!/usr/bin/env python3
"""
Compute and plot the Milky Way rotation curve (0° < ℓ < 90°)
using the tangent-point method on Gaussian-fit spectral data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use('science')
plt.rcParams['text.usetex'] = False

# -------------------------
# PARAMETERS (modify if needed)
# -------------------------
DATA_FILE = "glat0_gaussians.csv"  # path to your CSV file
R0 = 8.178   # Sun–Galactic Center distance in kpc
# R0 = 8.5   # Sun–Galactic Center distance in kpc
V0 = 231.0 # Solar orbital speed in km/s
# Add amplitude selection parameters
AMP_COL = "amplitude"  # column name in DATA_FILE for Gaussian amplitude
AMP_MIN = 0.0          # minimum amplitude threshold
# Add max allowed observed velocity (absolute) threshold
VEL_ABS_MAX = 200.0 # not being used
# -------------------------
# 1. LOAD THE DATA
# -------------------------
# Expect columns including: 'gl_bin_start', 'gl_bin_end', 'velocity', ...
df = pd.read_csv(DATA_FILE)

# -------------------------
# 2. SELECT LONGITUDE RANGE
# -------------------------
# Keep only bins whose entire range lies between 0° and 90°
df = df[(df['gl_bin_start'] >= 0) & (df['gl_bin_end'] <= 90)]

# -------------------------
# 3. COMPUTE BIN CENTERS
# -------------------------
# For each longitude bin, take the midpoint:
df['l_deg'] = (df['gl_bin_start'] + df['gl_bin_end']) / 2.0

# -------------------------
# 4. FIND TANGENT-POINT VELOCITY
# -------------------------
def select_tangent_component(group, amp_col=AMP_COL, amp_min=AMP_MIN, vel_abs_max=VEL_ABS_MAX):
    if amp_col not in group.columns:
        raise KeyError(f"Amplitude column '{amp_col}' not found in data. Set AMP_COL to the correct column name.")
    if 'velocity_error' not in group.columns:
        raise KeyError("Velocity error column 'velocity_error' not found in data.")
    # Sort by velocity descending (highest terminal velocity first)
    sorted_group = group.sort_values('velocity', ascending=False)
    # Prefer entries that meet both amplitude and velocity constraints
    both_ok = sorted_group[(sorted_group[amp_col] >= amp_min) & (sorted_group['velocity'].abs() <= vel_abs_max)]
    if not both_ok.empty:
        row = both_ok.iloc[0]
    else:
        # Fallback: meet amplitude only
        amp_ok = sorted_group[sorted_group[amp_col] >= amp_min]
        row = amp_ok.iloc[0] if not amp_ok.empty else sorted_group.iloc[0]
    return pd.Series({
        'v_max': row['velocity'],
        'sigma': row['sigma'],
        'velocity_error': row['velocity_error'],
        amp_col: row[amp_col],
    })

tangent = (
    df.groupby('l_deg')
      .apply(select_tangent_component)
      .reset_index()
)

# -------------------------
# 5. COMPUTE GALACTOCENTRIC RADIUS R
# -------------------------
# For a given ℓ, the tangent point lies at R = R0 * sinℓ
tangent['l_rad'] = np.deg2rad(tangent['l_deg'])
tangent['R_kpc'] = R0 * np.sin(tangent['l_rad'])
tangent['x_error'] = R0 * np.pi * np.sqrt(1 - (tangent['R_kpc'] / R0)**2) / 24
# -------------------------
# 6. COMPUTE ROTATION SPEED V(R)
# -------------------------
# V(R) = v_max + V0 * sinℓ
# (derived from geometry and differential rotation)
tangent['V_rot'] = tangent['v_max'] + V0 * np.sin(tangent['l_rad'])

# -------------------------
# 6.5. ADD VELOCITY DIFFERENCES FROM CSV
# -------------------------
# Load the peak velocity differences CSV
velocity_diff = pd.read_csv("peak_velocity_differences.csv")
# Merge with tangent data based on longitude (L_target matches l_deg)
tangent = tangent.merge(velocity_diff, left_on='l_deg', right_on='L_target', how='left')
# Add the difference to V_rot where available, fill NaN with 0
tangent['Difference'] = tangent['Difference'].fillna(0)
tangent['V_rot'] = tangent['V_rot'] + tangent['Difference']

# -------------------------
# 7. PLOT THE ROTATION CURVE
# -------------------------
plt.figure(figsize=(10, 6))
# plt.plot(tangent['R_kpc'], tangent['V_rot'], marker='o', linestyle='-')

# plt.errorbar(tangent['R_kpc'], tangent['V_rot'], xerr=tangent['x_error'] , yerr=tangent['velocity_error'], fmt='o', color='blue', capsize=3, elinewidth=1, label='Present study (with error bars)')
plt.errorbar(tangent['R_kpc'], tangent['V_rot'], xerr=tangent['x_error'] , yerr=tangent['sigma'], fmt='-o', color='red', capsize=4, elinewidth=1.5, alpha = 0.75, label='Present study', zorder=5)
# plt.plot(tangent['R_kpc'], tangent['V_rot'], linestyle=':', color='red', alpha=0.9, zorder=4)


# # --- Add BHARAT Horn Rotation Curve ---
# bharat_data = pd.read_csv("data_bharat.txt")
# plt.plot(bharat_data['r'], bharat_data['v'], marker='s', linestyle='-', color='orange', alpha=0.55, label='BHARAT Horn Rotation Curve')

data = pd.read_csv("bharat_data.csv", header=None)
errors = pd.read_csv("bharat_errors.csv", header=None)

# Extract main data columns (first two columns: x, y)
x = data.iloc[:, 0]
y = data.iloc[:, 1]


# Assuming errors file contains consecutive 4 lines for each point:
# top, bottom, left, right (x,y,...)
top_y = errors.iloc[0::4, 1]    # y value for top
bot_y = errors.iloc[1::4, 1]    # y value for bottom
left_x = errors.iloc[2::4, 0]   # x value for left
right_x = errors.iloc[3::4, 0]  # x value for right

# Compute actual error magnitudes:
yerr_top = top_y.values - y.values
yerr_bot = y.values - bot_y.values
xerr_left = x.values - left_x.values
xerr_right = right_x.values - x.values

# Plot
plt.errorbar(
    x, y,
    yerr=[yerr_bot, yerr_top],
    xerr=[xerr_left, xerr_right],
    fmt=':o', capsize=3, elinewidth=1, color='darkorange', alpha=0.75, label=' Mhaske et al. (2022)'

)

df = pd.read_csv("physicsopenlabdata.csv", header=None)

# Number of points (each data point followed by top and bottom, total 3 rows per point)
num_points = len(df) // 3

x = []
y = []
yerr_top = []
yerr_bot = []

# Extract data for each point
for i in range(num_points):
    base_index = i * 3
    x_data = df.iloc[base_index, 0]
    y_data = df.iloc[base_index, 1]
    y_top = df.iloc[base_index + 1, 1]
    y_bottom = df.iloc[base_index + 2, 1]

    x.append(x_data)
    y.append(y_data)

    yerr_top.append(y_top - y_data)
    yerr_bot.append(y_data - y_bottom)

# Plot with y error bars only
plt.errorbar(
    x, y,
    yerr=[yerr_bot, yerr_top],fmt=':o', capsize=3, elinewidth=1, color='navy', alpha=0.55,label='PhysicsOpenLab (2020)'
)

# # --- Add Lulu Liu MIT's paper data ---
# mit_data = pd.read_csv("data_mit.txt")
# plt.plot(mit_data['r'], mit_data['v'], marker='^', linestyle='-', color='green', alpha=0.55, label="Liu & Chronopoulos (2008)")

df = pd.read_csv("data_liu.csv", header=None)


# The data layout per 5 rows is:
# row 0: Data (x,y)
# row 1: Top (x,y)
# row 2: Bottom (x,y)
# row 3: Left (x,y)
# row 4: Right (x,y)

# Get number of points
num_points = len(df) // 5

# Prepare arrays to hold extracted values
x = []
y = []
yerr_top = []
yerr_bot = []
xerr_left = []
xerr_right = []

# Iterate over each group of 5 rows
for i in range(num_points):
    base_index = i * 5
    x_data = df.iloc[base_index, 0]
    y_data = df.iloc[base_index, 1]
    x.append(x_data)
    y.append(y_data)

    y_top = df.iloc[base_index + 1, 1]
    y_bottom = df.iloc[base_index + 2, 1]
    x_left = df.iloc[base_index + 3, 0]
    x_right = df.iloc[base_index + 4, 0]

    # Compute asymmetric errors
    yerr_top.append(y_top - y_data)
    yerr_bot.append(y_data - y_bottom)
    xerr_left.append(x_data - x_left)
    xerr_right.append(x_right - x_data)
    if (x_data - x_left) < 0 or (x_right - x_data) < 0 or (y_top - y_data) < 0 or (y_data - y_bottom) < 0:
        print(f"Point {i}: x={x_data}, y={y_data}, yerr_top={y_top - y_data}, yerr_bot={y_data - y_bottom}, xerr_left={x_data - x_left}, xerr_right={x_right - x_data}")

# Plot with asymmetric error bars
plt.errorbar(
    x, y,
    yerr=[yerr_bot, yerr_top],
    xerr=[xerr_left, xerr_right],
    fmt=':o', capsize=3, elinewidth=1, color='green', alpha=0.55, label="Liu & Chronopoulos (2008)"
)

# --- Add Kepler velocity prediction ---
kepler_data = pd.read_csv("kepler.txt")
plt.plot(kepler_data['r'], kepler_data['v'], linestyle='--', color='blue', alpha=0.55, linewidth = 3, label='Kepler velocity prediction')

# --- Add Visible matter prediction with bulge consideration ---
bulge_data = pd.read_csv("matter_w_bulge.txt")
plt.plot(bulge_data['r'], bulge_data['v'], linestyle='--', color='purple', alpha=0.55, linewidth = 3, label='Visible matter prediction with bulge consideration')

plt.xlabel('Galactocentric Radius $R$ (kpc)')
plt.ylabel('Rotation Speed $V(R)$ (km/s)')
plt.title('Milky Way Rotation Curve (0° < $\\ell$ < 90°)')
plt.xlim(0, 8.9)
plt.ylim(0, 275)
# plt.grid(True)
plt.legend()
plt.tight_layout()


# Save or show the plot as desired:
# plt.savefig("rotation_curve.png", dpi=300)
# plt.show()
plt.savefig("rotation_curve.png", dpi=300)


# -------------------------
# 8. PRINT TABLE OF RESULTS
# -------------------------
# Optionally include amplitude in the printed table (kept minimal here):
table = tangent[['l_deg', 'v_max', 'sigma', 'R_kpc', 'V_rot', 'Difference']].copy()
table.columns = ['Longitude (deg)', 'v_max (km/s)', 'sigma (km/s)', 'Radius R (kpc)', 'V_rot (km/s)', 'Difference']

# Print the table with formatting
print(table.to_string(index=False, float_format="%.2f"))


# -------------------------
# 9. SAVE ROTATION CURVE DATA TO FILE
# -------------------------
# Save the table to a CSV file
table.to_csv("rotation_curve_data.csv", index=False, float_format="%.4f")
print("Rotation curve data saved to rotation_curve_data.csv")