import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scienceplots
from matplotlib.patches import Ellipse
plt.style.use('science')
plt.rcParams['text.usetex'] = False
from scipy.optimize import brentq  # added

# Parameters
v_sun = 231.0     # km/s
v_rot = v_sun
R_sun = 8.178       # kpc
v_sun_err = 6.0
R_sun_err = 0.5
theta_err = 0.13   # deg
p = 0.0           # correction

# # --- Root-finding setup (flat rotation curve like in the reference) ---
# def V_of_R(R):
#     # Flat rotation curve
#     return v_sun

# SIN_SMALL = 5e-3
# R_MAX = 25.0
# NEAR180_DEG = 0.0

# def solve_R(v_los, l_rad, R0=R_sun, V0=v_sun):
#     s = np.sin(l_rad)
#     l_deg = np.rad2deg(l_rad)

#     # avoid poorly constrained longitudes
#     if (np.abs(s) < SIN_SMALL) or (np.abs(l_deg - 180.0) < NEAR180_DEG) or (np.abs(l_deg) < 1e-6):
#         return np.nan

#     def f(R):
#         return (V_of_R(R) * (R0 / R) - V0) * s - v_los

#     outer = (l_deg > 90.0) and (l_deg < 270.0)
#     R_lo = R0 + 1e-4 if outer else 0.1
#     R_hi = R_MAX

#     try:
#         f_lo = f(R_lo); f_hi = f(R_hi)
#     except Exception:
#         return np.nan

#     if np.isclose(f_lo, 0.0, atol=1e-8): return R_lo
#     if np.isclose(f_hi, 0.0, atol=1e-8): return R_hi

#     if f_lo * f_hi < 0:
#         try:
#             return brentq(f, R_lo, R_hi, xtol=1e-4, maxiter=200)
#         except Exception:
#             return np.nan

#     Rs = np.linspace(R_lo, R_hi, 500)
#     vals = (V_of_R(Rs) * (R0 / Rs) - V0) * s - v_los
#     idx = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
#     if idx.size:
#         i = idx[0]
#         try:
#             return brentq(f, Rs[i], Rs[i+1], xtol=1e-4, maxiter=200)
#         except Exception:
#             return np.nan

#     return np.nan

# Load CSV
df = pd.read_csv("glat0_gaussians.csv")

# Load velocity differences for shift correction
df_shift = pd.read_csv("peak_velocity_differences.csv")

results = []

def solve_r_and_theta(v_los, l_rad, R0=R_sun, V0=v_sun):
    r = R0 * V0 / ((v_los / np.sin(l_rad)) + V0)
    theta = np.pi - l_rad - np.arcsin((R0 * np.sin(l_rad)) / r)
    return r, theta


for _, row in df.iterrows():
    lp = (row["gl_bin_start"] + row["gl_bin_end"]) / 2.0  # longitude in deg
    # if lp > 282 and lp < 333:
    #     continue  # skip this range
    if lp > 270 and lp < 360:
        continue  # skip this range
    

    # Find the velocity shift for this longitude
    shift = 0.0
    shift_row = df_shift[df_shift["L_target"] == lp]
    if not shift_row.empty:
        shift = shift_row["Difference"].values[0]
    
    vp = row["velocity"] + shift  # Apply shift correction
    print(f"Longitude: {lp}°, Original Velocity: {row['velocity']} km/s, Shift: {shift} km/s, Corrected Velocity: {vp} km/s")
    vp_err = row["velocity_error"]  # use per-peak velocity uncertainty

    # Use only the root-finding solver; if it fails, skip this point
    l_rad = np.deg2rad(lp)
    r, theta = solve_r_and_theta(vp, l_rad)
    if r <= 0 or np.isnan(r):
        continue  # skip unphysical or unsolved cases
    f = v_sun * np.sin(l_rad)  # retain f for downstream error propagation

    # l_angle = np.arcsin((R_sun * np.sin(np.deg2rad(theta))) / r)
    # alpha_rad = np.pi - ((np.pi * theta / 180.0) + l_angle)

    x = r * np.sin(theta)
    y = r * np.cos(theta)

    # --- Error propagation ---
    R_err = np.sqrt(
        ((R_sun_err * f) / (vp + f))**2
        + (-R_sun * f * vp_err / (vp + f)**2)**2
        + ((v_sun_err * np.sin(np.deg2rad(theta))) *
           ((1 / (1 + f)) - (f / (1 + f)**2)))**2
        + ((theta_err * v_sun * np.cos(np.deg2rad(theta))) *
           ((1 / (1 + f)) - (f / (1 + f)**2)))**2
    )

    m = (R_sun * np.sin(np.deg2rad(theta))) / r
    if abs(m) < 1:  # only valid if |m| < 1
        l_err = np.sqrt(
            ((1 / (1 - m**2))**2) *
            ((R_sun_err * np.sin(np.deg2rad(theta)) / r)**2 +
             (R_sun * np.cos(np.deg2rad(theta)) * theta_err / r)**2 +
             (-R_sun * np.sin(np.deg2rad(theta)) * R_err / r**2)**2)
        )
    else:
        l_err = 0.0

    alpha_rad_err = np.sqrt((np.pi * theta_err / 180.0)**2 + l_err**2)

    x_err = np.sqrt((R_err * np.sin(theta))**2 +
                    (r * np.cos(theta) * alpha_rad_err)**2)
    y_err = np.sqrt((R_err * np.cos(theta))**2 +
                    (-r * np.sin(theta) * alpha_rad_err)**2)

    results.append((x, y, x_err, y_err))

# --- Plotting ---
fig, ax = plt.subplots(figsize=(12, 12))

first_point = True
for x, y, x_err, y_err in results:
    # if x_err < 2 and y_err < 2:
    #     ax.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', color='red', ecolor='lightcoral', capsize=2, markersize=5, label='Present study', zorder=3)
    #     # ax.scatter(x, y, 20, color='red', marker='o')
    if x_err < 2 and y_err < 2:
        if first_point:
            ax.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', color='red', ecolor='lightcoral', capsize=2, markersize=5, label='Present study', zorder=3)
            first_point = False
        else:
            ax.errorbar(x, y, xerr=x_err, yerr=y_err, fmt='o', color='red', ecolor='lightcoral', capsize=2, markersize=5, label='', zorder=3)





def plot_spiral_arm(a0, pitch_deg, theta_start, theta_end, theta_step=0.01):
    i = np.radians(pitch_deg)  # convert pitch angle to radians
    theta = np.arange(theta_start, theta_end, theta_step)
    
    # Calculate radial distance R for each theta
    R = a0 * np.exp((theta) * np.tan(i))
    
    # Original Cartesian coordinates
    X_old = R * np.cos(theta)
    Y_old = R * np.sin(theta)
    
    # Transform coordinates: Sun along +Y, previous -Y axis becomes +X
    X_new = Y_old
    Y_new = X_old
    
    return X_new, Y_new


# Range of azimuth angles to plot, in radians
# theta_start = -2*np.pi
# theta_end = np.pi
theta_start_sc = - 2 * np.pi 
theta_end_sc = np.pi / 6

theta_start_sa = - np.pi
theta_end_sa = np.pi + np.pi / 6

theta_start_la = - np.pi / 3
theta_end_la = np.pi / 6

theta_start_pe = -0.5 * np.pi
theta_end_pe = np.pi + np.pi / 6

theta_start_ou = -0.75 * np.pi
theta_end_ou = 2 * np.pi + np.pi / 6

i_scutum_centaurus = -12.04  # degrees
a0_scutum_centaurus = 5.493  # kpc - from paper
i_sagittarius_carina = -12.07
a0_sagittarius_carina = 6.878
i_local_arm = -12.43
a0_local_arm = 8.719
i_perseus_arm = -12.07
a0_perseus_arm = 10.47
i_outer_arm = -12.43
a0_outer_arm = 12.289

X_sc, Y_sc = plot_spiral_arm(a0_scutum_centaurus, i_scutum_centaurus, theta_start_sc, theta_end_sc)
X_sa, Y_sa = plot_spiral_arm(a0_sagittarius_carina, i_sagittarius_carina, theta_start_sa, theta_end_sa)
X_la, Y_la = plot_spiral_arm(a0_local_arm, i_local_arm, theta_start_la, theta_end_la)
X_pe, Y_pe = plot_spiral_arm(a0_perseus_arm, i_perseus_arm, theta_start_pe, theta_end_pe)
X_ou, Y_ou = plot_spiral_arm(a0_outer_arm, i_outer_arm, theta_start_ou, theta_end_ou)



ax.plot(X_sc, Y_sc, label='Scutum-Centaurus Arm', color='purple', linewidth=8, alpha=0.2)
ax.plot(X_sa, Y_sa, label='Sagittarius-Carina Arm', color='green', linewidth=8, alpha=0.2)
ax.plot(X_la, Y_la, label='Local Arm', color='cyan', linewidth=8, alpha=0.2)
ax.plot(X_pe, Y_pe, label='Perseus Arm', color='blue', linewidth=8, alpha=0.2)
ax.plot(X_ou, Y_ou, label='Outer Arm', color='orange', linewidth=8, alpha=0.2)


ellipse = Ellipse(xy=(0, 0), width=2*5, height=2*1.5, angle=60,
                  facecolor='grey', edgecolor='grey', alpha=0.2, linewidth=1.0, zorder=0, label='Galactic Bar')
ax.add_patch(ellipse)







# Sun
ax.scatter(R_sun * np.sin(np.deg2rad(0)), R_sun * np.cos(np.deg2rad(0)),
           200, color='blue', marker='*', linewidths=2, label="Sun", zorder=5)
# Galactic centre
ax.scatter(0, 0, 300, color='black', marker='+', linewidths=2, label="Galactic Centre")

circle = plt.Circle((0, 0), R_sun, color='blue', fill=False, linestyle='--', linewidth=3.5, alpha = 0.69)
plt.gca().add_patch(circle)

ax.set_title("Spiral Structure of the Milky Way galaxy", fontsize=18)
ax.set_aspect('equal')
ax.set_xlabel("X (kpc)", fontsize=15)
ax.set_ylabel("Y (kpc)", fontsize=15)
ax.tick_params(labelsize=12)
ax.set_ylim([-16.3, 20])
ax.set_xlim([-16.3, 20])
# ax.set_ylim([-25, 25])
# ax.set_xlim([-25, 25])
ax.legend()
# plt.grid()
plt.savefig("spiral_structure.png", dpi=300)
plt.show()