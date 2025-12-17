#!/usr/bin/env python3
# Theta [deg.]  Phi   [deg.]  Abs(Gain)[dBi   ]   Abs(Theta)[dBi   ]  Phase(Theta)[deg.]  Abs(Phi  )[dBi   ]  Phase(Phi  )[deg.]  Ax.Ratio[dB    ]    
# ------------------------------------------------------------------------------------------------------------------------------------------------------
#    0.000           0.000            1.852e+01           1.852e+01             259.788          -5.239e+01             231.338           4.000e+01     
#    0.100           0.000            1.852e+01           1.852e+01             259.792          -5.238e+01             231.331           4.000e+01     
#    0.200           0.000            1.852e+01           1.852e+01             259.794          -5.238e+01             231.322           4.000e+01     
#    0.300           0.000            1.852e+01           1.852e+01             259.796          -5.238e+01             231.312           4.000e+01     
#    0.400           0.000            1.852e+01           1.852e+01             259.798          -5.238e+01             231.301           4.000e+01     
#    0.500           0.000            1.851e+01           1.851e+01             259.798          -5.238e+01             231.288           4.000e+01     
#    0.600           0.000            1.851e+01           1.851e+01             259.799          -5.238e+01             231.274           4.000e+01     
#    0.700           0.000            1.850e+01           1.850e+01             259.798          -5.238e+01             231.259           4.000e+01 
import os
import re
import glob
import math
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from tqdm import tqdm
import scienceplots
from astropy.coordinates import SkyCoord
import astropy.units as u
plt.style.use('science')
plt.rcParams['text.usetex'] = False

# ========== PARSE ARGUMENTS ==========
parser = argparse.ArgumentParser(description='Convolve HI4PI spectra or plot existing results')
parser.add_argument('--recompute', action='store_true', help='Recompute convolution and save to files')
args = parser.parse_args()

# ========== SETTINGS ==========
INPUT_DIR = "HI_spectra"
OUT_DIR = "convolved"
HIGH_ACCURACY_CONVOLUTION = True  # Use beam pattern from '2d ortho.txt'
BEAM_PATTERN_FILE = "2d ortho.txt"
HPBW_DEG = 20.0            # Gaussian FWHM of beam
HPBW_E_DEG = 18.1   # E-plane FWHM (deg)
HPBW_H_DEG = 21.3   # H-plane FWHM (deg)
SEARCH_RADIUS_DEG = 90.0   # +/- search radius
# TARGET_LS = np.arange(2.5, 182.5 + 0.1, 5.0)
TARGET_LS = np.arange(2.5, 362.5 + 0.1, 5.0)
TARGET_B = 0.0
VEL_GRID = np.linspace(-400, 400, 2001)   # km/s range for reconstruction
GAUSSIAN_CSV = "glat0_gaussians.csv"  # Gaussian components file
# ===============================

os.makedirs(OUT_DIR, exist_ok=True)
sigma_beam = HPBW_DEG / (2.0 * math.sqrt(2.0 * math.log(2.0)))
sigma_H = HPBW_H_DEG / (2.0 * math.sqrt(2.0 * math.log(2.0)))
sigma_E = HPBW_E_DEG / (2.0 * math.sqrt(2.0 * math.log(2.0)))


# ---- Load Gaussian components ----
gauss_df = pd.read_csv(GAUSSIAN_CSV)

# ---- Load velocity shifts from CSV ----
velocity_shifts_df = pd.read_csv('velocity_shifts.csv', header=None, names=['L_target', 'velocity_shift'])
velocity_shifts_dict = dict(zip(velocity_shifts_df['L_target'], velocity_shifts_df['velocity_shift']))

# ---- Parse filename coords ----
def extract_coords(filename):
    m = re.search(r"spectrum_l([-\d.]+)_b([-\d.]+)\.txt$", filename)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


# ---- Read HI4PI Gaussian table ----
def read_hi4pi_gaussians(fname):
    """
    Returns arrays of (height, velocity, sigma) for valid components.
    Negative sigmas are ignored.
    """
    h, v, s = [], [], []
    start = False
    with open(fname) as f:
        for line in f:
            if line.startswith("%% HI4PI"):
                start = True
                continue
            if "flagged & excluded" in line:
                break
            if not start:
                continue
            if line.strip().startswith("%") and not line.strip().startswith("%%"):
                parts = line.strip("% \n").split()
                if len(parts) == 3:
                    try:
                        hh, vv, ss = map(float, parts)
                        if ss > 0:
                            h.append(hh)
                            v.append(vv)
                            s.append(ss)
                    except ValueError:
                        continue
    return np.array(h), np.array(v), np.array(s)


# ---- Reconstruct spectrum ----
def reconstruct_spectrum(h, v, s, vel_grid):
    if len(h) == 0:
        return np.zeros_like(vel_grid)
    flux = np.zeros_like(vel_grid)
    for hi, vi, si in zip(h, v, s):
        flux += hi * np.exp(-0.5 * ((vel_grid - vi) / si) ** 2)
    return flux


# ---- Angular separation ----
def angular_sep_deg(l1, b1, l2, b2):
    l1r, b1r, l2r, b2r = map(np.radians, [l1, b1, l2, b2])
    cossep = np.sin(b1r) * np.sin(b2r) + np.cos(b1r) * np.cos(b2r) * np.cos(l1r - l2r)
    return np.degrees(np.arccos(np.clip(cossep, -1, 1)))


# ---- Build index ----
file_index = {}
for f in glob.glob(os.path.join(INPUT_DIR, "spectrum_l*_b*.txt")):
    coords = extract_coords(f)
    if coords:
        file_index[(round(coords[0], 1), round(coords[1], 1))] = f

if not file_index:
    raise SystemExit(f"No matching HI4PI files found in {INPUT_DIR}")

# ---- Store peak velocity differences ----
peak_differences = []

# ---- Main loop ----
if args.recompute:

    # ---- Load beam pattern for high accuracy mode ----
    beam_gain_interp = None
    if HIGH_ACCURACY_CONVOLUTION:
        def load_beam_pattern(fname):
            """
            Parse '2d ortho.txt' beam pattern file.
            Returns interpolator function for gain(theta, phi).
            File format: Theta [deg.] Phi [deg.] Abs(Gain)[dBi]
            - phi=0: sweeping theta gives E-plane
            - phi=90: sweeping theta gives H-plane
            """
            theta_list, phi_list, gain_dbi_list = [], [], []
            with open(fname, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            theta = float(parts[0])
                            phi = float(parts[1])
                            gain_dbi = float(parts[2])
                            theta_list.append(theta)
                            phi_list.append(phi)
                            gain_dbi_list.append(gain_dbi)
                        except ValueError:
                            continue
            
            # Convert to numpy arrays
            theta_arr = np.array(theta_list)
            phi_arr = np.array(phi_list)
            gain_dbi_arr = np.array(gain_dbi_list)
            
            # Convert dBi to linear power scale
            gain_linear = 10.0 ** (gain_dbi_arr / 10.0)
            
            # Create 2D interpolator using griddata for irregular grid
            from scipy.interpolate import LinearNDInterpolator
            points = np.column_stack([theta_arr, phi_arr])
            interp = LinearNDInterpolator(points, gain_linear, fill_value=0.0)
            
            return interp
        
        try:
            beam_gain_interp = load_beam_pattern(BEAM_PATTERN_FILE)
            print(f"Loaded beam pattern from {BEAM_PATTERN_FILE}")
        except Exception as e:
            print(f"Warning: Could not load beam pattern: {e}")
            print("Falling back to Gaussian beam model")
            HIGH_ACCURACY_CONVOLUTION = False
    
    print("Recomputing convolution...")
    for L_target in tqdm(TARGET_LS, desc="Convolving"):
        B_target = TARGET_B
        candidates = []
        for (L, B), fpath in file_index.items():
            if abs(L - L_target) <= SEARCH_RADIUS_DEG and abs(B - B_target) <= SEARCH_RADIUS_DEG:
                sep = angular_sep_deg(L_target, B_target, L, B)
                if sep <= SEARCH_RADIUS_DEG:
                    candidates.append((fpath, sep))

        if not candidates:
            continue

        # Convert target to ICRS to determine H-plane orientation
        target_coord = SkyCoord(l=L_target*u.deg, b=B_target*u.deg, frame='galactic')
        target_icrs = target_coord.icrs
        
        # Compute H-plane angle (declination line orientation) at target
        # Create a small offset along constant declination (East direction)
        offset_icrs = SkyCoord(ra=target_icrs.ra + 0.01*u.deg, dec=target_icrs.dec, frame='icrs')
        offset_gal = offset_icrs.galactic
        h_plane_angle = target_coord.position_angle(offset_gal)
        
        spectra, weights = [], []
        for fpath, sep in candidates:
            # Get candidate coordinates from the file path
            coords = extract_coords(os.path.basename(fpath))
            if coords is None:
                continue
            L_cand, B_cand = coords
            
            # Convert candidate to ICRS
            cand_coord = SkyCoord(l=L_cand*u.deg, b=B_cand*u.deg, frame='galactic')
            
            # Position angle from target to candidate
            pa = target_coord.position_angle(cand_coord)
            
            # Rotate to local beam frame (relative to H-plane)
            theta_angle = (pa - h_plane_angle).radian
            
            # Calculate weight based on mode
            if HIGH_ACCURACY_CONVOLUTION and beam_gain_interp is not None:
                # Use beam pattern from file
                # sep is the angular distance (theta in beam coordinates)
                # theta_angle is the azimuthal angle (phi in beam coordinates)
                # Convert to beam frame: phi=0 is E-plane, phi=90 is H-plane
                phi_beam = np.degrees(theta_angle)
                
                # Normalize phi to 0-360 range
                phi_beam = phi_beam % 360
                
                # Interpolate beam gain at (sep, phi_beam)
                gain_linear = beam_gain_interp(sep, phi_beam)
                
                # Normalize by peak gain for weight calculation
                peak_gain = beam_gain_interp(0, 0)
                w = gain_linear / peak_gain if peak_gain > 0 else 0.0
            else:
                # Use anisotropic Gaussian model
                # Project separation into beam frame coordinates
                delta_H = sep * np.cos(theta_angle)  # Along H-plane (Dec direction)
                delta_E = sep * np.sin(theta_angle)  # Along E-plane (perpendicular)
                
                # Anisotropic Gaussian weight
                w = np.exp(-0.5 * ((delta_H / sigma_H)**2 + (delta_E / sigma_E)**2))
            
            h, v, s = read_hi4pi_gaussians(fpath)
            if len(h) == 0:
                continue
            flux = reconstruct_spectrum(h, v, s, VEL_GRID)
            spectra.append(flux)
            weights.append(w)

        if not spectra:
            continue

        spectra = np.array(spectra)
        weights = np.array(weights)
        num = np.nansum(spectra.T * weights, axis=1)
        den = np.sum(weights)
        conv_flux = num / den

        # ---- Save ----
        out_base = f"convolved_l{L_target:.1f}_b{B_target:.1f}"
        out_txt = os.path.join(OUT_DIR, out_base + ".txt")
        
        np.savetxt(out_txt, np.column_stack([VEL_GRID, conv_flux]),
                   header=f"Convolved spectrum l={L_target:.1f}, b={B_target:.1f}, HPBW={HPBW_DEG} deg")
    
    print("Convolution complete. Now plotting...")

# ---- Plotting loop (always executed) ----
for L_target in tqdm(TARGET_LS, desc="Plotting"):
    B_target = TARGET_B
    out_base = f"convolved_l{L_target:.1f}_b{B_target:.1f}"
    out_txt = os.path.join(OUT_DIR, out_base + ".txt")
    out_png = os.path.join(OUT_DIR, out_base + ".png")
    
    # Check if convolved file exists
    if not os.path.exists(out_txt):
        print(f"Warning: {out_txt} not found, skipping...")
        continue
    
    # Load convolved spectrum
    data = np.loadtxt(out_txt)
    conv_vel = data[:, 0]
    conv_flux = data[:, 1]

    # ---- Load real spectrum (2.5 deg less longitude) ----
    real_l = L_target - 2.5
    real_spectrum_file = f"glat0_final_spectrum_gl{real_l:.0f}.txt"
    real_vel, real_temp = None, None
    if os.path.exists(real_spectrum_file):
        try:
            data = np.loadtxt(real_spectrum_file, delimiter=',')
            real_vel = data[:, 0]
            real_temp = data[:, 1]
        except:
            pass

    # ---- Calculate velocity shift and scale factor by minimizing residuals ----
    conv_peak_vel = VEL_GRID[np.argmax(conv_flux)]
    conv_peak_temp = np.max(conv_flux)
    
    # Get velocity shift from CSV file
    velocity_shift_from_csv = velocity_shifts_dict.get(L_target, 0.0)
    
    if real_vel is not None and real_temp is not None:
        real_peak_vel = real_vel[np.argmax(real_temp)]
        real_peak_temp = np.max(real_temp)
        
        # Interpolate convolved spectrum onto a common velocity grid
        conv_interp = interp1d(VEL_GRID, conv_flux, kind='linear', bounds_error=False, fill_value=0.0)
        
        # Define residual function to minimize
        def residual_function(params):
            vel_shift, scale = params
            # Shift real spectrum and interpolate onto common grid
            shifted_real_vel = real_vel + vel_shift
            real_interp = interp1d(shifted_real_vel, real_temp * scale, 
                                  kind='linear', bounds_error=False, fill_value=0.0)
            
            # Evaluate both on common grid (use velocity range where both have data)
            common_vel = np.linspace(max(VEL_GRID[0], real_vel[0] + vel_shift - 50),
                                    min(VEL_GRID[-1], real_vel[-1] + vel_shift + 50), 500)
            conv_on_grid = conv_interp(common_vel)
            real_on_grid = real_interp(common_vel)
            
            # Calculate sum of squared residuals
            residuals = np.sum((conv_on_grid - real_on_grid) ** 2)
            return residuals
        
        # Initial guess: use peak differences
        initial_shift = conv_peak_vel - real_peak_vel
        initial_scale = conv_peak_temp / real_peak_temp if real_peak_temp > 0 else 1.0
        
        # Optimize to find best shift and scale
        result = minimize(residual_function, [initial_shift, initial_scale], 
                         method='Nelder-Mead', 
                         options={'xatol': 0.1, 'fatol': 0.1})
        
        velocity_shift, scale_factor = result.x
        
        # Apply optimized shift and scale to real spectrum
        shifted_vel = real_vel + velocity_shift
        scaled_temp = real_temp #* scale_factor
        
        peak_differences.append((L_target, real_l, conv_peak_vel, real_peak_vel, velocity_shift))

    plt.figure(figsize=(5, 6))
    plt.plot(VEL_GRID, conv_flux, '--', lw=1.2, label='Convolved HI4PI Survey', color='blue', alpha=0.9)
    
    # ---- Plot Gaussian components ----
    # Find components for this longitude bin
    bin_start = real_l
    bin_end = real_l + 5
    components = gauss_df[(gauss_df['gl_bin_start'] == bin_start) & (gauss_df['gl_bin_end'] == bin_end)]
    
    if not components.empty and real_vel is not None:
        # Plot each Gaussian component with shift and scale applied
        for i, (idx, comp) in enumerate(components.iterrows()):
            amp = comp['amplitude'] #* scale_factor
            vel = comp['velocity'] + velocity_shift#_from_csv
            sig = comp['sigma']
            gauss_curve = amp * np.exp(-0.5 * ((VEL_GRID - vel) / sig) ** 2)
            if i == 0:
                plt.plot(VEL_GRID, gauss_curve, '--', lw=0.8, alpha=0.6, color='green',
                        label=f'Gaussian components')
            else:
                plt.plot(VEL_GRID, gauss_curve, '--', lw=0.8, alpha=0.6, color='green')
    
    if real_vel is not None:
        plt.plot(shifted_vel, scaled_temp, lw=1.5, color='red',
                label=f'Calibrated Signal', alpha=0.8, zorder=100)
                # label=f'Real spectrum (shift={velocity_shift:.2f} km/s, scale={scale_factor:.2f})', alpha=0.8)
    
    plt.legend(fontsize="small", loc='upper left')
    plt.xlabel("Velocity (km/s) w.r.t. LSR")
    plt.ylabel("Brightness temperature (K)")
    plt.xlim(-150, 100)
    plt.ylim(-5, 65)
    plt.title(f"Galactic plane 21 cm line spectrum\n$l={L_target:.1f}^\\circ$, $b={B_target:.1f}^\\circ$")
    # plt.grid(True, ls="--", alpha=0.5)
    plt.tight_layout()
    handles, labels = plt.gca().get_legend_handles_labels()
    if len(handles) == 3:
        order = [2, 1, 0]
        plt.legend([handles[i] for i in order], [labels[i] for i in order])

    plt.savefig(out_png, dpi=300)
    plt.close()

# ---- Print peak velocity differences ----
print("\n" + "="*80)
print("Peak Velocity Differences:")
print("="*80)
print(f"{'L_target':>10} {'L_real':>10} {'Conv_Peak':>12} {'Real_Peak':>12} {'Difference':>12}")
print("-"*80)
for L_tgt, L_rl, conv_pk, real_pk, diff in peak_differences:
    print(f"{L_tgt:>10.1f} {L_rl:>10.1f} {conv_pk:>12.2f} {real_pk:>12.2f} {diff:>12.2f}")
print("="*80)

# ---- Save to CSV ----
peak_diff_df = pd.DataFrame(peak_differences, columns=['L_target', 'L_real', 'Conv_Peak', 'Real_Peak', 'Difference'])
csv_output = 'peak_velocity_differences.csv'
peak_diff_df[['L_target', 'Difference']].to_csv(csv_output, index=False)
print(f"\nPeak velocity differences saved to: {csv_output}")

print("All done.")
