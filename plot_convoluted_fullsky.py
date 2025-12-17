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
OUT_DIR = "convolved_fullsky"
HIGH_ACCURACY_CONVOLUTION = True  # Use beam pattern from '2d ortho.txt'
BEAM_PATTERN_FILE = "2d ortho.txt"
HPBW_DEG = 20.0            # Gaussian FWHM of beam
HPBW_E_DEG = 18.1   # E-plane FWHM (deg)
HPBW_H_DEG = 21.3   # H-plane FWHM (deg)
SEARCH_RADIUS_DEG = 30.0   # +/- search radius

# Create RA/DEC grid and convert to Galactic coordinates
TARGET_RA = np.arange(0+2.5, 360+2.5, 5.0)   # RA in 5 deg bins
TARGET_DEC = np.arange(-90+2.5, 90 + 2.5, 5.0)  # DEC in 5 deg bins
TARGET_COORDS = []
for ra in TARGET_RA:
    for dec in TARGET_DEC:
        coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs')
        gal_coord = coord.galactic
        TARGET_COORDS.append({
            'ra': ra,
            'dec': dec,
            'l': gal_coord.l.deg,
            'b': gal_coord.b.deg
        })

VEL_GRID = np.linspace(-400, 400, 2001)   # km/s range for reconstruction
# ===============================

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Output directory: {OUT_DIR}")
print(f"High accuracy convolution mode: {HIGH_ACCURACY_CONVOLUTION}")
print(f"HPBW settings - Gaussian: {HPBW_DEG}°, E-plane: {HPBW_E_DEG}°, H-plane: {HPBW_H_DEG}°")
print(f"Search radius: {SEARCH_RADIUS_DEG}°")

sigma_beam = HPBW_DEG / (2.0 * math.sqrt(2.0 * math.log(2.0)))
sigma_H = HPBW_H_DEG / (2.0 * math.sqrt(2.0 * math.log(2.0)))
sigma_E = HPBW_E_DEG / (2.0 * math.sqrt(2.0 * math.log(2.0)))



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
print(f"\nBuilding file index from {INPUT_DIR}...")
file_index = {}
for f in glob.glob(os.path.join(INPUT_DIR, "spectrum_l*_b*.txt")):
    coords = extract_coords(f)
    if coords:
        file_index[(round(coords[0], 1), round(coords[1], 1))] = f

if not file_index:
    raise SystemExit(f"No matching HI4PI files found in {INPUT_DIR}")

print(f"Found {len(file_index)} HI4PI spectrum files")
print(f"Created {len(TARGET_COORDS)} target coordinates (RA/DEC grid)")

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
            print(f"✓ Loaded beam pattern from {BEAM_PATTERN_FILE}")
        except Exception as e:
            print(f"Warning: Could not load beam pattern: {e}")
            print("Falling back to Gaussian beam model")
            HIGH_ACCURACY_CONVOLUTION = False
    
    print(f"\n{'='*60}")
    print("STARTING CONVOLUTION")
    print(f"{'='*60}")
    convolved_count = 0
    skipped_count = 0
    
    for target_dict in tqdm(TARGET_COORDS, desc="Convolving"):
        L_target = target_dict['l']
        B_target = target_dict['b']
        ra_target = target_dict['ra']
        dec_target = target_dict['dec']
        candidates = []
        for (L, B), fpath in file_index.items():
            if abs(L - L_target) <= SEARCH_RADIUS_DEG and abs(B - B_target) <= SEARCH_RADIUS_DEG:
                sep = angular_sep_deg(L_target, B_target, L, B)
                if sep <= SEARCH_RADIUS_DEG:
                    candidates.append((fpath, sep))

        if not candidates:
            skipped_count += 1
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
            skipped_count += 1
            continue

        spectra = np.array(spectra)
        weights = np.array(weights)
        num = np.nansum(spectra.T * weights, axis=1)
        den = np.sum(weights)
        conv_flux = num / den

        # ---- Save ----
        out_base = f"convolved_ra{ra_target:.1f}_dec{dec_target:.1f}"
        out_txt = os.path.join(OUT_DIR, out_base + ".txt")
        
        np.savetxt(out_txt, np.column_stack([VEL_GRID, conv_flux]),
                   header=f"Convolved spectrum RA={ra_target:.1f}, DEC={dec_target:.1f} (l={L_target:.1f}, b={B_target:.1f}), HPBW={HPBW_DEG} deg")
        convolved_count += 1
    
    print(f"\n{'='*60}")
    print("CONVOLUTION SUMMARY")
    print(f"{'='*60}")
    print(f"✓ Successfully convolved: {convolved_count} spectra")
    print(f"✗ Skipped (no candidates): {skipped_count} targets")
    print(f"Total targets processed: {len(TARGET_COORDS)}")
    print(f"\n{'='*60}")
    print("STARTING PLOTTING")
    print(f"{'='*60}")

# ---- Plotting loop (always executed) ----
if not args.recompute:
    print(f"\n{'='*60}")
    print("PLOTTING EXISTING RESULTS")
    print(f"{'='*60}")

plotted_count = 0
not_found_count = 0

for target_dict in tqdm(TARGET_COORDS, desc="Plotting"):
    L_target = target_dict['l']
    B_target = target_dict['b']
    ra_target = target_dict['ra']
    dec_target = target_dict['dec']
    out_base = f"convolved_ra{ra_target:.1f}_dec{dec_target:.1f}"
    out_txt = os.path.join(OUT_DIR, out_base + ".txt")
    out_png = os.path.join(OUT_DIR, out_base + ".png")
    
    # Check if convolved file exists
    if not os.path.exists(out_txt):
        not_found_count += 1
        continue
    
    # Load convolved spectrum
    data = np.loadtxt(out_txt)
    conv_vel = data[:, 0]
    conv_flux = data[:, 1]

    plt.figure(figsize=(5, 6))
    plt.plot(VEL_GRID, conv_flux, '-', lw=1.5, label='Convolved HI4PI Survey', color='blue', alpha=0.9)
    
    plt.legend(fontsize="small", loc='upper left')
    plt.xlabel("Velocity (km/s) w.r.t. LSR")
    plt.ylabel("Brightness temperature (K)")
    plt.xlim(-150, 100)
    plt.ylim(-5, 65)
    plt.title(f"21 cm line spectrum\nRA={ra_target:.1f}$^\\circ$, DEC={dec_target:.1f}$^\\circ$ ($l={L_target:.1f}^\\circ$, $b={B_target:.1f}^\\circ$)")
    plt.tight_layout()

    plt.savefig(out_png, dpi=300)
    plt.close()
    plotted_count += 1

print(f"\n{'='*60}")
print("PLOTTING SUMMARY")
print(f"{'='*60}")
print(f"✓ Successfully plotted: {plotted_count} spectra")
print(f"✗ Not found (skipped): {not_found_count} targets")
print(f"Total targets processed: {len(TARGET_COORDS)}")
print(f"\n{'='*60}")
print("ALL DONE!")
print(f"{'='*60}")
