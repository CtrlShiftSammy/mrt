#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import scienceplots

plt.style.use('science')
plt.rcParams['text.usetex'] = False

# ========== SETTINGS ==========
BINNED_SIGNAL_FILE = "ra_dec_binned_signal.csv"
CONVOLVED_DIR = "convolved_fullsky"
OUTPUT_DIR = "recalibration_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== Load binned signal data ==========
print("Loading binned signal data...")
df = pd.read_csv(BINNED_SIGNAL_FILE)
print(f"Loaded {len(df)} rows")

# Get unique RA and DEC values for grid
ra_bins = np.sort(df['ra_bin_center'].unique())
dec_bins = np.sort(df['dec_bin_center'].unique())
print(f"RA bins: {len(ra_bins)}, DEC bins: {len(dec_bins)}")

# Initialize arrays for storing results
signal_amplitude = np.full((len(dec_bins), len(ra_bins)), np.nan)
convolved_max_amplitude = np.full((len(dec_bins), len(ra_bins)), np.nan)
ratio_map = np.full((len(dec_bins), len(ra_bins)), np.nan)

# ========== Process each entry ==========
print("\nProcessing entries...")
processed_count = 0
skipped_zero = 0
skipped_missing = 0

for idx, row in df.iterrows():
    ra_center = row['ra_bin_center']
    dec_center = row['dec_bin_center']
    signal = row['signal']
    
    # Skip if signal is zero
    if signal <= 4 or np.isnan(signal):
        skipped_zero += 1
        continue
    # else:
    #     print(f"Processing RA={ra_center:.6f}, DEC={dec_center:.6f} with signal={signal:.3f} K")
    
    # Find corresponding convolved file
    filename = f"convolved_ra{ra_center:.1f}_dec{(dec_center+0.28):.1f}.txt"
    filepath = os.path.join(CONVOLVED_DIR, filename)
    
    if not os.path.exists(filepath):
        skipped_missing += 1
        print(f"  Missing convolved file: {filepath}, skipping...")
        continue
    # else:
        # print(f"  Found convolved file: {filepath}")
    
    # Load convolved spectrum and find maximum
    try:
        data = np.loadtxt(filepath)
        velocity = data[:, 0]
        flux = data[:, 1]
        max_amplitude = np.max(flux)
        max_amplitude_thresh_normal = 24.0
        max_amplitude_thresh_fallback = 20.0
        
        # Check if we need to use the fallback threshold for this declination
        # First, count how many points at this declination pass the normal threshold
        dec_mask = df['dec_bin_center'] == dec_center
        dec_signals = df.loc[dec_mask, 'signal']
        
        # For each signal at this declination, check corresponding convolved files
        passes_normal_count = 0
        for _, dec_row in df[dec_mask].iterrows():
            dec_ra = dec_row['ra_bin_center']
            dec_signal = dec_row['signal']
            if dec_signal <= 4:
                continue
            dec_filename = f"convolved_ra{dec_ra:.1f}_dec{(dec_center+0.28):.1f}.txt"
            dec_filepath = os.path.join(CONVOLVED_DIR, dec_filename)
            if os.path.exists(dec_filepath):
                try:
                    dec_data = np.loadtxt(dec_filepath)
                    dec_max_amp = np.max(dec_data[:, 1])
                    if dec_max_amp > max_amplitude_thresh_normal:
                        passes_normal_count += 1
                        break
                except:
                    pass
        
        # Use fallback threshold if no points at this declination pass the normal threshold
        threshold_to_use = max_amplitude_thresh_fallback if passes_normal_count == 0 else max_amplitude_thresh_normal
        
        if max_amplitude <= threshold_to_use:
            skipped_zero += 1
            continue
        
        # Calculate ratio
        ratio = max_amplitude / signal if signal != 0 else np.nan
        
        # Store in arrays
        ra_idx = np.where(ra_bins == ra_center)[0][0]
        dec_idx = np.where(dec_bins == dec_center)[0][0]
        
        signal_amplitude[dec_idx, ra_idx] = signal
        convolved_max_amplitude[dec_idx, ra_idx] = max_amplitude
        ratio_map[dec_idx, ra_idx] = ratio
        
        processed_count += 1
        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        skipped_missing += 1

print(f"\n{'='*60}")
print(f"Processing complete!")
print(f"Successfully processed: {processed_count}")
print(f"Skipped (zero signal): {skipped_zero}")
print(f"Skipped (missing/error): {skipped_missing}")
print(f"{'='*60}\n")

# ========== Plot 1: Both amplitudes as 2 subplots ==========
print("Creating amplitude comparison plot...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1a: Signal amplitude
im1 = ax1.pcolormesh(ra_bins, dec_bins, signal_amplitude, 
                     cmap='viridis', shading='auto')
contour1 = ax1.contour(ra_bins, dec_bins, signal_amplitude, 
                       colors='white', linewidths=0.5, alpha=0.6)
ax1.clabel(contour1, inline=True, fontsize=8)
ax1.set_xlabel('RA (deg)')
ax1.set_ylabel('DEC (deg)')
ax1.set_title('Binned Signal Amplitude')
cbar1 = plt.colorbar(im1, ax=ax1, label='Amplitude (K)', orientation='horizontal')
ax1.set_aspect('auto')

# Plot 1b: Convolved max amplitude
im2 = ax2.pcolormesh(ra_bins, dec_bins, convolved_max_amplitude, 
                     cmap='viridis', shading='auto')
contour2 = ax2.contour(ra_bins, dec_bins, convolved_max_amplitude, 
                       colors='white', linewidths=0.5, alpha=0.6)
ax2.clabel(contour2, inline=True, fontsize=8)
ax2.set_xlabel('RA (deg)')
ax2.set_ylabel('DEC (deg)')
ax2.set_title('Convolved Spectrum Max Amplitude')
cbar2 = plt.colorbar(im2, ax=ax2, label='Amplitude (K)', orientation='horizontal')
ax2.set_aspect('auto')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'amplitude_comparison.png'), dpi=300)
plt.show()
plt.close()

# ========== Plot 2: Ratio heatmap ==========
print("Creating ratio heatmap...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1, 4]})

# Left subplot: Declination vs Mean Ratio
dec_mean_ratios = []
dec_std_ratios = []
for dec_idx in range(len(dec_bins)):
    dec_ratios = ratio_map[dec_idx, :]
    valid_dec_ratios = dec_ratios[~np.isnan(dec_ratios)]
    if len(valid_dec_ratios) > 0:
        dec_mean_ratios.append(np.mean(valid_dec_ratios))
        dec_std_ratios.append(np.std(valid_dec_ratios))
    else:
        dec_mean_ratios.append(np.nan)
        dec_std_ratios.append(np.nan)

dec_mean_ratios = np.array(dec_mean_ratios)
dec_std_ratios = np.array(dec_std_ratios)

ax1.errorbar(dec_mean_ratios, dec_bins, xerr=dec_std_ratios, 
             fmt='o', markersize=4, capsize=3, linewidth=1)
ax1.set_ylim(-60, 90)
ax1.set_ylabel('DEC (deg)')
ax1.set_xlabel('Mean Ratio')
ax1.set_title('Mean Ratio vs Declination')
ax1.grid(True, alpha=0.3)

# Right subplot: Ratio heatmap
im = ax2.pcolormesh(ra_bins, dec_bins, ratio_map, 
                   cmap='jet', shading='auto')#, vmin=0, vmax=10)
ax2.set_xlabel('RA (deg)')
ax2.set_ylabel('DEC (deg)')
ax2.set_title('Ratio: Convolved Max Amplitude / Binned Signal')
cbar = plt.colorbar(im, ax=ax2, label='Ratio')
ax2.set_aspect('auto')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'ratio_heatmap.png'), dpi=300)
plt.show()
plt.close()


# Save declination vs ratio data to CSV
dec_ratio_df = pd.DataFrame({
    'dec_bin_center': np.round(dec_bins+0.28, 1),
    'mean_ratio': dec_mean_ratios,
    'std_ratio': dec_std_ratios
})
dec_ratio_df.to_csv(os.path.join(OUTPUT_DIR, 'dec_vs_ratio.csv'), index=False)
print(f"Saved: {os.path.join(OUTPUT_DIR, 'dec_vs_ratio.csv')}")

print("\nCalculating statistics...")
valid_ratios = ratio_map[~np.isnan(ratio_map)]
if len(valid_ratios) > 0:
    stats = {
        'mean_ratio': np.mean(valid_ratios),
        'median_ratio': np.median(valid_ratios),
        'std_ratio': np.std(valid_ratios),
        'min_ratio': np.min(valid_ratios),
        'max_ratio': np.max(valid_ratios)
    }
    
    print(f"\nRatio Statistics:")
    print(f"  Mean:   {stats['mean_ratio']:.3f}")
    print(f"  Median: {stats['median_ratio']:.3f}")
    print(f"  Std:    {stats['std_ratio']:.3f}")
    print(f"  Min:    {stats['min_ratio']:.3f}")
    print(f"  Max:    {stats['max_ratio']:.3f}")
    
    # Save to file
    with open(os.path.join(OUTPUT_DIR, 'ratio_statistics.txt'), 'w') as f:
        f.write("Ratio Statistics (Convolved Max / Binned Signal)\n")
        f.write("="*50 + "\n")
        for key, value in stats.items():
            f.write(f"{key}: {value:.6f}\n")
    
    print(f"\nSaved: {os.path.join(OUTPUT_DIR, 'ratio_statistics.txt')}")

print("\nAll done!")
