import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import healpy as hp
# Add tqdm progress bar with safe fallback
try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable

# Path where your 192 FITS HPX files are stored
data_dir = "FITS_FILES"
files = sorted(glob.glob(os.path.join(data_dir, "HPX_*.fits")))

# HI4PI parameters
dv = 1.29  # km/s
northern_range = (-600, 600)
southern_range = (-470, 470)

def get_velocity_axis(n_channels):
    """Return velocity axis based on number of channels."""
    if n_channels > 1000:
        vmin, vmax = northern_range
    else:
        vmin, vmax = southern_range
    return np.linspace(vmin, vmax, n_channels)

def query_region(l0, b0, ddeg=10.0):
    """
    Query all spectra within +/- ddeg around (l0,b0).
    Returns list of (velocity_axis, spectrum, l, b).
    """
    results = []
    total_found = 0
    print(f"Querying region: l0={l0}, b0={b0}, size=±{ddeg}°")
    print(f"Scanning {len(files)} FITS files...")

    t = tqdm(files, desc="Scanning FITS files", unit="file")
    for f in t:
        with fits.open(f, memmap=True) as hdul:
            data = hdul[1].data
            glon = data["GLON"]
            glat = data["GLAT"]
            spectra = data["DATA"]

            # Find pixels within box around (l0, b0)
            mask = ((glon > l0 - ddeg) & (glon < l0 + ddeg) &
                    (glat > b0 - ddeg) & (glat < b0 + ddeg))

            if np.any(mask):
                count = int(np.sum(mask))
                print(f"{os.path.basename(f)}: {count} spectra in region")
                for lon, lat, spec in zip(glon[mask], glat[mask], spectra[mask]):
                    vel = get_velocity_axis(len(spec))
                    results.append((vel, spec, lon, lat))
                total_found += count
                try:
                    t.set_postfix_str(f"spectra={total_found}")
                except Exception:
                    pass
    print(f"Total spectra found: {total_found}")
    return results

def plot_region(l0, b0, ddeg=10.0):
    print("Starting region query...")
    spectra = query_region(l0, b0, ddeg)
    if not spectra:
        print("No spectra found in region.")
        return

    print(f"Plotting {len(spectra)} spectra...")
    plt.figure(figsize=(10,6))
    for vel, spec, lon, lat in tqdm(spectra, desc="Plotting", unit="spectrum"):
        plt.plot(vel, spec, lw=0.5, alpha=0.5)

    plt.xlabel("Velocity (km/s)")
    plt.ylabel("Brightness Temperature (K)")
    plt.title(f"HI4PI spectra within ±{ddeg}° of (l={l0}, b={b0})")
    plt.grid(True)
    print("Rendering plot window...")
    plt.show()
    print("Done.")


# Example: plot spectra around Galactic center
plot_region(70.0, 0.0, ddeg=10.0)
