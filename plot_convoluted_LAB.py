import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u

import healpy as hp
# Add tqdm progress bar with safe fallback
from tqdm import tqdm

# Path where your 192 FITS HPX files are stored
data_dir = "FITS_FILES"
files = sorted(glob.glob(os.path.join(data_dir, "HPX_*.fits")))

# HI4PI parameters
# northern_range = (-600, 600)
northern_range = (-470, 470)
southern_range = (-470, 470)

def get_velocity_axis(lon, lat, n_channels):
    """Return velocity axis based on the target pixel's declination (ICRS).
    Northern declination (dec >= 0°): use northern_range,
    Southern declination (dec < 0°): use southern_range.
    """
    # convert Galactic (l, b) to ICRS to get declination
    coord = SkyCoord(l=lon * u.deg, b=lat * u.deg, frame='galactic')
    dec = coord.icrs.dec.deg
    if dec >= 0.0:
        vmin, vmax = northern_range
    else:
        vmin, vmax = southern_range
    return np.linspace(vmin, vmax, n_channels)

def build_or_load_index(data_dir, cache_file='hi4pi_index.npz'):
    """Build a lightweight index mapping every pixel to (file_index, row_index) or load it from cache.

    The index contains arrays: GLON, GLAT, FILE_IDX, ROW_IDX and FILES (list of filenames).
    This avoids loading all spectra into RAM.
    Returns (glon_all, glat_all, file_idx_all, row_idx_all, files)
    """
    if os.path.exists(cache_file):
        print(f"Loading cached index from {cache_file}...")
        arr = np.load(cache_file, allow_pickle=True)
        glon_all = arr['GLON']
        glat_all = arr['GLAT']
        file_idx_all = arr['FILE_IDX']
        row_idx_all = arr['ROW_IDX']
        files = list(arr['FILES'])
        print(f"Loaded {len(glon_all)} pixels from cache (from {len(files)} files).")
        return glon_all, glat_all, file_idx_all, row_idx_all, files

    print("Building lightweight index from FITS files (low RAM usage)...")
    files = sorted(glob.glob(os.path.join(data_dir, "HPX_*.fits")))

    glon_list = []
    glat_list = []
    file_idx_list = []
    row_idx_list = []

    total = 0
    t = tqdm(files, desc="Indexing FITS files", unit="file")
    for i, f in enumerate(t):
        with fits.open(f, memmap=True) as hdul:
            data = hdul[1].data
            glon = np.array(data["GLON"])
            glat = np.array(data["GLAT"])
            n = glon.size

            glon_list.append(glon)
            glat_list.append(glat)
            file_idx_list.append(np.full(n, i, dtype=np.int32))
            row_idx_list.append(np.arange(n, dtype=np.int32))

            total += n
            try:
                t.set_postfix_str(f"pixels={total}")
            except Exception:
                pass

    glon_all = np.concatenate(glon_list)
    glat_all = np.concatenate(glat_list)
    file_idx_all = np.concatenate(file_idx_list)
    row_idx_all = np.concatenate(row_idx_list)

    # Save compact index to compressed npz
    np.savez_compressed(cache_file,
                        GLON=glon_all,
                        GLAT=glat_all,
                        FILE_IDX=file_idx_all,
                        ROW_IDX=row_idx_all,
                        FILES=np.array(files, dtype=object))
    print(f"Saved lightweight cache to {cache_file} with {len(glon_all)} pixels and {len(files)} files.")
    return glon_all, glat_all, file_idx_all, row_idx_all, files


def query_region(l0, b0, ddeg=10.0):
    """
    Query all spectra within +/- ddeg around (l0,b0) using the lightweight cached index.
    Returns list of (velocity_axis, spectrum, l, b).

    This function filters coordinates in memory, then opens only the FITS files
    that contain matching pixels and reads the relevant rows on demand.
    """
    results = []
    print(f"Querying region: l0={l0}, b0={b0}, size=±{ddeg}°")

    # Load or build the lightweight index
    glon_all, glat_all, file_idx_all, row_idx_all, files = build_or_load_index(data_dir, cache_file='hi4pi_index.npz')

    # Build mask against cached coordinate arrays
    mask = ((glon_all > l0 - ddeg) & (glon_all < l0 + ddeg) &
            (glat_all > b0 - ddeg) & (glat_all < b0 + ddeg))

    total_found = int(np.sum(mask))
    print(f"Total spectra found in cache for region: {total_found}")

    if total_found == 0:
        return results

    # Extract matching fields
    glon_match = glon_all[mask]
    glat_match = glat_all[mask]
    file_idx_match = file_idx_all[mask]
    row_idx_match = row_idx_all[mask]

    # Group matches by file index to minimize FITS opens
    groups = {}
    for fidx, ridx, lon, lat in zip(file_idx_match, row_idx_match, glon_match, glat_match):
        groups.setdefault(int(fidx), []).append((int(ridx), float(lon), float(lat)))
    print(f"Total FITS files to read: {len(groups)}")
    # For each file, open once and read all required rows
    for fidx, entries in groups.items():
        fname = files[fidx]
        with fits.open(fname, memmap=True) as hdul:
            print(f"Reading {fname}...")
            data = hdul[1].data
            # Vectorized bulk row read per file
            rows = np.fromiter((r for r, _, _ in entries), dtype=int)
            lons = np.fromiter((lon for _, lon, _ in entries), dtype=float)
            lats = np.fromiter((lat for _, _, lat in entries), dtype=float)
            data_rows = data[rows]
            specs = np.stack(data_rows["DATA"])    # shape (n_rows, n_chan)

            for lon, lat, spec in zip(lons, lats, specs):
                vel = get_velocity_axis(lon, lat, len(spec))
                results.append((vel, spec, lon, lat))

    return results

def angular_separation(l1, b1, l2, b2):
    """Return angular separation in degrees between two galactic coordinates."""
    # convert to radians
    l1r, b1r, l2r, b2r = np.deg2rad([l1, b1, l2, b2])
    dl = l1r - l2r
    cosd = np.sin(b1r) * np.sin(b2r) + np.cos(b1r) * np.cos(b2r) * np.cos(dl)
    cosd = np.clip(cosd, -1.0, 1.0)
    return np.rad2deg(np.arccos(cosd))


def gaussian_beam_weight(sep_deg, hpbw_deg):
    """Gaussian beam weight given angular separation and HPBW (both in degrees).

    Weight uses a Gaussian where HPBW = 2*sqrt(2 ln 2) * sigma.
    """
    sigma = hpbw_deg / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * (sep_deg / sigma) ** 2)


def convolve_spectra_with_beam(spectra_list, l0, b0, hpbw_deg):
    """
    Convolve (beam-weight) a list of spectra with a Gaussian beam centered at (l0,b0).

    spectra_list: list of (vel, spec, lon, lat)
    returns: (velocity_axis, convolved_spectrum)
    """
    if not spectra_list:
        return None, None

    # Reference velocity axis
    v_ref = spectra_list[0][0]
    nchan = len(v_ref)
    weight_sum = np.zeros(nchan)
    spec_sum = np.zeros(nchan)

    for vel, spec, lon, lat in spectra_list:
        # If spectrum channelization differs, resample to reference axis
        if len(spec) != nchan:
            spec = np.interp(v_ref, vel, spec)
        sep = angular_separation(lon, lat, l0, b0)
        w = gaussian_beam_weight(sep, hpbw_deg)
        spec_sum += w * spec
        weight_sum += w

    # Avoid division by zero
    denom = np.where(weight_sum == 0.0, 1.0, weight_sum)
    convolved = spec_sum / denom
    return v_ref, convolved

def plot_region(l0, b0, ddeg, hpbw_deg):
    print("Starting region query...")
    spectra = query_region(l0, b0, ddeg)
    if not spectra:
        print("No spectra found in region.")
        return

    print(f"Computing beam-convolved spectrum (HPBW={hpbw_deg}°) and plotting {len(spectra)} spectra...")
    v_conv, conv_spec = convolve_spectra_with_beam(spectra, l0, b0, hpbw_deg)

    plt.figure(figsize=(10, 6))
    # plot all individual spectra faintly
    # for vel, spec, lon, lat in tqdm(spectra, desc="Plotting", unit="spectrum"):
    #     plt.plot(vel, spec, lw=0.5, alpha=0.3, color='gray')
    filename = f"glat0_final_spectrum_gl{round(l0-2.5)}.txt"
    if os.path.exists(filename):
        data = np.loadtxt(filename, delimiter=',', skiprows=1)
        vel = data[:,0]
        spec = data[:,1]
        plt.plot(vel, 2*spec, color="blue", linewidth=2, label="2xSignal")
    # plot beam-convolved spectrum prominently
    if conv_spec is not None:
        plt.plot(v_conv, conv_spec, lw=2.0, color='red', label=f'Beam-convolved ({hpbw_deg}° HPBW)')
        plt.legend()
        # Save v_conv and conv_spec to a text file
        output_filename = f"convolved_spectrum_l{round(l0-2.5)}_b{b0}.txt"
        np.savetxt(output_filename, np.column_stack((v_conv, conv_spec)), header="Velocity(km/s),Brightness Temperature(K)", delimiter=",")

    plt.xlabel("Velocity (km/s)")
    plt.ylabel("Brightness Temperature (K)")
    plt.title(f"HI4PI spectra within ±{ddeg}° of (l={l0-2.5}, b={b0})")
    plt.grid(True)
    print("Rendering plot window...")
    plt.savefig(f"HI4PI_spectra_l{l0-2.5}_b{b0}.png", dpi=300)
    # plt.show()
    print("Done.")


l_min = 0
l_max = 180
# for l0 in range(l_min, l_max + 1, 5):
    # plot_region(l0+2.5, 0.0, ddeg=40.0, hpbw_deg=20.0)
# plot_region(80.0 + 2.5, 0.0, ddeg=30.0, hpbw_deg=20.0)
plot_region(80.0 + 2.5, 0.0, ddeg=0.5, hpbw_deg=0.0100)