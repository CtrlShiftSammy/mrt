import time
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from scipy.optimize import curve_fit, OptimizeWarning
import scipy.signal
from tqdm import tqdm
import argparse
import concurrent.futures
from astropy.coordinates import SkyCoord
import glob
import astropy.units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, SkyCoord, ICRS, Galactic, get_body_barycentric_posvel
from scipy.interpolate import interp1d, griddata
from scipy.ndimage import gaussian_filter1d
from scipy.signal import medfilt
from scipy.ndimage import binary_dilation
from scipy.signal import find_peaks
from scipy.interpolate import UnivariateSpline
from matplotlib.patches import Polygon
import matplotlib as mpl

RESULTS_FILE = "/mnt/ssd/Projects/MRT/fit_results.csv"

# Define model functions with a flat baseline (constant intercept only)
def one_gauss(x, baseline, A, center, sigma):
    return baseline + A * np.exp(-((x - center)**2) / (2 * sigma**2))

def two_gauss(x, baseline, A1, center1, sigma1, A2, center2, sigma2):
    return (baseline + 
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)))

def three_gauss(x, baseline, A1, center1, sigma1, A2, center2, sigma2, A3, center3, sigma3):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)) +
            A3 * np.exp(-((x - center3)**2)/(2*sigma3**2)))

def four_gauss(x, baseline, A1, center1, sigma1, A2, center2, sigma2,
                      A3, center3, sigma3, A4, center4, sigma4):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)) +
            A3 * np.exp(-((x - center3)**2)/(2*sigma3**2)) +
            A4 * np.exp(-((x - center4)**2)/(2*sigma4**2)))

def five_gauss(x, baseline, A1, center1, sigma1, A2, center2, sigma2,
                      A3, center3, sigma3, A4, center4, sigma4, A5, center5, sigma5):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)) +
            A3 * np.exp(-((x - center3)**2)/(2*sigma3**2)) +
            A4 * np.exp(-((x - center4)**2)/(2*sigma4**2)) +
            A5 * np.exp(-((x - center5)**2)/(2*sigma5**2)))

# Helper: try fitting a given model. Returns rss and fitted parameters.
def try_fit(model_func, x_data, y_data, p0, bounds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        popt, _ = curve_fit(model_func, x_data, y_data, p0=p0, bounds=bounds)
    rss = np.sum((y_data - model_func(x_data, *popt))**2)
    return rss, popt

# Load converted coordinates if available. Map filename -> galactic latitude.
def load_converted_coordinates():
    coord_file = "/mnt/ssd/Projects/MRT/converted_coordinates.csv"
    mapping = {}
    if os.path.exists(coord_file):
        df = pd.read_csv(coord_file)
        for _, row in df.iterrows():
            # Check if 'l' column exists, else default l to None
            l_val = row['l'] if 'l' in row and not pd.isnull(row['l']) else None
            mapping[os.path.basename(row['file'])] = (l_val, row['b'])
    return mapping

# Fit a single file and return signal (max amplitude) along with fit details.
def process_calibrated_file(file, gal_b):
    try:
        data = pd.read_csv(file, header=None)
    except Exception as e:
        print(f"Error reading {file}: {e}")
        return 0, None

    freqs = data.iloc[:,0].values
    intensities = data.iloc[:,1].values

    # restrict to signals between 1420 and 1421
    mask = (freqs >= 1420) & (freqs <= 1421)
    if np.sum(mask) < 5:
        return 0, None
    x_data = freqs[mask]
    y_data = intensities[mask]
    
    baseline = np.median(y_data)
    rss_baseline = np.sum((y_data - baseline)**2)

    # Add baseline model candidate
    models = {}
    models['baseline'] = (rss_baseline, [baseline], lambda x, baseline: np.full_like(x, baseline))
    
    sigma_min, sigma_max = 0.005, 0.1
    
    # If high galactic latitude, force only one-gaussian
    model_keys = ['one'] if (gal_b is not None and abs(gal_b) > 20) else ['one','two','three']
    
    # One gaussian:
    try:
        p0 = [baseline, max(y_data)-baseline, np.mean(x_data), 0.05]
        bounds = ([ -np.inf, 0, 1420, sigma_min],
                  [ np.inf, np.inf, 1421, sigma_max])
        rss, popt = try_fit(one_gauss, x_data, y_data, p0, bounds)
        models['one'] = (rss, popt, one_gauss)
    except Exception:
        pass

    if 'two' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/2, 1420.3, 0.05,
                  (max(y_data)-baseline)/2, 1420.7, 0.05]
            bounds = ([ -np.inf, 0, 1420, sigma_min, 0, 1420, sigma_min],
                      [ np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
            rss, popt = try_fit(two_gauss, x_data, y_data, p0, bounds)
            models['two'] = (rss, popt, two_gauss)
        except Exception:
            pass

    if 'three' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/3, 1420.25, 0.05,
                  (max(y_data)-baseline)/3, 1420.50, 0.05,
                  (max(y_data)-baseline)/3, 1420.75, 0.05]
            bounds = ([ -np.inf, 0, 1420, sigma_min, 0, 1420, sigma_min, 0, 1420, sigma_min],
                      [ np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
            rss, popt = try_fit(three_gauss, x_data, y_data, p0, bounds)
            models['three'] = (rss, popt, three_gauss)
        except Exception:
            pass

    if 'four' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/4, 1420.2, 0.05,
                  (max(y_data)-baseline)/4, 1420.4, 0.05,
                  (max(y_data)-baseline)/4, 1420.6, 0.05,
                  (max(y_data)-baseline)/4, 1420.8, 0.05]
            bounds = ([ -np.inf, 0, 1420, sigma_min, 0, 1420, sigma_min, 0, 1420, sigma_min, 0, 1420, sigma_min],
                      [ np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
            rss, popt = try_fit(four_gauss, x_data, y_data, p0, bounds)
            models['four'] = (rss, popt, four_gauss)
        except Exception:
            pass

    if 'five' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/5, 1420.15, 0.05,
                  (max(y_data)-baseline)/5, 1420.30, 0.05,
                  (max(y_data)-baseline)/5, 1420.45, 0.05,
                  (max(y_data)-baseline)/5, 1420.60, 0.05,
                  (max(y_data)-baseline)/5, 1420.75, 0.05]
            bounds = ([ -np.inf, 0, 1420, sigma_min,
                        0, 1420, sigma_min,
                        0, 1420, sigma_min,
                        0, 1420, sigma_min,
                        0, 1420, sigma_min],
                      [ np.inf, np.inf, 1421, sigma_max,
                        np.inf, 1421, sigma_max,
                        np.inf, 1421, sigma_max,
                        np.inf, 1421, sigma_max,
                        np.inf, 1421, sigma_max])
            rss, popt = try_fit(five_gauss, x_data, y_data, p0, bounds)
            models['five'] = (rss, popt, five_gauss)
        except Exception:
            pass

    # Select best model (lowest rss)
    if models:
        best_key = min(models, key=lambda k: models[k][0])
        best_rss, best_popt, best_model = models[best_key]
        improvement = (rss_baseline - best_rss) / rss_baseline if rss_baseline>0 else 0
        # Use amplitude from best model if not baseline
        if best_key == 'baseline':
            amplitude = 0.0
        elif best_key == 'one':
            amplitude = best_popt[1]
        elif best_key == 'two':
            amplitude = max(best_popt[1], best_popt[4])
        elif best_key == 'three':
            amplitude = max(best_popt[1], best_popt[4], best_popt[7])
        elif best_key == 'four':
            amplitude = max(best_popt[1], best_popt[4], best_popt[7], best_popt[10])
        elif best_key == 'five':
            amplitude = max(best_popt[1], best_popt[4], best_popt[7], best_popt[10], best_popt[13])
        
        amp_threshold = 1.0
        signal = amplitude if (improvement>0.05 and amplitude > amp_threshold) else 0.0
        # Prepare fitted curve for plotting.
        x_fit = np.linspace(1420, 1421, 200)
        y_fit = best_model(x_fit, *best_popt)
        
        # Plot the data and the fit.
        # plt.figure()
        # plt.scatter(x_data, y_data, label="Data", color="blue", s=10)
        # plt.plot(x_fit, y_fit, "r-", label=f"Fit ({best_key} model)")
        # plt.xlabel("Frequency")
        # plt.ylabel("Intensity")
        # plt.title(f"{os.path.basename(file)}: Signal = {signal:.2f}")
        # plt.legend()
        # plt.show(block=False)
        # plt.pause(100)
        # plt.close()
        return signal, (best_key, best_popt)
    else:
        return 0, None

def run_fit_mode():
    base_dir = "/mnt/ssd/Projects/MRT/Calibrated"
    coord_map = load_converted_coordinates()  # filename -> (l, b) mapping
    l_vals, b_vals, sig_vals = [], [], []
    
    tasks = []
    for folder in os.listdir(base_dir):
        # if not (90 <= int(folder.replace("deg", "")) < 160):
        #     continue
        if not folder.endswith("deg"):
            continue
        folder_path = os.path.join(base_dir, folder)
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        # print(f"Folder: {folder} - {len(csv_files)} files")
        for file in csv_files:
            basename = os.path.basename(file)
            # coord = coord_map.get(basename, (None, 0.0))
            coord = (float(basename.split("_")[1]), float(basename.split("_")[2]))
            # print(f"File: {basename} - Galactic coordinates: l = {coord[0]}, b = {coord[1]}")
            tasks.append((file, coord))
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        future_to_task = {executor.submit(process_calibrated_file, file, coord[1]): (file, coord) for file, coord in tasks}
        for future in tqdm(concurrent.futures.as_completed(future_to_task), total=len(future_to_task), desc="Processing files"):
            file, coord = future_to_task[future]
            # print(f"Processing {os.path.basename(file)}")
            # print(f"Galactic coordinates: l = {coord[0]}, b = {coord[1]}")
            try:
                signal, details = future.result()
                # print(f"Signal: {signal:.2f}, Model: {details[0]}, Parameters: {details[1]}")
            except Exception as e:
                print(f"File: {os.path.basename(file)} generated an exception: {e}")
                continue
            if coord[0] is not None:
                l_vals.append(coord[0])
                b_vals.append(coord[1])
                sig_vals.append(signal)
    
    # Dump results to CSV
    df = pd.DataFrame({"l": l_vals, "b": b_vals, "signal": sig_vals})
    df.to_csv(RESULTS_FILE, index=False)
    print(f"Fit results saved to {RESULTS_FILE}")

def run_plot_mode():
    if not os.path.exists(RESULTS_FILE):
        print(f"Results file {RESULTS_FILE} does not exist. Run in 'fit' mode first.")
        return
    df = pd.read_csv(RESULTS_FILE)
    # Convert signal column to numeric and drop any non-numeric rows
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["signal"])
    plt.figure()
    sc = plt.scatter(df["l"], df["b"], c=df["signal"], cmap="jet", s=50)
    plt.xlabel("Galactic Longitude")
    plt.ylabel("Galactic Latitude")
    plt.title("Signal Scatter Plot in Galactic Coordinates")
    plt.colorbar(sc, label="Signal Amplitude")
    plt.show()

def run_query_plot_mode():
    if not os.path.exists(RESULTS_FILE):
        print(f"Results file {RESULTS_FILE} does not exist. Run in 'fit' mode first.")
        return
    df = pd.read_csv(RESULTS_FILE)
    if df.empty:
        print("No data to query.")
        return
    # Convert 'l' and 'b' to numeric and drop invalid rows
    df["l"] = pd.to_numeric(df["l"], errors="coerce")
    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df = df.dropna(subset=["l", "b"])
    # Convert stored galactic coordinates to ICRS (RA, Dec)
    coords = SkyCoord(l=df["l"].values*u.deg, b=df["b"].values*u.deg, frame="galactic").icrs
    df["ra"] = coords.ra.deg
    df["dec"] = coords.dec.deg
    try:
        ra_input = float(input("Enter RA (in degrees): ").strip())
        dec_input = float(input("Enter Dec (in degrees): ").strip())
    except ValueError:
        print("Invalid input.")
        return
    # Determine 5° bin boundaries
    ra_bin_lower = (int(ra_input) // 5) * 5
    ra_bin_upper = ra_bin_lower + 5
    dec_bin_lower = (int(dec_input) // 5) * 5
    dec_bin_upper = dec_bin_lower + 5
    df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
                   (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
    if df_subset.empty:
        print(f"No records found in RA {ra_bin_lower}–{ra_bin_upper} and Dec {dec_bin_lower}–{dec_bin_upper}.")
        return
    plt.figure()
    sc = plt.scatter(df_subset["ra"], df_subset["dec"], c=df_subset["signal"], cmap="jet", s=50)
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.title(f"Calibrated Signals in RA {ra_bin_lower}-{ra_bin_upper}, Dec {dec_bin_lower}-{dec_bin_upper}")
    plt.colorbar(sc, label="Signal Amplitude")
    plt.show()

def run_query_galactic_mode():
    if not os.path.exists(RESULTS_FILE):
        print(f"Results file {RESULTS_FILE} does not exist. Run in 'fit' mode first.")
        return
    df = pd.read_csv(RESULTS_FILE)
    if df.empty:
        print("No data to query.")
        return
    # Convert galactic coordinate columns to numeric
    df["l"] = pd.to_numeric(df["l"], errors="coerce")
    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")  # <--- added conversion for signal
    df = df.dropna(subset=["l", "b", "signal"])
    
    # Convert stored galactic coordinates to ICRS (RA, Dec)
    coords = SkyCoord(l=df["l"].values*u.deg, b=df["b"].values*u.deg, frame="galactic").icrs
    df["ra"] = coords.ra.deg
    df["dec"] = coords.dec.deg
    try:
        gal_l = float(input("Enter Galactic Longitude (in degrees, -180 to 180): ").strip())
        gal_b = float(input("Enter Galactic Latitude (in degrees, -90 to 90): ").strip())
    except ValueError:
        print("Invalid input.")
        return
    # Convert input galactic coords to ICRS to get RA/Dec
    input_coord = SkyCoord(l=gal_l*u.deg, b=gal_b*u.deg, frame="galactic").icrs
    ra_input = input_coord.ra.deg
    dec_input = input_coord.dec.deg
    print(f"Converted to RA: {ra_input:.2f} deg, Dec: {dec_input:.2f} deg.")
    # Determine 5° bin boundaries same as mode 3
    ra_bin_lower = (int(ra_input) // 5) * 5
    ra_bin_upper = ra_bin_lower + 5
    dec_bin_lower = (int(dec_input) // 5) * 5
    dec_bin_upper = dec_bin_lower + 5
    df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
                   (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
    if df_subset.empty:
        print(f"No records found in RA {ra_bin_lower}–{ra_bin_upper} and Dec {dec_bin_lower}–{dec_bin_upper}.")
        return
    
    print(f"Found {len(df_subset)} records in RA {ra_bin_lower}–{ra_bin_upper} and Dec {dec_bin_lower}–{dec_bin_upper}.")
    
    base_dir = "/mnt/ssd/Projects/MRT/Calibrated"
    matching_files = []
    # Create a set of coordinate tuples from the subset (rounded for matching)
    coords_set = set(zip(df_subset["l"].round(2), df_subset["b"].round(2)))

    for folder in os.listdir(base_dir):
        if not folder.endswith("deg"):
            continue
        folder_path = os.path.join(base_dir, folder)
        for file in glob.glob(os.path.join(folder_path, "*.csv")):
            basename = os.path.basename(file)
            try:
                file_l = float(basename.split("_")[1])
                file_b = float(basename.split("_")[2])
                # print(f"File: {basename} - Galactic coordinates: l = {file_l}, b = {file_b}")
            except Exception:
                print(f"Error parsing filename {basename}: {e}")
                continue
            if (round(file_l, 2), round(file_b, 2)) in coords_set:
                matching_files.append(file)
                print(f"Found matching file: {file} for coordinates l = {file_l}, b = {file_b}")
    print(f"Found {len(matching_files)} matching files in the Calibrated directory.")
    if matching_files:
        plt.figure()
        for file in matching_files:
            try:
                data = pd.read_csv(file, header=None)
            except Exception as e:
                print(f"Error reading {file}: {e}")
                continue
            freqs = data.iloc[:, 0].values
            intensities = data.iloc[:, 1].values
            mask = (freqs >= 1420) & (freqs <= 1421)
            if np.sum(mask) < 5:
                continue
            x_data = freqs[mask]
            y_data = intensities[mask]
            plt.plot(x_data, y_data, label=os.path.basename(file))
        plt.xlabel("Frequency")
        plt.ylabel("Intensity")
        plt.title("Overlay of Calibrated Signals")
        plt.legend(fontsize="small", loc="upper right")
        plt.show()
    else:
        print("No matching files found in the Calibrated directory.")
    
    
    plt.figure()
    sc = plt.scatter(df_subset["ra"], df_subset["dec"], c=df_subset["signal"], cmap="jet", s=50)
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.title(f"Calibrated Signals in RA {ra_bin_lower}-{ra_bin_upper}, Dec {dec_bin_lower}-{dec_bin_upper}")
    plt.colorbar(sc, label="Signal Amplitude")
    plt.show()

def run_grid_plot_mode():
    if not os.path.exists(RESULTS_FILE):
        print(f"Results file {RESULTS_FILE} does not exist. Run in 'fit' mode first.")
        return
    df = pd.read_csv(RESULTS_FILE)


    # Convert l, b, and signal columns to numeric and drop invalid rows
    df["l"] = pd.to_numeric(df["l"], errors="coerce")
    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["l", "b", "signal"])
    # Convert galactic coordinates to RA/Dec.
    coords = SkyCoord(l=df["l"].values*u.deg, b=df["b"].values*u.deg, frame="galactic").icrs
    df["ra"] = coords.ra.deg
    df["dec"] = coords.dec.deg
    # --- Correction: divide signal by 2 for 60deg elevation points ---
    # Assume you have a way to map (l, b) to the folder, e.g. by checking if a file exists in 60deg folder
    base_dir = "/mnt/ssd/Projects/MRT/Calibrated"
    l_list = df["l"].values
    b_list = df["b"].values
    corrected_signals = []
    for l, b, sig in zip(df["l"], df["b"], df["signal"]):
        folder = os.path.join(base_dir, "60deg")
        # File pattern: *_l_b_*.csv (adjust if your naming is different)
        pattern = os.path.join(folder, f"*_{l}_{b}_*.csv")
        files = glob.glob(pattern)
        if files:
            corrected_signals.append(sig / 2.0)
        else:
            corrected_signals.append(sig)
    df["signal"] = corrected_signals
    # Define bins (RA from 0 to 360, Dec from -5 to 90 in 5° steps)
    ra_bins = np.arange(0, 365, 5)
    dec_bins = np.arange(-62.5, 92.5, 5)
    # Compute weighted average per bin.
    hist_sum, _, _ = np.histogram2d(df["dec"], df["ra"], bins=[dec_bins, ra_bins], weights=df["signal"])
    hist_count, _, _ = np.histogram2d(df["dec"], df["ra"], bins=[dec_bins, ra_bins])
    with np.errstate(divide="ignore", invalid="ignore"):
        average_signal = np.where(hist_count > 0, hist_sum/hist_count, np.nan)
    # Replace nan with minimum value for colormap
    min_val = np.nanmin(average_signal)
    average_signal_filled = np.where(np.isnan(average_signal), min_val, average_signal)
    # Compute vmax using the same method as for the galactic plot
    valid_vals = average_signal_filled[average_signal_filled > 0]
    vmax = np.mean(valid_vals) + 2.5 * np.std(valid_vals) if valid_vals.size > 0 else None
    # Plot as an image with colormap "turbo" and computed vmax.
    plt.figure(figsize=(12, 6))
    extent = [ra_bins[0], ra_bins[-1], dec_bins[0], dec_bins[-1]]
    im = plt.imshow(
        average_signal_filled,
        extent=extent,
        origin="lower",
        aspect="1",
        cmap="turbo",  # changed colormap from "jet" to "turbo"
        vmax=vmax
    )
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.title("Heatmap of HI line Signal Amplitudes", fontsize=13)

    cbar = plt.colorbar(im, label="Signal Amplitude", fraction=0.025, pad=0.04)  # shrink by half

    plt.savefig("Galactic_Grid_Plot.png", dpi=300, bbox_inches="tight")

    # --- Aitoff projection heatmap in Galactic coordinates ---
    # Prepare galactic coords and signal values
    l_vals_raw = df["l"].values            # original in [0,360)
    # remap to [-180,180] so negative longitudes carry data
    l_vals = np.where(l_vals_raw > 180, l_vals_raw - 360, l_vals_raw)
    b_vals = df["b"].values
    sig_vals = df["signal"].values
    # Define fine grid in l,b
    l_grid = np.linspace(-180, 180, 361)
    b_grid = np.linspace(-90, 90, 181)
    # Interpolate onto grid, missing regions → 0
    grid_sig = griddata(
        np.vstack((l_vals, b_vals)).T,
        sig_vals,
        (l_grid[None, :], b_grid[:, None]),
        method="linear",
        fill_value=0.0
    )
    # Convert to radians for Aitoff, shift l from [0,360]→[-π,π]
    l_rad = np.radians(l_grid)
    l_rad = np.where(l_rad > np.pi, l_rad - 2 * np.pi, l_rad)
    b_rad = np.radians(b_grid)
    Lon, Lat = np.meshgrid(l_rad, b_rad)
    # Plot
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111, projection="aitoff")
    # Calculate vmax as mean + 2*std of grid_sig (ignoring zeros)
    valid_vals = grid_sig[grid_sig > 0]
    vmax = np.mean(valid_vals) + 2.5 * np.std(valid_vals) if valid_vals.size > 0 else None
    mesh = ax.pcolormesh(Lon, Lat, grid_sig, cmap="turbo", shading="auto", vmax=vmax)
    ax.set_title("Heatmap of HI line Signal Amplitudes", fontsize=13)
    cbar2 = plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, label="Signal Amplitude", fraction=0.05)  # shrink by half
    plt.grid(True)

    # --- Draw and fill the declination = -60° contour in galactic coordinates ---
    # Sample galactic longitude from -180 to 180, declination fixed at -60°
    ra_dec60 = np.linspace(0, 360, 720)
    dec_dec60 = np.full_like(ra_dec60, -60.0)
    sky_icrs = SkyCoord(ra=ra_dec60*u.deg, dec=dec_dec60*u.deg, frame="icrs")
    sky_gal = sky_icrs.galactic
    l_contour = sky_gal.l.wrap_at(180*u.deg).radian
    b_contour = sky_gal.b.radian

    # For Aitoff, need l in [-pi, pi]
    # Build the polygon for filling
    # Remove NaNs (can occur at poles)
    mask = np.isfinite(l_contour) & np.isfinite(b_contour)
    l_contour = l_contour[mask]
    b_contour = b_contour[mask]
    # Build polygon points (close the polygon by adding endpoints at the bottom)
    # For fill, go along the contour, then down to b=-pi/2, then back along l reversed
    poly_l = np.concatenate([l_contour, l_contour[::-1]])
    poly_b = np.concatenate([b_contour, np.full_like(b_contour, -np.pi/2)])
    polygon_points = np.column_stack([poly_l, poly_b])
    poly = Polygon(polygon_points, closed=True, facecolor="black", edgecolor="none", zorder=10)
    ax.add_patch(poly)
    # Draw the contour line itself
    ax.plot(l_contour, b_contour, color="black", linewidth=1.5, zorder=11)

    plt.savefig("Galactic_Heatmap_Aitoff.png", dpi=300, bbox_inches="tight")

def run_glat0_mode():
    import glob  # ensure glob is imported locally
    base_dir = "/mnt/ssd/Projects/MRT/Calibrated"
    files = []
    for folder in os.listdir(base_dir):
        if folder.endswith("deg"):
            folder_path = os.path.join(base_dir, folder)
            files.extend(glob.glob(os.path.join(folder_path, "*.csv")))
    if not files:
        print("No files found in Calibrated folders.")
        return

    records = []
    for file in files:
        basename = os.path.basename(file)
        parts = basename.split("_")
        try:
            # Extract galactic l and b from the filename (second and third underscore-separated parts)
            l_val = float(parts[1])
            b_val = float(parts[2])
        except Exception as e:
            print(f"Skipping file {basename}: could not parse l and b: {e}")
            continue
        records.append({"file": file, "l": l_val, "b": b_val})
    if not records:
        print("No records to process.")
        return

    df = pd.DataFrame(records)
    # df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["l", "b"])#, "signal"])
    # Convert stored galactic coordinates to ICRS
    coords = SkyCoord(l=df["l"].values*u.deg, b=df["b"].values*u.deg, frame="galactic").icrs
    df["ra"] = coords.ra.deg
    df["dec"] = coords.dec.deg
    base_dir = "/mnt/ssd/Projects/MRT/Calibrated"

    # --- Add: Prepare to collect Gaussian fit results for all GL bins ---
    glat0_results = []

    for gl in range(-180, 180, 5):
        # Use the midpoint of the GL bin for conversion.
        center_gl = gl + 2.5
        center_coord = SkyCoord(l=center_gl*u.deg, b=0*u.deg, frame="galactic").icrs
        ra_input = center_coord.ra.deg
        dec_input = center_coord.dec.deg
        ra_bin_lower = (int(ra_input) // 5) * 5
        ra_bin_upper = ra_bin_lower + 5
        dec_bin_lower = (int(dec_input) // 5) * 5
        dec_bin_upper = dec_bin_lower + 5
        df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
                       (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
        if df_subset.empty:
            continue
        matching_files = []
        coords_set = set(zip(df_subset["l"].round(2), df_subset["b"].round(2)))

        # if not 0 <= gl < 90:
        #     print(f"Skipping GL {gl} as it is outside the range -90 to 90.")
        #     continue
            
        for folder in os.listdir(base_dir):
            if not folder.endswith("deg"):
                continue
            folder_path = os.path.join(base_dir, folder)
            for file in glob.glob(os.path.join(folder_path, "*.csv")):
                basename = os.path.basename(file)
                try:
                    file_l = float(basename.split("_")[1])
                    file_b = float(basename.split("_")[2])
                except Exception:
                    continue
                if (round(file_l, 2), round(file_b, 2)) in coords_set:
                    matching_files.append(file)
        if not matching_files:
            continue
        plt.figure()
        all_x, all_y = [], []
        for file in matching_files:
            try:
                data = pd.read_csv(file, header=None)
            except Exception:
                continue
            freqs = data.iloc[:, 0].values
            intensities = data.iloc[:, 1].values
            mask = (freqs >= 1419.4) & (freqs <= 1421.4)
            if np.sum(mask) < 5:
                continue
            # x_data = freqs[mask]

            file_time_from_name = (file.split("/")[-1]).split("_")[0]
            file_time = time.strptime(file_time_from_name, "%Y%m%d%H%M%S")
            corrected_time = time.mktime(file_time) - 3600 * 5.5  # Adjust for UTC+5:30
            time_obs = Time(corrected_time, format='unix', scale='utc')
            telescope_lat = 29.865336  # degrees
            telescope_lon = 77.892629  # degrees
            location = EarthLocation(lat=telescope_lat*u.deg, lon=telescope_lon*u.deg)
            target_gal_lat = file.split("_")[1]
            target_gal_lon = file.split("_")[2]
            elevation_str = file.split("_")[3]
            elevation = float(elevation_str.split("deg")[0])
            target_gal_lat = float(target_gal_lat)
            target_gal_lon = float(target_gal_lon)
            # Convert galactic coordinates to ICRS
            target = SkyCoord(l=target_gal_lat*u.deg, b=target_gal_lon*u.deg, frame='galactic').icrs

            gcrs = location.get_gcrs(time_obs)
            v_obs_geocentric = gcrs.velocity.to_cartesian()
            earth_posvel = get_body_barycentric_posvel('earth', time_obs)
            v_earth_bary = earth_posvel[1].xyz.to(u.km/u.s)
            v_total_bary = v_obs_geocentric.xyz + v_earth_bary

            sun_peculiar = np.array([11.1, 12.24, 7.25]) * u.km/u.s
            # Replace ICRS.get_transform_matrix(Galactic) with a constant rotation matrix.
            gal_to_icrs = np.array([[-0.05487556,  0.49410943, -0.86766615],
                                      [-0.87343709, -0.44482963, -0.19807637],
                                      [-0.48383502,  0.74698225,  0.45598378]]) * u.one
            sun_peculiar_icrs = np.dot(gal_to_icrs, sun_peculiar.value) * u.km/u.s
            v_total_LSR = v_total_bary + sun_peculiar_icrs

            target_icrs = target.icrs
            x = np.cos(target_icrs.dec.radian) * np.cos(target_icrs.ra.radian)
            y = np.cos(target_icrs.dec.radian) * np.sin(target_icrs.ra.radian)
            z = np.sin(target_icrs.dec.radian)
            los = np.array([x, y, z])
            v_rad_LSR = np.dot(v_total_LSR.value, los) * u.km/u.s

            rest_freq = 1420.405751768  # MHz
            c = 299792.458  # speed of light in km/s
            velocities = c * (rest_freq - freqs[mask]) / freqs[mask]
            # x_data = velocities
            velocities_lsr = velocities + v_rad_LSR.value  # Apply LSR correction
            x_data = velocities_lsr
            y_data = intensities[mask]

            # plt.plot(x_data, y_data, label=os.path.basename(file))
            # if 0 <= gl <= 90 or -90 <= gl < 0:
            #     all_x.append(x_data)
            #     all_y.append(y_data)
            # else:
            #     plt.plot(x_data, y_data, label=os.path.basename(file))

            all_x.append(x_data)
            all_y.append(y_data)
        if all_x:
            # Define a common velocity grid from the maximum of lower bounds to the minimum of upper bounds.
            v_min = max(x_arr.min() for x_arr in all_x)
            v_max = min(x_arr.max() for x_arr in all_x)
            common_v = np.linspace(v_min, v_max, 500)
            # Interpolate each spectrum onto the common velocity grid
            interp_y = [interp1d(x_arr, y_arr, bounds_error=False, fill_value="extrapolate")(common_v)
                        for x_arr, y_arr in zip(all_x, all_y)]
            stacked = np.stack(interp_y)
            avg_y = np.mean(stacked, axis=0)
            # avg_y = np.mean(interp_y, axis=0)
            # plt.plot(common_v, avg_y, "k-", linewidth=2, label="Average Spectrum")
            # print(f"x arrays: {all_x}")
            # print(f"y arrays: {all_y}")
            # print(f"common_v: {common_v}")
            # print(f"avg_y: {avg_y}")
            # --- Baseline models ---
            def linear_baseline(v, m, c):
                return m * v + c

            def exp_baseline(v, c, a, b, v0):
                return c - a * np.exp(-b * (v + v0))

            def multi_gauss_linear(v, m, c, *params):
                n = len(params) // 3
                y = linear_baseline(v, m, c)
                for i in range(n):
                    A = params[i * 3]
                    cen = params[i * 3 + 1]
                    sig = params[i * 3 + 2]
                    y += A * np.exp(-((v - cen) ** 2) / (2 * sig ** 2))
                return y

            def multi_gauss_exp(v, c, a, b, v0, *params):
                n = len(params) // 3
                y = exp_baseline(v, c, a, b, v0)
                for i in range(n):
                    A = params[i * 3]
                    cen = params[i * 3 + 1]
                    sig = params[i * 3 + 2]
                    y += A * np.exp(-((v - cen) ** 2) / (2 * sig ** 2))
                return y


            if 0 <= gl <= 180:
                # --- Skip RFI mitigation for gl == 45 and gl == 50 ---
                if gl == 50:
                    pass  # Do not perform RFI mitigation for these bins
                else:
                    # Fit a straight line baseline + 3 Gaussians in the 100±50 km/s region
                    region_mask = (common_v >= 50) & (common_v <= 150)
                    v_region = common_v[region_mask]
                    y_region = avg_y[region_mask]

                    # Initial guesses for baseline and 3 Gaussians
                    m_guess = 0.0
                    c_guess = np.median(y_region)
                    A_guess = y_region.max() - c_guess
                    if gl == 25:
                        centers_guess = [99, 116, 133]
                    elif gl == 30 or gl == 35:
                        centers_guess = [100, 115, 133]
                    elif gl == 40:
                        centers_guess = [116, 134, 95]
                    elif gl == 45:
                        centers_guess = [100, 120, 132]
                    elif gl == 55:
                        centers_guess = [98, 117, 133]
                    elif 90 <= gl < 180:
                        centers_guess = [70, 90, 100]
                    else:
                        centers_guess = np.linspace(95, 130, 3)
                    sig_guess = 1.5
                    p0_gauss = [m_guess, c_guess]
                    for cen in centers_guess:
                        p0_gauss.extend([A_guess, cen, sig_guess])

                    lower_bounds = [-np.inf, -np.inf] + [0, 0, 0] * 3
                    upper_bounds = [np.inf, np.inf] + [np.inf, 150, 5] * 3

                    def baseline_three_gauss(v, m, c, A1, c1, s1, A2, c2, s2, A3, c3, s3):
                        return (
                            m * v + c +
                            A1 * np.exp(-((v - c1) ** 2) / (2 * s1 ** 2)) +
                            A2 * np.exp(-((v - c2) ** 2) / (2 * s2 ** 2)) +
                            A3 * np.exp(-((v - c3) ** 2) / (2 * s3 ** 2))
                        )

                    try:
                        popt_gauss, _ = curve_fit(
                            baseline_three_gauss,
                            v_region, y_region, p0=p0_gauss, maxfev=10000, bounds=(lower_bounds, upper_bounds)
                        )
                    except Exception:
                        popt_gauss = p0_gauss

                    # Evaluate baseline + gaussians and subtract gaussians from data
                    baseline_vals = popt_gauss[0] * v_region + popt_gauss[1]
                    gauss_vals = (
                        popt_gauss[2] * np.exp(-((v_region - popt_gauss[3]) ** 2) / (2 * popt_gauss[4] ** 2)) +
                        popt_gauss[5] * np.exp(-((v_region - popt_gauss[6]) ** 2) / (2 * popt_gauss[7] ** 2)) +
                        popt_gauss[8] * np.exp(-((v_region - popt_gauss[9]) ** 2) / (2 * popt_gauss[10] ** 2))
                    )
                    corrected_y = y_region - gauss_vals
                    print(f"RFI Gaussian fit parameters for GL {gl}:")
                    print(f"Baseline: m={popt_gauss[0]:.3f}, c={popt_gauss[1]:.3f}")
                    for i in range(3):
                        A = popt_gauss[2 + i * 3]
                        cen = popt_gauss[3 + i * 3]
                        sig = popt_gauss[4 + i * 3]
                        print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")

                    # Plot original, baseline+gauss fit, and corrected
                    plt.plot(v_region, y_region, "b-", label="Original Data")
                    plt.plot(v_region, baseline_vals + gauss_vals, "k--", label="Line + 3 Gauss Fit")
                    plt.plot(v_region, corrected_y, "r-", label="Data minus 3 Gaussians")
                    for i in range(3):
                        A = popt_gauss[2 + i * 3]
                        cen = popt_gauss[3 + i * 3]
                        sig = popt_gauss[4 + i * 3]
                        comp = A * np.exp(-((v_region - cen) ** 2) / (2 * sig ** 2))
                        plt.plot(v_region, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)
                    plt.legend(fontsize="small", loc="upper right")
                    plt.title(f"GL {gl}: Line + 3 Gauss Fit and Residual (100±50 km/s)")
                    plt.xlabel("Velocity (km/s)")
                    plt.ylabel("Intensity")
                    plt.show(block=False)
                    plt.pause(0.1)
                    plt.close()

                    # --- Subtract RFI Gaussians from avg_y for all further processing ---
                    # Interpolate the fitted gaussians (not baseline) to the full common_v grid
                    gauss_vals_full = (
                        popt_gauss[2] * np.exp(-((common_v - popt_gauss[3]) ** 2) / (2 * popt_gauss[4] ** 2)) +
                        popt_gauss[5] * np.exp(-((common_v - popt_gauss[6]) ** 2) / (2 * popt_gauss[7] ** 2)) +
                        popt_gauss[8] * np.exp(-((common_v - popt_gauss[9]) ** 2) / (2 * popt_gauss[10] ** 2))
                    )
                    avg_y = avg_y - gauss_vals_full  # Use RFI-corrected avg_y from here on

            # Smoothing and spike removal
            smooth = gaussian_filter1d(avg_y, sigma=1.8)
            diff = avg_y - smooth
            threshold = np.std(diff)
            spike_inds = np.where(np.abs(diff) > threshold)[0]
            if spike_inds.size:
                avg_y[spike_inds] = smooth[spike_inds]

            baseline_guess = np.median(avg_y)
            m_guess = 0.0
            c_guess = baseline_guess
            # Only up to 4 Gaussians
            n_gauss = 4
            initial_params = []
            if gl == 0:
                cen_guess_array = [-30, 0, 0, 0]
            elif 5 <= gl <= 15:
                cen_guess_array = [-27, 5, 25, 45]
            elif 20 <= gl <= 25:
                cen_guess_array = [-25, 44, 40, 95]
            elif 30 <= gl <= 35:
                cen_guess_array = [-30, 6, 40, 95]
            elif 40 <= gl <= 45:
                cen_guess_array = [-45, 7, 35, 60]
            elif 50 <= gl <= 55:
                cen_guess_array = [-52, 8, 31, 56]
            elif 60 <= gl <= 65:
                cen_guess_array = [-65, -15, 7, 30]
            elif 70 <= gl <= 75:
                cen_guess_array = [-67, -22, 4, 28]
            elif 80 <= gl <= 85:
                cen_guess_array = [-72, -42, 2, 25]
            elif 90 <= gl <= 95:
                cen_guess_array = [-78, -48, -5, 10]
            else:
                cen_guess_array = np.linspace(-30, 60, n_gauss)
            for i in range(n_gauss):
                A_guess = avg_y.max() - baseline_guess
                cen_guess = cen_guess_array[i]
                sig_guess = 10.0
                initial_params.extend([A_guess, cen_guess, sig_guess])


            sigma_lower_bound = 5
            sigma_upper_bound = 13
            if gl >= 50:
                # Fit linear baseline + up to 4 gaussians
                p0_linear = [m_guess, c_guess] + initial_params
                n_comp = (len(p0_linear) - 2) // 3
                lower_bounds_linear = [-np.inf, -np.inf] + [0, -100, sigma_lower_bound] * n_comp
                upper_bounds_linear = [np.inf, np.inf] + [np.inf, 110, sigma_upper_bound] * n_comp

                try:
                    popt_linear, _ = curve_fit(
                        multi_gauss_linear, common_v, avg_y, p0=p0_linear,
                        bounds=(lower_bounds_linear, upper_bounds_linear), maxfev=10000
                    )
                except Exception:
                    popt_linear = p0_linear

                best_fit = multi_gauss_linear(common_v, *popt_linear)
                m, c = popt_linear[:2]
                baseline_vals = linear_baseline(common_v, m, c)
                gauss_params = popt_linear[2:]
                baseline_type = "linear"
                best_popt = popt_linear

                # Plot avg_y minus linear baseline
                plt.plot(common_v, avg_y - baseline_vals, "r-", linewidth=2, label="Signal")
                # plt.plot(common_v, baseline_vals, "b--", linewidth=2, label="Linear Baseline")

                # Plot each individual Gaussian component (from linear fit)
                n_comp = len(gauss_params) // 3
                for i in range(n_comp):
                    A = gauss_params[i * 3]
                    cen = gauss_params[i * 3 + 1]
                    sig = gauss_params[i * 3 + 2]
                    comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                    plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)

                # Print fitted parameters
                print(f"Fitted parameters for GL {gl}:")
                print(f"Linear baseline params: m={popt_linear[0]:.3f}, c={popt_linear[1]:.3f}")
                for i in range(n_comp):
                    A = gauss_params[i * 3]
                    cen = gauss_params[i * 3 + 1]
                    sig = gauss_params[i * 3 + 2]
                    print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")
                    # --- Add: Save result for this Gaussian ---
                    glat0_results.append({
                        "gl_bin_start": gl,
                        "gl_bin_end": gl+5,
                        "baseline_type": "linear",
                        "component": i+1,
                        "amplitude": A,
                        "velocity": cen,
                        "sigma": sig
                    })
            else:
                # Fit exp baseline + up to 4 gaussians

                # Guess initial parameters for the exponential baseline
                c_guess = 10  # Offset (baseline) guess
                a_guess = np.max(avg_y) - c_guess  # Amplitude guess
                b_guess = 0.05  # Decay rate guess (smaller, more flexible)
                v0_guess = 100  # Reference point for baseline

                # Combine baseline guesses with initial Gaussian parameters
                p0_exp = [c_guess, a_guess, b_guess, v0_guess] + initial_params

                # Calculate number of Gaussian components (each uses 3 params: A, center, sigma)
                n_comp_exp = (len(p0_exp) - 4) // 3

                # Set lower and upper bounds for all parameters
                # Baseline: c (any), a (>=0), b (>=0), v0 (>=-200)
                # Gaussians: A (>=0), center ([-90,90]), sigma ([0,25])
                lower_bounds_exp = [-np.inf, 0, 0, -200] + [0, -110, sigma_lower_bound] * n_comp_exp
                upper_bounds_exp = [100, np.inf, 10, 200] + [np.inf, 110, sigma_upper_bound] * n_comp_exp

                # Clean avg_y for fitting
                fit_y = np.nan_to_num(avg_y, nan=0.0, posinf=0.0, neginf=0.0)

                try:
                    # Fit the model: exponential baseline + multiple Gaussians
                    popt_exp, _ = curve_fit(
                        multi_gauss_exp, common_v, fit_y, p0=p0_exp,
                        bounds=(lower_bounds_exp, upper_bounds_exp), maxfev=20000
                    )
                    # Check for nan/inf in fit result
                    if not np.all(np.isfinite(popt_exp)):
                        print("Warning: Exponential fit produced non-finite parameters, using initial guess.")
                        popt_exp = p0_exp
                except Exception:
                    popt_exp = p0_exp

                # Evaluate the fitted model on the input data
                fit_exp = multi_gauss_exp(common_v, *popt_exp)
                exp_base = exp_baseline(common_v, *popt_exp[:4])
                avg_minus_exp = avg_y - exp_base

                # Extract Gaussian parameters
                gauss_params = popt_exp[4:]
                n_comp = len(gauss_params) // 3

                # Plot avg_y minus exponential baseline
                plt.plot(common_v, avg_minus_exp, "r-", linewidth=2, label="Spectrum")
                # plt.plot(common_v, exp_base, "b--", linewidth=2, label="Exponential Baseline")
                if gl >= 0:
                    # Plot each individual Gaussian component (from exp fit)
                    for i in range(n_comp):
                        A = gauss_params[i * 3]
                        cen = gauss_params[i * 3 + 1]
                        sig = gauss_params[i * 3 + 2]
                        comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                        plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)

                # Print fitted parameters
                print(f"Fitted parameters for GL {gl}:")
                print(f"Exponential baseline params: c={popt_exp[0]:.3f}, a={popt_exp[1]:.3f}, b={popt_exp[2]:.3f}, v0={popt_exp[3]:.3f}")
                for i in range(n_comp):
                    A = gauss_params[i * 3]
                    cen = gauss_params[i * 3 + 1]
                    sig = gauss_params[i * 3 + 2]
                    print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")
                    # --- Add: Save result for this Gaussian ---
                    glat0_results.append({
                        "gl_bin_start": gl,
                        "gl_bin_end": gl+5,
                        "baseline_type": "exp",
                        "component": i+1,
                        "amplitude": A,
                        "velocity": cen,
                        "sigma": sig
                    })

        plt.xlabel("Velocity LSR (km/s)")
        plt.legend(fontsize="small", loc="upper right")
        plt.ylabel("Temperature (K)")
        # plt.ylim(-100, 100)
        plt.title(f"Galactic Longitude {gl if gl>0 else 360+gl} to {gl+5 if gl>0 else 365+gl}")
        # plt.legend(fontsize="small", loc="upper right")
        out_filename = f"/mnt/ssd/Projects/MRT/overlay_gl_{gl}_{gl+5}.png"
        plt.savefig(out_filename)
        plt.close()
        print(f"Saved plot for GL {gl} to {gl+5} as {out_filename}")

    # --- Add: Save all Gaussian fit results to CSV ---
    if glat0_results:
        out_csv = "/mnt/ssd/Projects/MRT/glat0_gaussians.csv"
        pd.DataFrame(glat0_results).to_csv(out_csv, index=False)
        print(f"Saved Gaussian fit parameters for all GL bins to {out_csv}")

def main():
    while True:
        print("Select mode:")
        print("1. Fit mode (Process data and save results)")
        print("2. Plot mode (Plot all calibrated signals)")
        print("3. Query & Plot mode (Plot signals in a 5° RA/Dec window)")
        print("4. Query in Galactic Mode (Convert input galactic coords to RA/Dec and plot 5° window)")
        print("5. RA/Dec Grid Plot mode (Plot signals in 5° grids as pixels)")
        print("6. Galactic Latitude 0 Mode (Overlay signals for GL bins at latitude 0)")
        choice = input("Enter option number: ").strip()
        if choice == "1":
            run_fit_mode()
        elif choice == "2":
            run_plot_mode()
        elif choice == "3":
            run_query_plot_mode()
        elif choice == "4":
            run_query_galactic_mode()
        elif choice == "5":
            run_grid_plot_mode()
        elif choice == "6":
            run_glat0_mode()
        else:
            print("Invalid option. Exiting.")
            break

if __name__ == "__main__":
    main()
