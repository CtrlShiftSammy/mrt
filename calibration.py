import math
import time
import os
import re
import glob
from datetime import datetime
import pandas as pd
import shutil
import logging
from tqdm import tqdm
import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")   # use PyQt5 backend
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import scienceplots
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, ICRS, Galactic, get_body_barycentric_posvel, CartesianRepresentation
from astropy.time import Time
import astropy.units as u
import warnings
from scipy.optimize import curve_fit, OptimizeWarning
import multiprocessing
from scipy.interpolate import interp1d, griddata, UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from matplotlib.patches import Polygon
from tqdm import tqdm
import concurrent.futures
import requests
from matplotlib.cm import ScalarMappable

BOT_TOKEN = "7535905628:AAH3X2_8X1tUlSvqfvSc-KUj9kEqNdMh_mw"
CHAT_ID = "5642006266"
TELEGRAM_API = f"https://api.telegram.org/bot{BOT_TOKEN}"
BASE_DIR = "/home/kaustavb/Documents/mrt"

# Suppress font warnings and configure fallback fonts
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
plt.style.use('science')
plt.rcParams['text.usetex'] = False
# Set fallback fonts to avoid missing font warnings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'Liberation Sans']

# Initialize logging.
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

# -----------------------------------------------
# Helper Functions
# -----------------------------------------------

def parse_timestamp(filename):
    """
    Parse the timestamp from a filename assumed to have the format:
    YYYY-MM-DD_HH.MM.SS.[fraction]_..._spectrum.csv

    Example: "2025-01-29_00.01.55.5_Roorkee_180_0_spectrum.csv"
    """
    base = os.path.basename(filename)
    # Regex to capture date and time parts
    # print(f"Parsing timestamp from filename: {base}")
    # Updated regex to capture seconds with optional fractional part
    match = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2}\.\d{2}\.\d{2}(?:\.\d+)?)_", base)
    if match:
        date_str = match.group(1)
        time_str = match.group(2)  # e.g., "00.01.55.5"
        # Convert "00.01.55.5" to "00:01:55.5"
        parts = time_str.split('.')
        if len(parts) >= 3:
            hour, minute, second = parts[0], parts[1], parts[2]
            sec_fraction = "." + ".".join(parts[3:]) if len(parts) > 3 else ""
            time_formatted = f"{hour}:{minute}:{second}{sec_fraction}"
            dt_str = f"{date_str} {time_formatted}"
            try:
                dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S.%f")
            except ValueError:
                dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
            return dt
    return None

def load_intervals(dat_filepath):
    """
    Load the calibration/reading intervals from a .dat file.
    Expected .dat file format (CSV with header):
        start_datetime, end_datetime, observation_type, angle
    Each datetime should be in "YYYY-MM-DD HH:MM:SS" format.
    
    For example:
        2025-01-29 23:55:00,2025-01-30 00:05:00,HOT_CALIBRATION,180
        2025-01-30 00:05:01,2025-01-30 00:15:00,DRIFT_SCAN,30
    """
    intervals = pd.read_csv(dat_filepath, sep=r"\s*,\s*", engine="python")

    intervals['start_datetime'] = pd.to_datetime(intervals['start_datetime'],
                                                   format="%Y-%m-%d %H:%M:%S")
    intervals['end_datetime'] = pd.to_datetime(intervals['end_datetime'],
                                                 format="%Y-%m-%d %H:%M:%S")
    return intervals

def get_elevation_bins(min_elev=30, max_elev=180, step=5):
    """Return a list of elevation bins from min_elev to max_elev in step increments."""
    return list(range(min_elev, max_elev + 1, step))

# -----------------------------------------------
# Data Processing
# -----------------------------------------------

def process_spectrum_files(spectrum_dir, dat_filepath, cache_filepath=os.path.join(BASE_DIR, "processed_spectra.csv"), force=False):
    """
    Searches for spectrum files in spectrum_dir, extracts the timestamp,
    reads the .dat file for intervals, and classifies each file as either 
    HOT_CALIBRATION or DRIFT_SCAN. For DRIFT_SCAN files, the assigned scan angle is recorded.

    Uses a CSV cache to speed up subsequent runs.
    """
    # Try to load from cache if available and not forcing recompute.
    if not force and os.path.exists(cache_filepath):
        try:
            df_cached = pd.read_csv(cache_filepath, parse_dates=['timestamp'])
            logging.info(f"Loaded processed index from cache: {cache_filepath} ({len(df_cached)} rows)")
            return df_cached
        except Exception as e:
            logging.warning(f"Failed to load cache {cache_filepath}: {e}. Recomputing...")

    # Find all CSV files ending with "*_spectrum.csv"
    file_pattern = os.path.join(spectrum_dir, "*_spectrum.csv")
    spectrum_files = glob.glob(file_pattern)
    total_files = len(spectrum_files)
    logging.info(f"Found {total_files} files in directory: {spectrum_dir}")
    
    # Load interval definitions from the dat file.
    intervals = load_intervals(dat_filepath)
    intervals.columns = intervals.columns.str.strip().str.lstrip('#')

    data_list = []
    for file in tqdm(spectrum_files, desc="Processing files", unit="file"):
        timestamp = parse_timestamp(file)
        if timestamp is None:
            logging.warning(f"Skipped file (invalid timestamp): {file}")
            continue  # Skip files that do not match the expected pattern
        
        # Default to DRIFT_SCAN if not in any calibration interval.
        obs_type = "DRIFT_SCAN"
        assigned_angle = None
        
        # Check whether the timestamp falls in any defined interval.
        for _, row in intervals.iterrows():
            if row['start_datetime'] <= timestamp <= row['end_datetime']:
                obs_type = row['observation_type']
                assigned_angle = row['angle']
                
                break
        
        data_list.append({
            'file': file,
            'timestamp': timestamp,
            'observation_type': obs_type,
            'assigned_angle': assigned_angle
        })
    
    df = pd.DataFrame(data_list)
    logging.info(f"Processed {len(df)} valid files out of {total_files}.")

    # Save to cache for faster reloads next time.
    try:
        df.to_csv(cache_filepath, index=False)
        logging.info(f"Saved processed index to {cache_filepath}")
    except Exception as e:
        logging.error(f"Failed to save cache to {cache_filepath}: {e}")

    return df

def organize_files_by_elevation(processed_df, elevation_bins, output_base=os.path.join(BASE_DIR, "Output")):
    # Only consider DRIFT_SCAN files with an assigned angle.
    drift_df = processed_df[(processed_df['observation_type'] == "DRIFT_SCAN") & 
                            (processed_df['assigned_angle'].notnull())]
    total_files = len(drift_df)
    logging.info(f"Found {total_files} DRIFT_SCAN files with assigned angle to organize.")
    processed_count = 0
    for _, row in tqdm(drift_df.iterrows(), total=total_files, desc="Organizing files", unit="file"):
        try:
            scan_angle = float(row['assigned_angle'])
        except ValueError:
            logging.error(f"Cannot convert assigned_angle to float for file: {row['file']}")
            continue
        closest_bin = min(elevation_bins, key=lambda x: abs(x - scan_angle))
        dest_dir = os.path.join(output_base, f"{closest_bin}deg")
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = os.path.join(dest_dir, os.path.basename(row['file']))
        if os.path.exists(dest_path):  # file already copied, skip
            # logging.info(f"File already exists: {dest_path}. Skipping.")
            continue
        try:
            shutil.copy2(row['file'], dest_path)
            processed_count += 1
            remaining = total_files - processed_count
            # logging.info(f"Copied: {row['file']} -> {dest_path} ({remaining} files remaining}")
        except Exception as e:
            logging.error(f"Error copying {row['file']} to {dest_path}: {e}")
    logging.info("File organization complete.")

def organize_hot_calibration_files(processed_df, dat_filepath, output_base=os.path.join(BASE_DIR, "Output")):
    # Load intervals from the .dat file.
    intervals = load_intervals(dat_filepath)
    intervals.columns = intervals.columns.str.strip().str.lstrip('#')
    # Filter only hot calibration intervals.
    hot_intervals = intervals[intervals['observation_type'] == "HOT_CALIBRATION"]
    total_copied = 0
    for _, interval in hot_intervals.iterrows():
        start = interval['start_datetime']
        end = interval['end_datetime']
        folder_name = f"HOT_{start.strftime('%Y%m%d_%H%M%S')}_{end.strftime('%Y%m%d_%H%M%S')}"
        dest_dir = os.path.join(output_base, folder_name)
        os.makedirs(dest_dir, exist_ok=True)
        # Filter files that belong to this interval.
        files_in_interval = processed_df[(processed_df['timestamp'] >= start) & (processed_df['timestamp'] <= end)]
        copied_count = 0
        for _, row in files_in_interval.iterrows():
            dest_path = os.path.join(dest_dir, os.path.basename(row['file']))
            if os.path.exists(dest_path):  # already copied, skip
                # logging.info(f"File already exists: {dest_path}. Skipping.")
                continue
            try:
                shutil.copy2(row['file'], dest_path)
                copied_count += 1
            except Exception as e:
                logging.error(f"Error copying {row['file']} to {dest_dir}: {e}")
        logging.info(f"Copied {copied_count} files for hot calibration interval: {folder_name}")
    logging.info("File organization complete.")

def plot_hot_calibration_summary_matplotlib(output_base=os.path.join(BASE_DIR, "Output")):
    """
    For each HOT_CALIBRATION folder, calculates and plots using matplotlib the average, highest, and lowest spectra,
    and dumps the average spectrum as a CSV file.
    """
    for folder in os.listdir(output_base):
        if folder.startswith("HOT_"):
            folder_path = os.path.join(output_base, folder)
            files = glob.glob(os.path.join(folder_path, "*_spectrum.csv"))
            if not files:
                logging.info(f"No spectrum files found in {folder_path}")
                continue
            spectra_list = []
            frequencies = None
            for file in files:
                try:
                    # Assuming CSV files contain frequency vs intensity data like:
                    # 1.413000000000000000e+03,6.822750091552734375e+01 
                    data = pd.read_csv(file, header=None)
                    if frequencies is None:
                        frequencies = data.iloc[:, 0].values  # take frequency values from the first file
                    intensities = data.iloc[:, 1].values
                    spectra_list.append(intensities)
                except Exception as e:
                    logging.error(f"Error reading {file}: {e}")
            if not spectra_list or frequencies is None:
                continue
            spectra_arr = np.vstack(spectra_list)
            avg = np.mean(spectra_arr, axis=0)
            high = np.max(spectra_arr, axis=0)
            low = np.min(spectra_arr, axis=0)
            
            plt.figure()
            plt.plot(frequencies, avg, label="Average")
            plt.plot(frequencies, high, linestyle="--", label="Highest")
            plt.plot(frequencies, low, linestyle=":", label="Lowest")
            plt.title(f"Hot Calibration Summary: {folder}")
            plt.xlabel("Frequency")
            plt.ylabel("Intensity")
            plt.legend()
            plot_path = os.path.join(folder_path, "matplotlib_summary_plot.png")
            plt.savefig(plot_path)
            logging.info(f"Saved matplotlib plot for {folder} to {plot_path}")
            
            # Dump the average spectrum as a CSV file.
            # avg_csv_path = os.path.join(folder_path, "average_spectrum.csv")
            # pd.DataFrame(avg).to_csv(avg_csv_path, header=False, index=False)
            # logging.info(f"Dumped average spectrum to {avg_csv_path}")

def process_elevation_folders(elevation_base=os.path.join(BASE_DIR, "Output")):
    # Hard-coded telescope location (example coordinates)
    telescope_lat = 29.865336  # degrees
    telescope_lon = 77.892629  # degrees
    location = EarthLocation(lat=telescope_lat*u.deg, lon=telescope_lon*u.deg)
    
    # Initialize list for new coordinate entries.
    coord_records = []
    
    coord_save_path = os.path.join(BASE_DIR, "converted_coordinates.csv")
    # Load already processed files from coord_save_path.
    if os.path.exists(coord_save_path):
        try:
            existing_df = pd.read_csv(coord_save_path)
            processed_files = set(existing_df['file'].tolist())
        except Exception:
            processed_files = set()
    else:
        processed_files = set()
    
    for folder in os.listdir(elevation_base):
        if not folder.endswith("deg"):
            continue
        folder_path = os.path.join(elevation_base, folder)
        try:
            elev_angle = int(folder.replace("deg", ""))
        except ValueError:
            continue
        
        spectra_intensity_list = []
        frequencies = None
        
        files = glob.glob(os.path.join(folder_path, "*_spectrum.csv"))
        valid_files = []
        timestamps = []
        for file in tqdm(files, desc=f"Scanning files in {folder}", unit="file"):
            if file in processed_files:
                continue
            ts = parse_timestamp(file)
            if ts:
                valid_files.append(file)
                timestamps.append(ts)
            else:
                logging.warning(f"Skipped file (invalid timestamp): {file}")
        if timestamps:
            obstime_array = Time(timestamps)
            # adjust the time to UTC+5:30
            obstime_array = obstime_array - 5.5*u.hour
            n = len(obstime_array)
            if elev_angle <= 90:
                alt_val, az_val = elev_angle, 0
            else:
                alt_val, az_val = 180 - elev_angle, 180
            alts = np.full(n, alt_val)
            azs = np.full(n, az_val)
            aa = AltAz(alt=alts*u.deg, az=azs*u.deg, obstime=obstime_array, location=location)
            coords = SkyCoord(aa).icrs.galactic
            for i in range(n):
                coord_records.append({
                    'file': valid_files[i],
                    'timestamp': timestamps[i].isoformat(),
                    'l': coords.l.deg[i],
                    'b': coords.b.deg[i]
                })
        for file in tqdm(valid_files, desc=f"Processing {folder} files", unit="file"):
            try:
                data = pd.read_csv(file, header=None)
                if frequencies is None:
                    frequencies = data.iloc[:,0].values
                spectra_intensity_list.append(data.iloc[:,1].values)
            except Exception as e:
                logging.error(f"Error reading spectrum from {file}: {e}")
        if spectra_intensity_list and frequencies is not None:
            spectra_arr = np.vstack(spectra_intensity_list)
            avg_spec = np.mean(spectra_arr, axis=0)
            max_spec = np.max(spectra_arr, axis=0)
            min_spec = np.min(spectra_arr, axis=0)
            plt.figure()
            plt.plot(frequencies, avg_spec, label="Average")
            plt.plot(frequencies, max_spec, linestyle="--", label="Max")
            plt.plot(frequencies, min_spec, linestyle=":", label="Min")
            plt.title(f"Spectra Statistics for {folder}")
            plt.xlabel("Frequency")
            plt.ylabel("Intensity")
            plt.legend()
            plt.show(block=False)
            time.sleep(3)
            plt.close()
    # Append new records to the existing coordinates file.
    if coord_records:
        if os.path.exists(coord_save_path):
            try:
                existing_df = pd.read_csv(coord_save_path)
            except Exception:
                existing_df = pd.DataFrame()
        else:
            existing_df = pd.DataFrame()
        new_df = pd.DataFrame(coord_records)
        final_df = pd.concat([existing_df, new_df], ignore_index=True)
        final_df.to_csv(coord_save_path, index=False)
        logging.info(f"Stored converted coordinates to {coord_save_path}")
    else:
        logging.info("No new galactic coordinate data available from elevation folders.")

def plot_galactic_scatter(coordinates_file=os.path.join(BASE_DIR, "converted_coordinates.csv")):
    # Reads stored coordinates and plots the scatter plot along with the horizon curve.
    if not os.path.exists(coordinates_file):
        logging.error("Converted coordinates file not found. Please run folder processing first.")
        return
    coord_df = pd.read_csv(coordinates_file)
    if coord_df.empty:
        logging.info("No coordinate data found in the stored file.")
        return
    gal_longitudes = np.array(coord_df['l'].tolist())
    # Wrap values to [-180, 180):
    gal_longitudes = ((gal_longitudes + 180) % 360) - 180
    gal_latitudes = np.array(coord_df['b'].tolist())
    
    plt.figure()
    plt.scatter(gal_longitudes, gal_latitudes, s=10, c='blue', alpha=0.7, label='Drift Scans')
    plt.xlim(-180, 180)
    
    mid_time = Time("2025-02-01 00:00:00", format='iso', scale='utc')
    # Create a time array spanning 24 hours centered on mid_time.
    delta_hours = np.linspace(-12, 12, 100)  # 100 time samples
    time_array = mid_time + delta_hours*u.hour
    
    # For each time, compute the horizon point at fixed az=180 and alt=0.
    az_fixed = 180.0  # degrees
    alt_fixed = 0.0   # degrees
    azs = np.full(len(time_array), az_fixed)
    alts = np.full(len(time_array), alt_fixed)
    telescope_lat = 29.865336  # degrees
    telescope_lon = 77.892629  # degrees
    location = EarthLocation(lat=telescope_lat*u.deg, lon=telescope_lon*u.deg)
    aa = AltAz(alt=alts*u.deg, az=azs*u.deg, obstime=time_array, location=location)
    horizon_coords = SkyCoord(aa).icrs.galactic
    l_horizon = horizon_coords.l.deg
    # Wrap the horizon longitudes into (-180, 180).
    l_horizon = ((l_horizon + 180) % 360) - 180
    b_horizon = horizon_coords.b.deg
    # Instead of plotting a line, create a polygon shape for the below horizon curve.
    # Close the curve by appending endpoints down to -90 (assumed minimum latitude).
    poly_l = list(l_horizon)
    poly_b = list(b_horizon)
    plt.fill(poly_l, poly_b, color='black', alpha=0.5, label='Below Horizon')
    
    plt.title("Galactic Coordinates of Drift Scans")
    plt.xlabel("Galactic Longitude (deg)")
    plt.ylabel("Galactic Latitude (deg)")
    plt.legend()
    plt.show()
# Define model functions.
def one_gauss(x, intercept, slope, amplitude, center, sigma):
    return intercept + slope*x + amplitude * np.exp(-((x - center)**2) / (2 * sigma**2))
def two_gauss(x, intercept, slope, amp1, center1, sigma1, amp2, center2, sigma2):
    return intercept + slope*x + \
        amp1 * np.exp(-((x - center1)**2) / (2 * sigma1**2)) + \
        amp2 * np.exp(-((x - center2)**2) / (2 * sigma2**2))
def three_gauss(x, intercept, slope, amp1, center1, sigma1, amp2, center2, sigma2, amp3, center3, sigma3):
    return intercept + slope*x + \
        amp1 * np.exp(-((x - center1)**2) / (2 * sigma1**2)) + \
        amp2 * np.exp(-((x - center2)**2) / (2 * sigma2**2)) + \
        amp3 * np.exp(-((x - center3)**2) / (2 * sigma3**2))
def four_gauss(x, intercept, slope, amp1, center1, sigma1, amp2, center2, sigma2, 
                        amp3, center3, sigma3, amp4, center4, sigma4):
    return (intercept + slope*x +
            amp1 * np.exp(-((x - center1)**2) / (2 * sigma1**2)) +
            amp2 * np.exp(-((x - center2)**2) / (2 * sigma2**2)) +
            amp3 * np.exp(-((x - center3)**2) / (2 * sigma3**2)) +
            amp4 * np.exp(-((x - center4)**2) / (2 * sigma4**2)))
def five_gauss(x, intercept, slope, amp1, center1, sigma1, amp2, center2, sigma2, 
                        amp3, center3, sigma3, amp4, center4, sigma4, amp5, center5, sigma5):
    return (intercept + slope*x +
            amp1 * np.exp(-((x - center1)**2) / (2 * sigma1**2)) +
            amp2 * np.exp(-((x - center2)**2) / (2 * sigma2**2)) +
            amp3 * np.exp(-((x - center3)**2) / (2 * sigma3**2)) +
            amp4 * np.exp(-((x - center4)**2) / (2 * sigma4**2)) +
            amp5 * np.exp(-((x - center5)**2) / (2 * sigma5**2)))

def _worker_process_file(task):
    start_time = time.time()
    # Unpack task info.
    idx, file, folder, gal_l, gal_b = task
    mask_lower = 1420.15
    mask_upper = 1420.8
    sigma_min_bound = 0.005
    sigma_max_bound = 0.1

    multigaussian_fitting_window = 45

    model_used = None      # new variable to store best model key
    model_params = None    # new variable to store best model parameters

    
    try:
        t1 = time.time()
        data = pd.read_csv(file, header=None)

        freqs = data.iloc[:, 0].values
        intensities = data.iloc[:, 1].values
        t2=time.time()
        csv_read_time = t2 - t1
        # print(f"Read Time: {csv_read_time:.4f} seconds")
        t1 = time.time()
        mask = (freqs >= mask_lower) & (freqs <= mask_upper)
        t2=time.time()
        masking_time = t2 - t1
        # print(f"Masking Time: {masking_time:.4f} seconds")

        if np.sum(mask) < 5:
            signal = np.nan
            fitted = False
        else:
            t1 = time.time()
            x_data = freqs[mask]
            y_data = intensities[mask]
            coeffs = np.polyfit(x_data, y_data, 1)
            slope_init, intercept_init = coeffs[0], coeffs[1]
            baseline_pred = intercept_init + slope_init * x_data
            rss_baseline = np.sum((y_data - baseline_pred)**2)
            t2=time.time()
            baseline_fit_time = t2 - t1
            # print(f"Data selection & Baseline Fit Time: {baseline_fit_time:.4f} seconds")
            models = {}
            t1=time.time()
            try:
                p0_one = [intercept_init, slope_init, np.max(y_data)-np.median(y_data), 1420.5, 0.1]
                bounds_one = ([-np.inf, -np.inf, 0, 1420.15, sigma_min_bound], [np.inf, np.inf, np.inf, 1420.8, sigma_max_bound])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", OptimizeWarning)
                    popt_one, _ = curve_fit(one_gauss, x_data, y_data, p0=p0_one, bounds=bounds_one)
                rss_one = np.sum((y_data - one_gauss(x_data, *popt_one))**2)
                models['one'] = (rss_one, popt_one, one_gauss)
            except Exception:
                pass
            t2=time.time()
            one_gauss_fit_time = t2 - t1
            # print(f"One Gaussian Fit Time: {one_gauss_fit_time:.4f} seconds")
            
            if abs(gal_b) <= multigaussian_fitting_window:
                t1=time.time()
                try:
                    p0_two = [
                        intercept_init, slope_init,
                        (np.max(y_data)-np.median(y_data))/2, 1420.4, 0.1,
                        (np.max(y_data)-np.median(y_data))/2, 1420.5, 0.1
                    ]
                    bounds_two = (
                        [-np.inf, -np.inf, 0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound],
                        [np.inf, np.inf, np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound]
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", OptimizeWarning)
                        popt_two, _ = curve_fit(two_gauss, x_data, y_data, p0=p0_two, bounds=bounds_two)
                    rss_two = np.sum((y_data - two_gauss(x_data, *popt_two))**2)
                    models['two'] = (rss_two, popt_two, two_gauss)
                except Exception:
                    pass
                t2=time.time()
                two_gauss_fit_time = t2 - t1
                # print(f"Two Gaussian Fit Time: {two_gauss_fit_time:.4f} seconds")
                t1=time.time()
                try:
                    p0_three = [
                        intercept_init, slope_init,
                        (np.max(y_data)-np.median(y_data))/3, 1420.4, 0.1,
                        (np.max(y_data)-np.median(y_data))/3, 1420.5, 0.1,
                        (np.max(y_data)-np.median(y_data))/3, 1420.4, 0.1
                    ]
                    bounds_three = (
                        [-np.inf, -np.inf, 0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound],
                        [np.inf, np.inf, np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound]
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", OptimizeWarning)
                        popt_three, _ = curve_fit(three_gauss, x_data, y_data, p0=p0_three, bounds=bounds_three)
                    rss_three = np.sum((y_data - three_gauss(x_data, *popt_three))**2)
                    models['three'] = (rss_three, popt_three, three_gauss)
                except Exception:
                    pass
                t2=time.time()
                three_gauss_fit_time = t2 - t1
                # print(f"Three Gaussian Fit Time: {three_gauss_fit_time:.4f} seconds")
                # t1=time.time()
                # try:
                #     p0_four = [
                #         intercept_init, slope_init,
                #         (np.max(y_data)-np.median(y_data))/4, 1420.4, 0.1,
                #         (np.max(y_data)-np.median(y_data))/4, 1420.405, 0.1,
                #         (np.max(y_data)-np.median(y_data))/4, 1420.5, 0.1,
                #         (np.max(y_data)-np.median(y_data))/4, 1420.55, 0.1
                #     ]
                #     bounds_four = (
                #         [-np.inf, -np.inf, 0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound],
                #         [ np.inf,  np.inf, np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound, 
                #         np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound]
                #     )
                #     with warnings.catch_warnings():
                #         warnings.simplefilter("ignore", OptimizeWarning)
                #         popt_four, _ = curve_fit(four_gauss, x_data, y_data, p0=p0_four, bounds=bounds_four)
                #     rss_four = np.sum((y_data - four_gauss(x_data, *popt_four))**2)
                #     models['four'] = (rss_four, popt_four, four_gauss)
                # except Exception:
                #     pass
                # t2=time.time()
                # four_gauss_fit_time = t2 - t1
                # print(f"Four Gaussian Fit Time: {four_gauss_fit_time:.4f} seconds")
                # t1=time.time()
                # try:
                #     p0_five = [
                #         intercept_init, slope_init,
                #         (np.max(y_data)-np.median(y_data))/5, 1420.4, 0.1,
                #         (np.max(y_data)-np.median(y_data))/5, 1420.45, 0.1,
                #         (np.max(y_data)-np.median(y_data))/5, 1420.5, 0.1,
                #         (np.max(y_data)-np.median(y_data))/5, 1420.4, 0.1,
                #         (np.max(y_data)-np.median(y_data))/5, 1420.5, 0.1
                #     ]
                #     bounds_five = (
                #         [-np.inf, -np.inf, 0, 1420.15, sigma_min_bound,
                #         0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound,
                #         0, 1420.15, sigma_min_bound, 0, 1420.15, sigma_min_bound],
                #         [ np.inf,  np.inf, np.inf, 1420.8, sigma_max_bound,
                #         np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound,
                #         np.inf, 1420.8, sigma_max_bound, np.inf, 1420.8, sigma_max_bound]
                #     )
                #     with warnings.catch_warnings():
                #         warnings.simplefilter("ignore", OptimizeWarning)
                #         popt_five, _ = curve_fit(five_gauss, x_data, y_data, p0=p0_five, bounds=bounds_five)
                #     rss_five = np.sum((y_data - five_gauss(x_data, *popt_five))**2)
                #     models['five'] = (rss_five, popt_five, five_gauss)
                # except Exception:
                #     pass
                # t2=time.time()
                # five_gauss_fit_time = t2 - t1
                # print(f"Five Gaussian Fit Time: {five_gauss_fit_time:.4f} seconds")


            t1=time.time()
            if models:
                best_model_key = min(models, key=lambda k: models[k][0])
                best_rss, best_popt, best_func = models[best_model_key]
                model_used = best_model_key      # store the best model key
                model_params = best_popt         # store its parameters
                improvement = (rss_baseline - best_rss) / rss_baseline if rss_baseline != 0 else 0
                if best_model_key == 'one':
                    amplitude = best_popt[2]
                elif best_model_key == 'two':
                    amplitude = max(best_popt[2], best_popt[5])
                elif best_model_key == 'three':
                    amplitude = max(best_popt[2], best_popt[5], best_popt[8])
                elif best_model_key == 'four':
                    amplitude = max(best_popt[2], best_popt[5], best_popt[8], best_popt[11])
                elif best_model_key == 'five':
                    amplitude = max(best_popt[2], best_popt[5], best_popt[8], best_popt[11], best_popt[14])
                amplitude_threshold = 1.0
                if improvement < 0.05 or amplitude < amplitude_threshold:
                    signal = 0.0
                    fitted = False
                else:
                    signal = amplitude
                    fitted = True

                # if amplitude > 400:
                #     #print how the signal is calculated
                #     print(f"File: {file}")
                #     print(f"Parameters: {best_popt}")
                #     print(f"Baseline: y = {best_popt[0]} + {best_popt[1]}*x")
                #     print(f"Model: {best_model_key}")
                #     if best_model_key == "one":
                #         print(f"Gaussian 1: A = {best_popt[2]}, center = {best_popt[3]}, sigma = {best_popt[4]}")
                #     elif best_model_key == "two":
                #         print(f"Gaussian 1: A = {best_popt[2]}, center = {best_popt[3]}, sigma = {best_popt[4]}")
                #         print(f"Gaussian 2: A = {best_popt[5]}, center = {best_popt[6]}, sigma = {best_popt[7]}")
                #     elif best_model_key == "three":
                #         print(f"Gaussian 1: A = {best_popt[2]}, center = {best_popt[3]}, sigma = {best_popt[4]}")
                #         print(f"Gaussian 2: A = {best_popt[5]}, center = {best_popt[6]}, sigma = {best_popt[7]}")
                #         print(f"Gaussian 3: A = {best_popt[8]}, center = {best_popt[9]}, sigma = {best_popt[10]}")
                #     elif best_model_key == "four":
                #         print(f"Gaussian 1: A = {best_popt[2]}, center = {best_popt[3]}, sigma = {best_popt[4]}")
                #         print(f"Gaussian 2: A = {best_popt[5]}, center = {best_popt[6]}, sigma = {best_popt[7]}")
                #         print(f"Gaussian 3: A = {best_popt[8]}, center = {best_popt[9]}, sigma = {best_popt[10]}")
                #         print(f"Gaussian 4: A = {best_popt[11]}, center = {best_popt[12]}, sigma = {best_popt[13]}")
                #     elif best_model_key == "five":
                #         print(f"Gaussian 1: A = {best_popt[2]}, center = {best_popt[3]}, sigma = {best_popt[4]}")
                #         print(f"Gaussian 2: A = {best_popt[5]}, center = {best_popt[6]}, sigma = {best_popt[7]}")
                #         print(f"Gaussian 3: A = {best_popt[8]}, center = {best_popt[9]}, sigma = {best_popt[10]}")
                #         print(f"Gaussian 4: A = {best_popt[11]}, center = {best_popt[12]}, sigma = {best_popt[13]}")
                #         print(f"Gaussian 5: A = {best_popt[14]}, center = {best_popt[15]}, sigma = {best_popt[16]}")
                        
                #     print(f"Signal: {signal}")
                # # if idx % 1000 == 0:
                #     x_fit = np.linspace(x_data.min(), x_data.max(), 100)
                #     y_fit = best_func(x_fit, *best_popt)
                #     baseline = best_popt[0] + best_popt[1]*x_fit
                #     plt.figure()
                #     plt.scatter(x_data, y_data, color="blue", label="Data")
                #     plt.plot(x_fit, y_fit, "r-", label="Total Fit")
                #     plt.plot(x_fit, baseline, "g--", label="Baseline")
                #     if best_model_key == "one":
                #         comp1 = best_popt[2]*np.exp(-((x_fit - best_popt[3])**2)/(2*(best_popt[4]**2)))
                #         plt.plot(x_fit, baseline+comp1, "m:", label="Gaussian 1")
                #     elif best_model_key == "two":
                #         comp1 = best_popt[2]*np.exp(-((x_fit - best_popt[3])**2)/(2*(best_popt[4]**2)))
                #         comp2 = best_popt[5]*np.exp(-((x_fit - best_popt[6])**2)/(2*(best_popt[7]**2)))
                #         plt.plot(x_fit, baseline+comp1, "m:", label="Gaussian 1")
                #         plt.plot(x_fit, baseline+comp2, "c-.", label="Gaussian 2")
                #     elif best_model_key == "three":
                #         comp1 = best_popt[2]*np.exp(-((x_fit - best_popt[3])**2)/(2*(best_popt[4]**2)))
                #         comp2 = best_popt[5]*np.exp(-((x_fit - best_popt[6])**2)/(2*(best_popt[7]**2)))
                #         comp3 = best_popt[8]*np.exp(-((x_fit - best_popt[9])**2)/(2*(best_popt[10]**2)))
                #         plt.plot(x_fit, baseline+comp1, "m:", label="Gaussian 1")
                #         plt.plot(x_fit, baseline+comp2, "c-.", label="Gaussian 2")
                #         plt.plot(x_fit, baseline+comp3, "y--", label="Gaussian 3")
                #     elif best_model_key == "four":
                #         comp1 = best_popt[2]*np.exp(-((x_fit - best_popt[3])**2)/(2*(best_popt[4]**2)))
                #         comp2 = best_popt[5]*np.exp(-((x_fit - best_popt[6])**2)/(2*(best_popt[7]**2)))
                #         comp3 = best_popt[8]*np.exp(-((x_fit - best_popt[9])**2)/(2*(best_popt[10]**2)))
                #         comp4 = best_popt[11]*np.exp(-((x_fit - best_popt[12])**2)/(2*(best_popt[13]**2)))
                #         plt.plot(x_fit, baseline+comp1, "m:", label="Gaussian 1")
                #         plt.plot(x_fit, baseline+comp2, "c-.", label="Gaussian 2")
                #         plt.plot(x_fit, baseline+comp3, "y--", label="Gaussian 3")
                #         plt.plot(x_fit, baseline+comp4, "k:", label="Gaussian 4")
                #     elif best_model_key == "five":
                #         comp1 = best_popt[2]*np.exp(-((x_fit - best_popt[3])**2)/(2*(best_popt[4]**2)))
                #         comp2 = best_popt[5]*np.exp(-((x_fit - best_popt[6])**2)/(2*(best_popt[7]**2)))
                #         comp3 = best_popt[8]*np.exp(-((x_fit - best_popt[9])**2)/(2*(best_popt[10]**2)))
                #         comp4 = best_popt[11]*np.exp(-((x_fit - best_popt[12])**2)/(2*(best_popt[13]**2)))
                #         comp5 = best_popt[14]*np.exp(-((x_fit - best_popt[15])**2)/(2*(best_popt[16]**2)))
                #         plt.plot(x_fit, baseline+comp1, "m:", label="Gaussian 1")
                #         plt.plot(x_fit, baseline+comp2, "c-.", label="Gaussian 2")
                #         plt.plot(x_fit, baseline+comp3, "y--", label="Gaussian 3")
                #         plt.plot(x_fit, baseline+comp4, "k:", label="Gaussian 4")
                #         plt.plot(x_fit, baseline+comp5, "b-.", label="Gaussian 5")
                #     plt.title(f"Data vs Fit for file: {os.path.basename(file)}")
                #     plt.xlabel("Frequency")
                #     plt.ylabel("Intensity")
                #     plt.legend()
                #     plt.show(block=False)
                #     plt.pause(1200)
                #     plt.close()
            else:
                fitted = False
                signal = 0.0
            t2=time.time()
            model_selection_time = t2 - t1
            # print(f"Model Selection Time: {model_selection_time:.4f} seconds")
    except Exception as e:
        # In case of error, record error signal.
        print(f"Error processing {file}: {e}")
        signal = 0.0
    end_time = time.time()
    # print(f"Total Processing Time: {end_time - start_time:.4f} seconds, File read time: {csv_read_time:.4f} seconds, Masking time: {masking_time:.4f} seconds, Baseline fit time: {baseline_fit_time:.4f} seconds, One Gaussian fit time: {one_gauss_fit_time:.4f} seconds, Two Gaussian fit time: {two_gauss_fit_time:.4f} seconds, Three Gaussian fit time: {three_gauss_fit_time:.4f} seconds, Four Gaussian fit time: {four_gauss_fit_time:.4f} seconds, Five Gaussian fit time: {five_gauss_fit_time:.4f} seconds, Model selection time: {model_selection_time:.4f} seconds")
    # print(f"Total Processing Time: {end_time - start_time:.4f} seconds, One gaussian: {(one_gauss_fit_time * 100 / (end_time - start_time)):.4f} %, Two gaussian: {(two_gauss_fit_time * 100 / (end_time - start_time)):.4f} %, Three gaussian: {(three_gauss_fit_time * 100 / (end_time - start_time)):.4f} %, Four gaussian: {(four_gauss_fit_time * 100 / (end_time - start_time)):.4f} %, Five gaussian: {(five_gauss_fit_time * 100 / (end_time - start_time)):.4f} %")

    return {'file': file, 'signal': signal, 'folder': folder, 'model': model_used, 'parameters': model_params}

def process_csv_signal_files(elevation_base=os.path.join(BASE_DIR, "Output"), 
                             signal_csv=os.path.join(BASE_DIR, "signal_values.csv"),
                             num_cores=multiprocessing.cpu_count()):
    # Load converted coordinates mapping from CSV
    converted_coord_file = os.path.join(BASE_DIR, "converted_coordinates.csv")
    if os.path.exists(converted_coord_file):
        df_coords = pd.read_csv(converted_coord_file)
        # Create mapping from base filename to (l, b)
        coord_dict = dict(zip(df_coords['file'].apply(os.path.basename), zip(df_coords['l'], df_coords['b'])))
    else:
        coord_dict = {}

    # Load already processed files from signal_csv to avoid duplications.
    processed_files_set = set()
    if os.path.exists(signal_csv):
        try:
            existing_df = pd.read_csv(signal_csv)
            processed_files_set = set(existing_df['file'].tolist())
        except Exception:
            processed_files_set = set()
    else:
        processed_files_set = set()

    # Gather tasks from eligible folders, skipping already processed files.
    tasks = []
    file_counter = 0
    for folder in os.listdir(elevation_base):
        if not folder.endswith("deg"):
            continue
        if not (30 <= int(folder.replace("deg", "")) <= 180):
            continue
        folder_path = os.path.join(elevation_base, folder)
        csv_files = glob.glob(os.path.join(folder_path, "*_spectrum.csv"))
        for file in csv_files:
            if file in processed_files_set:
                continue
            file_counter += 1
            # if file_counter < 350:
            #     continue
            basename = os.path.basename(file)
            l_val, b_val = coord_dict.get(basename, (0.0, 0.0))
            tasks.append((file_counter, file, folder, l_val, b_val))
    total_tasks = len(tasks)
    if total_tasks == 0:
        logging.info("No new CSV files to process for signal values.")
        return
    # Process tasks in parallel.
    manager = multiprocessing.Manager()
    results = []
    with multiprocessing.Pool(processes=num_cores) as pool:
        with tqdm(total=total_tasks, desc="Processing files", unit="file") as pbar:
            for res in pool.imap_unordered(_worker_process_file, tasks):
                results.append(res)
                pbar.update(1)
    if results:
        new_df = pd.DataFrame(results)
        # Append new results to any existing data.
        if os.path.exists(signal_csv):
            try:
                existing_df = pd.read_csv(signal_csv)
            except Exception:
                existing_df = pd.DataFrame()
        else:
            existing_df = pd.DataFrame()
        final_df = pd.concat([existing_df, new_df], ignore_index=True)
        final_df.to_csv(signal_csv, index=False)
        logging.info(f"Stored signal values to {signal_csv}")
    else:
        logging.info("No CSV files processed for signal values.")

def plot_galactic_heatmap(signal_csv=os.path.join(BASE_DIR, "signal_values.csv"), coordinates_file=os.path.join(BASE_DIR, "converted_coordinates.csv")):
    """
    Plots a heatmap of signal intensities on the galactic plane.
    Joins the signal values with galactic coordinates and uses a color map for intensities.
    """

    if not os.path.exists(signal_csv):
        logging.error(f"Signal CSV file {signal_csv} not found. Run signal processing first.")
        return
    if not os.path.exists(coordinates_file):
        logging.error(f"Coordinates file {coordinates_file} not found. Run elevation folder processing first.")
        return

    df_signal = pd.read_csv(signal_csv)
    df_coords = pd.read_csv(coordinates_file)

    # Merge based on filename extracted from file path
    df_signal['filename'] = df_signal['file'].apply(os.path.basename)
    df_coords['filename'] = df_coords['file'].apply(os.path.basename)
    merged = pd.merge(df_signal, df_coords, on='filename', how='inner')
    if merged.empty:
        logging.info("No matching records found between signal values and coordinates.")
        return

    gal_longitudes = ((merged['l'] + 180) % 360) - 180
    gal_latitudes = merged['b']
    signals = merged['signal']

    # with open('galactic_coord_signals.csv', 'w') as f:
    #     f.write("Galactic Longitude, Galactic Latitude, Signal\n")
    #     for i in range(len(gal_longitudes)):
    #         f.write(f"{gal_longitudes[i]}, {gal_latitudes[i]}, {signals[i]}\n")

    # for i in range(len(gal_longitudes)):
    #     print(f"Galactic longitude: {gal_longitudes[i]}, Galactic latitude: {gal_latitudes[i]}, Signal: {signals[i]}")


    plt.figure()
    # Set vmin and vmax from signals
    scatter = plt.scatter(gal_longitudes, gal_latitudes, c=signals, cmap="jet", s=50, alpha=1, vmin=signals.min(), vmax=signals.max())

    plt.colorbar(scatter, label="Signal Intensity")
    plt.xlim(-180, 180)
    plt.ylim(-90, 90)
    plt.title("Galactic Heatmap of Signal Intensities")
    plt.xlabel("Galactic Longitude (deg)")
    plt.ylabel("Galactic Latitude (deg)")
    plt.show()
    
    # Binned heatmap in galactic latitude and longitude (bins of 5°) on an Aitoff projection
    lon_bins = np.arange(-180, 185, 5)  # Bins from -180 to 180 deg
    lat_bins = np.arange(-90, 95, 5)     # Bins from -90 to 90 deg

    bin_sums = np.zeros((len(lat_bins)-1, len(lon_bins)-1))
    bin_counts = np.zeros((len(lat_bins)-1, len(lon_bins)-1))
    for i in range(len(signals)):
        lon = gal_longitudes.iloc[i]
        lat = gal_latitudes.iloc[i]
        # Determine bin indices
        lon_idx = np.digitize(lon, lon_bins) - 1
        lat_idx = np.digitize(lat, lat_bins) - 1
        if 0 <= lon_idx < (len(lon_bins)-1) and 0 <= lat_idx < (len(lat_bins)-1):
            bin_sums[lat_idx, lon_idx] += signals.iloc[i]
            bin_counts[lat_idx, lon_idx] += 1
    with np.errstate(divide='ignore', invalid='ignore'):
        bin_avg = np.where(bin_counts > 0, bin_sums / bin_counts, np.nan)

    # Convert bin edges from degrees to radians for the Aitoff projection.
    lon_bins_rad = np.deg2rad(lon_bins)
    lat_bins_rad = np.deg2rad(lat_bins)
    # Create meshgrid for pcolormesh.
    Lon, Lat = np.meshgrid(lon_bins_rad, lat_bins_rad)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="aitoff")
    cmap_binned = plt.cm.jet.copy()
    cmap_binned.set_bad("gray")
    # Plot the averaged signal using pcolormesh.
    pc = ax.pcolormesh(Lon, Lat, bin_avg, shading='auto', cmap=cmap_binned)
    fig.colorbar(pc, ax=ax, label="Average Signal")
    ax.set_title("Galactic Heatmap of Averaged Signals (Binned 5°) in Aitoff Projection", y=1.08)
    ax.grid(True)
    plt.show()

    # Existing RA/Dec heatmap plot follows...
    coords_icrs = SkyCoord(l=merged['l'].values*u.deg, b=merged['b'].values*u.deg, frame="galactic").icrs
    ra_vals = coords_icrs.ra.deg
    dec_vals = coords_icrs.dec.deg
    signals = merged['signal'].values

    plt.figure()
    scatter = plt.scatter(ra_vals, dec_vals, c=signals, cmap="jet", s=50, alpha=1, vmin=signals.min(), vmax=signals.max())
    plt.colorbar(scatter, label="Signal Intensity")
    plt.xlim(0, 360)
    plt.ylim(-60, 90)
    plt.title("RA/Dec Heatmap of Signal Intensities")
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.show()

    # Binned heatmap in RA and Dec (bins of 5°)

    ra_bins = np.arange(0, 365, 5)
    dec_bins = np.arange(-62.5, 92.5, 5)
    grid = np.full((len(dec_bins)-1, len(ra_bins)-1), np.nan)
    n_grid = np.zeros((len(dec_bins)-1, len(ra_bins)-1))
    for i in range(len(signals)):
        ra_centers = (ra_bins[:-1] + ra_bins[1:]) / 2
        dec_centers = (dec_bins[:-1] + dec_bins[1:]) / 2
        ra_idx = np.abs(ra_centers - ra_vals[i]).argmin()
        dec_idx = np.abs(dec_centers - dec_vals[i]).argmin()
        
        # ra_centers = ra_bins[:-1]
        # dec_centers = dec_bins[:-1]
        # ra_idx = int(np.abs(ra_centers - ra_vals[i]).argmin())
        # dec_idx = int(np.abs(dec_centers - dec_vals[i]).argmin())

        if ra_idx >= 0 and ra_idx < len(ra_bins)-1 and dec_idx >= 0 and dec_idx < len(dec_bins)-1:
            if np.isnan(grid[dec_idx, ra_idx]):
                grid[dec_idx, ra_idx] = signals[i]
            else:
                grid[dec_idx, ra_idx] = (signals[i] + grid[dec_idx, ra_idx] * n_grid[dec_idx, ra_idx]) / (n_grid[dec_idx, ra_idx] + 1)
            n_grid[dec_idx, ra_idx] += 1

    factor = int(20)
    grid_highres = np.repeat(np.repeat(np.nan_to_num(grid, nan=0.0), factor, axis=0), factor, axis=1)
    extent = [ra_bins[0], ra_bins[-1], dec_bins[0], dec_bins[-1]]
    
    plt.figure()
    cmap_icrs = plt.cm.jet.copy()
    cmap_icrs.set_bad("black")
    cmap_icrs.set_under("black")
    plt.imshow(grid_highres, extent=extent, origin="lower", aspect="1", cmap=cmap_icrs, alpha=1, vmin=0.0, vmax=grid_highres.max())
    plt.title("RA/Dec Grid Averaged Signal Heatmap")
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.colorbar(label="Averaged Signal")
    plt.show()

def query_files_by_ra_dec(signal_csv=os.path.join(BASE_DIR, "signal_values.csv"), coordinates_file=os.path.join(BASE_DIR, "converted_coordinates.csv")):
    
    # Load records and merge based on base filename.
    try:
        df_signal = pd.read_csv(signal_csv)
        df_coords = pd.read_csv(coordinates_file)
    except Exception as e:
        print(f"Error loading files: {e}")
        return
    df_signal['filename'] = df_signal['file'].apply(os.path.basename)
    df_coords['filename'] = df_coords['file'].apply(os.path.basename)
    merged = pd.merge(df_signal, df_coords, on='filename', how='inner')
    if merged.empty:
        print("No matching records found.")
        return
        
    # Convert galactic (l, b) to ICRS (RA, Dec)
    coords_icrs = SkyCoord(l=merged['l'].values*u.deg, b=merged['b'].values*u.deg, frame="galactic").icrs
    merged['ra'] = coords_icrs.ra.deg
    merged['dec'] = coords_icrs.dec.deg

    # Define 5° bins.
    ra_bins = np.arange(0, 365, 5)
    dec_bins = np.arange(-5, 90, 5)
    
    try:
        ra_input = float(input("Enter RA (in degrees): ").strip())
        dec_input = float(input("Enter Dec (in degrees): ").strip())
    except ValueError:
        print("Invalid input for RA/Dec.")
        return

    # Find bin indices.
    ra_bin = None
    dec_bin = None
    for r in ra_bins:
        if ra_input >= r and ra_input < r + 5:
            ra_bin = (r, r+5)
            break
    for d in dec_bins:
        if dec_input >= d and dec_input < d + 5:
            dec_bin = (d, d+5)
            break
    if ra_bin is None or dec_bin is None:
        print("Input RA/Dec out of defined bin range.")
        return

    # Filter merged rows inside the bin.
    in_bin = merged[(merged['ra'] >= ra_bin[0]) & (merged['ra'] < ra_bin[1]) &
                    (merged['dec'] >= dec_bin[0]) & (merged['dec'] < dec_bin[1])]
    if in_bin.empty:
        print(f"No CSV files found for RA bin {ra_bin} and Dec bin {dec_bin}.")
    else:
        print(f"CSV files in RA bin {ra_bin} and Dec bin {dec_bin}:")

    # Use appropriate column key for file paths.
    file_col = "file" if "file" in in_bin.columns else "file_x"
    
    # For each unique file, check existence and plot overlaying curves.
    plt.figure()
    found = False
    for f in in_bin[file_col].unique():
        if not os.path.exists(f):
            print(f"File not found: {f}")
            continue
        else:
            print(f"Found file: {os.path.basename(f)}")
        try:
            data = pd.read_csv(f, header=None)
            freq = data.iloc[:, 0].values
            intensity = data.iloc[:, 1].values
            plt.plot(freq, intensity, alpha=0.7, label=os.path.basename(f))
            found = True
        except Exception as e:
            print(f"Error reading file {f}: {e}")
    if found:
        plt.xlabel("Frequency")
        plt.ylabel("Intensity")
        plt.title("Overlay of CSV Files")
        plt.legend()
        plt.show()

# New function to query files by galactic coordinates.
def query_files_by_galactic(signal_csv=os.path.join(BASE_DIR, "signal_values.csv"), coordinates_file=os.path.join(BASE_DIR, "converted_coordinates.csv")):
    # Load records and merge based on base filename.
    try:
        df_signal = pd.read_csv(signal_csv)
        df_coords = pd.read_csv(coordinates_file)
    except Exception as e:
        print(f"Error loading files: {e}")
        return
    df_signal['filename'] = df_signal['file'].apply(os.path.basename)
    df_coords['filename'] = df_coords['file'].apply(os.path.basename)
    merged = pd.merge(df_signal, df_coords, on='filename', how='inner')
    if merged.empty:
        print("No matching records found.")
        return

    try:
        l_input = float(input("Enter Galactic Longitude (in degrees, -180 to 180): ").strip())
        b_input = float(input("Enter Galactic Latitude (in degrees, -90 to 90): ").strip())
    except ValueError:
        print("Invalid input for Galactic Longitude/Latitude.")
        return

    # Define 5° bins for galactic coordinates.
    l_bins = np.arange(-180, 185, 5)  # up to 180 inclusive
    b_bins = np.arange(-60, 95, 5)    # up to 90 inclusive

    l_bin = None
    b_bin = None
    for l in l_bins:
        if l_input >= l and l_input < l + 5:
            l_bin = (l, l+5)
            break
    for b in b_bins:
        if b_input >= b and b_input < b + 5:
            b_bin = (b, b+5)
            break
    if l_bin is None or b_bin is None:
        print("Input Galactic coordinates out of defined bin range.")
        return

    in_bin = merged[(merged['l'] >= l_bin[0]) & (merged['l'] < l_bin[1]) &
                    (merged['b'] >= b_bin[0]) & (merged['b'] < b_bin[1])]
    if in_bin.empty:
        print(f"No CSV files found for Galactic Longitude bin {l_bin} and Latitude bin {b_bin}.")
    else:
        print(f"CSV files in Galactic Longitude bin {l_bin} and Latitude bin {b_bin}:")

    file_col = "file" if "file" in in_bin.columns else "file_x"
    
    plt.figure()
    found = False
    for f in in_bin[file_col].unique():
        if not os.path.exists(f):
            print(f"File not found: {f}")
            continue
        else:
            print(f"Found file: {os.path.basename(f)}")
        try:
            data = pd.read_csv(f, header=None)
            freq = data.iloc[:, 0].values
            intensity = data.iloc[:, 1].values
            plt.plot(freq, intensity, alpha=0.7, label=os.path.basename(f))
            found = True
        except Exception as e:
            print(f"Error reading file {f}: {e}")
    if found:
        plt.xlabel("Frequency")
        plt.ylabel("Intensity")
        plt.title("Overlay of CSV Files (Galactic Query)")
        plt.legend()
        plt.show()

# === Integrated capabilities from plot_calibrated_signals ===
# Use BASE_DIR/Output as calibrated-like input and BASE_DIR for results.
RESULTS_FILE_CAL = os.path.join(BASE_DIR, "fit_results.csv")
OUTPUT_BASE = os.path.join(BASE_DIR, "Output")
CALIBRATED_BASE = os.path.join(BASE_DIR, "Calibrated")

# Flat-baseline Gaussian models (do NOT clash with existing baseline+linear models)
def ps_one_gauss_flat(x, baseline, A, center, sigma):
    return baseline + A * np.exp(-((x - center)**2) / (2 * sigma**2))

def ps_two_gauss_flat(x, baseline, A1, center1, sigma1, A2, center2, sigma2):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)))

def ps_three_gauss_flat(x, baseline, A1, center1, sigma1, A2, center2, sigma2, A3, center3, sigma3):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)) +
            A3 * np.exp(-((x - center3)**2)/(2*sigma3**2)))

def ps_four_gauss_flat(x, baseline, A1, center1, sigma1, A2, center2, sigma2, A3, center3, sigma3, A4, center4, sigma4):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)) +
            A3 * np.exp(-((x - center3)**2)/(2*sigma3**2)) +
            A4 * np.exp(-((x - center4)**2)/(2*sigma4**2)))

def ps_five_gauss_flat(x, baseline, A1, center1, sigma1, A2, center2, sigma2, A3, center3, sigma3, A4, center4, sigma4, A5, center5, sigma5):
    return (baseline +
            A1 * np.exp(-((x - center1)**2)/(2*sigma1**2)) +
            A2 * np.exp(-((x - center2)**2)/(2*sigma2**2)) +
            A3 * np.exp(-((x - center3)**2)/(2*sigma3**2)) +
            A4 * np.exp(-((x - center4)**2)/(2*sigma4**2)) +
            A5 * np.exp(-((x - center5)**2)/(2*sigma5**2)))

# Helper fitting wrapper
def ps_try_fit(model_func, x_data, y_data, p0, bounds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        popt, _ = curve_fit(model_func, x_data, y_data, p0=p0, bounds=bounds)
    rss = np.sum((y_data - model_func(x_data, *popt))**2)
    return rss, popt

# Load converted coordinate mapping: basename -> (l,b)
def ps_load_converted_coordinates():
    coord_file = os.path.join(BASE_DIR, "converted_coordinates.csv")
    mapping = {}
    if os.path.exists(coord_file):
        try:
            df = pd.read_csv(coord_file)
            for _, row in df.iterrows():
                fn = os.path.basename(str(row.get('file', '')))
                if not fn:
                    continue
                l_val = row.get('l', None)
                b_val = row.get('b', None)
                if pd.isnull(l_val) or pd.isnull(b_val):
                    continue
                mapping[fn] = (float(l_val), float(b_val))
        except Exception as e:
            logging.warning(f"Failed to load coordinate mapping: {e}")
    return mapping


def ps_process_calibrated_file(file, gal_b):
    try:
        data = pd.read_csv(file, header=None)
    except Exception as e:
        print(f"Error reading {file}: {e}")
        return 0.0, None

    freqs = data.iloc[:, 0].values
    intensities = data.iloc[:, 1].values

    mask = (freqs >= 1420) & (freqs <= 1421)
    if np.sum(mask) < 5:
        return 0.0, None
    x_data = freqs[mask]
    y_data = intensities[mask]

    baseline = np.median(y_data)
    rss_baseline = np.sum((y_data - baseline) ** 2)

    models = {
        'baseline': (rss_baseline, [baseline], lambda x, b: np.full_like(x, b))
    }

    sigma_min, sigma_max = 0.005, 0.1
    # how many Gaussians to try?
    model_keys = ['one'] if (gal_b is not None and abs(gal_b) > 20) else ['one', 'two', 'three']

    # --- one Gaussian ---
    try:
        p0 = [baseline, max(y_data) - baseline, float(np.mean(x_data)), 0.05]
        bounds = ([-np.inf, 0, 1420.15, sigma_min], [np.inf, np.inf, 1421, sigma_max])
        rss, popt = ps_try_fit(ps_one_gauss_flat, x_data, y_data, p0, bounds)
        models['one'] = (rss, popt, ps_one_gauss_flat)
    except Exception:
        pass

    # --- two Gaussians ---
    if 'two' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/2, 1420.3, 0.05,
                  (max(y_data)-baseline)/2, 1420.7, 0.05]
            bounds = ([-np.inf, 0, 1420.15, sigma_min, 0, 1420.15, sigma_min],
                      [np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
            rss, popt = ps_try_fit(ps_two_gauss_flat, x_data, y_data, p0, bounds)
            models['two'] = (rss, popt, ps_two_gauss_flat)
        except Exception:
            pass

    # --- three Gaussians ---
    if 'three' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/3, 1420.25, 0.05,
                  (max(y_data)-baseline)/3, 1420.50, 0.05,
                  (max(y_data)-baseline)/3, 1420.75, 0.05]
            bounds = ([-np.inf, 0, 1420.15, sigma_min, 0, 1420.15, sigma_min, 0, 1420.15, sigma_min],
                      [np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
            rss, popt = ps_try_fit(ps_three_gauss_flat, x_data, y_data, p0, bounds)
            models['three'] = (rss, popt, ps_three_gauss_flat)
        except Exception:
            pass

    # --- four Gaussians ---
    if 'four' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/4, 1420.2, 0.05,
                  (max(y_data)-baseline)/4, 1420.4, 0.05,
                  (max(y_data)-baseline)/4, 1420.6, 0.05,
                  (max(y_data)-baseline)/4, 1420.8, 0.05]
            bounds = ([-np.inf, 0, 1420.15, sigma_min, 0, 1420.15, sigma_min,
                       0, 1420.15, sigma_min, 0, 1420.15, sigma_min],
                      [np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max,
                       np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
            rss, popt = ps_try_fit(ps_four_gauss_flat, x_data, y_data, p0, bounds)
            models['four'] = (rss, popt, ps_four_gauss_flat)
        except Exception:
            pass

    # --- five Gaussians ---
    if 'five' in model_keys:
        try:
            p0 = [baseline,
                  (max(y_data)-baseline)/5, 1420.2, 0.05,
                  (max(y_data)-baseline)/5, 1420.35, 0.05,
                  (max(y_data)-baseline)/5, 1420.5, 0.05,
                  (max(y_data)-baseline)/5, 1420.65, 0.05,
                  (max(y_data)-baseline)/5, 1420.8, 0.05]
            bounds = ([-np.inf, 0, 1420.15, sigma_min, 0, 1420.15, sigma_min,
                       0, 1420.15, sigma_min, 0, 1420.15, sigma_min,
                       0, 1420.15, sigma_min],
                      [np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max,
                       np.inf, 1421, sigma_max, np.inf, 1421, sigma_max,
                       np.inf, 1421, sigma_max])
            rss, popt = ps_try_fit(ps_five_gauss_flat, x_data, y_data, p0, bounds)
            models['five'] = (rss, popt, ps_five_gauss_flat)
        except Exception:
            pass

    # --- choose best model ---
    if models:
        best_key = min(models, key=lambda k: models[k][0])
        best_rss, best_popt, best_model = models[best_key]
        improvement = (rss_baseline - best_rss) / rss_baseline if rss_baseline > 0 else 0

        if best_key == 'baseline':
            signal = 0.0
        else:
            # extract amplitudes + means (models use ordering: baseline, A1, mu1, sigma1, A2, mu2, sigma2, ...)
            amps, mus = [], []
            # ensure best_popt is iterable (np.array or list)
            for i in range(1, len(best_popt), 3):
                try:
                    amps.append(float(best_popt[i]))
                    mus.append(float(best_popt[i+1]))
                except Exception:
                    continue
            if not amps:
                return 0.0, (best_key, best_popt)

            # pick strongest Gaussian
            j = int(np.argmax(amps))
            mu_peak = mus[j]

            # evaluate full model at that mean and subtract flat baseline
            baseline_val = float(best_popt[0]) if len(best_popt) > 0 else 0.0
            model_val = float(best_model(np.array([mu_peak]), *best_popt)[0])
            signal = model_val - baseline_val

            # thresholding
            amp_threshold = 1.0
            if not (improvement > 0.05 and signal > amp_threshold):
                signal = 0.0

        return float(signal), (best_key, best_popt)

    return 0.0, None



# # Fit a single file (1420–1421 MHz) and return peak amplitude and fit details.
# def ps_process_calibrated_file(file, gal_b):
#     try:
#         data = pd.read_csv(file, header=None)
#     except Exception as e:
#         print(f"Error reading {file}: {e}")
#         return 0.0, None

#     freqs = data.iloc[:, 0].values
#     intensities = data.iloc[:, 1].values

#     mask = (freqs >= 1420) & (freqs <= 1421)
#     if np.sum(mask) < 5:
#         return 0.0, None
#     x_data = freqs[mask]
#     y_data = intensities[mask]

#     baseline = np.median(y_data)
#     rss_baseline = np.sum((y_data - baseline)**2)

#     models = { 'baseline': (rss_baseline, [baseline], lambda x, b: np.full_like(x, b)) }

#     sigma_min, sigma_max = 0.005, 0.1
#     model_keys = ['one'] if (gal_b is not None and abs(gal_b) > 20) else ['one', 'two', 'three']

#     try:
#         p0 = [baseline, max(y_data) - baseline, float(np.mean(x_data)), 0.05]
#         bounds = ([-np.inf, 0, 1420.2, sigma_min], [np.inf, np.inf, 1421, sigma_max])
#         rss, popt = ps_try_fit(ps_one_gauss_flat, x_data, y_data, p0, bounds)
#         models['one'] = (rss, popt, one_gauss)
#     except Exception:
#         pass

#     if 'two' in model_keys:
#         try:
#             p0 = [baseline,
#                   (max(y_data)-baseline)/2, 1420.3, 0.05,
#                   (max(y_data)-baseline)/2, 1420.7, 0.05]
#             bounds = ([-np.inf, 0, 1420, sigma_min, 0, 1420, sigma_min],
#                       [np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
#             rss, popt = ps_try_fit(ps_two_gauss_flat, x_data, y_data, p0, bounds)
#             models['two'] = (rss, popt, two_gauss)
#         except Exception:
#             pass

#     if 'three' in model_keys:
#         try:
#             p0 = [baseline,
#                   (max(y_data)-baseline)/3, 1420.25, 0.05,
#                   (max(y_data)-baseline)/3, 1420.50, 0.05,
#                   (max(y_data)-baseline)/3, 1420.75, 0.05]
#             bounds = ([-np.inf, 0, 1420, sigma_min, 0, 1420, sigma_min, 0, 1420, sigma_min],
#                       [np.inf, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max, np.inf, 1421, sigma_max])
#             rss, popt = ps_try_fit(ps_three_gauss_flat, x_data, y_data, p0, bounds)
#             models['three'] = (rss, popt, three_gauss)
#         except Exception:
#             pass

    # # Choose best model
    # if models:
    #     best_key = min(models, key=lambda k: models[k][0])
    #     best_rss, best_popt, best_model = models[best_key]
    #     improvement = (rss_baseline - best_rss) / rss_baseline if rss_baseline > 0 else 0
    #     if best_key == 'baseline':
    #         amplitude = 0.0
    #     elif best_key == 'one':
    #         amplitude = best_popt[1]
    #     elif best_key == 'two':
    #         amplitude = max(best_popt[1], best_popt[4])
    #     elif best_key == 'three':
    #         amplitude = max(best_popt[1], best_popt[4], best_popt[7])
    #     else:
    #         amplitude = 0.0
    #     amp_threshold = 1.0
    #     signal = float(amplitude) if (improvement > 0.05 and amplitude > amp_threshold) else 0.0
    #     return signal, (best_key, best_popt)
    # return 0.0, None

# Fit all spectra in Calibrated/*deg and save l,b,signal to RESULTS_FILE_CAL
def ps_run_fit_mode():
    coord_map = ps_load_converted_coordinates()  # basename -> (l,b)
    l_vals, b_vals, sig_vals = [], [], []
    tasks = []
    for folder in os.listdir(CALIBRATED_BASE):
        if not folder.endswith("deg"):
            continue
        folder_path = os.path.join(CALIBRATED_BASE, folder)
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        for file in csv_files:
            basename = os.path.basename(file)
            coord = (float(basename.split("_")[1]), float(basename.split("_")[2]))
            tasks.append((file, coord))

    with concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
        future_to_task = {executor.submit(ps_process_calibrated_file, file, coord[1]): (file, coord) for file, coord in tasks}
        for future in tqdm(concurrent.futures.as_completed(future_to_task), total=len(future_to_task), desc="Processing files"):
            file, coord = future_to_task[future]
            try:
                signal, details = future.result()
            except Exception as e:
                print(f"File: {os.path.basename(file)} generated an exception: {e}")
                continue
            if coord[0] is not None:
                l_vals.append(coord[0])
                b_vals.append(coord[1])
                sig_vals.append(signal)

    df = pd.DataFrame({"l": l_vals, "b": b_vals, "signal": sig_vals})
    df.to_csv(RESULTS_FILE_CAL, index=False)
    print(f"Fit results saved to {RESULTS_FILE_CAL}")

# Scatter of l vs b colored by signal
def ps_run_plot_mode():
    print("Stage 1/2: Loading fit results...")
    if not os.path.exists(RESULTS_FILE_CAL):
        print(f"Results file {RESULTS_FILE_CAL} does not exist. Run option 11 first.")
        return
    df = pd.read_csv(RESULTS_FILE_CAL)
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["signal"])
    print(f"Loaded {len(df)} rows.")

    print("Stage 2/2: Plotting scatter...")
    plt.figure()
    sc = plt.scatter(df["l"], df["b"], c=df["signal"], cmap="jet", s=50)
    plt.xlabel("Galactic Longitude")
    plt.ylabel("Galactic Latitude")
    plt.title("Signal Scatter Plot in Galactic Coordinates")
    plt.colorbar(sc, label="Signal")
    plt.show()

def ps_run_query_plot_mode():
    if not os.path.exists(RESULTS_FILE_CAL):
        print(f"Results file {RESULTS_FILE_CAL} does not exist. Run option 12 first.")
        return
    df = pd.read_csv(RESULTS_FILE_CAL)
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

    # ra_bin_lower = (int(ra_input) // 10) * 10
    # ra_bin_upper = ra_bin_lower + 10
    # dec_bin_lower = (int(dec_input) // 10) * 10
    # dec_bin_upper = dec_bin_lower + 10


    df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
                   (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
    if df_subset.empty:
        print(f"No records found in RA {ra_bin_lower}–{ra_bin_upper} and Dec {dec_bin_lower}–{dec_bin_upper}.")
        return

    # Match calibrated spectra files and overlay plot (same as galactic mode)
    print("Matching files in Calibrated directory...")
    BASE_DIR = CALIBRATED_BASE
    matching_files = []
    coords_set = set(zip(df_subset["l"].round(2), df_subset["b"].round(2)))

    for folder in os.listdir(BASE_DIR):
        if not folder.endswith("deg"):
            continue
        folder_path = os.path.join(BASE_DIR, folder)
        for file in glob.glob(os.path.join(folder_path, "*.csv")):
            basename = os.path.basename(file)
            try:
                file_l = float(basename.split("_")[1])
                file_b = float(basename.split("_")[2])
            except Exception as e:
                print(f"Error parsing filename {basename}: {e}")
                continue
            if (round(file_l, 2), round(file_b, 2)) in coords_set:
                matching_files.append(file)
                print(f"Found matching file: {file} for l={file_l}, b={file_b}")

    if not matching_files:
        print("No matching files found in the Calibrated directory.")
        return

    print(f"Plotting {len(matching_files)} spectra and scatterplot...")
    plt.figure()
    for file in matching_files:
        try:
            data = pd.read_csv(file, header=None)
            freqs = data.iloc[:, 0].values
            intensities = data.iloc[:, 1].values
            mask = (freqs >= 1420) & (freqs <= 1421)
            if np.sum(mask) < 5:
                continue
            x_data = freqs[mask]
            y_data = intensities[mask]
            plt.plot(x_data, y_data, label=os.path.basename(file))
        except Exception as e:
            print(f"Error reading {file}: {e}")
    plt.xlabel("Frequency")
    plt.ylabel("Intensity")
    plt.title("Overlay of Calibrated Signals")
    plt.legend(fontsize="small", loc="upper right")
    plt.show()

    # Scatter plot
    plt.figure()
    sc = plt.scatter(df_subset["ra"], df_subset["dec"], c=df_subset["signal"], cmap="jet", s=50)
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.title(f"Calibrated Signals in RA {ra_bin_lower}-{ra_bin_upper}, Dec {dec_bin_lower}-{dec_bin_upper}")
    plt.colorbar(sc, label="Signal")
    plt.show()

    print("Done.")

def ps_run_query_galactic_mode():
    print("Stage 1/4: Loading fit results...")
    if not os.path.exists(RESULTS_FILE_CAL):
        print(f"Results file {RESULTS_FILE_CAL} does not exist. Run option 11 first.")
        return
    df = pd.read_csv(RESULTS_FILE_CAL)
    if df.empty:
        print("No data to query.")
        return
    df["l"] = pd.to_numeric(df["l"], errors="coerce")
    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["l", "b", "signal"])

    print("Stage 2/4: Converting coordinates and binning...")
    coords = SkyCoord(l=df["l"].values*u.deg, b=df["b"].values*u.deg, frame="galactic").icrs
    df["ra"], df["dec"] = coords.ra.deg, coords.dec.deg

    try:
        l_input = float(input("Enter Galactic Longitude (in degrees, -180 to 180): ").strip())
        b_input = float(input("Enter Galactic Latitude (in degrees, -90 to 90): ").strip())
    except ValueError:
        print("Invalid input for Galactic Longitude/Latitude.")
        return

    # Convert input l,b to RA/Dec
    input_coord = SkyCoord(l=l_input*u.deg, b=b_input*u.deg, frame="galactic").icrs
    ra_input, dec_input = input_coord.ra.deg, input_coord.dec.deg
    print(f"Converted to RA: {ra_input:.2f} deg, Dec: {dec_input:.2f} deg.")

    # 5° RA/Dec bins
    ra_bin_lower = (int(ra_input) // 5) * 5
    ra_bin_upper = ra_bin_lower + 5
    dec_bin_lower = (int(dec_input) // 5) * 5
    dec_bin_upper = dec_bin_lower + 5

    df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
                   (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
    if df_subset.empty:
        print(f"No records found in RA {ra_bin_lower}–{ra_bin_upper} and Dec {dec_bin_lower}–{dec_bin_upper}.")
        return

    print(f"Stage 3/4: Matching files in Calibrated directory...")
    BASE_DIR = CALIBRATED_BASE
    matching_files = []
    coords_set = set(zip(df_subset["l"].round(2), df_subset["b"].round(2)))

    for folder in os.listdir(BASE_DIR):
        if not folder.endswith("deg"):
            continue
        folder_path = os.path.join(BASE_DIR, folder)
        for file in glob.glob(os.path.join(folder_path, "*.csv")):
            basename = os.path.basename(file)
            try:
                file_l = float(basename.split("_")[1])
                file_b = float(basename.split("_")[2])
            except Exception as e:
                print(f"Error parsing filename {basename}: {e}")
                continue
            if (round(file_l, 2), round(file_b, 2)) in coords_set:
                matching_files.append(file)
                print(f"Found matching file: {file} for l={file_l}, b={file_b}")

    if not matching_files:
        print("No matching files found in the Calibrated directory.")
        return

    print(f"Stage 4/4: Plotting {len(matching_files)} spectra and scatterplot...")
    plt.figure()
    for file in matching_files:
        try:
            data = pd.read_csv(file, header=None)
            freqs = data.iloc[:, 0].values
            intensities = data.iloc[:, 1].values
            mask = (freqs >= 1420) & (freqs <= 1421)
            if np.sum(mask) < 5:
                continue
            x_data = freqs[mask]
            y_data = intensities[mask]
            plt.plot(x_data, y_data, label=os.path.basename(file))
        except Exception as e:
            print(f"Error reading {file}: {e}")
    plt.xlabel("Frequency")
    plt.ylabel("Intensity")
    plt.title("Overlay of Calibrated Signals")
    plt.legend(fontsize="small", loc="upper right")
    plt.show()

    # Scatter plot
    plt.figure()
    sc = plt.scatter(df_subset["ra"], df_subset["dec"], c=df_subset["signal"], cmap="jet", s=50)
    plt.xlabel("RA (deg)")
    plt.ylabel("Dec (deg)")
    plt.title(f"Calibrated Signals in RA {ra_bin_lower}-{ra_bin_upper}, Dec {dec_bin_lower}-{dec_bin_upper}")
    plt.colorbar(sc, label="Signal")
    plt.show()

    print("Done.")

def ps_run_grid_plot_mode():
    cmap = cm.get_cmap("jet")
    cmap90 = mcolors.ListedColormap(cmap(np.linspace(0, 0.9, 256)))
    print("Stage 1/8: Loading fit results...")
    if not os.path.exists(RESULTS_FILE_CAL):
        print(f"Results file {RESULTS_FILE_CAL} does not exist. Run option 12 first.")
        return

    df = pd.read_csv(RESULTS_FILE_CAL)
    print(f"Loaded {len(df)} rows.")

    df["l"] = pd.to_numeric(df["l"], errors="coerce")
    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["l", "b", "signal"])

    print("Stage 2/8: Converting Galactic l,b to RA/Dec...")
    coords = SkyCoord(l=df["l"].values * u.deg, b=df["b"].values * u.deg, frame="galactic").icrs
    df["ra"], df["dec"] = coords.ra.deg, coords.dec.deg

    # Load declination vs ratio calibration data
    print("Stage 2.5/8: Loading declination calibration ratios...")
    dec_ratio_file = os.path.join(BASE_DIR, "recalibration_results", "dec_vs_ratio.csv")
    if os.path.exists(dec_ratio_file):
        df_ratio = pd.read_csv(dec_ratio_file)
        # Create a mapping from dec_bin_center to mean_ratio
        dec_ratio_map = dict(zip(df_ratio["dec_bin_center"], df_ratio["mean_ratio"]))
        # print(f"Loaded {len(dec_ratio_map)} declination ratio entries.")
        # print(f"Declination ratios: {list(dec_ratio_map.items())}")
        
        # Apply ratio correction to each signal based on its declination
        def apply_dec_ratio(row):
            dec_val = row["dec"]
            # Find the nearest dec bin center (5 degree bins)
            dec_bin_center = math.floor(dec_val / 5.0) * 5.0 + 2.5
            # if abs(dec_val) < 15 and abs(dec_val) > 5:
            #     print(f"For Dec: {dec_val}, using bin center: {dec_bin_center}")
            ratio = dec_ratio_map.get(dec_bin_center, 1.0)  # default to 1.0 if not found
            if pd.notna(ratio):
                # print(f"Dec: {dec_val}, Bin: {dec_bin_center}, Ratio: {ratio}, Original Signal: {row['signal']}, Corrected Signal: {row['signal'] * ratio}")
                return row["signal"] * ratio
            else:
                return row["signal"]
        
        df["signal"] = df.apply(apply_dec_ratio, axis=1)
        print("Applied declination-dependent ratio corrections to signals.")
    else:
        print(f"Warning: Declination ratio file not found at {dec_ratio_file}. Skipping ratio correction.")
        print("Signals will not be scaled.")

    print("Stage 3/8: Computing RA/Dec binned average heatmap...")
    # ra_bins = np.arange(0, 365, 5)
    # dec_bins = np.arange(-62.5, 92.5, 5)
    eps = 0.28
    ra_bins = np.arange(0, 365, 5)
    dec_bins = np.arange(-60-eps, 95-eps, 5)

    hist_sum, _, _ = np.histogram2d(df["dec"], df["ra"], bins=[dec_bins, ra_bins], weights=df["signal"])
    hist_count, _, _ = np.histogram2d(df["dec"], df["ra"], bins=[dec_bins, ra_bins])

    with np.errstate(divide="ignore", invalid="ignore"):
        average_signal = np.where(hist_count > 0, hist_sum / hist_count, np.nan)

    min_val = np.nanmin(average_signal)
    average_signal_filled = np.where(np.isnan(average_signal), min_val, average_signal)
    valid_vals = average_signal_filled[average_signal_filled > 0]

    print("Stage 4/8: Rendering and saving RA/Dec heatmap...")
    # vmax = (np.mean(valid_vals) + 2.5 * np.std(valid_vals)) if valid_vals.size > 0 else None
    vmax = 0.85*np.nanmax(average_signal_filled) if valid_vals.size > 0 else None

    plt.figure(figsize=(12, 6))
    extent = [ra_bins[0], ra_bins[-1], dec_bins[0], dec_bins[-1]]
    im = plt.imshow(
        average_signal_filled,
        extent=extent,
        origin="lower",
        aspect="1",
        cmap=cmap90,
        vmax=vmax,
    )
    plt.xlabel(r"Right Ascension ($^\circ$)", fontsize=25)
    plt.ylabel(r"Declination ($^\circ$)", fontsize=25)
    # plt.title("Heatmap of HI line Signal", fontsize=18)
    # plt.colorbar(im, label="Signal (K)", fraction=0.025, pad=0.04)
    cbar = plt.colorbar(im, orientation="horizontal", pad=0.2, label="Signal (K)", fraction=0.05)
    cbar.ax.tick_params(labelsize=20)
    cbar.set_label("Signal (K)", fontsize=25)

    yticks = np.arange(-60, 91, 30)
    xticks = np.arange(0, 361, 60)
    ax = plt.gca()
    # add minor yticks every 5 degrees
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.tick_params(axis='y', which='minor', length=2, width=0.5)
    # set major/minor tick label sizes
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.tick_params(axis='both', which='minor', labelsize=20)

    plt.yticks(yticks, fontsize=20)
    plt.xticks(xticks, fontsize=20)
    out_grid_path = os.path.join(BASE_DIR, "Galactic_Grid_Plot.png")
    plt.savefig(out_grid_path, dpi=300, bbox_inches="tight")
    # plt.show()
    print(f"Saved RA/Dec heatmap: {out_grid_path}")

    # Prepare data for CSV export
    ra_centers = (ra_bins[:-1] + ra_bins[1:]) / 2
    dec_centers = (dec_bins[:-1] + dec_bins[1:]) / 2
    csv_data = []
    for i in range(len(dec_centers)):
        for j in range(len(ra_centers)):
            signal_val = average_signal_filled[i, j]
            csv_data.append({
                'ra_bin_center': ra_centers[j],
                'dec_bin_center': dec_centers[i],
                'signal': signal_val
            })
    csv_df = pd.DataFrame(csv_data)
    csv_output_path = os.path.join(BASE_DIR, "ra_dec_binned_signal.csv")
    # csv_df.to_csv(csv_output_path, index=False)
    # print(f"Saved RA/Dec binned signal to {csv_output_path}")

    print("Stage 5/8: Preparing Galactic Aitoff grid and interpolating...")
    l_vals_raw = df["l"].values
    l_vals = np.where(l_vals_raw > 180, l_vals_raw - 360, l_vals_raw)
    b_vals = df["b"].values
    sig_vals = df["signal"].values

    l_grid = np.linspace(-180, 180, 361)
    b_grid = np.linspace(-90, 90, 181)
    grid_sig = griddata(
        np.vstack((l_vals, b_vals)).T,
        sig_vals,
        (l_grid[None, :], b_grid[:, None]),
        method="linear",
        fill_value=0.0,
    )

    l_rad = np.radians(l_grid)
    l_rad = np.where(l_rad > np.pi, l_rad - 2 * np.pi, l_rad)
    b_rad = np.radians(b_grid)
    Lon, Lat = np.meshgrid(l_rad, b_rad)

    print("Stage 6/8: Rendering Galactic Aitoff heatmap...")
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_subplot(111, projection="aitoff")
    valid_vals = grid_sig[grid_sig > 0]
    # vmax = (np.mean(valid_vals) + 2.5 * np.std(valid_vals)) if valid_vals.size > 0 else None
    mesh = ax.pcolormesh(Lon, Lat, grid_sig, cmap=cmap90, shading="auto", vmax=vmax)
    ax.set_title("Heatmap of HI line Signal", fontsize=13)
    plt.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05, label="Signal (K)", fraction=0.05)
    plt.grid(True)

    print("Stage 7/8: Overlaying Dec = -60° contour mask...")
    ra_dec60 = np.linspace(0, 360, 720)
    dec_dec60 = np.full_like(ra_dec60, -60.0)
    sky_icrs = SkyCoord(ra=ra_dec60 * u.deg, dec=dec_dec60 * u.deg, frame="icrs")
    sky_gal = sky_icrs.galactic

    l_contour = sky_gal.l.wrap_at(180 * u.deg).radian
    b_contour = sky_gal.b.radian
    mask = np.isfinite(l_contour) & np.isfinite(b_contour)
    l_contour = l_contour[mask]
    b_contour = b_contour[mask]

    poly_l = np.concatenate([l_contour, l_contour[::-1]])
    poly_b = np.concatenate([b_contour, np.full_like(b_contour, -np.pi / 2)])
    polygon_points = np.column_stack([poly_l, poly_b])
    poly = Polygon(polygon_points, closed=True, facecolor="black", edgecolor="none", zorder=10)
    ax.add_patch(poly)
    ax.plot(l_contour, b_contour, color="black", linewidth=1.5, zorder=11)

    out_aitoff_path = os.path.join(BASE_DIR, "Galactic_Heatmap_Aitoff_interpolated.png")
    # plt.show()
    plt.savefig(out_aitoff_path, dpi=300, bbox_inches="tight")
    print(f"Saved Galactic Aitoff heatmap: {out_aitoff_path}")



    # --- Aitoff plot using RA/Dec 2D bin averages drawn as polygons converted to Galactic (l,b) ---
    ra_edges = ra_bins
    dec_edges = dec_bins
    avg = average_signal  # keep NaNs -> skip drawing

    cmap_poly = cmap90
    vmin = np.nanmin(avg)
    # vmax = np.nanmax(avg)
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig_poly = plt.figure(figsize=(20, 10))
    ax_poly = fig_poly.add_subplot(111, projection="aitoff")

    # Set longitude (l) ticks every 60 degrees
    l_ticks_deg = np.arange(-90, 181, 90)
    l_ticks_rad = np.deg2rad(l_ticks_deg)        # convert to radians
    ax_poly.set_xticks(l_ticks_rad)              # set tick positions

    # Set latitude (b) ticks every 30 degrees
    b_ticks_deg = np.arange(-90, 91, 30)
    b_ticks_rad = np.deg2rad(b_ticks_deg)        # convert to radians
    ax_poly.set_yticks(b_ticks_rad)              # set tick positions

    # Optional: show tick labels in degrees instead of radians
    ax_poly.set_xticklabels([f"{int(l)}°" for l in l_ticks_deg])
    ax_poly.set_yticklabels([f"{int(b)}°" for b in b_ticks_deg])
    ax_poly.tick_params(axis='x', which='major', labelsize=25)
    ax_poly.tick_params(axis='y', which='major', labelsize=30)
    ax_poly.tick_params(axis='both', which='minor', labelsize=30)

    background_color = cmap_poly(norm(vmin))
    ax_poly.set_facecolor(background_color)

    EPS = 1e-60  # keep away from poles

    def sample_rectangle_perimeter(ra0, ra1, dec0, dec1, npts):
        """
        Return ra_loop, dec_loop sampling the rectangle perimeter with ~npts points
        distributed along the four edges (closed, including the four corner vertices).
        npts should be >= 4; for best results use a multiple of 4 (e.g. 16).
        """
        if npts < 4:
            npts = 4
        # Split points into 4 segments as evenly as possible
        base = npts // 4
        remainder = npts % 4
        seg_counts = [base + (1 if i < remainder else 0) for i in range(4)]
        # Ensure at least one point per edge
        seg_counts = [max(1, c) for c in seg_counts]

        # Bottom edge (ra0 -> ra1) include both endpoints
        seg0_ra = np.linspace(ra0, ra1, seg_counts[0], endpoint=True)
        seg0_dec = np.full_like(seg0_ra, dec0)

        # Right edge (dec0 -> dec1) include both endpoints
        seg1_dec = np.linspace(dec0, dec1, seg_counts[1], endpoint=True)
        seg1_ra = np.full_like(seg1_dec, ra1)

        # Top edge (ra1 -> ra0) include both endpoints
        seg2_ra = np.linspace(ra1, ra0, seg_counts[2], endpoint=True)
        seg2_dec = np.full_like(seg2_ra, dec1)

        # Left edge (dec1 -> dec0) include both endpoints
        seg3_dec = np.linspace(dec1, dec0, seg_counts[3], endpoint=True)
        seg3_ra = np.full_like(seg3_dec, ra0)

        ra_loop = np.concatenate([seg0_ra, seg1_ra, seg2_ra, seg3_ra])
        dec_loop = np.concatenate([seg0_dec, seg1_dec, seg2_dec, seg3_dec])

        # Remove consecutive duplicate points (keeps corners exactly once)
        if ra_loop.size > 1:
            ra_new = [ra_loop[0]]
            dec_new = [dec_loop[0]]
            for k in range(1, len(ra_loop)):
                if not (np.isclose(ra_loop[k], ra_new[-1]) and np.isclose(dec_loop[k], dec_new[-1])):
                    ra_new.append(ra_loop[k])
                    dec_new.append(dec_loop[k])
            ra_loop = np.array(ra_new)
            dec_loop = np.array(dec_new)

        return ra_loop, dec_loop

    def draw_cell(ax, ra0, ra1, dec0, dec1, color):
        # Decide if this cell maps near the galactic poles.
        # Use the center of the RA/Dec rectangle to decide.
        ra_c = 0.5 * (ra0 + ra1)
        dec_c = 0.5 * (dec0 + dec1)
        sc_center = SkyCoord(ra=ra_c * u.deg, dec=dec_c * u.deg, frame="icrs").galactic
        use_fine_polygon = abs(sc_center.b.deg) > 75.0

        if use_fine_polygon:
            # For problematic pole regions, build a denser closed polygon (40 points by default).
            ra_loop, dec_loop = sample_rectangle_perimeter(ra0, ra1, dec0, dec1, npts=40)
        else:
            # Default densification (keeps behavior similar to original)
            NEDGE = 6   # densification points along each edge (will include corners)
            ra_loop, dec_loop = sample_rectangle_perimeter(ra0, ra1, dec0, dec1, npts=NEDGE * 4)

        # transform to Galactic
        sc = SkyCoord(ra=ra_loop * u.deg, dec=dec_loop * u.deg, frame="icrs").galactic
        l = sc.l.wrap_at(180 * u.deg).radian
        b = sc.b.radian

        # keep away from singularities at the poles
        b = np.clip(b, -np.pi/2 + EPS, np.pi/2 - EPS)

        # detect seam crossing; if so, draw BOTH wrapped copies
        if np.nanmax(l) - np.nanmin(l) > np.pi:
            L_right = np.where(l < 0, l + 2*np.pi, l)  # right edge copy
            L_left  = np.where(l > 0, l - 2*np.pi, l)  # left edge copy
            for L in (L_right, L_left):
                verts = np.column_stack([L, b])
                ax.add_patch(Polygon(verts, closed=True,
                                     facecolor=color, edgecolor="none",
                                     alpha=0.95, antialiased=False, zorder=0))
        else:
            verts = np.column_stack([l, b])
            ax.add_patch(Polygon(verts, closed=True,
                                 facecolor=color, edgecolor="none",
                                 alpha=0.95, antialiased=False, zorder=0))

    n_dec, n_ra = avg.shape
    for i in range(n_dec):
        dec0, dec1 = dec_edges[i], dec_edges[i + 1]
        for j in range(n_ra):
            val = avg[i, j]
            if np.isnan(val):
                val = 0.0  # treat missing as zero signal
            ra0, ra1 = ra_edges[j], ra_edges[j + 1]
            draw_cell(ax_poly, ra0, ra1, dec0, dec1, cmap_poly(norm(val)))

    # colorbar
    sm = ScalarMappable(norm=norm, cmap=cmap_poly); sm.set_array([])
    cbar = fig_poly.colorbar(sm, ax=ax_poly, orientation="horizontal", pad=0.1, fraction=0.05)
    cbar.set_label("Signal (K)", fontsize=36)
    cbar.ax.tick_params(labelsize=30)

    # Overlay the Dec = -60° contour (converted to Galactic l,b) as a filled mask and a contour line
    ra_dec60 = np.linspace(0, 360, 720)
    dec_dec60 = np.full_like(ra_dec60, 29.865336 - 90)
    sky_icrs = SkyCoord(ra=ra_dec60 * u.deg, dec=dec_dec60 * u.deg, frame="icrs")
    sky_gal = sky_icrs.galactic

    l_contour = sky_gal.l.wrap_at(180 * u.deg).radian
    b_contour = sky_gal.b.radian
    mask = np.isfinite(l_contour) & np.isfinite(b_contour)
    l_contour = l_contour[mask]
    b_contour = b_contour[mask]

    # Build a closed polygon that fills from the contour down to the south pole (-pi/2)
    poly_l = np.concatenate([l_contour, l_contour[::-1]])
    poly_b = np.concatenate([b_contour, np.full_like(b_contour, -np.pi / 2)])
    polygon_points = np.column_stack([poly_l, poly_b])
    # dark grey fill, placed below grid and labels (low zorder)
    poly_patch = Polygon(polygon_points, closed=True, facecolor="#444444", edgecolor="none", zorder=0)
    ax_poly.add_patch(poly_patch)
    # contour line slightly above polygon but keep it below the grid (use intermediate zorder)
    ax_poly.plot(l_contour, b_contour, color="black", linewidth=0.15, zorder=2)
    # Add "below horizon" text label above the polygon
    # Calculate the centroid of the polygon for label placement
    poly_l_center = np.mean(poly_l)
    poly_b_center = np.mean(b_contour)
    ax_poly.text(poly_l_center, poly_b_center, "Below\nHorizon", 
                 color='white', fontsize=30, ha='center', va='center',
                 transform=ax_poly.transData, zorder=15)
    # draw grid after the polygon so grid overlays it; ensure grid zorder > polygon
    ax_poly.grid(True, zorder=5)

    # ensure tick/longitude labels are drawn above the polygon
    for lbl in (ax_poly.get_xticklabels() + ax_poly.get_yticklabels()):
        lbl.set_zorder(10)

    # ax_poly.set_title("Heatmap of HI line Signal", fontsize=22)
    out_poly_path = os.path.join(BASE_DIR, "Galactic_Heatmap_Aitoff_Binned.png")
    plt.savefig(out_poly_path, dpi=300, bbox_inches="tight")
    plt.close(fig_poly)
    print(f"Saved polygon Aitoff heatmap: {out_poly_path}")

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

def baseline_three_gauss(v, m, c, A1, c1, s1, A2, c2, s2, A3, c3, s3):
    return (
        m * v + c +
        A1 * np.exp(-((v - c1) ** 2) / (2 * s1 ** 2)) +
        A2 * np.exp(-((v - c2) ** 2) / (2 * s2 ** 2)) +
        A3 * np.exp(-((v - c3) ** 2) / (2 * s3 ** 2))
    )


def ps_run_glat0_mode():
    base_dir = "Calibrated"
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
    base_dir = "Calibrated"

    # --- Add: Prepare to collect Gaussian fit results for all GL bins ---
    glat0_results = []

    for gl in tqdm(range(-180, 365, 5)):
        # Use the midpoint of the GL bin for conversion.
        center_gl = gl + 2.5
        # center_coord = SkyCoord(l=center_gl*u.deg, b=0*u.deg, frame="galactic").icrs
        # ra_input = center_coord.ra.deg
        # dec_input = center_coord.dec.deg
        # ra_bin_lower = (int(ra_input) // 5) * 5
        # ra_bin_upper = ra_bin_lower + 5
        # dec_bin_lower = (int(dec_input) // 5) * 5
        # dec_bin_upper = dec_bin_lower + 5
        # df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
        #                (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
        window = 5
        l_bin_lower = center_gl - window / 2
        l_bin_upper = center_gl + window / 2
        b_bin_lower = -window / 2
        b_bin_upper = window / 2
        df_subset = df[(df["l"] >= l_bin_lower) & (df["l"] <= l_bin_upper) &
                       (df["b"] >= b_bin_lower) & (df["b"] <= b_bin_upper)]

        if df_subset.empty:
            continue
        matching_files = []
        coords_set = set(zip(df_subset["l"].round(2), df_subset["b"].round(2)))

        # if not 0 <= gl < 180:
        #     print(f"Skipping GL {gl} as it is outside the range.")
        #     continue
        # if not gl == 80:
        #     print(f"Skipping GL {gl} as it is outside the range.")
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


        # df_subset["dec_bin"] = (df_subset["dec"] / 5).round().astype(int) * 5
        df_subset = df_subset.copy()
        df_subset["dec_bin"] = (df_subset["dec"] / 5).round().astype(int) * 5


        group_results = []
        plt.figure(figsize=(15, 15))
        for dec_bin, df_dec in df_subset.groupby("dec_bin"):

            matching_files_dec = []   # only files in this dec_bin
            coords_set_dec = set(zip(df_dec["l"].round(2), df_dec["b"].round(2)))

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
                    if (round(file_l, 2), round(file_b, 2)) in coords_set_dec:
                        matching_files_dec.append(file)

            if not matching_files_dec:
                continue    


            all_x, all_y = [], []

            avg_gl = 0
            gl_count = 0

            for file in matching_files_dec:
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
                corrected_time = time.mktime(file_time) #- 3600 * 5.5  # Adjust for UTC+5:30
                time_obs = Time(corrected_time, format='unix', scale='utc')
                # print(f"File time (IST): {time.strftime('%Y-%m-%d %H:%M:%S', file_time)} | Corrected UTC time: {time_obs.iso}")
                telescope_lat = 29.865336  # degrees
                telescope_lon = 77.892629  # degrees
                location = EarthLocation(lat=telescope_lat*u.deg, lon=telescope_lon*u.deg)
                target_gal_l = file.split("_")[1]
                target_gal_b = file.split("_")[2]
                elevation_str = file.split("_")[3]
                elevation = float(elevation_str.split("deg")[0])
                target_gal_l = float(target_gal_l)
                avg_gl = (avg_gl * gl_count + target_gal_l) / (gl_count + 1)
                gl_count += 1
                target_gal_b = float(target_gal_b)
                # Convert galactic coordinates to ICRS
                target = SkyCoord(l=target_gal_l*u.deg, b=target_gal_b*u.deg, frame='galactic').icrs

                dec_ratio_file = os.path.join(BASE_DIR, "recalibration_results", "dec_vs_ratio.csv")
                if os.path.exists(dec_ratio_file):
                    df_ratio = pd.read_csv(dec_ratio_file)
                    # Create a mapping from dec_bin_center to mean_ratio
                    dec_ratio_map = dict(zip(df_ratio["dec_bin_center"], df_ratio["mean_ratio"]))
                    # print(f"Loaded {len(dec_ratio_map)} declination ratio entries.")
                    # print(f"Declination ratios: {list(dec_ratio_map.items())}")
                    
                    # Apply ratio correction to each signal based on its declination
                    def find_dec_ratio(dec_val):
                        # Find the nearest dec bin center (5 degree bins)
                        dec_bin_center = math.floor(dec_val / 5.0) * 5.0 + 2.5
                        # if abs(dec_val) < 15 and abs(dec_val) > 5:
                        #     print(f"For Dec: {dec_val}, using bin center: {dec_bin_center}")
                        ratio = dec_ratio_map.get(dec_bin_center, 1.0)  # default to 1.0 if not found
                        if pd.notna(ratio):
                            # print(f"Dec: {dec_val}, Bin: {dec_bin_center}, Ratio: {ratio}, Original Signal: {row['signal']}, Corrected Signal: {row['signal'] * ratio}")
                            return ratio
                        else:
                            return 1.0

                    ratio = find_dec_ratio(target.icrs.dec.deg)
                    # print(f"Found ratio {ratio} for target Dec {target.icrs.dec.deg}")
                else:
                    ratio = 1.0


                gcrs = location.get_gcrs(time_obs)
                gcrs_icrs = gcrs.transform_to(ICRS())
                v_obs_geocentric = gcrs.velocity.to_cartesian()
                earth_posvel = get_body_barycentric_posvel('earth', time_obs)
                v_earth_bary = earth_posvel[1].xyz.to(u.km/u.s)
                v_total_bary = v_obs_geocentric.xyz.to(u.km/u.s) + v_earth_bary # v_obs_geocentric is the velocity of telescope relative to Earth & v_earth_bary is the velocity of Earth relative to the solar system barycenter
                # print()
                # print(f"Target (l={target_gal_l}, b={target_gal_b}) -> ICRS (RA={target.icrs.ra.deg}, Dec={target.icrs.dec.deg})")
                # print(f"v_earth_bary: {v_earth_bary}")
                # print(f"v_obs_geocentric: {v_obs_geocentric}")
                # print(f"v_obs_geocentric.xyz: {v_obs_geocentric.xyz}")
                # print(f"v_obs_geocentric.xyz.to(u.km/u.s): {v_obs_geocentric.xyz.to(u.km/u.s)}")
                # print(f"v_total_bary: {v_total_bary}")
                # print(f"v_gcrs_icrs: {gcrs_icrs.velocity.to_cartesian()}")
                # print()

                # sun_peculiar = np.array([11.1, 12.24, 7.25]) * u.km/u.s # Schönrich, R., Binney, J., and Dehnen, W., “Local kinematics and the local standard of rest”, <i>Monthly Notices of the Royal Astronomical Society</i>, vol. 403, no. 4, pp. 1829–1833, 2010. doi:10.1111/j.1365-2966.2010.16253.x.
                # # sun_peculiar = np.array([7.9, 11.73, 7.39]) * u.km/u.s # Bobylev, V. V., “Kinematics of the galaxy from Cepheids with proper motions from the Gaia DR1 catalogue”, <i>Astronomy Letters</i>, vol. 43, no. 3, pp. 152–158, 2017. doi:10.1134/S106377371703001X.



                # # gal_to_icrs = np.array([[-0.05487556,  0.49410943, -0.86766615],
                # #                           [-0.87343709, -0.44482963, -0.19807637],
                # #                           [-0.48383502,  0.74698225,  0.45598378]]) * u.one
                # # sun_peculiar_icrs = np.dot(gal_to_icrs, sun_peculiar.value) * u.km/u.s

                
                # def get_gal_to_icrs_matrix():
                #     cols = []
                #     for vec in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
                #         sc_gal = SkyCoord(CartesianRepresentation(np.array(vec) * u.pc), frame=Galactic)
                #         sc_icrs = sc_gal.transform_to(ICRS)
                #         cols.append(sc_icrs.cartesian.xyz.to(u.pc).value)
                #     return np.column_stack(cols)   # shape (3,3)

                # gal_to_icrs = get_gal_to_icrs_matrix()

                # sun_pec_icrs = (gal_to_icrs @ sun_peculiar.to(u.km/u.s).value) * u.km/u.s



                # v_total_LSR = v_total_bary + sun_pec_icrs

                # # v_rad_LSR = np.dot(v_total_LSR.to(u.km/u.s).value, los) * u.km/u.s




                # # v_total_LSR = v_total_bary + sun_peculiar_icrs

                # target_icrs = target.icrs
                # x = np.cos(target_icrs.dec.radian) * np.cos(target_icrs.ra.radian)
                # y = np.cos(target_icrs.dec.radian) * np.sin(target_icrs.ra.radian)
                # z = np.sin(target_icrs.dec.radian)
                # los = np.array([x, y, z])
                # v_rad_LSR = np.dot(v_total_LSR.value, los) * u.km/u.s

                # rest_freq = 1420.405751768  # MHz
                # c = 299792.458  # speed of light in km/s
                # velocities = c * (rest_freq - freqs[mask]) / freqs[mask]
                # # x_data = velocities
                # velocities_lsr = velocities + v_rad_LSR.value  # Apply LSR correction

                target_ra = math.radians(target.icrs.ra.deg)
                target_dec = math.radians(target.icrs.dec.deg)
                los_unit = target.cartesian.xyz / target.cartesian.norm()

                v_bary_along_los = np.dot(v_total_bary.to(u.km/u.s).value, los_unit.value) * u.km/u.s
                # print()
                # print(f"v_total_bary: {v_total_bary}")
                # print(f"v_total_bary value: {v_total_bary.value}")
                # print(f"los_unit: {los_unit}")
                # print(f"los_unit value: {los_unit.value}")
                # print(f"v_bary_along_los: {v_bary_along_los}")
                # print()

                # # ---- Sun's peculiar velocity wrt LSR (Walkey 1946) ----
                # v_sun_mag = 20.5 * u.km/u.s
                # sun_apex = SkyCoord(ra=270.2*u.deg, dec=28.7*u.deg, frame='icrs')

                # sun's peculiar velocity wrt LSR (Schönrich et al. 2009)
                v_sun_mag = 18.044 * u.km/u.s
                sun_apex = SkyCoord(ra=267.058285*u.deg, dec=23.096545*u.deg, frame='icrs')
                sun_unit = sun_apex.cartesian.xyz / sun_apex.cartesian.norm()

                v_sun_along_los = v_sun_mag * np.dot(sun_unit.to_value(u.one), los_unit.to_value(u.one))
                # print(f"v_sun_along_los: {v_sun_along_los}")
                # print()

                # ---- Total correction ----
                # correction to apply to observed radial velocity to get LSR
                v_corr_lsr = v_bary_along_los + v_sun_along_los

                # print(f"v_corr_lsr: {v_corr_lsr}")
                # print()
                
                # ---- Compare with ghigo.py calculation ----
                from ghigo import RadVelCorr
                rvc = RadVelCorr()
                utdate_str = time_obs.datetime.strftime('%Y-%m-%d')
                uttime_str = time_obs.datetime.strftime('%H:%M:%S')
                vhelio_ghigo, vlsrk_ghigo = rvc.correctVel(utdate_str, uttime_str, target.icrs.ra.deg, target.icrs.dec.deg)
                # print(f"ghigo.py v_helio: {vhelio_ghigo:.3f} km/s")
                # print(f"ghigo.py v_lsrk: {vlsrk_ghigo:.3f} km/s")
                # print()
                # print(f"Difference (v_bary_along_los - ghigo Heliocentric): {(v_bary_along_los.value + vhelio_ghigo):.3f} km/s")
                # print(f"Difference (current - ghigo LSRK): {(v_corr_lsr.value + vlsrk_ghigo):.3f} km/s")
                # print()
                
                # ---- PyAstronomy calculation ----
                try:
                    from PyAstronomy import pyasl
                    jd = pyasl.jdcnv(time_obs.datetime)
                    corr_pyastro, hjd_pyastro = pyasl.helcorr(
                        telescope_lon, telescope_lat, 0,  # altitude=0
                        target.icrs.ra.deg, target.icrs.dec.deg, jd, debug=False
                    )
                    # Calculate LSR correction using PyAstronomy approach
                    v_sun_pyastro = 18.044  # km/s (Schönrich et al. 2009)
                    sun_ra_pyastro = math.radians(267.058285)
                    sun_dec_pyastro = math.radians(23.096545)
                    obs_dec_pyastro = math.radians(target.icrs.dec.deg)
                    obs_ra_pyastro = math.radians(target.icrs.ra.deg)
                    
                    a = math.cos(sun_dec_pyastro) * math.cos(obs_dec_pyastro)
                    b = (math.cos(sun_ra_pyastro) * math.cos(obs_ra_pyastro)) + (math.sin(sun_ra_pyastro) * math.sin(obs_ra_pyastro))
                    c = math.sin(sun_dec_pyastro) * math.sin(obs_dec_pyastro)
                    v_rs_pyastro = v_sun_pyastro * ((a * b) + c)
                    v_lsr_pyastro = corr_pyastro + v_rs_pyastro
                    
                    # print(f"PyAstronomy v_helio: {-corr_pyastro:.3f} km/s")
                    # print(f"PyAstronomy v_lsr: {-v_lsr_pyastro:.3f} km/s")
                    # print()
                    # print(f"Difference (PyAstronomy - ghigo LSRK): {(v_lsr_pyastro + vlsrk_ghigo):.3f} km/s")
                    # print(f"Difference (current - PyAstronomy LSRK): {(v_corr_lsr.value - v_lsr_pyastro):.3f} km/s")
                except ImportError:
                    print("PyAstronomy not available, skipping PyAstronomy comparison")
                except Exception as e:
                    print(f"PyAstronomy calculation error: {e}")
                # print()
                # print("***************************************************")
                # print()
                rest_freq = 1420.405751768  # MHz
                c = 299792.458  # speed of light in km/s
                velocities = c * (1 - freqs[mask] / rest_freq)
                velocities_lsr = velocities + v_corr_lsr.value
                # velocities_lsr = velocities - vlsrk_ghigo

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
                plt.plot(common_v, avg_y, "k-", linewidth=2, label="Average Spectrum")
                # print(f"x arrays: {all_x}")
                # print(f"y arrays: {all_y}")
                # print(f"common_v: {common_v}")
                # print(f"avg_y: {avg_y}")


                # RFI MITIGATION START!!!!!!!!!!!

                if 0 <= avg_gl <= 185:
                    # Skip RFI mitigation for...
                    # if gl == 50:
                    if False:
                        pass  # Do not perform RFI mitigation for these bins
                    else: # Fit a straight line baseline + 3 Gaussians in the 90±60 km/s region
                        if (int(avg_gl) // 5)*5  == 35:
                            region_mask = (common_v >= 90) & (common_v <= 150)
                        elif (int(avg_gl) // 5)*5  == 40:
                            region_mask = (common_v >= 90) & (common_v <= 150)
                        elif (int(avg_gl) // 5)*5  == 45:
                            region_mask = (common_v >= 90) & (common_v <= 150)
                        elif (int(avg_gl) // 5)*5  == 50:
                            region_mask = (common_v >= 90) & (common_v <= 150)
                        elif (int(avg_gl) // 5)*5  == 55:
                            region_mask = (common_v >= 72) & (common_v <= 150)
                        else:
                            region_mask = (common_v >= 30) & (common_v <= 150)
                        v_region = common_v[region_mask]
                        y_region = avg_y[region_mask]

                        # Initial guesses for baseline and 3 Gaussians
                        m_guess = 0.0
                        c_guess = np.median(y_region)
                        A_guess = y_region.max() - c_guess
                        centers_map = {
                            0:   [97, 114, 130],
                            5:   [100, 116, 132],
                            10:  [100, 116, 131],
                            15:  [101, 118, 134],
                            20:  [101, 118, 134],
                            25:  [102, 119, 136],
                            30:  [100, 119, 136],
                            35:  [103, 119, 136],
                            40:  [103, 118, 136],
                            45:  [104, 118, 139],
                            50:  [107, 120, 135],
                            55:  [89, 106, 120],
                            60:  [82, 100, 114],
                            65:  [78, 94, 110],
                            70:  [78, 94, 110],
                            75:  [86, 100, 106],
                            80:  [86, 98, 115],
                            85:  [95, 100, 84],
                            90:  [82, 95, 98],
                            95:  [80, 92.6, 95.6],
                            100: [76.5, 92.5, 95],
                            105: [74, 91, 108],
                            110: [74, 89, 106],
                            115: [72, 86, 56],
                            120: [69, 85, 101],
                            125: [66, 82, 98],
                            130: [65, 81, 96],
                            135: [60, 65, 78],
                            140: [60, 65, 77],
                            145: [58, 73, 87],
                            150: [58, 74, 88],
                            155: [55, 73, 87],
                            160: [53, 58, 69],
                            165: [53, 65, 43],
                            170: [52, 67, 43],
                            175: [50, 65, 32.6],
                            180: [50, 65, 32.6],
                            185: [50, 65, 32.6],
                        }
                        centers_guess = centers_map.get(int((avg_gl)//5) * 5, np.linspace(95, 130, 3))
                        # print(f"Guesses for {avg_gl}°: {centers_guess}")
                        sig_guess = 1.5
                        p0_gauss = [m_guess, c_guess]
                        for cen in centers_guess:
                            p0_gauss.extend([A_guess, cen, sig_guess])

                        lower_bounds = [-np.inf, -np.inf] + [0, 30, 0] * 3
                        upper_bounds = [np.inf, np.inf] + [np.inf, 150, 5] * 3



                        try:
                            popt_gauss, _ = curve_fit(
                                baseline_three_gauss,
                                v_region, y_region, p0=p0_gauss, maxfev=100000, bounds=(lower_bounds, upper_bounds)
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
                        # print(f"RFI Gaussian fit parameters for GL {avg_gl}:")
                        # print(f"Baseline: m={popt_gauss[0]:.3f}, c={popt_gauss[1]:.3f}")
                        for i in range(3):
                            A = popt_gauss[2 + i * 3]
                            cen = popt_gauss[3 + i * 3]
                            sig = popt_gauss[4 + i * 3]
                            # print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")

                        # Plot original, baseline+gauss fit, and corrected
                        # plt.figure(figsize=(12, 12))
                        plt.plot(v_region, y_region, "b-", label="Original Data")
                        plt.plot(v_region, baseline_vals + gauss_vals, "k--", label="Line + 3 Gauss Fit")
                        plt.plot(v_region, corrected_y, "r-", label="Data minus 3 Gaussians")
                        for i in range(3):
                            A = popt_gauss[2 + i * 3]
                            cen = popt_gauss[3 + i * 3]
                            sig = popt_gauss[4 + i * 3]
                            comp = A * np.exp(-((v_region - cen) ** 2) / (2 * sig ** 2))
                            plt.plot(v_region, comp, "b--", linewidth=1, label="Gaussian Components" if i == 0 else None)
                        plt.legend(fontsize="small", loc="upper right")
                        plt.title(f"GL {avg_gl}: Line + 3 Gauss Fit and Residual (100±50 km/s)")
                        plt.xlabel("Velocity (km/s)")
                        plt.ylabel("Intensity")
                        # plt.show(block=False)
                        # plt.pause(2)
                        # plt.show()
                        rfi_dir = "RFI_gaussian_fits"
                        os.makedirs(rfi_dir, exist_ok=True)
                        plt.savefig(os.path.join(rfi_dir, f"GLat0_RFI_GaussFit_GL{avg_gl}.png"), dpi=300)
                        # plt.close()

                        # --- Subtract RFI Gaussians from avg_y for all further processing ---
                        # Interpolate the fitted gaussians (not baseline) to the full common_v grid
                        gauss_vals_full = (
                            popt_gauss[2] * np.exp(-((common_v - popt_gauss[3]) ** 2) / (2 * popt_gauss[4] ** 2)) +
                            popt_gauss[5] * np.exp(-((common_v - popt_gauss[6]) ** 2) / (2 * popt_gauss[7] ** 2)) +
                            popt_gauss[8] * np.exp(-((common_v - popt_gauss[9]) ** 2) / (2 * popt_gauss[10] ** 2))
                        )
                        avg_y = avg_y - gauss_vals_full  # Use RFI-corrected avg_y from here on
                # plt.show()

                # RFI MITIGATION END!!!!!!!!!!!!!!
        

                # # Smoothing and spike removal
                # smooth = gaussian_filter1d(avg_y, sigma=1.8)
                # diff = avg_y - smooth
                # threshold = np.std(diff)
                # spike_inds = np.where(np.abs(diff) > threshold)[0]
                # if spike_inds.size:
                #     avg_y[spike_inds] = smooth[spike_inds]

                baseline_guess = np.median(avg_y)
                m_guess = 0.0
                c_guess = baseline_guess
                # Only up to 4 Gaussians
                n_gauss = 4
                initial_params = []
                # Compact range -> center-guess mapping (uses n_gauss)
                ranges = [
                    (0, 5, [-30, 0, 0, 0]),
                    (5, 10, np.linspace(-30, 30, n_gauss).tolist()),
                    (10, 15, [-27, 5, 25, 45]),
                    (15, 20, np.linspace(-20, 100, n_gauss).tolist()),
                    (20, 25, [-25, 44, 40, 95]),
                    (25, 30, [-25, 44, 70, 95]),
                    (30, 40, [-30, 6, 40, 95]),
                    (40, 50, [-45, 7, 35, 60]),
                    (50, 55, [-52, 8, 31, 56]),
                    (55, 60, [-52, -100, 31, 56]),
                    (60, 70, [-80, -30, 7, 30]),
                    (70, 75, [-67, -22, 4, 28]),
                    (75, 80, [-67, -22, 4, 0]),
                    (80, 85, [-72, -42, 2, 0]),
                    (85, 90, [-72, -42, 2, -100]),
                    (90, 95, [-78, -48, -5, 10]),
                    # collapse the many identical ranges into one
                    (95, 181, [0, -10, -50, -100]),
                ]

                # pick matching array or fallback to a linspace
                cen_guess_array = next(
                    (arr for lo, hi, arr in ranges if lo <= avg_gl < hi),
                    np.linspace(-30, 60, n_gauss).tolist()
                )

                # ensure the array length equals n_gauss
                cen_guess_array = list(cen_guess_array)
                if len(cen_guess_array) < n_gauss:
                    cen_guess_array += [cen_guess_array[-1]] * (n_gauss - len(cen_guess_array))
                elif len(cen_guess_array) > n_gauss:
                    cen_guess_array = cen_guess_array[:n_gauss]

                for i in range(n_gauss):
                    A_guess = avg_y.max() - baseline_guess
                    cen_guess = cen_guess_array[i]
                    sig_guess = 10.0
                    initial_params.extend([A_guess, cen_guess, sig_guess])

                # fit gaussians and plot

                

                sigma_lower_bound = 5
                sigma_upper_bound = 14
                if (avg_gl - 2.5 >= 50.0 and avg_gl - 2.5 <= 190.0) or (int(avg_gl) // 5)*5  == 65:  # Fit linear baseline + up to 4 gaussians
                    p0_linear = [m_guess, c_guess] + initial_params
                    n_comp = (len(p0_linear) - 2) // 3
                    lower_bounds_linear = [-np.inf, -np.inf] + [1, -100, sigma_lower_bound] * n_comp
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

                    avg_minus_baseline = avg_y - baseline_vals
                    # plt.plot(common_v, avg_y, "b-", linewidth=2, label="Average Spectrum for gl = {}".format(avg_gl))
                    # plt.plot(common_v, baseline_vals, "g--", linewidth=2, label="Linear Baseline for gl = {}".format(avg_gl))

                    weight = len(df_dec)
                    group_results.append((common_v,avg_minus_baseline, weight))





                    # # Plot avg_y minus linear baseline
                    # plt.plot(common_v, avg_minus_baseline, "r-", linewidth=2, label="Signal")
                    # # plt.plot(common_v, baseline_vals, "b--", linewidth=2, label="Linear Baseline")

                    # # Plot each individual Gaussian component (from linear fit)
                    # n_comp = len(gauss_params) // 3
                    # for i in range(n_comp):
                    #     A = gauss_params[i * 3]
                    #     cen = gauss_params[i * 3 + 1]
                    #     sig = gauss_params[i * 3 + 2]
                    #     comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                    #     plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)

                    # # Print fitted parameters
                    # print(f"Fitted parameters for GL {gl}:")
                    # print(f"Linear baseline params: m={popt_linear[0]:.3f}, c={popt_linear[1]:.3f}")
                    # for i in range(n_comp):
                    #     A = gauss_params[i * 3]
                    #     cen = gauss_params[i * 3 + 1]
                    #     sig = gauss_params[i * 3 + 2]
                    #     print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")
                    #     # --- Add: Save result for this Gaussian ---
                    #     glat0_results.append({
                    #         "gl_bin_start": gl,
                    #         "gl_bin_end": gl+5,
                    #         "baseline_type": "linear",
                    #         "component": i+1,
                    #         "amplitude": A,
                    #         "velocity": cen,
                    #         "sigma": sig
                    #     })
                else:  # Fit exp baseline + up to 4 gaussians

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
                    lower_bounds_exp = [-np.inf, 0, 0, -200] + [1, -110, sigma_lower_bound] * n_comp_exp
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
                    # plt.plot(common_v, avg_y, "b-", linewidth=2, label="Average Spectrum for gl = {}".format(avg_gl))
                    # plt.plot(common_v, exp_base, "g--", linewidth=2, label="Exponential Baseline for gl = {}".format(avg_gl))

                    weight = len(df_dec)
                    group_results.append((common_v, avg_minus_exp, weight))


                    # Extract Gaussian parameters
                    gauss_params = popt_exp[4:]
                    n_comp = len(gauss_params) // 3

                    # # Plot avg_y minus exponential baseline
                    # plt.plot(common_v, avg_minus_exp, "r-", linewidth=2, label="Signal")
                    # # plt.plot(common_v, exp_base, "b--", linewidth=2, label="Exponential Baseline")
                    # if gl >= 0:
                    #     # Plot each individual Gaussian component (from exp fit)
                    #     for i in range(n_comp):
                    #         A = gauss_params[i * 3]
                    #         cen = gauss_params[i * 3 + 1]
                    #         sig = gauss_params[i * 3 + 2]
                    #         comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                    #         plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)

                    # # Print fitted parameters
                    # print(f"Fitted parameters for GL {gl}:")
                    # print(f"Exponential baseline params: c={popt_exp[0]:.3f}, a={popt_exp[1]:.3f}, b={popt_exp[2]:.3f}, v0={popt_exp[3]:.3f}")
                    # for i in range(n_comp):
                    #     A = gauss_params[i * 3]
                    #     cen = gauss_params[i * 3 + 1]
                    #     sig = gauss_params[i * 3 + 2]
                    #     print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")
                    #     # --- Add: Save result for this Gaussian ---
                    #     glat0_results.append({
                    #         "gl_bin_start": gl,
                    #         "gl_bin_end": gl+5,
                    #         "baseline_type": "exp",
                    #         "component": i+1,
                    #         "amplitude": A,
                    #         "velocity": cen,
                    #         "sigma": sig
                    #     })

        if not group_results:
            continue

        all_vmins = [v[0] for v, _, _ in group_results]
        all_vmaxs = [v[-1] for v, _, _ in group_results]
        common_common_v = np.linspace(min(all_vmins), max(all_vmaxs), 500)

        interp_spectra = []
        weights = []
        for v, spectrum, weight in group_results:
            f = interp1d(v, spectrum, bounds_error=False, fill_value="extrapolate")
            interp_spectra.append(f(common_common_v))
            weights.append(weight)

        interp_spectra = np.stack(interp_spectra)
        weights = np.array(weights)

        num = np.sum(interp_spectra.T * weights, axis=1)
        denom = np.sum(weights)
        final_spectrum = num / denom
        # plt.plot(common_common_v, final_spectrum, "r-", linewidth=2, label="Signal")

















        # plt.show()
        # Make a working copy
        rfi_subtracted_final_spectrum = final_spectrum.copy()

        rfi_values = [
            (0, 5, [-142+4, -55, 26.5+4, 45, 54, 61, -90, -31, -73, -106]),
            (5, 10, [-142+5, -57+4, 27+4, 196+4, 56, 146]),
            (10, 15, [-142+6, -56+4, 28+4, 197+4, 47, 58, 146, 201, -37]),
            (15, 20, [-140+6, -55.5+5, 28+5, 198+4, 49, 60, 86.5, 149, -120]),
            (20, 25, [-139+5, -54+5, 29.7+5, 198+5, 50.69, 61.43, 87.71, 150]),
            (25, 30, [-136+4, -53+4, 30+5, 199+6, 88.3, 62, 51, 157]), 
            (30, 35, [-137+5, -52+4, 201+5, 88.2, 63, 103, 35, 152]),
            (35, 40, [-136+4, -51+4, 202+4, 63, 88.6, 104.7, 35, 151]),
            (40, 45, [-136+4, -51+5, 201+5, 153, 63.2, 35]),
            (45, 50, [-136+4, -52+4, 153, 203+3, 35, 89.4]),
            (50, 55, [-133, -52.4, 32, 201, 35, -48, 88, 102, 152, 205]),
            (55, 60, [-136, -53, 31.3, 201]),
            (60, 65, [-136, -52, 32.7, -111]),
            (65, 70, [-180.5, -143, -113, 80, 130, 185]),
            (70, 75, [-182, -143, -114, 127]),
            (75, 80, [-117, -184]),
            (80, 85, [-122]),
            (85, 90, [-124]),
            (90, 95, [-125]),
            (180, 185, [41]),
            (185, 190, [41]),
            (190, 195, [47]),
            (195, 200, [48]),
            (200, 205, [47]),
            (205, 210, [45]),
            (210, 215, [43]),
            (215, 220, [42]),
            (220, 225, [41]),
            (225, 230, [41]),
            (230, 235, [41]),
            (235, 240, [41]),
            (240, 245, [41]),
            (245, 250, [46]),
            (250, 255, [47]),
            (255, 260, [50]),
            (260, 265, [52]),
            (265, 270, [52]),
            (270, 275, [57]),
        ]

        gaussian_centres = next((arr for lo, hi, arr in rfi_values if lo <= gl < hi), [])

        for centre in gaussian_centres:
            mask = (common_common_v > centre - 7.5) & (common_common_v < centre + 7.5)
            x_win = common_common_v[mask]
            y_win = rfi_subtracted_final_spectrum[mask]

            # Fit a quadratic baseline (a*x^2 + b*x + c) plus a single Gaussian
            def model(x, a, b, c, A, mu, sigma):
                return a * x**2 + b * x + c + A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

            # initial guesses
            a0 = 0.0
            b0 = 0.0
            c0 = float(np.median(y_win)) if y_win.size else 0.0
            A0 = max(1.0, float(np.max(y_win) - c0))
            sig0 = 1.0
            p0 = [a0, b0, c0, A0, centre, sig0]
            sigma_upper_bound_rfi = 6.0  if gl != 255 else 3.2

            bounds = (
                [-np.inf, -np.inf, -np.inf, 0.0, centre - 5.0, 0.01],   # lower bounds
                [np.inf,  np.inf,  np.inf,  np.inf, centre + 5.0, sigma_upper_bound_rfi]  # upper bounds
            )

            try:
                popt, _ = curve_fit(model, x_win, y_win, p0=p0, bounds=bounds, maxfev=10000)
                a_fit, b_fit, c_fit, A_fit, mu_fit, sig_fit = popt

                # construct Gaussian on the common velocity grid and subtract
                gauss = A_fit * np.exp(-((common_common_v - mu_fit) ** 2) / (2 * sig_fit ** 2))
                plt.plot(common_common_v, gauss, "g--", alpha=0.7, label="Removed RFI Spur")
                plt.plot(common_common_v, rfi_subtracted_final_spectrum, "b-", linewidth=2, label="RFI Subtracted Spectrum")    
                rfi_subtracted_final_spectrum -= gauss

                # print(f"RFI Gaussian fit parameters for GL {avg_gl}, centre {centre}: Amplitude={A_fit:.3f}, Center={mu_fit:.3f}, Sigma={sig_fit:.3f}")

                # plt.plot(common_common_v, gauss, "m--", alpha=0.7, label="Removed RFI Spur" if centre == gaussian_centres[0] else None)
                # plt.plot(common_common_v, rfi_subtracted_final_spectrum, "b-", linewidth=2, label="RFI Subtracted Spectrum")
                # plt.show()

            except RuntimeError:
                print(f"Gaussian fit did not converge for centre {centre}")

        final_spectrum = rfi_subtracted_final_spectrum.copy()




































        # # Make a working copy
        # rfi_subtracted_final_spectrum = final_spectrum.copy()

        # rfi_values = [
        #     (35, 40, [100]),
        #     (40, 45, [100]),
        #     (45, 50, [100, 105]),
        #     (50, 55, [85, 99]),
        #     (55, 60, [82.7, 98]),
        # ]

        # gaussian_centres = next((arr for lo, hi, arr in rfi_values if lo <= gl < hi), [])

        # for centre in gaussian_centres:
        #     mask = (common_common_v > centre - 12.5) & (common_common_v < centre + 12.5)
        #     x_win = common_common_v[mask]
        #     y_win = rfi_subtracted_final_spectrum[mask]

        #     # Fit a quadratic baseline (a*x^2 + b*x + c) plus a single Gaussian
        #     def model(x, a, b, c, A, mu, sigma):
        #         return a * x**2 + b * x + c + A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

        #     # initial guesses
        #     a0 = 0.0
        #     b0 = 0.0
        #     c0 = float(np.median(y_win)) if y_win.size else 0.0
        #     A0 = 1.0
        #     sig0 = 2.5
        #     p0 = [a0, b0, c0, A0, centre, sig0]

        #     bounds = (
        #         [-np.inf, -np.inf, -np.inf, 0.0, centre - 25.0, 0.01],   # lower bounds
        #         [np.inf,  np.inf,  np.inf,  np.inf, centre + 25.0, 5.0]  # upper bounds
        #     )

        #     try:
        #         popt, _ = curve_fit(model, x_win, y_win, p0=p0, bounds=bounds, maxfev=10000)
        #         a_fit, b_fit, c_fit, A_fit, mu_fit, sig_fit = popt

        #         # construct Gaussian on the common velocity grid and subtract
        #         gauss = A_fit * np.exp(-((common_common_v - mu_fit) ** 2) / (2 * sig_fit ** 2))
        #         rfi_subtracted_final_spectrum -= gauss

        #         print(f"WIDE RFI Gaussian fit parameters for GL {avg_gl}, centre {centre}: Amplitude={A_fit:.3f}, Center={mu_fit:.3f}, Sigma={sig_fit:.3f}")

        #         # plt.plot(common_common_v, gauss, "m--", alpha=0.7, label="Removed RFI Spur" if centre == gaussian_centres[0] else None)
        #         # plt.plot(common_common_v, rfi_subtracted_final_spectrum, "b-", linewidth=2, label="RFI Subtracted Spectrum")
        #         # plt.show()

        #     except RuntimeError:
        #         print(f"Gaussian fit did not converge for centre {centre}")

        # final_spectrum = rfi_subtracted_final_spectrum.copy()


































        # # Make a working copy
        # rfi_subtracted_final_spectrum = final_spectrum.copy()

        # rfi_values = [
        #     (40, 45, [130, 140]),
        #     (45, 50, [140]),
        #     (50, 55, [130, 142]),
        #     (55, 60, [100]),
        # ]

        # gaussian_centres = next((arr for lo, hi, arr in rfi_values if lo <= gl < hi), [])

        # for centre in gaussian_centres:
        #     mask = (common_common_v > centre - 12.5) & (common_common_v < centre + 12.5)
        #     x_win = common_common_v[mask]
        #     y_win = rfi_subtracted_final_spectrum[mask]

        #     # Fit a quadratic baseline (a*x^2 + b*x + c) plus a single Gaussian
        #     def model(x, a, b, c, A, mu, sigma):
        #         return a * x**2 + b * x + c + A * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

        #     # initial guesses
        #     a0 = 0.0
        #     b0 = 0.0
        #     c0 = float(np.median(y_win)) if y_win.size else 0.0
        #     A0 = -1.0
        #     sig0 = 2.5
        #     p0 = [a0, b0, c0, A0, centre, sig0]

        #     bounds = (
        #         [-np.inf, -np.inf, -np.inf, -np.inf, centre - 25.0, 0.01],   # lower bounds
        #         [np.inf,  np.inf,  np.inf,  0, centre + 25.0, 5.0]  # upper bounds
        #     )

        #     try:
        #         popt, _ = curve_fit(model, x_win, y_win, p0=p0, bounds=bounds, maxfev=10000)
        #         a_fit, b_fit, c_fit, A_fit, mu_fit, sig_fit = popt

        #         # construct Gaussian on the common velocity grid and subtract
        #         gauss = A_fit * np.exp(-((common_common_v - mu_fit) ** 2) / (2 * sig_fit ** 2))
        #         rfi_subtracted_final_spectrum -= gauss

        #         print(f"WIDE RFI Gaussian fit parameters for GL {avg_gl}, centre {centre}: Amplitude={A_fit:.3f}, Center={mu_fit:.3f}, Sigma={sig_fit:.3f}")

        #         # plt.plot(common_common_v, gauss, "m--", alpha=0.7, label="Removed RFI Spur" if centre == gaussian_centres[0] else None)
        #         # plt.plot(common_common_v, rfi_subtracted_final_spectrum, "b-", linewidth=2, label="RFI Subtracted Spectrum")
        #         # plt.show()

        #     except RuntimeError:
        #         print(f"Gaussian fit did not converge for centre {centre}")

        # final_spectrum = rfi_subtracted_final_spectrum.copy()
























































        final_spectrum = final_spectrum * ratio

        plt.legend(fontsize="small", loc="upper right")
        plt.show(block=False)
        plt.pause(0.1)
        plt.close()
        plt.figure(figsize=(5,6))

        plt.plot(common_common_v, final_spectrum, "r-", linewidth=2, label="Signal")
        np.savetxt(f"glat0_final_spectrum_gl{gl}.txt", np.column_stack((common_common_v, final_spectrum)), fmt="%.6f",delimiter=',', header="Velocity_LSR(km/s) Temperature(K)")
        # plt.show()


        if 30 <= gl <= 35:
            N_gauss = 5
        elif 70 <= gl <= 75:
            N_gauss = 6
        elif gl == 80:
            N_gauss = 5
        elif 135 <= gl <= 180:
            N_gauss = 4
        elif 180 < gl <= 225:
            N_gauss = 3
        else:
            N_gauss = 4
        m0, c0 = 0, 0  # baseline slope & intercept
        init_params = []
        ranges = [
            (0, 5, [-30, -10, 0, 10, 0]),
            (5, 10, np.linspace(-30, 30, N_gauss).tolist()),
            (10, 15, [-27, 5, 25, 45, 0]),
            (15, 20, [-25, 44, 40, 0, 0]),
            (20, 25, [-25, 44, 40, 75, 0]),
            (25, 30, [-25, 44, 70, 75, 0]),
            (30, 35, [-30, 6, 40, 75, 0, 0]),
            (35, 40, [0, -50, 40, 90, 0, 0]),
            (40, 45, [0, 45, 90,-90, 0, -30]),
            (45, 50, [8, 50, 80, -90, 0, -50]),
            (50, 55, [0, 40, 45, -50, 0, -50]),
            (55, 60, [-80, -30, 7, 50, 0, -100]),
            (60, 70, [-80, -30, 7, 30, 0, 0]),
            (70, 75, [-67, -22, 4, -30, 0, 0]),
            (75, 80, [-67, -22, 4, -40, 0, 0]),
            (80, 85, [0, 0, -52, -86, -61]),
            (85, 90, [-72, -42, 2, -100, 0]),
            (90, 95, [-78, -48, -5, 10, 0]),
            # collapse the many identical ranges into one
            (95, 181, [0, -10, -50, -100, 0]),
        ]

        # pick matching array or fallback to a linspace
        cen_guess_array = next(
            (arr for lo, hi, arr in ranges if lo <= gl < hi),
            np.linspace(-30, 60, N_gauss).tolist()
        )
        for i in range(N_gauss):
            A0 = np.max(final_spectrum) / (N_gauss - i)  # spread amplitudes
            cen0 = cen_guess_array[i]
            sig0 = 7 if gl != 50 else 5  # width guess
            init_params.extend([A0, cen0, sig0])

        p0 = [m0, c0] + init_params
        v_lower = -101
        v_upper = 90
        sigma_lower = 4
        sigma_upper = 13
        amplitude_upper = 100
        lower_bounds = [-np.inf, -np.inf] + [0.1, v_lower, sigma_lower] * N_gauss
        upper_bounds = [np.inf, np.inf] + [amplitude_upper, v_upper, sigma_upper] * N_gauss

        try:
            # Validate and clip p0 to be within bounds
            p0_clipped = []
            for i, (val, lower, upper) in enumerate(zip(p0, lower_bounds, upper_bounds)):
                if val < lower:
                    p0_clipped.append(lower + 1e-6)
                elif val > upper:
                    p0_clipped.append(upper - 1e-6)
                else:
                    p0_clipped.append(val)
            p0 = p0_clipped

            if 40 <= gl < 60 and gl != 50:
                # Find the cutoff index
                cutoff_idx = None
                for i, (v, val) in enumerate(zip(common_common_v, final_spectrum)):
                    if v > 0 and val < 0:
                        cutoff_idx = i
                        break

                # Restrict fitting data
                if cutoff_idx is not None:
                    fit_v = common_common_v[:cutoff_idx]
                    fit_spectrum = final_spectrum[:cutoff_idx]
                else:
                    fit_v = common_common_v
                    fit_spectrum = final_spectrum

                # Now run the fit on restricted region
                popt, pcov = curve_fit(
                    multi_gauss_linear,
                    fit_v,
                    fit_spectrum,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    absolute_sigma=True, 
                    maxfev=20000
                )
            elif 70 <= gl < 85:
                # Find the cutoff index
                # Find the cutoff index at velocity -100
                cutoff_idx = None
                for i, v in enumerate(common_common_v):
                    if v >= -100:
                        cutoff_idx = i
                        break

                # Restrict fitting data to velocity >= -100
                if cutoff_idx is not None:
                    fit_v = common_common_v[cutoff_idx:]
                    fit_spectrum = final_spectrum[cutoff_idx:]
                else:
                    fit_v = common_common_v
                    fit_spectrum = final_spectrum

                # Now run the fit on restricted region
                popt, pcov = curve_fit(
                    multi_gauss_linear,
                    fit_v,
                    fit_spectrum,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    absolute_sigma=True, 
                    maxfev=20000
                )
            else:
                popt, pcov = curve_fit(
                    multi_gauss_linear,
                    common_common_v,
                    final_spectrum,
                    p0=p0,
                    bounds=(lower_bounds, upper_bounds),
                    absolute_sigma=True, 
                    maxfev=20000  # increase iterations if needed
                )
            perr = np.sqrt(np.diag(pcov))

            # --- unpack fitted parameters ---
            m_fit, c_fit = popt[0], popt[1]
            for i in range(N_gauss):
                A = popt[2 + i*3]
                cen = popt[2 + i*3 + 1]
                cen_error = perr[2 + i*3 + 1]
                sig = popt[2 + i*3 + 2]
                comp = A * np.exp(-((common_common_v - cen) ** 2) / (2 * sig ** 2))
                plt.plot(common_common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)
                glat0_results.append({
                            "gl_bin_start": gl,
                            "gl_bin_end": gl + 5,
                            "component": i + 1,
                            "amplitude": A,
                            "velocity": cen,
                            "velocity_error": cen_error,
                            "sigma": sig
                        })
        except RuntimeError:
            print("Fit did not converge")


        plt.xlabel("Velocity LSR (km/s)")
        # plt.xlim(-200, 100)
        plt.legend()
        plt.ylabel("Temperature (K)")
        # plt.ylim(-100, 100)
        plt.title(f"Galactic Longitude {gl+2}°")
        # plt.title(f"Galactic Longitude {gl if gl>=0 else 360+gl} to {gl+5 if gl>=0 else 365+gl}")
        # plt.legend(fontsize="small", loc="upper right")
        # out_filename = f"overlay_gl_{gl}_{gl+5}.png"
        overlay_dir = "b0_plots"
        os.makedirs(overlay_dir, exist_ok=True)
        out_filename = os.path.join(overlay_dir, f"overlay_gl_{gl}_{gl+5}.png")
        plt.savefig(out_filename)
        plt.show(block=False)
        plt.pause(0.1)
        plt.close()
        # print(f"Saved plot for GL {gl} to {gl+5} as {out_filename}")

    # --- Add: Save all Gaussian fit results to CSV ---
    if glat0_results:
        out_csv = "glat0_gaussians.csv"
        pd.DataFrame(glat0_results).to_csv(out_csv, index=False)
        print(f"Saved Gaussian fit parameters for all GL bins to {out_csv}")






def hc_extract_elevation_label(fp: str) -> str:
    parts = str(fp).split(os.sep)
    if "Output" in parts:
        idx = parts.index("Output")
        if len(parts) > idx + 1:
            return parts[idx + 1]
    return "unknown"

def hc_extract_numeric_elev(elev_str):
    try:
        return int(str(elev_str).lower().replace("deg", "").strip())
    except Exception:
        return None

def hc_load_merged_data(signal_csv, coord_csv):
    df_signal = pd.read_csv(signal_csv)
    try:
        df_coords = pd.read_csv(coord_csv)
    except pd.errors.EmptyDataError:
        # Return empty DataFrame with expected columns if coord_csv is empty
        df_coords = pd.DataFrame(columns=['file', 'timestamp', 'l', 'b', 'filename'])
    df_signal['filename'] = df_signal['file'].apply(os.path.basename)
    df_coords['filename'] = df_coords['file'].apply(os.path.basename)
    merged = pd.merge(df_signal, df_coords, on='filename', how='inner')
    col = 'file_x' if 'file_x' in merged.columns else 'file'
    merged['elevation'] = merged[col].apply(hc_extract_elevation_label)
    return merged

def hc_find_max_abs_galactic(merged):
    m = merged.copy()
    m.loc[:, 'abs_b'] = m['b'].abs()
    target = m.loc[m['abs_b'].idxmax()]
    sc = SkyCoord(l=target['l']*u.deg, b=target['b']*u.deg, frame='galactic')
    icrs = sc.icrs
    return target, icrs.ra.deg, icrs.dec.deg

def hc_filter_ra_dec(merged, target_ra, target_dec, window=5.0):
    m = merged.copy()
    coords_icrs = SkyCoord(l=m['l'].values*u.deg, b=m['b'].values*u.deg, frame='galactic').icrs
    m.loc[:, 'ra'] = coords_icrs.ra.deg
    m.loc[:, 'dec'] = coords_icrs.dec.deg
    return m[(np.abs(m['ra'] - target_ra) <= window) & (np.abs(m['dec'] - target_dec) <= window)]

def hc_average_csv_data(file_list):
    avg_freq = None
    vals = []
    for f in file_list:
        try:
            data = pd.read_csv(f, header=None)
            freq = data.iloc[:, 0].values
            inten = data.iloc[:, 1].values
            if avg_freq is None:
                avg_freq = freq
            vals.append(inten)
        except Exception as e:
            logging.warning(f"Error loading {f}: {e}")
    if not vals:
        return None, None, None, None
    arr = np.vstack(vals)
    return avg_freq, np.mean(arr, axis=0), np.min(arr, axis=0), np.max(arr, axis=0)

# def run_hot_cold_calibration_mode():
#     signal_csv = os.path.join(BASE_DIR, 'signal_values.csv')
#     coord_csv = os.path.join(BASE_DIR, 'converted_coordinates.csv')
#     if not os.path.exists(signal_csv) or not os.path.exists(coord_csv):
#         print('Missing signal_values.csv or converted_coordinates.csv. Run options 5 and 7 first.')
#         return
#     print("Stage 1/7: Loading and merging signal and coordinate data...")
#     merged = hc_load_merged_data(signal_csv, coord_csv)
#     if merged.empty:
#         print('No data after merging signal and coordinates.')
#         return
#     print("Stage 1 complete: Data merged.")

#     # Load log and HOT_* mapping
#     print("Stage 2/7: Loading log file and HOT_* folder mapping...")
#     try:
#         intervals = load_intervals(os.path.join(BASE_DIR, 'log.txt'))
#     except Exception as e:
#         print(f'Failed to read log file: {e}')
#         return
#     hot_log = intervals[intervals['observation_type'] == 'HOT_CALIBRATION']
#     output_base = os.path.join(BASE_DIR, 'Output')
#     hot_folder_dict = {}
#     for folder in os.listdir(output_base):
#         if not folder.startswith('HOT_'):
#             continue
#         parts = folder.split('_')
#         if len(parts) >= 5:
#             start_str = f"{parts[1]}_{parts[2]}"
#             end_str = f"{parts[3]}_{parts[4]}"
#             hot_folder_dict[(start_str, end_str)] = os.path.join(output_base, folder)
#     print("Stage 2 complete: HOT_* folders mapped.")










#     # Define bad elevations and collect good ratios in first pass
#     BAD_ELEVATIONS = {55, 60, 65, 70, 75, 80, 170, 175, 180}
#     good_ratios = []

#     print("Stage 3/7 (pass 1): Compute hot/cold median ratios for good elevations...")
#     for _, row in tqdm(hot_log.iterrows(), total=len(hot_log), desc="Pass 1 HOT intervals", unit="interval"):
#         start_str = row['start_datetime'].strftime('%Y%m%d_%H%M%S')
#         end_str = row['end_datetime'].strftime('%Y%m%d_%H%M%S')
#         key = (start_str, end_str)
#         if key not in hot_folder_dict:
#             # no folder, skip ratio computation
#             continue
#         try:
#             log_angle = int(row['angle'])
#         except Exception:
#             continue
#         if log_angle in BAD_ELEVATIONS:
#             # skip bad elevations in first pass
#             continue

#         elev_label = f"{log_angle}deg"
#         subset = merged[merged['elevation'].apply(lambda s: hc_extract_numeric_elev(s) == log_angle)]
#         if subset.empty:
#             continue

#         # cold average
#         files_all = subset['file_x'].tolist() if 'file_x' in subset.columns else subset['file'].tolist()
#         # Find cold region (max |b|)
#         target, target_ra, target_dec = hc_find_max_abs_galactic(subset)
#         filtered = hc_filter_ra_dec(subset, target_ra, target_dec, window=5.0)
#         cold_files = filtered['file_x'].tolist() if 'file_x' in filtered.columns else filtered['file'].tolist()
#         cold_freq, cold_avg, cold_min, cold_max = hc_average_csv_data(cold_files)
#         if cold_avg is None:
#             continue

#         # load hot files
#         hot_folder = hot_folder_dict[key]
#         hot_files = sorted(glob.glob(os.path.join(hot_folder, '*_spectrum.csv')), key=os.path.getmtime)
#         if not hot_files:
#             continue
#         hot_vals = []
#         hot_freq = None
#         for f in hot_files:
#             try:
#                 data = pd.read_csv(f, header=None)
#                 if hot_freq is None:
#                     hot_freq = data.iloc[:, 0].values
#                 hot_vals.append(data.iloc[:, 1].values)
#             except Exception:
#                 continue
#         if not hot_vals or hot_freq is None:
#             continue
#         hot_arr = np.vstack(hot_vals)
#         hot_avg = np.mean(hot_arr, axis=0)

#         # compute median ratio if possible
#         try:
#             med_cold = float(np.median(cold_avg))
#             med_hot = float(np.median(hot_avg))
#             if med_cold != 0 and np.isfinite(med_hot) and np.isfinite(med_cold):
#                 good_ratios.append(med_hot / med_cold)
#         except Exception:
#             continue

#     if good_ratios:
#         global_ratio = float(np.median(good_ratios))
#     else:
#         global_ratio = 3.0
#         logging.warning("No good elevation ratios found; using global_ratio = 3.0")

#     print(f"Pass 1 complete. Computed global_ratio = {global_ratio:.4f}")












#     print("Stage 4/7 (pass 2): Perform full calibration; use synthetic hot for bad elevations...")
#     for _, row in tqdm(hot_log.iterrows(), total=len(hot_log), desc="Pass 2 HOT intervals", unit="interval"):
#         start_str = row['start_datetime'].strftime('%Y%m%d_%H%M%S')
#         end_str = row['end_datetime'].strftime('%Y%m%d_%H%M%S')
#         key = (start_str, end_str)
#         if key not in hot_folder_dict:
#             print(f'No HOT_* folder for log entry {start_str}-{end_str}')
#             continue
#         hot_folder = hot_folder_dict[key]
#         try:
#             log_angle = int(row['angle'])
#         except Exception:
#             print(f'Invalid angle in log for {key}')
#             continue
#         elev_label = f"{log_angle}deg"

#         subset = merged[merged['elevation'].apply(lambda s: hc_extract_numeric_elev(s) == log_angle)]
#         if subset.empty:
#             print(f'No DRIFT_SCAN data found for elevation {elev_label}')
#             continue

#         files_all = subset['file_x'].tolist() if 'file_x' in subset.columns else subset['file'].tolist()
#         print(f"  - {elev_label}: Averaging all DRIFT_SCAN files ({len(files_all)})...")
#         avg_freq_all, avg_all, min_all, max_all = hc_average_csv_data(files_all)

#         print(f"  - {elev_label}: Finding coldest sky region and averaging cold files...")
#         target, target_ra, target_dec = hc_find_max_abs_galactic(subset)
#         filtered = hc_filter_ra_dec(subset, target_ra, target_dec, window=5.0)
#         cold_files = filtered['file_x'].tolist() if 'file_x' in filtered.columns else filtered['file'].tolist()
#         cold_freq, cold_avg, cold_min, cold_max = hc_average_csv_data(cold_files)
#         if cold_freq is None or cold_avg is None:
#             print(f'{elev_label}: No cold CSV data loaded.')
#             continue

#         # Prepare hot calibration: actual for good elevations, synthetic for bad elevations
#         if log_angle in BAD_ELEVATIONS:
#             # Synthetic hot based on global_ratio
#             hot_freq = cold_freq
#             hot_avg = cold_avg * global_ratio
#             hot_high = hot_avg.copy()
#             hot_low = hot_avg.copy()
#             logging.info(f"Using synthetic hot calibration for elevation {elev_label} (global_ratio={global_ratio:.4f})")
#             print(f"  - {elev_label}: Using synthetic HOT (global_ratio={global_ratio:.4f})")
#         else:
#             # load actual hot files
#             print(f"  - {elev_label}: Loading and averaging HOT calibration files...")
#             hot_files = sorted(glob.glob(os.path.join(hot_folder, '*_spectrum.csv')), key=os.path.getmtime)
#             if not hot_files:
#                 print(f'No hot CSV files in {hot_folder}')
#                 continue
#             hot_vals = []
#             hot_freq = None
#             for f in tqdm(hot_files, desc=f"    HOT files ({elev_label})", unit="file", leave=False):
#                 try:
#                     data = pd.read_csv(f, header=None)
#                     if hot_freq is None:
#                         hot_freq = data.iloc[:, 0].values
#                     hot_vals.append(data.iloc[:, 1].values)
#                 except Exception as e:
#                     logging.warning(f'Error loading {f}: {e}')
#             if not hot_vals or hot_freq is None:
#                 print(f'{elev_label}: Failed to load hot spectra.')
#                 continue
#             hot_arr = np.vstack(hot_vals)
#             hot_avg = np.mean(hot_arr, axis=0)
#             hot_high = np.max(hot_arr, axis=0)
#             hot_low = np.min(hot_arr, axis=0)

#         print(f"  - {elev_label}: Computing gain and T_sys...")
#         # Compute gain and T_sys
#         t_cold, t_hot = 10.0, 300.0
#         # Ensure arrays align: if hot_freq/cold_freq differ, try to interpolate hot_avg to cold_freq
#         try:
#             if hot_freq is None or cold_freq is None:
#                 print(f"{elev_label}: Missing frequency axes for hot/cold. Skipping.")
#                 continue
#             if not np.array_equal(hot_freq, cold_freq):
#                 # interpolate hot_avg/high/low to cold_freq
#                 hot_avg = np.interp(cold_freq, hot_freq, hot_avg)
#                 hot_high = np.interp(cold_freq, hot_freq, hot_high) if 'hot_high' in locals() else hot_avg.copy()
#                 hot_low = np.interp(cold_freq, hot_freq, hot_low) if 'hot_low' in locals() else hot_avg.copy()
#                 hot_freq = cold_freq
#         except Exception as e:
#             logging.warning(f"Frequency alignment failed for {elev_label}: {e}")
#             continue

#         with np.errstate(divide='ignore', invalid='ignore'):
#             gain = (hot_avg - cold_avg) / (t_hot - t_cold)
#             gain = np.where(np.isfinite(gain), gain, 0.0)
#             t_sys = (t_hot * cold_avg - t_cold * hot_avg) / (hot_avg - cold_avg)

#         indices = (hot_freq >= 1420) & (hot_freq <= 1421)
#         if not np.any(indices):
#             print(f'{elev_label}: No valid frequency window 1420–1421 MHz.')
#             continue
#         gain_average = float(np.nanmean(gain[indices]))
#         t_sys_average = float(np.nanmean(t_sys[indices]))

#         print(f"  - {elev_label}: Plotting calibration summary...")
#         # Summary plot
#         plt.figure(figsize=(8, 6))
#         if avg_freq_all is not None:
#             plt.plot(avg_freq_all, avg_all, label=f'{elev_label} Average Data', color='black')
#             plt.plot(avg_freq_all, min_all, linestyle='--', label=f'{elev_label} Minimum Data', color='black')
#             plt.plot(avg_freq_all, max_all, linestyle=':', label=f'{elev_label} Maximum Data', color='black')
#         plt.plot(cold_freq, cold_avg, label=f'{elev_label} Cold Cal. Average', color='blue')
#         plt.plot(cold_freq, cold_max, linestyle='--', label=f'{elev_label} Cold Cal. Maximum', color='blue')
#         plt.plot(cold_freq, cold_min, linestyle=':', label=f'{elev_label} Cold Cal. Minimum', color='blue')
#         plt.plot(hot_freq, hot_avg, label=f'{elev_label} Hot Cal. Average', color='red')
#         plt.plot(hot_freq, hot_high, linestyle='--', label=f'{elev_label} Hot Cal. Maximum', color='red')
#         plt.plot(hot_freq, hot_low, linestyle=':', label=f'{elev_label} Hot Cal. Minimum', color='red')
#         plt.xlabel('Frequency (MHz)')
#         plt.ylabel('Intensity')
#         plt.xlim(1420, 1421)
#         plt.title(f'Linked Calibration for {elev_label}')
#         plt.legend()
#         plt.savefig(os.path.join(output_base, f'calibration_summary_{elev_label}.png'))
#         plt.close()
#         print(f"    Saved calibration summary plot for {elev_label}.")

#         print(f"  - {elev_label}: Calibrating all DRIFT_SCAN files and exporting...")
#         # Calibrate and export
#         out_base = os.path.join(BASE_DIR, 'Calibrated', elev_label)
#         os.makedirs(out_base, exist_ok=True)
#         calibrated_signals = []
#         for f in tqdm(files_all, desc=f"    Calibrating ({elev_label})", unit="file", leave=False):
#             if not os.path.exists(f):
#                 continue
#             try:
#                 data = pd.read_csv(f, header=None)
#             except Exception:
#                 continue
#             freq_axis = data.iloc[:, 0].values
#             raw = data.iloc[:, 1].values
#             med_ratio = np.median(cold_avg) / np.median(raw) if np.median(raw) != 0 else 1.0
#             shifted = raw * med_ratio
#             calibrated = (shifted / gain_average) - t_sys_average
#             calibrated_signals.append(calibrated)
#             ts = time.strftime('%Y%m%d%H%M%S', time.localtime(os.path.getmtime(f)))
#             row_sel = subset[subset['file_x'] == f] if 'file_x' in subset.columns else subset[subset['file'] == f]
#             if not row_sel.empty:
#                 r = row_sel.iloc[0]
#                 file_label = f"{ts}_{float(r['l']):.2f}_{float(r['b']):.2f}_{r['elevation']}"
#             else:
#                 file_label = f"{ts}_unknown_unknown_{elev_label}"
#             pd.DataFrame({0: freq_axis, 1: calibrated}).to_csv(os.path.join(out_base, file_label + '.csv'), header=False, index=False)

#         print(f"  - {elev_label}: Plotting calibrated signal summary...")
#         if calibrated_signals:
#             calib_arr = np.vstack(calibrated_signals)
#             avg_cal = np.mean(calib_arr, axis=0)
#             mn_cal = np.min(calib_arr, axis=0)
#             mx_cal = np.max(calib_arr, axis=0)
#             plt.figure(figsize=(8, 6))
#             plt.plot(hot_freq, avg_cal, label=f'Calibrated Average {elev_label}', color='purple')
#             plt.plot(hot_freq, mn_cal, linestyle='--', label='Calibrated Min', color='purple')
#             plt.plot(hot_freq, mx_cal, linestyle=':', label='Calibrated Max', color='purple')
#             plt.xlabel('Frequency (MHz)')
#             plt.ylabel('Calibrated Intensity')
#             plt.xlim(1420, 1421)
#             plt.title(f'Calibrated Signal for {elev_label}')
#             plt.legend()
#             plt.savefig(os.path.join(output_base, f'calibrated_signal_{elev_label}.png'))
#             plt.close()
#             print(f"    Saved calibrated signal plot for {elev_label}.")
#         print(f"Stage for {elev_label} complete.\n")

#     print("Stage 4 complete: All HOT_CALIBRATION intervals processed.")
#     print("Hot/Cold calibration mode finished.")

def calculate_spur_shift():
    print("Stage 1/4: Loading fit results...")
    if not os.path.exists(RESULTS_FILE_CAL):
        print(f"Results file {RESULTS_FILE_CAL} does not exist. Run option 11 first.")
        return
    df = pd.read_csv(RESULTS_FILE_CAL)
    if df.empty:
        print("No data to query.")
        return
    df["l"] = pd.to_numeric(df["l"], errors="coerce")
    df["b"] = pd.to_numeric(df["b"], errors="coerce")
    df["signal"] = pd.to_numeric(df["signal"], errors="coerce")
    df = df.dropna(subset=["l", "b", "signal"])

    print("Stage 2/4: Converting coordinates and binning...")
    coords = SkyCoord(l=df["l"].values*u.deg, b=df["b"].values*u.deg, frame="galactic").icrs
    df["ra"], df["dec"] = coords.ra.deg, coords.dec.deg

    for gl in range(0, 180, 5):
        l_input = gl + 2.5
        b_input = 0.0
        # Convert input l,b to RA/Dec
        input_coord = SkyCoord(l=l_input*u.deg, b=b_input*u.deg, frame="galactic").icrs
        ra_input, dec_input = input_coord.ra.deg, input_coord.dec.deg
        print(f"Converted to RA: {ra_input:.2f} deg, Dec: {dec_input:.2f} deg.")

        # 5° RA/Dec bins
        ra_bin_lower = (int(ra_input) // 5) * 5
        ra_bin_upper = ra_bin_lower + 5
        dec_bin_lower = (int(dec_input) // 5) * 5
        dec_bin_upper = dec_bin_lower + 5

        df_subset = df[(df["ra"] >= ra_bin_lower) & (df["ra"] < ra_bin_upper) &
                    (df["dec"] >= dec_bin_lower) & (df["dec"] < dec_bin_upper)]
        if df_subset.empty:
            print(f"No records found in RA {ra_bin_lower}–{ra_bin_upper} and Dec {dec_bin_lower}–{dec_bin_upper}.")
            return

        print(f"Stage 3/4: Matching files in Calibrated directory...")
        BASE_DIR = CALIBRATED_BASE
        matching_files = []
        coords_set = set(zip(df_subset["l"].round(2), df_subset["b"].round(2)))

        for folder in os.listdir(BASE_DIR):
            if not folder.endswith("deg"):
                continue
            folder_path = os.path.join(BASE_DIR, folder)
            for file in glob.glob(os.path.join(folder_path, "*.csv")):
                basename = os.path.basename(file)
                try:
                    file_l = float(basename.split("_")[1])
                    file_b = float(basename.split("_")[2])
                except Exception as e:
                    print(f"Error parsing filename {basename}: {e}")
                    continue
                if (round(file_l, 2), round(file_b, 2)) in coords_set:
                    matching_files.append(file)
                    print(f"Found matching file: {file} for l={file_l}, b={file_b}")

        if not matching_files:
            print("No matching files found in the Calibrated directory.")
            return

        print(f"Stage 4/4: Plotting {len(matching_files)} spectra and scatterplot...")
        # plt.figure()
        all_x = []
        all_y = []
        for file in matching_files:
            try:
                data = pd.read_csv(file, header=None)
                freqs = data.iloc[:, 0].values
                intensities = data.iloc[:, 1].values
                mask = (freqs >= 1419) & (freqs <= 1422.3)
                if np.sum(mask) < 5:
                    continue
                x_data = freqs[mask]
                y_data = intensities[mask]
                all_x.append(x_data)
                all_y.append(y_data)
            except Exception as e:
                print(f"Error reading {file}: {e}")
        
        # Calculate average of all spectra
        if all_x and all_y:
            plt.figure()
            # Find common frequency range
            v_min = max(x_arr.min() for x_arr in all_x)
            v_max = min(x_arr.max() for x_arr in all_x)
            common_freq = np.linspace(v_min, v_max, 500)
            
            # Interpolate each spectrum onto common grid
            interp_spectra = []
            for x_arr, y_arr in zip(all_x, all_y):
                f = interp1d(x_arr, y_arr, bounds_error=False, fill_value="extrapolate")
                plt.plot(x_arr, y_arr, color='gray', alpha=0.3)  # individual spectra
                interp_spectra.append(f(common_freq))
            
            # Calculate average
            avg_spectrum = np.mean(interp_spectra, axis=0)
            print(f"Averaged {len(all_x)} spectra for GL={gl}")
            # Find maxima in specified frequency windows
            windows = [
                (1419 - 0.0, 1419 + 0.05),
                (1420 - 0.0, 1420 + 0.05),
                (1421 - 0.0, 1421 + 0.05),
                (1422 - 0.0, 1422 + 0.05)
            ]

            maxima_positions = []
            for win_min, win_max in windows:
                mask = (common_freq >= win_min) & (common_freq <= win_max)
                if np.sum(mask) > 0:
                    window_spectrum = avg_spectrum[mask]
                    window_freq = common_freq[mask]
                    max_idx = np.argmax(window_spectrum)
                    max_freq = window_freq[max_idx]
                    max_intensity = window_spectrum[max_idx]
                    maxima_positions.append((max_freq, max_intensity))
                    print(f"GL={gl}: Window [{win_min:.1f}, {win_max:.1f}] MHz - Max at {max_freq:.4f} MHz with intensity {max_intensity:.2f}")
                else:
                    maxima_positions.append((None, None))
                    print(f"GL={gl}: Window [{win_min:.1f}, {win_max:.1f}] MHz - No data")
            # Plot average spectrum
            shifts = [freq - (1419 + i) for i, (freq, _) in enumerate(maxima_positions) if freq is not None]
            print(f"Average shift = {np.mean(shifts):.4f} MHz, Stddev = {np.std(shifts):.4f} MHz")
            del_v = np.mean(shifts) * 299792.458 / 1420.405751168
            print(f"Velocity shift = {del_v:.4f} km/s")
            # Save l_input and del_v to CSV
            with open('velocity_shifts.csv', 'a') as f:
                f.write(f"{l_input},{del_v}\n")
            plt.plot(common_freq, avg_spectrum, label=f'Average Spectrum GL {gl}')
            for freq, inten in maxima_positions:
                if freq is not None:
                    plt.axvline(x=freq, color='red', linestyle='--', label=f'Max at {freq:.4f} MHz')
            plt.xlabel("Frequency (MHz)")
            plt.ylabel("Intensity")
            plt.title(f"Average Calibrated Spectrum for GL {gl}")
            plt.legend()
            plt.show()
        # plt.xlabel("Frequency")
        # plt.ylabel("Intensity")
        # plt.title("Overlay of Calibrated Signals")
        # plt.legend(fontsize="small", loc="upper right")
        # plt.show()

        # # Scatter plot
        # plt.figure()
        # sc = plt.scatter(df_subset["ra"], df_subset["dec"], c=df_subset["signal"], cmap="jet", s=50)
        # plt.xlabel("RA (deg)")
        # plt.ylabel("Dec (deg)")
        # plt.title(f"Calibrated Signals in RA {ra_bin_lower}-{ra_bin_upper}, Dec {dec_bin_lower}-{dec_bin_upper}")
        # plt.colorbar(sc, label="Signal")
        # plt.show()

        print("Done.")

def run_hot_cold_calibration_mode():
    signal_csv = os.path.join(BASE_DIR, 'signal_values.csv')
    coord_csv = os.path.join(BASE_DIR, 'converted_coordinates.csv')
    if not os.path.exists(signal_csv) or not os.path.exists(coord_csv):
        print('Missing signal_values.csv or converted_coordinates.csv. Run options 5 and 7 first.')
        return
    print("Stage 1/7: Loading and merging signal and coordinate data...")
    merged = hc_load_merged_data(signal_csv, coord_csv)
    if merged.empty:
        print('No data after merging signal and coordinates.')
        return
    print("Stage 1 complete: Data merged.")

    # Load log and HOT_* mapping
    print("Stage 2/7: Loading log file and HOT_* folder mapping...")
    try:
        intervals = load_intervals(os.path.join(BASE_DIR, 'log.txt'))
    except Exception as e:
        print(f'Failed to read log file: {e}')
        return
    hot_log = intervals[intervals['observation_type'] == 'HOT_CALIBRATION']
    output_base = os.path.join(BASE_DIR, 'Output')
    hot_folder_dict = {}
    for folder in os.listdir(output_base):
        if not folder.startswith('HOT_'):
            continue
        parts = folder.split('_')
        if len(parts) >= 5:
            start_str = f"{parts[1]}_{parts[2]}"
            end_str = f"{parts[3]}_{parts[4]}"
            hot_folder_dict[(start_str, end_str)] = os.path.join(output_base, folder)
    print("Stage 2 complete: HOT_* folders mapped.")










    # Define bad elevations and collect good ratios in first pass
    BAD_ELEVATIONS = {55, 60, 65, 70, 75, 80, 170, 175, 180}
    good_ratios = []

    print("Stage 3/7 (pass 1): Compute hot/cold median ratios for good elevations...")
    for _, row in tqdm(hot_log.iterrows(), total=len(hot_log), desc="Pass 1 HOT intervals", unit="interval"):
        start_str = row['start_datetime'].strftime('%Y%m%d_%H%M%S')
        end_str = row['end_datetime'].strftime('%Y%m%d_%H%M%S')
        key = (start_str, end_str)
        if key not in hot_folder_dict:
            # no folder, skip ratio computation
            continue
        try:
            log_angle = int(row['angle'])
        except Exception:
            continue
        if log_angle in BAD_ELEVATIONS:
            # skip bad elevations in first pass
            continue

        elev_label = f"{log_angle}deg"
        subset = merged[merged['elevation'].apply(lambda s: hc_extract_numeric_elev(s) == log_angle)]
        if subset.empty:
            continue

        # cold average
        files_all = subset['file_x'].tolist() if 'file_x' in subset.columns else subset['file'].tolist()
        # Find cold region (max |b|)
        target, target_ra, target_dec = hc_find_max_abs_galactic(subset)
        filtered = hc_filter_ra_dec(subset, target_ra, target_dec, window=5.0)
        cold_files = filtered['file_x'].tolist() if 'file_x' in filtered.columns else filtered['file'].tolist()
        cold_freq, cold_avg, cold_min, cold_max = hc_average_csv_data(cold_files)
        if cold_avg is None:
            continue

        # load hot files
        hot_folder = hot_folder_dict[key]
        hot_files = sorted(glob.glob(os.path.join(hot_folder, '*_spectrum.csv')), key=os.path.getmtime)
        if not hot_files:
            continue
        hot_vals = []
        hot_freq = None
        for f in hot_files:
            try:
                data = pd.read_csv(f, header=None)
                if hot_freq is None:
                    hot_freq = data.iloc[:, 0].values
                hot_vals.append(data.iloc[:, 1].values)
            except Exception:
                continue
        if not hot_vals or hot_freq is None:
            continue
        hot_arr = np.vstack(hot_vals)
        hot_avg = np.mean(hot_arr, axis=0)

        # compute median ratio if possible
        try:
            med_cold = float(np.median(cold_avg))
            med_hot = float(np.median(hot_avg))
            if med_cold != 0 and np.isfinite(med_hot) and np.isfinite(med_cold):
                good_ratios.append(med_hot / med_cold)
        except Exception:
            continue

    if good_ratios:
        global_ratio = float(np.median(good_ratios))
    else:
        global_ratio = 3.0
        logging.warning("No good elevation ratios found; using global_ratio = 3.0")

    print(f"Pass 1 complete. Computed global_ratio = {global_ratio:.4f}")



    print("Stage 4/7 (pass 2): Perform full calibration; use synthetic hot for bad elevations...")
    for _, row in tqdm(hot_log.iterrows(), total=len(hot_log), desc="Pass 2 HOT intervals", unit="interval"):
        start_str = row['start_datetime'].strftime('%Y%m%d_%H%M%S')
        end_str = row['end_datetime'].strftime('%Y%m%d_%H%M%S')
        key = (start_str, end_str)
        if key not in hot_folder_dict:
            print(f'No HOT_* folder for log entry {start_str}-{end_str}')
            continue
        hot_folder = hot_folder_dict[key]
        try:
            log_angle = int(row['angle'])
        except Exception:
            print(f'Invalid angle in log for {key}')
            continue
        elev_label = f"{log_angle}deg"

        subset = merged[merged['elevation'].apply(lambda s: hc_extract_numeric_elev(s) == log_angle)]
        if subset.empty:
            print(f'No DRIFT_SCAN data found for elevation {elev_label}')
            continue

        files_all = subset['file_x'].tolist() if 'file_x' in subset.columns else subset['file'].tolist()
        print(f"  - {elev_label}: Averaging all DRIFT_SCAN files ({len(files_all)})...")
        avg_freq_all, avg_all, min_all, max_all = hc_average_csv_data(files_all)

        print(f"  - {elev_label}: Finding coldest sky region and averaging cold files...")
        target, target_ra, target_dec = hc_find_max_abs_galactic(subset)
        filtered = hc_filter_ra_dec(subset, target_ra, target_dec, window=5.0)
        cold_files = filtered['file_x'].tolist() if 'file_x' in filtered.columns else filtered['file'].tolist()
        cold_freq, cold_avg, cold_min, cold_max = hc_average_csv_data(cold_files)
        if cold_freq is None or cold_avg is None:
            print(f'{elev_label}: No cold CSV data loaded.')
            continue

        # Synthetic hot based on global_ratio
        hot_freq = cold_freq
        hot_avg = cold_avg * global_ratio
        hot_high = hot_avg.copy()
        hot_low = hot_avg.copy()
        logging.info(f"Using synthetic hot calibration for elevation {elev_label} (global_ratio={global_ratio:.4f})")
        print(f"  - {elev_label}: Using synthetic HOT (global_ratio={global_ratio:.4f})")

        print(f"  - {elev_label}: Computing gain and T_sys...")
        # Compute gain and T_sys
        t_cold, t_hot = 10.0, 300.0
        # Ensure arrays align: if hot_freq/cold_freq differ, try to interpolate hot_avg to cold_freq
        try:
            if hot_freq is None or cold_freq is None:
                print(f"{elev_label}: Missing frequency axes for hot/cold. Skipping.")
                continue
            if not np.array_equal(hot_freq, cold_freq):
                # interpolate hot_avg/high/low to cold_freq
                hot_avg = np.interp(cold_freq, hot_freq, hot_avg)
                hot_high = np.interp(cold_freq, hot_freq, hot_high) if 'hot_high' in locals() else hot_avg.copy()
                hot_low = np.interp(cold_freq, hot_freq, hot_low) if 'hot_low' in locals() else hot_avg.copy()
                hot_freq = cold_freq
        except Exception as e:
            logging.warning(f"Frequency alignment failed for {elev_label}: {e}")
            continue

        with np.errstate(divide='ignore', invalid='ignore'):
            gain = (hot_avg - cold_avg) / (t_hot - t_cold)
            gain = np.where(np.isfinite(gain), gain, 0.0)
            t_sys = (t_hot * cold_avg - t_cold * hot_avg) / (hot_avg - cold_avg)

        indices = (hot_freq >= 1420) & (hot_freq <= 1421)
        if not np.any(indices):
            print(f'{elev_label}: No valid frequency window 1420–1421 MHz.')
            continue
        gain_average = float(np.nanmean(gain[indices]))
        t_sys_average = float(np.nanmean(t_sys[indices]))

        print(f"  - {elev_label}: Plotting calibration summary...")
        # Summary plot
        plt.figure(figsize=(8, 6))
        if avg_freq_all is not None:
            plt.plot(avg_freq_all, avg_all, label=f'{elev_label} Average Data', color='black')
            plt.plot(avg_freq_all, min_all, linestyle='--', label=f'{elev_label} Minimum Data', color='black')
            plt.plot(avg_freq_all, max_all, linestyle=':', label=f'{elev_label} Maximum Data', color='black')
        plt.plot(cold_freq, cold_avg, label=f'{elev_label} Cold Cal. Average', color='blue')
        plt.plot(cold_freq, cold_max, linestyle='--', label=f'{elev_label} Cold Cal. Maximum', color='blue')
        plt.plot(cold_freq, cold_min, linestyle=':', label=f'{elev_label} Cold Cal. Minimum', color='blue')
        plt.plot(hot_freq, hot_avg, label=f'{elev_label} Hot Cal. Average', color='red')
        plt.plot(hot_freq, hot_high, linestyle='--', label=f'{elev_label} Hot Cal. Maximum', color='red')
        plt.plot(hot_freq, hot_low, linestyle=':', label=f'{elev_label} Hot Cal. Minimum', color='red')
        plt.xlabel('Frequency (MHz)')
        plt.ylabel('Intensity')
        plt.xlim(1420, 1421)
        plt.title(f'Linked Calibration for {elev_label}')
        plt.legend()
        plt.savefig(os.path.join(output_base, f'calibration_summary_{elev_label}.png'))
        plt.close()
        print(f"    Saved calibration summary plot for {elev_label}.")

        print(f"  - {elev_label}: Calibrating all DRIFT_SCAN files and exporting...")
        # Calibrate and export
        out_base = os.path.join(BASE_DIR, 'Calibrated', elev_label)
        os.makedirs(out_base, exist_ok=True)
        calibrated_signals = []
        for f in tqdm(files_all, desc=f"    Calibrating ({elev_label})", unit="file", leave=False):
            if not os.path.exists(f):
                continue
            try:
                data = pd.read_csv(f, header=None)
            except Exception:
                continue
            freq_axis = data.iloc[:, 0].values
            raw = data.iloc[:, 1].values
            med_ratio = np.median(cold_avg) / np.median(raw) if np.median(raw) != 0 else 1.0
            shifted = raw * med_ratio
            calibrated = (shifted / gain_average) - t_sys_average
            calibrated_signals.append(calibrated)

            # ts = time.strftime('%Y%m%d%H%M%S', time.localtime(os.path.getmtime(f)))
            ts = parse_timestamp(f).strftime('%Y%m%d%H%M%S')

            try:
                dt = parse_timestamp(f)
                if dt is None:
                    ts = time.strftime('%Y%m%d%H%M%S', time.localtime(os.path.getmtime(f)))
                else:
                    ts = dt.strftime('%Y%m%d%H%M%S')
            except Exception:
                ts = time.strftime('%Y%m%d%H%M%S', time.localtime(os.path.getmtime(f)))
            
            row_sel = subset[subset['file_x'] == f] if 'file_x' in subset.columns else subset[subset['file'] == f]
            if not row_sel.empty:
                r = row_sel.iloc[0]
                file_label = f"{ts}_{float(r['l']):.2f}_{float(r['b']):.2f}_{r['elevation']}"
            else:
                file_label = f"{ts}_unknown_unknown_{elev_label}"
            pd.DataFrame({0: freq_axis, 1: calibrated}).to_csv(os.path.join(out_base, file_label + '.csv'), header=False, index=False)

        print(f"  - {elev_label}: Plotting calibrated signal summary...")
        if calibrated_signals:
            calib_arr = np.vstack(calibrated_signals)
            avg_cal = np.mean(calib_arr, axis=0)
            mn_cal = np.min(calib_arr, axis=0)
            mx_cal = np.max(calib_arr, axis=0)
            plt.figure(figsize=(8, 6))
            plt.plot(hot_freq, avg_cal, label=f'Calibrated Average {elev_label}', color='purple')
            plt.plot(hot_freq, mn_cal, linestyle='--', label='Calibrated Min', color='purple')
            plt.plot(hot_freq, mx_cal, linestyle=':', label='Calibrated Max', color='purple')
            plt.xlabel('Frequency (MHz)')
            plt.ylabel('Calibrated Intensity')
            plt.xlim(1420, 1421)
            plt.title(f'Calibrated Signal for {elev_label}')
            plt.legend()
            plt.savefig(os.path.join(output_base, f'calibrated_signal_{elev_label}.png'))
            plt.close()
            print(f"    Saved calibrated signal plot for {elev_label}.")
        print(f"Stage for {elev_label} complete.\n")

    print("Stage 4 complete: All HOT_CALIBRATION intervals processed.")
    print("Hot/Cold calibration mode finished.")

SEND_TELEGRAM = True
def send_telegram_photo(path, caption=None, retries=3, delay=1.5):
    if not SEND_TELEGRAM:
        return
    if not os.path.isfile(path):
        print(f"Telegram skip missing file: {path}")
        return
    url = f"{TELEGRAM_API}/sendPhoto"
    for attempt in range(1, retries + 1):
        try:
            with open(path, 'rb') as f:
                files = {'photo': f}
                data = {'chat_id': CHAT_ID}
                if caption:
                    data['caption'] = caption[:1024]
                r = requests.post(url, data=data, files=files, timeout=30)
            if r.status_code == 200:
                print(f"Sent to Telegram: {os.path.basename(path)}")
                return
            else:
                print(f"Telegram error {r.status_code}: {r.text}")
        except Exception as e:
            print(f"Telegram send exception (attempt {attempt}): {e}")
        time.sleep(delay)
    print(f"Failed to send after {retries} attempts: {path}")


# -----------------------------------------------
# Main Execution
# -----------------------------------------------

if __name__ == "__main__":
    # Set directories using BASE_DIR.
    spectrum_dir = os.path.join(BASE_DIR, "scans/")
    dat_filepath = os.path.join(BASE_DIR, "log.txt")
    elevation_bins = get_elevation_bins(min_elev=30, max_elev=180, step=5)

    processed_df = None  # Global processed data to be used by different options

    # Extended menu-driven CLI
    while True:
        print("\nMenu:")
        print("1. Index and classify spectra: scan scans/, parse timestamps, apply intervals from log.txt")
        print("2. Bin DRIFT_SCAN files by assigned elevation and copy into Output/<elev>deg")
        print("3. Group HOT_CALIBRATION files into time-stamped HOT_<start>_<end> folders")
        print("4. Plot HOT_* summaries (average / highest / lowest spectra) using matplotlib")
        print("5. Compute galactic coordinates for binned files and append to converted_coordinates.csv")
        print("6. Plot stored galactic scatter with horizon overlay")
        print("7. Fit HI line near 1420 MHz per file (1-3 Gaussians, parallel) and save to signal_values.csv")
        print("8. Plot heatmaps: Galactic (scatter + binned Aitoff) and RA/Dec grids")
        print("9. Query by RA/Dec (5° bins) and overlay matching spectra")
        print("10. Query by Galactic l,b (5° bins) and overlay matching spectra")
        print("11. Hot/Cold calibration: generate calibrated CSVs and plots (uses log.txt and HOT_* folders)")
        print("12. Calibrated: Fit peak amplitudes (1420–1421 MHz, flat baseline, 1–3 Gaussians) across Calibrated/*deg and save to fit_results.csv")
        print("13. Calibrated: Scatter of Galactic l,b colored by fitted signal amplitude from fit_results.csv")
        print("14. Calibrated: Query by RA/Dec (5° bins) on fitted results and plot the subset")
        print("15. Calibrated: Query by Galactic l,b (5° bins), overlay matching spectra from Calibrated/*deg, and plot subset scatter")
        print("16. Calibrated: RA/Dec grid heatmap (5°) and Galactic Aitoff heatmap (jet), saved to PNGs")
        print("17. Calibrated: GLat=0° stacked spectra per 5° GL bin with Gaussian fits; save per-bin overlay PNGs and parameters CSV")
        print("18. Clear previous data and run automated pipeline execution")
        print("19. Calculate spur shift at Galactic latitude b=0° across l=0° to l=180°")
        print("q. Quit")
        choice = input("Select an option [1-19 or q]: ").strip()

        if choice == "1":
            processed_df = process_spectrum_files(spectrum_dir, dat_filepath)
            logging.info("Spectrum files processed.")
        elif choice == "2":
            if processed_df is None:
                print("Please process spectrum files first (choose option 1).")
            else:
                organize_files_by_elevation(processed_df, elevation_bins)
        elif choice == "3":
            if processed_df is None:
                print("Please process spectrum files first (choose option 1).")
            else:
                organize_hot_calibration_files(processed_df, dat_filepath)
        elif choice == "4":
            plot_hot_calibration_summary_matplotlib()
        elif choice == "5":
            process_elevation_folders()
        elif choice == "6":
            plot_galactic_scatter()
        elif choice == "7":
            process_csv_signal_files()
        elif choice == "8":
            plot_galactic_heatmap()
        elif choice == "9":
            query_files_by_ra_dec()
        elif choice == "10":
            query_files_by_galactic()
        elif choice == "11":
            run_hot_cold_calibration_mode()
        elif choice == "12":
            ps_run_fit_mode()
        elif choice == "13":
            ps_run_plot_mode()
        elif choice == "14":
            ps_run_query_plot_mode()
        elif choice == "15":
            ps_run_query_galactic_mode()
        elif choice == "16":
            ps_run_grid_plot_mode()
        elif choice == "17":
            ps_run_glat0_mode()
        elif choice == "18":
            # for fname in ["converted_coordinates.csv", "fit_results.csv"]:
            #     fpath = os.path.join(BASE_DIR, fname)
            #     if os.path.exists(fpath):
            #         with open(fpath, "w") as f:
            #             pass  # Truncate file to zero length

            # # Remove all files and folders inside Output/
            # output_dir = os.path.join(BASE_DIR, "Output")
            # if os.path.exists(output_dir):
            #     for entry in os.listdir(output_dir):
            #         entry_path = os.path.join(output_dir, entry)
            #         try:
            #             if os.path.isfile(entry_path) or os.path.islink(entry_path):
            #                 os.remove(entry_path)
            #             elif os.path.isdir(entry_path):
            #                 shutil.rmtree(entry_path)
            #         except Exception as e:
            #             logging.warning(f"Failed to remove {entry_path}: {e}")
            # processed_df = process_spectrum_files(spectrum_dir, dat_filepath, force=True)
            # logging.info("Stage 1: Spectrum files classified.")
            # organize_files_by_elevation(processed_df, elevation_bins)
            # logging.info("Stage 2: Files organized by elevation.")
            # organize_hot_calibration_files(processed_df, dat_filepath)
            # logging.info("Stage 3: Hot calibration files organized.")
            # process_elevation_folders()
            # logging.info("Stage 4: Elevation folders processed.")
            
            # run_hot_cold_calibration_mode()
            # logging.info("Stage 5: Hot/Cold calibration completed.")

            # ps_run_fit_mode()
            # logging.info("Stage 6: Fitting completed.")
            ps_run_grid_plot_mode()
            logging.info("Stage 7: Plotting completed.")

            MESSAGE = "Automated pipeline execution completed!"
            url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
            payload = {
                "chat_id": CHAT_ID,
                "text": MESSAGE
            }
            response = requests.post(url, data=payload)
            send_telegram_photo("/home/kaustavb/Documents/mrt/Galactic_Grid_Plot.png")
            send_telegram_photo("/home/kaustavb/Documents/mrt/Galactic_Heatmap_Aitoff_Binned.png")
            
        elif choice == "19":
            calculate_spur_shift()
        elif choice.lower() == "q":
            print("Exiting.")
            break
        else:
            print("Invalid option. Please try again.")
