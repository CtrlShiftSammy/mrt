import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u
import glob
import time

# Load and merge the signal and coordinate CSV files.
def load_merged_data(signal_csv, coord_csv):
    df_signal = pd.read_csv(signal_csv)
    df_coords = pd.read_csv(coord_csv)
    df_signal['filename'] = df_signal['file'].apply(os.path.basename)
    df_coords['filename'] = df_coords['file'].apply(os.path.basename)
    merged = pd.merge(df_signal, df_coords, on='filename', how='inner')
    return merged

# In find_max_abs_galactic, make a copy and use .loc assignment.
def find_max_abs_galactic(merged):
    merged = merged.copy()
    merged.loc[:, 'abs_b'] = merged['b'].abs()
    target = merged.loc[merged['abs_b'].idxmax()]
    print(f"Max Galactic B: {target['b']}, Galactic L: {target['l']}")
    sc = SkyCoord(l=target['l']*u.deg, b=target['b']*u.deg, frame='galactic')
    target_ra = sc.icrs.ra.deg
    target_dec = sc.icrs.dec.deg
    return target, target_ra, target_dec

# In filter_ra_dec, make a copy and use .loc assignment.
def filter_ra_dec(merged, target_ra, target_dec, window=5.0):
    merged = merged.copy()
    coords_icrs = SkyCoord(l=merged['l'].values*u.deg, b=merged['b'].values*u.deg, frame="galactic").icrs
    merged.loc[:, 'ra'] = coords_icrs.ra.deg
    merged.loc[:, 'dec'] = coords_icrs.dec.deg
    filtered = merged[(abs(merged['ra'] - target_ra) <= window) & (abs(merged['dec'] - target_dec) <= window)]
    return filtered

# Average CSV data from a list of file paths.
def average_csv_data(file_list):
    avg_freq = None
    intensities_list = []
    for file in file_list:
        try:
            data = pd.read_csv(file, header=None)
            freq = data.iloc[:, 0].values
            intensity = data.iloc[:, 1].values
            if avg_freq is None:
                avg_freq = freq
            intensities_list.append(intensity)
        except Exception as e:
            print(f"Error loading {file}: {e}")

    if intensities_list:
        avg_intensity = np.mean(np.vstack(intensities_list), axis=0)
        min_intensity = np.min(np.vstack(intensities_list), axis=0)
        max_intensity = np.max(np.vstack(intensities_list), axis=0)
        return avg_freq, avg_intensity, min_intensity, max_intensity
    else:
        return None, None

# Compute a modeled curve based on the model name and parameters.
def model_function(x, model_name, params):
    if model_name == 'one':
        return params[0] + params[1]*x + params[2]*np.exp(-((x - params[3])**2)/(2*params[4]**2))
    elif model_name == 'two':
        return (params[0] + params[1]*x +
                params[2]*np.exp(-((x - params[3])**2)/(2*params[4]**2)) +
                params[5]*np.exp(-((x - params[6])**2)/(2*params[7]**2)))
    elif model_name == 'three':
        return (params[0] + params[1]*x +
                params[2]*np.exp(-((x - params[3])**2)/(2*params[4]**2)) +
                params[5]*np.exp(-((x - params[6])**2)/(2*params[7]**2)) +
                params[8]*np.exp(-((x - params[9])**2)/(2*params[10]**2)))
    elif model_name == 'four':
        return (params[0] + params[1]*x +
                params[2]*np.exp(-((x - params[3])**2)/(2*params[4]**2)) +
                params[5]*np.exp(-((x - params[6])**2)/(2*params[7]**2)) +
                params[8]*np.exp(-((x - params[9])**2)/(2*params[10]**2)) +
                params[11]*np.exp(-((x - params[12])**2)/(2*params[13]**2)))
    elif model_name == 'five':
        return (params[0] + params[1]*x +
                params[2]*np.exp(-((x - params[3])**2)/(2*params[4]**2)) +
                params[5]*np.exp(-((x - params[6])**2)/(2*params[7]**2)) +
                params[8]*np.exp(-((x - params[9])**2)/(2*params[10]**2)) +
                params[11]*np.exp(-((x - params[12])**2)/(2*params[13]**2)) +
                params[14]*np.exp(-((x - params[15])**2)/(2*params[16]**2)))
    else:
        return np.zeros_like(x)

# In average_modeled_curves, update parameter parsing and fix error message fallback.
def average_modeled_curves(filtered_df, freq_array):
    model_curves = []
    for _, row in filtered_df.iterrows():
        try:
            params_value = row['parameters']
            if isinstance(params_value, str):
                params = np.array([float(x) for x in params_value.strip("[]\n ").split()])
            elif isinstance(params_value, (list, tuple)):
                params = np.array(params_value, dtype=float)
            else:
                params = np.array([float(params_value)])
            model_curve = model_function(freq_array, row['model'], params)
            model_curves.append(model_curve)
        except Exception as e:
            print(f"Error processing model curve for file {row.get('file_x', row.get('file', 'unknown'))}: {e}")
    if model_curves:
        return np.mean(np.vstack(model_curves), axis=0)
    else:
        return None

def main():
    signal_csv = os.path.join("/mnt/ssd/Projects/MRT", "signal_values.csv")
    coord_csv = os.path.join("/mnt/ssd/Projects/MRT", "converted_coordinates.csv")
    merged = load_merged_data(signal_csv, coord_csv)
    if merged.empty:
        print("No data available after merging.")
        return

    # Extract the elevation folder (e.g. "90deg") from the file path.
    def extract_elevation(fp):
        parts = fp.split(os.sep)
        if "Output" in parts:
            idx = parts.index("Output")
            if len(parts) > idx + 1:
                return parts[idx + 1]
        return "unknown"
    # Use the base 'file' column to extract elevation.
    merged['elevation'] = merged['file_x'].apply(extract_elevation)

    # unique_elevations = merged['elevation'].unique()
    # Prepare a colormap with a color per elevation.
    # import matplotlib.cm as cm
    # colors = cm.viridis(np.linspace(0, 1, len(unique_elevations)))

    # plt.figure()
    # for color, elev in zip(colors, unique_elevations):
    #     subset = merged[merged['elevation'] == elev]
    #     if subset.empty:
    #         continue
    #     target, target_ra, target_dec = find_max_abs_galactic(subset)
    #     print(f"Elevation {elev}: Target file: {target.get('file_x', target.get('file'))}, Galactic B: {target['b']}")
    #     filtered = filter_ra_dec(subset, target_ra, target_dec, window=5.0)
    #     print(f"Elevation {elev}: Number of files within 5° window: {len(filtered)}")
    #     file_list = filtered['file_x'].tolist() if 'file_x' in filtered.columns else filtered['file'].tolist()
    #     freq, avg_data = average_csv_data(file_list)
    #     if freq is None:
    #         print(f"Elevation {elev}: No CSV data loaded.")
    #         continue
    #     avg_model_curve = average_modeled_curves(filtered, freq)
        # plt.plot(freq, avg_data, label=f"{elev} - Averaged CSV Data", color=color)
        # if avg_model_curve is not None:
        #     plt.plot(freq, avg_model_curve, label=f"{elev} - Averaged Model Curve", color=color, linestyle="--")
        # plt.xlabel("Frequency")
        # plt.ylabel("Intensity")
        # plt.title("MDE Hot Cold Calibration by Elevation")
        # plt.legend()
        # plt.show()

    # output_base="/mnt/ssd/Projects/MRT/Output"
    # for folder in os.listdir(output_base):
    #     print(f"Processing folder: {folder}")
    #     if folder.startswith("HOT_"):
    #         folder_path = os.path.join(output_base, folder)
    #         files = glob.glob(os.path.join(folder_path, "*_spectrum.csv"))
    #         if not files:
    #             print(f"No CSV files found in {folder_path}")
    #             continue
    #         spectra_list = []
    #         frequencies = None
    #         for file in files:
    #             try:
    #                 # Assuming CSV files contain frequency vs intensity data like:
    #                 # 1.413000000000000000e+03,6.822750091552734375e+01 
    #                 data = pd.read_csv(file, header=None)
    #                 if frequencies is None:
    #                     frequencies = data.iloc[:, 0].values  # take frequency values from the first file
    #                 intensities = data.iloc[:, 1].values
    #                 spectra_list.append(intensities)
    #             except Exception as e:
    #                 print(f"Error loading {file}: {e}")
                    
    #         if not spectra_list or frequencies is None:
    #             continue
    #         spectra_arr = np.vstack(spectra_list)
    #         avg = np.mean(spectra_arr, axis=0)
    #         high = np.max(spectra_arr, axis=0)
    #         low = np.min(spectra_arr, axis=0)
            
            # plt.figure()
            # plt.plot(frequencies, avg, label="Average")
            # plt.plot(frequencies, high, linestyle="--", label="Highest")
            # plt.plot(frequencies, low, linestyle=":", label="Lowest")
            # plt.title(f"Hot Calibration Summary: {folder}")
            # plt.xlabel("Frequency")
            # plt.ylabel("Intensity")
            # plt.legend()
            # plot_path = os.path.join(folder_path, "matplotlib_summary_plot.png")
            # plt.show()
            # plt.close()

            # Link each elevation's cold calibration with its corresponding hot calibration,
            # assuming that the sorted order of hot calibration folders (by modification time)
            # corresponds to increasing elevation (e.g. 0th = "30deg", 1st = "35deg", etc.)
            #
            # First, build a sorted list of unique cold elevations (numeric ascending order).
    def extract_numeric_elev(elev_str):
        try:
            return int(elev_str.lower().replace("deg", "").strip())
        except Exception:
            return float('inf')

    # New: Pair cold and hot calibrations using log times instead of angle-only matching.
    import datetime  # if not already imported
    try:
        log_df = pd.read_csv("/mnt/ssd/Projects/MRT/log.txt", parse_dates=["start_datetime", "end_datetime"])
    except Exception as e:
        print(f"Failed to read log file: {e}")
        return

    hot_log = log_df[log_df['observation_type'] == "HOT_CALIBRATION"]
    # print("Hot calibration log entries:")
    # Build a dictionary from folder times extracted from folder names
    output_base = "/mnt/ssd/Projects/MRT/Output"
    hot_folder_dict = {}
    for folder in os.listdir(output_base):
        if folder.startswith("HOT_"):
            parts = folder.split('_')
            # Expect folder format: HOT_%Y%m%d_%H%M%S_%Y%m%d_%H%M%S
            if len(parts) >= 5:
                folder_start_str = parts[1] + "_" + parts[2]
                folder_end_str = parts[3] + "_" + parts[4]
                hot_folder_dict[(folder_start_str, folder_end_str)] = os.path.join(output_base, folder)

    for idx, row in hot_log.iterrows():
        log_start = row["start_datetime"]
        log_end = row["end_datetime"]
        log_angle = int(row["angle"])
        start_str = log_start.strftime("%Y%m%d_%H%M%S")
        end_str = log_end.strftime("%Y%m%d_%H%M%S")
        key = (start_str, end_str)
        # if idx <= 2*(len(hot_folder_dict) -5):
        #     print(f"Skipping hot folder {idx} for log entry {start_str}-{end_str} with angle {log_angle}")
        #     continue
        if key not in hot_folder_dict:
            print(f"No corresponding hot folder for log entry with times {start_str} {end_str}")
            continue
        hot_folder = hot_folder_dict[key]
        elev_label = f"{log_angle}deg"
        # if not (int(log_angle) == 110 or int(log_angle) == 105):
        #     print(f"Skipping hot folder {idx} for log entry {start_str}-{end_str} with angle {log_angle}")
        #     continue
        print(f"Linking log entry {start_str}-{end_str} and angle {elev_label} with hot folder {hot_folder}")
        # Filter cold calibration data by matching the numeric elevation from log_angle.
        drift_scan_subset = merged[merged['elevation'].apply(lambda elev: extract_numeric_elev(elev) == log_angle)]
        if drift_scan_subset.empty:
            print(f"No data for elevation {elev_label}")
            continue

        avg_freq_list, avg_data_list, min_data_list, max_data_list = average_csv_data(drift_scan_subset['file_x'].tolist())
        target, target_ra, target_dec = find_max_abs_galactic(drift_scan_subset)
        filtered_cold = filter_ra_dec(drift_scan_subset, target_ra, target_dec, window=5.0)
        cold_file_list = filtered_cold['file_x'].tolist() if 'file_x' in filtered_cold.columns else filtered_cold['file'].tolist()
        cold_freq, cold_avg, cold_min, cold_max = average_csv_data(cold_file_list)
        if cold_freq is None:
            print(f"Elevation {elev_label}: No cold CSV data loaded.")
            continue

        hot_files = glob.glob(os.path.join(hot_folder, "*_spectrum.csv"))
        if not hot_files:
            print(f"No hot CSV files found in {hot_folder}")
            continue
        hot_files = sorted(hot_files, key=os.path.getmtime)
        spectra_list = []
        frequencies = None
        for file in hot_files:
            try:
                data = pd.read_csv(file, header=None)
                if frequencies is None:
                    frequencies = data.iloc[:, 0].values
                intensities = data.iloc[:, 1].values
                spectra_list.append(intensities)
            except Exception as e:
                print(f"Error loading {file}: {e}")
        if not spectra_list or frequencies is None:
            print(f"Elevation {elev_label}: No hot calibration data loaded.")
            continue
        spectra_arr = np.vstack(spectra_list)
        hot_avg = np.mean(spectra_arr, axis=0)
        hot_high = np.max(spectra_arr, axis=0)
        hot_low = np.min(spectra_arr, axis=0)

        t_cold = 10
        t_hot = 300
        gain = (hot_avg - cold_avg) / (t_hot - t_cold)
        gain[np.isnan(gain)] = 0.0
        gain[np.isinf(gain)] = 0.0
        t_sys = (t_hot * cold_avg - t_cold * hot_avg) / (hot_avg - cold_avg)
        indices = (frequencies >= 1420) & (frequencies <= 1421)
        if indices.any():
            gain_average = np.mean(gain[indices])
            t_sys_average = np.mean(t_sys[indices])
            cold_avg_average = np.mean(cold_avg[indices])
            hot_avg_average = np.mean(hot_avg[indices])
            scale_factor = (cold_avg_average - hot_avg_average) / (t_sys_average - t_cold)
            print(f"Average Gain for Elevation {elev_label}: {gain_average}")
            print(f"Average T_sys for Elevation {elev_label}: {t_sys_average}")
        else:
            gain_average = np.nan
            t_sys_average = np.nan
            print(f"No valid frequency range for elevation {elev_label}.")

        plt.figure(figsize=(8, 6))
        plt.plot(avg_freq_list, avg_data_list, label=f"{elev_label} Average Data", color="black")
        plt.plot(avg_freq_list, min_data_list, linestyle="--", label=f"{elev_label} Minimum Data", color="black")
        plt.plot(avg_freq_list, max_data_list, linestyle=":", label=f"{elev_label} Maximum Data", color="black")
        plt.plot(cold_freq, cold_avg, label=f"{elev_label} Cold Cal. Average", color="blue")
        plt.plot(cold_freq, cold_max, linestyle="--", label=f"{elev_label} Cold Cal. Maximum", color="blue")
        plt.plot(cold_freq, cold_min, linestyle=":", label=f"{elev_label} Cold Cal. Minimum", color="blue")
        plt.plot(frequencies, hot_avg, label=f"{elev_label} Hot Cal. Average", color="red")
        plt.plot(frequencies, hot_high, linestyle="--", label=f"{elev_label} Hot Cal. Maximum", color="red")
        plt.plot(frequencies, hot_low, linestyle=":", label=f"{elev_label} Hot Cal. Minimum", color="red")
        # plt.plot(frequencies, t_sys, label=f"T_sys for {elev_label}", color="purple")
        # plt.axhline(y=t_sys_average, color='purple', linestyle='--', label=f"Average T_sys: {t_sys_average:.2f}")
        plt.xlabel("Frequency")
        plt.ylabel("Intensity")
        plt.xlim(1420, 1421)
        plt.title(f"Linked Calibration for {elev_label}")
        plt.legend()
        # plt.show()
        plt.savefig(os.path.join(output_base, f"calibration_summary_{elev_label}.png"))


        calibrated_signals = []  # new list to store intensity curves
        for file in drift_scan_subset['file_x'].tolist():
            # Load the original signal data.
            if not os.path.exists(file):
                # print(f"File not found: {file}")
                continue
            data = pd.read_csv(file, header=None)
            # Compute calibrated intensity using offset so that p equals cold p at t_cold.
            unshifted = data.iloc[:, 1] 
            shifted = unshifted * (np.median(cold_avg) / np.median(unshifted))
            calibrated_intensity = (shifted / gain_average) - t_sys_average
            calibrated_data = pd.DataFrame({0: data.iloc[:, 0], 1: calibrated_intensity})
            
            # Retrieve corresponding calibration metadata from drift_scan_subset.
            
            row_sel = drift_scan_subset[drift_scan_subset['file_x'] == file] if 'file_x' in drift_scan_subset.columns else drift_scan_subset[drift_scan_subset['file'] == file]
            if not row_sel.empty:
                row = row_sel.iloc[0]
                timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime(os.path.getmtime(file)))
                # Format numerical values to two decimals.
                file_label = f"{timestamp}_{row['l']:.2f}_{row['b']:.2f}_{row['elevation']}"
            else:
                timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime(os.path.getmtime(file)))
                file_label = f"{timestamp}_unknown_unknown_unknown"
            
            # Create the output folder for this elevation.
            out_folder = os.path.join("/mnt/ssd/Projects/MRT/Calibrated", str(elev_label))
            os.makedirs(out_folder, exist_ok=True)
            out_path = os.path.join(out_folder, file_label + ".csv")
            # if os.path.exists(out_path):
            #     continue
            calibrated_data.to_csv(out_path, header=False, index=False)
            # print(f"Calibrated signal saved to: {out_path}")
            calibrated_signals.append(calibrated_data.iloc[:, 1].values)
        # Compute average calibrated intensity across all files.
        calib_array = np.vstack(calibrated_signals)
        calibrated_intensity_average = np.mean(calib_array, axis=0)
        calibrated_intensity_min = np.min(calib_array, axis=0)
        calibrated_intensity_max = np.max(calib_array, axis=0)
        # calibrated_intensity_average = np.mean(np.vstack(calibrated_signals), axis=0)

        plt.figure(figsize=(8, 6))
        plt.plot(frequencies, calibrated_intensity_average, label=f"Calibrated Average for Elevation {elev_label}", color="purple")
        plt.plot(frequencies, calibrated_intensity_min, linestyle="--", label=f"Calibrated Min for Elevation {elev_label}", color="purple")
        plt.plot(frequencies, calibrated_intensity_max, linestyle=":", label=f"Calibrated Max for Elevation {elev_label}", color="purple")
        plt.xlabel("Frequency")
        plt.ylabel("Calibrated Intensity")
        plt.xlim(1420, 1421)
        # plt.ylim(0,30)
        
        plt.title(f"Calibrated Signal for Elevation {elev_label}")
        plt.legend()
        # plt.show()
        plt.savefig(os.path.join(output_base, f"calibrated_signal_{elev_label}.png"))




if __name__ == "__main__":
    main()