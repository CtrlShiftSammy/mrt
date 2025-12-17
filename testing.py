def ps_run_glat0_mode():
    import glob  # ensure glob is imported locally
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

    for gl in range(-180, 180, 5):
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
        window = 15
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

        # --- NEW: declination-grouped processing and RFI cleaning per group ---
        dec_bin_width = 5.0
        # Map file -> dec from df_subset (fallback if parsing fails)
        file_to_dec = {row["file"]: row["dec"] for _, row in df_subset.iterrows()}

        # Build declination groups
        dec_groups = {}
        for f in matching_files:
            dec_val = file_to_dec.get(f, None)
            if dec_val is None or not np.isfinite(dec_val):
                continue
            dec_bin = float(np.floor(dec_val / dec_bin_width) * dec_bin_width)
            dec_groups.setdefault(dec_bin, []).append(f)

        # Per-group per-file velocities/intensities
        group_x, group_y = {}, {}
        for dec_bin, files_list in dec_groups.items():
            xs, ys = [], []
            for file in files_list:
                x_data, y_data = extract_per_file_velocity_and_intensity(file)
                if x_data is None or y_data is None:
                    continue
                xs.append(x_data)
                ys.append(y_data)
            if xs:
                group_x[dec_bin] = xs
                group_y[dec_bin] = ys

        if not group_x:
            print(f"No valid spectra in any declination group for GL {gl}. Skipping.")
            continue

        # Common velocity grid across all groups
        all_x_arrays = [arr for xs in group_x.values() for arr in xs]
        common_v = make_common_velocity_grid(all_x_arrays, npoints=500)
        if common_v is None or common_v.size < 10:
            print(f"Skipping GL {gl}: insufficient common velocity grid.")
            continue

        # Interpolate, average in each dec group, run RFI cleaning
        group_cleaned = {}
        group_nfiles = {}
        group_meta = {}
        for dec_bin in sorted(group_x.keys()):
            avg_y, n_spec = stack_and_interp(group_x[dec_bin], group_y[dec_bin], common_v)
            if avg_y is None or n_spec == 0:
                continue
            cleaned_y, meta = process_group_spectrum(common_v, avg_y, gl, dec_bin, save_plots=True)
            group_cleaned[dec_bin] = cleaned_y
            group_nfiles[dec_bin] = n_spec
            meta["dec_bin"] = dec_bin
            meta["n_files"] = n_spec
            group_meta[dec_bin] = meta
            print(f"GL {gl}, dec bin {dec_bin}: used {n_spec} spectra.")

        if not group_cleaned:
            print(f"No valid cleaned group spectra for GL {gl}. Skipping.")
            continue

        # Weighted average across declination groups (weights = n_files)
        cleaned_list = [group_cleaned[d] for d in sorted(group_cleaned.keys())]
        weights = np.array([group_nfiles[d] for d in sorted(group_cleaned.keys())], dtype=float)
        if weights.sum() <= 0:
            print(f"Skipping GL {gl}: zero weights after grouping.")
            continue
        final_avg_y = np.average(np.vstack(cleaned_list), axis=0, weights=weights)

        # --- From here on, reuse existing final fitting code but replace avg_y with final_avg_y ---
        # --- Baseline models (unchanged) ---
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

        # Initial guesses (unchanged, but use final_avg_y)
        baseline_guess = np.median(final_avg_y)
        m_guess = 0.0
        c_guess = baseline_guess
        n_gauss = 4
        initial_params = []
        if 0 <= gl < 5:
            cen_guess_array = [-30, 0, 0, 0]
        elif 5 <= gl < 10:
            cen_guess_array = np.linspace(-30, 30, n_gauss)
        elif 10 <= gl < 15:
            cen_guess_array = [-27, 5, 25, 45]
        elif 15 <= gl < 20:
            cen_guess_array = np.linspace(-20, 100, n_gauss)
        elif 20 <= gl < 25:
            cen_guess_array = [-25, 44, 40, 95]
        elif 25 <= gl < 30:
            cen_guess_array = [-25, 44, 70, 95]
        elif 30 <= gl < 35:
            cen_guess_array = [-30, 6, 40, 95]
        elif 35 <= gl < 40:
            cen_guess_array = [-30, 6, 40, 95]
        elif 40 <= gl < 45:
            cen_guess_array = [-45, 7, 35, 60]
        elif 45 <= gl < 50:
            cen_guess_array = [-45, 7, 35, 60]
        elif 50 <= gl < 55:
            cen_guess_array = [-52, 8, 31, 56]
        elif 55 <= gl < 60:
            cen_guess_array = [-52, -100, 31, 56]
        elif 60 <= gl < 65:
            cen_guess_array = [-80, -30, 7, 30]
        elif 65 <= gl < 70:
            cen_guess_array = [-80, -30, 7, 30]
        elif 70 <= gl < 75:
            cen_guess_array = [-67, -22, 4, 28]
        elif 75 <= gl < 80:
            cen_guess_array = [-67, -22, 4, 0]
        elif 80 <= gl < 85:
            cen_guess_array = [-72, -42, 2, 0]
        elif 85 <= gl < 90:
            cen_guess_array = [-72, -42, 2, -100]
        elif 90 <= gl < 95:
            cen_guess_array = [-78, -48, -5, 10]
        elif 95 <= gl < 100:
            cen_guess_array = [0, -10, -50, -100]
        elif 100 <= gl < 105:
            cen_guess_array = [0, -10, -50, -100]
        elif 105 <= gl < 110:
            cen_guess_array = [0, -10, -50, -100]
        elif 110 <= gl < 115:
            cen_guess_array = [0, -10, -50, -100]
        elif 115 <= gl < 120:
            cen_guess_array = [0, -10, -50, -100]
        elif 120 <= gl < 125:
            cen_guess_array = [0, -10, -50, -100]
        elif 125 <= gl < 130:
            cen_guess_array = [0, -10, -50, -100]
        elif 130 <= gl < 135:
            cen_guess_array = [0, -10, -50, -100]
        elif 135 <= gl < 140:
            cen_guess_array = [0, -10, -50, -100]
        elif 140 <= gl < 145:
            cen_guess_array = [0, -10, -50, -100]
        elif 145 <= gl < 150:
            cen_guess_array = [0, -10, -50, -100]
        elif 150 <= gl < 155:
            cen_guess_array = [0, -10, -50, -100]
        elif 155 <= gl < 160:
            cen_guess_array = [0, -10, -50, -100]
        elif 160 <= gl < 165:
            cen_guess_array = [0, -10, -50, -100]
        elif 165 <= gl < 170:
            cen_guess_array = [0, -10, -50, -100]
        elif 170 <= gl < 175:
            cen_guess_array = [0, -10, -50, -100]
        elif 175 <= gl <= 180:
            cen_guess_array = [0, -10, -50, -100]
        else:
            cen_guess_array = np.linspace(-30, 60, n_gauss)

        for i in range(n_gauss):
            A_guess = final_avg_y.max() - baseline_guess
            cen_guess = cen_guess_array[i]
            sig_guess = 10.0
            initial_params.extend([A_guess, cen_guess, sig_guess])

        # Start overlay figure for this GL
        plt.figure(figsize=(15, 15))
        # Plot each dec-group cleaned spectrum
        first_label = True
        for dec_bin in sorted(group_cleaned.keys()):
            plt.plot(
                common_v, group_cleaned[dec_bin],
                color="gray", alpha=0.25, linewidth=1,
                label="Dec-group (cleaned)" if first_label else None
            )
            first_label = False

        sigma_lower_bound = 5
        sigma_upper_bound = 13

        if gl >= 50:
            p0_linear = [m_guess, c_guess] + initial_params
            n_comp = (len(p0_linear) - 2) // 3
            lower_bounds_linear = [-np.inf, -np.inf] + [1, -100, sigma_lower_bound] * n_comp
            upper_bounds_linear = [np.inf, np.inf] + [np.inf, 110, sigma_upper_bound] * n_comp

            try:
                popt_linear, _ = curve_fit(
                    multi_gauss_linear, common_v, final_avg_y, p0=p0_linear,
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

            # Plot weighted average and best fit
            plt.plot(common_v, final_avg_y, "r-", linewidth=2, label="Weighted average")
            plt.plot(common_v, best_fit, "k--", label="Final fit")

            # Plot individual Gaussian components
            n_comp = len(gauss_params) // 3
            for i in range(n_comp):
                A = gauss_params[i * 3]
                cen = gauss_params[i * 3 + 1]
                sig = gauss_params[i * 3 + 2]
                comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)

            # Print fitted parameters and record results
            print(f"Fitted parameters for GL {gl}:")
            print(f"Linear baseline params: m={popt_linear[0]:.3f}, c={popt_linear[1]:.3f}")
            for i in range(n_comp):
                A = gauss_params[i * 3]
                cen = gauss_params[i * 3 + 1]
                sig = gauss_params[i * 3 + 2]
                print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")
                glat0_results.append({
                    "gl_bin_start": gl,
                    "gl_bin_end": gl+5,
                    "baseline_type": "linear",
                    "component": i+1,
                    "amplitude": A,
                    "velocity": cen,
                    "sigma": sig,
                    "n_groups": int(len(group_cleaned)),
                    "total_files": int(weights.sum())
                })
        else:
            # Exponential baseline branch (unchanged logic; use final_avg_y)
            c_guess = 10
            a_guess = float(np.max(final_avg_y) - c_guess)
            b_guess = 0.05
            v0_guess = 100
            p0_exp = [c_guess, a_guess, b_guess, v0_guess] + initial_params

            n_comp_exp = (len(p0_exp) - 4) // 3
            lower_bounds_exp = [-np.inf, 0, 0, -200] + [1, -110, sigma_lower_bound] * n_comp_exp
            upper_bounds_exp = [100, np.inf, 10, 200] + [np.inf, 110, sigma_upper_bound] * n_comp_exp

            fit_y = np.nan_to_num(final_avg_y, nan=0.0, posinf=0.0, neginf=0.0)
            try:
                popt_exp, _ = curve_fit(
                    multi_gauss_exp, common_v, fit_y, p0=p0_exp,
                    bounds=(lower_bounds_exp, upper_bounds_exp), maxfev=20000
                )
                if not np.all(np.isfinite(popt_exp)):
                    print("Warning: Exponential fit produced non-finite parameters, using initial guess.")
                    popt_exp = p0_exp
            except Exception:
                popt_exp = p0_exp

            fit_exp = multi_gauss_exp(common_v, *popt_exp)
            exp_base = exp_baseline(common_v, *popt_exp[:4])

            gauss_params = popt_exp[4:]
            n_comp = len(gauss_params) // 3

            # Plot weighted average and best fit
            plt.plot(common_v, final_avg_y, "r-", linewidth=2, label="Weighted average")
            plt.plot(common_v, fit_exp, "k--", label="Final fit")
            if gl >= 0:
                for i in range(n_comp):
                    A = gauss_params[i * 3]
                    cen = gauss_params[i * 3 + 1]
                    sig = gauss_params[i * 3 + 2]
                    comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                    plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)

            print(f"Fitted parameters for GL {gl}:")
            print(f"Exponential baseline params: c={popt_exp[0]:.3f}, a={popt_exp[1]:.3f}, b={popt_exp[2]:.3f}, v0={popt_exp[3]:.3f}")
            for i in range(n_comp):
                A = gauss_params[i * 3]
                cen = gauss_params[i * 3 + 1]
                sig = gauss_params[i * 3 + 2]
                print(f"Component {i+1} -> Amplitude: {A:.3f}, Center: {cen:.3f}, Sigma: {sig:.3f}")
                glat0_results.append({
                    "gl_bin_start": gl,
                    "gl_bin_end": gl+5,
                    "baseline_type": "exp",
                    "component": i+1,
                    "amplitude": A,
                    "velocity": cen,
                    "sigma": sig,
                    "n_groups": int(len(group_cleaned)),
                    "total_files": int(weights.sum())
                })

        plt.xlabel("Velocity LSR (km/s)")
        plt.legend(fontsize="small", loc="upper right")
        plt.ylabel("Temperature (K)")
        plt.title(f"Galactic Longitude {gl if gl>0 else 360+gl} to {gl+5 if gl>0 else 365+gl}")
        overlay_dir = "b0_plots"
        os.makedirs(overlay_dir, exist_ok=True)
        out_filename = os.path.join(overlay_dir, f"overlay_gl_{gl}_{gl+5}.png")
        plt.savefig(out_filename)
        plt.close()
        print(f"Saved plot for GL {gl} to {gl+5} as {out_filename}")

    # --- Add: Save all Gaussian fit results to CSV ---
    if glat0_results:
        out_csv = "glat0_gaussians.csv"
        pd.DataFrame(glat0_results).to_csv(out_csv, index=False)
        print(f"Saved Gaussian fit parameters for all GL bins to {out_csv}")

# --- Helper functions for hierarchical averaging and RFI processing ---

def make_common_velocity_grid(list_of_x_arrays, npoints=500):
    """
    Build a common velocity grid given multiple x arrays.
    v_min = max of individual mins, v_max = min of individual maxes.
    Fallback to union if range collapses.
    """
    try:
        if not list_of_x_arrays:
            return None
        mins = [np.nanmin(x) for x in list_of_x_arrays if x is not None and np.size(x) > 0]
        maxs = [np.nanmax(x) for x in list_of_x_arrays if x is not None and np.size(x) > 0]
        if not mins or not maxs:
            return None
        v_min = np.max(mins)
        v_max = np.min(maxs)
        if not np.isfinite(v_min) or not np.isfinite(v_max):
            return None
        if v_max <= v_min:
            # Fallback to union
            v_min = np.min(mins)
            v_max = np.max(maxs)
        if v_max <= v_min:
            return None
        return np.linspace(v_min, v_max, int(npoints))
    except Exception:
        return None


def stack_and_interp(list_x, list_y, common_v):
    """
    Interpolate each (x,y) to common_v and return nanmean and count.
    """
    if not list_x or not list_y or common_v is None or np.size(common_v) == 0:
        return None, 0
    curves = []
    for x_arr, y_arr in zip(list_x, list_y):
        try:
            if x_arr is None or y_arr is None or np.size(x_arr) < 2 or np.size(y_arr) < 2:
                continue
            f = interp1d(x_arr, y_arr, bounds_error=False, fill_value="extrapolate")
            yi = f(common_v)
            curves.append(yi)
        except Exception:
            continue
    if not curves:
        return None, 0
    stacked = np.vstack(curves)
    return np.nanmean(stacked, axis=0), stacked.shape[0]


def process_group_spectrum(common_v, group_avg_y, gl, dec_bin, save_plots=True):
    """
    Run RFI mitigation (baseline + 3 Gaussians in 100±50 km/s region),
    subtract both the fitted baseline and the Gaussian components (on full common_v),
    and return cleaned_y and meta. Baseline type: linear (gl>=50) else exponential.
    Saves per-group diagnostics in RFI_gauss_by_GL{gl}.
    """
    # Region 100±50 km/s
    region_mask = (common_v >= 30) & (common_v <= 150)
    v_region = common_v[region_mask]
    y_region = group_avg_y[region_mask]

    # Shared guesses
    sigma_lower_bound = 5
    sigma_upper_bound = 13
    m_guess = 0.0
    c_guess_lin = float(np.nanmedian(y_region)) if np.size(y_region) else 0.0
    A_guess = (np.nanmax(y_region) - c_guess_lin) if np.size(y_region) else 1.0

    # Centers guess mapping (reuse existing list from main code)
    if gl == 0:
        centers_guess = [97, 114, 130]
    elif gl == 5:
        centers_guess = [100, 116, 132]
    elif gl == 10:
        centers_guess = [100, 116, 131]
    elif gl == 15:
        centers_guess = [101, 118, 134]
    elif gl == 20:
        centers_guess = [101, 118, 134]
    elif gl == 25:
        centers_guess = [102, 119, 136]
    elif gl == 30:
        centers_guess = [100, 119, 136]
    elif gl == 35:
        centers_guess = [103, 119, 136]
    elif gl == 40:
        centers_guess = [103, 118, 136]
    elif gl == 45:
        centers_guess = [104, 118, 133]
    elif gl == 50:
        centers_guess = [106, 120, 85]
    elif gl == 55:
        centers_guess = [84, 103, 118]
    elif gl == 60:
        centers_guess = [82, 100, 114]
    elif gl == 65:
        centers_guess = [78, 94, 110]
    elif gl == 70:
        centers_guess = [78, 94, 110]
    elif gl == 75:
        centers_guess = [86, 100, 106]
    elif gl == 80:
        centers_guess = [86, 98, 115]
    elif gl == 85:
        centers_guess = [95, 100, 84]
    elif gl == 90:
        centers_guess = [82, 95, 98]
    elif gl == 95:
        centers_guess = [80, 92.6, 95.6]
    elif gl == 100:
        centers_guess = [76.5, 92.5, 95]
    elif gl == 105:
        centers_guess = [74, 91, 108]
    elif gl == 110:
        centers_guess = [74, 89, 106]
    elif gl == 115:
        centers_guess = [72, 86, 56]
    elif gl == 120:
        centers_guess = [69, 85, 101]
    elif gl == 125:
        centers_guess = [66, 82, 98]
    elif gl == 130:
        centers_guess = [65, 81, 96]
    elif gl == 135:
        centers_guess = [60, 65, 78]
    elif gl == 140:
        centers_guess = [60, 65, 77]
    elif gl == 145:
        centers_guess = [58, 73, 87]
    elif gl == 150:
        centers_guess = [58, 74, 88]
    elif gl == 155:
        centers_guess = [55, 73, 87]
    elif gl == 160:
        centers_guess = [53, 58, 69]
    elif gl == 165:
        centers_guess = [53, 65, 43]
    elif gl == 170:
        centers_guess = [52, 67, 43]
    elif gl == 175:
        centers_guess = [50, 65, 32.6]
    else:
        centers_guess = np.linspace(95, 130, 3)
    sig_guess = 1.5

    # Choose baseline type by GL (consistent with final fit)
    use_linear = (gl >= 50)

    if use_linear:
        # Linear baseline + 3 Gaussians (region fit)
        p0_gauss = [m_guess, c_guess_lin]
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

        # Evaluate baseline and gaussians
        m_val, c_val = popt_gauss[0], popt_gauss[1]
        baseline_full = m_val * common_v + c_val
        gauss_vals_full = (
            popt_gauss[2] * np.exp(-((common_v - popt_gauss[3]) ** 2) / (2 * popt_gauss[4] ** 2)) +
            popt_gauss[5] * np.exp(-((common_v - popt_gauss[6]) ** 2) / (2 * popt_gauss[7] ** 2)) +
            popt_gauss[8] * np.exp(-((common_v - popt_gauss[9]) ** 2) / (2 * popt_gauss[10] ** 2))
        )
        cleaned_y = group_avg_y - (baseline_full + gauss_vals_full)

        # Save per-group diagnostics
        if save_plots:
            try:
                baseline_vals_region = m_val * v_region + c_val
                gauss_vals_region = (
                    popt_gauss[2] * np.exp(-((v_region - popt_gauss[3]) ** 2) / (2 * popt_gauss[4] ** 2)) +
                    popt_gauss[5] * np.exp(-((v_region - popt_gauss[6]) ** 2) / (2 * popt_gauss[7] ** 2)) +
                    popt_gauss[8] * np.exp(-((v_region - popt_gauss[9]) ** 2) / (2 * popt_gauss[10] ** 2))
                )
                plt.figure(figsize=(12, 12))
                plt.plot(v_region, y_region, "b-", label="Original (group)")
                plt.plot(v_region, baseline_vals_region + gauss_vals_region, "k--", label="Line + 3 Gauss Fit")
                plt.plot(common_v, cleaned_y, "r-", label="Group minus baseline + RFI Gauss")
                for i in range(3):
                    A = popt_gauss[2 + i * 3]
                    cen = popt_gauss[3 + i * 3]
                    sig = popt_gauss[4 + i * 3]
                    comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                    plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)
                plt.legend(fontsize="small", loc="upper right")
                plt.title(f"GL {gl}: Dec bin {dec_bin} RFI fit (100±50 km/s) [linear]")
                plt.xlabel("Velocity (km/s)")
                plt.ylabel("Intensity")
                rfi_dir = f"RFI_gauss_by_GL{gl}"
                os.makedirs(rfi_dir, exist_ok=True)
                plt.savefig(os.path.join(rfi_dir, f"GL{gl}_dec{dec_bin}_rfi.png"), dpi=300)
                plt.close()
            except Exception:
                plt.close()

        meta = {
            "baseline_type": "linear",
            "baseline_m": float(m_val) if np.isfinite(m_val) else None,
            "baseline_c": float(c_val) if np.isfinite(c_val) else None,
            "A1": float(popt_gauss[2]) if len(popt_gauss) > 2 else None,
            "c1": float(popt_gauss[3]) if len(popt_gauss) > 3 else None,
            "s1": float(popt_gauss[4]) if len(popt_gauss) > 4 else None,
            "A2": float(popt_gauss[5]) if len(popt_gauss) > 5 else None,
            "c2": float(popt_gauss[6]) if len(popt_gauss) > 6 else None,
            "s2": float(popt_gauss[7]) if len(popt_gauss) > 7 else None,
            "A3": float(popt_gauss[8]) if len(popt_gauss) > 8 else None,
            "c3": float(popt_gauss[9]) if len(popt_gauss) > 9 else None,
            "s3": float(popt_gauss[10]) if len(popt_gauss) > 10 else None,
            "n_components": 3
        }
        print(f"RFI (linear) for GL {gl}, dec {dec_bin}: m={meta['baseline_m']:.3f}, c={meta['baseline_c']:.3f}")
        return cleaned_y, meta

    else:
        # Exponential baseline + 3 Gaussians (region fit)
        def exp_baseline(v, c, a, b, v0):
            return c - a * np.exp(-b * (v + v0))

        # Baseline guesses (consistent with final-exp branch)
        c_guess = 10
        a_guess = float(np.nanmax(y_region) - c_guess) if np.size(y_region) else 1.0
        b_guess = 0.05
        v0_guess = 100

        # p0: [c,a,b,v0, A1,c1,s1, A2,c2,s2, A3,c3,s3]
        p0_exp3 = [c_guess, a_guess, b_guess, v0_guess]
        for cen in centers_guess:
            p0_exp3.extend([A_guess, cen, sig_guess])

        lower_bounds_exp3 = [-np.inf, 0, 0, -200] + [1, -110, sigma_lower_bound] * 3
        upper_bounds_exp3 = [100, np.inf, 10, 200] + [np.inf, 110, sigma_upper_bound] * 3

        def baseline_three_gauss_exp(v, c, a, b, v0, A1, c1, s1, A2, c2, s2, A3, c3, s3):
            return (
                exp_baseline(v, c, a, b, v0) +
                A1 * np.exp(-((v - c1) ** 2) / (2 * s1 ** 2)) +
                A2 * np.exp(-((v - c2) ** 2) / (2 * s2 ** 2)) +
                A3 * np.exp(-((v - c3) ** 2) / (2 * s3 ** 2))
            )

        try:
            popt_exp3, _ = curve_fit(
                baseline_three_gauss_exp,
                v_region, y_region, p0=p0_exp3,
                bounds=(lower_bounds_exp3, upper_bounds_exp3), maxfev=20000
            )
        except Exception:
            popt_exp3 = p0_exp3

        # Evaluate baseline and gaussians
        c_val, a_val, b_val, v0_val = popt_exp3[:4]
        exp_full = exp_baseline(common_v, c_val, a_val, b_val, v0_val)
        gauss_vals_full = (
            popt_exp3[4] * np.exp(-((common_v - popt_exp3[5]) ** 2) / (2 * popt_exp3[6] ** 2)) +
            popt_exp3[7] * np.exp(-((common_v - popt_exp3[8]) ** 2) / (2 * popt_exp3[9] ** 2)) +
            popt_exp3[10] * np.exp(-((common_v - popt_exp3[11]) ** 2) / (2 * popt_exp3[12] ** 2))
        )
        cleaned_y = group_avg_y - (exp_full + gauss_vals_full)

        # Save per-group diagnostics
        if save_plots:
            try:
                exp_region = exp_baseline(v_region, c_val, a_val, b_val, v0_val)
                gauss_vals_region = (
                    popt_exp3[4] * np.exp(-((v_region - popt_exp3[5]) ** 2) / (2 * popt_exp3[6] ** 2)) +
                    popt_exp3[7] * np.exp(-((v_region - popt_exp3[8]) ** 2) / (2 * popt_exp3[9] ** 2)) +
                    popt_exp3[10] * np.exp(-((v_region - popt_exp3[11]) ** 2) / (2 * popt_exp3[12] ** 2))
                )
                plt.figure(figsize=(12, 12))
                plt.plot(v_region, y_region, "b-", label="Original (group)")
                plt.plot(v_region, exp_region + gauss_vals_region, "k--", label="Exp + 3 Gauss Fit")
                plt.plot(common_v, cleaned_y, "r-", label="Group minus baseline + RFI Gauss")
                for i in range(3):
                    A = popt_exp3[4 + i * 3]
                    cen = popt_exp3[5 + i * 3]
                    sig = popt_exp3[6 + i * 3]
                    comp = A * np.exp(-((common_v - cen) ** 2) / (2 * sig ** 2))
                    plt.plot(common_v, comp, "g--", linewidth=1, label="Gaussian Components" if i == 0 else None)
                plt.legend(fontsize="small", loc="upper right")
                plt.title(f"GL {gl}: Dec bin {dec_bin} RFI fit (100±50 km/s) [exp]")
                plt.xlabel("Velocity (km/s)")
                plt.ylabel("Intensity")
                rfi_dir = f"RFI_gauss_by_GL{gl}"
                os.makedirs(rfi_dir, exist_ok=True)
                plt.savefig(os.path.join(rfi_dir, f"GL{gl}_dec{dec_bin}_rfi.png"), dpi=300)
                plt.close()
            except Exception:
                plt.close()

        meta = {
            "baseline_type": "exp",
            "exp_c": float(c_val),
            "exp_a": float(a_val),
            "exp_b": float(b_val),
            "exp_v0": float(v0_val),
            "A1": float(popt_exp3[4]) if len(popt_exp3) > 4 else None,
            "c1": float(popt_exp3[5]) if len(popt_exp3) > 5 else None,
            "s1": float(popt_exp3[6]) if len(popt_exp3) > 6 else None,
            "A2": float(popt_exp3[7]) if len(popt_exp3) > 7 else None,
            "c2": float(popt_exp3[8]) if len(popt_exp3) > 8 else None,
            "s2": float(popt_exp3[9]) if len(popt_exp3) > 9 else None,
            "A3": float(popt_exp3[10]) if len(popt_exp3) > 10 else None,
            "c3": float(popt_exp3[11]) if len(popt_exp3) > 11 else None,
            "s3": float(popt_exp3[12]) if len(popt_exp3) > 12 else None,
            "n_components": 3
        }
        print(f"RFI (exp) for GL {gl}, dec {dec_bin}: c={meta['exp_c']:.3f}, a={meta['exp_a']:.3f}, b={meta['exp_b']:.3f}, v0={meta['exp_v0']:.3f}")
        return cleaned_y, meta


def extract_per_file_velocity_and_intensity(file):
    """
    Extract per-file LSR-corrected velocities and masked intensities.
    Logic copied verbatim from ps_run_glat0_mode() to preserve behavior.
    """
    try:
        data = pd.read_csv(file, header=None)
    except Exception:
        return None, None
    try:
        freqs = data.iloc[:, 0].values
        intensities = data.iloc[:, 1].values
        mask = (freqs >= 1419.4) & (freqs <= 1421.4)
        if np.sum(mask) < 5:
            return None, None

        file_time_from_name = (file.split("/")[-1}).split("_")[0]
        file_time = time.strptime(file_time_from_name, "%Y%m%d%H%M%S")
        corrected_time = time.mktime(file_time) - 3600 * 5.5  # Adjust for UTC+5:30
        time_obs = Time(corrected_time, format='unix', scale='utc')
        telescope_lat = 29.865336  # degrees
        telescope_lon = 77.892629  # degrees
        location = EarthLocation(lat=telescope_lat*u.deg, lon=telescope_lon*u.deg)
        target_gal_l = file.split("_")[1]
        target_gal_b = file.split("_")[2]
        elevation_str = file.split("_")[3]
        elevation = float(elevation_str.split("deg")[0])
        target_gal_l = float(target_gal_l)
        target_gal_b = float(target_gal_b)

        target = SkyCoord(l=target_gal_l*u.deg, b=target_gal_b*u.deg, frame='galactic').icrs
        gcrs = location.get_gcrs(time_obs)
        v_obs_geocentric = gcrs.velocity.to_cartesian()
        earth_posvel = get_body_barycentric_posvel('earth', time_obs)
        v_earth_bary = earth_posvel[1].xyz.to(u.km/u.s)
        v_total_bary = v_obs_geocentric.xyz + v_earth_bary

        sun_peculiar = np.array([7.9, 11.73, 7.39]) * u.km/u.s

        def get_gal_to_icrs_matrix():
            cols = []
            for vec in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
                sc_gal = SkyCoord(CartesianRepresentation(np.array(vec) * u.pc), frame=Galactic)
                sc_icrs = sc_gal.transform_to(ICRS)
                cols.append(sc_icrs.cartesian.xyz.to(u.pc).value)
            return np.column_stack(cols)

        gal_to_icrs = get_gal_to_icrs_matrix()
        sun_pec_icrs = (gal_to_icrs @ sun_peculiar.to(u.km/u.s).value) * u.km/u.s
        v_total_LSR = v_total_bary + sun_pec_icrs

        target_icrs = target.icrs
        x = np.cos(target_icrs.dec.radian) * np.cos(target_icrs.ra.radian)
        y = np.cos(target_icrs.dec.radian) * np.sin(target_icrs.ra.radian)
        z = np.sin(target_icrs.dec.radian)
        los = np.array([x, y, z])
        v_rad_LSR = np.dot(v_total_LSR.value, los) * u.km/u.s

        rest_freq = 1420.405751768  # MHz
        c = 299792.458  # speed of light in km/s
        velocities = c * (rest_freq - freqs[mask]) / freqs[mask]
        velocities_lsr = velocities + v_rad_LSR.value  # Apply LSR correction
        x_data = velocities_lsr
        y_data = intensities[mask]
        return x_data, y_data
    except Exception:
        return None, None

