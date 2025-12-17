# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.optimize import newton, brentq
# import scienceplots
# plt.style.use('science')
# plt.rcParams['text.usetex'] = False


# # ====== USER PARAMETERS ======
# DATA_FILE = "glat0_gaussians.csv"  # your CSV of Gaussian fits
# R0   = 8.178    # Sun–Galactic Center distance [kpc]
# V0   = 231.0  # Solar circular speed [km/s]
# AMP_THRESH = 0.1  # only plot Gaussians with amplitude above this

# # ====== 1. LOAD YOUR GAUSSIAN DATA ======
# # Expect columns: 'gl_bin_start', 'gl_bin_end', 'velocity', 'amplitude'
# df = pd.read_csv(DATA_FILE)

# # ====== 2. PREPARE LONGITUDE & SELECT PEAKS ======
# # Compute bin centers in degrees & radians
# df['l_deg'] = (df.gl_bin_start + df.gl_bin_end) / 2.0
# df['l_rad'] = np.deg2rad(df['l_deg'])

# # Optionally filter out weak Gaussians
# df = df[df['amplitude'] >= AMP_THRESH]

# # ====== 3. DEFINE ROTATION CURVE MODEL V(R) ======
# # # Here we assume a flat rotation curve: V(R) = V0
# # def V_of_R(R):
# #     beta = -0.1
# #     return V0 #* (R/R0)**beta

# # ====== 4. SOLVE FOR GALACTOCENTRIC RADIUS FROM v_los ======
# # Line-of-sight velocity formula for circular rotation:
# #   v_los = [V(R) * (R0/R) - V0] * sin(l)
# # We invert that for R numerically for each v_los, l.
# # def solve_R(v_los, l_rad):
# #     # Avoid ill-conditioned cases near l=0 or l=180 deg
# #     if np.abs(np.sin(l_rad)) < 1e-3:
# #         return np.nan
# #     def f(R):
# #         return (V_of_R(R) * (R0/R) - V0) * np.sin(l_rad) - v_los
# #     # initial guess: tangent-point radius or R0
# #     R_init = R0 * np.sin(l_rad) if (0 < l_rad < np.pi/2) else R0
# #     try:
# #         return newton(f, R_init, tol=1e-4, maxiter=20)
# #     except Exception:
# #         return np.nan


# # SIN_SMALL = 5e-3        # increase to ~1e-2 or 5e-2 if you want a wider ignore zone
# # R_MAX     = 25.0        # clamp outer search to a physically reasonable value (kpc)
# # NEAR180_DEG = 0.0       # alternative: ignore +/- this many degrees around 180

# # def solve_R(v_los, l_rad, R0=R0):
# #     s = np.sin(l_rad)
# #     l_deg = np.rad2deg(l_rad)

# #     # 1) treat the region near l=0 or l=180 as unconstrainable
# #     if (np.abs(s) < SIN_SMALL) or (np.abs(l_deg - 180.0) < NEAR180_DEG) or (np.abs(l_deg) < 1e-6):
# #         # LOS velocity gives almost no radial constraint here -> return NaN
# #         return np.nan

# #     def f(R):
# #         return (V_of_R(R) * (R0 / R) - V0) * s - v_los

# #     outer = (l_deg > 90.0) and (l_deg < 270.0)
# #     R_lo = R0 + 1e-4 if outer else 0.1
# #     R_hi = R_MAX

# #     # safe quick eval
# #     try:
# #         f_lo = f(R_lo); f_hi = f(R_hi)
# #     except Exception:
# #         return np.nan

# #     if np.isclose(f_lo, 0.0, atol=1e-8): return R_lo
# #     if np.isclose(f_hi, 0.0, atol=1e-8): return R_hi

# #     # bracketed root search (robust)
# #     if f_lo * f_hi < 0:
# #         try:
# #             return brentq(f, R_lo, R_hi, xtol=1e-4, maxiter=200)
# #         except Exception:
# #             return np.nan

# #     # scan for a sign change on a denser grid within physically plausible range
# #     Rs = np.linspace(R_lo, R_hi, 500)
# #     vals = (V_of_R(Rs) * (R0 / Rs) - V0) * s - v_los
# #     idx = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
# #     if idx.size:
# #         i = idx[0]
# #         try:
# #             return brentq(f, Rs[i], Rs[i+1], xtol=1e-4, maxiter=200)
# #         except Exception:
# #             return np.nan

# #     return np.nan
# # # Compute R for each row
# # df['R_kpc'] = df.apply(lambda row: solve_R(row.velocity, row.l_rad), axis=1)

# # # Remove rows where R_kpc could not be determined
# # df = df[df['R_kpc'].notna()]

# # ====== 5. COMPUTE HELIOCENTRIC DISTANCE d ======
# # Geometry: R^2 = R0^2 + d^2 - 2 R0 d cos l  =>  solve quadratic for d
# #   d = R0 cos l ± sqrt(R^2 - (R0 sin l)^2)
# # cosl = np.cos(df['l_rad'])
# # sinl = np.sin(df['l_rad'])
# # under_sqrt = df['R_kpc']**2 - (R0 * sinl)**2
# # choose the NEAR solution: d = R0*cos(l) - sqrt(...)
# # df['d_kpc'] = R0 * cosl - np.sqrt(np.clip(under_sqrt, 0, None))

# # ====== 6. CONVERT TO GALACTIC PLANE XY COORDS ======
# # Define Sun at (x,y) = (0, 0), GC at (x,y) = (R0, 0)
# # Then for a point at (d, l):
# #   x = R0 - d * cos(l)
# #   y = d * sin(l)
# # df['x_kpc'] = R0 - df['d_kpc'] * cosl
# # df['y_kpc'] = df['d_kpc'] * sinl

# # df['x_kpc'] = df['d_kpc'] * np.sin(df['l_rad'])
# # df['y_kpc'] = df['d_kpc'] * np.cos(df['l_rad'])
# # df['x_kpc'] = df['R_kpc'] * np.cos(df['l_rad'])
# # df['y_kpc'] = df['R_kpc'] * np.sin(df['l_rad'])

# def solve_r_and_theta(v_los, l_rad, R0=R0, V0=V0):
#     r = R0 * V0 / ((v_los / np.sin(l_rad)) + V0)
#     theta = np.pi - l_rad - np.arcsin((R0 * np.sin(l_rad)) / r)
#     return r, theta

# df[['R_kpc', 'theta_rad']] = df.apply(lambda row: solve_r_and_theta(row.velocity, row.l_rad), axis=1, result_type='expand')

# df['x_kpc'] = df['R_kpc'] * np.sin(df['theta_rad'])
# df['y_kpc'] = df['R_kpc'] * np.cos(df['theta_rad'])



# # ====== 7. PLOT SPIRAL-ARM POINTS ======
# plt.figure(figsize=(8,8))
# plt.scatter(df['x_kpc'], df['y_kpc'], s=10, alpha=0.7)

# # Draw a circle of radius R0 centered at (0, 0)
# circle = plt.Circle((0, 0), R0, color='orange', fill=False, linestyle='--', linewidth=1.5, label=f'R0 = {R0} kpc')
# plt.gca().add_patch(circle)

# # draw radial lines every 5 degrees centered on the Sun (0,0) and the Galactic center (R0,0)
# angles = np.deg2rad(np.arange(0, 360, 5))
# L = 50.0  # half-length of each line (kpc)

# # for (cx, cy), color, linestyle in [((0.0, 0.0), 'gray', ':'), ((R0, 0.0), 'red', '--')]:
# for (cx, cy), color, linestyle in [((0.0, R0), 'gray', ':'), ((0, 0), 'red', '--')]:
#     for ang in angles:
#         x1 = cx + L * np.cos(ang)
#         y1 = cy + L * np.sin(ang)
#         x2 = cx - L * np.cos(ang)
#         y2 = cy - L * np.sin(ang)
#         plt.plot([x1, x2], [y1, y2], color=color, linestyle=linestyle, linewidth=0.6, alpha=0.6)

# # # mark the Sun and Galactic center
# # plt.scatter([0, R0], [0, 0], c=['k', 'r'], s=30)
# # plt.text(0, 0, ' Sun', fontsize=8, va='bottom', ha='left')
# # plt.text(R0, 0, ' GC', fontsize=8, va='bottom', ha='left')

# try:
#     outname = DATA_FILE.rsplit('.', 1)[0] + '_with_R_xy.csv'
# except Exception:
#     outname = 'gaussians_with_coords.csv'
# df.to_csv(outname, index=False)
# print(f"DataFrame saved to {outname}")

# plt.xlabel('x (kpc; toward Galactic Center)')
# plt.ylabel('y (kpc; direction of Galactic rotation)')
# plt.title('Spiral-Arm Tracers from Velocity-Space Gaussians')
# plt.axis('equal')
# plt.grid(True)
# plt.tight_layout()
# plt.xlim(-20, 20)
# plt.ylim(-15, 20)

# plt.show()
