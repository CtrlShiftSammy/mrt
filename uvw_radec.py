from astropy.coordinates import SkyCoord, CartesianRepresentation, Galactic
import astropy.units as u
import numpy as np
from tqdm import tqdm
# Input UVW (Schönrich+2009), km/s
# U positive toward Galactic centre, V positive along Galactic rotation, W positive toward NGP
U = 11.1 #* u.km/u.s
V = 12.24 #* u.km/u.s
W = 7.25 #* u.km/u.s

# U = 10.0 #* u.km/u.s
# V = 5.25 #* u.km/u.s
# W = 7.17 #* u.km/u.s

sigma_U = 0.75
sigma_V = 0.47
sigma_W = 0.37

# Number of Monte Carlo samples
N = 100000

# Generate UVW realizations assuming Gaussian errors
U_samples = np.random.normal(U, sigma_U, N)
V_samples = np.random.normal(V, sigma_V, N)
W_samples = np.random.normal(W, sigma_W, N)

# Convert each to RA/Dec using Astropy
ra_samples = []
dec_samples = []
speed_samples = []

for u_i, v_i, w_i in tqdm(zip(U_samples, V_samples, W_samples), total=N):
    v_gal = CartesianRepresentation(x=u_i*u.km/u.s, y=v_i*u.km/u.s, z=w_i*u.km/u.s)
    coord_gal = SkyCoord(v_gal, frame=Galactic)
    coord_eq = coord_gal.transform_to('icrs')
    ra_samples.append(coord_eq.ra.deg)
    dec_samples.append(coord_eq.dec.deg)
    speed_samples.append(np.sqrt(u_i**2 + v_i**2 + w_i**2))

ra_samples = np.array(ra_samples)
dec_samples = np.array(dec_samples)
speed_samples = np.array(speed_samples)

# Compute mean and standard deviation
ra_mean, ra_std = np.mean(ra_samples), np.std(ra_samples)
dec_mean, dec_std = np.mean(dec_samples), np.std(dec_samples)
speed_mean, speed_std = np.mean(speed_samples), np.std(speed_samples)

print(f"Total speed |v| = {speed_mean:.3f} ± {speed_std:.3f} km/s")
print(f"RA (deg) = {ra_mean:.6f} ± {ra_std:.6f}")
print(f"Dec (deg) = {dec_mean:.6f} ± {dec_std:.6f}")
