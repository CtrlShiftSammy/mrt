# REQUIREMENTS: astropy, numpy, barycorrpy (optional), astroquery (optional)
from astropy.time import Time
from astropy.coordinates import EarthLocation, SkyCoord, ICRS
import astropy.units as u
import numpy as np
corrected_time = "2025-01-24 07:11:44.000"
# 1) Recreate your Time & Location (check timezone/leapsecond)
obs_unix = Time(corrected_time, format='iso', scale='utc').unix  # convert ISO time to Unix time
t = Time(obs_unix, format='unix', scale='utc')   # keep scale='utc' initially
loc = EarthLocation(lat=29.865336*u.deg, lon=77.892629*u.deg, height=0*u.m)
# loc = EarthLocation(lat=38.43*u.deg, lon=-79.84*u.deg, height=0*u.m)

target_gal_l = 83.5
target_gal_b = 2.18
# 2) Astropy built-in radial velocity correction (barycentric & heliocentric)
target = SkyCoord(l=target_gal_l*u.deg, b=target_gal_b*u.deg, frame='galactic').icrs
# barycentric correction (gives velocity to subtract from measured radial velocity to get barycentric)
rv_corr_bary = target.radial_velocity_correction(obstime=t, location=loc, kind='barycentric')
rv_corr_helio = target.radial_velocity_correction(obstime=t, location=loc, kind='heliocentric')
print("Astropy rv_corr_bary:", rv_corr_bary.to(u.km/u.s))

# 3) Recompute components similarly to your script and compare
gcrs = loc.get_gcrs(t)
v_obs_geocentric = gcrs.velocity.to_cartesian()   # observer velocity in GCRS
# Earth barycentric posvel
from astropy.coordinates import get_body_barycentric_posvel
earth_posvel = get_body_barycentric_posvel('earth', t)
v_earth_bary = earth_posvel[1].xyz.to(u.km/u.s)

# Transform both to ICRS cartesian vectors and compare their sum to astropy's barycentric correction projection
# Convert observer velocity to ICRS if needed:
# Note: Be careful — direct transforms may be required to put vectors in same frame before adding.
print("v_obs_geocentric (km/s):", v_obs_geocentric.xyz.to(u.km/u.s))
print("v_earth_bary (km/s):", v_earth_bary)

# LOS unit vector (ICRS)
los = target.cartesian.xyz / target.cartesian.norm()
# Project your v_total_bary onto LOS
v_total_bary = v_obs_geocentric.xyz.to(u.km/u.s) + v_earth_bary  # check frames/units before adding
v_bary_along_los = np.dot(v_total_bary.value, los.value) * (u.km/u.s)
print("v_bary_along_los:", v_bary_along_los)
los_unit = target.cartesian.xyz / target.cartesian.norm()

v_bary_along_los = np.dot(v_total_bary.to(u.km/u.s).value, los_unit.value) * u.km/u.s
# v_sun_mag = 18.044 * u.km/u.s
v_sun_mag = 20 * u.km/u.s
# sun_apex = SkyCoord(ra=267.058285*u.deg, dec=23.096545*u.deg, frame='icrs')
sun_apex = SkyCoord(ra=270*u.deg, dec=30*u.deg, frame='icrs')
# sun_apex = SkyCoord(l=56*u.deg, b=23*u.deg, frame='galactic').icrs
print("Sun apex (l, b):", sun_apex.galactic.l.deg, sun_apex.galactic.b.deg)
sun_unit = sun_apex.cartesian.xyz / sun_apex.cartesian.norm()

v_sun_along_los = v_sun_mag * np.dot(sun_unit.to_value(u.one), los_unit.to_value(u.one))
print("v_sun_along_los:", v_sun_along_los)

# Compare your computed v_bary_along_los + solar peculiar (if you add it) with astropy's rv_corr_bary (signs)
print("Your total (bary along LOS + sun_pec):", (v_bary_along_los + v_sun_along_los).to(u.km/u.s))
print("Astropy radial_velocity_correction (bary):", rv_corr_bary.to(u.km/u.s))
