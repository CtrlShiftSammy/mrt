import numpy as np
import matplotlib.pyplot as plt

def plot_spiral_arm(a0, pitch_deg, theta_start, theta_end, theta_step=0.01):
    i = np.radians(pitch_deg)  # convert pitch angle to radians
    theta = np.arange(theta_start, theta_end, theta_step)
    
    # Calculate radial distance R for each theta
    R = a0 * np.exp((theta) * np.tan(i))
    
    # Original Cartesian coordinates
    X_old = R * np.cos(theta)
    Y_old = R * np.sin(theta)
    
    # Transform coordinates: Sun along +Y, previous -Y axis becomes +X
    X_new = -Y_old
    Y_new = X_old
    
    return X_new, Y_new

# Example parameters for an arm (use real values from paper)
a0 = 5.493  # kpc - example for Scutum-Centaurus arm
pitch_deg = 12.04  # degrees

# Range of azimuth angles to plot, in radians
theta_start = -np.pi
theta_end = np.pi

X, Y = plot_spiral_arm(a0, pitch_deg, theta_start, theta_end)

plt.figure(figsize=(8,8))
plt.plot(X, Y, label='Scutum-Centaurus Arm')
plt.scatter(0, 0, color='black', marker='+', s=100, label='Galactic Center')
plt.scatter(0, 8.15, color='yellow', label='Sun')  # Sun now at (0, +8.15) kpc
plt.xlabel('X (kpc)')
plt.ylabel('Y (kpc)')
plt.title('Milky Way Spiral Arm with Sun along +Y axis')
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()
