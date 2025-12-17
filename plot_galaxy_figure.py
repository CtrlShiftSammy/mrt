import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use('science')
plt.rcParams['text.usetex'] = False
# Set up a polar plot
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection="polar")


# Angular ticks: label as galactic longitude
ax.set_thetagrids(np.arange(0, 360, 30), 
                  labels=[str(i) for i in np.arange(0, 360, 30)])

# Make angles increase clockwise (matplotlib default is CCW)
ax.set_theta_direction(-1)
ax.set_theta_zero_location('N')   # put 0 longitude upward like in the diagram



# --- location of Sun ---
sun_theta = np.deg2rad(0)
sun_r = 8.0
ax.scatter(sun_theta, sun_r, color='red', zorder=5)
ax.annotate('The Sun', xy=(sun_theta, sun_r),
            xytext=(np.deg2rad(350), 10),
            arrowprops=dict(arrowstyle='->'),
            fontsize=25)

# --- galactic center annotation ---
gc_theta = np.deg2rad(0)
gc_r = 0
ax.scatter(gc_theta, gc_r, s=50, color='black', clip_on=False, zorder=5)
ax.annotate('Galactic\nCentre', xy=(gc_theta, gc_r),
            xytext=(np.deg2rad(-135), 1.5),
            fontsize=25)

# --- blue point ---
point_theta = np.deg2rad(75)
point_r = 6.5
ax.scatter(point_theta, point_r, color='lime', zorder=5)

# --- draw triangle ---
# Convert polar to cartesian for line drawing
sun_x = sun_r * np.cos(sun_theta)
sun_y = sun_r * np.sin(sun_theta)
gc_x = gc_r * np.cos(gc_theta)
gc_y = gc_r * np.sin(gc_theta)
point_x = point_r * np.cos(point_theta)
point_y = point_r * np.sin(point_theta)

# Draw triangle sides in cartesian, then convert back
ax.plot([gc_theta, point_theta], [gc_r, point_r], 'k--', linewidth=1.5, zorder=3, alpha=0.7)
ax.plot([point_theta, sun_theta], [point_r, sun_r], 'k--', linewidth=1.5, zorder=3, alpha=0.7)
ax.plot([sun_theta, gc_theta], [sun_r, gc_r], 'k--', linewidth=1.5, zorder=3, alpha=0.7)


mid_gc_point_theta = np.deg2rad(85)
mid_gc_point_r = (gc_r + point_r) / 2
ax.text(mid_gc_point_theta, mid_gc_point_r, 'R', fontsize=25, ha='center')


mid_point_sun_theta = (point_theta + sun_theta) / 2
mid_point_sun_r = 6.1
ax.text(mid_point_sun_theta, mid_point_sun_r, 'd', fontsize=25, ha='center')


mid_sun_gc_theta = (sun_theta + gc_theta) / 2
mid_sun_gc_r = (sun_r + gc_r) / 2

ax.text(mid_sun_gc_theta + np.deg2rad(-5), mid_sun_gc_r + 1, '$R_0$', fontsize=25, ha='center')

# --- velocity arrows from the blue point ---
# Vector from point to Sun (for direction of V(R) sin(theta + l))
vec_ps_x = -sun_x + point_x
vec_ps_y = -sun_y + point_y
# Normalize and scale for a short arrow
scale1 = 1.5 / np.hypot(vec_ps_x, vec_ps_y)
vx1 = vec_ps_x * scale1
vy1 = vec_ps_y * scale1
end1_theta = np.arctan2(point_y + vy1, point_x + vx1)
end1_r = np.hypot(point_x + vx1, point_y + vy1)
ax.annotate(r'$V(R)\,\sin(\theta+\ell)$',
            xy=(point_theta, point_r),
            xytext=(point_theta + np.deg2rad(1.5), point_r +0.6),
            textcoords='data',
            fontsize=20,
            ha='left', va='top')
ax.annotate('',
            xy=(end1_theta, end1_r),
            xytext=(point_theta, point_r),
            arrowprops=dict(arrowstyle='->', lw=3),
            zorder=4)

# Vector perpendicular to radius (tangential) for V(R)
# Tangent direction = radius angle + 90 deg (in polar-math CCW); adjust sign for our clockwise theta
perp_theta = point_theta + np.deg2rad(90)
vx2 = np.cos(perp_theta)
vy2 = np.sin(perp_theta)
scale2 = 1.5 / np.sin(np.deg2rad(75+44.82188))  # scale by sin(ℓ) to match diagram
vx2 *= scale2
vy2 *= scale2
end2_theta = np.arctan2(point_y + vy2, point_x + vx2)
end2_r = np.hypot(point_x + vx2, point_y + vy2)
ax.annotate(r'$V(R)$',
            xy=(point_theta, point_r),
            xytext=(point_theta + np.deg2rad(12), point_r -0.75),
            textcoords='data',
            fontsize=20,
            ha='left', va='bottom')
ax.annotate('',
            xy=(end2_theta, end2_r),
            xytext=(point_theta, point_r),
            arrowprops=dict(arrowstyle='->', lw=3),
            zorder=4)

# --- velocity arrows from the Sun ---
# Vector from Sun toward blue point (for direction of V0 sin l)
vec_sp_x = point_x - sun_x
vec_sp_y = point_y - sun_y
scale3 = 1.5 / np.hypot(vec_sp_x, vec_sp_y)
vs1_x = vec_sp_x * scale3
vs1_y = vec_sp_y * scale3
sun_arrow1_end_theta = np.arctan2(sun_y + vs1_y, sun_x + vs1_x)
sun_arrow1_end_r = np.hypot(sun_x + vs1_x, sun_y + vs1_y)
ax.annotate(r'$V_0\,\sin\ell$',
            xy=(sun_theta, sun_r),
            xytext=(sun_theta + np.deg2rad(18), sun_r - 0.5),
            textcoords='data',
            fontsize=20,
            ha='right', va='bottom')
ax.annotate('',
            xy=(sun_arrow1_end_theta, sun_arrow1_end_r),
            xytext=(sun_theta, sun_r),
            arrowprops=dict(arrowstyle='->', lw=3),
            zorder=4)

# Tangential vector at Sun (perpendicular to R0) for V0
sun_tan_theta = sun_theta + np.deg2rad(90)
vs2_x = np.cos(sun_tan_theta)
vs2_y = np.sin(sun_tan_theta)
scale4 = 1.5 / np.sin(np.deg2rad(75+44.82188))
vs2_x *= scale4
vs2_y *= scale4
sun_arrow2_end_theta = np.arctan2(sun_y + vs2_y, sun_x + vs2_x)
sun_arrow2_end_r = np.hypot(sun_x + vs2_x, sun_y + vs2_y)
ax.annotate(r'$V_0$',
            xy=(sun_theta, sun_r),
            xytext=(sun_theta + np.deg2rad(10), sun_r + 0.3),
            textcoords='data',
            fontsize=20,
            ha='center', va='bottom')
ax.annotate('',
            xy=(sun_arrow2_end_theta, sun_arrow2_end_r),
            xytext=(sun_theta, sun_r),
            arrowprops=dict(arrowstyle='->', lw=3),
            zorder=4)

# --- right-angle marker between V(R) and radial line ---
# Work in Cartesian around the blue point, then convert to polar
# Use the radial direction from GC to point, and the tangential direction used for V(R)
rad_dir = np.array([np.cos(point_theta), np.sin(point_theta)])
tan_dir = np.array([np.cos(perp_theta), np.sin(perp_theta)])
# Small length of the right-angle legs
angle_size = 0.3
p0 = np.array([point_x, point_y])
# Shift the starting point towards radial direction by angle_size
p0_shifted = p0 - rad_dir * angle_size
# Rotate 90 degrees anticlockwise: move corner along tangential direction instead
corner = p0_shifted + tan_dir * angle_size
leg1_end = corner - tan_dir * angle_size
leg2_end = corner + rad_dir * angle_size

# Convert to polar and plot the two short segments forming the right angle
for p_start, p_end in [(corner, leg1_end), (corner, leg2_end)]:
    r_start = np.hypot(p_start[0], p_start[1])
    th_start = np.arctan2(p_start[1], p_start[0])
    r_end = np.hypot(p_end[0], p_end[1])
    th_end = np.arctan2(p_end[1], p_end[0])
    ax.plot([th_start, th_end], [r_start, r_end], color='k', linewidth=2)

# Draw arcs for angles
# Arc at galactic center (between gc-sun line and gc-point line)
arc_theta_gc = np.linspace(0, point_theta, 50)
arc_r_gc = 1.0
ax.plot(arc_theta_gc, np.full_like(arc_theta_gc, arc_r_gc), 'k-', linewidth=1.0, zorder=4)

# Arc at the Sun (for ℓ angle)
arc_theta_sun = np.linspace(np.deg2rad(180-44.82188), np.deg2rad(180), 50)
arc_r_sun = 0.8
# Convert to cartesian coordinates
arc_x_sun = arc_r_sun * np.cos(arc_theta_sun)
arc_y_sun = arc_r_sun * np.sin(arc_theta_sun)
# Shift arc to Sun's position
arc_x_sun_shifted = arc_x_sun + sun_x
arc_y_sun_shifted = arc_y_sun + sun_y
# Convert back to polar for plotting
arc_r_sun_shifted = np.sqrt(arc_x_sun_shifted**2 + arc_y_sun_shifted**2)
arc_theta_sun_shifted = np.arctan2(arc_y_sun_shifted, arc_x_sun_shifted)
ax.plot(arc_theta_sun_shifted, arc_r_sun_shifted, 'k-', linewidth=1.0, zorder=4)

# Add angle labels
# θ angle at galactic center (between R0 and r)
theta_label_theta = np.deg2rad(35)
theta_label_r = 1.2
ax.text(theta_label_theta, theta_label_r, r'$\theta$', fontsize=25, ha='center')

# ℓ angle at Sun (between R0 and d)
ell_label_theta = np.deg2rad(3)
ell_label_r = 6.9
ax.text(ell_label_theta, ell_label_r, r'$\ell$', fontsize=25, ha='center')

# Radial axis: kpc
ax.set_rmax(8.5)
ax.set_thetamin(-5)
ax.set_thetamax(100)
ax.set_rticks([2, 4, 6, 8])
ax.set_rlabel_position(90)
ax.spines.clear()
ax.set_frame_on(False)

# Set tick label font sizes
ax.tick_params(axis='both', labelsize=25)

ax.grid(True)
plt.savefig('galaxy_geometry_figure.png', dpi=300, bbox_inches='tight')
plt.show()
