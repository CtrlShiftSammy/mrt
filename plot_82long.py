import matplotlib.pyplot as plt

# File paths
space_separated_file = "/home/kaustavb/Downloads/spectrum.txt"
comma_separated_file = "convolved_spectrum_l80_b0.0.txt"

# Read space-separated file
space_data = []
with open(space_separated_file, 'r') as f:
    for line in f:
        x, y = map(float, line.split())
        space_data.append((x, y))

# Read comma-separated file
comma_data = []
with open(comma_separated_file, 'r') as f:
    for line in f:
        x, y = map(float, line.split(','))
        comma_data.append((x, y))

# Extract x and y values
space_x, space_y = zip(*space_data)
comma_x, comma_y = zip(*comma_data)

# Plot the data
plt.figure(figsize=(10, 6))
plt.plot(space_x, space_y, label="Space-separated data", marker='o')
plt.plot(comma_x, comma_y, label="Comma-separated data", marker='x')

plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.title("Plot of Space-separated and Comma-separated Data")
plt.legend()
plt.grid(True)
plt.show()