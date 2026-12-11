import os
import numpy as np
import matplotlib.pyplot as plt

# 1. Path to your ULA dataset folder (adjust if needed)
DATA_DIR = "ULA_lab_LoS"
print("Files inside ULA_lab_LoS:", os.listdir(DATA_DIR)[:10])
# 2. Load antenna (64x3) and user (Nx3) coordinates in mm
ant_pos = np.load(os.path.join(DATA_DIR, "antenna_positions.npy"))
user_pos = np.load(os.path.join(DATA_DIR, "user_positions.npy"))

print("Antenna positions shape:", ant_pos.shape)
print("User positions shape:", user_pos.shape)

# 3. Plot top view (X, Y) of the room
plt.figure(figsize=(8, 6))

# Overlay all user positions
plt.scatter(user_pos[:, 0], user_pos[:, 1], s=1, color="lightgray", label="User positions")

# Plot the 64 ULA antennas and label each index
plt.scatter(ant_pos[:, 0], ant_pos[:, 1], c="red", s=25, zorder=5, label="ULA antennas")
for i in range(len(ant_pos)):
    plt.annotate(str(i), (ant_pos[i, 0], ant_pos[i, 1]), fontsize=7)

plt.xlabel("X [mm]")
plt.ylabel("Y [mm]")
plt.title("Step 0: ULA Top View")
plt.axis("equal")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()