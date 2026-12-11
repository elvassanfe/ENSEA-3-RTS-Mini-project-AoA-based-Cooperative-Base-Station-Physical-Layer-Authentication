import os
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "ULA_lab_LoS"

# 1. Inspect folder contents to see how CSI files are stored
items = sorted(os.listdir(DATA_DIR))
print("Top-level items in ULA_lab_LoS:", items[:10])
for item in items:
    subpath = os.path.join(DATA_DIR, item)
    if os.path.isdir(subpath):
        print(f"Inside '{item}/':", sorted(os.listdir(subpath))[:5])

# 2. Load positions and filter one quadrant (bottom-right: X > 0, Y < 2600)
ant_pos = np.load(os.path.join(DATA_DIR, "antenna_positions.npy"))
user_pos = np.load(os.path.join(DATA_DIR, "user_positions.npy"))

quad_mask = (user_pos[:, 0] > 0) & (user_pos[:, 1] < 2600)
quad_ids = np.where(quad_mask)[0]
print(f"Total user positions: {len(user_pos)} | Selected quadrant IDs: {len(quad_ids)}")

# 3. Plot the selected quadrant in blue
plt.figure(figsize=(8, 6))
plt.scatter(user_pos[:, 0], user_pos[:, 1], s=1, color="lightgray", label="Other quadrants")
plt.scatter(user_pos[quad_ids, 0], user_pos[quad_ids, 1], s=2, color="steelblue", label="Selected quadrant")
plt.scatter(ant_pos[:, 0], ant_pos[:, 1], c="red", s=25, zorder=5, label="ULA antennas")
plt.xlabel("X [mm]")
plt.ylabel("Y [mm]")
plt.title("Step 0: Selected Quadrant")
plt.axis("equal")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()