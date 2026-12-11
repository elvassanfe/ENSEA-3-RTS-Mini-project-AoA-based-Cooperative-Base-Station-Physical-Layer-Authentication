import os
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "DIS_lab_LoS"
CACHE_DIR = "cache"
FIG_DIR = os.path.join("results", "figures")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Inspect DIS folder structure and load coordinates (in mm)
print("Top-level items in DIS_lab_LoS:", sorted(os.listdir(DATA_DIR)))
samples_dir = os.path.join(DATA_DIR, "samples")
if os.path.isdir(samples_dir):
    print("First 3 files in DIS_lab_LoS/samples/:", sorted(os.listdir(samples_dir))[:3])

ant_pos = np.load(os.path.join(DATA_DIR, "antenna_positions.npy"))
user_pos = np.load(os.path.join(DATA_DIR, "user_positions.npy"))

print(f"\nDIS Antenna positions shape: {ant_pos.shape}")
print(f"DIS User positions shape:    {user_pos.shape}")

# Approximate room interior center (mean of user positions)
room_center = np.mean(user_pos[:, :2], axis=0)

centers = np.zeros((8, 3))
axes = np.zeros((8, 2))
normals = np.zeros((8, 2))

# 2. Compute center, unit axis, and inward normal for each of the 8 sub-arrays
print("\n--- Geometry of the 8 DIS Sub-Arrays ---")
for b in range(8):
    idx_start, idx_end = b * 8, (b + 1) * 8
    ants = ant_pos[idx_start:idx_end]

    center = np.mean(ants, axis=0)
    axis_vec = ants[-1, :2] - ants[0, :2]
    axis_unit = axis_vec / np.linalg.norm(axis_vec)

    # Normal perpendicular to axis, pointing into the room
    normal = np.array([-axis_unit[1], axis_unit[0]])
    if np.dot(room_center - center[:2], normal) < 0:
        normal = -normal

    centers[b] = center
    axes[b] = axis_unit
    normals[b] = normal

    print(
        f"BS {b} ({idx_start:2d}:{idx_end-1:2d}) | "
        f"Center: ({center[0]:7.1f}, {center[1]:7.1f}) mm | "
        f"Axis: [{axis_unit[0]:+.2f}, {axis_unit[1]:+.2f}] | "
        f"Normal: [{normal[0]:+.2f}, {normal[1]:+.2f}]"
    )

# 3. Classify all 28 sub-array pairs (perpendicular, facing, parallel) for Step 4
perp_pairs, facing_pairs, parallel_pairs = [], [], []
for i in range(8):
    for j in range(i + 1, 8):
        dot_n = np.dot(normals[i], normals[j])
        label = f"BS{i}({i*8}:{i*8+7})-BS{j}({j*8}:{j*8+7})"

        if abs(dot_n) < 0.15:
            perp_pairs.append((i, j, label))
        elif dot_n < -0.85:
            line_dir = (centers[j, :2] - centers[i, :2]) / np.linalg.norm(centers[j, :2] - centers[i, :2])
            if abs(np.dot(line_dir, normals[i])) > 0.85:
                facing_pairs.append((i, j, label))
            else:
                parallel_pairs.append((i, j, label))
        elif dot_n > 0.85:
            parallel_pairs.append((i, j, label))

print("\n--- Sub-Array Pair Classification (for Step 4) ---")
print(f"Perpendicular pairs ({len(perp_pairs)}):", ", ".join(p[2] for p in perp_pairs))
print(f"Facing pairs        ({len(facing_pairs)}):", ", ".join(p[2] for p in facing_pairs))
print(f"Parallel pairs      ({len(parallel_pairs)}):", ", ".join(p[2] for p in parallel_pairs))

# Save geometry parameters to cache/
geom_out = os.path.join(CACHE_DIR, "dis_geometry.npz")
np.savez(
    geom_out,
    centers=centers,
    axes=axes,
    normals=normals,
    perp_pairs=np.array([(p[0], p[1]) for p in perp_pairs]),
    facing_pairs=np.array([(p[0], p[1]) for p in facing_pairs]),
    parallel_pairs=np.array([(p[0], p[1]) for p in parallel_pairs]),
)
print(f"\nSaved DIS geometry to '{geom_out}'")

# 4. Figure 1: Room map with arrays (indices, axes, normals) and user positions
fig, ax = plt.subplots(figsize=(9, 8))
ax.scatter(user_pos[:, 0], user_pos[:, 1], s=1, color="lightgray", label="User positions")

colors = plt.cm.tab10(np.linspace(0, 1, 8))
for b in range(8):
    ants = ant_pos[b * 8 : (b + 1) * 8]
    c = centers[b]
    ax_u, norm_u = axes[b], normals[b]

    ax.scatter(ants[:, 0], ants[:, 1], color=colors[b], s=35, zorder=5, label=f"BS {b} ({b*8}:{b*8+7})")
    ax.annotate(str(b * 8), (ants[0, 0], ants[0, 1]), fontsize=7, fontweight="bold")
    ax.annotate(str(b * 8 + 7), (ants[-1, 0], ants[-1, 1]), fontsize=7, fontweight="bold")

    # Array axis vector (blue) and inward normal vector (red)
    ax.quiver(c[0], c[1], ax_u[0] * 350, ax_u[1] * 350, angles="xy", scale_units="xy", scale=1, color="blue", width=0.004)
    ax.quiver(c[0], c[1], norm_u[0] * 450, norm_u[1] * 450, angles="xy", scale_units="xy", scale=1, color="red", width=0.005)

ax.set_xlabel("X [mm]")
ax.set_ylabel("Y [mm]")
ax.set_title("Step 0 (Figure 1): DIS Room Topology (Axes in blue, Normals in red)")
ax.axis("equal")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(loc="upper right", fontsize=8, ncol=2)
plt.tight_layout()

fig_out = os.path.join(FIG_DIR, "fig1_dis_room_map.png")
plt.savefig(fig_out, dpi=300)
print(f"Saved Figure 1 to '{fig_out}'")
plt.show()