import os
import numpy as np


def load_positions(data_dir="ULA_lab_LoS"):
    """Charge les coordonnées des antennes (64x3) et des utilisateurs (Nx3) en mm."""
    ant_pos = np.load(os.path.join(data_dir, "antenna_positions.npy"))
    user_pos = np.load(os.path.join(data_dir, "user_positions.npy"))
    return ant_pos, user_pos


def get_quadrant_subset(user_pos, max_samples=3000):
    """
    Isole le quadrant inférieur droit (X > 0, Y < 2600 mm)
    et retourne un sous-ensemble régulier de max_samples identifiants.
    """
    quad_mask = (user_pos[:, 0] > 0) & (user_pos[:, 1] < 2600)
    quad_ids = np.where(quad_mask)[0]

    if max_samples is not None and len(quad_ids) > max_samples:
        step = len(quad_ids) // max_samples
        quad_ids = quad_ids[::step][:max_samples]

    return quad_ids


def load_csi_samples(sample_ids, data_dir="ULA_lab_LoS"):
    """
    Prend une liste d'identifiants sample_ids et retourne un tableau complexe
    de dimension (len(sample_ids), 64, 100).
    """
    samples_dir = os.path.join(data_dir, "samples")
    csi_list = []

    for sid in sample_ids:
        filename = f"channel_measurement_{int(sid):06d}.npy"
        filepath = os.path.join(samples_dir, filename)
        csi_matrix = np.load(filepath)
        csi_list.append(csi_matrix)

    return np.array(csi_list)


# --- Test rapide du chargeur ---
if __name__ == "__main__":
    ant_pos, user_pos = load_positions("ULA_lab_LoS")
    subset_ids = get_quadrant_subset(user_pos, max_samples=3000)
    print(f"Nombre de positions retenues dans le quadrant : {len(subset_ids)}")

    # Test de chargement sur les 5 premiers identifiants
    test_csi = load_csi_samples(subset_ids[:5], data_dir="ULA_lab_LoS")
    print("Forme du lot CSI chargé :", test_csi.shape)
    print("Type de données :", test_csi.dtype)