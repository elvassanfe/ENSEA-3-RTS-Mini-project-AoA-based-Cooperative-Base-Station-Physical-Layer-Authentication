import numpy as np
from data_loader import load_positions, load_csi_samples

# Physical constants (matching Step 1)
C_LIGHT = 299_792_458.0
F_CENTER = 2.61e9
DF_SUB = 200e3
N_SUB = 100
LAMBDA = C_LIGHT / F_CENTER
SUB_FREQS = F_CENTER + (np.arange(N_SUB) - (N_SUB - 1) / 2.0) * DF_SUB

N_ARRAYS = 8
M_SUB = 8


def compute_true_aoa_dis(user_xyz, center_xyz, axis_2d, normal_2d):
    """
    Compute ground-truth AoA (in radians) relative to a sub-array's inward normal,
    signed along the sub-array's unit axis.
    """
    vec_xy = user_xyz[:2] - center_xyz[:2]
    x_proj = np.dot(vec_xy, axis_2d)
    y_proj = np.dot(vec_xy, normal_2d)
    return np.arctan2(x_proj, y_proj)


def select_array_calibration_ids(user_pos, center_xyz, axis_2d, normal_2d, n_bins=20, fov_deg=35.0, seed=42):
    """
    Select ~n_bins calibration positions spread uniformly across [-fov_deg, +fov_deg]
    as seen by a specific DIS sub-array.
    """
    rng = np.random.default_rng(seed)
    pool_ids = rng.choice(len(user_pos), size=min(50_000, len(user_pos)), replace=False)

    vecs_xy = user_pos[pool_ids, :2] - center_xyz[:2]
    dists_mm = np.linalg.norm(vecs_xy, axis=1)
    aoas_deg = np.degrees(np.arctan2(vecs_xy @ axis_2d, vecs_xy @ normal_2d))

    # Keep positions inside the array's +/- 35° field of view and >= 1 m away
    valid_fov = (np.abs(aoas_deg) <= fov_deg) & (dists_mm >= 1000.0)
    fov_ids = pool_ids[valid_fov]
    fov_aoas = aoas_deg[valid_fov]

    bin_edges = np.linspace(-fov_deg, fov_deg, n_bins + 1)
    selected_ids = []
    for k in range(n_bins):
        bin_center = 0.5 * (bin_edges[k] + bin_edges[k + 1])
        in_bin = (fov_aoas >= bin_edges[k]) & (fov_aoas < bin_edges[k + 1])
        if np.any(in_bin):
            cand_ids = fov_ids[in_bin]
            cand_aoas = fov_aoas[in_bin]
            best_idx = np.argmin(np.abs(cand_aoas - bin_center))
            sid = int(cand_ids[best_idx])
            if sid not in selected_ids:
                selected_ids.append(sid)

    return np.array(selected_ids, dtype=int)


def calibrate_subarray_li2022(csi_cal_sub, ant_sub_xyz, user_cal_xyz):
    """
    Independent phase calibration of one 8-antenna DIS sub-array using its own
    antenna 0 as reference (Li et al., 2022 distortion model).
    Returns:
      - freq_corr: complex (8, 100) frequency-slope correction
      - ant_corr:  complex (8,) per-antenna constant phase offset correction
      - best_sign: chosen propagation sign (-1.0 or +1.0)
      - best_coh:  phase coherence metric in [0, 1]
    """
    # True 3D distances (in meters) from calibration samples to each of the 8 antennas
    dists_m = np.linalg.norm(user_cal_xyz[:, None, :] - ant_sub_xyz[None, :, :], axis=2) / 1000.0
    delta_d = dists_m - dists_m[:, [0]]  # Differential distance wrt local reference antenna 0

    # Differential measured CSI wrt local reference antenna 0
    h_rel = csi_cal_sub * np.conj(csi_cal_sub[:, [0], :])
    h_rel_unit = h_rel / (np.abs(h_rel) + 1e-12)

    best_sign = -1.0
    best_coh = -1.0
    best_mean_phasor = None

    for sign in [-1.0, 1.0]:
        geom_phase = sign * (2.0 * np.pi * SUB_FREQS[None, None, :] / C_LIGHT) * delta_d[:, :, None]
        res_phasor = h_rel_unit * np.exp(-1j * geom_phase)
        mean_phasor = np.mean(res_phasor, axis=0)  # (8, 100)
        coherence = float(np.mean(np.abs(mean_phasor[1:, :])))
        if coherence > best_coh:
            best_coh = coherence
            best_sign = sign
            best_mean_phasor = mean_phasor

    # Fit linear phase slope (timing/sampling offset) + constant phase offset per antenna
    sc_idx = np.arange(N_SUB, dtype=float)
    freq_corr = np.ones((M_SUB, N_SUB), dtype=np.complex64)
    ant_corr = np.ones(M_SUB, dtype=np.complex64)

    for m in range(1, M_SUB):
        unwrapped = np.unwrap(np.angle(best_mean_phasor[m]))
        slope, intercept = np.polyfit(sc_idx, unwrapped, deg=1)
        freq_corr[m] = np.exp(-1j * slope * sc_idx)
        ant_corr[m] = np.exp(-1j * intercept)

    return freq_corr, ant_corr, best_sign, best_coh


def apply_dis_calibration(raw_csi_64x100, freq_corr_all, ant_corr_all):
    """
    Apply per-sub-array calibration to a (64, 100) raw DIS CSI matrix.
    Returns calibrated CSI reshaped as (8, 8, 100).
    """
    csi_sub = raw_csi_64x100.reshape(N_ARRAYS, M_SUB, N_SUB)
    return csi_sub * freq_corr_all * ant_corr_all[:, :, None]


def main():
    data_dir = "DIS_lab_LoS"
    ant_pos, user_pos = load_positions(data_dir)
    geom = np.load("dis_geometry.npz")
    centers = geom["centers"]
    axes = geom["axes"]
    normals = geom["normals"]

    freq_corr_all = np.ones((N_ARRAYS, M_SUB, N_SUB), dtype=np.complex64)
    ant_corr_all = np.ones((N_ARRAYS, M_SUB), dtype=np.complex64)
    cal_signs = np.zeros(N_ARRAYS)
    cal_ids_per_array = np.empty(N_ARRAYS, dtype=object)
    all_calib_set = set()

    print("=== Step 3A: Independent Calibration of Each DIS Sub-Array ===")
    for b in range(N_ARRAYS):
        cal_ids_b = select_array_calibration_ids(
            user_pos, centers[b], axes[b], normals[b], n_bins=20, fov_deg=35.0, seed=100 + b
        )
        cal_ids_per_array[b] = cal_ids_b
        all_calib_set.update(cal_ids_b.tolist())

        csi_cal_b = load_csi_samples(cal_ids_b, data_dir)[:, b * M_SUB : (b + 1) * M_SUB, :]
        ant_sub_xyz = ant_pos[b * M_SUB : (b + 1) * M_SUB]

        f_corr, a_corr, sign_b, coh_b = calibrate_subarray_li2022(
            csi_cal_b, ant_sub_xyz, user_pos[cal_ids_b]
        )
        freq_corr_all[b] = f_corr
        ant_corr_all[b] = a_corr
        cal_signs[b] = sign_b

        print(
            f"BS {b} (ant {8*b:2d}:{8*b+7:2d}) | N_cal = {len(cal_ids_b):2d} "
            f"| cal_sign = {sign_b:+.0f} | phase coherence = {coh_b:.4f}"
        )

    # Build a held-out test set of 4,000 positions (1,000 per quadrant), strictly disjoint from calibration
    rng = np.random.default_rng(seed=2026)
    quad_size = len(user_pos) // 4
    test_ids_list = []
    for q in range(4):
        q_start, q_end = q * quad_size, (q + 1) * quad_size
        q_cands = [i for i in range(q_start, q_end) if i not in all_calib_set]
        chosen = rng.choice(q_cands, size=1000, replace=False)
        test_ids_list.append(np.sort(chosen))
    test_ids = np.concatenate(test_ids_list)

    np.savez(
        "dis_calib_params.npz",
        freq_corr_all=freq_corr_all,
        ant_corr_all=ant_corr_all,
        cal_signs=cal_signs,
        cal_ids_per_array=cal_ids_per_array,
        all_calib_ids=np.array(sorted(all_calib_set), dtype=int),
        test_ids=test_ids,
    )
    print(f"\nSaved per-array calibration parameters and {len(test_ids)} test IDs to 'dis_calib_params.npz'.")


if __name__ == "__main__":
    main()