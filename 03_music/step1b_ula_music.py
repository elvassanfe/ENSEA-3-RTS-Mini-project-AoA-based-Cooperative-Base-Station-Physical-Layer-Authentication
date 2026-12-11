import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib.pyplot as plt
from data_loader import load_positions, load_csi_samples
from step1a_ula_calibration import (
    LAMBDA,
    N_SUB,
    get_ula_geometry,
    compute_true_aoa,
    apply_calibration,
)

# MUSIC parameters (Step 1)
M_SUB = 8                                           # Sub-array size (8 antennas)
DIAG_LOAD = 1e-3                                    # Diagonal loading factor
GRID_DEG = np.arange(-80.0, 80.0 + 0.05, 0.05)      # Angular grid from -80° to +80° (0.05° step)
GRID_RAD = np.radians(GRID_DEG)
SUB_SC_IDX = np.linspace(0, N_SUB - 1, 5, dtype=int)  # 5 equally spaced subcarriers


def circular_diff(a, b):
    """Signed circular angular distance in [-pi, pi]."""
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def circular_mean(angles_rad):
    """Circular mean of an array of angles in radians."""
    return np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad)))


def estimate_aoa_sliding_music(cal_csi, u_sub_centered, steer_sign):
    """
    Run MUSIC across all 57 sliding sub-arrays of 8 antennas for a calibrated CSI matrix.
    Returns (estimated_aoa_rad, top5_subarray_indices, is_valid).
    """
    # Extract 5 subcarriers -> (64, 5), then build sliding windows -> (57, 8, 5)
    csi_5 = cal_csi[:, SUB_SC_IDX]
    X = np.transpose(sliding_window_view(csi_5, window_shape=M_SUB, axis=0), (0, 2, 1)).copy()

    # Normalize each snapshot column to unit norm
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X /= norms

    # Sample covariance matrix + forward-backward averaging + diagonal loading
    R = np.einsum("sik,sjk->sij", X, X.conj()) / X.shape[2]
    J = np.fliplr(np.eye(M_SUB))
    R = 0.5 * (R + J @ R.conj() @ J)
    traces = np.trace(R, axis1=1, axis2=2).real
    R += (DIAG_LOAD * traces / M_SUB)[:, None, None] * np.eye(M_SUB)[None, :, :]

    # Noise subspace: 7 eigenvectors associated with the smallest eigenvalues
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, :, : M_SUB - 1]  # (57, 8, 7)

    # Steering vectors along the ULA axis
    arg = steer_sign * (2.0 * np.pi / LAMBDA) * u_sub_centered[:, :, None] * np.sin(GRID_RAD)[None, None, :]
    A = np.exp(1j * arg)  # (57, 8, N_grid)

    # MUSIC pseudo-spectrum
    proj = np.einsum("smn,smg->sng", En.conj(), A)
    spectrum = 1.0 / (np.sum(np.abs(proj) ** 2, axis=1) + 1e-12)

    peak_idx = np.argmax(spectrum, axis=1)
    peak_val = spectrum[np.arange(len(spectrum)), peak_idx]
    median_val = np.median(spectrum, axis=1)
    sharpness = peak_val / (median_val + 1e-12)
    est_angles = GRID_RAD[peak_idx]

    # Filter: estimated angle within +/- 35° and clear peak (peak/median >= 2)
    valid_mask = (np.abs(np.degrees(est_angles)) <= 35.0) & (sharpness >= 2.0)
    valid_sub_ids = np.where(valid_mask)[0]

    if len(valid_sub_ids) == 0:
        return np.nan, np.array([], dtype=int), False

    # Circular mean of the 5 sharpest valid sub-arrays
    order = np.argsort(sharpness[valid_sub_ids])[::-1]
    top_sub_ids = valid_sub_ids[order[:5]]
    est_final = circular_mean(est_angles[top_sub_ids])

    return est_final, top_sub_ids, True


def main():
    data_dir = "ULA_lab_LoS"
    ant_pos, user_pos = load_positions(data_dir)
    ula_center, axis, normal = get_ula_geometry(ant_pos, user_pos)

    # Load calibration parameters and disjoint ID splits (Step 1A)
    calib_data = np.load("ula_calib_params.npz")
    freq_corr = calib_data["freq_corr"]
    ant_corr = calib_data["ant_corr"]
    calib_ids = calib_data["calib_ids"]
    test_ids = calib_data["test_ids"]

    # Projected antenna coordinates (in meters) and centers of the 57 sliding sub-arrays
    ant_m = ant_pos / 1000.0
    u_all = np.dot(ant_m[:, :2] - ula_center[:2] / 1000.0, axis)
    u_sub = sliding_window_view(u_all, window_shape=M_SUB)
    u_sub_centered = u_sub - np.mean(u_sub, axis=1, keepdims=True)
    sub_centers_mm = np.array([np.mean(ant_pos[s : s + M_SUB], axis=0) for s in range(64 - M_SUB + 1)])

    # 1. Select the +/- steering sign once using the 20 calibration samples
    csi_calib = load_csi_samples(calib_ids, data_dir)
    best_sign = -1.0
    best_cal_med = np.inf

    for sign in [-1.0, 1.0]:
        cal_errs = []
        for i, sid in enumerate(calib_ids):
            cal_mat = apply_calibration(csi_calib[i], freq_corr, ant_corr)
            est_rad, top_subs, ok = estimate_aoa_sliding_music(cal_mat, u_sub_centered, sign)
            if ok:
                true_subs = [compute_true_aoa(user_pos[sid], sub_centers_mm[s], axis, normal) for s in top_subs]
                true_rad = circular_mean(np.array(true_subs))
                cal_errs.append(np.degrees(abs(circular_diff(est_rad, true_rad))))
        med_err = np.median(cal_errs) if cal_errs else np.inf
        print(f"Steering sign {sign:+.0f} -> Calibration median error: {med_err:.2f}°")
        if med_err < best_cal_med:
            best_cal_med = med_err
            best_sign = sign

    print(f"Selected steering sign: {best_sign:+.0f}\n")

    # 2. Evaluate MUSIC on all held-out test samples
    print(f"Running MUSIC on {len(test_ids)} test samples...")
    csi_test = load_csi_samples(test_ids, data_dir)

    est_aoas_deg = np.full(len(test_ids), np.nan)
    true_aoas_deg = np.full(len(test_ids), np.nan)
    errors_deg = np.full(len(test_ids), np.nan)
    valid_flags = np.zeros(len(test_ids), dtype=bool)

    for i, sid in enumerate(test_ids):
        cal_mat = apply_calibration(csi_test[i], freq_corr, ant_corr)
        est_rad, top_subs, ok = estimate_aoa_sliding_music(cal_mat, u_sub_centered, best_sign)
        if ok:
            true_subs = [compute_true_aoa(user_pos[sid], sub_centers_mm[s], axis, normal) for s in top_subs]
            true_rad = circular_mean(np.array(true_subs))
            err_deg = np.degrees(abs(circular_diff(est_rad, true_rad)))

            est_aoas_deg[i] = np.degrees(est_rad)
            true_aoas_deg[i] = np.degrees(true_rad)
            errors_deg[i] = err_deg
            valid_flags[i] = True

    valid_errors = errors_deg[valid_flags]
    valid_true = true_aoas_deg[valid_flags]
    valid_est = est_aoas_deg[valid_flags]

    med_err = np.median(valid_errors)
    p90_err = np.percentile(valid_errors, 90)
    print(f"\n=== Step 1 Results (ULA) on {len(valid_errors)}/{len(test_ids)} valid samples ===")
    print(f"Median error          : {med_err:.2f}° (expected ~1°)")
    print(f"90th percentile error : {p90_err:.2f}° (expected ~2-5°)")

    # Cache results for Step 2
    np.savez(
        "ula_step1_results.npz",
        test_ids=test_ids,
        est_aoas_deg=est_aoas_deg,
        true_aoas_deg=true_aoas_deg,
        errors_deg=errors_deg,
        valid_flags=valid_flags,
        steer_sign=best_sign,
    )
    print("Results cached in 'ula_step1_results.npz'")

    # 3. Plot Checkpoint 1: AoA Error CDF + Estimated vs. True AoA Scatter Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    sorted_err = np.sort(valid_errors)
    cdf = np.arange(1, len(sorted_err) + 1) / len(sorted_err)
    ax1.plot(sorted_err, cdf, color="navy", linewidth=2, label="ULA sub-array MUSIC (M=8)")
    ax1.axvline(med_err, color="crimson", linestyle="--", label=f"Median: {med_err:.2f}°")
    ax1.axvline(p90_err, color="darkgreen", linestyle=":", label=f"90th pct: {p90_err:.2f}°")
    ax1.set_xlabel("Circular angular error [degrees]")
    ax1.set_ylabel("CDF")
    ax1.set_title(f"Step 1: ULA AoA Error CDF (N={len(valid_errors)})")
    ax1.set_xlim(0, min(15, sorted_err.max()))
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.scatter(valid_true, valid_est, s=6, alpha=0.45, color="teal", label="Test samples")
    ax2.plot([-35, 35], [-35, 35], "r--", linewidth=1.5, label="Ideal (estimated = true)")
    ax2.set_xlabel("True AoA [degrees]")
    ax2.set_ylabel("Estimated AoA [degrees]")
    ax2.set_title("Step 1: Estimated vs. True AoA")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig("fig2_ula_aoa_cdf.png", dpi=300)
    print("Figure saved to 'fig2_ula_aoa_cdf.png'")
    plt.show()


if __name__ == "__main__":
    main()