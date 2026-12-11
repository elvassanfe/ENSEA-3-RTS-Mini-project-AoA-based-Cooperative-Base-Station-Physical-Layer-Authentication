import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_positions, load_csi_samples
from step3a_dis_calibration import (
    LAMBDA,
    N_SUB,
    N_ARRAYS,
    M_SUB,
    compute_true_aoa_dis,
    apply_dis_calibration,
)

DIAG_LOAD = 1e-3
GRID_DEG = np.arange(-80.0, 80.0 + 0.05, 0.05)
GRID_RAD = np.radians(GRID_DEG)
SUB_SC_IDX = np.linspace(0, N_SUB - 1, 5, dtype=int)


def circular_diff(a, b):
    """Signed circular angular difference in [-pi, pi]."""
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def estimate_aoa_dis_subarrays(cal_csi_all, u_arrays_centered, steer_signs):
    """
    Run MUSIC simultaneously across all 8 fixed DIS sub-arrays for one calibrated sample.
    cal_csi_all: complex (8, 8, 100) calibrated CSI per sub-array.
    Returns (est_angles_rad (8,), sharpness (8,), valid_mask (8,)).
    """
    # Extract 5 equally spaced subcarriers -> (8, 8, 5)
    X = cal_csi_all[:, :, SUB_SC_IDX].copy()
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X /= norms

    # Covariance matrix + forward-backward averaging + diagonal loading
    R = np.einsum("bmk,bnk->bmn", X, X.conj()) / X.shape[2]
    J = np.fliplr(np.eye(M_SUB))
    R = 0.5 * (R + J @ R.conj() @ J)
    traces = np.trace(R, axis1=1, axis2=2).real
    R += (DIAG_LOAD * traces / M_SUB)[:, None, None] * np.eye(M_SUB)[None, :, :]

    # Noise subspace: 7 eigenvectors associated with the smallest eigenvalues
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, :, : M_SUB - 1]  # (8, 8, 7)

    # Steering vectors in each sub-array's local frame
    arg = (
        steer_signs[:, None, None]
        * (2.0 * np.pi / LAMBDA)
        * u_arrays_centered[:, :, None]
        * np.sin(GRID_RAD)[None, None, :]
    )
    A = np.exp(1j * arg)  # (8, 8, N_grid)

    # MUSIC pseudo-spectrum
    proj = np.einsum("bmn,bmg->bng", En.conj(), A)
    spectrum = 1.0 / (np.sum(np.abs(proj) ** 2, axis=1) + 1e-12)

    peak_idx = np.argmax(spectrum, axis=1)
    peak_val = spectrum[np.arange(N_ARRAYS), peak_idx]
    median_val = np.median(spectrum, axis=1)
    sharpness = peak_val / (median_val + 1e-12)
    est_angles_rad = GRID_RAD[peak_idx]

    # Validity criterion: user within +/- 35° FoV and clear peak (peak/median >= 2)
    valid_mask = (np.abs(np.degrees(est_angles_rad)) <= 35.0) & (sharpness >= 2.0)
    return est_angles_rad, sharpness, valid_mask


def main():
    data_dir = "DIS_lab_LoS"
    ant_pos, user_pos = load_positions(data_dir)
    geom = np.load("dis_geometry.npz")
    centers = geom["centers"]
    axes = geom["axes"]
    normals = geom["normals"]

    calib = np.load("dis_calib_params.npz", allow_pickle=True)
    freq_corr_all = calib["freq_corr_all"]
    ant_corr_all = calib["ant_corr_all"]
    cal_ids_per_array = calib["cal_ids_per_array"]
    test_ids = calib["test_ids"]

    # Projected antenna coordinates (in meters) along each sub-array's local axis
    u_arrays_centered = np.zeros((N_ARRAYS, M_SUB))
    for b in range(N_ARRAYS):
        ants_m = ant_pos[b * M_SUB : (b + 1) * M_SUB, :2] / 1000.0
        u_b = (ants_m - centers[b, :2] / 1000.0) @ axes[b]
        u_arrays_centered[b] = u_b - np.mean(u_b)

    # 1. Choose the steering vector sign (+/-) once per sub-array on its calibration samples
    print("=== Step 3B: Selecting Steering Sign per DIS Sub-Array ===")
    steer_signs = np.ones(N_ARRAYS)
    for b in range(N_ARRAYS):
        cal_ids_b = cal_ids_per_array[b]
        csi_cal_b = load_csi_samples(cal_ids_b, data_dir)

        best_sign = 1.0
        best_med = np.inf
        for s_try in [-1.0, 1.0]:
            errs = []
            signs_try = np.full(N_ARRAYS, s_try)
            for idx_c, sid in enumerate(cal_ids_b):
                cal_mat = apply_dis_calibration(csi_cal_b[idx_c], freq_corr_all, ant_corr_all)
                est_rad, _, valid = estimate_aoa_dis_subarrays(cal_mat, u_arrays_centered, signs_try)
                if valid[b]:
                    true_rad = compute_true_aoa_dis(user_pos[sid], centers[b], axes[b], normals[b])
                    errs.append(np.degrees(abs(circular_diff(est_rad[b], true_rad))))
            med_err = np.median(errs) if errs else np.inf
            if med_err < best_med:
                best_med = med_err
                best_sign = s_try

        steer_signs[b] = best_sign
        print(f"BS {b}: selected steer_sign = {best_sign:+.0f} (calibration median error = {best_med:.2f}°)")

    # 2. Evaluate MUSIC across all 8 DIS sub-arrays on the 4,000 held-out test samples
    print(f"\nRunning MUSIC across all 8 DIS sub-arrays on {len(test_ids)} test positions...")
    csi_test = load_csi_samples(test_ids, data_dir)

    est_aoas_deg = np.full((len(test_ids), N_ARRAYS), np.nan)
    true_aoas_deg = np.full((len(test_ids), N_ARRAYS), np.nan)
    errors_deg = np.full((len(test_ids), N_ARRAYS), np.nan)
    valid_mask = np.zeros((len(test_ids), N_ARRAYS), dtype=bool)
    sharpness_all = np.zeros((len(test_ids), N_ARRAYS))

    for i, sid in enumerate(test_ids):
        cal_mat = apply_dis_calibration(csi_test[i], freq_corr_all, ant_corr_all)
        est_rad, sharp, valid = estimate_aoa_dis_subarrays(cal_mat, u_arrays_centered, steer_signs)

        for b in range(N_ARRAYS):
            true_rad = compute_true_aoa_dis(user_pos[sid], centers[b], axes[b], normals[b])
            true_aoas_deg[i, b] = np.degrees(true_rad)
            est_aoas_deg[i, b] = np.degrees(est_rad[b])
            sharpness_all[i, b] = sharp[b]
            if valid[b]:
                valid_mask[i, b] = True
                errors_deg[i, b] = np.degrees(abs(circular_diff(est_rad[b], true_rad)))

    # 3. Print Checkpoint 3 Table: Median & 90th-Percentile AoA Error per DIS Sub-Array
    print("\n" + "=" * 80)
    print(f"{'Array':<7} | {'Antennas':<9} | {'Valid N':<10} | {'Median Err':<11} | {'90th Pct Err':<12} | {'Med Sharpness'}")
    print("-" * 80)
    for b in range(N_ARRAYS):
        v_errs = errors_deg[valid_mask[:, b], b]
        n_val = len(v_errs)
        med_e = np.median(v_errs) if n_val > 0 else np.nan
        p90_e = np.percentile(v_errs, 90) if n_val > 0 else np.nan
        med_s = np.median(sharpness_all[valid_mask[:, b], b]) if n_val > 0 else np.nan
        print(
            f"BS {b:<4d} | {8*b:2d}:{8*b+7:2d}     | {n_val:4d}/{len(test_ids)} | "
            f"{med_e:8.2f}°   | {p90_e:9.2f}°   | {med_s:8.2f}"
        )
    print("=" * 80)

    # Cache all AoA estimates so Step 4 never needs to rerun MUSIC
    np.savez(
        "dis_step3_results.npz",
        test_ids=test_ids,
        est_aoas_deg=est_aoas_deg,
        true_aoas_deg=true_aoas_deg,
        errors_deg=errors_deg,
        valid_mask=valid_mask,
        sharpness=sharpness_all,
        steer_signs=steer_signs,
        u_arrays_centered=u_arrays_centered,
    )
    print("\nCached DIS AoA estimates in 'dis_step3_results.npz'.")

    # 4. Plot Checkpoint 3: AoA Error CDFs for all 8 DIS sub-arrays
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.tab10(np.linspace(0, 1, N_ARRAYS))
    for b in range(N_ARRAYS):
        v_errs = np.sort(errors_deg[valid_mask[:, b], b])
        if len(v_errs) > 0:
            cdf = np.arange(1, len(v_errs) + 1) / len(v_errs)
            med_e = np.median(v_errs)
            p90_e = np.percentile(v_errs, 90)
            ax.plot(
                v_errs,
                cdf,
                color=colors[b],
                linewidth=1.8,
                label=f"BS {b} ({8*b}:{8*b+7}) — med={med_e:.2f}°, p90={p90_e:.2f}°",
            )

    ax.set_xlabel("Circular AoA Error [degrees]")
    ax.set_ylabel("CDF")
    ax.set_title("Step 3 (DIS): AoA Estimation Error CDF per Sub-Array")
    ax.set_xlim(0, 15)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig("fig2_dis_aoa_cdf.png", dpi=300)
    print("Saved 'fig2_dis_aoa_cdf.png' (Checkpoint 3)")
    plt.show()


if __name__ == "__main__":
    main()