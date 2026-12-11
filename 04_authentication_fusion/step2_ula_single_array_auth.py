import json
import numpy as np
from scipy.stats import binomtest
import matplotlib.pyplot as plt
from data_loader import load_positions, load_csi_samples
from data_loader import load_positions, load_csi_samples
from sample_id_logger import log_experiment_ids
from step1a_ula_calibration import (
    LAMBDA,
    N_SUB,
    get_ula_geometry,
    compute_true_aoa,
    apply_calibration,
)

M_SUB = 8
DIAG_LOAD = 1e-3
GRID_DEG = np.arange(-80.0, 80.0 + 0.05, 0.05)
GRID_RAD = np.radians(GRID_DEG)
SUB_SC_IDX = np.linspace(0, N_SUB - 1, 5, dtype=int)

# ---------------------------------------------------------------------------
# Alice configurations.
#   target_xy     : desired Alice position [mm]; the nearest grid point is used.
#                   Use None to place Alice from the quadrant extents (frac_xy).
#   frac_xy       : (fx, fy) position inside the quadrant bounding box, 0..1.
#   subarray_shift: shift [mm] of the sub-array centre along X with respect to
#                   Alice. 0 = frontal sub-array (angle ~0 deg); a non-zero
#                   shift tests an oblique direction of arrival.
#   fig_name      : output figure file.
# ---------------------------------------------------------------------------
ALICES = [
    dict(name="Alice 1", target_xy=(750.0, 1750.0), frac_xy=None,
         subarray_shift=0.0, fig_name="fig3_step2_radial_vs_transversal.png"),
    dict(name="Alice 2", target_xy=None, frac_xy=(0.75, 0.25),
         subarray_shift=500.0, fig_name="fig3b_step2_alice2.png"),
]


def circular_diff(a, b):
    """Signed circular angular distance in [-pi, pi]."""
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def estimate_aoa_single_subarray(cal_csi_sub, u_sub_centered, steer_sign):
    """
    Estimate the AoA (in radians) on a single fixed sub-array of M=8 antennas.
    cal_csi_sub: calibrated complex CSI matrix of shape (8, 100).
    """
    X = cal_csi_sub[:, SUB_SC_IDX].copy()  # (8, 5)
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    X /= norms

    # Sample covariance matrix + forward-backward averaging + diagonal loading
    R = (X @ X.conj().T) / X.shape[1]
    J = np.fliplr(np.eye(M_SUB))
    R = 0.5 * (R + J @ R.conj() @ J)
    R += (DIAG_LOAD * np.trace(R).real / M_SUB) * np.eye(M_SUB)

    # Noise subspace (7 eigenvectors with smallest eigenvalues)
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, : M_SUB - 1]

    # MUSIC pseudo-spectrum
    arg = steer_sign * (2.0 * np.pi / LAMBDA) * u_sub_centered[:, None] * np.sin(GRID_RAD)[None, :]
    A = np.exp(1j * arg)
    proj = En.conj().T @ A
    spectrum = 1.0 / (np.sum(np.abs(proj) ** 2, axis=0) + 1e-12)

    peak_idx = np.argmax(spectrum)
    sharpness = spectrum[peak_idx] / (np.median(spectrum) + 1e-12)
    return GRID_RAD[peak_idx], sharpness


def sample_line_on_grid(origin_xy, direction_u, deltas_mm, quad_ids, user_pos, exclude_ids, max_snap_mm=4.0):
    """
    Snap points along a geometric line (origin_xy + delta * direction_u)
    to the nearest measured positions on the 5 mm grid.
    """
    quad_xy = user_pos[quad_ids, :2]
    selected_ids = []
    signed_dists = []

    for d in deltas_mm:
        target = origin_xy + d * direction_u
        dists_to_grid = np.linalg.norm(quad_xy - target, axis=1)
        nearest_local = np.argmin(dists_to_grid)
        if dists_to_grid[nearest_local] <= max_snap_mm:
            sid = int(quad_ids[nearest_local])
            if sid not in exclude_ids and sid not in selected_ids:
                selected_ids.append(sid)
                # Actual signed distance projected onto the line direction
                actual_delta = np.dot(user_pos[sid, :2] - origin_xy, direction_u)
                signed_dists.append(actual_delta)

    return np.array(selected_ids, dtype=int), np.array(signed_dists)


def run_alice(cfg, ant_pos, user_pos, axis, normal, quad_ids, calib_ids,
              freq_corr, ant_corr, steer_sign, data_dir):
    """Run threshold calibration + transverse and radial experiments for one Alice."""
    name = cfg["name"]
    quad_xy = user_pos[quad_ids, :2]
    print("\n" + "=" * 72)
    print(f"{name}")
    print("=" * 72)

    # 1. Select Alice
    if cfg["target_xy"] is not None:
        target_alice = np.array(cfg["target_xy"], dtype=float)
    else:
        xmin, ymin = quad_xy.min(axis=0)
        xmax, ymax = quad_xy.max(axis=0)
        fx, fy = cfg["frac_xy"]
        target_alice = np.array([xmin + fx * (xmax - xmin), ymin + fy * (ymax - ymin)])

    order = np.argsort(np.linalg.norm(quad_xy - target_alice, axis=1))
    alice_id = None
    for j in order[:10]:
        if int(quad_ids[j]) not in calib_ids:
            alice_id = int(quad_ids[j])
            break
    alice_pos = user_pos[alice_id]

    # Select the 8-antenna sub-array (centre X = Alice X + shift)
    sub_centers = np.array([np.mean(ant_pos[s: s + M_SUB], axis=0) for s in range(64 - M_SUB + 1)])
    best_s = int(np.argmin(np.abs(sub_centers[:, 0] - (alice_pos[0] + cfg["subarray_shift"]))))
    sub_slice = slice(best_s, best_s + M_SUB)
    sub_center = sub_centers[best_s]

    sub_ant_m = ant_pos[sub_slice] / 1000.0
    u_sub = np.dot(sub_ant_m[:, :2] - sub_center[:2] / 1000.0, axis)

    # Alice's enrolled reference angle computed from her known position
    phi_ref_rad = compute_true_aoa(alice_pos, sub_center, axis, normal)
    r_alice_mm = np.linalg.norm(alice_pos[:2] - sub_center[:2])

    print(f"Alice position (ID {alice_id}): ({alice_pos[0]:.1f}, {alice_pos[1]:.1f}) mm")
    print(f"Selected sub-array: antennas {best_s}..{best_s + M_SUB - 1} (center X = {sub_center[0]:.1f} mm)")
    print(f"Distance r_Alice = {r_alice_mm:.1f} mm | Reference angle phi_ref = {np.degrees(phi_ref_rad):.2f} deg")

    # 2. Threshold theta_0 (FRR = 5%) from the pure AoA estimation error
    #    |phi_hat_i - phi_true_i| on N=80 held-out samples within 100 mm of Alice
    dists_from_alice = np.linalg.norm(quad_xy - alice_pos[:2], axis=1)
    near_mask = (dists_from_alice > 0) & (dists_from_alice <= 100.0)
    near_candidates = [int(i) for i in quad_ids[near_mask] if int(i) not in calib_ids and int(i) != alice_id]

    rng = np.random.default_rng(seed=42)
    thresh_ids = rng.choice(near_candidates, size=min(80, len(near_candidates)), replace=False)

    csi_thresh = load_csi_samples(thresh_ids, data_dir)
    thresh_errors_rad = []
    for i, sid in enumerate(thresh_ids):
        cal_sub = apply_calibration(csi_thresh[i], freq_corr, ant_corr)[sub_slice]
        est_rad, _ = estimate_aoa_single_subarray(cal_sub, u_sub, steer_sign)
        true_i_rad = compute_true_aoa(user_pos[sid], sub_center, axis, normal)
        thresh_errors_rad.append(abs(circular_diff(est_rad, true_i_rad)))

    thresh_errors_rad = np.array(thresh_errors_rad)
    theta_0_rad = float(np.percentile(thresh_errors_rad, 95))
    theta_0_deg = np.degrees(theta_0_rad)
    d_teor_mm = theta_0_rad * r_alice_mm

    print(f"\n--- Authentication threshold (N={len(thresh_ids)} positions <= 100 mm, estimation error) ---")
    print(f"Threshold theta_0 (95th percentile, FRR = 5%) : {theta_0_deg:.2f} deg ({theta_0_rad:.4f} rad)")
    print(f"Theoretical geometric limit d_teor            : {d_teor_mm:.1f} mm")

    # Unit vectors: radial (sub-array -> Alice) and transverse (perpendicular)
    u_rad = (alice_pos[:2] - sub_center[:2]) / r_alice_mm
    u_trans = np.array([-u_rad[1], u_rad[0]])
    exclude_set = set(calib_ids).union({alice_id}).union(set(thresh_ids.tolist()))

    # 3. Transverse experiment (10 mm step from -550 to +550 mm)
    trans_deltas = np.arange(-550, 551, 10)
    trans_deltas = trans_deltas[trans_deltas != 0]
    trans_ids, trans_dists = sample_line_on_grid(
        alice_pos[:2], u_trans, trans_deltas, quad_ids, user_pos, exclude_set
    )

    csi_trans = load_csi_samples(trans_ids, data_dir)
    trans_err_deg = []
    for i in range(len(trans_ids)):
        cal_sub = apply_calibration(csi_trans[i], freq_corr, ant_corr)[sub_slice]
        est_rad, _ = estimate_aoa_single_subarray(cal_sub, u_sub, steer_sign)
        trans_err_deg.append(np.degrees(abs(circular_diff(est_rad, phi_ref_rad))))
    trans_err_deg = np.array(trans_err_deg)
    trans_rejected = trans_err_deg > theta_0_deg

    # Minimum transverse distance d* beyond which all tested Eve positions are rejected
    abs_trans = np.abs(trans_dists)
    order_t = np.argsort(abs_trans)
    abs_trans_sorted = abs_trans[order_t]
    rej_sorted = trans_rejected[order_t]

    d_star_mm = np.nan
    for idx in range(len(abs_trans_sorted)):
        if np.all(rej_sorted[idx:]):
            d_star_mm = abs_trans_sorted[idx]
            break

    print(f"\n--- Transverse experiment (N={len(trans_ids)} positions) ---")
    print(f"Minimum reliable rejection distance d*: {d_star_mm:.1f} mm (vs d_teor = {d_teor_mm:.1f} mm)")

    # 4. Radial experiment (Q1: ~20 mm step from -550 to +550 mm)
    rad_deltas = np.arange(-550, 551, 20)
    rad_deltas = rad_deltas[rad_deltas != 0]
    rad_ids, rad_dists = sample_line_on_grid(
        alice_pos[:2], u_rad, rad_deltas, quad_ids, user_pos, exclude_set
    )

    csi_rad = load_csi_samples(rad_ids, data_dir)
    rad_err_deg = []
    true_grid_offset_deg = []
    for i, sid in enumerate(rad_ids):
        cal_sub = apply_calibration(csi_rad[i], freq_corr, ant_corr)[sub_slice]
        est_rad, _ = estimate_aoa_single_subarray(cal_sub, u_sub, steer_sign)
        rad_err_deg.append(np.degrees(abs(circular_diff(est_rad, phi_ref_rad))))

        # True angular offset caused by the 5 mm grid discretisation
        true_cand_rad = compute_true_aoa(user_pos[sid], sub_center, axis, normal)
        true_grid_offset_deg.append(np.degrees(abs(circular_diff(true_cand_rad, phi_ref_rad))))

    rad_err_deg = np.array(rad_err_deg)
    true_grid_offset_deg = np.array(true_grid_offset_deg)
    rad_rejected = rad_err_deg > theta_0_deg

    n_rad = len(rad_ids)
    k_rej = int(np.sum(rad_rejected))
    rej_rate = k_rej / n_rad
    btest = binomtest(k_rej, n=n_rad, p=0.05, alternative="two-sided")
    ci_low, ci_high = btest.proportion_ci(confidence_level=0.95)

    print(f"\n--- Radial experiment - Q1 (N={n_rad} positions, ~20 mm step) ---")
    print(f"Mean true angular offset from 5 mm grid : {np.mean(true_grid_offset_deg):.3f} deg (max {np.max(true_grid_offset_deg):.3f} deg)")
    print(f"Rejected positions: {k_rej}/{n_rad} = {rej_rate * 100:.1f}% (95% binomial CI: [{ci_low * 100:.1f}%, {ci_high * 100:.1f}%])")
    print(f"Two-sided binomial test against p = 5%  : p-value = {btest.pvalue:.4f}")

    # 5. Figure: epsilon_auth vs. distance from Alice (transverse vs. radial)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    ax1.scatter(trans_dists[~trans_rejected], trans_err_deg[~trans_rejected], color="royalblue", s=25, label="Accepted (false acceptance)")
    ax1.scatter(trans_dists[trans_rejected], trans_err_deg[trans_rejected], color="crimson", s=25, label="Rejected (Eve detected)")
    ax1.axhline(theta_0_deg, color="black", linestyle="--", linewidth=1.5, label=f"Threshold $\\theta_0$ = {theta_0_deg:.2f}°")
    if not np.isnan(d_star_mm):
        ax1.axvline(d_star_mm, color="darkgreen", linestyle=":", linewidth=1.5, label=f"$d^*$ = {d_star_mm:.0f} mm ($d_{{teor}}$ = {d_teor_mm:.0f} mm)")
        ax1.axvline(-d_star_mm, color="darkgreen", linestyle=":", linewidth=1.5)
    ax1.set_xlabel("Transverse displacement from Alice [mm]")
    ax1.set_ylabel("Authentication error $\\epsilon_{auth}$ [degrees]")
    ax1.set_title(f"Transverse displacement (N={len(trans_ids)})")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8)

    ax2.scatter(rad_dists[~rad_rejected], rad_err_deg[~rad_rejected], color="royalblue", s=25, label="Accepted (blind zone)")
    ax2.scatter(rad_dists[rad_rejected], rad_err_deg[rad_rejected], color="crimson", s=25, label="Rejected")
    ax2.axhline(theta_0_deg, color="black", linestyle="--", linewidth=1.5, label=f"Threshold $\\theta_0$ = {theta_0_deg:.2f}°")
    ax2.set_xlabel("Radial displacement from Alice [mm] (<0: toward array)")
    ax2.set_title(f"Radial displacement - Q1 (N={n_rad}, rej={rej_rate*100:.1f}%, p={btest.pvalue:.3f})")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8)

    fig.suptitle(f"{name}: ID {alice_id}, r = {r_alice_mm:.0f} mm, "
                 f"$\\varphi_{{ref}}$ = {np.degrees(phi_ref_rad):.1f}°", fontsize=11)
    plt.tight_layout()
    plt.savefig(cfg["fig_name"], dpi=300)
    print(f"\nFigure saved to '{cfg['fig_name']}'")
    plt.close(fig)
    # Log exact calibration, threshold, and test sample IDs for this Alice
    log_experiment_ids(
        experiment_name=f"ULA_step2_{name.lower().replace(' ', '_')}",
        calib_ids=sorted(calib_ids),
        thresh_ids=np.sort(thresh_ids),
        test_ids=np.unique(np.concatenate([trans_ids, rad_ids])),
        extra_metadata={
            "alice_id": int(alice_id),
            "subarray": f"{best_s}-{best_s + M_SUB - 1}",
            "transversal_ids": [int(x) for x in trans_ids],
            "radial_ids": [int(x) for x in rad_ids],
        },
    )

    return dict(
        name=name, alice_id=alice_id, x_mm=float(alice_pos[0]), y_mm=float(alice_pos[1]),
        subarray=f"{best_s}-{best_s + M_SUB - 1}", r_mm=float(r_alice_mm),
        phi_ref_deg=float(np.degrees(phi_ref_rad)),
        theta0_deg=float(theta_0_deg), d_teor_mm=float(d_teor_mm), d_star_mm=float(d_star_mm),
        n_trans=int(len(trans_ids)), n_rad=int(n_rad), k_rej=k_rej,
        rej_rate=float(rej_rate), ci_low=float(ci_low), ci_high=float(ci_high),
        p_value=float(btest.pvalue),
        grid_offset_mean_deg=float(np.mean(true_grid_offset_deg)),
        grid_offset_max_deg=float(np.max(true_grid_offset_deg)),
    )


def main():
    data_dir = "ULA_lab_LoS"
    ant_pos, user_pos = load_positions(data_dir)
    _, axis, normal = get_ula_geometry(ant_pos, user_pos)

    # Load calibration parameters and steering sign from Step 1
    calib_data = np.load("ula_calib_params.npz")
    freq_corr = calib_data["freq_corr"]
    ant_corr = calib_data["ant_corr"]
    calib_ids = set(calib_data["calib_ids"].tolist())

    res1_data = np.load("ula_step1_results.npz")
    steer_sign = float(res1_data["steer_sign"])

    # Full lower-right quadrant (63,001 positions on the 5 mm grid)
    quad_mask = (user_pos[:, 0] > 0) & (user_pos[:, 1] < 2600)
    quad_ids = np.where(quad_mask)[0]

    results = [
        run_alice(cfg, ant_pos, user_pos, axis, normal, quad_ids, calib_ids,
                  freq_corr, ant_corr, steer_sign, data_dir)
        for cfg in ALICES
    ]

    # Summary over all Alice positions
    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"{'Alice':8s} {'r [mm]':>8s} {'phi_ref':>8s} {'theta_0':>8s} {'d_teor':>8s} {'d*':>7s} {'radial rej.':>14s} {'p-value':>8s}")
    for r in results:
        print(f"{r['name']:8s} {r['r_mm']:8.0f} {r['phi_ref_deg']:7.1f}d {r['theta0_deg']:7.2f}d "
              f"{r['d_teor_mm']:8.1f} {r['d_star_mm']:7.1f} "
              f"{r['k_rej']:>4d}/{r['n_rad']:<3d}={r['rej_rate']*100:4.1f}% {r['p_value']:8.4f}")

    k_tot = sum(r["k_rej"] for r in results)
    n_tot = sum(r["n_rad"] for r in results)
    pooled = binomtest(k_tot, n=n_tot, p=0.05, alternative="two-sided")
    ci = pooled.proportion_ci(confidence_level=0.95)
    print(f"\nPooled radial rejection: {k_tot}/{n_tot} = {100*k_tot/n_tot:.1f}% "
          f"(95% CI: [{ci.low*100:.1f}%, {ci.high*100:.1f}%]), p = {pooled.pvalue:.4f}")

    with open("ula_step2_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Summary saved to 'ula_step2_summary.json'")


if __name__ == "__main__":
    main()
