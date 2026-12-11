import os
import numpy as np
from scipy.stats import binomtest
import matplotlib.pyplot as plt
from data_loader import load_positions, load_csi_samples
from data_loader import load_positions, load_csi_samples
from sample_id_logger import log_experiment_ids
from step3a_dis_calibration import (
    N_ARRAYS,
    M_SUB,
    compute_true_aoa_dis,
    apply_dis_calibration,
)
from step3b_dis_music import circular_diff, estimate_aoa_dis_subarrays


def sample_line_ids(origin_xy, direction_u, deltas_mm, user_pos, exclude_set, max_snap_mm=4.0):
    """Snap 1D line points (origin_xy + delta * direction_u) to the nearest 5 mm grid samples."""
    xy = user_pos[:, :2]
    selected_ids = []
    signed_dists = []

    for d in deltas_mm:
        target = origin_xy + d * direction_u
        dists = np.linalg.norm(xy - target, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] <= max_snap_mm and idx not in exclude_set and idx not in selected_ids:
            selected_ids.append(idx)
            signed_dists.append(float(np.dot(user_pos[idx, :2] - origin_xy, direction_u)))

    return np.array(selected_ids, dtype=int), np.array(signed_dists)


def sample_disc_ids(center_xy, radius_mm, user_pos, exclude_set, step_mm=10.0):
    """Sample a regular 2D grid inside a disc of radius_mm around center_xy."""
    offsets = np.arange(-radius_mm, radius_mm + 1e-6, step_mm)
    gx, gy = np.meshgrid(offsets, offsets)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    pts = pts[np.linalg.norm(pts, axis=1) <= radius_mm]

    xy = user_pos[:, :2]
    selected_ids = []
    for off in pts:
        target = center_xy + off
        dists = np.linalg.norm(xy - target, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] <= 4.0 and idx not in exclude_set and idx not in selected_ids:
            selected_ids.append(idx)

    return np.array(selected_ids, dtype=int)


def get_or_compute_step4_aoas(all_needed_ids, data_dir, user_pos, centers, axes, normals,
                              freq_corr_all, ant_corr_all, u_arrays_centered, steer_signs,
                              cache_file="dis_step4_aoa_cache.npz"):
    """
    Load cached DIS AoAs if available; otherwise run MUSIC once on all needed IDs
    and save to cache_file so Step 4 never has to rerun MUSIC.
    """
    needed_sorted = np.unique(all_needed_ids)
    if os.path.exists(cache_file):
        cached = np.load(cache_file)
        if np.array_equal(cached["sample_ids"], needed_sorted):
            print(f"Loaded cached DIS AoAs for {len(needed_sorted)} positions from '{cache_file}'.")
            return (
                cached["sample_ids"],
                cached["est_aoas_rad"],
                cached["true_aoas_rad"],
                cached["valid_mask"],
            )

    print(f"Computing and caching DIS MUSIC AoAs for {len(needed_sorted)} Step 4 positions...")
    n_s = len(needed_sorted)
    est_aoas_rad = np.full((n_s, N_ARRAYS), np.nan)
    true_aoas_rad = np.full((n_s, N_ARRAYS), np.nan)
    valid_mask = np.zeros((n_s, N_ARRAYS), dtype=bool)

    batch_size = 500
    for start in range(0, n_s, batch_size):
        end = min(start + batch_size, n_s)
        batch_ids = needed_sorted[start:end]
        csi_batch = load_csi_samples(batch_ids, data_dir)

        for k, sid in enumerate(batch_ids):
            row = start + k
            cal_mat = apply_dis_calibration(csi_batch[k], freq_corr_all, ant_corr_all)
            est_rad, _, valid = estimate_aoa_dis_subarrays(cal_mat, u_arrays_centered, steer_signs)
            est_aoas_rad[row] = est_rad
            valid_mask[row] = valid
            for b in range(N_ARRAYS):
                true_aoas_rad[row, b] = compute_true_aoa_dis(user_pos[sid], centers[b], axes[b], normals[b])

    np.savez(
        cache_file,
        sample_ids=needed_sorted,
        est_aoas_rad=est_aoas_rad,
        true_aoas_rad=true_aoas_rad,
        valid_mask=valid_mask,
    )
    print(f"Saved AoA cache to '{cache_file}'.")
    return needed_sorted, est_aoas_rad, true_aoas_rad, valid_mask


def calibrate_or_thresholds(est_err_deg, valid_mask, arrays, target_frr=0.05):
    """
    Calibrate per-array thresholds for the OR fusion rule on Alice's held-out samples
    so that the joint false rejection rate matches target_frr (5%).
    Starts from Bonferroni q = target_frr / B and adjusts via binary search.
    """
    B = len(arrays)
    n_samples = est_err_deg.shape[0]

    def eval_frr(q_per_array):
        thresh_b = np.zeros(B)
        for idx_b, b in enumerate(arrays):
            v = valid_mask[:, b]
            if np.sum(v) > 0:
                thresh_b[idx_b] = np.percentile(est_err_deg[v, b], 100.0 * (1.0 - q_per_array))
            else:
                thresh_b[idx_b] = np.inf

        rejected = np.zeros(n_samples, dtype=bool)
        for idx_b, b in enumerate(arrays):
            v = valid_mask[:, b]
            rejected[v] |= est_err_deg[v, b] > thresh_b[idx_b]
        return float(np.mean(rejected)), thresh_b

    # Start at Bonferroni alpha / B, then refine with binary search
    q_init = target_frr / max(B, 1)
    frr_init, thresh_init = eval_frr(q_init)
    if abs(frr_init - target_frr) <= 0.0125:
        return thresh_init

    lo, hi = 0.001, 0.30
    best_q = q_init
    best_diff = abs(frr_init - target_frr)
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        frr_mid, _ = eval_frr(mid)
        if abs(frr_mid - target_frr) < best_diff:
            best_diff = abs(frr_mid - target_frr)
            best_q = mid
        if frr_mid < target_frr:
            lo = mid
        else:
            hi = mid

    _, best_thresh = eval_frr(best_q)
    return best_thresh


def calibrate_euclidean_threshold(est_err_deg, valid_mask, arrays, target_frr=0.05):
    """
    Calibrate the single threshold for the Euclidean norm fusion rule
    epsilon_comb = sqrt(sum_b epsilon_{auth,b}^2) at (1 - target_frr) quantile.
    """
    comb_vals = []
    for i in range(est_err_deg.shape[0]):
        active = [b for b in arrays if valid_mask[i, b]]
        if len(active) > 0:
            comb_vals.append(np.sqrt(np.sum(est_err_deg[i, active] ** 2)))
    return float(np.percentile(comb_vals, 100.0 * (1.0 - target_frr)))


def apply_fusion_decision(auth_err_deg, valid_mask, arrays, rule, threshold_param):
    """
    Return boolean rejection array (True = rejected as Eve) for a set of candidate positions.
    Only arrays with valid estimates (within +/- 35° and peak/median >= 2) participate.
    """
    n_samples = auth_err_deg.shape[0]
    rejected = np.zeros(n_samples, dtype=bool)
    has_valid = np.zeros(n_samples, dtype=bool)

    if rule == "OR":
        for idx_b, b in enumerate(arrays):
            v = valid_mask[:, b]
            has_valid |= v
            rejected[v] |= auth_err_deg[v, b] > threshold_param[idx_b]
    elif rule == "Euclidean":
        for i in range(n_samples):
            active = [b for b in arrays if valid_mask[i, b]]
            if len(active) > 0:
                has_valid[i] = True
                comb = np.sqrt(np.sum(auth_err_deg[i, active] ** 2))
                rejected[i] = comb > threshold_param
    else:
        raise ValueError(f"Unknown fusion rule: {rule}")

    return rejected, has_valid


def compute_dstar_2d(cand_xy, alice_xy, rejected, has_valid):
    """
    Compute minimum 2D distance d* (mm) from Alice beyond which ALL valid
    impostor positions in the 2D disc are rejected. Returns np.nan if blind zone persists.
    """
    valid_idx = np.where(has_valid)[0]
    dists = np.linalg.norm(cand_xy[valid_idx] - alice_xy, axis=1)
    rej = rejected[valid_idx]

    order = np.argsort(dists)
    dists_s = dists[order]
    rej_s = rej[order]

    for k in range(len(dists_s)):
        if dists_s[k] > 5.0 and np.all(rej_s[k:]):
            return float(dists_s[k])
    return np.nan


def format_rate_ci(k, n):
    """Format k/n percentage and 95% exact binomial confidence interval."""
    if n == 0:
        return "0/0 (N/A)"
    res = binomtest(k, n=n, p=0.05)
    ci = res.proportion_ci(confidence_level=0.95)
    return f"{k}/{n} = {100.0 * k / n:.1f}% (95% CI: [{100.0 * ci.low:.1f}%, {100.0 * ci.high:.1f}%])"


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
    all_calib_set = set(calib["all_calib_ids"].tolist())

    step3 = np.load("dis_step3_results.npz")
    steer_signs = step3["steer_signs"]
    u_arrays_centered = step3["u_arrays_centered"]

    # 1. Select 2 Alice positions in opposite quadrants (bottom-right & top-left)
    targets_alice = [
        ("Alice 1 (Bottom-Right Q)", np.array([750.0, 1750.0])),
        ("Alice 2 (Top-Left Q)", np.array([-750.0, 3400.0])),
    ]
    alice_records = []
    rng = np.random.default_rng(seed=2026)

    for label, target_xy in targets_alice:
        dists = np.linalg.norm(user_pos[:, :2] - target_xy, axis=1)
        order = np.argsort(dists)
        alice_id = next(int(i) for i in order if int(i) not in all_calib_set)
        alice_xy = user_pos[alice_id, :2]

        # 80 held-out threshold calibration samples within 100 mm of Alice
        near_cands = [
            int(i) for i in np.where((dists > 0) & (dists <= 100.0))[0]
            if int(i) not in all_calib_set and int(i) != alice_id
        ]
        thresh_ids = np.sort(rng.choice(near_cands, size=min(80, len(near_cands)), replace=False))

        # 2D disc around Alice (radius 200 mm, 10 mm grid) for coverage maps, d*, and ROC
        exclude_disc = all_calib_set.union({alice_id}).union(set(thresh_ids.tolist()))
        disc_ids = sample_disc_ids(alice_xy, radius_mm=200.0, user_pos=user_pos, exclude_set=exclude_disc, step_mm=10.0)

        alice_records.append({
            "label": label,
            "alice_id": alice_id,
            "alice_xy": alice_xy,
            "thresh_ids": thresh_ids,
            "disc_ids": disc_ids,
        })

    # Radial blind-zone lines through Alice 1 with respect to BS 0 and BS 2 (for Q2)
    a1_xy = alice_records[0]["alice_xy"]
    u_rad_bs0 = (a1_xy - centers[0, :2]) / np.linalg.norm(a1_xy - centers[0, :2])
    u_rad_bs2 = (a1_xy - centers[2, :2]) / np.linalg.norm(a1_xy - centers[2, :2])
    rad_deltas = np.arange(-500, 501, 20)
    rad_deltas = rad_deltas[rad_deltas != 0]

    excl_a1 = all_calib_set.union({alice_records[0]["alice_id"]}).union(set(alice_records[0]["thresh_ids"].tolist()))
    rad_bs0_ids, rad_bs0_dists = sample_line_ids(a1_xy, u_rad_bs0, rad_deltas, user_pos, excl_a1)
    rad_bs2_ids, rad_bs2_dists = sample_line_ids(a1_xy, u_rad_bs2, rad_deltas, user_pos, excl_a1)

    # 2. Collinear setup for Q4: Facing corner pair BS 1 (-1699, 823) & BS 5 (+1699, 4301)
    # The line joining BS 1 and BS 5 passes directly through the bottom-left and top-right quadrants
    c1, c5 = centers[1, :2], centers[5, :2]
    u_collinear = (c5 - c1) / np.linalg.norm(c5 - c1)
    # Place Q4 Alice on the BS1-BS5 line inside the bottom-left user quadrant (t ~ 1300 mm from BS 1)
    target_q4_alice = c1 + 1300.0 * u_collinear
    q4_dists_to_line = np.linalg.norm(user_pos[:, :2] - target_q4_alice, axis=1)
    q4_alice_id = next(int(i) for i in np.argsort(q4_dists_to_line) if int(i) not in all_calib_set)
    q4_alice_xy = user_pos[q4_alice_id, :2]

    q4_near = [
        int(i) for i in np.where((np.linalg.norm(user_pos[:, :2] - q4_alice_xy, axis=1) > 0) &
                                 (np.linalg.norm(user_pos[:, :2] - q4_alice_xy, axis=1) <= 100.0))[0]
        if int(i) not in all_calib_set and int(i) != q4_alice_id
    ]
    q4_thresh_ids = np.sort(rng.choice(q4_near, size=min(80, len(q4_near)), replace=False))
    excl_q4 = all_calib_set.union({q4_alice_id}).union(set(q4_thresh_ids.tolist()))
    q4_line_deltas = np.arange(-500, 501, 20)
    q4_line_deltas = q4_line_deltas[q4_line_deltas != 0]
    q4_eve_ids, q4_eve_dists = sample_line_ids(q4_alice_xy, u_collinear, q4_line_deltas, user_pos, excl_q4)

    # Gather all sample IDs and load/compute cached AoAs once
    all_ids = list(all_calib_set)
    for rec in alice_records:
        all_ids.extend([rec["alice_id"]])
        all_ids.extend(rec["thresh_ids"].tolist())
        all_ids.extend(rec["disc_ids"].tolist())
    all_ids.extend(rad_bs0_ids.tolist())
    all_ids.extend(rad_bs2_ids.tolist())
    all_ids.extend([q4_alice_id])
    all_ids.extend(q4_thresh_ids.tolist())
    all_ids.extend(q4_eve_ids.tolist())

    sample_ids, est_aoas_rad, true_aoas_rad, valid_mask = get_or_compute_step4_aoas(
        all_ids, data_dir, user_pos, centers, axes, normals,
        freq_corr_all, ant_corr_all, u_arrays_centered, steer_signs
    )
    id_to_row = {int(sid): idx for idx, sid in enumerate(sample_ids)}

    # Log exact DIS Step 4 calibration, threshold, and test IDs for Alice 1, Alice 2, and Q4 Collinear
    all_calib_sorted = np.array(sorted(all_calib_set), dtype=int)

    log_experiment_ids(
        experiment_name="DIS_step4_alice1_bottom_right",
        calib_ids=all_calib_sorted,
        thresh_ids=alice_records[0]["thresh_ids"],
        test_ids=np.unique(np.concatenate([alice_records[0]["disc_ids"], rad_bs0_ids, rad_bs2_ids])),
        extra_metadata={
            "alice_id": int(alice_records[0]["alice_id"]),
            "disc_ids": [int(x) for x in alice_records[0]["disc_ids"]],
            "rad_bs0_ids": [int(x) for x in rad_bs0_ids],
            "rad_bs2_ids": [int(x) for x in rad_bs2_ids],
        },
    )

    log_experiment_ids(
        experiment_name="DIS_step4_alice2_top_left",
        calib_ids=all_calib_sorted,
        thresh_ids=alice_records[1]["thresh_ids"],
        test_ids=np.unique(alice_records[1]["disc_ids"]),
        extra_metadata={
            "alice_id": int(alice_records[1]["alice_id"]),
            "disc_ids": [int(x) for x in alice_records[1]["disc_ids"]],
        },
    )

    log_experiment_ids(
        experiment_name="DIS_step4_q4_collinear",
        calib_ids=all_calib_sorted,
        thresh_ids=q4_thresh_ids,
        test_ids=np.unique(q4_eve_ids),
        extra_metadata={
            "alice_id": int(q4_alice_id),
            "collinear_eve_ids": [int(x) for x in q4_eve_ids],
        },
    )



    def get_subset_arrays(id_list, ref_alice_id):
        """Return (est_err_deg, auth_err_deg, valid_sub) for id_list relative to ref_alice_id."""
        rows = [id_to_row[int(i)] for i in id_list]
        ref_row = id_to_row[int(ref_alice_id)]
        phi_ref_rad = true_aoas_rad[ref_row]  # Ground-truth reference AoA of Alice per array

        est_err = np.degrees(np.abs(circular_diff(est_aoas_rad[rows], true_aoas_rad[rows])))
        auth_err = np.degrees(np.abs(circular_diff(est_aoas_rad[rows], phi_ref_rad[None, :])))
        val = valid_mask[rows]
        return est_err, auth_err, val

    # Define cooperative configurations (B = 1, 2, 4, 8)
    configs_alice1 = {
        "B=1 (BS 0 frontal)": [0],
        "B=2 Perp (0, 2)": [0, 2],
        "B=2 Facing (0, 4)": [0, 4],
        "B=4 Cardinal (0,2,4,6)": [0, 2, 4, 6],
        "B=4 Diagonal (1,3,5,7)": [1, 3, 5, 7],
        "B=4 Asymmetric (0,1,6,7)": [0, 1, 6, 7],
        "B=8 All Arrays": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    configs_alice2 = {
        "B=1 (BS 4 frontal)": [4],
        "B=2 Perp (2, 4)": [2, 4],
        "B=2 Facing (0, 4)": [0, 4],
        "B=4 Cardinal (0,2,4,6)": [0, 2, 4, 6],
        "B=4 Diagonal (1,3,5,7)": [1, 3, 5, 7],
        "B=8 All Arrays": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    alice_configs = [configs_alice1, configs_alice2]

    # 3. Evaluate configurations across both Alice positions and both fusion rules
    dstar_summary = {0: {"OR": {}, "Euclidean": {}}, 1: {"OR": {}, "Euclidean": {}}}

    for a_idx, rec in enumerate(alice_records):
        print("\n" + "=" * 88)
        print(f"STEP 4 RESULTS — {rec['label']} (ID {rec['alice_id']} at ({rec['alice_xy'][0]:.1f}, {rec['alice_xy'][1]:.1f}) mm)")
        print(f"Threshold calibration N = {len(rec['thresh_ids'])} (<=100 mm) | 2D Evaluation Disc N = {len(rec['disc_ids'])} (<=200 mm)")
        print("=" * 88)

        th_est_err, _, th_val = get_subset_arrays(rec["thresh_ids"], rec["alice_id"])
        _, disc_auth_err, disc_val = get_subset_arrays(rec["disc_ids"], rec["alice_id"])
        disc_xy = user_pos[rec["disc_ids"], :2]
        disc_dists = np.linalg.norm(disc_xy - rec["alice_xy"], axis=1)
        impostor_mask = disc_dists >= 50.0  # Impostors at least 5 cm away from Alice

        for cfg_name, arrs in alice_configs[a_idx].items():
            for rule in ["OR", "Euclidean"]:
                if rule == "OR":
                    th_param = calibrate_or_thresholds(th_est_err, th_val, arrs, target_frr=0.05)
                else:
                    th_param = calibrate_euclidean_threshold(th_est_err, th_val, arrs, target_frr=0.05)

                # Empirical FRR on held-out Alice samples
                rej_th, val_th = apply_fusion_decision(th_est_err, th_val, arrs, rule, th_param)
                frr_k, frr_n = int(np.sum(rej_th & val_th)), int(np.sum(val_th))

                # Impostor rejection rate (for r >= 50 mm in 2D disc) & d*
                rej_disc, val_disc = apply_fusion_decision(disc_auth_err, disc_val, arrs, rule, th_param)
                imp_valid = impostor_mask & val_disc
                det_k, det_n = int(np.sum(rej_disc & imp_valid)), int(np.sum(imp_valid))
                d_star = compute_dstar_2d(disc_xy, rec["alice_xy"], rej_disc, val_disc)
                dstar_summary[a_idx][rule][cfg_name] = d_star

                d_str = f"{d_star:5.1f} mm" if not np.isnan(d_star) else "  Blind "
                print(
                    f"{cfg_name:<24} | {rule:<9} | FRR: {format_rate_ci(frr_k, frr_n):<29} "
                    f"| Det(r>=5cm): {format_rate_ci(det_k, det_n):<30} | d*: {d_str}"
                )

    # 4. Q2: Blind-zone removal along BS 0 and BS 2 radial lines through Alice 1
    print("\n" + "=" * 88)
    print("QUESTION Q2 — Blind-Zone Removal on Radial Lines through Alice 1")
    print("=" * 88)
    th_est_a1, _, th_val_a1 = get_subset_arrays(alice_records[0]["thresh_ids"], alice_records[0]["alice_id"])
    _, rad0_auth, rad0_val = get_subset_arrays(rad_bs0_ids, alice_records[0]["alice_id"])
    _, rad2_auth, rad2_val = get_subset_arrays(rad_bs2_ids, alice_records[0]["alice_id"])

    q2_configs = [("B=1 (BS 0)", [0]), ("B=2 Perp (0, 2)", [0, 2]), ("B=8 All", list(range(8)))]
    for cfg_name, arrs in q2_configs:
        for rule in ["OR", "Euclidean"]:
            th_p = (calibrate_or_thresholds(th_est_a1, th_val_a1, arrs, 0.05) if rule == "OR"
                    else calibrate_euclidean_threshold(th_est_a1, th_val_a1, arrs, 0.05))
            r0_rej, r0_v = apply_fusion_decision(rad0_auth, rad0_val, arrs, rule, th_p)
            r2_rej, r2_v = apply_fusion_decision(rad2_auth, rad2_val, arrs, rule, th_p)
            print(
                f"{cfg_name:<16} | {rule:<9} | BS0 radial line rej: {format_rate_ci(int(np.sum(r0_rej & r0_v)), int(np.sum(r0_v))):<30} "
                f"| BS2 radial line rej: {format_rate_ci(int(np.sum(r2_rej & r2_v)), int(np.sum(r2_v)))}"
            )

    # 5. Q4: Collinear failure (facing pair BS 1 & BS 5) vs. recovery with 3rd non-collinear array (BS 2)
    print("\n" + "=" * 88)
    print(f"QUESTION Q4 — Collinear Case (Alice ID {q4_alice_id} on BS 1—BS 5 line, N_Eve={len(q4_eve_ids)})")
    print("=" * 88)
    q4_th_est, _, q4_th_val = get_subset_arrays(q4_thresh_ids, q4_alice_id)
    _, q4_eve_auth, q4_eve_val = get_subset_arrays(q4_eve_ids, q4_alice_id)

    q4_results_plot = {}
    for cfg_name, arrs in [("B=2 Collinear (1, 5)", [1, 5]), ("B=3 Non-Collinear (1, 5, 2)", [1, 5, 2])]:
        for rule in ["OR", "Euclidean"]:
            th_p = (calibrate_or_thresholds(q4_th_est, q4_th_val, arrs, 0.05) if rule == "OR"
                    else calibrate_euclidean_threshold(q4_th_est, q4_th_val, arrs, 0.05))
            rej_q4, val_q4 = apply_fusion_decision(q4_eve_auth, q4_eve_val, arrs, rule, th_p)
            k_q4, n_q4 = int(np.sum(rej_q4 & val_q4)), int(np.sum(val_q4))
            print(f"{cfg_name:<28} | {rule:<9} | Collinear line rejection: {format_rate_ci(k_q4, n_q4)}")
            if rule == "Euclidean":
                # Store combined error along collinear line for Figure 5
                comb_q4 = np.array([
                    np.sqrt(np.sum(q4_eve_auth[i, [b for b in arrs if q4_eve_val[i, b]]] ** 2))
                    for i in range(len(q4_eve_ids))
                ])
                q4_results_plot[cfg_name] = (q4_eve_dists, comb_q4, th_p, rej_q4)

    # =========================================================================
    # REQUIRED FIGURE 4 (Checkpoint 4): ROC Curves (FAR vs FRR) for B=1,2,4,8
    # =========================================================================
    fig, axes_roc = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    frr_grid = np.linspace(0.005, 0.25, 50)
    roc_configs = [
        ("B=1 (BS 0)", [0], "gray", "-."),
        ("B=2 Perp (0,2)", [0, 2], "tab:blue", "--"),
        ("B=4 Cardinal (0,2,4,6)", [0, 2, 4, 6], "tab:green", "-"),
        ("B=8 All Arrays", list(range(8)), "crimson", "-"),
    ]

    _, disc_auth_a1, disc_val_a1 = get_subset_arrays(alice_records[0]["disc_ids"], alice_records[0]["alice_id"])
    disc_dists_a1 = np.linalg.norm(user_pos[alice_records[0]["disc_ids"], :2] - a1_xy, axis=1)
    imp_a1 = (disc_dists_a1 >= 50.0)

    for ax_idx, rule in enumerate(["OR", "Euclidean"]):
        ax = axes_roc[ax_idx]
        for label, arrs, col, ls in roc_configs:
            far_curve = []
            for target_frr in frr_grid:
                th_p = (calibrate_or_thresholds(th_est_a1, th_val_a1, arrs, target_frr) if rule == "OR"
                        else calibrate_euclidean_threshold(th_est_a1, th_val_a1, arrs, target_frr))
                rej_d, val_d = apply_fusion_decision(disc_auth_a1, disc_val_a1, arrs, rule, th_p)
                valid_imp = imp_a1 & val_d
                far = 1.0 - np.mean(rej_d[valid_imp])  # False Acceptance Rate (impostors r >= 50 mm accepted)
                far_curve.append(100.0 * far)

            ax.plot(100.0 * frr_grid, far_curve, color=col, linestyle=ls, linewidth=2, label=label)

        ax.axvline(5.0, color="black", linestyle=":", linewidth=1.2, label="Target FRR = 5%")
        ax.set_xlabel("False Rejection Rate (FRR) [%]")
        ax.set_title(f"ROC Curve — {rule} Fusion Rule (Alice 1, Impostors r >= 50 mm)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8.5)

    axes_roc[0].set_ylabel("False Acceptance Rate (FAR) [%]")
    plt.tight_layout()
    plt.savefig("fig4_dis_roc_curves.png", dpi=300)
    print("\nSaved 'fig4_dis_roc_curves.png' (Checkpoint 4)")

    # =========================================================================
    # REQUIRED FIGURE 5: d* vs. B (Q3) and Collinear Case (Q4)
    # =========================================================================
    fig, (ax_q3, ax_q4) = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: d* vs B (Q3)
    b_vals = [1, 2, 4, 8]
    cfg_keys_a1 = ["B=1 (BS 0 frontal)", "B=2 Perp (0, 2)", "B=4 Cardinal (0,2,4,6)", "B=8 All Arrays"]
    cfg_keys_a2 = ["B=1 (BS 4 frontal)", "B=2 Perp (2, 4)", "B=4 Cardinal (0,2,4,6)", "B=8 All Arrays"]

    for rule, marker, ls in [("OR", "o", "--"), ("Euclidean", "s", "-")]:
        y1 = [dstar_summary[0][rule][k] for k in cfg_keys_a1]
        y2 = [dstar_summary[1][rule][k] for k in cfg_keys_a2]
        ax_q3.plot(b_vals, y1, marker=marker, linestyle=ls, linewidth=2, label=f"Alice 1 — {rule}")
        ax_q3.plot(b_vals, y2, marker=marker, linestyle=ls, linewidth=2, alpha=0.75, label=f"Alice 2 — {rule}")

    ax_q3.annotate("B=1: Infinite blind zone\n(radial line unrejected)", xy=(1.05, 160), fontsize=8.5, color="dimgray")
    ax_q3.set_xticks(b_vals)
    ax_q3.set_xlabel("Number of Cooperating Arrays (B)")
    ax_q3.set_ylabel("Minimum 2D Rejection Radius $d^*$ [mm]")
    ax_q3.set_title("Q3: Rejection Radius $d^*$ vs. Number of Arrays B")
    ax_q3.set_ylim(0, 210)
    ax_q3.grid(True, linestyle="--", alpha=0.5)
    ax_q3.legend(fontsize=8)

    # Right panel: Collinear case (Q4)
    d_col2, err_col2, th_col2, _ = q4_results_plot["B=2 Collinear (1, 5)"]
    d_col3, err_col3, th_col3, _ = q4_results_plot["B=3 Non-Collinear (1, 5, 2)"]

    ax_q4.plot(d_col2, err_col2, "o-", color="crimson", markersize=4, label="B=2 Collinear (BS 1 + BS 5)")
    ax_q4.axhline(th_col2, color="crimson", linestyle="--", linewidth=1.2, label=f"Threshold B=2 ({th_col2:.2f}°)")
    ax_q4.plot(d_col3, err_col3, "s-", color="navy", markersize=4, label="B=3 + Non-Collinear (BS 1 + BS 5 + BS 2)")
    ax_q4.axhline(th_col3, color="navy", linestyle=":", linewidth=1.2, label=f"Threshold B=3 ({th_col3:.2f}°)")
    ax_q4.set_xlabel("Displacement along BS 1—BS 5 Collinear Line [mm]")
    ax_q4.set_ylabel("Combined Error $\\epsilon_{comb}$ [degrees]")
    ax_q4.set_title(f"Q4: Collinear Failure (B=2) vs. Recovery (B=3), N={len(q4_eve_ids)}")
    ax_q4.set_ylim(0, 18)
    ax_q4.grid(True, linestyle="--", alpha=0.5)
    ax_q4.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("fig5_dis_dstar_and_q4_collinear.png", dpi=300)
    print("Saved 'fig5_dis_dstar_and_q4_collinear.png'")

    # =========================================================================
    # REQUIRED FIGURE 6: 2D Coverage Maps around Alice 1 for B=1, B=2, B=8 (Q2)
    # =========================================================================
    fig, axes_cov = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    cov_panels = [
        ("B=1 (BS 0 only)", [0]),
        ("B=2 Perpendicular (BS 0 + BS 2)", [0, 2]),
        ("B=8 All Arrays (Euclidean)", list(range(8))),
    ]
    disc_rel_xy = user_pos[alice_records[0]["disc_ids"], :2] - a1_xy

    for idx_p, (title, arrs) in enumerate(cov_panels):
        ax = axes_cov[idx_p]
        th_p = calibrate_euclidean_threshold(th_est_a1, th_val_a1, arrs, target_frr=0.05)
        rej_d, val_d = apply_fusion_decision(disc_auth_a1, disc_val_a1, arrs, "Euclidean", th_p)

        acc = (~rej_d) & val_d
        rej = rej_d & val_d
        ax.scatter(disc_rel_xy[rej, 0], disc_rel_xy[rej, 1], c="crimson", s=22, alpha=0.8, label="Rejected (Eve)")
        ax.scatter(disc_rel_xy[acc, 0], disc_rel_xy[acc, 1], c="royalblue", s=22, alpha=0.85, label="Accepted (Blind zone)")
        ax.scatter([0], [0], c="gold", edgecolors="black", s=110, marker="*", zorder=6, label="Alice")

        # Overlay radial lines through Alice for each participating array
        t_line = np.linspace(-210, 210, 50)
        for b in arrs:
            u_b = (a1_xy - centers[b, :2]) / np.linalg.norm(a1_xy - centers[b, :2])
            ax.plot(t_line * u_b[0], t_line * u_b[1], "k--", linewidth=1.0, alpha=0.65)

        ax.set_xlim(-210, 210)
        ax.set_ylim(-210, 210)
        ax.set_aspect("equal")
        ax.set_xlabel("$\\Delta X$ from Alice [mm]")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        if idx_p == 0:
            ax.set_ylabel("$\\Delta Y$ from Alice [mm]")
            ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig("fig6_dis_2d_coverage_maps.png", dpi=300)
    print("Saved 'fig6_dis_2d_coverage_maps.png'")
    plt.show()


if __name__ == "__main__":
    main()