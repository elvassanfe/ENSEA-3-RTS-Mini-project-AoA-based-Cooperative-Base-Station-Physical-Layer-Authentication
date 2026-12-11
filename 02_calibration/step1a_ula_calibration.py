import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
from data_loader import load_positions, get_quadrant_subset, load_csi_samples

# Physical constants of the Massive MIMO testbed
FC = 2.61e9                     # Carrier frequency: 2.61 GHz
DF = 200e3                      # Subcarrier spacing: 200 kHz
C = 299792458.0                 # Speed of light [m/s]
LAMBDA = C / FC                 # Wavelength (~0.1146 m)
N_SUB = 100                     # 100 OFDM subcarriers

K_IDX = np.arange(N_SUB) - (N_SUB // 2)   # Indices -50 to +49
SUB_FREQS = FC + K_IDX * DF               # Exact subcarrier frequencies [Hz]


def get_ula_geometry(ant_pos, user_pos):
    """Compute the ULA centre (mm), unit axis and inward-pointing normal."""
    center = np.mean(ant_pos, axis=0)
    axis = ant_pos[-1, :2] - ant_pos[0, :2]
    axis = axis / np.linalg.norm(axis)

    normal = np.array([-axis[1], axis[0]])
    if np.dot(np.mean(user_pos[:, :2], axis=0) - center[:2], normal) < 0:
        normal = -normal
    return center, axis, normal


def compute_true_aoa(pos, center, axis, normal):
    """Compute the true angle of arrival (radians) with respect to the array normal."""
    vec = pos[:2] - center[:2]
    return np.arctan2(np.dot(vec, axis), np.dot(vec, normal))


def select_calibration_ids(quad_ids, user_pos, ula_center, axis, normal, n_bins=20):
    """Select ~20 samples evenly spread over the angular range of the quadrant."""
    angles = np.array([compute_true_aoa(user_pos[i], ula_center, axis, normal) for i in quad_ids])
    bins = np.linspace(angles.min(), angles.max(), n_bins + 1)

    calib_ids = []
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (angles >= bins[b]) & (angles < bins[b + 1])
        else:
            mask = (angles >= bins[b]) & (angles <= bins[b + 1])

        candidates = np.where(mask)[0]
        if len(candidates) > 0:
            bin_center = 0.5 * (bins[b] + bins[b + 1])
            best_idx = candidates[np.argmin(np.abs(angles[candidates] - bin_center))]
            calib_ids.append(quad_ids[best_idx])

    calib_ids = np.unique(calib_ids)
    test_ids = np.setdiff1d(quad_ids, calib_ids)
    return calib_ids, test_ids


def fit_calibration(csi_calib, user_pos_calib, ant_pos, phase_sign):
    """
    Estimate the frequency-domain corrections (IQ imbalance + SFO/STO) and the
    per-antenna corrections, following Li et al. (2022), Section III.
    """
    n_cal, _, n_sub = csi_calib.shape
    ant_m = ant_pos / 1000.0
    user_m = user_pos_calib / 1000.0

    # 1. Remove the theoretical direct-path (LoS) propagation phase
    residual = np.zeros_like(csi_calib)
    for s in range(n_cal):
        dists = np.linalg.norm(ant_m - user_m[s], axis=1)
        los_phase = phase_sign * (2.0 * np.pi / C) * np.outer(dists, SUB_FREQS)
        residual[s] = csi_calib[s] * np.exp(-1j * los_phase)

    # 2. Frequency calibration (aligned on the central subcarrier k=50)
    ref_sub = n_sub // 2
    freq_aligned = residual * np.conj(residual[:, :, [ref_sub]])
    mean_freq_phase = np.unwrap(np.angle(np.sum(freq_aligned, axis=(0, 1))))

    def freq_distortion_model(params, k):
        eps_g, zeta_t, eps_p, zeta_lin, eta_0 = params
        iq_term = np.arctan(eps_g * np.sin(k * zeta_t + eps_p) / np.cos(k * zeta_t))
        return iq_term + k * zeta_lin + eta_0

    p0 = [1.0, -0.02, 0.1, -0.03, 0.0]
    opt = least_squares(lambda p: freq_distortion_model(p, K_IDX) - mean_freq_phase, p0, method="lm")
    freq_corr = np.exp(-1j * freq_distortion_model(opt.x, K_IDX))

    # 3. Per-antenna calibration (referenced to antenna 0 to cancel the random CPO)
    res_after_freq = residual * freq_corr[None, None, :]
    ant_aligned = res_after_freq * np.conj(res_after_freq[:, [0], :])
    complex_sum = np.sum(ant_aligned, axis=(0, 2))
    coherence = np.mean(np.abs(complex_sum)) / (n_cal * n_sub)

    xi_ant = np.angle(complex_sum)
    ant_corr = np.exp(-1j * xi_ant)

    return freq_corr, ant_corr, coherence


def apply_calibration(csi, freq_corr, ant_corr):
    """Apply the frequency and per-antenna calibration vectors to a CSI matrix."""
    return csi * freq_corr[None, :] * ant_corr[:, None]


def main():
    data_dir = "ULA_lab_LoS"
    ant_pos, user_pos = load_positions(data_dir)
    ula_center, axis, normal = get_ula_geometry(ant_pos, user_pos)

    # Select the quadrant subset and strictly separate calibration / test sets
    quad_ids = get_quadrant_subset(user_pos, max_samples=3000)
    calib_ids, test_ids = select_calibration_ids(quad_ids, user_pos, ula_center, axis, normal, n_bins=20)
    print(f"Calibration samples: {len(calib_ids)} | Test samples: {len(test_ids)}")

    csi_calib = load_csi_samples(calib_ids, data_dir)

    # Automatic selection of the phase sign (+/-) from the coherence over the 20 points
    best_sign = -1.0
    best_coh = -1.0
    best_corr = None

    for sign in [-1.0, 1.0]:
        f_corr, a_corr, coh = fit_calibration(csi_calib, user_pos[calib_ids], ant_pos, phase_sign=sign)
        print(f"Sign {sign:+.0f} -> Phase coherence after calibration: {coh:.4f}")
        if coh > best_coh:
            best_coh = coh
            best_sign = sign
            best_corr = (f_corr, a_corr)

    freq_corr, ant_corr = best_corr
    print(f"Selected phase sign: {best_sign:+.0f}")

    # Save the calibration parameters and the ID lists
    np.savez(
        "ula_calib_params.npz",
        freq_corr=freq_corr,
        ant_corr=ant_corr,
        phase_sign=best_sign,
        calib_ids=calib_ids,
        test_ids=test_ids,
    )
    print("Parameters saved to 'ula_calib_params.npz'")

    # --- Sanity check on one test sample (central sub-array: antennas 28 to 35) ---
    test_sid = test_ids[len(test_ids) // 2]
    raw_csi = load_csi_samples([test_sid], data_dir)[0]
    cal_csi = apply_calibration(raw_csi, freq_corr, ant_corr)

    sub_idx = np.arange(28, 36)
    sub_ant_m = ant_pos[sub_idx] / 1000.0
    user_m = user_pos[test_sid] / 1000.0

    # Theoretical geometric phase relative to antenna 28
    dists = np.linalg.norm(sub_ant_m - user_m, axis=1)
    geom_phase = np.unwrap(best_sign * (2.0 * np.pi / LAMBDA) * (dists - dists[0]))

    # Raw and calibrated phases on the central subcarrier (index 50)
    raw_phase = np.unwrap(np.angle(raw_csi[sub_idx, 50] * np.conj(raw_csi[28, 50])))
    cal_phase = np.unwrap(np.angle(cal_csi[sub_idx, 50] * np.conj(cal_csi[28, 50])))

    plt.figure(figsize=(8, 5))
    plt.plot(sub_idx, geom_phase, "b--o", linewidth=2, label="Theoretical geometric phase")
    plt.plot(sub_idx, cal_phase, "r-s", linewidth=2, label="Calibrated CSI phase")
    plt.plot(sub_idx, raw_phase, "k:^", alpha=0.6, label="Raw phase (uncalibrated)")
    plt.xlabel("Antenna index")
    plt.ylabel("Relative phase [rad]")
    plt.title(f"Step 1 sanity check: phase on sub-array (sample {test_sid})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("step1_phase_sanity_check.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()