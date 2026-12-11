import os
import json
import numpy as np


def log_experiment_ids(
    experiment_name,
    calib_ids=None,
    thresh_ids=None,
    test_ids=None,
    extra_metadata=None,
    out_dir=os.path.join("results", "sample_ids"),
):
    """
    Saves exact sample_ids for calibration, threshold setting, and testing,
    and verifies that the sets are strictly disjoint.
    """
    os.makedirs(out_dir, exist_ok=True)

    def _to_list(arr):
        if arr is None:
            return []
        return [int(x) for x in np.asarray(arr).ravel()]

    c_list = _to_list(calib_ids)
    th_list = _to_list(thresh_ids)
    te_list = _to_list(test_ids)

    # Strict disjointness verification
    s_cal, s_thr, s_tst = set(c_list), set(th_list), set(te_list)
    assert s_cal.isdisjoint(s_thr), f"[{experiment_name}] Overlap between calib_ids and thresh_ids!"
    assert s_cal.isdisjoint(s_tst), f"[{experiment_name}] Overlap between calib_ids and test_ids!"
    assert s_thr.isdisjoint(s_tst), f"[{experiment_name}] Overlap between thresh_ids and test_ids!"

    # Save individual plain-text ID lists for easy inspection
    for split_name, id_list in [("calibration", c_list), ("threshold", th_list), ("test", te_list)]:
        if len(id_list) > 0:
            txt_path = os.path.join(out_dir, f"{experiment_name}_{split_name}_ids.txt")
            np.savetxt(txt_path, np.array(id_list, dtype=int), fmt="%d")

    # Update central JSON manifest
    manifest_path = os.path.join(out_dir, "sample_ids_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {}

    manifest[experiment_name] = {
        "counts": {
            "calibration": len(c_list),
            "threshold": len(th_list),
            "test": len(te_list),
        },
        "metadata": extra_metadata or {},
        "calibration_ids": c_list,
        "threshold_ids": th_list,
        "test_ids": te_list,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[ID Logger] '{experiment_name}' saved -> "
        f"calib={len(c_list)}, thresh={len(th_list)}, test={len(te_list)} (disjoint verified)"
    )


# Export the already-computed ULA Step 1 IDs immediately when run directly
if __name__ == "__main__":
    calib_npz = os.path.join("cache", "ula_calib_params.npz")
    if os.path.exists(calib_npz):
        d = np.load(calib_npz)
        log_experiment_ids(
            experiment_name="ULA_step1_calibration_and_music",
            calib_ids=d["calib_ids"],
            test_ids=d["test_ids"],
            extra_metadata={"phase_sign": float(d["phase_sign"])},
        )