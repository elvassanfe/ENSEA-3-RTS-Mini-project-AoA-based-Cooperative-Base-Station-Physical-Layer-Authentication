import os
import json
import numpy as np
from sample_id_logger import log_experiment_ids

OUT_DIR = os.path.join("results", "sample_ids")
os.makedirs(OUT_DIR, exist_ok=True)

files_to_check = [
    "ula_calib_params.npz",
    "ula_step1_results.npz",
    "ula_step2_summary.json",
    "dis_calib_params.npz",
    "dis_step3_results.npz",
    "dis_step4_aoa_cache.npz",
]

loaded = {}
for fname in files_to_check:
    if os.path.exists(fname):
        if fname.endswith(".npz"):
            data = np.load(fname, allow_pickle=True)
            loaded[fname] = {k: data[k] for k in data.files}
        elif fname.endswith(".json"):
            with open(fname, "r", encoding="utf-8") as f:
                loaded[fname] = json.load(f)


def pick_key(d, candidates):
    if not isinstance(d, dict):
        return None
    for k in candidates:
        if k in d and d[k] is not None:
            return d[k]
    return None


# 1. Export ULA Step 1 IDs (Calibration & Test)
if "ula_calib_params.npz" in loaded:
    d = loaded["ula_calib_params.npz"]
    log_experiment_ids(
        experiment_name="ULA_step1_calibration_and_music",
        calib_ids=pick_key(d, ["calib_ids", "calibration_ids"]),
        test_ids=pick_key(d, ["test_ids"]),
        out_dir=OUT_DIR,
    )

# 2. Export DIS Step 3 IDs (Calibration & Test)
if "dis_calib_params.npz" in loaded or "dis_step3_results.npz" in loaded:
    d_cal = loaded.get("dis_calib_params.npz", {})
    d_res = loaded.get("dis_step3_results.npz", {})

    c_ids = pick_key(d_cal, ["all_calib_ids", "calib_ids", "calibration_ids"])
    if c_ids is None:
        c_ids = pick_key(d_res, ["all_calib_ids", "calib_ids"])

    te_ids = pick_key(d_res, ["test_ids"])
    if te_ids is None:
        te_ids = pick_key(d_cal, ["test_ids"])

    per_bs_meta = {}
    if "cal_ids_per_array" in d_cal:
        per_bs_meta["cal_ids_per_array"] = {
            f"BS_{b}": [int(x) for x in np.asarray(d_cal["cal_ids_per_array"][b]).ravel()]
            for b in range(len(d_cal["cal_ids_per_array"]))
        }

    log_experiment_ids(
        experiment_name="DIS_step3_calibration_and_music",
        calib_ids=c_ids,
        test_ids=te_ids,
        extra_metadata=per_bs_meta,
        out_dir=OUT_DIR,
    )
# 3. Export DIS Step 4 Non-Calibration Pool IDs (excluding calibration IDs)
if "dis_step4_aoa_cache.npz" in loaded:
    d4 = loaded["dis_step4_aoa_cache.npz"]
    d_cal = loaded.get("dis_calib_params.npz", {})

    c_ids = pick_key(d4, ["all_calib_ids", "calib_ids"])
    if c_ids is None:
        c_ids = pick_key(d_cal, ["all_calib_ids", "calib_ids"])

    all_cached_ids = pick_key(d4, ["sample_ids", "test_ids"])
    # Exclude calibration IDs to isolate the disjoint evaluation pool
    eval_pool_ids = np.setdiff1d(all_cached_ids, c_ids)

    log_experiment_ids(
        experiment_name="DIS_step4_aoa_cache_eval_pool",
        calib_ids=c_ids,
        test_ids=eval_pool_ids,
        extra_metadata={"total_cached_aoa_entries": int(len(all_cached_ids))},
        out_dir=OUT_DIR,
    )