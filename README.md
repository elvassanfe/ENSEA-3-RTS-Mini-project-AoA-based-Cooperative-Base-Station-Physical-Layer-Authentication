# AoA-Based Cooperative Physical-Layer Authentication (PLA)

Implementation and experimental evaluation of Angle-of-Arrival (AoA) calibration, MUSIC estimation, and multi-array cooperative authentication on ULA and Distributed Massive MIMO (DIS) indoor LoS datasets (`2.61 GHz`, `64 antennas`, `100 OFDM subcarriers`).

## Repository Structure

- **`01_loading_geometry/`**: Dataset loading (`data_loader.py`) and ULA/DIS array geometry extraction (`Step0_geometry.py`, `step0_quadrant.py`, `step0_dis_geometry.py`).
- **`02_calibration/`**: Frequency-domain (IQ imbalance, SFO/STO) and per-antenna phase calibration for ULA (`step1a_ula_calibration.py`) and DIS (`step3a_dis_calibration.py`).
- **`03_music/`**: 8-antenna MUSIC AoA estimation on sliding ULA sub-arrays (`step1b_ula_music.py`) and the 8 independent DIS sub-arrays (`step3b_dis_music.py`).
- **`04_authentication_fusion/`**: Single-array radial blind-zone evaluation (`step2_ula_single_array_auth.py`, Q1) and multi-BS cooperative fusion using OR and Euclidean rules (`step4_dis_cooperative_auth.py`, Q2–Q4).
- **`sample_id_logger.py` & `export_existing_sample_ids.py`**: Utilities exporting and verifying strictly disjoint `calibration`, `threshold`, and `test` sample ID lists.
- **`cache/`**: Precomputed calibration parameters and AoA caches (`dis_step4_aoa_cache.npz`, `dis_step3_results.npz`, `ula_step1_results.npz`, etc.).
- **`results/figures/`**: Generated figures (Figures 1–6 and calibration sanity checks).
- **`results/sample_ids/`**: Exact `sample_ids` for calibration, threshold tuning ($\theta_0$), and testing (`sample_ids_manifest.json` and individual `.txt` lists).

## Running Scripts from Root

To run any stage script directly from the project root in PowerShell:

```powershell
$env:PYTHONPATH = ".;01_loading_geometry;02_calibration;03_music"
python 04_authentication_fusion\step4_dis_cooperative_auth.py