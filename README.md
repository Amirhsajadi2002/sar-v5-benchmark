# Cooperative Navigation & Covariance-Aware Bayesian Search for Maritime SAR (V5 Final v3 NoChurn)

Academic MSc thesis simulation codebase evaluating closed-loop 6-DOF UAV + 3-DOF USV maritime Search and Rescue (SAR) under periodic and prolonged GNSS outages (`10 min`, `25 min`, and `50 min` outages).

## Architecture & Physics Alignment (V5 Final v3 NoChurn)
- **Navigation Filters (`ESKF`)**: `oracle` (ground-truth baseline), `coop` (range-aided cooperative UAV-USV filter), `purple` (model + current/wind filter), `model` (dynamic-model-aided filter), and `normal` (INS-only baseline).
- **Consistent Autopilot Physics**: Identical physical acceleration command low-pass filter (`cmd_tau = 0.5 s`) for both `truth` (`oracle`) and `estimate` modes, plus planner-to-autopilot speed alignment (`10.0 m/s` UAV, `1.5 m/s` USV) and crash telemetry (`uav_min_alt_m`, `uav_max_tilt_deg`, `uav_crashed`).
- **Clean 6-Mode Factorial Ablation (22 rows/seed, 20 simulated runs/seed)**:
  - All 5 filters: `mv_std`, `mv_v3`, `cmv_std`, `cmv_v3`
  - Cooperative filter (`coop`) only: `mv_v3_gnav`, `cmv_v3_gnav`

## Running Verification Tests
```bash
python SAR_Thesis_Project_v3_v4/06_clean_ablation_v5/code/test_v5_verification.py
```
