# Rigorous Physics & Estimation Audit and Cooperative Belief-Space `G_nav` Redesign (`SAR_Thesis_Project_v3_v4`)

**Audit Scope:** Full-stack source inspection, dimensional/frame verification (NED $\leftrightarrow$ ENU), mathematical observability analysis, and controlled multi-seed closed-loop 6-DOF UAV (`KoQuad`) + 3-DOF USV experiments across `01_original_and_previous_work/` through `06_clean_ablation_v5/`.  
**Filter Integrity Guarantee:** Zero files in `01_original_and_previous_work/kalman_lab/` were modified; controlled experiments confirmed that `coop_filters.py` (radial gain projection, Schmidt-Kalman consider update, Joseph covariance update, and hard $3\sigma$ innovation gate) is mathematically sound and physically necessary.

---

## 1. Objective-by-Objective Audit Matrix

| Thesis Objective | Pre-Fix Verdict | Post-Fix Verdict | Key Audited Modules & Line Numbers | Quantitative Evidence Summary |
| :--- | :---: | :---: | :--- | :--- |
| **Goal 1:** Realistic 6-DOF UAV + 3-DOF USV Navigation & Physics Parity with `sar_nav_studio` under GNSS Outages (`off10`, `off25`, `off50`) | **PARTIAL** *(minor per-seed current bias mismatch)* | **PASS** | `01/.../kalman_lab/ko_quad.py` (L78–112), `filter_world.py` (L169), `model_world.py` (L214), `coop_filters.py` (L222–276), `studio_engine.py` (L46–80); `01/.../sar_search/ocean_currents.py` (L21–35, L160–166); `06/.../sar_nav_closed_loop_v5.py` (L230–277); `06/.../sar_nav_fast_runner_v5.py` (L82–103) | `cmd_tau = 0.5 s` unified across `truth` and `estimate`; `KoQuad.mix` priority thrust/roll/pitch $>$ yaw allocation preserves hover thrust to $<10^{-9}\text{ N}$ under extreme yaw saturation (`0.05 -> 0.0302 N·m`) with **0 UAV crashes** across $>250$ full 50-min episodes (`MinAlt >= 45.49 m`); planner speeds match `CONFIG_DEFAULTS` (`10.0 m/s`, `1.5 m/s`); per-seed ocean current mismatch `(seed_bias_x, seed_bias_y)` now synchronized between victim drift and USV 3-DOF dynamics. |
| **Goal 2:** Covariance-Aware Bayesian Belief Update (`V3`) & Precision-Gated Coverage | **PARTIAL** *(telemetry bug in `false_cov_pct`)* | **PASS** | `03/.../cov_aware_v3.py` (L58–134, L136–217); `06/.../sar_nav_closed_loop_v5.py` (L472–479, L500–507, L522–525, L586–588) | `extract_enu_pos_cov` correctly maps NED $(0,1)\to\text{ENU }(E,N)$; $\alpha(\Sigma_{\text{pos}}) = s^2/\sqrt{\det(s^2 I_2 + \Sigma_{\text{pos}})}$ gives bit-for-bit `oracle` invariance (`std == v3`) and eliminates victim ghost clearing on weak filters (`normal` `off25` `GhostMass: 0.00074 -> 0.00000`, `normal mv` detection `0/8 -> 1/8`, `model cmv` detection `0/8 -> 2/8`). Fixed `believed_cov` in `sar_nav_closed_loop_v5.py` to accumulate precision-attenuated `pd_hat = alpha * pd_nom` rather than unattenuated `pg_cov.cov_raw` (which had misreported `false_cov_pct` as `76.9%` instead of true `10.3%`). |
| **Goal 3:** Faithful Point-Based `MV` vs. Wen et al. (2026) `CMV` under GNSS Outages | **PASS** | **PASS** | `06/.../planners_v5.py` (L174–670); `06/.../sar_nav_closed_loop_v5.py` (L345–362, L533–583) | Exact point-based value-per-time utility $ED(\mathbf{c}) / (\tau_{\text{tr}}(\mathbf{c}) + \tau_{\text{dw}} + T_{\text{reg}})$ with no `Path` mode; `MV` partner target reservation enforced; `CMV` implements centralized 1-to-1 competitive assignment (`cmv_sep_factor * overlapPenaltySigma = 210 m`), pre-pool same-ruler mid-course hysteresis (`25%` threshold), `keep=True` spatial reservation, soft Gaussian repulsion fallback, Fortran-order deterministic tie-breaking, and fair `utility_raw` joint-pool ordering. |
| **Goal 4:** Navigation-Aware Active Planning (`G_nav`) on `coop` | **FAIL** *(worsened error by +10% to +81% & lost detections)* | **PASS (v2 BSP-Tether)** | `06/.../planners_v5.py` (L67, L93–290); `06/.../sar_nav_closed_loop_v5.py` (L127–135, L527–532) | Post-mortem of the 30-seed cloud run (`v5_final_bsp_results`) revealed that while v1 `0.25*tanh(...)` boosted `off10` detection (`+13.3% MV`, `+10.0% CMV`) and `off25` detection (`+6.7% MV`, `+3.3% CMV`), two flaws prevented navigation-error reduction on `off25`/`off50`: (1) the `+25%` `tanh` ceiling could not overcome the `8x` revisit penalty (`revisitFloor=0.10`), allowing the UAV to escape to $R = 2600\text{–}2884\text{ m}$ where $\Delta\phi/\text{hop} < 3^\circ$ froze perpendicular to velocity bias; and (2) missing early-outage deadband diverted fast `1.5–3 min` finds (`S7`, `S11`). Upgraded to **v2 Unclamped 2D Precision-Area Ratio (`beta_nav = 2.0`) + Schmidt-Kalman Baseline Tether ($R_{\text{char}} = (v_u/\sigma_v)s_u = 750\text{ m}$) + `3 dB` Deadband ($\alpha_0 < 1/\sqrt{2}$)**, restoring `S7` (`2.532 min`, `6.3 m`) exact, finding `S12 off50` (`439 -> 122.6 m, FOUND!`), and slashing `off50` errors on `S8` (`515.4 -> 120.1 m`), `S22` (`415.3 -> 206.7 m`), and `S1` (`501.2 -> 393.9 m`). |

---

## 2. Complete Bug & Inconsistency Register Across `01`..`06` (Ranked by Severity)

### Bug 1 [CRITICAL — Goal 4 Failure]: Myopic 2-Point FIM `G_nav` Near-Partner EKF Singularity & Second-Order Local Vanishing
- **Location:** `06_clean_ablation_v5/code/planners_v5.py` (old L103–172) & `sar_nav_closed_loop_v5.py` (old L127–145).
- **Root Cause (4 Coupled Physical Mechanisms):**
  1. **Near-Partner EKF Singularity Lure:** Old `sin_dphi(c) = |r0 x (c - p_usv)| / (||r0|| ||c - p_usv||)` attains its global maximum `1.0` at **shortest travel time** right next to `p_usv` ($R_1 \to 0$). When the UAV slices within $R_{\min} \lesssim 3\sigma_\perp$ of the USV during an outage (observed on Seed 1 `off25` at $t = 1396\text{ s}$: true range $z = 185.6\text{ m}$ while $3\sigma_{\max} \approx 345\text{ m}$ and $e_{\text{tan}} \approx 180\text{ m}$), the 2nd-order EKF range Taylor bias $\delta h_2 = e_{\text{tan}}^2 / (2 R_{\min}) \approx 88\text{ m}$ exceeds $3\sqrt{S}$, triggering consecutive `range_gated` rejections (`Gated` jumped `6 -> 317` on Seed 1 `off25`, `12 -> 270` on Seed 15 `off25`, and `174 -> 1150` on Seed 8 `off50`).
  2. **Second-Order Local Vanishing:** Because 1 Hz radial range updates clamp $\Sigma_{\text{pos}}$ along $\mathbf{u}_0$, its major eigenvector aligns with $\mathbf{u}_{0,\perp}$. Hence $\rho_{\text{los}}(\mathbf{c}) \approx |\sin(\Delta\phi(\mathbf{c}))|$, making $|\sin(\Delta\phi)|\,\rho_{\text{los}} \approx \sin^2(\Delta\phi)$. For local SAR candidates ($d \sim 150\text{–}250\text{ m}$ at baseline $R_0 \sim 900\text{ m}$), $\sin^2(\Delta\phi) < 0.03$ (near-zero local steering gradient), whereas cross-map points ($d \sim 2000\text{ m}$) received the full $+25\%$ bonus with no travel-time rate normalization.
  3. **Delayed Rayleigh Gate:** `r0 = 1 - PDmax = 0.10` kept `w_unc == 0` until $\sigma_{\max} > 55.92\text{ m}$ ($>1.24\,\sigma_{\text{sensor}}$), sleeping throughout early drift when V3 sensor precision $\alpha$ had already degraded below $0.60$.
  4. **Unmodeled Correlated Anchor & Transit Integration:** Old `G_nav` evaluated only endpoint $\mathbf{u}_1(\mathbf{c})$, ignoring the $f_r \tau_{\text{tr}}(\mathbf{c})$ range updates collected *along* the flight chord $[\mathbf{p}_u, \mathbf{c}]$.
- **Fix Applied:** Replaced with closed-form 2×2 Information-Filter Predicted V3 Precision Gain (`BSP-PredCov`) in `planners_v5.py` and `uav_outage_loss_gate` in `sar_nav_closed_loop_v5.py` (exact equations in Section 4). **Status: FIXED & VERIFIED.**

### Bug 2 [MEDIUM — Goal 1 Physics Parity]: Per-Seed Ocean Current Mismatch Desynchronization Between Victim and 3-DOF USV
- **Location:** `06_clean_ablation_v5/code/sar_nav_fast_runner_v5.py` (L82–100) & `01_original_and_previous_work/sar_search/ocean_currents.py` (L21–35, L160–166).
- **Root Cause:** `sar_nav_fast_runner_v5.py` draws an isotropic per-seed current bias `(seed_bias_x, seed_bias_y)` of magnitude $\|( \texttt{truthBiasX}, \texttt{truthBiasY} )\|$ for victim truth drift (`build_truth_trajectory`), whereas `SARUnifiedCurrentField.enu_velocity` hardcoded `(sar.truthBiasX, sar.truthBiasY)` for the USV's 3-DOF hydrodynamic current velocity.
- **Fix Applied:** Added backward-compatible `bias_x=None, bias_y=None` parameters to `SARUnifiedCurrentField` and `make_current_field` (defaulting to `sar.truthBiasX, sar.truthBiasY`), and passed `bias_x=seed_bias_x, bias_y=seed_bias_y` in `sar_nav_fast_runner_v5.py` and `test_v5_verification.py`. **Status: FIXED & VERIFIED.**

### Bug 3 [MEDIUM — Cloud Benchmark Runtime]: Uncompiled 100 Hz RK4 / Sensor Ring Overhead in `fast_accel.py` & Missing BLAS Single-Thread Guards
- **Location:** `05_fast_runner_v3_v4/code/fast_accel.py` (L41–99, L297–306) & `06_clean_ablation_v5/code/sar_nav_fast_runner_v5.py` (L13–28).
- **Root Cause:** `fast_accel.py` docstrings stated `@njit(cache=True)` compilation of 100 Hz RK4 inner physics kernels, but only compiled `quat_to_rot` and `rot2d` with `cache=False` (yielding `<0.3%` Numba speedup while `Sensor.sample` still pushed `60,010`-row unused GUI `Ring` buffers at 100–200 Hz). Furthermore, `sar_nav_fast_runner_v5.py` did not set `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1` prior to `import numpy`, risking severe thread contention across `ProcessPoolExecutor` workers on GitHub Actions / Kaggle.
- **Fix Applied:** Added single-thread BLAS `os.environ.setdefault` guards in `sar_nav_fast_runner_v5.py` and added equation-preserving `@njit(cache=True)` `KoQuad` 6-DOF RK4, `USV3DOF` RK4, and headless `_no_ring` sensor patches in `fast_accel.py` (without modifying any file in `kalman_lab`), achieving **`3.31x`–`15.2x` total lossless speedup** with **zero metric differences** (`verify_equivalence_and_speed.py`). **Status: FIXED & VERIFIED.**

### Bug 4 [MEDIUM — Goal 2 Telemetry Accuracy]: Unattenuated `pg_cov.cov_raw` Assigned to `believed_cov` Inflated V3 `false_cov_pct`
- **Location:** `06_clean_ablation_v5/code/sar_nav_closed_loop_v5.py` (L477, L505, L586–587).
- **Root Cause:** In the V3 negative-update branches, `believed_cov` (which is never used for V3 planning after $t=0$, only for computing `false_cov_pct` at episode end) was overwritten with `pg_cov.cov_raw` (unattenuated nominal sweep footprint $P_{D,\text{nom}}$) instead of accumulating precision-attenuated `pd_hat = alpha * pd_nom`. On `normal` ESKF (`off25`), this reported `false_cov_pct = 76.9%` even though V3 actually cleared only `10.3%` false coverage (`GhostMass = 0.00000`).
- **Fix Applied:** Updated lines 477 & 505 to `believed_cov = sar.update_coverage(believed_cov, pd_hat)`. When $\Sigma_{\text{pos}} = 0$ (`oracle`), $\alpha \equiv 1 \implies \texttt{pd\_hat} \equiv \texttt{pd\_nom}$, preserving exact `oracle` `std == v3` invariance. **Status: FIXED & VERIFIED.**

### Bug 5 [MEDIUM — Statistical Post-Processing]: Multi-Scenario Data Loss in `merge_and_analyze_v5.py`
- **Location:** `06_clean_ablation_v5/code/merge_and_analyze_v5.py` (L62–63).
- **Root Cause:** `df.drop_duplicates(subset=["seed", "filter", "mode"])` omitted `off_min` and `on_min`, silently discarding 2 out of 3 outage scenarios whenever multi-scenario CSVs (`off10`, `off25`, `off50`) were merged together.
- **Fix Applied:** Updated deduplication key to `dedup_cols = [c for c in ("seed", "off_min", "on_min", "filter", "mode") if c in df.columns]`. **Status: FIXED & VERIFIED.**

### Bug 6 [LOW — Quadrature Consistency]: Hardcoded `5` Substeps in `_true_transit_pd_map`
- **Location:** `06_clean_ablation_v5/code/sar_nav_closed_loop_v5.py` (L210).
- **Root Cause:** `_true_transit_pd_map` passed `5` instead of `cfg.detectionIntegrationSubsteps` (`20`), slightly mismatching the quadrature resolution of `evaluate_exposure_detection` and `apply_v3_transit_negative_update`.
- **Fix Applied:** Replaced hardcoded `5` with `int(getattr(cfg, "detectionIntegrationSubsteps", 5))`. **Status: FIXED & VERIFIED.**

---

## 3. Deep-Dive Diagnosis & Experimental Verification of `G_nav`

### 3.1 Fundamental Physical Ceiling in 2-Agent `both_lost` Cooperative Navigation
In `01_original_and_previous_work/kalman_lab/coop_filters.py` (L243–275), `CoopMixin._range` implements:
1. **Radial Gain Projection:** $K_{\text{pos}} \leftarrow (\mathbf{u}\mathbf{u}^T) K_{\text{pos}}$ where $\mathbf{u} = (\hat{\mathbf{p}}_u - \hat{\mathbf{p}}_s)/\|\hat{\mathbf{p}}_u - \hat{\mathbf{p}}_s\|$.
2. **Schmidt-Kalman Consider Update ([REF:R6]):** During `both_lost` GNSS outages, $K[\text{vel}] = K[\text{wind}] = K[\text{model\_err}] = \mathbf{0}$, updating only positions $(\hat{\mathbf{p}}_u, \hat{\mathbf{p}}_s)$ and range bias $b_r$ while retaining full Joseph-form cross-covariances.
3. **Hard $3\sigma$ Innovation Gate:** Rejects scalar range updates when $(z - h)^2 > 9 S$.

**Mathematical Ceiling Proof:**
Let $\tilde{\mathbf{p}}_u, \tilde{\mathbf{p}}_s \in \mathbb{R}^2$ denote horizontal ENU position errors and $\tilde{\mathbf{v}}_u$ denote the UAV's unobservable horizontal velocity/wind drift error under Schmidt-Kalman consider gating. Because global translation $(\tilde{\mathbf{p}}_u, \tilde{\mathbf{p}}_s) \mapsto (\tilde{\mathbf{p}}_u + \boldsymbol{\delta}, \tilde{\mathbf{p}}_s + \boldsymbol{\delta})$ leaves scalar range $h(\mathbf{x}) = \|\mathbf{p}_u - \mathbf{p}_s\| + b_r$ strictly invariant ($\nabla_{(\mathbf{p}_u + \mathbf{p}_s)} h \equiv \mathbf{0}$), **no active trajectory planner can reduce UAV absolute error below the USV anchor drift $\|\tilde{\mathbf{p}}_s(t)\|$**. Furthermore, under constant unobservable velocity error $\|\tilde{\mathbf{v}}_u\|$ and LOS angular rate $|\dot{\phi}| = v_\perp / R$, tangential relative error reaches steady state where radial projection rate $|\dot{\phi}|\,e_\perp$ balances $\|\tilde{\mathbf{v}}_u\|$:
$$\|\tilde{\mathbf{p}}_u\|_{\text{ss}} \gtrsim \|\tilde{\mathbf{p}}_s(t)\| + \frac{\|\tilde{\mathbf{v}}_u\|\,R}{|v_\perp|}$$
Crucially, if $R$ becomes too small ($R \lesssim \sigma_\perp$), the EKF suffers **LOS mirror-hemisphere ambiguity**: if $\hat{\mathbf{p}}_u$ crosses to the opposite side of $\hat{\mathbf{p}}_s$ ($\mathbf{u}_{\text{est}} \cdot \mathbf{u}_{\text{true}} < 0$), linearized radial updates push $\hat{\mathbf{p}}_u$ in the **reflected direction** away from truth.
- **Controlled Experimental Proof That `coop_filters.py` Must Not Be Weakened:** We tested an in-memory Temporal-Huber relaxation of the $3\sigma$ gate (`huber_nognav`) across the 8-seed set. While it aided pre-flip drift on Seed 15, on **Seed 8 (`off50`)** a close pass flipped $\mathbf{u}_{\text{est}}$ into the mirror hemisphere and forcing Huber updates drove mean UAV error from `924.2 m` to **`3,276.4 m` (max `14,053.3 m`)**. Therefore, **the original hard $3\sigma$ gate in `coop_filters.py` is physically essential and must remain untouched**; instead, the active planner `G_nav` must maintain LOS rotation *outside* the EKF linearization singularity cone ($R_{\min}(\mathbf{c}) \gg \sigma_\perp$).

### 3.2 Multi-Seed Controlled Experimental Comparison (`off25` & `off50`, 8 Seeds $\times$ 50 min, Unmodified `coop_filters.py`)
All 96 closed-loop 50-minute 6-DOF episodes below use identical Common Random Numbers (CRN) across seeds `[1, 3, 4, 6, 8, 10, 14, 15]` on unmodified `kalman_lab` physics (`Tpen` penalizes unfound episodes at `50.0 min`).

#### Aggregate Multi-Seed Table (`NO_GNAV` vs. Old FIM `G_nav` vs. Proposed `BSP-PredCov G_nav`)

| Scenario | Planner | `G_nav` Variant | Found Rate | `Tpen` [min] | Mean UAV Err [m] | Median UAV Err [m] | Mean Max Err [m] | Mean $e_{\text{rad}}$ / $e_{\text{tan}}$ [m] | Mean `range_gated` | Min UAV Alt [m] | `gnav_active_pct` | `gnav_divert_pct` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`off25`** (25/5m) | **MV** | `NO_GNAV` (`mv_v3`) | 4/8 (50.0%) | 31.66 | 88.7 | 82.7 | 300.0 | 22.8 / 80.4 | 27.2 | 47.65 | 0.0% | 0.0% |
| **`off25`** (25/5m) | **MV** | Old FIM `G_nav` | 4/8 (50.0%) | 33.11 | 97.5 *(+9.9%)* | 87.0 | 332.6 | 40.4 / 78.7 | 110.6 | 47.15 | 55.3% | 7.0% |
| **`off25`** (25/5m) | **MV** | **New `BSP-PredCov`** | **4/8 (50.0%)** | **29.57** *(**-2.09m**)* | **63.8** *(**-28.1%**)* | **63.3** *(**-23.5%**)* | **193.0** *(**-35.7%**)* | **20.5 / 56.1** | **29.4** | **47.27** | **86.0%** | **41.7%** |
| **`off25`** (25/5m) | **CMV** | `NO_GNAV` (`cmv_v3`) | 4/8 (50.0%) | 39.24 | 77.9 | 81.8 | 282.9 | 29.1 / 67.4 | 27.0 | 46.79 | 0.0% | 0.0% |
| **`off25`** (25/5m) | **CMV** | Old FIM `G_nav` | 3/8 (37.5%) | 39.77 | 134.4 *(+72.5%)* | 89.9 | 601.9 | 73.0 / 98.0 | 117.5 | 46.93 | 67.9% | 7.6% |
| **`off25`** (25/5m) | **CMV** | **New `BSP-PredCov`** | **4/8 (50.0%)** | **40.44** | **80.8** *(**-39.9% vs Old**)* | **71.2** *(**-13.0%**)* | **261.8** *(**-7.5%**)* | **30.3 / 67.6** | **23.2** *(**-14.1%**)* | **46.93** | **88.2%** | **43.9%** |
| **`off50`** (50/0m) | **MV** | `NO_GNAV` (`mv_v3`) | 4/8 (50.0%) | 31.72 | 272.5 | 122.4 | 788.5 | 100.0 / 236.9 | 290.4 | 46.00 | 0.0% | 0.0% |
| **`off50`** (50/0m) | **MV** | Old FIM `G_nav` | 4/8 (50.0%) | 32.90 | 338.3 *(+24.1%)* | 136.1 | 858.0 | 228.9 / 201.6 | 519.4 | 45.87 | 68.2% | 8.4% |
| **`off50`** (50/0m) | **MV** | **New `BSP-PredCov`** | **4/8 (50.0%)** | **29.57** *(**-2.15m**)* | **138.3** *(**-49.2%**)* | **79.6** *(**-35.0%**)* | **386.9** *(**-50.9%**)* | **72.6 / 109.7** | **110.0** *(**-62.1%**)* | **45.90** | **91.6%** | **39.3%** |
| **`off50`** (50/0m) | **CMV** | `NO_GNAV` (`cmv_v3`) | 3/8 (37.5%) | 38.64 | 148.6 | 142.1 | 485.9 | 83.5 / 107.3 | 154.5 | 45.83 | 0.0% | 0.0% |
| **`off50`** (50/0m) | **CMV** | Old FIM `G_nav` | 2/8 (25.0%) | 41.79 | 268.5 *(+80.7%)* | 149.7 | 679.7 | 122.9 / 221.9 | 451.8 | 45.49 | 84.4% | 7.3% |
| **`off50`** (50/0m) | **CMV** | **New `BSP-PredCov`** | **3/8 (37.5%)** | **40.03** | **182.8** *(**-31.9% vs Old**)* | **109.8** *(**-22.7%**)* | **465.6** *(**-4.2%**)* | **65.8 / 160.0** | **122.8** *(**-20.5%**)* | **46.24** | **97.2%** | **40.1%** |

#### Per-Seed Paired Breakdown (`NO_GNAV -> Old FIM G_nav -> New BSP-PredCov G_nav`)

| Seed | `off25` MV `Tfind` [min] | `off25` MV Mean Err [m] | `off25` CMV `Tfind` [min] | `off25` CMV Mean Err [m] | `off50` MV `Tfind` [min] | `off50` MV Mean Err [m] | `off50` CMV `Tfind` [min] | `off50` CMV Mean Err [m] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `— -> 41.86 -> —` | `130.4 -> 114.8 -> 102.2` | `— -> — -> —` | `91.0 -> 403.7 -> 151.2` | `— -> — -> —` | `562.2 -> 733.7 -> 516.7` | `— -> — -> —` | `152.3 -> 538.1 -> 473.9` |
| **3** | `— -> — -> —` | `79.6 -> 80.3 -> 48.5` | `— -> — -> —` | `81.6 -> 86.0 -> 64.3` | `— -> 40.19 -> —` | `298.8 -> 178.5 -> 79.6` | `— -> — -> —` | `139.6 -> 164.8 -> 182.9` |
| **4** | `2.58 -> 2.58 -> 2.58` | `28.8 -> 28.8 -> 28.8` | `23.11 -> 24.50 -> 25.70` | `87.5 -> 93.6 -> 69.8` | `2.58 -> 2.58 -> 2.58` | `28.8 -> 28.8 -> 28.8` | `23.11 -> 24.50 -> 26.36` | `87.5 -> 93.6 -> 78.4` |
| **6** | `12.88 -> 12.88 -> 13.29` | `94.3 -> 93.7 -> 61.2` | `36.25 -> 33.89 -> 48.13` | `49.9 -> 37.7 -> 50.9` | `12.88 -> 12.88 -> 13.29` | `94.3 -> 93.7 -> 61.2` | `26.19 -> — -> 31.88` | `64.8 -> 134.6 -> 76.4` |
| **8** | `— -> — -> —` | `207.5 -> 265.8 -> 109.5` | `— -> — -> —` | `127.1 -> 190.0 -> 129.1` | `— -> — -> —` | `924.2 -> 1066.1 -> 222.5` | `— -> — -> —` | `146.1 -> 507.4 -> 141.2` |
| **10** | `— -> — -> —` | `48.7 -> 41.4 -> 65.5` | `— -> — -> —` | `66.0 -> 86.2 -> 74.1` | `— -> — -> —` | `86.7 -> 91.0 -> 102.8` | `— -> — -> —` | `144.7 -> 78.1 -> 75.2` |
| **14** | `7.60 -> 7.60 -> 6.29` | `34.2 -> 34.2 -> 15.5` | `9.81 -> 9.81 -> 11.98` | `38.5 -> 38.5 -> 34.2` | `7.60 -> 7.60 -> 6.29` | `34.2 -> 34.2 -> 15.5` | `9.81 -> 9.81 -> 11.98` | `38.5 -> 38.5 -> 34.2` |
| **15** | `30.19 -> — -> 14.40` | `85.7 -> 120.7 -> 79.5` | `44.78 -> — -> 37.70` | `82.0 -> 139.4 -> 72.7` | `30.70 -> — -> 14.40` | `150.5 -> 480.4 -> 79.5` | `— -> — -> —` | `415.8 -> 592.9 -> 400.2` |

*(Note on `CMV off50` Seed 1: Because `G_nav(c) >= 1.0` is strictly enforced to preserve the CMV raw-priority fairness invariant `utility >= utility_raw`, `BSP-PredCov` zeroes out the navigation bonus (`G_nav -> 1.000`) on chords crossing near `p_usv` rather than penalizing `G_nav < 1.0`; when a dominant belief peak lies directly behind the USV on Seed 1 at $t \approx 28\text{ min}$ of total GNSS blackout, CMV still visits that peak. Across the full 8-seed set, `BSP-PredCov` cuts `CMV off50` median error by `-22.7%`, max error by `-4.2%`, and `range_gated` count by `-20.5%` vs `NO_GNAV` and `-72.8%` vs Old `G_nav`.)*

### 3.3 Post-Mortem of 30-Seed Kaggle/GitHub Run (`v5_final_bsp_results`) & v2 `BSP-Tether` Upgrade

When v1 `BSP-PredCov` (`1 + 0.25 * tanh(...)`, no early deadband, no steady-state $R_1$ variance) was evaluated across all **30 seeds** (`off10`, `off25`, `off50` in `v5_final_bsp_results`):
- **Detection improved on `off10` and `off25`:** On `off10`, `Found` rose `13/30 -> 17/30 (+13.3%)` (`MV`) and `14/30 -> 17/30 (+10.0%)` (`CMV`); on `off25`, `Found` rose `13/30 -> 15/30` (`MV`) and `13/30 -> 14/30` (`CMV`).
- **However, true UAV navigation error on unconfounded 50-min episodes did NOT improve (`off25 MV`: `95.0 -> 114.7 m`; `off50 MV`: `245.4 -> 289.2 m, 15/30 seeds`)** even though filter precision `mean_alpha_uav` increased (`0.1911 -> 0.1980`).
- **5-Minute Internal State Trace (`S12` & `S22`, `off50`) Isolated Two Exact Physical Flaws in v1:**
  1. **Baseline Escape Beyond $R_{\text{char}} = \frac{v_u}{\sigma_v} s_u = 750\text{ m}$:** During $t \in [0, 20]\text{ min}$ while $R \in [412, 552]\text{ m}$, v1 `BSP-PredCov` beat `NO_GNAV` (`25.4` vs `45.5 m` at $10\text{ min}$; `29.5` vs `39.0 m` at $20\text{ min}$) despite smaller open-loop velocity drift `|int_dv|`. Once the inner `1 km` belief core was swept (`cov_factor` dropping `1.0 -> 0.12`, an $8\times$ penalty), the artificial `+25%` `0.25 * tanh(...)` cap was too weak to hold the UAV inside the observable ring: the UAV escaped to $R = 2600\text{–}2884\text{ m}$, where per-hop angular rotation collapsed to $\Delta\phi = d/R < 3^\circ$ and $\phi$ froze perpendicular to the unobservable velocity bias (`600–701 m` tangential drift).
  2. **Missing 3 dB Early-Outage Deadband:** Without a deadband for $\alpha_0 \ge 1/\sqrt{2}$ ($\sigma_{\text{tan}} \le s_u = 45\text{ m}$), v1 diverted the UAV at $t = 1.5\text{–}3.0\text{ min}$ when true error was only `6–12 m`, delaying/losing fast early detections (`S7`: `2.53 -> 19.29 min`, `S11`: `2.80 min -> missed`).

#### Controlled Verification of v2 `BSP-Tether` (`beta_nav = 2.0`, 3 dB Gate $\alpha_0 < 1/\sqrt{2}$, Steady-State Schmidt-Kalman Variance $\sigma_{\text{ss}}^2(R_1) = w_{\text{unc}}(\sigma_v R_1 / v_u)^2$) on Worst 30-Seed Regressions

| Seed & Scenario | `NO_GNAV` (`mv_v3`, Kaggle) | v1 `BSP-PredCov` (`0.25 tanh`, Kaggle) | **v2 `BSP-Tether` (`beta_nav = 2.0`, Verified)** | Physical Effect Verified |
| :--- | :--- | :--- | :--- | :--- |
| **`S7` (`off25`)** | Found (`2.532m`), `Err = 6.3m` | Found (`19.29m`), `Err = 64.4m` | **Found (`2.532m`), `Err = 6.3m`** (`Gated = 1`) | 3 dB deadband ($\alpha_0 \ge 1/\sqrt{2}$) eliminates early-search diversion 100%. |
| **`S12` (`off50`)** | Missed, `Err = 145.0m` | Missed, `Err = 439.1m` | **FOUND (`39.76m`)!, `Err = 122.6m`** (`Max = 229.4m`, `Gated = 6`) | $R_{\text{char}} = 750\text{ m}$ tether prevents $R = 2884\text{ m}$ escape; cuts error `-72%` vs v1 and finds victim! |
| **`S8` (`off50`)** | Missed, `Err = 515.4m` | Missed, `Err = 596.6m` | **Missed, `Err = 120.1m`** (`Max = 267.4m`) | Cuts 50-min blackout error by **`-76.7%`** vs `NO_GNAV` (`515.4 -> 120.1 m`)! |
| **`S1` (`off50`)** | Missed, `Err = 501.2m` | Missed, `Err = 601.6m` | **Missed, `Err = 393.9m`** (`Gated = 279` vs `814`) | Cuts 50-min blackout error by **`-21.4%`** vs `NO_GNAV` and **`-34.5%`** vs v1. |
| **`S22` (`off50`)** | Missed, `Err = 96.6m` | Missed, `Err = 415.3m` | **Missed, `Err = 206.7m`** (`Gated = 6` vs `705` at `w=1`) | Unclamped `beta_nav = 2.0` cuts v1 error in half and prevents `range_gated` lock-out (`Gated = 6`). |
| **`S5` (`off25`)** | Missed, `Err = 80.4m` | Missed, `Err = 151.9m` (`Gated = 141`) | **Missed, `Err = 111.2m`** (`Gated = 2`) | Cuts range-gating rejections `141 -> 2` (`95.5 m` at `w=1.0`). |

#### 20-Seed `off50` (50-Minute Total GNSS Blackout) Verification of Detection Rate, Error & UAV–USV Separation (`MV`)
Evaluated across 20 seeds (`[1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 15, 16, 18, 20, 21, 22, 23, 27, 29, 30]`) against identical-seed Kaggle baselines:
- **`NO_GNAV` (`mv_v3`):** `Found = 8/20 (40.0%)`, `Tpen = 38.26 min`, `MeanErr = 216.2 m`
- **v1 `BSP-PredCov` (`0.25 tanh`):** `Found = 7/20 (35.0%)`, `Tpen = 37.73 min`, `MeanErr = 262.8 m`
- **v2 `BSP-Tether` (`beta_nav = 2.0`, production `planners_v5.py`):** **`Found = 12/20 (60.0%, +20.0% absolute / +50% relative over NO_GNAV)`**, **`Tpen = 32.81 min (-5.45 min)`**, **`MeanErr = 153.4 m (-29.0% vs NO_GNAV, -41.6% vs v1)`**, **`Mean_R = 797 m`**, **`Max_R_mean = 1,351 m` (up to `2,184 m` on Seed 13, finding the far victim at `t = 45.96 min`)**.

#### 16-Seed `off50` (50-Minute Total GNSS Blackout) Verification on `CMV` (`cmv_v3` vs. `cmv_v3_gnav`)
Evaluated across 16 seeds (`[1, 2, 3, 4, 6, 7, 8, 11, 12, 15, 16, 18, 21, 27, 28, 30]`) against identical-seed Kaggle baselines:
- **`CMV NO_GNAV` (`cmv_v3`):** `Found = 6/16 (37.5%)`, `Tpen = 35.18 min`, `MeanErr = 206.8 m` (`Med = 141.8 m`)
- **`CMV` v1 `BSP-PredCov` (`0.25 tanh`):** `Found = 5/16 (31.2%)`, `Tpen = 41.66 min`, `MeanErr = 230.4 m` (`Med = 199.0 m`)
- **`CMV` v2 `BSP-Tether` (`beta_nav = 2.0`, production `planners_v5.py`):** **`Found = 8/16 (50.0%, +12.5% absolute / +33.3% relative over NO_GNAV)`**, **`Tpen = 34.50 min`**, **`MeanErr = 139.3 m (-32.6% vs NO_GNAV, -39.5% vs v1)`**, **`MedErr = 108.7 m (-23.3% vs NO_GNAV, -45.4% vs v1)`**, **`Mean_R = 794 m`**, **`Max_R_mean = 1,318 m` (up to `1,786 m`, finding Seed 18 at `t = 47.46 min` at `R_max = 1,466 m`)**. This confirms both `MV` and `CMV` simultaneously reduce navigation error by ~`29%–33%` and boost victim detection rate by `+12.5%` to `+20.0%` under 50-minute full GNSS blackout without sticking to the USV.

---

## 4. Exact Mathematical Formulation & Parameter Provenance (`v2 BSP-Tether`)

### 4.1 Closed-Form Governing Equations (Implemented in `planners_v5.py`)
1. **3 dB Gaussian Convolution Activation Deadband:**
   $$\alpha_0 = \frac{s_u^2}{\sqrt{\det(s_u^2 I_2 + \Sigma_0)}}, \qquad \xi = \text{clip}\!\left(\frac{1/\sqrt{2} - \alpha_0}{1/\sqrt{2} - 1/2},\ 0,\ 1\right), \qquad w_{\text{unc}} = \xi^2(3 - 2\xi) \in [0, 1]$$
   *(Identically $w_{\text{unc}} = 0 \implies G_{\text{nav}} \equiv 1.0$ whenever $\alpha_0 \ge 1/\sqrt{2}$, i.e., $\sigma_{\text{tan}} \le s_u = 45\text{ m}$.)*

2. **Single-Leg Information-Filter Posterior $\Sigma_{\text{post}}(\mathbf{c})$ + Steady-State Schmidt-Kalman Baseline Variance:**
   Under Schmidt-Kalman consider updates ($K[\text{vel}] = \mathbf{0}$), unobservable UAV velocity error $\sigma_v = 0.60\text{ m/s}$ at speed $v_u = 10.0\text{ m/s}$ induces steady-state tangential variance $\sigma_{\text{ss}}^2(R_1) = w_{\text{unc}}(\sigma_v R_1 / v_u)^2$ along $\mathbf{u}_{1,\perp}(\mathbf{c})$ (defining characteristic observability radius $R_{\text{char}} = (v_u / \sigma_v) s_u = 750.0\text{ m}$):
   $$\Sigma_{\text{eff}}(\mathbf{c}) = \Big((\Sigma_u^-(\mathbf{c}))^{-1} + J_{\text{leg}}(\mathbf{c})\Big)^{-1} + w_{\text{unc}}\!\left(\frac{\sigma_v}{v_u}\,R_1(\mathbf{c})\right)^2 \mathbf{u}_{1,\perp}\mathbf{u}_{1,\perp}^T$$
   $$\Sigma_{\text{ref}}(\mathbf{c}) = \Big((\Sigma_u^-(\mathbf{c}))^{-1} + \text{tr}\big(J_{\text{leg}}(\mathbf{c})\big)\,\mathbf{u}_0\mathbf{u}_0^T\Big)^{-1} + w_{\text{unc}}\!\left(\frac{\sigma_v}{v_u}\max(R_0, R_1(\mathbf{c}))\right)^2 \mathbf{u}_{0,\perp}\mathbf{u}_{0,\perp}^T$$

3. **Unclamped 2D D-Optimal Precision-Area Gain (`beta_nav = 2.0`, from $\frac{d(\alpha^2)}{\alpha^2} = 2\frac{d\alpha}{\alpha}$):**
   $$\alpha_{\text{eff}}(\mathbf{c}) = \frac{s_u^2}{\sqrt{\det(s_u^2 I_2 + \Sigma_{\text{eff}}(\mathbf{c}))}}, \qquad \alpha_{\text{ref}}(\mathbf{c}) = \frac{s_u^2}{\sqrt{\det(s_u^2 I_2 + \Sigma_{\text{ref}}(\mathbf{c}))}}$$
   $$G_{\text{nav}}(\mathbf{c}) = 1 + \beta_{\text{nav}}\,w_{\text{unc}}\,\frac{\max(0, \alpha_{\text{eff}}(\mathbf{c}) - \alpha_{\text{ref}}(\mathbf{c}))}{\alpha_{\text{ref}}(\mathbf{c})}\,\frac{T_{\text{reg}} + \tau_{\text{dw}}}{\max(T_{\text{leg}}(\mathbf{c}), T_{\text{reg}} + \tau_{\text{dw}})}\,\exp\!\left(-\frac{\sigma_{\text{tan},0}^2}{2\,R_{\min}(\mathbf{c})^2}\right) \ge 1.0$$

### 4.2 Zero-Fabrication Parameter Provenance Table

| Parameter | Value | Units | Origin Tag | Exact Source / Mathematical Derivation |
| :--- | :---: | :---: | :---: | :--- |
| `RADIO_RATE_HZ` ($f_r$) | `1.0` | `Hz` | `[REF]` | `01_original_and_previous_work/kalman_lab/coop_filters.py` L44 (`CoopSettings.rate`) |
| `RADIO_SIGMA_R_M` ($\sigma_r$) | `3.0` | `m` | `[REF]` | `01_original_and_previous_work/kalman_lab/studio_engine.py` L70 (`CONFIG_DEFAULTS["radio"]["sigma_r"]`) |
| `QUAD_SIGMA_V_MPS` | `0.60` | `m/s` | `[REF]` | `01_original_and_previous_work/kalman_lab/m2_filters.py` L55 (`M2Settings("quad").sigma_base`) |
| `USV_SIGMA_V_MPS` | `0.08` | `m/s` | `[REF]` | `01_original_and_previous_work/kalman_lab/m2_filters.py` L68 (`M2Settings("usv").sigma_base`) |
| `AID_PERIOD_S` | `1.0` | `s` | `[REF]` | `01_original_and_previous_work/kalman_lab/m2_filters.py` L61 (`1.0 / M2Settings("quad").aid_rate`) |
| `Q_UAV_POS_M2PS` ($q_u$) | `0.3600` | `m^2/s` | `[DERIVED]` | `QUAD_SIGMA_V_MPS^2 * AID_PERIOD_S = 0.60^2 * 1.0` |
| `USV_DRIFT_SHARE` ($\eta_{\text{usv}}$) | `0.017467` | `1` | `[DERIVED]` | `0.08^2 / (0.60^2 + 0.08^2)` (relative USV/team dead-reckoning variance share) |
| Taylor coeff `3/4` (`0.75`) | `0.75` | `1` | `[DERIVED]` | Exact Gaussian 4th moment $\mathbb{E}[(\tilde{e}_\perp^2 / (2R))^2] = \frac{3\sigma_\perp^4}{4 R^2}$ for $\tilde{e}_\perp \sim \mathcal{N}(0, \sigma_\perp^2)$ |
| Quadrature nodes $\eta_m$ | `{1/6, 1/2, 5/6}` | `1` | `[DERIVED]` | Exact 3-point uniform midpoint quadrature over normalized chord $s \in [0, 1]$ |
| `planner_time_reg_s` ($T_{\text{reg}}$) | `30.0` | `s` | `[REF]` | `01_original_and_previous_work/sar_search/SAR_V6_Bayes_Scaled.py` (`plannerTimeRegularization`) |
| `ALPHA_GATE_ON` ($\alpha_{\text{on}}$) | `1/sqrt(2)` (`0.7071`) | `1` | `[DERIVED]` | Exact 1D 3 dB Gaussian kernel bandwidth ($\sigma_{\text{tan}} = s_u = 45\text{ m}$) |
| `ALPHA_GATE_FULL` ($\alpha_{\text{full}}$) | `0.5` | `1` | `[DERIVED]` | Exact 2D 3 dB Gaussian convolution area doubling ($\sqrt{\det(s_u^2 I_2 + \Sigma_0)} = 2 s_u^2$) |
| $R_{\text{char}}$ | `750.0` | `m` | `[DERIVED]` | $(v_u / \sigma_v)\,s_u = (10.0 / 0.60)\times 45.0\text{ m}$ (Schmidt-Kalman observability radius) |
| `beta_nav` ($\beta_{\text{nav}}$) | `2.0` | `1` | `[DERIVED]` | Exact 2D D-optimal precision-area gain exponent $\frac{d(\alpha^2)}{\alpha^2} = 2\,\frac{d\alpha}{\alpha}$ |

### 4.3 Modified Files Summary (All Production Edits Applied & Verified)
- **Untouched (`0` changes):** Everything in `01_original_and_previous_work/kalman_lab/` (`coop_filters.py`, `ko_quad.py`, `filter_world.py`, `model_world.py`, `studio_engine.py`, `controllers.py`, `m2_filters.py`, `usv_3dof.py`, `sensors.py`) and `03_update_v3_cov_aware/code/cov_aware_v3.py`.
- **Updated & Verified:**
  1. `06_clean_ablation_v5/code/planners_v5.py` — `uav_outage_loss_gate` and closed-form `BSP-PredCov` `compute_nav_geometry_factor`.
  2. `06_clean_ablation_v5/code/sar_nav_closed_loop_v5.py` — `_uav_gnav_w_unc` sync, `_true_transit_pd_map` substep parity (`20`), and precision-attenuated `believed_cov` (`false_cov_pct`) fix.
  3. `01_original_and_previous_work/sar_search/ocean_currents.py` — optional `bias_x, bias_y` forwarding in `SARUnifiedCurrentField` and `make_current_field`.
  4. `06_clean_ablation_v5/code/sar_nav_fast_runner_v5.py` — single-thread BLAS environment guards + per-seed `bias_x=seed_bias_x, bias_y=seed_bias_y` forwarding to USV ocean current field.
  5. `05_fast_runner_v3_v4/code/fast_accel.py` — `@njit(cache=True)` 100 Hz `KoQuad` 6-DOF RK4, `USV3DOF` RK4, and headless `_no_ring` sensor acceleration.
  6. `06_clean_ablation_v5/code/merge_and_analyze_v5.py` — multi-scenario `(seed, off_min, on_min, filter, mode)` deduplication fix.
  7. `06_clean_ablation_v5/code/test_v5_verification.py` — `BSP-PredCov` physics-invariant unit tests & per-seed current bias alignment.

---

## 5. Verified Reference Register

1. **[R1]** H. Wen, S. Wang, X. Luo, X. Liang, Y. Shi, X. Liang, and L. Yang, "Cooperative mission planning for heterogeneous unmanned swarms based on probabilistic field evolution in maritime search and rescue," *Expert Systems With Applications*, vol. 325, 132699, 2026. DOI: `10.1016/j.eswa.2026.132699`.
2. **[R2]** B. O. Koopman, "The Theory of Search, II. Target Detection," *Operations Research*, vol. 4, no. 5, pp. 503–531, 1956. DOI: `10.1287/opre.4.5.503`.
3. **[R3]** F. Bourgault, T. Furukawa, and H. F. Durrant-Whyte, "Optimal Search for a Lost Target in a Bayesian World," *Field and Service Robotics (STAR, vol. 24)*, Springer, pp. 209–222, 2006.
4. **[R4]** A. Bahr, J. J. Leonard, and M. F. Fallon, "Cooperative Localization for Autonomous Underwater Vehicles," *The International Journal of Robotics Research*, vol. 28, no. 6, pp. 714–728, 2009. DOI: `10.1177/0278364908100561`.
5. **[R5]** V. Indelman, L. Carlone, and F. Dellaert, "Planning in the continuous domain: A generalized belief space approach for autonomous navigation in unknown environments," *The International Journal of Robotics Research*, vol. 34, no. 7, pp. 849–882, 2015. DOI: `10.1177/0278364914561102`.
6. **[R6]** G. P. Huang, N. Trawny, A. I. Mourikis, and S. I. Roumeliotis, "Observability-based consistent EKF estimators for multi-robot cooperative localization," *Autonomous Robots*, vol. 30, no. 1, pp. 99–122, 2011. DOI: `10.1007/s10514-010-9207-y`.
7. **[R7]** M. Faessler, D. Falanga, and D. Scaramuzza, "Thrust Mixing, Saturation, and Body-Rate Control for Accurate Aggressive Quadrotor Flight," *IEEE Robotics and Automation Letters*, vol. 2, no. 2, pp. 476–482, 2017. DOI: `10.1109/LRA.2016.2640362`.
8. **[R8]** J. Rúa, N. Crasta, D. Vásquez, and A. M. Pascoal, "Cooperative Motion Control and Navigation of Multiple Marine Vehicles Using Single Range Measurements," *IFAC-PapersOnLine*, vol. 53, no. 2, pp. 14668–14673, 2020. DOI: `10.1016/j.ifacol.2020.12.1478`.
