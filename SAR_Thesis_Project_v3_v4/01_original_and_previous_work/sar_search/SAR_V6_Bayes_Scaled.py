#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FINAL THREE-LAYER MARITIME SAR SIMULATION - CONTROLLED DIAGNOSTIC V6
PYTHON VERSION - BAYES UPDATE ONLY - SCALED V6 SCENARIO

The V6 scenario (1.2 km x 1.2 km, 15 min delay) is enlarged by a SIMILARITY
SCALING, so the belief at arrival has the same shape (TWO peaks) as in V6:
  - domain 5 km x 5 km        : lengths x G = 5000/1200 = 4.17
                                (LKP, start positions, truth offset, current
                                features, sigma0 = 70 G = 292 m)
  - deployment delay 25 min   : times x 5/3 (current periods, snapshots)
  - current speeds x G/(5/3) = 2.5 (drift distance v t grows by G)
  - diffusion x G^2/(5/3)     : D_parallel = 31.3, D_perp = 15.6 m^2/s
  - search duration 50 min; endurances scaled with the search duration
Agents are NOT scaled (physical): UAV 15 m/s, USV 4 m/s, V6 sensors
(UAV sigma/R = 45/120 m, USV sigma/R = 20/50 m). Planner settings = V6.
Grid 20 m (V6: 10 m).

Timeline (t = 0 is the REPORTED incident time):
  t = -10 ... +10 min     the person falls into the water at an unknown time
                          (belief: gradual injection over this window)
  t = -10 ... 25 min      pre-arrival drift (truth and belief move)
  search t = 0 ... 50 min UAV/USV search (absolute t = 25 ... 75 min)

Python translation of SAR_V6_Decision_Audit_Corrected.m in which ONLY the
exact Bayesian NOT-FOUND update is retained. The Wavelet, Bayes+Wavelet and
Alpha/Beta+Wavelet update rules (and their parameters) have been removed.
Everything else (truth model, belief prediction, sensor model, planner,
mid-course replanning, planner decision audit, figures, CSV outputs, videos
and numerical self-tests) is kept. Only the full model is run: exposure-time
(hazard) detection, conservative sensor profile, forecast planner and
mid-course replanning. The controlled component comparison runs of the
MATLAB version have been removed.

Requirements: Python 3.8+, numpy, matplotlib, pandas (SciPy is not needed).
Optional:     ffmpeg (for .mp4 videos; otherwise an animated .gif is written).

Probability convention:
  P[i, j]  = posterior probability in a modeled cell;
  Poutside = 1 - P.sum() = probability in an absorbing outside state.
Prediction transfers boundary outflow to that state without rescaling P.
Observations condition the augmented [P.ravel(), Poutside] distribution.
Re-entry from outside is not modeled. Entropy plots condition on being
inside; result mass histories report the separate in/out probabilities.

LAYER 1 - HIDDEN TRUTH: a single real target with a hidden trajectory.
          The planner NEVER uses its coordinates.
LAYER 2 - ESTIMATION / BELIEF: grid probability map propagated by
          nonlinear current + anisotropic diffusion.
LAYER 3 - SENSOR UPDATE: UAV/USV observe the hidden truth probabilistically.
          FOUND -> search terminates.  NOT FOUND -> Bayes update.

"""

import os
import math
import time
import copy
import pickle
import hashlib
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import animation


def convolve2d(A, K, mode='same'):
    """2-D convolution, 'same' size (equivalent to scipy.signal.convolve2d(A, K, mode='same')).

    Computed with NumPy FFTs so that SciPy is not required. Both inputs are
    nonnegative here, so FFT round-off below zero is clipped to zero.
    """
    if mode != 'same':
        raise ValueError("only mode='same' is implemented")
    A = np.atleast_2d(np.asarray(A, dtype=float))
    K = np.atleast_2d(np.asarray(K, dtype=float))
    s0 = A.shape[0] + K.shape[0] - 1
    s1 = A.shape[1] + K.shape[1] - 1
    full = np.fft.irfft2(np.fft.rfft2(A, (s0, s1)) * np.fft.rfft2(K, (s0, s1)), (s0, s1))
    r0 = (K.shape[0] - 1) // 2
    c0 = (K.shape[1] - 1) // 2
    out = full[r0:r0 + A.shape[0], c0:c0 + A.shape[1]]
    return np.maximum(out, 0.0)


RUN_NUMERICAL_SELF_TESTS = True

# ============================================================
# OUTPUT FOLDER
# ============================================================

OUTPUT_DIR = os.path.join(os.getcwd(), 'SAR_outputs_V6_bayes_scaled')

# ============================================================
# 1. SEARCH AREA
# ============================================================

Lx = 5000.0                     # [m]  (V6: 1200)
Ly = 5000.0                     # [m]
dx = 20.0                       # [m]  (V6: 10; 20 m keeps the 5 km run fast)
dy = 20.0                       # [m]

# SIMILARITY SCALING OF V6 (base layout 1200 m x 1200 m, base delay 15 min).
# The pre-arrival picture of V6 (drift + spreading -> two peaks) is kept exactly when
#   lengths   x G           (G = Lx / 1200)
#   times     x TIME_SCALE  (TIME_SCALE = deployment delay / 15 min)
#   current speeds x SPEED_SCALE = G / TIME_SCALE   (drift distance v t grows by G)
#   diffusion D    x G^2 / TIME_SCALE                (sqrt(2 D t) grows by G)
#   truth random-walk sigma x G / sqrt(TIME_SCALE)
# The agents (speeds, sensors) are physical and are NOT scaled.
BASE_LX = 1200.0
BASE_LY = 1200.0
BASE_DELAY = 15 * 60.0          # [s] V6 deployment delay
BASE_SEARCH = 15 * 60.0         # [s] V6 search duration
GX = Lx / BASE_LX
GY = Ly / BASE_LY
G = GX                          # length scale factor (= 4.17 for 5 km)

# ============================================================
# 2. LAST KNOWN POSITION + INITIAL BELIEF
# ============================================================

x0 = 300.0 * GX                 # [m]  same relative place as V6
y0 = 500.0 * GY                 # [m]
sigma0 = 70.0 * G               # [m]  (V6: 70)

# ============================================================
# 3. TIME + ESTIMATION MODEL
# ============================================================

dt = 5.0                        # [s]
deploymentDelay = 25 * 60.0     # [s]  (V6: 15 min)  time for the agents to arrive
searchDuration = 50 * 60.0      # [s]  (V6: 15 min)  search time after arrival

TIME_SCALE = deploymentDelay / BASE_DELAY     # = 5/3
SPEED_SCALE = G / TIME_SCALE                  # = 2.5 (current speeds only)
SEARCH_SCALE = searchDuration / BASE_SEARCH   # = 10/3 (endurances, search snapshots)

# Anisotropic belief diffusion of V6, scaled so that sqrt(2 D t) grows by G
D_parallel = 3.0 * G ** 2 / TIME_SCALE   # [m^2/s]  (V6: 3.0)
D_perp = 1.5 * G ** 2 / TIME_SCALE       # [m^2/s]  (V6: 1.5)

# ============================================================
# 4. SNAPSHOT TIMES
# ============================================================

# ============================================================
# 3B. UNCERTAIN INCIDENT (FALL) TIME
#
# Time t = 0 is the REPORTED incident time. The person fell into the water
# at an unknown time t0 in [-W, +W]. The belief is built as the mixture over
# t0: the initial Gaussian (section 2) is injected gradually, a fraction
# F(t + dt) - F(t) in every step, where F is the distribution of t0. Because
# the prediction is linear, this equals the weighted average of the beliefs
# for every possible fall time. The hidden truth falls at one t0 drawn from
# the same distribution. W = 0 gives the original model (all at t = 0).
# ============================================================

INCIDENT_TIME_UNCERTAINTY = 10 * 60.0     # [s] W: fall time in [-10, +10] min
INCIDENT_TIME_DISTRIBUTION = 'uniform'    # 'uniform' or 'normal' (truncated to [-W, +W])
INCIDENT_TIME_SIGMA = 5 * 60.0            # [s] standard deviation, only for 'normal'
INCIDENT_TIME_SEED = 16180                # draws the hidden true fall time

SIM_START = -INCIDENT_TIME_UNCERTAINTY    # [s] the simulation starts at the earliest fall time

# Six pre-arrival snapshots from the simulation start to the agents' arrival
deploymentSnapshotMinutes = (np.round(np.linspace(SIM_START, deploymentDelay, 6) / dt)
                             * dt / 60.0)
searchSnapshotMinutes = np.array([0, 5, 10, 15], dtype=float) * SEARCH_SCALE

# Peak finder for the figures: minimum distance between two marked peaks
PEAK_MIN_DISTANCE = 130.0 * GX  # [m]

# ============================================================
# 5. SENSOR MODEL
#
# Detection is exposure-time based. PDmax = probability of detecting a
# target at the footprint centre during one full REFERENCE exposure.
# These values (V6 "conservative_demo" profile) are an illustrative
# assumption, NOT an empirically calibrated maritime sensor model.
# ============================================================

SENSOR_MODEL = 'gaussian'
DETECTION_MODE = 'exposure_hazard'    # exposure-time (hazard) detection

# Sensor footprints (sigma, R) in metres - ORIGINAL V6 VALUES, NOT SCALED
# (a sensor is physical: its range does not grow with the map).
UAV_SENSOR_V6 = (45.0, 120.0)
USV_SENSOR_V6 = (20.0, 50.0)

# PDmax over the reference exposure [s], and detection efficiency while moving
UAV_PDMAX, UAV_REFERENCE_EXPOSURE, UAV_TRANSIT_EFFICIENCY = 0.90, 10.0, 0.25
USV_PDMAX, USV_REFERENCE_EXPOSURE, USV_TRANSIT_EFFICIENCY = 0.78, 20.0, 0.35

# ============================================================
# 6. UAV PARAMETERS
# ============================================================

uavInitialPosition = [150.0 * GX, 150.0 * GY]   # same relative place as V6
uavSpeed = 15.0                 # [m/s]
uavSensingDuration = 10.0       # [s]
uavEndurance = 20 * 60.0 * SEARCH_SCALE   # [s]  (V6: 20 min for a 15 min search)
uavTransitDetectionEnabled = True

# ============================================================
# 7. USV PARAMETERS
# ============================================================

usvInitialPosition = [150.0 * GX, 900.0 * GY]   # same relative place as V6
usvSpeed = 4.0                  # [m/s]
usvSensingDuration = 20.0       # [s]
usvEndurance = 45 * 60.0 * SEARCH_SCALE   # [s]  (V6: 45 min for a 15 min search)
usvTransitDetectionEnabled = True

# Number of sub-intervals used to integrate detection hazard inside each step.
detectionIntegrationSubsteps = 20   # (V6)

# ============================================================
# 8. PLANNING SETTINGS
# ============================================================

overlapPenaltyStrength = 0.85
overlapPenaltySigma = 140.0     # [m]  (V6)

coveragePenaltyPower = 2.0
revisitFloor = 0.10

plannerForecastStep = 30.0      # [s]  (V6)
plannerTimeRegularization = 30.0  # [s], utility smoothing only

midcourseReplanEnabled = True
midcourseReplanInterval = 30.0              # [s]
midcourseReplanImprovementThreshold = 0.25  # 25% utility improvement
midcourseReplanMinTargetShift = 50.0        # [m]  (V6)
midcourseReplanMinRemainingDistance = 40.0  # [m]  (V6)

TARGET_LABEL_STEP = 2

# ============================================================
# 10. HIDDEN TRUTH SETTINGS
# ============================================================

TRUTH_INITIAL_OFFSET = [25.0 * G, -20.0 * G]   # [m] from LKP (V6: 25, -20)
truthProcessSigma = 0.25 * G / math.sqrt(TIME_SCALE)   # [m/sqrt(s)] (V6: 0.25)
truthBiasX = 0.010 * SPEED_SCALE       # [m/s] (V6: 0.010)
truthBiasY = -0.008 * SPEED_SCALE      # [m/s] (V6: -0.008)


TRUTH_SEED = 31415
SENSOR_SEED = 27182

# ============================================================
# 11. VIDEO SETTINGS
# ============================================================

MAKE_VIDEO = True
videoPeriodicFrameSeconds = 10.0 * TIME_SCALE
videoFrameRate = 4

# Show all figures at the end (they are also saved as PNG files).
SHOW_FIGURES = True

# ============================================================
# 12. UPDATE METHOD (Bayes only)
# ============================================================

updateLabels = ['Bayes']
numberMethods = len(updateLabels)


# ============================================================
# SMALL HELPERS (MATLAB-compatible behaviour)
# ============================================================

def mround(v):
    """MATLAB round (half away from zero) for non-negative values."""
    return int(np.floor(v + 0.5))


def matlab_max(A):
    """max(A(:)) with MATLAB column-major tie-breaking -> (value, (row, col))."""
    A = np.asarray(A)
    flat = A.ravel(order='F')
    idx = int(np.argmax(flat))
    r, c = np.unravel_index(idx, A.shape, order='F')
    return float(flat[idx]), (int(r), int(c))


def show_map(ax, x, y, P, vmin=None, vmax=None):
    """Equivalent of imagesc(x,y,P); axis xy; axis equal; axis tight."""
    ddx = x[1] - x[0] if len(x) > 1 else 1.0
    ddy = y[1] - y[0] if len(y) > 1 else 1.0
    im = ax.imshow(P, origin='lower', cmap='turbo', vmin=vmin, vmax=vmax,
                   extent=[x[0] - ddx / 2, x[-1] + ddx / 2,
                           y[0] - ddy / 2, y[-1] + ddy / 2],
                   aspect='equal', interpolation='nearest')
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    return im


def save_fig(fig, outputDir, name):
    path = os.path.join(outputDir, name)
    fig.savefig(path, dpi=150)
    return path


def grid_shape(n, maxCols=2):
    ncols = min(n, maxCols)
    nrows = int(math.ceil(n / ncols))
    return nrows, ncols


# ============================================================
# MAIN SCRIPT
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f'Output folder: {OUTPUT_DIR}')

    totalScriptTimer = time.perf_counter()

    # ---------------- 1. grid ----------------
    x = np.arange(0.0, Lx + dx / 2, dx)
    y = np.arange(0.0, Ly + dy / 2, dy)
    X, Y = np.meshgrid(x, y)
    Nx = len(x)
    Ny = len(y)

    # ---------------- 2. initial belief ----------------
    P0 = np.exp(-0.5 * (((X - x0) ** 2) / sigma0 ** 2
                        + ((Y - y0) ** 2) / sigma0 ** 2))
    P0 = P0 / P0.sum()

    # ---------------- 3. time ----------------
    if not (0 <= INCIDENT_TIME_UNCERTAINTY < deploymentDelay):
        raise ValueError('INCIDENT_TIME_UNCERTAINTY must be >= 0 and shorter than deploymentDelay.')
    # steps from the simulation start (earliest fall time) to the agents' arrival
    deploymentSteps = mround((deploymentDelay - SIM_START) / dt)
    searchSteps = mround(searchDuration / dt)
    totalSteps = deploymentSteps + searchSteps

    deploymentSnapshotTimes = deploymentSnapshotMinutes * 60
    searchSnapshotTimes = searchSnapshotMinutes * 60

    # ---------------- 7A. sensor profile ----------------
    uavPDmax, uavSensorSigma, uavSensorRadius = UAV_PDMAX, *UAV_SENSOR_V6
    uavReferenceExposure, uavTransitEfficiency = UAV_REFERENCE_EXPOSURE, UAV_TRANSIT_EFFICIENCY
    usvPDmax, usvSensorSigma, usvSensorRadius = USV_PDMAX, *USV_SENSOR_V6
    usvReferenceExposure, usvTransitEfficiency = USV_REFERENCE_EXPOSURE, USV_TRANSIT_EFFICIENCY

    # ---------------- 13. config ----------------
    cfg = SimpleNamespace(
        Lx=Lx, Ly=Ly, dx=dx, dy=dy, x=x, y=y, X=X, Y=Y, Nx=Nx, Ny=Ny, dt=dt,
        D_parallel=D_parallel, D_perp=D_perp,
        deploymentDelay=deploymentDelay, deploymentSteps=deploymentSteps,
        simStart=SIM_START, incidentTimeUncertainty=INCIDENT_TIME_UNCERTAINTY,
        incidentTimeDistribution=INCIDENT_TIME_DISTRIBUTION,
        searchDuration=searchDuration, searchSteps=searchSteps,
        searchSnapshotMinutes=searchSnapshotMinutes,
        searchSnapshotTimes=searchSnapshotTimes,
        sensorModel=SENSOR_MODEL,
        uavInitialPosition=uavInitialPosition, uavSpeed=uavSpeed,
        uavPDmax=uavPDmax, uavSensorSigma=uavSensorSigma,
        uavSensorRadius=uavSensorRadius, uavSensingDuration=uavSensingDuration,
        uavEndurance=uavEndurance,
        uavTransitDetectionEnabled=uavTransitDetectionEnabled,
        uavReferenceExposure=uavReferenceExposure,
        uavTransitEfficiency=uavTransitEfficiency,
        usvInitialPosition=usvInitialPosition, usvSpeed=usvSpeed,
        usvPDmax=usvPDmax, usvSensorSigma=usvSensorSigma,
        usvSensorRadius=usvSensorRadius, usvSensingDuration=usvSensingDuration,
        usvEndurance=usvEndurance,
        usvTransitDetectionEnabled=usvTransitDetectionEnabled,
        usvReferenceExposure=usvReferenceExposure,
        usvTransitEfficiency=usvTransitEfficiency,
        overlapPenaltyStrength=overlapPenaltyStrength,
        overlapPenaltySigma=overlapPenaltySigma,
        coveragePenaltyPower=coveragePenaltyPower, revisitFloor=revisitFloor,
        plannerForecastStep=plannerForecastStep,
        plannerTimeRegularization=plannerTimeRegularization,
        midcourseReplanEnabled=midcourseReplanEnabled,
        midcourseReplanInterval=midcourseReplanInterval,
        midcourseReplanImprovementThreshold=midcourseReplanImprovementThreshold,
        midcourseReplanMinTargetShift=midcourseReplanMinTargetShift,
        midcourseReplanMinRemainingDistance=midcourseReplanMinRemainingDistance,
        detectionIntegrationSubsteps=detectionIntegrationSubsteps,
        detectionMode=DETECTION_MODE,
        useForecastPlanner=True,
        quiet=False, experimentName='V4_FULL',
        makeVideo=MAKE_VIDEO,
        videoPeriodicFrameSeconds=videoPeriodicFrameSeconds,
        videoFrameRate=videoFrameRate,
        outputDir=OUTPUT_DIR)

    # ---------------- 14. numerical stability ----------------
    diffusionLimit = 1 / (2 * max(D_parallel, D_perp) * (1 / dx ** 2 + 1 / dy ** 2))

    print()
    print('=============================================')
    print('FINAL THREE-LAYER SIMULATION (BAYES ONLY)')
    print('=============================================')
    print(f'Grid points = {Nx * Ny}')
    print(f'dt = {dt:.2f} s')
    print(f'Diffusion reference limit ~= {diffusionLimit:.3f} s; '
          'adaptive combined CFL substeps enabled.')
    print(f'Deployment delay = {deploymentDelay / 60:.1f} min after the reported incident time')
    print(f'Incident (fall) time uncertainty = +-{INCIDENT_TIME_UNCERTAINTY / 60:.1f} min '
          f'({INCIDENT_TIME_DISTRIBUTION}); simulation starts at t = {SIM_START / 60:.1f} min')
    print(f'Search duration = {searchDuration / 60:.1f} min')
    print(f'Domain = {Lx / 1000:.1f} km x {Ly / 1000:.1f} km | grid {dx:.0f} m | LKP sigma {sigma0:.0f} m')
    print(f'Scale: lengths x {G:.3f} | times x {TIME_SCALE:.3f} | current speeds x {SPEED_SCALE:.3f} | '
          f'D_parallel = {D_parallel:.2f}, D_perp = {D_perp:.2f} m^2/s')
    print(f'Sensor model = {SENSOR_MODEL}')
    print('Update method = Bayes')
    print(f'Planner time regularization = {plannerTimeRegularization:.1f} s')
    print(f'UAV: R={uavSensorRadius:.1f} m | sigma={uavSensorSigma:.1f} m | '
          f'PDref={uavPDmax:.2f} over {uavReferenceExposure:.1f} s | '
          f'transit efficiency={uavTransitEfficiency:.2f}')
    print(f'USV: R={usvSensorRadius:.1f} m | sigma={usvSensorSigma:.1f} m | '
          f'PDref={usvPDmax:.2f} over {usvReferenceExposure:.1f} s | '
          f'transit efficiency={usvTransitEfficiency:.2f}')
    print(f'Detection integration substeps per dt = {detectionIntegrationSubsteps}')
    print(f'Mid-course replanning = {int(midcourseReplanEnabled)} | '
          f'interval={midcourseReplanInterval:.1f} s | '
          f'improvement threshold={100 * midcourseReplanImprovementThreshold:.0f}%')
    print(f'Detection mode = {cfg.detectionMode}')
    print(f'Output folder = {OUTPUT_DIR}')
    print('=============================================')

    # ---------------- 15. truth trajectory ----------------
    if RUN_NUMERICAL_SELF_TESTS:
        run_sar_regression_checks(cfg)

    truthFallTime = sample_incident_time(INCIDENT_TIME_SEED)
    truth = build_truth_trajectory(
        x0 + TRUTH_INITIAL_OFFSET[0], y0 + TRUTH_INITIAL_OFFSET[1],
        totalSteps, dt, Lx, Ly, truthBiasX, truthBiasY,
        truthProcessSigma, TRUTH_SEED, SIM_START, truthFallTime)

    truthInsideDomain = ((truth.x >= 0) & (truth.x <= Lx)
                         & (truth.y >= 0) & (truth.y <= Ly))
    if not truthInsideDomain.all():
        firstOutside = int(np.argmax(~truthInsideDomain))
        warnings.warn(
            f'Hidden truth leaves the modeled domain at absolute '
            f't = {truth.time[firstOutside] / 60:.2f} min. Results after that '
            f'time should be interpreted as out-of-domain target behavior.')

    # ---------------- 16. sensor random numbers ----------------
    rs = np.random.RandomState(SENSOR_SEED)
    sensorRandom = {'UAV': rs.random_sample(searchSteps),
                    'USV': rs.random_sample(searchSteps)}

    # ---------------- 17. phase A: pre-arrival prediction ----------------
    # Mass already in the water at the simulation start (0 for W > 0, 1 for W = 0)
    P = incident_time_cdf(SIM_START) * P0
    nDepSnapshots = len(deploymentSnapshotTimes)
    deploymentHistory = [None] * nDepSnapshots
    deploymentPeakCount = np.zeros(nDepSnapshots, dtype=int)
    depSnapIdx = 0
    if abs(SIM_START - deploymentSnapshotTimes[0]) < dt / 2:
        deploymentHistory[0] = P
        px, py, _ = find_true_local_peaks(P, x, y, 4, PEAK_MIN_DISTANCE, 0.30)
        deploymentPeakCount[0] = len(px)
        depSnapIdx = 1

    DriftTrail = P * dt
    deploymentTimer = time.perf_counter()

    for k in range(1, deploymentSteps + 1):
        previousTime = SIM_START + (k - 1) * dt
        currentTime = SIM_START + k * dt
        P, _ = predict_belief_one_step(P, X, Y, previousTime, dt, dx, dy,
                                       D_parallel, D_perp, Lx, Ly)
        # probability that the person fell into the water during this step
        injected = incident_time_cdf(currentTime) - incident_time_cdf(previousTime)
        if injected > 0:
            P = P + injected * P0
        DriftTrail = DriftTrail + P * dt
        if depSnapIdx < nDepSnapshots:
            if abs(currentTime - deploymentSnapshotTimes[depSnapIdx]) < dt / 2:
                deploymentHistory[depSnapIdx] = P
                px, py, _ = find_true_local_peaks(P, x, y, 4, PEAK_MIN_DISTANCE, 0.30)
                deploymentPeakCount[depSnapIdx] = len(px)
                depSnapIdx += 1

    deploymentRuntime = time.perf_counter() - deploymentTimer
    Parrival = P

    arrivalTruthIndex = deploymentSteps            # 0-based
    truthAtArrivalX = truth.x[arrivalTruthIndex]
    truthAtArrivalY = truth.y[arrivalTruthIndex]

    # ---------------- 18. arrival information ----------------
    arrivalPeakX, arrivalPeakY, arrivalPeakValue = \
        find_true_local_peaks(Parrival, x, y, 4, PEAK_MIN_DISTANCE, 0.30)

    print()
    print('=============================================')
    print('AT UAV/USV ARRIVAL')
    print('=============================================')
    print(f'Absolute time = {deploymentDelay / 60:.2f} min')
    print(f'Truth (hidden from planner) = ({truthAtArrivalX:.2f}, {truthAtArrivalY:.2f}) m')
    print(f'True fall time (hidden from planner) = {truthFallTime / 60:+.2f} min')
    print(f'In-domain belief mass = {Parrival.sum():.12f} | '
          f'Outside = {max(0.0, 1 - Parrival.sum()):.12f}')
    print(f'Significant belief peaks = {len(arrivalPeakX)}')
    for p in range(len(arrivalPeakX)):
        print(f'Peak {p + 1} -> ({arrivalPeakX[p]:.1f}, {arrivalPeakY[p]:.1f}), '
              f'P={arrivalPeakValue[p]:.8f}')
    print(f'Pre-arrival prediction runtime = {deploymentRuntime:.6f} s')
    print('=============================================')

    # ---------------- 19. run search (Bayes) ----------------
    results = []
    for m in range(numberMethods):
        print('\n')
        print('#############################################')
        print(f'RUNNING {m + 1}/{numberMethods} : {updateLabels[m]}')
        print('#############################################')
        results.append(run_search_scenario(Parrival, updateLabels[m], cfg,
                                           truth, sensorRandom))

    # ---------------- 20. FIGURE 1 - current field ----------------
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111)
    displayTime = 9 * 60.0 * TIME_SCALE   # V6: 9 min
    VXd, VYd = nonlinear_current_field(X, Y, displayTime, Lx, Ly)
    skip = 15
    ax.quiver(X[::skip, ::skip], Y[::skip, ::skip],
              VXd[::skip, ::skip], VYd[::skip, ::skip], angles='xy')
    ax.set_aspect('equal')
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)
    ax.grid(True)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Spatially and Temporally Varying Nonlinear Current Field')
    save_fig(fig, OUTPUT_DIR, 'fig01_current_field.png')

    # ---------------- 21. FIGURE 2 - pre-arrival belief evolution ----------------
    depMax = max(h.max() for h in deploymentHistory)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    im = None
    for s, ax in enumerate(axes.ravel()):
        im = show_map(ax, x, y, deploymentHistory[s], 0, max(depMax, np.finfo(float).tiny))
        pkx, pky, _ = find_true_local_peaks(deploymentHistory[s], x, y, 4, PEAK_MIN_DISTANCE, 0.30)
        ax.plot(pkx, pky, 's', mfc='none', mec='w', ms=8, mew=1.5)
        ax.set_title(f't = {deploymentSnapshotMinutes[s]:.0f} min | peaks = {len(pkx)}')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
    cb = fig.colorbar(im, ax=axes.ravel().tolist())
    cb.set_label('Probability')
    fig.suptitle('Pre-Arrival Belief Evolution: Drift + Diffusion Only')
    save_fig(fig, OUTPUT_DIR, 'fig02_prearrival_evolution.png')

    # ---------------- 22. FIGURE 3 - cumulative belief trail ----------------
    DriftTrailNormalized = DriftTrail / max(DriftTrail.sum(), np.finfo(float).tiny)
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111)
    im = show_map(ax, x, y, DriftTrailNormalized)
    fig.colorbar(im, ax=ax)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Pre-Arrival Time-Integrated Belief Trail')
    save_fig(fig, OUTPUT_DIR, 'fig03_prearrival_trail.png')

    # ---------------- 23. FIGURE 4 - belief at arrival + truth ----------------
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111)
    im = show_map(ax, x, y, Parrival)
    fig.colorbar(im, ax=ax)
    for p in range(len(arrivalPeakX)):
        ax.plot(arrivalPeakX[p], arrivalPeakY[p], 'o', mfc='none', mec='w', ms=11, mew=2)
        ax.text(arrivalPeakX[p] + 60, arrivalPeakY[p] + 60, f'Peak {p + 1}',
                color='w', fontweight='bold')
    ax.plot(truthAtArrivalX, truthAtArrivalY, 'm*', ms=14, mew=2.5)
    ax.text(truthAtArrivalX + 60, truthAtArrivalY - 100,
            'Hidden truth (evaluation only)', color='m', fontweight='bold')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title(f'Belief at UAV-USV Arrival Time ({deploymentDelay / 60:.0f} min after the reported incident)')
    save_fig(fig, OUTPUT_DIR, 'fig04_belief_at_arrival.png')

    # ---------------- 24. FIGURE 5 - search belief evolution ----------------
    nSearchSnapshots = len(searchSnapshotTimes)
    searchMax = max(r.beliefHistory[s].max() for r in results
                    for s in range(nSearchSnapshots))
    fig, axes = plt.subplots(numberMethods, nSearchSnapshots,
                             figsize=(18, 5 * numberMethods + 1),
                             constrained_layout=True, squeeze=False)
    for m in range(numberMethods):
        r = results[m]
        for s in range(nSearchSnapshots):
            ax = axes[m, s]
            im = show_map(ax, x, y, r.beliefHistory[s], 0,
                          max(searchMax, np.finfo(float).tiny))
            if r.snapshotActive[s]:
                ti = min(deploymentSteps + mround(searchSnapshotTimes[s] / dt),
                         len(truth.x) - 1)
                dtx, dty = truth.x[ti], truth.y[ti]
                status = ''
            else:
                dtx, dty = r.finalTruthX, r.finalTruthY
                status = ' | search already terminated'
            ax.plot(dtx, dty, 'm*', ms=8, mew=1.2)
            ax.set_title(f'{updateLabels[m]} | search t = '
                         f'{searchSnapshotMinutes[s]:.0f} min{status}', fontsize=9)
            if s == 0:
                ax.set_ylabel('y [m]')
            if m == numberMethods - 1:
                ax.set_xlabel('x [m]')
    cb = fig.colorbar(im, ax=axes.ravel().tolist())
    cb.set_label('Probability')
    fig.suptitle('Search-Phase Belief Evolution (magenta star = hidden truth for evaluation)')
    save_fig(fig, OUTPUT_DIR, 'fig05_search_evolution.png')

    # ---------------- 25. FIGURE 6 - final belief ----------------
    finalMax = max(r.Pfinal.max() for r in results)
    nr, nc = grid_shape(numberMethods)
    fig, axes = plt.subplots(nr, nc, figsize=(9 * nc, 8 * nr),
                             constrained_layout=True, squeeze=False)
    for m in range(numberMethods):
        r = results[m]
        ax = axes.ravel()[m]
        im = show_map(ax, x, y, r.Pfinal, 0, max(finalMax, np.finfo(float).tiny))
        ax.plot(r.finalPeakX, r.finalPeakY, 'o', mfc='none', mec='w', ms=9, mew=1.5)
        ax.plot(r.finalTruthX, r.finalTruthY, 'm*', ms=13, mew=2)
        if r.found:
            statusText = f'FOUND by {r.foundBy} at {r.foundSearchTime / 60:.2f} min'
        else:
            statusText = 'NOT FOUND'
        ax.set_title(f'{updateLabels[m]}\n{statusText}')
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
    for ax in axes.ravel()[numberMethods:]:
        ax.axis('off')
    cb = fig.colorbar(im, ax=axes.ravel().tolist())
    cb.set_label('Probability')
    fig.suptitle('Final Belief and Hidden Truth')
    save_fig(fig, OUTPUT_DIR, 'fig06_final_belief.png')

    # ---------------- 26. FIGURE 7 - trajectories ----------------
    fig, axes = plt.subplots(nr, nc, figsize=(10 * nc, 8.5 * nr),
                             constrained_layout=True, squeeze=False)
    for m in range(numberMethods):
        r = results[m]
        ax = axes.ravel()[m]
        show_map(ax, x, y, r.Pfinal)
        truthEnd = r.finalTruthIndex
        ax.plot(truth.x[arrivalTruthIndex:truthEnd + 1],
                truth.y[arrivalTruthIndex:truthEnd + 1], 'm--', lw=1.5,
                label='Hidden true path')
        ax.plot(r.uav.pathX, r.uav.pathY, '-', color='C0', lw=1.5, label='UAV path')
        ax.plot(r.usv.pathX, r.usv.pathY, '-', color='C1', lw=1.5, label='USV path')
        for q in range(0, len(r.uav.targetXHistory), TARGET_LABEL_STEP):
            tx_, ty_ = r.uav.targetXHistory[q], r.uav.targetYHistory[q]
            ax.plot(tx_, ty_, 'w+', ms=7, mew=1)
            ax.text(tx_ + 7, ty_ + 7, f'U{q + 1}', color='w', fontsize=7, fontweight='bold')
        for q in range(0, len(r.usv.targetXHistory), TARGET_LABEL_STEP):
            tx_, ty_ = r.usv.targetXHistory[q], r.usv.targetYHistory[q]
            ax.plot(tx_, ty_, 'wx', ms=7, mew=1)
            ax.text(tx_ + 7, ty_ - 12, f'S{q + 1}', color='w', fontsize=7, fontweight='bold')
        if r.found:
            ax.plot(r.finalTruthX, r.finalTruthY, 'm*', ms=14, mew=2.2)
        ax.set_title(updateLabels[m])
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
        if m == 0:
            ax.legend(loc='best')
    for ax in axes.ravel()[numberMethods:]:
        ax.axis('off')
    fig.suptitle('Search Paths and Destination Order')
    save_fig(fig, OUTPUT_DIR, 'fig07_paths.png')

    # ---------------- 27. FIGURE 8 - detection time ----------------
    detectionMinutes = np.array([r.foundSearchTime / 60 if r.found
                                 else searchDuration / 60 for r in results])
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111)
    ax.bar(np.arange(1, numberMethods + 1), detectionMinutes)
    ax.grid(True)
    ax.set_xticks(np.arange(1, numberMethods + 1))
    ax.set_xticklabels(updateLabels)
    ax.set_ylabel('Search time [min]')
    ax.set_title(f'Detection Time ({searchDuration / 60:.0f} min = not found within horizon)')
    save_fig(fig, OUTPUT_DIR, 'fig08_detection_time.png')

    # ---------------- 28. FIGURE 9 - coverage ----------------
    fig, axes = plt.subplots(nr, nc, figsize=(9 * nc, 8 * nr),
                             constrained_layout=True, squeeze=False)
    for m in range(numberMethods):
        ax = axes.ravel()[m]
        im = show_map(ax, x, y, results[m].coverage, 0, 1)
        ax.set_title(updateLabels[m])
        ax.set_xlabel('x [m]')
        ax.set_ylabel('y [m]')
    for ax in axes.ravel()[numberMethods:]:
        ax.axis('off')
    cb = fig.colorbar(im, ax=axes.ravel().tolist())
    cb.set_label('Cumulative search coverage')
    fig.suptitle('Search Coverage Memory')
    save_fig(fig, OUTPUT_DIR, 'fig09_coverage.png')

    # ---------------- 29. FIGURE 10 - entropy ----------------
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111)
    for m in range(numberMethods):
        ax.plot(np.array(results[m].entropyTimeFull) / 60,
                results[m].entropyFull, '-', lw=2, label=updateLabels[m])
    ax.grid(True)
    ax.set_xlabel('Search time after UAV-USV arrival [min]')
    ax.set_ylabel('Conditional in-domain entropy [nats]')
    ax.set_title('Belief Entropy During Active Search (curve stops at termination)')
    ax.legend(loc='best')
    save_fig(fig, OUTPUT_DIR, 'fig10_entropy.png')

    # ---------------- 29B. common-window entropy CSV ----------------
    commonEntropyEnd = min(r.entropyTimeFull[-1] for r in results)
    nCommon = int(np.floor(commonEntropyEnd / dt + 1e-9))
    commonEntropyTime = np.arange(nCommon + 1) * dt
    commonEntropyMatrix = np.full((len(commonEntropyTime), numberMethods), np.nan)
    for m in range(numberMethods):
        t_all = np.asarray(results[m].entropyTimeFull, float)
        h_all = np.asarray(results[m].entropyFull, float)
        _, uidx = np.unique(t_all, return_index=True)
        uidx = np.sort(uidx)
        tu, hu = t_all[uidx], h_all[uidx]
        if len(tu) == 1:
            commonEntropyMatrix[:, m] = hu[0]
        else:
            commonEntropyMatrix[:, m] = np.interp(commonEntropyTime, tu, hu)
    entropyCommonTable = pd.DataFrame(
        np.column_stack([commonEntropyTime, commonEntropyMatrix]),
        columns=['Time_s'] + [lbl.replace(' ', '_') for lbl in updateLabels])
    entropyCommonTable.to_csv(os.path.join(OUTPUT_DIR, 'entropy_common_window.csv'),
                              index=False)

    # ---------------- 30. planner diagnostic figures ----------------
    plot_planner_diagnostic_figures(results, cfg, updateLabels, OUTPUT_DIR)
    write_planner_decision_audit_csv(results, updateLabels, OUTPUT_DIR)

    # ---------------- 31. numeric comparison ----------------
    print('\n')
    print('=' * 95)
    print('FINAL THREE-LAYER RESULT (BAYES)')
    print('=' * 95)
    print(f'{"Method":<24} | {"Found":<5} | {"By":<4} | {"Detection mode":<17} | '
          f'{"Tfind":>8} | {"Searches":>8} | {"Misses":>8} | {"UAVdist":>8} | {"USVdist":>8}')
    print('-' * 116)
    for m in range(numberMethods):
        r = results[m]
        totalSearches = r.uav.searchCount + r.usv.searchCount
        if r.found:
            foundText, byText, modeText, tFind = 'YES', r.foundBy, r.foundMode, r.foundSearchTime / 60
        else:
            foundText, byText, modeText, tFind = 'NO', '-', '-', float('nan')
        print(f'{updateLabels[m]:<24} | {foundText:<5} | {byText:<4} | {modeText:<17} | '
              f'{tFind:8.3f} | {totalSearches:8d} | {r.missedDetectionOpportunities:8d} | '
              f'{r.uavDistance:8.1f} | {r.usvDistance:8.1f}')
    print('=' * 95)

    # ---------------- 32. event logs ----------------
    for m in range(numberMethods):
        r = results[m]
        print()
        print('=============================================')
        print(f'SEARCH LOG : {updateLabels[m]}')
        print('=============================================')
        if len(r.eventTimes) == 0:
            print('No completed sensing events.')
        else:
            for e in range(len(r.eventTimes)):
                print(f'{e + 1:2d} | t={r.eventTimes[e] / 60:6.2f} min | '
                      f'{r.eventAgents[e]:<3} | target#={r.eventTargetNumbers[e]:2d} | '
                      f'{r.eventTypes[e]:<17} | ({r.eventX[e]:.1f}, {r.eventY[e]:.1f}) | '
                      f'truthDist={r.eventTruthDistance[e]:7.2f} m | '
                      f'PD={r.eventPDtruth[e]:5.3f} | rand={r.eventRandomDraw[e]:5.3f} | '
                      f'{r.eventOutcome[e]:<9} | removed={r.eventRemovedMass[e]:.6f}')

    # ---------------- 33. save numeric results ----------------
    rows = []
    for m in range(numberMethods):
        r = results[m]
        rows.append({
            'Method': updateLabels[m],
            'Found': r.found,
            'FoundBy': r.foundBy if r.found else '-',
            'DetectionMode': r.foundMode if r.found else '-',
            'DetectionTime_min': r.foundSearchTime / 60 if r.found else np.nan,
            'TotalSearches': r.uav.searchCount + r.usv.searchCount,
            'MissedOpportunities': r.missedDetectionOpportunities,
            'UAVDetectionChecks': r.uav.detectionCheckCount,
            'USVDetectionChecks': r.usv.detectionCheckCount,
            'UAVDistance_m': r.uavDistance,
            'USVDistance_m': r.usvDistance,
            'ScenarioRuntime_s': r.runtime,
            'FinalInDomainMass': r.finalInDomainMass,
            'FinalOutsideMass': r.finalOutsideMass})
    comparisonTable = pd.DataFrame(rows)
    comparisonCSV = os.path.join(OUTPUT_DIR, 'bayes_result_summary.csv')
    comparisonTable.to_csv(comparisonCSV, index=False)

    resultsFile = os.path.join(OUTPUT_DIR, 'bayes_results.pkl')
    with open(resultsFile, 'wb') as f:
        pickle.dump({'results': results, 'truth': truth, 'cfg': cfg,
                     'comparisonTable': comparisonTable, 'Parrival': Parrival,
                     'DriftTrailNormalized': DriftTrailNormalized,
                     'truthFallTime': truthFallTime}, f)
    print(f'\nSaved summary CSV: {comparisonCSV}')
    print(f'Saved Python results: {resultsFile}')

    # ---------------- 35. videos ----------------
    if MAKE_VIDEO:
        for m in range(numberMethods):
            safeLabel = ''.join(c if c.isalnum() else '_' for c in updateLabels[m].lower())
            videoFileName = os.path.join(OUTPUT_DIR, f'three_layer_{safeLabel}.mp4')
            actual = write_scenario_video(results[m], truth, cfg, updateLabels[m], videoFileName)
            print(f'Video written: {actual}')

    # ---------------- 36. total runtime ----------------
    print()
    print('=============================================')
    print(f'TOTAL SCRIPT RUNTIME = {time.perf_counter() - totalScriptTimer:.6f} s')
    print('=============================================')

    if SHOW_FIGURES:
        plt.show()

    return results


# ============================================================
# LOCAL FUNCTION 1 - BUILD HIDDEN TRUTH TRAJECTORY
# ============================================================

def build_truth_trajectory(truthX0, truthY0, totalSteps, dt, Lx, Ly,
                           truthBiasX, truthBiasY, processSigma, seed,
                           tStart=0.0, fallTime=0.0):
    # The person stays at the fall point until fallTime, then drifts.
    rs = np.random.RandomState(seed)
    t_arr = tStart + np.arange(totalSteps + 1) * dt
    tx = np.zeros(totalSteps + 1)
    ty = np.zeros(totalSteps + 1)
    tx[0] = truthX0
    ty[0] = truthY0
    for k in range(totalSteps):
        t = t_arr[k]
        if t_arr[k + 1] <= fallTime:          # not yet in the water
            tx[k + 1], ty[k + 1] = tx[k], ty[k]
            continue
        t = max(t, fallTime)                  # the fall step drifts only after the fall
        tau = t_arr[k + 1] - t
        VxM, VyM = nonlinear_current_field(tx[k], ty[k], t, Lx, Ly)
        dVx, dVy = true_current_mismatch(tx[k], ty[k], t, Lx, Ly, truthBiasX, truthBiasY)
        tx[k + 1] = tx[k] + (VxM + dVx) * tau + processSigma * math.sqrt(tau) * rs.standard_normal()
        ty[k + 1] = ty[k] + (VyM + dVy) * tau + processSigma * math.sqrt(tau) * rs.standard_normal()
    return SimpleNamespace(time=t_arr, x=tx, y=ty, fallTime=fallTime)


# ============================================================
# LOCAL FUNCTION 1B - DISTRIBUTION OF THE INCIDENT (FALL) TIME
# ============================================================

def incident_time_cdf(t):
    """F(t) = probability that the person is already in the water at time t."""
    W = INCIDENT_TIME_UNCERTAINTY
    if W <= 0:
        return 1.0 if t >= 0 else 0.0
    if t <= -W:
        return 0.0
    if t >= W:
        return 1.0
    dist = INCIDENT_TIME_DISTRIBUTION.lower()
    if dist == 'uniform':
        return (t + W) / (2 * W)
    if dist == 'normal':
        def phi(z):
            return 0.5 * (1 + math.erf(z / math.sqrt(2)))
        s_ = INCIDENT_TIME_SIGMA
        lo, hi = phi(-W / s_), phi(W / s_)
        return (phi(t / s_) - lo) / (hi - lo)
    raise ValueError(f'Unknown INCIDENT_TIME_DISTRIBUTION: {INCIDENT_TIME_DISTRIBUTION}')


def sample_incident_time(seed):
    """Hidden true fall time, drawn from the same distribution as the belief uses."""
    W = INCIDENT_TIME_UNCERTAINTY
    if W <= 0:
        return 0.0
    rs = np.random.RandomState(seed)
    dist = INCIDENT_TIME_DISTRIBUTION.lower()
    if dist == 'uniform':
        return float(rs.uniform(-W, W))
    if dist == 'normal':
        while True:                            # truncated normal by rejection
            t0 = float(rs.normal(0.0, INCIDENT_TIME_SIGMA))
            if -W <= t0 <= W:
                return t0
    raise ValueError(f'Unknown INCIDENT_TIME_DISTRIBUTION: {INCIDENT_TIME_DISTRIBUTION}')


# ============================================================
# LOCAL FUNCTION 2 - ESTIMATOR CURRENT FIELD
# ============================================================

_FIELD_CACHE = {'X': None, 'Y': None, 'parts': None}


def nonlinear_current_field(Xpos, Ypos, t, Lx, Ly):
    """Estimator current field (same formula as nonlinear_current_field_reference).

    Speed-up only: on the belief grid, the parts that do not depend on time are
    computed once, and the x-only time term is computed on one grid row. The
    arithmetic and its order are unchanged, so the values are bit-identical.
    """
    if not (isinstance(Xpos, np.ndarray) and Xpos.ndim == 2 and Xpos.shape == Ypos.shape):
        return nonlinear_current_field_reference(Xpos, Ypos, t, Lx, Ly)
    c = _FIELD_CACHE
    if not (c['X'] is Xpos and c['Y'] is Ypos and c['parts'][0] == (Lx, Ly)):
        S = SPEED_SCALE
        vxStatic = 0.20 * S + 0.045 * S * np.sin(2 * np.pi * Ypos / Ly)
        branchRegion = np.exp(-((Xpos - 520 * GX) / (330 * GX)) ** 2)
        vyBranch = 0.14 * S * np.tanh((Ypos - 500 * GY) / (100 * GY)) * branchRegion
        vyLast = 0.020 * S * np.sin(2 * np.pi * Ypos / (500 * GY))
        xPhase = 2 * np.pi * Xpos / Lx
        rowsEqual = bool((xPhase == xPhase[:1, :]).all())
        c['X'], c['Y'] = Xpos, Ypos
        c['parts'] = ((Lx, Ly), vxStatic, vyBranch, vyLast, xPhase, rowsEqual)
    _, vxStatic, vyBranch, vyLast, xPhase, rowsEqual = c['parts']
    S = SPEED_SCALE
    Vx = vxStatic + 0.025 * S * np.sin(2 * np.pi * t / (600 * TIME_SCALE))
    phase = xPhase[:1, :] if rowsEqual else xPhase
    Vy = (vyBranch + 0.045 * S * np.sin(phase + 2 * np.pi * t / (900 * TIME_SCALE))) + vyLast
    return Vx, Vy


def nonlinear_current_field_reference(Xpos, Ypos, t, Lx, Ly):
    # V6 field: positions x G, periods x TIME_SCALE, speeds x SPEED_SCALE
    S = SPEED_SCALE
    Vx = (0.20 * S + 0.045 * S * np.sin(2 * np.pi * Ypos / Ly)
          + 0.025 * S * np.sin(2 * np.pi * t / (600 * TIME_SCALE)))
    branchRegion = np.exp(-((Xpos - 520 * GX) / (330 * GX)) ** 2)
    Vy = (0.14 * S * np.tanh((Ypos - 500 * GY) / (100 * GY)) * branchRegion
          + 0.045 * S * np.sin(2 * np.pi * Xpos / Lx + 2 * np.pi * t / (900 * TIME_SCALE))
          + 0.020 * S * np.sin(2 * np.pi * Ypos / (500 * GY)))
    return Vx, Vy


# ============================================================
# LOCAL FUNCTION 3 - TRUTH-MODEL MISMATCH (truth layer only)
# ============================================================

def true_current_mismatch(Xpos, Ypos, t, Lx, Ly, biasX, biasY):
    S = SPEED_SCALE
    dVx = biasX + 0.008 * S * np.sin(2 * np.pi * Ypos / Ly + 2 * np.pi * t / (700 * TIME_SCALE))
    dVy = biasY + 0.010 * S * np.cos(2 * np.pi * Xpos / Lx - 2 * np.pi * t / (800 * TIME_SCALE))
    return dVx, dVy


# ============================================================
# LOCAL FUNCTION 4 - ONE ESTIMATOR BELIEF-PREDICTION STEP
# Conservative, positivity-preserving explicit transport with adaptive
# combined (advection + diffusion + boundary loss) CFL substeps.
# ============================================================

def predict_belief_one_step(P, X, Y, currentTime, dt, dx, dy, Dparallel, Dperp, Lx, Ly):
    if not (np.isfinite(dt) and dt >= 0):
        raise ValueError('dt must be finite and nonnegative.')
    if not (dx > 0 and dy > 0):
        raise ValueError('dx and dy must be positive.')
    if Dparallel < 0 or Dperp < 0:
        raise ValueError('Diffusivities must be nonnegative.')
    if (~np.isfinite(P)).any() or (P < 0).any():
        raise ValueError('SAR:InvalidBelief - prediction requires finite nonnegative probabilities.')

    Pnew = P
    nSubsteps = 0
    elapsed = 0.0
    safety = 0.90
    Dmax = max(Dparallel, Dperp)
    diffusionLimit = np.inf
    if Dmax > 0:
        diffusionLimit = safety / (2 * Dmax * (1 / dx ** 2 + 1 / dy ** 2))

    while elapsed < dt:
        Vx, Vy = nonlinear_current_field(X, Y, currentTime + elapsed, Lx, Ly)
        _, advectionRate, advectionTerm = conservative_upwind_advection(Pnew, Vx, Vy, 0, dx, dy)
        diffusionTerm, diffusionRate = anisotropic_diffusion_term(
            Pnew, Vx, Vy, Dparallel, Dperp, dx, dy)
        maxRate = (advectionRate + diffusionRate).max()
        stepLimit = diffusionLimit
        if maxRate > 0:
            stepLimit = min(stepLimit, safety / maxRate)
        remaining = dt - elapsed
        subDt = min(remaining, stepLimit)
        if (not np.isfinite(subDt)) or subDt <= 0 or elapsed + subDt == elapsed:
            raise RuntimeError('SAR:InvalidSubstep - transport substep cannot advance time.')
        oldMass = Pnew.sum()
        Pnext = Pnew + subDt * (advectionTerm + diffusionTerm)
        tolerance = 128 * np.spacing(max(1.0, Pnew.max()))
        if (~np.isfinite(Pnext)).any() or (Pnext < -tolerance).any():
            raise RuntimeError('SAR:TransportInstability - transport violated positivity or finiteness.')
        Pnext = np.maximum(Pnext, 0)   # only roundoff may be clipped
        if Pnext.sum() > oldMass + 1e-12 * max(1.0, oldMass):
            raise RuntimeError('SAR:MassCreation - transport created probability mass.')
        Pnew = Pnext
        nSubsteps += 1
        if subDt == remaining:
            elapsed = dt
        else:
            elapsed = elapsed + subDt
    # No normalization. Zero in-domain mass is a valid absorbing state.
    return Pnew, nSubsteps


# ============================================================
# LOCAL FUNCTION 5 - RUN ONE COMPLETE SEARCH SCENARIO
# ============================================================

def run_search_scenario(Pstart, updateLabel, cfg, truth, sensorRandom):

    scenarioTimer = time.perf_counter()
    P = Pstart
    X, Y, x, y, dt = cfg.X, cfg.Y, cfg.x, cfg.y, cfg.dt

    uav = create_agent('UAV', cfg.uavInitialPosition, cfg.uavSpeed, cfg.uavPDmax,
                       cfg.uavSensorSigma, cfg.uavSensorRadius, cfg.uavSensingDuration,
                       cfg.uavEndurance, cfg.uavTransitDetectionEnabled,
                       cfg.uavReferenceExposure, cfg.uavTransitEfficiency,
                       cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel)
    usv = create_agent('USV', cfg.usvInitialPosition, cfg.usvSpeed, cfg.usvPDmax,
                       cfg.usvSensorSigma, cfg.usvSensorRadius, cfg.usvSensingDuration,
                       cfg.usvEndurance, cfg.usvTransitDetectionEnabled,
                       cfg.usvReferenceExposure, cfg.usvTransitEfficiency,
                       cfg.detectionMode, [cfg.dx, cfg.dy], cfg.sensorModel)

    coverage = np.zeros_like(P)

    nSnap = len(cfg.searchSnapshotTimes)
    beliefHistory = [None] * nSnap
    entropyHistory = np.full(nSnap, np.nan)
    snapshotActive = np.zeros(nSnap, dtype=bool)
    beliefHistory[0] = P
    entropyHistory[0] = belief_entropy(P)
    snapshotActive[0] = True
    snapIdx = 1

    entropyTimeFull = [0.0]
    entropyFull = [belief_entropy(P)]
    inDomainMassFull = [P.sum()]

    ev = {k: [] for k in ['times', 'agents', 'targets', 'x', 'y', 'types',
                          'outcome', 'pd', 'dist', 'draw', 'removed']}

    def log_event(t, agentName, targetNumber, ex, ey, typ, outcome, pd_, dist, draw, removed):
        ev['times'].append(float(t))
        ev['agents'].append(agentName)
        ev['targets'].append(int(targetNumber))
        ev['x'].append(float(ex))
        ev['y'].append(float(ey))
        ev['types'].append(typ)
        ev['outcome'].append(outcome)
        ev['pd'].append(float(pd_))
        ev['dist'].append(float(dist))
        ev['draw'].append(float(draw))
        ev['removed'].append(float(removed))

    found = False
    foundBy = ''
    foundMode = ''
    foundSearchTime = np.nan
    foundAbsoluteTime = np.nan
    foundTruthX = np.nan
    foundTruthY = np.nan
    foundAgentX = np.nan
    foundAgentY = np.nan
    missed = 0

    videoFrames = []
    ti0 = cfg.deploymentSteps
    if cfg.makeVideo:
        append_video_frame(videoFrames, 0, P, uav, usv, truth.x[ti0], truth.y[ti0], 1, 1,
                           'Search starts: belief at UAV/USV arrival')

    # Initial target assignment
    uav = plan_agent_target(uav, P, coverage, X, Y, cfg, [], cfg.deploymentDelay, 0, 'INITIAL PLAN')
    reserved = [[uav.targetX, uav.targetY]] if not np.isnan(uav.targetX) else []
    usv = plan_agent_target(usv, P, coverage, X, Y, cfg, reserved, cfg.deploymentDelay, 0, 'INITIAL PLAN')

    if cfg.makeVideo:
        append_video_frame(videoFrames, 0, P, uav, usv, truth.x[ti0], truth.y[ti0], 1, 1,
                           f'Decision: UAV -> U{uav.currentTargetNumber}, '
                           f'USV -> S{usv.currentTargetNumber}')

    periodicStride = max(1, mround(cfg.videoPeriodicFrameSeconds / dt))
    finalSearchStep = cfg.searchSteps

    for k in range(1, cfg.searchSteps + 1):

        previousSearchTime = (k - 1) * dt
        currentSearchTime = k * dt
        absolutePreviousTime = cfg.deploymentDelay + previousSearchTime
        absoluteCurrentTime = cfg.deploymentDelay + currentSearchTime

        truthPrevX = truth.x[cfg.deploymentSteps + k - 1]
        truthPrevY = truth.y[cfg.deploymentSteps + k - 1]
        truthX = truth.x[cfg.deploymentSteps + k]
        truthY = truth.y[cfg.deploymentSteps + k]

        # ---- belief prediction continues during search ----
        P, _ = predict_belief_one_step(P, X, Y, absolutePreviousTime, dt, cfg.dx, cfg.dy,
                                       cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly)

        # ---- store previous states ----
        uavPrevX, uavPrevY, uavPrevState = uav.x, uav.y, uav.state
        usvPrevX, usvPrevY, usvPrevState = usv.x, usv.y, usv.state

        # ---- move agents ----
        uavArrivedNow, uavSenseNow = advance_agent(uav, dt)
        usvArrivedNow, usvSenseNow = advance_agent(usv, dt)

        if uavPrevState == 'sensing' and uav.lastStepExposureDuration > 0:
            uav.dwellCheckCount += 1
        if usvPrevState == 'sensing' and usv.lastStepExposureDuration > 0:
            usv.dwellCheckCount += 1

        # ---- continuous / opportunistic positive detection ----
        if cfg.detectionMode.lower() == 'exposure_hazard':
            uavCheck = evaluate_exposure_detection(
                uavPrevX, uavPrevY, uav.x, uav.y, truthPrevX, truthPrevY, truthX, truthY,
                uav, uavPrevState, sensorRandom['UAV'][k - 1], cfg.sensorModel,
                previousSearchTime, dt, cfg.detectionIntegrationSubsteps)
            usvCheck = evaluate_exposure_detection(
                usvPrevX, usvPrevY, usv.x, usv.y, truthPrevX, truthPrevY, truthX, truthY,
                usv, usvPrevState, sensorRandom['USV'][k - 1], cfg.sensorModel,
                previousSearchTime, dt, cfg.detectionIntegrationSubsteps)
        else:
            raise ValueError(f'Unknown detection mode: {cfg.detectionMode}')

        for ag, ck in ((uav, uavCheck), (usv, usvCheck)):
            if ck.performed:
                ag.detectionCheckCount += 1
                if ck.PD > 0 and not ck.detected:
                    missed += 1

        # ---- if both detect in same dt, choose the earlier event ----
        if uavCheck.detected or usvCheck.detected:
            if uavCheck.detected and usvCheck.detected:
                useUAV = uavCheck.searchTime <= usvCheck.searchTime
            else:
                useUAV = uavCheck.detected
            if useUAV:
                chosen, foundBy = uavCheck, 'UAV'
            else:
                chosen, foundBy = usvCheck, 'USV'

            found = True
            foundMode = chosen.mode
            foundSearchTime = chosen.searchTime
            foundAbsoluteTime = cfg.deploymentDelay + foundSearchTime
            foundTruthX, foundTruthY = chosen.truthX, chosen.truthY
            foundAgentX, foundAgentY = chosen.agentX, chosen.agentY

            log_event(foundSearchTime, foundBy, chosen.targetNumber, foundAgentX, foundAgentY,
                      chosen.mode, 'FOUND', chosen.PD, chosen.distance, chosen.randomDraw, 0)

            if foundBy == 'UAV':
                uav.x, uav.y = foundAgentX, foundAgentY
            else:
                usv.x, usv.y = foundAgentX, foundAgentY

            uav.pathX.append(uav.x)
            uav.pathY.append(uav.y)
            usv.pathX.append(usv.x)
            usv.pathY.append(usv.y)

            entropyTimeFull.append(foundSearchTime)
            entropyFull.append(belief_entropy(P))
            inDomainMassFull.append(P.sum())

            if cfg.makeVideo:
                append_video_frame(videoFrames, foundSearchTime, P, uav, usv,
                                   foundTruthX, foundTruthY, len(uav.pathX), len(usv.pathX),
                                   f'{foundBy} FOUND during {foundMode} | d={chosen.distance:.1f} m | '
                                   f'P_D={chosen.PD:.3f} | draw={chosen.randomDraw:.3f}')
            finalSearchStep = k
            break

        # ---- transit NOT-FOUND likelihoods (both agents) ----
        # Check the PREVIOUS state: an arrival step is still transit.
        for ag, ck, pX, pY, pState in ((uav, uavCheck, uavPrevX, uavPrevY, uavPrevState),
                                       (usv, usvCheck, usvPrevX, usvPrevY, usvPrevState)):
            if (cfg.detectionMode.lower() == 'exposure_hazard'
                    and pState == 'moving' and ck.performed):
                P, transitPD, removedMass = apply_transit_negative_update(
                    P, X, Y, pX, pY, ag, pState, cfg, dt)
                coverage = update_coverage(coverage, transitPD)
                ag.transitNegativeUpdateCount += 1
                log_event(currentSearchTime, ag.name, ag.currentTargetNumber, ag.x, ag.y,
                          'TRANSIT UPDATE', 'NOT FOUND', ck.PD, ck.distance,
                          ck.randomDraw, removedMass)

        # ---- video: arrival ----
        if cfg.makeVideo and uavArrivedNow:
            append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                               len(uav.pathX), len(usv.pathX),
                               f'UAV arrived at U{uav.currentTargetNumber}; scheduled dwell begins')
        if cfg.makeVideo and usvArrivedNow:
            append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                               len(uav.pathX), len(usv.pathX),
                               f'USV arrived at S{usv.currentTargetNumber}; scheduled dwell begins')

        # ---- scheduled NOT-FOUND updates at the end of a dwell (UAV first, then USV) ----
        # (positive detection during the dwell was already checked above)
        for ag, senseNow in ((uav, uavSenseNow), (usv, usvSenseNow)):
            if not senseNow:
                continue
            letter = 'U' if ag.name == 'UAV' else 'S'

            if cfg.makeVideo:
                append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                                   len(uav.pathX), len(usv.pathX),
                                   f'{ag.name} {letter}{ag.currentTargetNumber}: '
                                   'before scheduled observation/update')

            (P, PDmapEffective, removedMass,
             PDtruthEffective, truthDistance) = apply_scheduled_negative_update(
                P, X, Y, ag, truthX, truthY, cfg)
            ag.searchCount += 1

            coverage = update_coverage(coverage, PDmapEffective)

            log_event(currentSearchTime, ag.name, ag.currentTargetNumber, ag.x, ag.y,
                      'SCHEDULED UPDATE', 'NOT FOUND', PDtruthEffective, truthDistance,
                      np.nan,
                      removedMass)

            if cfg.makeVideo:
                append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                                   len(uav.pathX), len(usv.pathX),
                                   f'{ag.name} {letter}{ag.currentTargetNumber}: NOT FOUND update')

            ag.dwellCheckCount = 0
            ag.dwellExposureSeconds = 0.0

        # ---- mid-course dynamic replanning ----
        if cfg.midcourseReplanEnabled:
            reserved = []
            if not np.isnan(usv.targetX) and usv.state != 'idle':
                reserved = [[usv.targetX, usv.targetY]]
            uavReplanned = maybe_midcourse_replan(uav, P, coverage, X, Y, cfg, reserved,
                                                  absoluteCurrentTime, currentSearchTime)
            reserved = []
            if not np.isnan(uav.targetX) and uav.state != 'idle':
                reserved = [[uav.targetX, uav.targetY]]
            usvReplanned = maybe_midcourse_replan(usv, P, coverage, X, Y, cfg, reserved,
                                                  absoluteCurrentTime, currentSearchTime)
            if cfg.makeVideo and uavReplanned:
                append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                                   len(uav.pathX), len(usv.pathX),
                                   f'MID-COURSE REPLAN: UAV -> U{uav.currentTargetNumber}')
            if cfg.makeVideo and usvReplanned:
                append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                                   len(uav.pathX), len(usv.pathX),
                                   f'MID-COURSE REPLAN: USV -> S{usv.currentTargetNumber}')

        # ---- store paths ----
        uav.pathX.append(uav.x)
        uav.pathY.append(uav.y)
        usv.pathX.append(usv.x)
        usv.pathY.append(usv.y)

        # ---- replan UAV ----
        if uav.state == 'idle' and uav.active:
            prevCount = len(uav.targetXHistory)
            reserved = []
            if not np.isnan(usv.targetX) and usv.state != 'idle':
                reserved = [[usv.targetX, usv.targetY]]
            uav = plan_agent_target(uav, P, coverage, X, Y, cfg, reserved,
                                    absoluteCurrentTime, currentSearchTime, 'AFTER SEARCH UPDATE')
            if cfg.makeVideo and len(uav.targetXHistory) > prevCount:
                append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                                   len(uav.pathX), len(usv.pathX),
                                   f'Decision: UAV selects U{uav.currentTargetNumber}')

        # ---- replan USV ----
        if usv.state == 'idle' and usv.active:
            prevCount = len(usv.targetXHistory)
            reserved = []
            if not np.isnan(uav.targetX) and uav.state != 'idle':
                reserved = [[uav.targetX, uav.targetY]]
            usv = plan_agent_target(usv, P, coverage, X, Y, cfg, reserved,
                                    absoluteCurrentTime, currentSearchTime, 'AFTER SEARCH UPDATE')
            if cfg.makeVideo and len(usv.targetXHistory) > prevCount:
                append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                                   len(uav.pathX), len(usv.pathX),
                                   f'Decision: USV selects S{usv.currentTargetNumber}')

        # ---- full-resolution entropy ----
        entropyTimeFull.append(currentSearchTime)
        entropyFull.append(belief_entropy(P))
        inDomainMassFull.append(P.sum())

        # ---- periodic video frame ----
        if cfg.makeVideo and k % periodicStride == 0:
            append_video_frame(videoFrames, currentSearchTime, P, uav, usv, truthX, truthY,
                               len(uav.pathX), len(usv.pathX), 'Continuous search')

        # ---- save snapshot ----
        if snapIdx < nSnap:
            if abs(currentSearchTime - cfg.searchSnapshotTimes[snapIdx]) < dt / 2:
                beliefHistory[snapIdx] = P
                entropyHistory[snapIdx] = belief_entropy(P)
                snapshotActive[snapIdx] = True
                snapIdx += 1

        # ---- stop if both agents inactive ----
        if not uav.active and not usv.active:
            finalSearchStep = k
            break

    # Fill map cells after early FOUND/stop only for the heatmap figure.
    for s in range(snapIdx, nSnap):
        beliefHistory[s] = P
        entropyHistory[s] = np.nan
        snapshotActive[s] = False

    finalTruthIndex = min(cfg.deploymentSteps + finalSearchStep, len(truth.x) - 1)
    if found:
        finalTruthX, finalTruthY = foundTruthX, foundTruthY
    else:
        finalTruthX, finalTruthY = truth.x[finalTruthIndex], truth.y[finalTruthIndex]

    Pfinal = P
    finalPeakX, finalPeakY, finalPeakValue = find_true_local_peaks(Pfinal, x, y, 4, PEAK_MIN_DISTANCE, 0.30)

    result = SimpleNamespace()
    result.mode = 'bayes'
    result.label = updateLabel
    result.found = found
    result.foundBy = foundBy
    result.foundMode = foundMode
    result.foundSearchTime = foundSearchTime
    result.foundAbsoluteTime = foundAbsoluteTime
    result.foundAgentX = foundAgentX
    result.foundAgentY = foundAgentY
    result.missedDetectionOpportunities = missed
    result.Pfinal = Pfinal
    result.beliefHistory = beliefHistory
    result.entropyHistory = entropyHistory
    result.snapshotActive = snapshotActive
    result.entropyTimeFull = entropyTimeFull
    result.entropyFull = entropyFull
    result.inDomainMassFull = np.array(inDomainMassFull)
    result.outsideMassFull = np.maximum(0, 1 - result.inDomainMassFull)
    result.inDomainMassHistory = np.array([b.sum() for b in beliefHistory])
    result.outsideMassHistory = np.maximum(0, 1 - result.inDomainMassHistory)
    result.finalInDomainMass = Pfinal.sum()
    result.finalOutsideMass = outside_probability(Pfinal)
    result.coverage = coverage
    result.uav = uav
    result.usv = usv
    result.uavDistance = path_length(uav.pathX, uav.pathY)
    result.usvDistance = path_length(usv.pathX, usv.pathY)
    result.eventTimes = ev['times']
    result.eventAgents = ev['agents']
    result.eventTargetNumbers = ev['targets']
    result.eventX = ev['x']
    result.eventY = ev['y']
    result.eventTypes = ev['types']
    result.eventOutcome = ev['outcome']
    result.eventPDtruth = ev['pd']
    result.eventTruthDistance = ev['dist']
    result.eventRandomDraw = ev['draw']
    result.eventRemovedMass = ev['removed']
    result.finalPeakX = finalPeakX
    result.finalPeakY = finalPeakY
    result.finalPeakValue = finalPeakValue
    result.finalEntropy = belief_entropy(Pfinal)
    result.finalTruthIndex = finalTruthIndex
    result.finalTruthX = finalTruthX
    result.finalTruthY = finalTruthY
    result.finalSearchStep = finalSearchStep
    result.videoFrames = videoFrames
    result.runtime = time.perf_counter() - scenarioTimer

    if not getattr(cfg, 'quiet', False):
        print()
        print(f'Method = {updateLabel}')
        if found:
            print(f'FOUND by {foundBy} during {foundMode} at search t = {foundSearchTime / 60:.3f} min')
        else:
            print('NOT FOUND within search horizon.')
        print(f'UAV scheduled searches = {uav.searchCount}')
        print(f'USV scheduled searches = {usv.searchCount}')
        print(f'UAV continuous detection checks = {uav.detectionCheckCount}')
        print(f'USV continuous detection checks = {usv.detectionCheckCount}')
        print(f'Missed positive-detection opportunities = {missed}')
        print(f'UAV distance = {result.uavDistance:.1f} m')
        print(f'USV distance = {result.usvDistance:.1f} m')
        print(f'Final in-domain mass = {result.finalInDomainMass:.6f} | '
              f'Outside = {result.finalOutsideMass:.6f}')
        print(f'Runtime = {result.runtime:.6f} s')

    return result


# ============================================================
# LOCAL FUNCTION 6 - CREATE AGENT
# ============================================================

def create_agent(name, initialPosition, speed, PDmax, sensorSigma, sensorRadius,
                 sensingDuration, batterySeconds, transitDetectionEnabled,
                 referenceExposure, transitEfficiency, detectionMode,
                 gridResolution, sensorModel):
    a = SimpleNamespace()
    a.name = name
    a.x = float(initialPosition[0])
    a.y = float(initialPosition[1])
    a.speed = speed
    a.PDmax = PDmax                       # centre PD over referenceExposure
    a.referenceExposure = referenceExposure
    a.sensorSigma = sensorSigma
    a.sensorRadius = sensorRadius
    a.sensingDuration = sensingDuration
    a.batteryRemaining = float(batterySeconds)
    a.transitDetectionEnabled = transitDetectionEnabled
    a.transitEfficiency = transitEfficiency
    a.detectionCheckCount = 0
    a.dwellCheckCount = 0
    a.dwellExposureSeconds = 0.0
    a.lastStepExposureDuration = 0.0
    a.lastStepMotionDuration = 0.0
    a.transitNegativeUpdateCount = 0
    a.active = True
    a.state = 'idle'
    a.targetX = np.nan
    a.targetY = np.nan
    a.currentTargetNumber = 0
    a.dwellRemaining = 0.0
    a.searchCount = 0
    a.pathX = [a.x]
    a.pathY = [a.y]
    a.targetXHistory = []
    a.targetYHistory = []
    a.targetDecisionSearchTime = []
    a.targetDecisionAbsoluteTime = []
    # Planner-diagnostic history
    a.decisionBeliefHistory = []
    a.decisionForecastHistory = []
    a.decisionUtilityHistory = []
    a.decisionExpectedDetectionHistory = []
    a.decisionForecastHorizon = []
    a.decisionTimeRegularization = []
    a.decisionBestUtility = []
    a.decisionReason = []
    a.decisionAgentX = []
    a.decisionAgentY = []
    a.decisionCurrentMaxX = []
    a.decisionCurrentMaxY = []
    a.decisionCurrentMaxValue = []
    a.decisionForecastMaxX = []
    a.decisionForecastMaxY = []
    a.decisionForecastMaxValue = []
    a.decisionSelectedCurrentBelief = []
    a.decisionSelectedForecastBelief = []
    a.decisionSelectedExpectedDetection = []
    a.decisionSelectedExpectedDetectionExact = []
    a.decisionSelectedCoverage = []
    a.decisionSelectedCoverageFactor = []
    a.decisionSelectedCooperationPenalty = []
    a.decisionSelectedBaseUtility = []
    a.decisionSelectedFinalUtility = []
    a.decisionSelectedDistance = []
    a.decisionSelectedTravelTime = []
    a.decisionReservedTargetsHistory = []
    a.lastReplanSearchTime = -np.inf
    a.sensorKernel = build_sensor_kernel(PDmax, referenceExposure, sensorSigma, sensorRadius,
                                         sensingDuration, detectionMode, gridResolution,
                                         sensorModel)
    return a


# ============================================================
# LOCAL FUNCTION 7 - SENSOR KERNEL FOR EXPECTED DETECTION
# ============================================================

def build_sensor_kernel(PDmax, referenceExposure, sensorSigma, sensorRadius,
                        sensingDuration, detectionMode, gridResolution, sensorModel):
    gr = np.atleast_1d(np.asarray(gridResolution, dtype=float))
    if gr.size == 1:
        gr = np.array([gr[0], gr[0]])
    dxK, dyK = gr[0], gr[1]
    radiusX = int(math.ceil(sensorRadius / dxK))
    radiusY = int(math.ceil(sensorRadius / dyK))
    xx, yy = np.meshgrid(np.arange(-radiusX, radiusX + 1) * dxK,
                         np.arange(-radiusY, radiusY + 1) * dyK)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    w = sensor_spatial_weight(rr, sensorSigma, sensorRadius, sensorModel)
    lambda0 = sensor_hazard_rate(SimpleNamespace(PDmax=PDmax,
                                                 referenceExposure=referenceExposure))
    K = -np.expm1(-(lambda0 * w * sensingDuration))
    K = np.where(rr > sensorRadius, 0.0, K)
    return K


# ============================================================
# LOCAL FUNCTION 8 - TRAVEL-TIME-AWARE COOPERATIVE PLANNER
# Truth is NEVER used here.
# ============================================================

def plan_agent_target(agent, P, coverage, X, Y, cfg, reservedTargets,
                      absoluteCurrentTime, currentSearchTime, decisionReason):
    if not agent.active:
        return agent
    diag = compute_planner_diagnostics(agent, P, coverage, X, Y, cfg, reservedTargets,
                                       absoluteCurrentTime)
    if not diag.hasFeasibleTarget:
        agent.state = 'idle'
        agent.targetX = np.nan
        agent.targetY = np.nan
        return agent
    return accept_planner_target(agent, P, diag, absoluteCurrentTime,
                                 currentSearchTime, decisionReason)


# ============================================================
# LOCAL FUNCTION 8A - COMPUTE PLANNER MAPS
# ============================================================

def compute_planner_diagnostics(agent, P, coverage, X, Y, cfg, reservedTargets,
                                absoluteCurrentTime):
    diag = SimpleNamespace(hasFeasibleTarget=False)
    if not (np.isfinite(cfg.plannerTimeRegularization) and cfg.plannerTimeRegularization >= 0):
        raise ValueError('plannerTimeRegularization must be finite and nonnegative.')

    distanceMap = np.sqrt((X - agent.x) ** 2 + (Y - agent.y) ** 2)
    travelTime = distanceMap / agent.speed
    observationDelay = travelTime + agent.sensingDuration

    validRegion = ((X >= agent.sensorRadius) & (X <= cfg.Lx - agent.sensorRadius)
                   & (Y >= agent.sensorRadius) & (Y <= cfg.Ly - agent.sensorRadius))
    feasible = observationDelay <= agent.batteryRemaining
    candidateMask = validRegion & feasible
    if not candidateMask.any():
        return diag

    K = np.atleast_2d(np.asarray(agent.sensorKernel, dtype=float))

    # ---- expected detection map ----
    if cfg.useForecastPlanner:
        forecastStep = max(cfg.plannerForecastStep, cfg.dt)
        maxDelay = observationDelay[candidateMask].max()
        maxForecast = math.ceil(maxDelay / forecastStep) * forecastStep
        nH = int(round(maxForecast / forecastStep))
        forecastHorizons = np.arange(nH + 1) * forecastStep
        forecastedExpectedDetection = np.zeros_like(P)
        states = forecast_states(P, X, Y, cfg, absoluteCurrentTime, forecastHorizons[-1])
        nHor = len(forecastHorizons)
        for h in range(nHor):
            Pforecast = states[int(round(forecastHorizons[h] / cfg.dt))]
            edH = convolve2d(Pforecast, K, mode='same')
            lower = -np.inf if h == 0 else 0.5 * (forecastHorizons[h - 1] + forecastHorizons[h])
            upper = np.inf if h == nHor - 1 else 0.5 * (forecastHorizons[h] + forecastHorizons[h + 1])
            mask = (observationDelay >= lower) & (observationDelay < upper)
            forecastedExpectedDetection[mask] = edH[mask]
    else:
        forecastedExpectedDetection = convolve2d(P, K, mode='same')

    # ---- utility = expected detection / (delay + regularization) ----
    Utility = forecastedExpectedDetection / (observationDelay + cfg.plannerTimeRegularization)
    baseUtility = Utility.copy()

    coverageFactor = (cfg.revisitFloor + (1 - cfg.revisitFloor)
                      * (1 - coverage) ** cfg.coveragePenaltyPower)
    Utility = Utility * coverageFactor
    Utility[~candidateMask] = 0

    # ---- cooperative target separation ----
    cooperationPenalty = np.ones_like(P)
    for (rx, ry) in (reservedTargets or []):
        dReserved = np.sqrt((X - rx) ** 2 + (Y - ry) ** 2)
        penalty = 1 - cfg.overlapPenaltyStrength * np.exp(
            -0.5 * (dReserved ** 2 / cfg.overlapPenaltySigma ** 2))
        cooperationPenalty = cooperationPenalty * penalty
        Utility = Utility * penalty

    bestUtility, idx = matlab_max(Utility)
    if bestUtility <= 0:
        return diag

    chosenDelay = observationDelay[idx]
    if cfg.useForecastPlanner:
        chosenForecastBelief = forecast_belief_to_horizon(P, X, Y, cfg,
                                                          absoluteCurrentTime, chosenDelay)
    else:
        chosenForecastBelief = P
    chosenExpectedDetectionMap = convolve2d(chosenForecastBelief, K, mode='same')

    currentMaxValue, cIdx = matlab_max(P)
    forecastMaxValue, fIdx = matlab_max(chosenForecastBelief)

    diag.hasFeasibleTarget = True
    diag.bestIndex = idx
    diag.bestX = float(X[idx])
    diag.bestY = float(Y[idx])
    diag.bestUtility = bestUtility
    diag.observationDelay = float(chosenDelay)
    diag.timeRegularization = cfg.plannerTimeRegularization
    diag.Utility = Utility
    diag.forecastBelief = chosenForecastBelief
    diag.expectedDetectionMap = chosenExpectedDetectionMap
    diag.currentBelief = P
    diag.currentMaxX = float(X[cIdx])
    diag.currentMaxY = float(Y[cIdx])
    diag.currentMaxValue = currentMaxValue
    diag.forecastMaxX = float(X[fIdx])
    diag.forecastMaxY = float(Y[fIdx])
    diag.forecastMaxValue = forecastMaxValue
    diag.selectedCurrentBelief = float(P[idx])
    diag.selectedForecastBelief = float(chosenForecastBelief[idx])
    diag.selectedExpectedDetection = float(forecastedExpectedDetection[idx])
    diag.selectedExpectedDetectionExact = float(chosenExpectedDetectionMap[idx])
    diag.selectedCoverage = float(coverage[idx])
    diag.selectedCoverageFactor = float(coverageFactor[idx])
    diag.selectedCooperationPenalty = float(cooperationPenalty[idx])
    diag.selectedBaseUtility = float(baseUtility[idx])
    diag.selectedFinalUtility = float(Utility[idx])
    diag.selectedDistance = float(distanceMap[idx])
    diag.selectedTravelTime = float(travelTime[idx])
    diag.reservedTargets = [list(r) for r in (reservedTargets or [])]
    return diag


# ============================================================
# LOCAL FUNCTION 8B - FORECAST BELIEF TO ONE SPECIFIC HORIZON
# ============================================================

_FORECAST_CACHE = {'key': None, 'states': None}


def forecast_states(P, X, Y, cfg, absoluteCurrentTime, horizonSeconds):
    """Belief forecast at 0, dt, 2 dt, ... up to horizonSeconds (multiples of dt).

    The UAV and the USV plan from the same belief at the same time, and the
    mid-course replanning repeats the same forecast; the result is therefore
    cached. The arithmetic is the same step-by-step prediction as before.
    """
    digest = hashlib.blake2b(np.ascontiguousarray(P).tobytes(), digest_size=16).hexdigest()
    key = (absoluteCurrentTime, cfg.dt, cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp,
           cfg.Lx, cfg.Ly, P.shape, digest)
    if _FORECAST_CACHE['key'] != key:
        _FORECAST_CACHE['key'] = key
        _FORECAST_CACHE['states'] = [P]
    states = _FORECAST_CACHE['states']
    n = int(round(horizonSeconds / cfg.dt))
    while len(states) - 1 < n:
        k = len(states) - 1
        Pn, _ = predict_belief_one_step(states[-1], X, Y, absoluteCurrentTime + k * cfg.dt, cfg.dt,
                                        cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly)
        states.append(Pn)
    return states


def forecast_belief_to_horizon(P, X, Y, cfg, absoluteCurrentTime, horizonSeconds):
    # whole dt steps come from the shared forecast; the last part-step is computed here
    nFull = int(np.floor(horizonSeconds / cfg.dt + 1e-12))
    states = forecast_states(P, X, Y, cfg, absoluteCurrentTime, nFull * cfg.dt)
    Pf = states[nFull]
    rest = horizonSeconds - nFull * cfg.dt
    if rest > 1e-12:
        Pf, _ = predict_belief_one_step(Pf, X, Y, absoluteCurrentTime + nFull * cfg.dt, rest,
                                        cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp, cfg.Lx, cfg.Ly)
    return Pf


def forecast_belief_to_horizon_reference(P, X, Y, cfg, absoluteCurrentTime, horizonSeconds):
    Pf = P
    simulatedTime = 0.0
    while simulatedTime < horizonSeconds:
        localDt = min(cfg.dt, horizonSeconds - simulatedTime)
        Pf, _ = predict_belief_one_step(Pf, X, Y, absoluteCurrentTime + simulatedTime, localDt,
                                        cfg.dx, cfg.dy, cfg.D_parallel, cfg.D_perp,
                                        cfg.Lx, cfg.Ly)
        if localDt == horizonSeconds - simulatedTime:
            simulatedTime = horizonSeconds
        else:
            simulatedTime = simulatedTime + localDt
    return Pf


# ============================================================
# LOCAL FUNCTION 8C - ACCEPT AND RECORD A PLANNER TARGET
# ============================================================

def accept_planner_target(agent, P, diag, absoluteCurrentTime, currentSearchTime, decisionReason):
    agent.targetX = diag.bestX
    agent.targetY = diag.bestY
    agent.state = 'moving'
    if math.hypot(agent.targetX - agent.x, agent.targetY - agent.y) <= 1e-12:
        agent.state = 'sensing'
        agent.dwellRemaining = agent.sensingDuration
        agent.dwellExposureSeconds = 0.0
        agent.dwellCheckCount = 0

    agent.targetXHistory.append(agent.targetX)
    agent.targetYHistory.append(agent.targetY)
    agent.targetDecisionSearchTime.append(currentSearchTime)
    agent.targetDecisionAbsoluteTime.append(absoluteCurrentTime)
    agent.currentTargetNumber = len(agent.targetXHistory)

    agent.decisionBeliefHistory.append(P)
    agent.decisionForecastHistory.append(diag.forecastBelief)
    agent.decisionUtilityHistory.append(diag.Utility)
    agent.decisionExpectedDetectionHistory.append(diag.expectedDetectionMap)
    agent.decisionForecastHorizon.append(diag.observationDelay)
    agent.decisionTimeRegularization.append(diag.timeRegularization)
    agent.decisionBestUtility.append(diag.bestUtility)
    agent.decisionReason.append(decisionReason)
    agent.decisionAgentX.append(agent.x)
    agent.decisionAgentY.append(agent.y)

    agent.decisionCurrentMaxX.append(diag.currentMaxX)
    agent.decisionCurrentMaxY.append(diag.currentMaxY)
    agent.decisionCurrentMaxValue.append(diag.currentMaxValue)
    agent.decisionForecastMaxX.append(diag.forecastMaxX)
    agent.decisionForecastMaxY.append(diag.forecastMaxY)
    agent.decisionForecastMaxValue.append(diag.forecastMaxValue)
    agent.decisionSelectedCurrentBelief.append(diag.selectedCurrentBelief)
    agent.decisionSelectedForecastBelief.append(diag.selectedForecastBelief)
    agent.decisionSelectedExpectedDetection.append(diag.selectedExpectedDetection)
    agent.decisionSelectedExpectedDetectionExact.append(diag.selectedExpectedDetectionExact)
    agent.decisionSelectedCoverage.append(diag.selectedCoverage)
    agent.decisionSelectedCoverageFactor.append(diag.selectedCoverageFactor)
    agent.decisionSelectedCooperationPenalty.append(diag.selectedCooperationPenalty)
    agent.decisionSelectedBaseUtility.append(diag.selectedBaseUtility)
    agent.decisionSelectedFinalUtility.append(diag.selectedFinalUtility)
    agent.decisionSelectedDistance.append(diag.selectedDistance)
    agent.decisionSelectedTravelTime.append(diag.selectedTravelTime)
    agent.decisionReservedTargetsHistory.append(diag.reservedTargets)

    agent.lastReplanSearchTime = currentSearchTime
    return agent


# ============================================================
# LOCAL FUNCTION 8D - MID-COURSE REPLANNING WITH HYSTERESIS
# (modifies agent in place, returns didReplan)
# ============================================================

def maybe_midcourse_replan(agent, P, coverage, X, Y, cfg, reservedTargets,
                           absoluteCurrentTime, currentSearchTime):
    if not agent.active or agent.state != 'moving':
        return False
    if currentSearchTime - agent.lastReplanSearchTime < cfg.midcourseReplanInterval:
        return False

    remainingDistance = math.hypot(agent.targetX - agent.x, agent.targetY - agent.y)
    if remainingDistance < cfg.midcourseReplanMinRemainingDistance:
        agent.lastReplanSearchTime = currentSearchTime
        return False

    diag = compute_planner_diagnostics(agent, P, coverage, X, Y, cfg, reservedTargets,
                                       absoluteCurrentTime)
    if not diag.hasFeasibleTarget:
        agent.lastReplanSearchTime = currentSearchTime
        return False

    currentCol = int(np.argmin(np.abs(cfg.x - agent.targetX)))
    currentRow = int(np.argmin(np.abs(cfg.y - agent.targetY)))
    currentUtility = diag.Utility[currentRow, currentCol]

    targetShift = math.hypot(diag.bestX - agent.targetX, diag.bestY - agent.targetY)

    if currentUtility <= 0:
        improvementEnough = diag.bestUtility > 0
    else:
        improvementEnough = diag.bestUtility > currentUtility * (
            1 + cfg.midcourseReplanImprovementThreshold)
    shiftEnough = targetShift >= cfg.midcourseReplanMinTargetShift

    if improvementEnough and shiftEnough:
        accept_planner_target(agent, P, diag, absoluteCurrentTime, currentSearchTime,
                              'MID-COURSE REPLAN')
        return True
    agent.lastReplanSearchTime = currentSearchTime
    return False


# ============================================================
# LOCAL FUNCTION 9 - ADVANCE AGENT (in place) -> (arrivedNow, senseNow)
# ============================================================

def advance_agent(agent, dt):
    arrivedNow = False
    senseNow = False
    agent.lastStepExposureDuration = 0.0
    agent.lastStepMotionDuration = 0.0
    if not agent.active:
        return arrivedNow, senseNow
    activeDt = min(dt, max(agent.batteryRemaining, 0.0))
    agent.batteryRemaining = max(0.0, agent.batteryRemaining - activeDt)

    if agent.state == 'moving' and activeDt > 0:
        deltaX = agent.targetX - agent.x
        deltaY = agent.targetY - agent.y
        distance = math.hypot(deltaX, deltaY)
        moveTime = min(activeDt, distance / agent.speed)
        agent.lastStepMotionDuration = moveTime
        agent.lastStepExposureDuration = activeDt
        if distance <= agent.speed * activeDt:
            agent.x = agent.targetX
            agent.y = agent.targetY
            agent.state = 'sensing'
            agent.dwellRemaining = agent.sensingDuration
            agent.dwellCheckCount = 0
            agent.dwellExposureSeconds = 0.0
            arrivedNow = True
            # Dedicated dwell starts next step; arrival step uses transit efficiency.
        else:
            agent.x = agent.x + agent.speed * moveTime * deltaX / distance
            agent.y = agent.y + agent.speed * moveTime * deltaY / distance
    elif agent.state == 'sensing' and activeDt > 0:
        exposure = min(activeDt, max(agent.dwellRemaining, 0.0))
        agent.lastStepExposureDuration = exposure
        agent.dwellExposureSeconds = agent.dwellExposureSeconds + exposure
        agent.dwellRemaining = max(0.0, agent.dwellRemaining - exposure)
        if agent.dwellRemaining <= 1e-12:
            senseNow = True
            agent.state = 'idle'
            agent.targetX = np.nan
            agent.targetY = np.nan

    if agent.batteryRemaining <= 0:
        # Flush any completed/partial dwell once before becoming inactive.
        if agent.state == 'sensing' and agent.dwellExposureSeconds > 0:
            senseNow = True
        agent.active = False
        agent.state = 'inactive'
        agent.targetX = np.nan
        agent.targetY = np.nan
    return arrivedNow, senseNow


# ============================================================
# LOCAL FUNCTION 10A - EXPOSURE-TIME / HAZARD-BASED POSITIVE DETECTION
#   P_detect(interval) = 1 - exp(-Integral(lambda(r(t)) dt))
# ============================================================

def evaluate_exposure_detection(agentPrevX, agentPrevY, agentCurrentX, agentCurrentY,
                                truthPrevX, truthPrevY, truthCurrentX, truthCurrentY,
                                agent, prevState, randomDraw, sensorModel,
                                previousSearchTime, dt, nSub):
    check = empty_detection_check(previousSearchTime + dt, agent)
    check.randomDraw = randomDraw
    check.truthX = truthCurrentX
    check.truthY = truthCurrentY
    check.agentX = agentCurrentX
    check.agentY = agentCurrentY

    ax, ay, tau, subDt, efficiency = sensor_exposure_quadrature(
        agentPrevX, agentPrevY, agentCurrentX, agentCurrentY, agent, prevState, dt, nSub)
    if tau.size == 0:
        return check

    check.performed = True
    check.mode = 'TRANSIT DETECTION' if prevState == 'moving' else 'DWELL DETECTION'

    tx = truthPrevX + tau * (truthCurrentX - truthPrevX)
    ty = truthPrevY + tau * (truthCurrentY - truthPrevY)
    distance = np.hypot(ax - tx, ay - ty)
    hazardRate = (sensor_hazard_rate(agent) * efficiency
                  * sensor_spatial_weight(distance, agent.sensorSigma,
                                          agent.sensorRadius, sensorModel))
    cumulativeHazard = np.cumsum(hazardRate) * subDt
    totalHazard = cumulativeHazard[-1]
    check.PD = float(-np.expm1(-totalHazard))

    if randomDraw < 0 or randomDraw > 1 or not np.isfinite(randomDraw):
        raise ValueError('SAR:RandomDraw - sensor draw must lie in [0,1].')
    with np.errstate(divide='ignore'):
        threshold = float(-np.log1p(-randomDraw))

    if threshold < totalHazard:
        check.detected = True
        j = int(np.argmax(cumulativeHazard > threshold))
        previousHazard = cumulativeHazard[j - 1] if j > 0 else 0.0
        # Invert the piecewise-constant integrated hazard within its bin.
        eventSeconds = j * subDt + (threshold - previousHazard) / hazardRate[j]
        tauEvent = min(max(eventSeconds / dt, 0.0), 1.0)
        check.searchTime = previousSearchTime + eventSeconds
        axE, ayE = agent_position_within_step(agentPrevX, agentPrevY, agentCurrentX,
                                              agentCurrentY, agent, eventSeconds)
        check.agentX, check.agentY = float(axE), float(ayE)
        check.truthX = truthPrevX + tauEvent * (truthCurrentX - truthPrevX)
        check.truthY = truthPrevY + tauEvent * (truthCurrentY - truthPrevY)
        check.distance = math.hypot(check.agentX - check.truthX, check.agentY - check.truthY)
    else:
        j = int(np.argmin(distance))
        check.distance = float(distance[j])
        check.agentX = float(ax[j])
        check.agentY = float(ay[j])
        check.truthX = float(tx[j])
        check.truthY = float(ty[j])
    return check


# ============================================================
# LOCAL FUNCTION 10A-2 - EMPTY DETECTION CHECK
# ============================================================

def empty_detection_check(currentSearchTime, agent):
    return SimpleNamespace(performed=False, detected=False, PD=0.0, distance=np.inf,
                           randomDraw=np.nan, searchTime=currentSearchTime,
                           agentX=agent.x, agentY=agent.y, truthX=np.nan, truthY=np.nan,
                           targetNumber=agent.currentTargetNumber, mode='')


# ============================================================
# LOCAL FUNCTION 10B - SCHEDULED NOT-FOUND UPDATE (exposure model)
# ============================================================

def apply_scheduled_negative_update(P, X, Y, agent, truthX, truthY, cfg):
    exposureSeconds = agent.dwellExposureSeconds
    distanceMap = np.sqrt((X - agent.x) ** 2 + (Y - agent.y) ** 2)
    lambda0 = sensor_hazard_rate(agent)
    w = sensor_spatial_weight(distanceMap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
    PDmapEffective = -np.expm1(-(lambda0 * w * exposureSeconds))
    PDmapEffective[distanceMap > agent.sensorRadius] = 0

    truthDistance = math.hypot(truthX - agent.x, truthY - agent.y)
    wt = float(sensor_spatial_weight(truthDistance, agent.sensorSigma,
                                     agent.sensorRadius, cfg.sensorModel))
    PDtruthEffective = 1 - math.exp(-lambda0 * wt * exposureSeconds)

    Pnew, removedMass = negative_belief_update(P, PDmapEffective)
    return Pnew, PDmapEffective, removedMass, PDtruthEffective, truthDistance


# ============================================================
# LOCAL FUNCTION 10C - SENSOR SPATIAL WEIGHT
# ============================================================

def sensor_spatial_weight(distance, sensorSigma, sensorRadius, sensorModel):
    d = np.asarray(distance, dtype=float)
    model = sensorModel.lower()
    if model == 'uniform':
        return (d <= sensorRadius).astype(float)
    elif model == 'gaussian':
        w = np.exp(-0.5 * d ** 2 / sensorSigma ** 2)
        return np.where(d > sensorRadius, 0.0, w)
    raise ValueError(f'Unknown sensor model: {sensorModel}')


# ============================================================
# LOCAL FUNCTION 11 - NEGATIVE BELIEF UPDATE (EXACT BAYES)
#   posterior ∝ prior * (1 - PD), normalized over the augmented state
#   [grid cells, outside]; the outside state has NOT-FOUND likelihood 1.
#   removedMass = sum(prior * PD) before conditioning.
# ============================================================

def negative_belief_update(P, PDmap):
    prior = P
    priorMass = prior.sum()
    outsideMass = outside_probability(prior)
    if (~np.isfinite(PDmap)).any() or (PDmap < 0).any() or (PDmap > 1).any():
        raise ValueError('SAR:InvalidPD - detection probabilities must lie in [0,1].')
    if priorMass == 0 or not (PDmap > 0).any():
        return P, 0.0
    Praw = prior * (1 - PDmap)
    removedMass = float((prior * PDmap).sum())
    Pnew = normalize_belief_with_outside(Praw, outsideMass)
    return Pnew, removedMass


# ============================================================
# LOCAL FUNCTION 12 - COVERAGE MEMORY
# ============================================================

def update_coverage(coverage, PDmap):
    return np.clip(1 - (1 - coverage) * (1 - PDmap), 0, 1)


# ============================================================
# LOCAL FUNCTION 13 - CONSERVATIVE UPWIND ADVECTION
# Zero inflow, unrestricted outflow to the absorbing outside state.
# ============================================================

def conservative_upwind_advection(P, Vx, Vy, dt, dx, dy):
    Ny, Nx = P.shape
    vxFace = np.hstack([Vx[:, :1], 0.5 * (Vx[:, :-1] + Vx[:, 1:]), Vx[:, -1:]])
    vyFace = np.vstack([Vy[:1, :], 0.5 * (Vy[:-1, :] + Vy[1:, :]), Vy[-1:, :]])
    Fx = np.zeros((Ny, Nx + 1))
    Fy = np.zeros((Ny + 1, Nx))
    Fx[:, 1:Nx] = (np.maximum(vxFace[:, 1:Nx], 0) * P[:, :-1]
                   + np.minimum(vxFace[:, 1:Nx], 0) * P[:, 1:])
    Fy[1:Ny, :] = (np.maximum(vyFace[1:Ny, :], 0) * P[:-1, :]
                   + np.minimum(vyFace[1:Ny, :], 0) * P[1:, :])
    Fx[:, 0] = np.minimum(vxFace[:, 0], 0) * P[:, 0]
    Fx[:, -1] = np.maximum(vxFace[:, -1], 0) * P[:, -1]
    Fy[0, :] = np.minimum(vyFace[0, :], 0) * P[0, :]
    Fy[-1, :] = np.maximum(vyFace[-1, :], 0) * P[-1, :]
    advectionTerm = -(Fx[:, 1:] - Fx[:, :-1]) / dx - (Fy[1:, :] - Fy[:-1, :]) / dy
    outgoingRate = ((np.maximum(vxFace[:, 1:], 0) - np.minimum(vxFace[:, :-1], 0)) / dx
                    + (np.maximum(vyFace[1:, :], 0) - np.minimum(vyFace[:-1, :], 0)) / dy)
    Pnew = P + dt * advectionTerm
    return Pnew, outgoingRate, advectionTerm


# ============================================================
# LOCAL FUNCTION 14 - ANISOTROPIC DIFFUSION
# Nonnegative directional splitting of div(D grad P) with symmetric edge
# fluxes; absorbing diffusion boundary.
# Background: Ngo & Huang (2016), doi:10.4208/cicp.280315.140815a.
# ============================================================

def anisotropic_diffusion_term(P, Vx, Vy, Dparallel, Dperp, dx, dy):
    """Same scheme as anisotropic_diffusion_term_reference (speed-up only).

    The stencil choice, the rates and the order of all sums are unchanged;
    only temporary arrays and boolean index operations are avoided.
    """
    diffusionTerm = np.zeros_like(P)
    outgoingRate = np.zeros_like(P)
    if max(Dparallel, Dperp) == 0:
        return diffusionTerm, outgoingRate
    speed = np.hypot(Vx, Vy)
    moving = speed > 1e-12
    if moving.all():
        ex = Vx / speed
        ey = Vy / speed
    else:
        ex = np.ones_like(P)
        ey = np.zeros_like(P)
        ex[moving] = Vx[moving] / speed[moving]
        ey[moving] = Vy[moving] / speed[moving]
    Dxx = Dperp + (Dparallel - Dperp) * ex ** 2
    Dyy = Dperp + (Dparallel - Dperp) * ey ** 2
    Dxy = (Dparallel - Dperp) * ex * ey
    axC = Dxx.copy()
    ayC = Dyy.copy()
    b = np.abs(Dxy)
    unassigned = b > 0
    positiveDxy = Dxy >= 0
    negativeDxy = ~positiveDxy

    maxRadius = max(P.shape) - 1
    for radius in range(1, maxRadius + 1):
        if not unassigned.any():
            break
        for n in range(1, radius + 1):
            for m in range(1, radius + 1):
                if max(n, m) != radius or math.gcd(n, m) != 1:
                    continue
                hx = n * dx
                hy = m * dy
                residualX = Dxx - b * (hx / hy)
                residualY = Dyy - b * (hy / hx)
                mask = unassigned & (residualX >= 0) & (residualY >= 0)
                if not mask.any():
                    continue
                if mask.all():
                    rate = b / (hx * hy)
                    axC = residualX
                    ayC = residualY
                else:
                    rate = np.zeros_like(P)
                    rate[mask] = b[mask] / (hx * hy)
                    axC[mask] = residualX[mask]
                    ayC[mask] = residualY[mask]
                term, rOut = directional_diffusion_flux(P, rate * positiveDxy, m, n)
                diffusionTerm += term
                outgoingRate += rOut
                term, rOut = directional_diffusion_flux(P, rate * negativeDxy, -m, n)
                diffusionTerm += term
                outgoingRate += rOut
                unassigned[mask] = False
    if unassigned.any():
        raise RuntimeError('SAR:DiffusionStencil - no nonnegative anisotropic stencil fits '
                           'this grid. Use positive D_parallel and D_perp and refine the grid.')
    term, rOut = directional_diffusion_flux(P, axC / dx ** 2, 0, 1)
    diffusionTerm += term
    outgoingRate += rOut
    term, rOut = directional_diffusion_flux(P, ayC / dy ** 2, 1, 0)
    diffusionTerm += term
    outgoingRate += rOut
    return diffusionTerm, outgoingRate


_MISSING_CACHE = {}


def _missing_neighbour_count(shape, dr, dc):
    """Number (0, 1 or 2) of missing lattice neighbours in direction (dr, dc) per cell."""
    key = (shape, dr, dc)
    if key not in _MISSING_CACHE:
        Ny, Nx = shape
        r0, r1 = max(0, -dr), min(Ny, Ny - dr)
        c0, c1 = max(0, -dc), min(Nx, Nx - dc)
        plusMissing = np.ones(shape, dtype=bool)
        minusMissing = np.ones(shape, dtype=bool)
        if r1 > r0 and c1 > c0:
            plusMissing[r0:r1, c0:c1] = False
            minusMissing[r0 + dr:r1 + dr, c0 + dc:c1 + dc] = False
        _MISSING_CACHE[key] = plusMissing.astype(float) + minusMissing.astype(float)
    return _MISSING_CACHE[key]


def directional_diffusion_flux(P, rate, dr, dc):
    """Symmetric pair flux for one primitive lattice direction (dr rows, dc cols).

    Same arithmetic as directional_diffusion_flux_reference; the boundary mask
    is cached because it depends only on the grid shape and the direction.
    """
    Ny, Nx = P.shape
    if not (rate > 0).any():
        return np.zeros_like(P), np.zeros_like(P)
    term = np.zeros_like(P)
    outgoingRate = np.zeros_like(P)
    r0, r1 = max(0, -dr), min(Ny, Ny - dr)
    c0, c1 = max(0, -dc), min(Nx, Nx - dc)
    if r1 > r0 and c1 > c0:
        a = (slice(r0, r1), slice(c0, c1))
        o = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
        edgeRate = 0.5 * (rate[a] + rate[o])
        flux = edgeRate * (P[o] - P[a])
        term[a] += flux
        term[o] -= flux
        outgoingRate[a] += edgeRate
        outgoingRate[o] += edgeRate
    boundaryRate = rate * _missing_neighbour_count(P.shape, dr, dc)
    term -= boundaryRate * P
    outgoingRate += boundaryRate
    return term, outgoingRate


def anisotropic_diffusion_term_reference(P, Vx, Vy, Dparallel, Dperp, dx, dy):
    diffusionTerm = np.zeros_like(P)
    outgoingRate = np.zeros_like(P)
    if max(Dparallel, Dperp) == 0:
        return diffusionTerm, outgoingRate
    speed = np.hypot(Vx, Vy)
    ex = np.ones_like(P)
    ey = np.zeros_like(P)
    moving = speed > 1e-12
    ex[moving] = Vx[moving] / speed[moving]
    ey[moving] = Vy[moving] / speed[moving]
    Dxx = Dperp + (Dparallel - Dperp) * ex ** 2
    Dyy = Dperp + (Dparallel - Dperp) * ey ** 2
    Dxy = (Dparallel - Dperp) * ex * ey
    axC = Dxx.copy()
    ayC = Dyy.copy()
    b = np.abs(Dxy)
    unassigned = b > 0

    maxRadius = max(P.shape) - 1
    for radius in range(1, maxRadius + 1):
        if not unassigned.any():
            break
        for n in range(1, radius + 1):
            for m in range(1, radius + 1):
                if max(n, m) != radius or math.gcd(n, m) != 1:
                    continue
                hx = n * dx
                hy = m * dy
                residualX = Dxx - b * (hx / hy)
                residualY = Dyy - b * (hy / hx)
                mask = unassigned & (residualX >= 0) & (residualY >= 0)
                if not mask.any():
                    continue
                rate = np.zeros_like(P)
                rate[mask] = b[mask] / (hx * hy)
                axC[mask] = residualX[mask]
                ayC[mask] = residualY[mask]
                term, rOut = directional_diffusion_flux_reference(P, rate * (Dxy >= 0), m, n)
                diffusionTerm += term
                outgoingRate += rOut
                term, rOut = directional_diffusion_flux_reference(P, rate * (Dxy < 0), -m, n)
                diffusionTerm += term
                outgoingRate += rOut
                unassigned[mask] = False
    if unassigned.any():
        raise RuntimeError('SAR:DiffusionStencil - no nonnegative anisotropic stencil fits '
                           'this grid. Use positive D_parallel and D_perp and refine the grid.')
    term, rOut = directional_diffusion_flux_reference(P, axC / dx ** 2, 0, 1)
    diffusionTerm += term
    outgoingRate += rOut
    term, rOut = directional_diffusion_flux_reference(P, ayC / dy ** 2, 1, 0)
    diffusionTerm += term
    outgoingRate += rOut
    return diffusionTerm, outgoingRate


def directional_diffusion_flux_reference(P, rate, dr, dc):
    """Symmetric pair flux for one primitive lattice direction (dr rows, dc cols)."""
    Ny, Nx = P.shape
    term = np.zeros_like(P)
    outgoingRate = np.zeros_like(P)
    if not (rate > 0).any():
        return term, outgoingRate
    r0, r1 = max(0, -dr), min(Ny, Ny - dr)
    c0, c1 = max(0, -dc), min(Nx, Nx - dc)
    plusMissing = np.ones(P.shape, dtype=bool)
    minusMissing = np.ones(P.shape, dtype=bool)
    if r1 > r0 and c1 > c0:
        a = (slice(r0, r1), slice(c0, c1))
        o = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
        edgeRate = 0.5 * (rate[a] + rate[o])
        flux = edgeRate * (P[o] - P[a])
        term[a] += flux
        term[o] -= flux
        outgoingRate[a] += edgeRate
        outgoingRate[o] += edgeRate
        plusMissing[a] = False
        minusMissing[o] = False
    boundaryRate = rate * (plusMissing.astype(float) + minusMissing.astype(float))
    term = term - boundaryRate * P
    outgoingRate = outgoingRate + boundaryRate
    return term, outgoingRate


# ============================================================
# LOCAL FUNCTION 15 - BELIEF ENTROPY (conditional on being inside)
# ============================================================

def belief_entropy(P):
    if (~np.isfinite(P)).any() or (P < 0).any():
        raise ValueError('SAR:InvalidEntropyInput - entropy requires finite nonnegative mass.')
    p = P[P > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


# ============================================================
# LOCAL FUNCTION 16 - TRUE LOCAL PEAK DETECTOR INCLUDING BOUNDARIES
# ============================================================

def find_true_local_peaks(P, x, y, maximumNumberOfPeaks, minimumDistanceMeters,
                          minimumPeakFraction):
    Ny, Nx = P.shape
    globalPeak = P.max()
    if globalPeak <= 0:
        return [], [], []
    minAllowed = minimumPeakFraction * globalPeak
    Ppad = np.full((Ny + 2, Nx + 2), -np.inf)
    Ppad[1:-1, 1:-1] = P
    geAll = np.ones(P.shape, dtype=bool)
    gtAny = np.zeros(P.shape, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb = Ppad[1 + di:1 + di + Ny, 1 + dj:1 + dj + Nx]
            geAll &= P >= nb
            gtAny |= P > nb
    cand = (P >= minAllowed) & geAll & gtAny
    rows, cols = np.nonzero(cand)          # row-major = MATLAB loop order
    if rows.size == 0:
        return [], [], []
    values = P[rows, cols]
    order = np.argsort(-values, kind='stable')
    peakX, peakY, peakValue = [], [], []
    for i in order:
        cx, cy = float(x[cols[i]]), float(y[rows[i]])
        if not peakX or all(math.hypot(px - cx, py - cy) >= minimumDistanceMeters
                            for px, py in zip(peakX, peakY)):
            peakX.append(cx)
            peakY.append(cy)
            peakValue.append(float(values[i]))
        if len(peakX) >= maximumNumberOfPeaks:
            break
    return peakX, peakY, peakValue


# ============================================================
# LOCAL FUNCTION 17 - PATH LENGTH
# ============================================================

def path_length(pathX, pathY):
    if len(pathX) < 2:
        return 0.0
    return float(np.sum(np.hypot(np.diff(pathX), np.diff(pathY))))


# ============================================================
# LOCAL FUNCTION 18 - APPEND VIDEO FRAME (in place)
# ============================================================

def append_video_frame(frames, searchTime, P, uav, usv, truthX, truthY,
                       uavPathIndex, usvPathIndex, stageText):
    frames.append(dict(
        searchTime=searchTime, P=P,
        uavX=uav.x, uavY=uav.y, usvX=usv.x, usvY=usv.y,
        uavTargetX=uav.targetX, uavTargetY=uav.targetY,
        usvTargetX=usv.targetX, usvTargetY=usv.targetY,
        uavTargetNumber=uav.currentTargetNumber, usvTargetNumber=usv.currentTargetNumber,
        truthX=truthX, truthY=truthY,
        uavPathIndex=uavPathIndex, usvPathIndex=usvPathIndex,
        stageText=stageText))
    return frames


# ============================================================
# LOCAL FUNCTION 19 - PLANNER DIAGNOSTIC FIGURES
#   Row 1 = UAV, Row 2 = USV
#   Col 1 = belief at decision time, Col 2 = forecast belief,
#   Col 3 = final utility map, Col 4 = numerical explanation
# ============================================================

def plot_planner_diagnostic_figures(results, cfg, updateLabels, outputDir):
    for m, res in enumerate(results):
        agents = [res.uav, res.usv]
        agentNames = ['UAV', 'USV']
        fig, axes = plt.subplots(2, 4, figsize=(24, 12), constrained_layout=True)

        for a in range(2):
            ag = agents[a]
            if len(ag.decisionBeliefHistory) == 0:
                for c in range(4):
                    axes[a, c].axis('off')
                    axes[a, c].text(0.5, 0.5, f'{agentNames[a]}: no planner decision recorded',
                                    ha='center', transform=axes[a, c].transAxes)
                continue

            q = len(ag.decisionBeliefHistory) - 1      # latest decision
            Pdec = ag.decisionBeliefHistory[q]
            Pfor = ag.decisionForecastHistory[q]
            U = ag.decisionUtilityHistory[q]
            tX, tY = ag.targetXHistory[q], ag.targetYHistory[q]
            aX, aY = ag.decisionAgentX[q], ag.decisionAgentY[q]
            cmX, cmY, cmV = ag.decisionCurrentMaxX[q], ag.decisionCurrentMaxY[q], ag.decisionCurrentMaxValue[q]
            fmX, fmY, fmV = ag.decisionForecastMaxX[q], ag.decisionForecastMaxY[q], ag.decisionForecastMaxValue[q]
            decisionTime = ag.targetDecisionSearchTime[q]
            horizon = ag.decisionForecastHorizon[q]
            reason = ag.decisionReason[q]

            # 1) current belief
            ax1 = axes[a, 0]
            show_map(ax1, cfg.x, cfg.y, Pdec)
            hA, = ax1.plot(aX, aY, 'cs', ms=10, mew=2, mfc='c', label='Agent position')
            hC, = ax1.plot(cmX, cmY, 'm*', ms=14, mew=2.2, label='Current belief maximum')
            hT, = ax1.plot(tX, tY, 'o', mfc='none', mec='w', ms=11, mew=2.2,
                           label='Planner selected target')
            ax1.plot([aX, tX], [aY, tY], 'w--', lw=1.4)
            ax1.text(aX + 12, aY + 12, f'{agentNames[a]} here', color='c', fontweight='bold', fontsize=8)
            ax1.text(cmX + 12, cmY + 12, 'current P max', color='m', fontweight='bold', fontsize=8)
            ax1.text(tX + 12, tY - 18, 'selected target', color='w', fontweight='bold', fontsize=8)
            ax1.set_title(f'{agentNames[a]} CURRENT | decision t={decisionTime / 60:.2f} min',
                          fontweight='bold')
            ax1.set_xlabel('x [m]')
            ax1.set_ylabel('y [m]')
            ax1.legend(handles=[hA, hC, hT], loc='upper center', bbox_to_anchor=(0.5, -0.12),
                       fontsize=7, ncol=3)

            # 2) forecast belief
            ax2 = axes[a, 1]
            show_map(ax2, cfg.x, cfg.y, Pfor)
            ax2.plot(fmX, fmY, 'gD', ms=11, mew=2.2, mfc='g')
            ax2.plot(tX, tY, 'o', mfc='none', mec='w', ms=11, mew=2.2)
            ax2.plot(aX, aY, 's', mfc='none', mec='c', ms=9, mew=1.8)
            ax2.plot([aX, tX], [aY, tY], 'w--', lw=1.2)
            ax2.text(fmX + 12, fmY + 12, 'forecast P max', color='g', fontweight='bold', fontsize=8)
            ax2.text(tX + 12, tY - 18, 'selected target', color='w', fontweight='bold', fontsize=8)
            ax2.set_title(f'{agentNames[a]} FORECAST | observation +{horizon:.1f} s',
                          fontweight='bold')
            ax2.set_xlabel('x [m]')
            ax2.set_ylabel('y [m]')

            # 3) final utility
            ax3 = axes[a, 2]
            show_map(ax3, cfg.x, cfg.y, U)
            ax3.plot(aX, aY, 'cs', ms=9, mew=1.8, mfc='c')
            ax3.plot(cmX, cmY, 'm*', ms=12, mew=2.0)
            ax3.plot(tX, tY, 'o', mfc='none', mec='w', ms=12, mew=2.4)
            ax3.plot([aX, tX], [aY, tY], 'w--', lw=1.3)
            ax3.set_title(f'{agentNames[a]} FINAL UTILITY | {reason}', fontweight='bold')
            ax3.set_xlabel('x [m]')
            ax3.set_ylabel('y [m]')

            # 4) numerical explanation
            ax4 = axes[a, 3]
            ax4.axis('off')
            lines = [
                f'{agentNames[a]} DECISION #{q + 1}',
                f'Reason: {reason}',
                ' ',
                f'Agent position:        ({aX:.0f}, {aY:.0f}) m',
                f'Current belief max:    ({cmX:.0f}, {cmY:.0f})  P={cmV:.3g}',
                f'Forecast belief max:   ({fmX:.0f}, {fmY:.0f})  P={fmV:.3g}',
                f'SELECTED target:       ({tX:.0f}, {tY:.0f}) m',
                ' ',
                f'Distance to target:    {ag.decisionSelectedDistance[q]:.1f} m',
                f'Travel time:           {ag.decisionSelectedTravelTime[q]:.1f} s',
                f'Observation delay:     {horizon:.1f} s',
                f'Utility time offset:   {ag.decisionTimeRegularization[q]:.1f} s',
                ' ',
                f'Current P @ target:    {ag.decisionSelectedCurrentBelief[q]:.3g}',
                f'Forecast P @ target:   {ag.decisionSelectedForecastBelief[q]:.3g}',
                f'Expected detect (bin): {ag.decisionSelectedExpectedDetection[q]:.3g}',
                f'Expected detect exact: {ag.decisionSelectedExpectedDetectionExact[q]:.3g}',
                ' ',
                f'Coverage @ target:     {ag.decisionSelectedCoverage[q]:.3f}',
                f'Coverage factor:       {ag.decisionSelectedCoverageFactor[q]:.3f}',
                f'Cooperation penalty:   {ag.decisionSelectedCooperationPenalty[q]:.3f}',
                ' ',
                f'Base utility:          {ag.decisionSelectedBaseUtility[q]:.3e}',
                f'FINAL utility:         {ag.decisionSelectedFinalUtility[q]:.3e}',
                ' ',
                'WHY selected?',
                'Target = maximum FINAL utility, not maximum raw belief.',
                'Final utility combines expected detection, travel/observation',
                'delay + time offset, coverage, and UAV-USV separation.']
            ax4.text(0.01, 0.99, '\n'.join(lines), transform=ax4.transAxes, va='top',
                     ha='left', family='monospace', fontsize=8.3)

        fig.suptitle(f'{updateLabels[m]} | Planner Decision Audit: agent position vs '
                     'belief maximum vs selected target', fontweight='bold')
        safeLabel = ''.join(c if c.isalnum() else '_' for c in updateLabels[m].lower())
        pngFile = os.path.join(outputDir, f'planner_decision_audit_{safeLabel}.png')
        fig.savefig(pngFile, dpi=180)
        print(f'Planner decision-audit figure written: {pngFile}')


# ============================================================
# LOCAL FUNCTION 19B' - EXPORT EVERY PLANNER DECISION TO ONE CSV
# ============================================================

def write_planner_decision_audit_csv(results, updateLabels, outputDir):
    rows = []
    for m, res in enumerate(results):
        for ag, name in ((res.uav, 'UAV'), (res.usv, 'USV')):
            for q in range(len(ag.targetXHistory)):
                rows.append({
                    'Method': updateLabels[m],
                    'Agent': name,
                    'DecisionNumber': q + 1,
                    'SearchTime_min': ag.targetDecisionSearchTime[q] / 60,
                    'Reason': ag.decisionReason[q],
                    'AgentX_m': ag.decisionAgentX[q],
                    'AgentY_m': ag.decisionAgentY[q],
                    'CurrentMaxX_m': ag.decisionCurrentMaxX[q],
                    'CurrentMaxY_m': ag.decisionCurrentMaxY[q],
                    'CurrentMaxP': ag.decisionCurrentMaxValue[q],
                    'ForecastMaxX_m': ag.decisionForecastMaxX[q],
                    'ForecastMaxY_m': ag.decisionForecastMaxY[q],
                    'ForecastMaxP': ag.decisionForecastMaxValue[q],
                    'SelectedX_m': ag.targetXHistory[q],
                    'SelectedY_m': ag.targetYHistory[q],
                    'Distance_m': ag.decisionSelectedDistance[q],
                    'TravelTime_s': ag.decisionSelectedTravelTime[q],
                    'ObservationDelay_s': ag.decisionForecastHorizon[q],
                    'UtilityTimeOffset_s': ag.decisionTimeRegularization[q],
                    'CurrentP_atTarget': ag.decisionSelectedCurrentBelief[q],
                    'ForecastP_atTarget': ag.decisionSelectedForecastBelief[q],
                    'ExpectedDetection_forUtility': ag.decisionSelectedExpectedDetection[q],
                    'ExpectedDetection_exact': ag.decisionSelectedExpectedDetectionExact[q],
                    'Coverage_atTarget': ag.decisionSelectedCoverage[q],
                    'CoverageFactor': ag.decisionSelectedCoverageFactor[q],
                    'CooperationPenalty': ag.decisionSelectedCooperationPenalty[q],
                    'BaseUtility': ag.decisionSelectedBaseUtility[q],
                    'FinalUtility': ag.decisionSelectedFinalUtility[q]})
    auditFile = os.path.join(outputDir, 'planner_decision_audit_all_methods.csv')
    pd.DataFrame(rows).to_csv(auditFile, index=False)
    print(f'Planner decision-audit CSV written: {auditFile}')


# ============================================================
# LOCAL FUNCTION 20 - WRITE TWO-PANEL VIDEO
#   LEFT: system view (hidden truth NOT shown)
#   RIGHT: evaluator view (hidden truth shown)
# ============================================================

def write_scenario_video(result, truth, cfg, methodLabel, fileName):
    frames = result.videoFrames
    if not frames:
        return fileName
    if animation.FFMpegWriter.isAvailable():
        writer = animation.FFMpegWriter(fps=cfg.videoFrameRate)
        actualFileName = fileName
    else:
        writer = animation.PillowWriter(fps=cfg.videoFrameRate)
        actualFileName = os.path.splitext(fileName)[0] + '.gif'

    fig = plt.figure(figsize=(14, 6.5), dpi=100)
    with writer.saving(fig, actualFileName, dpi=100):
        for fd in frames:
            fig.clf()
            ax1 = fig.add_subplot(1, 2, 1)
            ax2 = fig.add_subplot(1, 2, 2)
            P = fd['P']
            ui = min(fd['uavPathIndex'], len(result.uav.pathX))
            si = min(fd['usvPathIndex'], len(result.usv.pathX))

            # LEFT - system view
            show_map(ax1, cfg.x, cfg.y, P)
            ax1.plot(result.uav.pathX[:ui], result.uav.pathY[:ui], '-', color='C0', lw=1.4)
            ax1.plot(result.usv.pathX[:si], result.usv.pathY[:si], '-', color='C1', lw=1.4)
            ax1.plot(fd['uavX'], fd['uavY'], '^', color='C0', ms=9, mew=1.5)
            ax1.plot(fd['usvX'], fd['usvY'], 's', color='C1', ms=9, mew=1.5)
            if not np.isnan(fd['uavTargetX']):
                ax1.plot(fd['uavTargetX'], fd['uavTargetY'], 'o', mfc='none', mec='w', ms=10, mew=1.5)
                ax1.text(fd['uavTargetX'] + 8, fd['uavTargetY'] + 8, f"U{fd['uavTargetNumber']}",
                         color='w', fontweight='bold')
            if not np.isnan(fd['usvTargetX']):
                ax1.plot(fd['usvTargetX'], fd['usvTargetY'], 'D', mfc='none', mec='w', ms=10, mew=1.5)
                ax1.text(fd['usvTargetX'] + 8, fd['usvTargetY'] - 12, f"S{fd['usvTargetNumber']}",
                         color='w', fontweight='bold')
            ax1.set_xlabel('x [m]')
            ax1.set_ylabel('y [m]')
            ax1.set_title(f'SYSTEM VIEW | {methodLabel}')

            # RIGHT - evaluator view
            show_map(ax2, cfg.x, cfg.y, P)
            ax2.plot(result.uav.pathX[:ui], result.uav.pathY[:ui], '-', color='C0', lw=1.4)
            ax2.plot(result.usv.pathX[:si], result.usv.pathY[:si], '-', color='C1', lw=1.4)
            searchStep = mround(fd['searchTime'] / cfg.dt)
            ti = min(cfg.deploymentSteps + searchStep, len(truth.x) - 1)
            ax2.plot(truth.x[cfg.deploymentSteps:ti + 1], truth.y[cfg.deploymentSteps:ti + 1],
                     'm--', lw=1.4)
            ax2.plot(fd['truthX'], fd['truthY'], 'm*', ms=13, mew=2)
            ax2.plot(fd['uavX'], fd['uavY'], '^', color='C0', ms=9, mew=1.5)
            ax2.plot(fd['usvX'], fd['usvY'], 's', color='C1', ms=9, mew=1.5)
            ax2.set_xlabel('x [m]')
            ax2.set_ylabel('y [m]')
            ax2.set_title('EVALUATOR VIEW | hidden truth visible')

            fig.suptitle(f"{methodLabel} | search t = {fd['searchTime'] / 60:.2f} min | "
                         f"{fd['stageText']}", fontweight='bold')
            writer.grab_frame()
    plt.close(fig)
    return actualFileName


# ============================================================
# CORRECTED NUMERICAL / SENSOR HELPERS
# ============================================================

def outside_probability(P):
    if (~np.isfinite(P)).any() or (P < 0).any():
        raise ValueError('SAR:InvalidBelief - belief must be finite and nonnegative.')
    insideMass = P.sum()
    if insideMass > 1 + 1e-10:
        raise ValueError(f'SAR:InvalidMass - in-domain probability exceeds one: {insideMass:.16g}.')
    return max(0.0, 1 - insideMass)


def normalize_belief_with_outside(Praw, outsideMass):
    # Outside has NOT-FOUND likelihood one; normalize it together with the grid.
    evidence = Praw.sum() + outsideMass
    if not np.isfinite(evidence) or evidence <= 0:
        raise ValueError('SAR:ImpossibleObservation - NOT FOUND has zero probability '
                         'under the supplied prior/sensor model.')
    return Praw / evidence


def sensor_hazard_rate(agent):
    if (not np.isfinite(agent.PDmax) or agent.PDmax < 0 or agent.PDmax > 1
            or not np.isfinite(agent.referenceExposure) or agent.referenceExposure <= 0):
        raise ValueError('SAR:SensorParameters - require PDmax in [0,1] and positive '
                         'reference exposure.')
    # Finite cap represents nominally perfect sensors without Inf*0.
    return -math.log1p(-min(agent.PDmax, 1 - 1e-12)) / agent.referenceExposure


def agent_position_within_step(x0_, y0_, x1_, y1_, agent, seconds):
    seconds = np.asarray(seconds, dtype=float)
    if agent.lastStepMotionDuration > 0:
        fraction = np.clip(seconds / agent.lastStepMotionDuration, 0, 1)
    else:
        fraction = np.ones_like(seconds)
    return x0_ + fraction * (x1_ - x0_), y0_ + fraction * (y1_ - y0_)


def sensor_exposure_quadrature(x0_, y0_, x1_, y1_, agent, prevState, dt, nSub):
    """Shared by positive detection and negative transit likelihoods."""
    empty = (np.array([]), np.array([]), np.array([]), 0.0, 0.0)
    if dt <= 0 or agent.lastStepExposureDuration <= 0:
        return empty
    if prevState == 'moving' and agent.transitDetectionEnabled:
        efficiency = agent.transitEfficiency
    elif prevState == 'sensing':
        efficiency = 1.0
    else:
        return empty
    if not np.isfinite(efficiency) or efficiency < 0 or efficiency > 1:
        raise ValueError('SAR:TransitEfficiency - transit efficiency must lie in [0,1].')
    if efficiency == 0:
        return empty
    if not (isinstance(nSub, (int, np.integer)) and nSub > 0):
        raise ValueError('detection integration substeps must be a positive integer.')
    exposure = min(dt, agent.lastStepExposureDuration)
    subDt = exposure / nSub
    seconds = (np.arange(1, nSub + 1) - 0.5) * subDt
    tau = seconds / dt
    ax, ay = agent_position_within_step(x0_, y0_, x1_, y1_, agent, seconds)
    return ax, ay, tau, subDt, efficiency


def apply_transit_negative_update(P, X, Y, agentPrevX, agentPrevY, agent, prevState, cfg, dt):
    Pnew = P
    PDmap = np.zeros_like(P)
    removedMass = 0.0
    if (cfg.detectionMode.lower() != 'exposure_hazard' or prevState != 'moving'
            or not agent.transitDetectionEnabled):
        return Pnew, PDmap, removedMass
    ax, ay, tau, subDt, efficiency = sensor_exposure_quadrature(
        agentPrevX, agentPrevY, agent.x, agent.y, agent, prevState, dt,
        cfg.detectionIntegrationSubsteps)
    if tau.size == 0:
        return Pnew, PDmap, removedMass
    lam = sensor_hazard_rate(agent) * efficiency
    integratedHazard = np.zeros_like(P)
    for j in range(tau.size):
        dmap = np.hypot(X - ax[j], Y - ay[j])
        w = sensor_spatial_weight(dmap, agent.sensorSigma, agent.sensorRadius, cfg.sensorModel)
        integratedHazard = integratedHazard + lam * subDt * w
    PDmap = -np.expm1(-integratedHazard)
    removedMass = float((P * PDmap).sum())
    # Same midpoint path integration and efficiency as the truth sensor.
    # Truth coordinates and truth detection probability are never inputs.
    Praw = P * np.exp(-integratedHazard)
    Pnew = normalize_belief_with_outside(Praw, outside_probability(P))
    return Pnew, PDmap, removedMass


# ============================================================
# NUMERICAL REGRESSION CHECKS
# ============================================================

def run_sar_regression_checks(cfg):
    print('Running numerical regression checks...')
    Xg, Yg = np.meshgrid(np.arange(0.0, 21.0), np.arange(0.0, 21.0))
    P = np.zeros_like(Xg)
    P[10, 10] = 0.7
    Q, nSub = predict_belief_one_step(P, Xg, Yg, 0, 5, 1, 1, 3, 1.5, 20, 20)
    assert nSub > 1 and np.isfinite(Q).all() and (Q >= 0).all(), 'Fine-grid CFL substepping failed.'
    assert Q.sum() <= P.sum() + 1e-12, 'Prediction created mass.'

    # Pure outward advection has an analytic one-step mass loss.
    edge = np.zeros((5, 5))
    edge[:, -1] = 0.1
    Q, _, _ = conservative_upwind_advection(edge, np.ones((5, 5)), np.zeros((5, 5)), 0.25, 1, 1)
    assert abs(Q.sum() - 0.375) < 1e-12, 'Boundary outflow was renormalized.'
    dQ, rate = anisotropic_diffusion_term(edge, np.ones((5, 5)), np.ones((5, 5)), 3, 1.5, 1, 1)
    step = 0.9 / rate.max()
    Q = edge + step * dQ
    assert (Q >= -1e-14).all() and Q.sum() < edge.sum(), \
        'Diffusion must preserve positivity and lose boundary mass.'

    # Changing aspect ratio must also preserve positivity/mass.
    Xr, Yr = np.meshgrid(np.arange(0, 10.0 + 0.25, 0.5), np.arange(0, 20.0 + 1, 2.0))
    Pr = np.ones_like(Xr)
    Pr = 0.8 * Pr / Pr.sum()
    Q, _ = predict_belief_one_step(Pr, Xr, Yr, 0, 5, 0.5, 2, 3, 1.5, 10, 20)
    assert (Q >= 0).all() and np.isfinite(Q).all() and Q.sum() <= 0.8 + 1e-12, \
        'Rectangular-grid stability failed.'
    assert abs(belief_entropy(np.array([0.2, 0.3])) - belief_entropy(np.array([0.4, 0.6]))) < 1e-12, \
        'Entropy must normalize locally.'
    assert belief_entropy(np.zeros((2, 2))) == 0, 'Empty in-domain entropy handling failed.'

    # Posterior odds with outside=0.5 and PD=[0.5,0]: evidence=0.9.
    Q, removed = negative_belief_update(np.array([[0.2, 0.3]]), np.array([[0.5, 0.0]]))
    assert np.max(np.abs(Q - np.array([[0.1, 0.3]]) / 0.9)) < 1e-12 and abs(removed - 0.1) < 1e-12, \
        'Augmented-state Bayesian update failed.'
    assert abs(outside_probability(Q) - 0.5 / 0.9) < 1e-12, \
        'Outside probability was discarded during observation.'
    Q, _ = negative_belief_update(np.array([[0.2, 0.3]]), np.array([[0.0, 0.0]]))
    assert np.array_equal(Q, np.array([[0.2, 0.3]])), 'Zero-PD observation changed the prior.'
    Q, _ = negative_belief_update(np.array([[0.2, 0.3]]), np.array([[0.8, 0.0]]))
    assert outside_probability(Q) >= 0.5 - 1e-12, 'Update recreated escaped mass.'

    # Shared exposure model, including an arrival partway through a step.
    ag = create_agent('TEST', [0, 0], 2, 0.8, 2, 6, 3, 100, True, 3, 0.25,
                      'exposure_hazard', 1, 'gaussian')
    ag.state = 'moving'
    ag.targetX = 2.0
    ag.targetY = 0.0
    arrived, _ = advance_agent(ag, 5)
    assert arrived and ag.state == 'sensing', 'Arrival test setup failed.'
    sensorCfg = copy.copy(cfg)
    sensorCfg.sensorModel = 'gaussian'
    sensorCfg.detectionMode = 'exposure_hazard'
    sensorCfg.detectionIntegrationSubsteps = 40
    Xs, Ys = np.meshgrid(np.arange(-8.0, 9.0), np.arange(-8.0, 9.0))
    Ps = np.ones_like(Xs)
    Ps = 0.6 * Ps / Ps.sum()
    Qs, pd_, _ = apply_transit_negative_update(Ps, Xs, Ys, 0, 0, ag, 'moving', sensorCfg, 5)
    check = evaluate_exposure_detection(0, 0, ag.x, ag.y, 0, 0, 0, 0, ag, 'moving', 1.0,
                                        'gaussian', 0, 5, 40)
    assert abs(pd_[8, 8] - check.PD) < 1e-12, 'Positive/negative transit exposure mismatch.'
    assert (np.abs(Qs - Ps) > 0).any(), 'Arrival transit negative update was skipped.'
    ag.transitDetectionEnabled = False
    Q, _, _ = apply_transit_negative_update(Ps, Xs, Ys, 0, 0, ag, 'moving', sensorCfg, 5)
    assert np.array_equal(Q, Ps), 'Disabled transit sensor modified the map.'
    # Complete a 3 s dwell in a 5 s step: exactly 3 s must be assimilated.
    _, senseNow = advance_agent(ag, 5)
    assert senseNow and ag.dwellExposureSeconds == 3, \
        'Dwell exposure was rounded up to dt or counted twice.'

    # Exercise the real planner on two controlled candidate destinations.
    plannerCfg = copy.copy(cfg)
    plannerCfg.useForecastPlanner = False
    plannerCfg.Lx = 30
    plannerCfg.Ly = 1
    ag = create_agent('TEST', [0, 0], 1, 0.9, 1, 0, 10, 100, True, 10, 1,
                      'exposure_hazard', 1, 'uniform')
    ag.sensorKernel = 1
    Pp = np.array([[0.10, 0.25]])
    Cp = np.array([[0.0, 0.0]])
    Xp = np.array([[0.0, 30.0]])
    Yp = np.array([[0.0, 0.0]])
    plannerCfg.plannerTimeRegularization = 0
    oldDiag = compute_planner_diagnostics(ag, Pp, Cp, Xp, Yp, plannerCfg, [], 0)
    plannerCfg.plannerTimeRegularization = 30
    newDiag = compute_planner_diagnostics(ag, Pp, Cp, Xp, Yp, plannerCfg, [], 0)
    assert oldDiag.bestIndex == (0, 0) and newDiag.bestIndex == (0, 1), \
        'Utility regularization did not change the short-delay bias.'
    assert newDiag.observationDelay == 40 and newDiag.selectedTravelTime == 30, \
        'Utility offset changed physical travel or observation time.'
    K = build_sensor_kernel(0.9, 10, 2, 4, 10, 'exposure_hazard', [1, 2], 'gaussian')
    assert K.shape == (5, 9), 'Sensor kernel ignored rectangular spacing.'
    print('Numerical regression checks passed.')


if __name__ == '__main__':
    main()
