"""
studio_engine.py -- One simulation and one set of parameters, shared by every tab of sar_nav_studio.py.

    dynamics (usv_3dof / quadrotor_6dof)  ->  sensors (sensors.py)  ->  Kalman filter (nav_filter.py)
          ^                                                                     |
          +----------------------------- pilot (controllers.py) <--------------+

The loop itself is filter_world.FilterWorld. This file adds:
    CONFIG   all parameters in one dictionary (display units: deg, deg/s, ...)
    SPEC     slider ranges and help texts for the parameter panel
    Engine   builds a FilterWorld from CONFIG and applies parameter changes WHILE it runs
    outage_experiment   the same engine without graphics, for the Experiments tab
No graphics here, so it can be tested and used in scripts.
"""
import copy
import json
from collections import deque

import numpy as np

from usv_3dof import USV3DOF, USVParams, rot2d, wrap_angle
from quadrotor_6dof import Quadrotor6DOF, QuadParams, quat_to_euler
from filter_world import FilterWorld, outage_stats, smoothness, distance_to_path, USV_WP, QUAD_WP
from model_world import ModelWorld, gorska_jerk
from nav_filter import FilterSettings, QuadFilterSettings
from coop_filters import CoopSettings
from coop_world import search_paths

# The search area of the studio: 5 x 5 km, lab 3's lawnmower paths (200 m between the legs): the boat in the west
# half, the drone in the east half, both starting at the south edge 200 m apart. (The old labs keep their small
# standard paths, filter_world.USV_WP / QUAD_WP.)
AREA = 5000.0
_B, _D = search_paths(AREA, 200.0, 200.0)
STUDIO_PATHS = {"usv": _B, "quad": _D}


def with_calibration(path, vehicle, L):
    """The search path with a calibration square of side L at its start: north, away from the partner's half
    (boat: west, drone: east), south, back to the start; then the search path as before."""
    p0 = np.array(path[0], float)
    s = -1.0 if vehicle == "usv" else 1.0
    sq = [p0 + d for d in (np.r_[L, 0.0], np.r_[L, s * L], np.r_[0.0, s * L], np.r_[0.0, 0.0])] if len(p0) == 2 else \
        [p0 + d for d in (np.r_[L, 0.0, 0.0], np.r_[L, s * L, 0.0], np.r_[0.0, s * L, 0.0], np.r_[0.0, 0.0, 0.0])]
    return [list(map(float, p0))] + [list(map(float, q)) for q in sq] + [list(map(float, q)) for q in path[1:]]
from m2_world import DrydenWind, FlowChange, GustyWind
from ko_quad import KoQuad, KoParams

DEG = np.pi / 180
G = 9.81
BUILD = "16 Nov 2026, version 14 (coop: Schmidt consider-update of the range in every case)"      # shown in the window title: tells which copy of the code is running

# ====================================================================== parameters
CONFIG_DEFAULTS = {
    "usv": dict(m=55.0, Iz=15.0, Xa=5.5, Ya=82.5, Na=25.5, Xu=3.0, Xuu=18.5, Yv=27.5, Nr=40.5,
                Tmax=40.0, l=0.4, tau=0.2, munk=0),
    # the drone of Ko et al. (2019), Table 5 (m, inertia, arm) + model lab 2's assumptions (kl, tau, rmax)
    "quad": dict(m=1.605, Ixx=0.0170, Iyy=0.0166, Izz=0.0218, arm=0.24, kl=0.4, tau=0.05, rmax=8000.0),
    "current": dict(speed=0.3, dirTo=90.0, amp=0.1, step=0.0, step_dir=0.0),
    "wind": dict(speed=3.0, dirFrom=233.0, gust=0.5, markov=1, dryden=0, step=0.0, step_dir=0.0),
    "pilot_usv": dict(Ud=1.5, lookahead=15.0, calib=1, calib_L=100.0),
    "pilot_quad": dict(vmax=10.0, att=1.0, yaw_track=1, calib=1, calib_L=300.0),
    "gyro": dict(rate=100.0, density=0.005, b0=0.1, bsig=0.01, bT=300.0),
    "accel": dict(rate=100.0, density=0.0008, b0=0.05, bsig=0.005, bT=300.0),
    "gnss": dict(rate=5.0, sigma=0.3, slow=1.5, slowT=60.0, vel=0.05, vfac=2.0),
    "mag": dict(rate=20.0, sigma=1.0, b0=3.0, slow=0.5, slowT=120.0),
    "baro": dict(rate=20.0, sigma=0.3, drift=0.02, b0=0.0),
    "filter": dict(q_scale=1.0, r_scale=1.0, slow_states=1, knows_sensors=1, eskf=0, model_on=1, flow_on=1, model_err=10.0,
                   model_cal=7.0, adaptive=1, alpha=1.0, beta=0.02, deadzone=0, merr=1, gust=1, coop_on=1),
    # radio between the vehicle and its partner (cooperative filter, coop_filters.py). Units as on the page.
    "radio": dict(link_on=1, schmidt=1, schmidt_all=1, range_on=1, adaptive=1, sigma_r=3.0, bias_r=2.8, outlier_p=1.0, max_range=7.5, loss=0.0),
}

# (key, label, min, max, step, help);  step = "check" for an on/off box;  step < 0 = log slider
SPEC = {
    "usv": [
        ("m", "mass m [kg]", 20, 200, 1, "Hull mass. More mass = slower to speed up and to stop."),
        ("Iz", "yaw inertia Iz [kg m2]", 3, 60, 0.5, "Resistance to turning. Larger = slower turns."),
        ("Xa", "added mass surge [kg]", 0, 60, 0.5, "-X_udot: water pushed along when the boat speeds up."),
        ("Ya", "added mass sway [kg]", 0, 250, 1, "-Y_vdot: moving sideways pushes much more water, so it is large."),
        ("Na", "added inertia yaw [kg m2]", 0, 80, 0.5, "-N_rdot: water turning with the hull."),
        ("Xu", "linear damping surge [N s/m]", 0, 30, 0.5, "-X_u: linear water resistance (matters at low speed)."),
        ("Xuu", "quadratic damping surge", 2, 80, 0.5, "-X_|u|u [N s2/m2]: sets the top speed."),
        ("Yv", "sway damping [N s/m]", 5, 200, 0.5, "-Y_v: resistance to sliding sideways. Low = the boat skids in turns."),
        ("Nr", "yaw damping [N m s]", 5, 120, 0.5, "-N_r: resistance to turning."),
        ("Tmax", "max thrust per prop [N]", 5, 120, 1, "Low = slow boat, weak against current."),
        ("l", "prop offset l [m]", 0.1, 1.0, 0.05, "Distance of each propeller from the centre line. Larger = more turning moment."),
        ("tau", "prop delay [s]", 0.05, 2.0, 0.05, "Time the propellers need to reach the commanded thrust."),
        ("munk", "Munk moment ON", 0, 1, "check", "Yaw term of the added-mass Coriolis matrix that turns the hull sideways. "
                                                 "OFF by default (real hulls cancel it with lift forces)."),
    ],
    "quad": [
        ("m", "mass m [kg]", 0.8, 3.0, 0.005, "Ko et al. 2019, Table 5: 1.605 kg. Too heavy = the rotors cannot hold it up."),
        ("Ixx", "roll inertia Ixx [kg m2]", 0.005, 0.06, 0.0005, "Ko Table 5: 0.0170. Resistance to rolling."),
        ("Iyy", "pitch inertia Iyy [kg m2]", 0.005, 0.06, 0.0005, "Ko Table 5: 0.0166. Resistance to pitching."),
        ("Izz", "yaw inertia Izz [kg m2]", 0.005, 0.08, 0.0005, "Ko Table 5: 0.0218. Resistance to yaw rotation."),
        ("arm", "arm length [m]", 0.1, 0.5, 0.005, "Ko Table 5: 0.24 m. Same thrust gives more moment with a longer arm."),
        ("kl", "rotor drag k_l at hover [1/s]", 0.0, 1.5, 0.05,
         "Ko eq. (9): drag force = -k_l m v_air with k_l = lambda_1 / m x (sum of rotor speeds), so the drag grows "
         "with the rotor speeds. Ko gives no number for lambda_1: we choose k_l = 0.4 1/s at hover (model lab 2). "
         "The wind pushes the drone through this term."),
        ("tau", "motor delay [s]", 0.01, 0.4, 0.01, "Assumption 0.05 s. Large = attitude control oscillates or fails."),
        ("rmax", "max rotor speed [rev/min]", 6000, 12000, 100,
         "Assumption 8000 rpm (about 2.5 x hover thrust). Thrust of each rotor = alpha_k r^2 (Ko Table 4)."),
    ],
    "current": [
        ("speed", "current speed [m/s]", 0, 1.5, 0.05, "Mean speed of the sea current. The FILTER does not know it."),
        ("dirTo", "current going TO [deg]", 0, 355, 5, "Sea convention: direction the water moves TO. 90 = toward East."),
        ("amp", "variation [m/s]", 0, 0.4, 0.02, "How much the current changes from place to place."),
        ("step", "CHANGE in a GNSS outage [% of speed]", 0, 100, 5,
         "Test of the assumption 'the current stays the same while the GNSS is off': 10 s after every FIRST GNSS "
         "loss since Restart the current changes suddenly by this share of its mean speed and stays changed "
         "(30 % of 0.3 m/s = 0.09 m/s). 0 = no change (default). The purple filter cannot see this change."),
        ("step_dir", "direction of that change [deg]", 0, 315, 45,
         "Measured from the direction of the current: 0 = it gets stronger, 180 = weaker, 90 = it turns right."),
    ],
    "wind": [
        ("speed", "wind at 10 m [m/s]", 0, 15, 0.5, "Grows with height (power law). The FILTER does not know it."),
        ("dirFrom", "wind coming FROM [deg]", 0, 355, 1, "Weather convention (opposite to the current!). 225 = from South-West."),
        ("gust", "sine gust [m/s] (old model)", 0, 5, 0.25, "Slow gust, period 60 s. Used only when both random "
         "gust models are OFF."),
        ("markov", "wind gusts: random, as model lab 2 and 3", 0, 1, "check",
         "ON (default): mean wind + random gusts, 15 % of the mean wind, each lasting about 10 s (first-order "
         "Gauss-Markov), exactly as model lab 2 and 3 (m2_world.GustyWind). Random numbers fixed by the noise "
         "seed. OFF: the old slow sine gust (row 'gust'). Not used when Dryden is ON."),
        ("dryden", "wind gusts: Dryden model (random)", 0, 1, "check",
         "OFF (default): the wind model as before (mean wind + the slow sine gust). ON: mean wind + random "
         "turbulence of the Dryden model (MIL-F-8785C, low altitude): strength about 15 % of the wind at 10 m, "
         "each gust lasts about 20 s at 10 m/s flight speed. Random numbers fixed by the noise seed."),
        ("step", "CHANGE in a GNSS outage [% of speed]", 0, 100, 5,
         "Test of the assumption 'the wind stays the same while the GNSS is off': 10 s after the FIRST GNSS loss "
         "since Restart the wind changes suddenly by this share of its mean speed and stays changed. "
         "0 = no change (default). The purple filter cannot see this change."),
        ("step_dir", "direction of that change [deg]", 0, 315, 45,
         "Measured from the direction the wind blows to: 0 = it gets stronger, 180 = weaker, 90 = it turns right."),
    ],
    "pilot_usv": [
        ("Ud", "target speed [m/s]", 0.3, 3.0, 0.1, "Speed the pilot holds on the search pattern."),
        ("lookahead", "LOS look-ahead [m]", 3, 50, 1, "Line-of-sight guidance: smaller = turns back to the line harder "
                                                      "(and the offset caused by the current gets smaller)."),
        ("calib", "calibration square at the start", 0, 1, "check",
         "ON (default): before the search path the vehicle flies a small square at the start point (north, then "
         "away from the partner's half, south, back), with GNSS. The four headings let the purple filter separate the "
         "current (fixed to the earth) from the model error b (fixed to the vehicle) before the long straight legs "
         "(4.8 km, the boat's first turn would come only after about 50 min). Applies at Restart."),
        ("calib_L", "calibration square side [m]", 20, 500, 10, "Side of the square. Applies at Restart."),
    ],
    "pilot_quad": [
        ("vmax", "max speed [m/s]", 2, 15, 0.5, "Maximum horizontal speed on the pattern. Faster = more tilt."),
        ("att", "attitude gain [x]", 0.2, 3.0, 0.1, "How hard the pilot keeps the attitude. Too low = sloppy; high + slow motors = oscillation."),
        ("yaw_track", "nose along the search leg", 0, 1, "check",
         "ON (default): the drone turns its nose along the leg it flies (30 deg/s), like a search drone with a "
         "forward camera. The turns let the purple filter separate a model error (fixed to the body) from the wind "
         "(fixed to the earth). OFF: nose stays to the north; then these two cannot be told apart."),
        ("calib", "calibration square at the start", 0, 1, "check",
         "ON (default): before the search path the vehicle flies a small square at the start point (north, then "
         "away from the partner's half, south, back), with GNSS. The four headings let the purple filter separate the "
         "wind (fixed to the earth) from the model error b (fixed to the vehicle) before the long straight legs "
         "(4.8 km, the boat's first turn would come only after about 50 min). Applies at Restart."),
        ("calib_L", "calibration square side [m]", 50, 1500, 50, "Side of the square. Applies at Restart."),
    ],
    "gyro": [
        ("rate", "rate [Hz]", 10, 100, 10, "Samples per second."),
        ("density", "noise density [deg/s/sqrtHz]", 0, 0.05, 0.001, "White noise. Noise per sample = density x sqrt(rate)."),
        ("b0", "turn-on bias b0 [deg/s]", 0, 1.0, 0.01, "Constant part, new at every start-up."),
        ("bsig", "bias drift sigma [deg/s]", 0, 0.2, 0.002, "Slowly wandering part (Gauss-Markov)."),
        ("bT", "bias drift time T [s]", 10, 1000, 10, "Correlation time of the wandering part."),
    ],
    "accel": [
        ("rate", "rate [Hz]", 10, 100, 10, "Samples per second."),
        ("density", "noise density [m/s2/sqrtHz]", 0, 0.02, 0.0002, "White noise. Noise per sample = density x sqrt(rate)."),
        ("b0", "turn-on bias b0 [m/s2]", 0, 0.5, 0.005, "Double integration of a bias b gives 0.5 b t^2 of position error."),
        ("bsig", "bias drift sigma [m/s2]", 0, 0.05, 0.0005, "Slowly wandering part (Gauss-Markov)."),
        ("bT", "bias drift time T [s]", 10, 1000, 10, "Correlation time of the wandering part."),
    ],
    "gnss": [
        ("rate", "rate [Hz]", 1, 10, 1, "Fixes per second."),
        ("sigma", "position white noise [m]", 0, 3, 0.05, "Fast jitter of each fix."),
        ("slow", "position slow error [m]", 0, 5, 0.1, "Correlated error (atmosphere, satellite geometry). Gauss-Markov."),
        ("slowT", "slow error time T [s]", 5, 600, 5, "How long the slow error stays similar."),
        ("vel", "velocity noise [m/s]", 0, 0.5, 0.005, "Doppler velocity over ground, white noise."),
        ("vfac", "vertical factor [x]", 1, 3, 0.1, "Vertical error / horizontal error (drone)."),
    ],
    "mag": [
        ("rate", "rate [Hz]", 5, 50, 5, "Heading measurements per second."),
        ("sigma", "white noise [deg]", 0, 5, 0.05, "Fast jitter of the heading."),
        ("b0", "hard-iron offset [deg]", 0, 10, 0.1, "Constant heading error from motors and metal on board."),
        ("slow", "slow error sigma [deg]", 0, 3, 0.05, "Wandering part (local field changes)."),
        ("slowT", "slow error time T [s]", 10, 600, 10, "Correlation time."),
    ],
    "baro": [
        ("rate", "rate [Hz]", 5, 50, 5, "Altitude readings per second (drone only)."),
        ("sigma", "white noise [m]", 0, 1, 0.01, "Fast jitter."),
        ("drift", "drift [m/sqrt(s)]", 0, 0.1, 0.002, "Random walk: weather changes the air pressure."),
        ("b0", "offset b0 [m]", 0, 5, 0.1, "Start offset."),
    ],
    "filter": [
        ("q_scale", "Q scale (trust IMU less) [x]", 0.01, 100, -1, "Multiplies the process noise Q. Larger = the filter "
                                                                  "trusts its prediction less and follows the measurements more."),
        ("r_scale", "R scale (trust sensors less) [x]", 0.01, 100, -1, "Multiplies the measurement noise R. Larger = "
                                                                      "smoother estimate, slower to correct."),
        ("slow_states", "slow sensor errors as states", 0, 1, "check", "ON: GNSS / compass slow errors are filter states "
                                                                       "(boat: 11 states). OFF: lumped into R as white noise "
                                                                       "(boat: 8 states, over-confident). Applies at Restart."),
        ("knows_sensors", "filter knows the sensor values", 0, 1, "check", "ON: the filter's datasheet = the sensor sliders. "
                                                                           "OFF: the filter keeps the ORIGINAL datasheet, so "
                                                                           "changing a sensor creates a mismatch (a wrong model)."),
        ("eskf", "error-state form (ESKF) for ALL filters", 0, 1, "check",
         "OFF (default): Total-state EKF for all filters (normal, model, model+flow, coop) on both agents. "
         "ON: Error-State KF (ESKF, Sola 2017) for ALL filters on both USV and UAV (minimal 3-DOF body attitude "
         "error with multiplicative quaternion injection and reset Jacobian). Applies at Restart."),
        ("model_on", "run the MODEL-BASED filter too (green)", 0, 1, "check",
         "ON: a second filter runs on the same sensor data: the normal EKF + a virtual vehicle (propeller speed -> "
         "thrust -> speed) whose velocity is used as a measurement once per second (Hegrenaes & Hallingstad 2011, "
         "with the adaptive rule R_model = R_base + alpha C_v). Drawn in GREEN in tabs 5 and 6 and compared in "
         "tabs 9, 10. Works with both EKF and ESKF. It assumes NO current / wind. Applies at Restart."),
        ("flow_on", "run the MODEL + CURRENT filter too (purple)", 0, 1, "check",
         "ON: a third filter: the same as green + the water current (boat) / wind (drone) as 2 more states + the "
         "model-error state b (2 states, fixed to the vehicle; Hegrenaes eq. 15, 17), which keeps a wrong model "
         "from being mistaken for a current. Drawn in PURPLE in tabs 7 and 8. Needs the model-based filter ON. "
         "Applies at Restart."),
        ("model_err", "TRUE model error (calibration error) [%]", 0, 30, 5,
         "How wrong the virtual vehicle is on purpose: damping / drag, added mass, inertia and the boat propeller "
         "coefficient are multiplied by 1 +- this value, with a random sign. The mass is weighed (at most 1 % "
         "wrong) and the drone's thrust coefficient comes from a hover (at most 2 %). The filters do NOT know "
         "these errors and never change the model in flight. Applies at Restart."),
        ("model_cal", "calibration uncertainty the filter assumes [%]", 0, 30, 1,
         "sqrt(R_base) of the model velocity measurement, as a fraction of the pilot's target speed (7 % of "
         "1.5 m/s = 0.10 m/s). Larger = trust the model less. Acts at once."),
        ("adaptive", "adaptive model trust", 0, 1, "check",
         "ON: R_model = R_base + C_v, where C_v is the running mean (about 10 s) of (GNSS velocity - model "
         "velocity)^2, per axis. A model that disagrees with GNSS is trusted less. Frozen without GNSS. "
         "OFF: R_model = R_base. Acts at once."),
        ("alpha", "adaptive trust: alpha", 0.0, 3.0, 0.1,
         "R_model = R_base + alpha C_v (model lab 2: 1.0). Larger = a model that disagreed with GNSS is trusted "
         "less. Acts at once."),
        ("beta", "adaptive trust: beta (memory)", 0.002, 0.2, 0.002,
         "C_v = (1 - beta) C_v + beta (V_gnss - V_model)^2 at every GNSS fix (model lab 2: 0.02 = about 10 s "
         "memory at 5 Hz). Acts at once."),
        ("deadzone", "dead zone in outage", 0, 1, "check",
         "Model lab 2 option (default OFF): without GNSS, model innovations smaller than the model's own "
         "uncertainty sigma_b are not used (they are noise of the model, not information). Acts at once."),
        ("gust", "wind-gust state (drone: purple, coop)", 0, 1, "check",
         "ON (default): the drone's purple and cooperative filters estimate the wind as slow mean + gust. The "
         "gust is a first-order Gauss-Markov state (Dryden-type shaping filter; Hegrenaes eq. 18 form), sigma = "
         "15 % of the estimated mean wind, correlation time 10 s. OFF: gusts are treated as white noise and the "
         "filter is over-confident in a GNSS outage. Applies at Restart."),
        ("merr", "model-error state b (purple, coop)", 0, 1, "check",
         "ON (model lab 2 default): the purple (and coop) filter has 2 more states b, a slowly changing model error "
         "fixed to the vehicle (Hegrenaes eq. 15, 17), so a wrong model is not taken for a current / wind. "
         "Applies at Restart."),
        ("coop_on", "run the COOPERATIVE filter too (teal)", 0, 1, "check",
         "ON: the OTHER vehicle (the drone for the boat, the boat for the drone) flies in the SAME run on its usual "
         "path (pilot on TRUTH, the parameters of this panel), and both vehicles get a fourth filter: the purple "
         "filter + a copy of the partner + the radio range (page Coop). Tabs 11 and 12 show both vehicles. "
         "Needs the model + current filter ON. The partner doubles the computing time. Applies at Restart."),
    ],
    "radio": [
        ("link_on", "radio link ON", 0, 1, "check",
         "OFF: the radio link between the two vehicles is switched off: no packets and no ranges. The "
         "cooperative filter then moves its copy of the partner with the last packet only, with growing "
         "uncertainty, and its own estimate behaves like the purple filter. Acts at once."),
        ("schmidt", "both without GNSS: range corrects positions only", 0, 1, "check",
         "ON (default): when NEITHER vehicle has GNSS the range only observes relative quantities, so it "
         "corrects only the two positions and the range offset; wind / current / model errors keep their "
         "learned values (Schmidt-Kalman 'consider' update, Joseph form). OFF: the range updates every state. "
         "Acts at once."),
        ("schmidt_all", "... and also when a vehicle has GNSS", 0, 1, "check",
         "ON (default): the range corrects only the positions and the range offset in EVERY case, also when "
         "one or both vehicles have GNSS (conservative consider-update; wind / current / model errors are then "
         "learned only from the vehicle's own GNSS and model). OFF: when a vehicle has GNSS the range updates "
         "every state (version 13). Needs the box above ON. Acts at once."),
        ("range_on", "coop filter uses the radio range", 0, 1, "check",
         "OFF: the cooperative filter ignores the range; it must then give exactly the purple result (check). "
         "Acts at once."),
        ("adaptive", "adaptive range trust (thesis rule)", 0, 1, "check",
         "ON: R_range = sigma^2 + alpha C, C = running mean of (range - offset - distance of the two GNSS "
         "positions)^2, learnt while BOTH vehicles have GNSS, frozen otherwise. Acts at once."),
        ("sigma_r", "range noise sigma [m]", 0.5, 20.0, 0.5,
         "Random error of one radio range (WiFi RTT, about 3 m). The filter assumes the same value. Acts at once."),
        ("bias_r", "range offset (true) [m]", 0.0, 10.0, 0.2,
         "Constant error of the radio range (about 2.8 m for WiFi RTT). The filter does not know it and estimates "
         "it (one state). Acts at once."),
        ("outlier_p", "large range errors [% of ranges]", 0.0, 10.0, 0.5,
         "Share of ranges with a large error (up to +-20 m, e.g. a reflection). The filter rejects ranges more "
         "than 3 sigma away. Acts at once."),
        ("max_range", "radio range [km]", 0.5, 10.0, 0.5,
         "Farther apart than this: no packet and no range. Acts at once."),
        ("loss", "lost packets [%]", 0.0, 50.0, 5.0, "Share of the 1-per-second packets that are lost. Acts at once."),
    ],
}

SENSOR_GROUPS = ["gyro", "accel", "gnss", "mag", "baro"]
SENSOR_NAMES = {"gyro": "Gyroscope", "accel": "Accelerometer", "gnss": "GNSS", "mag": "Magnetometer (compass)",
                "baro": "Barometer"}


def default_config():
    return copy.deepcopy(CONFIG_DEFAULTS)


def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def load_config(path):
    cfg = default_config()
    with open(path, encoding="utf-8") as f:
        new = json.load(f)
    for g, d in new.items():
        if g in cfg:
            for k, v in d.items():
                if k in cfg[g]:
                    cfg[g][k] = v
    return cfg


def env_group(vehicle):
    return "current" if vehicle == "usv" else "wind"


def pilot_group(vehicle):
    return "pilot_usv" if vehicle == "usv" else "pilot_quad"


# ====================================================================== engine
DYN_KEYS = {"usv": ("t", "sog", "stw", "crab", "Tp", "Ts", "r"),
            "quad": ("t", "sog", "air", "roll", "pitch", "T0", "T1", "T2", "T3", "alt")}


class Engine:
    """FilterWorld + live parameters + extra logs for the views."""
    LOG_DT = 0.1
    TRAIL_DT = 0.5

    def __init__(self, cfg, vehicle="usv", seed=1, pilot_mode="estimate", env_on=True, ideal=False, steer="normal",
                 partner_of=None, coop=None, wp=None):
        """The run has the normal filter (EKF or ESKF, cfg["filter"]["eskf"]) and, with the EKF and
        cfg["filter"]["model_on"], also the MODEL-BASED EKF on the same sensor data (model_world.ModelWorld).
        steer = "normal" / "model": which estimate the pilot uses when pilot_mode = "estimate"."""
        self.cfg = cfg
        self.vehicle = vehicle
        self.seed = seed
        self.ideal = ideal
        self.steer = steer
        # cooperative filter: the PARTNER (the other vehicle, an Engine of its own, pilot on TRUTH) and the radio.
        # partner_of = the main Engine when this Engine IS the partner (it has no partner of its own).
        self.is_partner = partner_of is not None
        self.ccfg = partner_of.ccfg if self.is_partner else (coop or CoopSettings())
        # cooperative tabs (studio_coop.CoopPair): this Engine always runs the coop filter (coop = the radio
        # settings shared with the other vehicle) and flies its own path wp (lab-3 lawnmower)
        self.pair_coop = coop
        self._wp_given = wp                    # None: the 5 x 5 km search path of the vehicle (set in _build)
        self.wp = wp if wp is not None else STUDIO_PATHS[vehicle]
        self.partner, self.radio = None, None
        self._build(pilot_mode, env_on)

    def filter_type(self):
        return "eskf" if self.cfg["filter"].get("eskf", 0) else "ekf"

    def wants_model(self):
        return bool(self.cfg["filter"].get("model_on", 1))

    def wants_flow(self):
        return self.wants_model() and bool(self.cfg["filter"].get("flow_on", 1))

    def wants_coop(self):
        return self.wants_flow() and (self.pair_coop is not None or bool(self.cfg["filter"].get("coop_on", 0)))

    @property
    def has_model(self):
        return isinstance(self.W, ModelWorld)

    @property
    def has_flow(self):
        return self.has_model and self.W.third

    @property
    def has_coop(self):
        return self.has_flow and getattr(self.W, "kfo", None) is not None

    def has(self, which):
        return which == "normal" or (which == "model" and self.has_model) or (which == "current" and self.has_flow) \
            or (which == "coop" and self.has_coop)

    # ------------------------------------------------------------ build / reset
    def _new_settings(self):
        st = FilterSettings() if self.vehicle == "usv" else QuadFilterSettings()
        st.model_slow_errors = bool(self.cfg["filter"]["slow_states"])
        return st

    def _build(self, pilot_mode, env_on):
        self.partner, self.radio = None, None          # a new partner is built at the end (_build_partner)
        self.wp = self._wp_given if self._wp_given is not None else STUDIO_PATHS[self.vehicle]   # also after a switch
        pc = self.cfg["pilot_usv" if self.vehicle == "usv" else "pilot_quad"]
        if self._wp_given is None and pc.get("calib", 0):
            self.wp = with_calibration(self.wp, self.vehicle, float(pc.get("calib_L", 100.0)))
        if self.wants_model():
            self.W = ModelWorld(seed=self.seed, settings=self._new_settings(), pilot_mode=pilot_mode,
                                current_on=env_on, vehicle=self.vehicle, filter_type=self.filter_type(),
                                model_error=self.cfg["filter"].get("model_err", 10.0) / 100.0,
                                steer=self._valid_steer(self.steer), third=self.wants_flow(),
                                coop=self.ccfg if self.wants_coop() else None, wp=self.wp, drone="ko")
        else:
            self.W = FilterWorld(seed=self.seed, settings=self._new_settings(), pilot_mode=pilot_mode,
                                 current_on=env_on, vehicle=self.vehicle, filter_type=self.filter_type(), drone="ko",
                                 wp=self.wp)
        self.apply_all()
        if self.has_model:
            self.W.reset()                   # virtual vehicle from the parameters just applied
            self.apply_pilot()
        self.set_ideal(self.ideal)
        self._clear_logs()
        self._build_partner()

    def _valid_steer(self, s):
        ok = {"model": self.wants_model(), "current": self.wants_flow(), "coop": self.wants_coop()}
        return s if ok.get(s, False) else "normal"

    def _build_partner(self):
        """Cooperative filter: the other vehicle on its own standard path (pilot on TRUTH, same parameters,
        same seed) and the radio between the two (studio_coop.RadioLink)."""
        self.partner, self.radio = None, None
        if self.is_partner or self.pair_coop is not None or not self.has_coop:
            return
        from studio_coop import RadioLink
        self.partner = Engine(self.cfg, "quad" if self.vehicle == "usv" else "usv", seed=self.seed,
                              pilot_mode="truth", env_on=self.W.current_on, ideal=self.ideal, partner_of=self)
        self.radio = RadioLink(self, self.partner, self.ccfg, self.seed)

    def partner_name(self):
        return "drone" if self.vehicle == "usv" else "boat"

    def set_current(self, on):
        self.W.set_current(on)
        if self.partner is not None:
            self.partner.W.set_current(on)

    def set_gnss(self, on, who="own"):
        """who: "own" (this vehicle), "partner" or "both"."""
        if who in ("own", "both"):
            self.W.set_gnss(on)
        if who in ("partner", "both") and self.partner is not None:
            self.partner.W.set_gnss(on)

    def start_outage(self, duration, who="own"):
        if who in ("own", "both"):
            self.W.start_timed_outage(duration)
        if who in ("partner", "both") and self.partner is not None:
            self.partner.W.start_timed_outage(duration)

    def set_pilot(self, choice):
        """choice: "estimate" (normal filter), "model" (model-based), "current" (model + current),
        "coop" (cooperative) or "truth"."""
        self.steer = choice if choice in ("model", "current", "coop") and self.has(choice) else "normal"
        if self.has_model:
            self.W.set_steer(self.steer)
        self.W.set_pilot("truth" if choice == "truth" else "estimate")

    def pilot_choice(self):
        if self.W.pilot_mode == "truth":
            return "truth"
        if self.has_model and self.W.steer in ("model", "current", "coop"):
            return self.W.steer
        return "estimate"

    def set_vehicle(self, vehicle):
        if vehicle == self.vehicle:
            return
        W = self.W
        self.vehicle = vehicle
        self._build(W.pilot_mode, W.current_on)

    def reset(self, new_seed=None):
        if new_seed is not None:
            self.seed = new_seed
        if self.wants_model() != self.has_model or self.wants_flow() != self.has_flow or \
                (self.wants_coop() != self.has_coop and not self.is_partner):            # a filter switched on/off
            W = self.W
            self._build(W.pilot_mode, W.current_on)
            return
        self.W.settings.model_slow_errors = bool(self.cfg["filter"]["slow_states"])
        self.W.filter_type = self.filter_type()
        if self.has_model:
            self.W.set_model_error(self.cfg["filter"].get("model_err", 10.0) / 100.0)
        self.W.reset(new_seed=new_seed)
        self.apply_pilot()
        self.apply_env()                         # Dryden gusts follow the noise seed
        self._clear_logs()
        if self.partner is not None:             # the partner and the radio start again too (same seed)
            self.partner.reset(new_seed=new_seed)
            self.radio.restart(self.seed)

    def _clear_logs(self):
        self.dyn = {k: deque(maxlen=3000) for k in DYN_KEYS[self.vehicle]}
        self.trail_true, self.trail_est, self.trail_on, self.trail_model, self.trail_flow = [], [], [], [], []
        self.trail_coop = []
        self.next_log = 0.0
        self.next_trail = 0.0
        self.fail = None

    # ------------------------------------------------------------ apply parameters (live)
    def apply_all(self):
        self.apply_dynamics(); self.apply_env(); self.apply_pilot(); self.apply_sensors(); self.apply_filter()
        self.apply_radio()
        if getattr(self, "partner", None) is not None:
            self.partner.apply_all()

    def apply_radio(self):
        r, c = self.cfg.get("radio", CONFIG_DEFAULTS["radio"]), self.ccfg
        c.range_on, c.adaptive = bool(r["range_on"]), bool(r["adaptive"])
        c.link_on = bool(r.get("link_on", 1))
        c.range_schmidt = bool(r.get("schmidt", 1))
        c.schmidt_all = bool(r.get("schmidt_all", 1))
        c.sigma_r, c.bias_r = float(r["sigma_r"]), float(r["bias_r"])
        c.outlier_p, c.max_range, c.loss = r["outlier_p"] / 100.0, r["max_range"] * 1000.0, r["loss"] / 100.0

    def apply(self, group):
        """Called by the panel after one parameter changed."""
        if group == "radio":
            self.apply_radio()
            return
        if self.partner is not None:             # the partner uses the same panel parameters
            self.partner.apply(group)
        if group in ("usv", "quad"):
            self.apply_dynamics()
        elif group in ("current", "wind"):
            self.apply_env()
        elif group.startswith("pilot"):
            self.apply_pilot()
        elif group in SENSOR_GROUPS:
            self.apply_sensors()
        elif group == "filter":
            self.apply_sensors()            # 'knows_sensors' changes the filter datasheet
            self.apply_filter()

    def apply_dynamics(self):
        W = self.W
        if self.vehicle == "usv":
            p = self.cfg["usv"]
            W.usv = USV3DOF(USVParams(
                m=p["m"], Iz=p["Iz"], Xudot=-p["Xa"], Yvdot=-p["Ya"], Nrdot=-p["Na"],
                Xu=-p["Xu"], Xuu=-p["Xuu"], Yv=-p["Yv"], Nr=-p["Nr"],
                T_max_fwd=p["Tmax"], l_thr=p["l"], tau_thr=p["tau"], munk_moment=bool(p["munk"])))
            W.pilot.usv = W.usv
        else:
            p = self.cfg["quad"]
            # Ko et al. (2019): thrust / torque coefficients of Table 4 stay as in the paper (ko_quad.KoParams)
            W.quad = KoQuad(KoParams(m=p["m"], J=np.diag([p["Ixx"], p["Iyy"], p["Izz"]]), arm=p["arm"],
                                     kl_hover=p["kl"], tau_m=p["tau"], r_max=p["rmax"]))
            W.pilot.quad = W.quad
            self._tune_quad()

    def _tune_quad(self):
        """Attitude gains scale with the inertia (ko_quad.scaled_controller_gains, as model lab 2), times the
        user's gain factor."""
        c, p, g = self.W.pilot, self.cfg["quad"], self.cfg["pilot_quad"]["att"]
        s = np.array([p["Ixx"] / 0.03, p["Iyy"] / 0.03, p["Izz"] / 0.055])
        c.K_R = np.array([5.0, 5.0, 1.0]) * s * g
        c.K_w = np.array([0.6, 0.6, 0.38]) * s * np.sqrt(g)

    def motor_thrust(self):
        """Thrust of the 4 rotors [N] (Ko: alpha_k r_k^2) and the largest possible thrust per rotor."""
        q, x = self.W.quad, self.W.x
        return q.p.alpha * x[13:17] ** 2, q.f_max

    def apply_env(self):
        W = self.W
        if self.vehicle == "usv":
            c = self.cfg["current"]
            d = c["dirTo"] * DEG
            W.current_field.mean = c["speed"] * np.array([np.cos(d), np.sin(d)])
            W.current_field.amp = c["amp"]
            base, mean, o = W.current_field, W.current_field.mean, c
        else:
            w = self.cfg["wind"]
            d = w["dirFrom"] * DEG
            W.current_field.w10 = -w["speed"] * np.array([np.cos(d), np.sin(d)])   # blows toward dirFrom + 180
            base, o = W.current_field, w
            if not w.get("dryden", 0) and w.get("markov", 0) and w["speed"] > 0:
                # random gusts exactly as model lab 2 and 3 (m2_world.GustyWind), same mean wind as the panel
                key = (float(w["speed"]), float(w["dirFrom"]), int(W.seed))
                if getattr(self, "_gw_key", None) != key:
                    self._gw = GustyWind(key[0], seed=key[2])
                    self._gw.w10 = W.current_field.w10.copy()
                    self._gw_key = key
                base = self._gw
                W.current_field.gust_amp = 0.0           # the pictures draw current_field: no sine gust now
            elif w.get("dryden", 0) and w["speed"] > 0:
                # option: Dryden turbulence instead of the slow sine gust (same mean wind). Built once per setting.
                key = (float(w["speed"]), float(w["dirFrom"]), int(W.seed), float(self.cfg["pilot_quad"]["vmax"]))
                if getattr(self, "_dry_key", None) != key:
                    self._dry = DrydenWind(key[0], seed=key[2], airspeed=key[3], direction=W.current_field.w10)
                    self._dry_key = key
                base = self._dry
                W.current_field.gust_amp = 0.0           # the pictures draw current_field: no sine gust now
            else:
                W.current_field.gust_amp = w["gust"]
            mean = W.current_field.w10 * (50.0 / 10.0) ** W.current_field.alpha     # mean wind at 50 m
        # option: the current / wind changes 10 s after the first GNSS loss (FlowChange keeps its state)
        frac, a = float(o.get("step", 0.0)) / 100.0, float(o.get("step_dir", 0.0)) * DEG
        delta = frac * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.asarray(mean, float)[:2]
        old = getattr(W, "flow_wrap", None)
        if frac > 0:
            if isinstance(old, FlowChange):
                old.base, old.delta = base, delta
            else:
                W.flow_wrap = FlowChange(base, delta, delay=10.0, ramp=0.0)
        else:
            W.flow_wrap = base if base is not W.current_field else None
        W.set_current(W.current_on)

    def flow_change(self):
        """(delta N, delta E, time it starts or None) of the 'change in a GNSS outage' option, or None if off."""
        fw = getattr(self.W, "flow_wrap", None)
        return (fw.delta[0], fw.delta[1], fw.t_on) if isinstance(fw, FlowChange) else None

    def apply_pilot(self):
        W = self.W
        if self.vehicle == "usv":
            p = self.cfg["pilot_usv"]
            W.pilot.U_d, W.pilot.Delta = p["Ud"], p["lookahead"]
        else:
            W.pilot.v_max = self.cfg["pilot_quad"]["vmax"]
            W.pilot.follow = bool(self.cfg["pilot_quad"].get("yaw_track", 1))
            if not W.pilot.follow:
                W.pilot.yaw_d = 0.0
            W.pilot.quad = W.quad
            self._tune_quad()

    @staticmethod
    def _rate(s, rate, t):
        if abs(s.rate - rate) > 1e-9:
            s.set_rate(rate, t)

    def apply_sensors(self):
        W, c = self.W, self.cfg
        S, t = W.suite, W.t
        g, a, n, m = c["gyro"], c["accel"], c["gnss"], c["mag"]
        self._rate(S["gyro"], g["rate"], t)
        S["gyro"].density = g["density"] * DEG
        S["gyro"].bias.b0, S["gyro"].bias.sigma, S["gyro"].bias.T = g["b0"] * DEG, g["bsig"] * DEG, g["bT"]
        self._rate(S["accel"], a["rate"], t)
        S["accel"].density = a["density"]
        S["accel"].bias.b0, S["accel"].bias.sigma, S["accel"].bias.T = a["b0"], a["bsig"], a["bT"]
        for k in ("gnss_pos", "gnss_vel"):
            self._rate(S[k], n["rate"], t)
            S[k].axis_scale[2] = n["vfac"]
        S["gnss_pos"].sigma = n["sigma"]
        S["gnss_pos"].bias.sigma, S["gnss_pos"].bias.T = n["slow"], n["slowT"]
        S["gnss_vel"].sigma = n["vel"]
        self._rate(S["mag"], m["rate"], t)
        S["mag"].sigma = m["sigma"] * DEG
        S["mag"].bias.b0, S["mag"].bias.sigma, S["mag"].bias.T = m["b0"] * DEG, m["slow"] * DEG, m["slowT"]
        if "baro" in S:
            b = c["baro"]
            self._rate(S["baro"], b["rate"], t)
            S["baro"].sigma, S["baro"].bias.sigma, S["baro"].bias.b0 = b["sigma"], b["drift"], b["b0"]
        # the filter's datasheet
        st = W.settings
        if c["filter"]["knows_sensors"]:
            st.gyro_density, st.gyro_b0 = g["density"] * DEG, g["b0"] * DEG
            st.gyro_bsig, st.gyro_bT = g["bsig"] * DEG, g["bT"]
            st.accel_density, st.accel_b0 = a["density"], a["b0"]
            st.accel_bsig, st.accel_bT = a["bsig"], a["bT"]
            st.gnss_pos_sigma, st.gnss_slow_sigma, st.gnss_slow_T = n["sigma"], n["slow"], n["slowT"]
            st.gnss_vel_sigma = n["vel"]
            st.mag_sigma, st.mag_b0 = m["sigma"] * DEG, m["b0"] * DEG
            st.mag_slow_sigma, st.mag_slow_T = m["slow"] * DEG, m["slowT"]
            if self.vehicle == "quad":
                st.gnss_axis_scale = np.array([1.0, 1.0, n["vfac"]])
                st.baro_sigma, st.baro_rw = c["baro"]["sigma"], c["baro"]["drift"]
        else:                                    # back to the original datasheet
            ref = FilterSettings() if self.vehicle == "usv" else QuadFilterSettings()
            for k, v in vars(ref).items():
                if k not in ("q_scale", "r_scale", "model_slow_errors"):
                    setattr(st, k, copy.deepcopy(v))

    def apply_filter(self):
        f = self.cfg["filter"]
        self.W.settings.q_scale = f["q_scale"]
        self.W.settings.r_scale = f["r_scale"]
        if self.has_model:                       # shared by the model filters: acts at once
            self.W.aid_used.cruise = (self.cfg["pilot_usv"]["Ud"] if self.vehicle == "usv"
                                      else self.cfg["pilot_quad"]["vmax"])
            self.W.aid_used.calib = f.get("model_cal", 7.0) / 100.0
            self.W.aid_used.adaptive = bool(f.get("adaptive", 1))
            self.W.aid_used.alpha = float(f.get("alpha", 1.0))
            self.W.aid_used.beta = float(f.get("beta", 0.02))
            self.W.aid_used.deadzone = bool(f.get("deadzone", 0))
            self.W.aid_used.merr_state = bool(f.get("merr", 1))          # used when the filters are built
            self.W.aid_used.gust_state = bool(f.get("gust", 1)) and self.vehicle == "quad"
            self.ccfg.partner_gust = bool(f.get("gust", 1))             # gust states in the copy of a drone partner

    def set_ideal(self, on):
        self.ideal = bool(on)
        for s in self.W.suite.values():
            s.ideal = self.ideal
        if getattr(self, "partner", None) is not None:
            self.partner.set_ideal(on)

    # ------------------------------------------------------------ run
    def advance(self, sim_dt):
        W = self.W
        end = W.t + sim_dt
        while W.t < end - 1e-9 and self.fail is None:
            step = min(end - W.t, max(min(self.next_log, self.next_trail) - W.t, 0.01))
            self.move(step)
            if W.t + 1e-9 >= self.next_log:
                self.next_log = W.t + self.LOG_DT
                self._log_dyn()
            if W.t + 1e-9 >= self.next_trail:
                self.next_trail = W.t + self.TRAIL_DT
                self.trail_true.append(self.true_enu())
                self.trail_est.append(self.est_enu())
                self.trail_on.append(W.gnss_on)
                self.trail_model.append(self.model_enu())
                self.trail_flow.append(self.est_enu("current") if self.has_flow else (np.nan,) * 3)
                self.trail_coop.append(self.est_enu("coop") if self.has_coop else (np.nan,) * 3)
                if len(self.trail_true) > 6000:
                    for L in (self.trail_true, self.trail_est, self.trail_on, self.trail_model, self.trail_flow,
                              self.trail_coop):
                        del L[:1000]
            x = W.x
            if not np.all(np.isfinite(x)):
                self.fail = "The simulation became UNSTABLE. Change a parameter and press Restart."
            elif self.vehicle == "quad" and x[2] >= 0:
                self.fail = "The drone HIT THE WATER (not enough thrust, or attitude lost). Press Restart."
            elif self.vehicle == "usv" and (abs(x[3]) > 60 or abs(x[5]) > 30):
                self.fail = "The boat became UNSTABLE. Change a parameter and press Restart."
            elif self.partner is not None:
                p = self.partner.W.x
                if not np.all(np.isfinite(p)) or (self.partner.vehicle == "quad" and p[2] >= 0):
                    self.fail = f"The PARTNER ({self.partner_name()}) became unstable. Change a parameter and press Restart."

    def move(self, sim_dt):
        """Move the simulation by sim_dt seconds. Without a partner this is W.advance(sim_dt), as before.
        With the cooperative filter the partner moves in the same steps and the radio ticks exactly every
        1 / rate seconds of simulated time (studio_coop.RadioLink), whatever the size of sim_dt."""
        if self.partner is None:
            self.W.advance(sim_dt)
            return
        W, P, R = self.W, self.partner.W, self.radio
        target = W.t + sim_dt
        step = 1.0 / self.ccfg.rate
        while W.t < target - 1e-9:
            t_radio = (R._k + 1) * step
            h = min(t_radio, target) - W.t
            W.advance(h)
            self.partner.advance(h)             # with its own trails and logs (tabs 11, 12)
            if W.t >= t_radio - 1e-9:
                R._k += 1
                R.t = W.t
                R._radio(step)

    def _log_dyn(self):
        W, x, d = self.W, self.W.x, self.dyn
        d["t"].append(W.t)
        if self.vehicle == "usv":
            R = rot2d(x[2])
            vg = R @ x[3:5]
            uc, vc = R.T @ W.current(x[0], x[1], W.t)
            sog = float(np.hypot(*vg))
            crab = wrap_angle(np.arctan2(vg[1], vg[0]) - x[2]) / DEG if sog > 0.05 else 0.0
            for k, v in (("sog", sog), ("stw", np.hypot(x[3] - uc, x[4] - vc)), ("crab", crab),
                         ("Tp", x[6]), ("Ts", x[7]), ("r", x[5] / DEG)):
                d[k].append(float(v))
        else:
            Wv = W.current(x[0:3], W.t)
            roll, pitch, _ = quat_to_euler(x[6:10])
            f = self.motor_thrust()[0]
            for k, v in (("sog", np.hypot(x[3], x[4])), ("air", np.hypot(x[3] - Wv[0], x[4] - Wv[1])),
                         ("roll", roll / DEG), ("pitch", pitch / DEG), ("T0", f[0]), ("T1", f[1]),
                         ("T2", f[2]), ("T3", f[3]), ("alt", -x[2])):
                d[k].append(float(v))

    # ------------------------------------------------------------ read-out
    def true_ned(self):
        x = self.W.x
        return np.array([x[0], x[1], x[2]]) if self.vehicle == "quad" else np.array([x[0], x[1], 0.0])

    # ------------------------------------------------------------ one of the two filters
    # which = "normal" (EKF/ESKF, tabs 3, 4), "model" (model-based EKF, tabs 5, 6),
    #         "current" (model-based EKF + current/wind, tabs 7, 8), "coop" (cooperative EKF, tabs 11, 12)
    def kf(self, which="normal"):
        if which == "model" and self.has_model:
            return self.W.kfm
        if which == "current" and self.has_flow:
            return self.W.kfc
        if which == "coop" and self.has_coop:
            return self.W.kfo
        return self.W.kf

    def hist(self, which="normal"):
        if which == "model" and self.has_model:
            return self.W.hm
        if which == "current" and self.has_flow:
            return self.W.hc
        if which == "coop" and self.has_coop:
            return self.W.ho
        return self.W.hist

    def trail_est_of(self, which="normal"):
        return {"model": self.trail_model, "current": self.trail_flow, "coop": self.trail_coop}.get(which, self.trail_est)

    def est_ned(self, which="normal"):
        if which == "model":
            p = self.model_ned()
            return self.true_ned() if not np.all(np.isfinite(p)) else p
        if which in ("current", "coop"):
            k = self.kf(which) if self.has(which) else None
            if k is None or not k.ready:
                return self.true_ned()
            return k.p.copy() if self.vehicle == "quad" else np.array([k.x[0], k.x[1], 0.0])
        kf = self.W.kf
        if not kf.ready:
            return self.true_ned()
        return kf.p.copy() if self.vehicle == "quad" else np.array([kf.x[0], kf.x[1], 0.0])

    def model_ned(self):
        """Position of the model-based filter (NaN when it does not run)."""
        if not self.has_model or not self.W.kfm.ready:
            return np.full(3, np.nan)
        k = self.W.kfm
        return k.p.copy() if self.vehicle == "quad" else np.array([k.x[0], k.x[1], 0.0])

    def model_enu(self):
        n = self.model_ned()
        return (n[1], n[0], -n[2])

    def true_enu(self):
        n = self.true_ned()
        return (n[1], n[0], -n[2])

    def est_enu(self, which="normal"):
        n = self.est_ned(which)
        return (n[1], n[0], -n[2])

    def env_vector(self):
        """Current (boat) or wind (drone) at the vehicle, North-East [m/s]."""
        W, x = self.W, self.W.x
        if self.vehicle == "usv":
            return np.asarray(W.current(x[0], x[1], W.t))[:2]
        return np.asarray(W.current(x[0:3], W.t))[:2]

    def ground_velocity(self):
        x = self.W.x
        return rot2d(x[2]) @ x[3:5] if self.vehicle == "usv" else x[3:5].copy()

    def summary(self, which="normal"):
        """Numbers for the status bar and the HUDs (filter `which`)."""
        W, kf = self.W, self.kf(which)
        tp, ep = self.true_ned(), self.est_ned(which)
        P = kf.P if kf.ready else np.zeros((2, 2))
        out_m = {}
        if self.has_model and W.kfm.ready:
            mp, Pm = self.model_ned(), W.kfm.P
            out_m = dict(err_m=float(np.hypot(*(mp[:2] - tp[:2]))),
                         drms2_m=float(2 * np.sqrt(max(Pm[0, 0] + Pm[1, 1], 0.0))),
                         xte_m=W.xte(mp[0], mp[1]))
        if self.has_model:
            cpu = W.cpu[{"model": "second", "current": "third", "coop": "coop"}.get(which, "normal")] / max(W.n_steps, 1)
        else:
            cpu = W.cpu_filter / max(W.n_filter_steps, 1)
        return dict(**out_m, t=W.t, err=float(np.hypot(*(ep[:2] - tp[:2]))), kind=self.filter_name(which),
                    cpu=1e6 * cpu,
                    drms2=float(2 * np.sqrt(max(P[0, 0] + P[1, 1], 0.0))),
                    xte=W.xte(tp[0], tp[1]),
                    xte_est=W.xte(ep[0], ep[1]))

    def filter_name(self, which="normal"):
        is_eskf = (self.W.filter_type == "eskf")
        tag = "ESKF" if is_eskf else "EKF"
        st_lbl = "error states" if is_eskf else "states"
        if which == "model":
            return f"MODEL-BASED {tag} ({self.W.kfm.nx} {st_lbl})" if self.has_model else "model-based filter OFF"
        if which == "current":
            env = "CURRENT" if self.vehicle == "usv" else "WIND"
            return f"MODEL + {env} {tag} ({self.W.kfc.nx} {st_lbl})" if self.has_flow else "model + current filter OFF"
        if which == "coop":
            return f"COOP {tag} ({self.W.kfo.nx} {st_lbl})" if self.has_coop else "cooperative filter OFF"
        kf = self.W.kf
        return f"{tag} ({kf.nx} {st_lbl})"

    def planned_path_enu(self):
        wp = self.wp or (USV_WP if self.vehicle == "usv" else QUAD_WP)
        return np.array([[p[1], p[0], (-p[2] if len(p) > 2 else 0.0)] for p in wp])


# ====================================================================== experiments
def _outage_run(cfg, vehicle, seed, dur, t_start, pilot_mode, env_on, after, steer, ref, lost="own"):
    """One run with one GNSS outage. Returns (engine, metrics of the normal filter, metrics of the model filter).
    dur = 0 means NO outage: GNSS stays on and the "outage" numbers are taken over the window
    t_start .. t_start + after (accuracy with GNSS).
    lost = "own" (this vehicle loses GNSS) or "both" (the partner of the cooperative filter too).
    E.move() = W.advance() without the cooperative filter (the same numbers as before it existed)."""
    E = Engine(copy.deepcopy(cfg), vehicle, seed=seed, pilot_mode=pilot_mode, env_on=env_on, steer=steer)
    W = E.W
    E.move(t_start)
    if dur > 0:
        E.start_outage(dur, lost)
    E.move(dur + after)
    a0, a1 = t_start + dur, t_start + dur + after
    w = min(after, dur)
    sm_out = smoothness(W, t_start, t_start + dur)
    sm_aft = smoothness(W, a0, a1)
    sm_end = smoothness(W, a0 - w, a0) if w > 0 else dict(J=np.nan, jmax=np.nan)
    sm_ref = smoothness(ref, a0, a1)                         # same window, same seed, no outage
    true = dict(xte_max=float(np.nanmax([sm_out["xte_max"], sm_aft["xte_max"]])), J_after=sm_aft["J"],
                jmax_after=sm_aft["jmax"], J_ref=sm_ref["J"], jmax_ref=sm_ref["jmax"],
                J_end=sm_end["J"] * after / w if w > 0 else np.nan, jmax_end=sm_end["jmax"])
    t_hi = a0 if dur > 0 else a1                             # end of the measured window

    def metrics(h, eN, eE, sN, sE, xte_est):
        t = h["t"][:len(eN)]
        err = np.hypot(eN - h["pN"][:len(eN)], eE - h["pE"][:len(eN)])
        r2 = 2 * np.hypot(sN, sE)
        out = (t > t_start) & (t <= t_hi + 1e-6)
        if dur > 0:
            # only samples with the GNSS still OFF. The sample logged at t = t_start + dur already contains the
            # first GNSS fix after the return (error back to about 1 m): before this fix, "end_err", "end_2drms",
            # "inside" and the two "xte" numbers were taken from that sample, i.e. AFTER the correction.
            out &= h["gnss"][:len(eN)] < 0.5
        j = np.flatnonzero(out)[-1] if out.any() else len(t) - 1
        on = (t > max(10.0, t_start - 60)) & (t <= t_start)
        g = gorska_jerk(t, eN, eE, a0, a1)
        # jump of the ESTIMATE when the GNSS returns [m]: how far the estimated position moved in the first
        # second with GNSS, beyond what the vehicle really moved in that second (= change of the error vector)
        jump = np.nan
        if dur > 0 and out.any():
            j1 = min(int(np.searchsorted(t, t[j] + 1.0 - 1e-6)), len(t) - 1)
            jump = float(np.hypot((eN[j1] - eN[j]) - (h["pN"][j1] - h["pN"][j]),
                                  (eE[j1] - eE[j]) - (h["pE"][j1] - h["pE"][j])))
        return dict(jump_m=jump, rmse_on=float(np.sqrt(np.mean(err[on] ** 2))) if on.any() else np.nan,
                    max_err=float(err[out].max()) if out.any() else np.nan, end_err=float(err[j]),
                    end_2drms=float(r2[j]), inside=float(err[j] <= r2[j]),
                    xte_end=float(h["xte"][j]), xte_est_end=float(xte_est[j]), Jest=g[0], jest=g[1])

    h = W.hist.arrays()
    true["Jest_true"] = gorska_jerk(h["t"], h["pN"], h["pE"], a0, a1)[0]
    mn = metrics(h, h["eN"], h["eE"], h["sN"], h["sE"], h["xte_est"])
    mn.update(true)
    if isinstance(W, ModelWorld):
        mn["cpu_us"] = 1e6 * W.cpu["normal"] / max(W.n_steps, 1)
        hm = W.hm.arrays()
        n = len(hm["t"])
        mm = metrics({k: v[:n] for k, v in h.items()}, hm["eN"], hm["eE"], hm["sN"], hm["sE"], hm["xte_est"])
        mm.update(true, cpu_us=1e6 * W.cpu["second"] / max(W.n_steps, 1))
        mc = None
        if W.third:
            hc = W.hc.arrays()
            n = len(hc["t"])
            mc = metrics({k: v[:n] for k, v in h.items()}, hc["eN"], hc["eE"], hc["sN"], hc["sE"], hc["xte_est"])
            mc.update(true, cpu_us=1e6 * W.cpu["third"] / max(W.n_steps, 1))
        mo = None
        if E.has_coop:
            ho = W.ho.arrays()
            n = len(ho["t"])
            mo = metrics({k: v[:n] for k, v in h.items()}, ho["eN"], ho["eE"], ho["sN"], ho["sE"], ho["xte_est"])
            mo.update(true, cpu_us=1e6 * W.cpu["coop"] / max(W.n_steps, 1))
    else:
        mn["cpu_us"] = 1e6 * W.cpu_filter / max(W.n_filter_steps, 1)
        mm = mc = mo = None
    return E, mn, mm, mc, mo


METHODS = ("normal", "model", "current", "coop")


def _rows_of(E, dur, seed, st, single, mets):
    rows = []
    for meth, m in zip(METHODS, mets):
        if m is not None and (st == meth or single):
            rows.append(dict(method=meth, dur=dur, seed=seed, filter=E.filter_name(meth), fail=E.fail or "", **m))
    return rows


def outage_experiment(cfg, vehicle, durations, seeds, t_start, pilot_mode="estimate", env_on=True,
                      after=30.0, progress=None, stop=None):
    """GNSS outage test with the CURRENT parameters, in this process (the window uses _exp_job instead).
    For every (duration, seed): fly with GNSS until t_start, cut GNSS for `duration` s, then fly `after` s
    more with GNSS back. One row per METHOD (normal, model, current - those that run). If the pilot steers
    with a filter estimate, every method gets its OWN run in which IT steers (closed loop); with the pilot
    on TRUTH one run serves all."""
    jobs, n_total = experiment_jobs(cfg, vehicle, durations, seeds, t_start, pilot_mode, env_on, after)
    rows, n = [], 0
    for job in jobs:
        if stop is not None and stop():
            break
        for r in _exp_job(job):
            rows.append(r)
        n += len(durations)
        if progress is not None and rows:
            progress(n, n_total, rows[-1])
    return rows


def _exp_job(job):
    """One (method, seed) of the experiment, run in its OWN process: the reference run without outage,
    then one run per outage length. Sends ("run", rows) to the queue after every run."""
    (cfg, vehicle, durations, seed, t_start, pilot_mode, env_on, after, st, single, q, stop) = job[:12]
    lost = job[12] if len(job) > 12 else "own"
    R = Engine(copy.deepcopy(cfg), vehicle, seed=seed, pilot_mode=pilot_mode, env_on=env_on, steer=st)
    R.move(t_start + max(durations) + after)
    out = []
    for dur in durations:
        if stop is not None and stop.is_set():
            break
        E, mn, mm, mc, mo = _outage_run(cfg, vehicle, seed, dur, t_start, pilot_mode, env_on, after, st, R.W, lost)
        rows = _rows_of(E, dur, seed, st, single, (mn, mm, mc, mo))
        out += rows
        if q is not None:
            q.put(("run", rows))
    return out


def experiment_jobs(cfg, vehicle, durations, seeds, t_start, pilot_mode, env_on, after, q=None, stop=None,
                    lost="own"):
    """The independent jobs of an experiment and the number of runs they make."""
    E0 = Engine(copy.deepcopy(cfg), vehicle)
    meths = [m for m in METHODS if E0.has(m)]
    steers = meths if pilot_mode == "estimate" else ["normal"]
    jobs = [(cfg, vehicle, list(durations), s, t_start, pilot_mode, env_on, after, st, len(steers) == 1, q, stop,
             lost) for s in seeds for st in steers]
    return jobs, len(jobs) * len(durations)


def summarize(rows):
    """Mean over seeds for every (method, duration)."""
    out = []
    for meth in METHODS:
        for d in sorted({r["dur"] for r in rows if r.get("method", "normal") == meth}):
            R = [r for r in rows if r["dur"] == d and r.get("method", "normal") == meth]
            def m(k):
                v = np.array([r.get(k, np.nan) for r in R], float)
                return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            out.append(dict(method=meth, dur=d, n=len(R), rmse_on=m("rmse_on"), max_err=m("max_err"),
                            end_err=m("end_err"), end_2drms=m("end_2drms"),
                            inside=f"{int(sum(r['inside'] for r in R))}/{len(R)}",
                            xte_end=m("xte_end"), xte_est_end=m("xte_est_end"), xte_max=m("xte_max"),
                            J_after=m("J_after"), jmax_after=m("jmax_after"), J_ref=m("J_ref"),
                            jmax_ref=m("jmax_ref"), J_end=m("J_end"), jmax_end=m("jmax_end"),
                            Jest=m("Jest"), jest=m("jest"), Jest_true=m("Jest_true"), cpu_us=m("cpu_us"),
                            jump_m=m("jump_m")))
    return out
