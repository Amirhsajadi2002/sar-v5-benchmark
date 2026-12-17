"""
dynamics_lab.py -- Interactive lab for the USV (3-DOF) and quadrotor (6-DOF) models.

It uses YOUR model files, so put these in the same folder:
    usv_3dof.py, quadrotor_6dof.py, controllers.py, environment.py

Run:
    python dynamics_lab.py

Window:
    left   = choose vehicle, parameter group, move sliders, run experiments
    right  = 3D view (drag with the mouse to rotate) and live charts
"""
import sys
import textwrap
import time
from collections import deque

import numpy as np
import matplotlib
if "--selftest" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.transforms import Bbox

from usv_3dof import USV3DOF, USVParams, rot2d, wrap_angle
from quadrotor_6dof import Quadrotor6DOF, QuadParams, quat_to_rot, quat_to_euler
from controllers import USVWaypointController, QuadWaypointController
from environment import CurrentField, WindField


def _radio(ax, labels, active=0):
    """RadioButtons whose dots are drawn with the axes (our panel redraw needs that)."""
    try:
        return RadioButtons(ax, labels, active=active, useblit=False)
    except TypeError:                      # matplotlib older than 3.7
        return RadioButtons(ax, labels, active=active)


def _check(ax, labels, actives):
    try:
        return CheckButtons(ax, labels, actives, useblit=False)
    except TypeError:
        return CheckButtons(ax, labels, actives)

G = 9.81
DEG = np.pi / 180

# ---------------------------------------------------------------- colours
ORANGE, BLUE, AQUA, YELLOW = "#e2570f", "#2a78d6", "#1baf7a", "#eda100"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, LINE, PANEL = "#13212b", "#586a76", "#d3dce2", "#f4f7f9"
SEA, SEA_GRID, CUR_P, WIND_P, DARK = "#9cc2d4", "#6e9db4", "#1f5f86", "#5a6b78", "#2b3740"


# ---------------------------------------------------------------- defaults
USV_DEF = dict(m=55.0, Iz=15.0, Xa=5.5, Ya=82.5, Na=25.5, Xu=3.0, Xuu=18.5,
               Yv=27.5, Nr=40.5, Tmax=40.0, l=0.4, tau=0.2, munk=False)
QUAD_DEF = dict(m=1.5, Jxy=0.03, Jz=0.055, arm=0.225, Tmax=7.36, tau=0.05,
                dlin=0.30, cq=0.05)
CUR_DEF = dict(speed=0.3, dirTo=90.0, amp=0.1)
WIND_DEF = dict(speed=5.0, dirFrom=225.0, gust=1.0)
PILOT_DEF = dict(usv_mode="search", Ud=1.5, Tp=20.0, Ts=20.0,
                 quad_mode="search", vmax=8.0, att=1.0)


def lawnmower(x0, y0, length, spacing, n_legs, z=None):
    pts = []
    for i in range(n_legs):
        y = y0 + i * spacing
        a, b = (x0, x0 + length) if i % 2 == 0 else (x0 + length, x0)
        pts += [[a, y], [b, y]] if z is None else [[a, y, z], [b, y, z]]
    return pts


USV_WP = [[0.0, 0.0]] + lawnmower(0, 0, 300, 60, 4)
QUAD_WP = [[0.0, -60.0, -50.0]] + lawnmower(0, -60, 400, 100, 4, -50.0)


# ================================================================ parameters
# (key, dict, label, min, max, step, help)
SPEC = {
    "usv": {
        "Mass & inertia": [
            ("m", "usv", r"$m$ [kg]", 20, 200, 1, "m: hull mass. More mass = slower to speed up and to stop."),
            ("Iz", "usv", r"$I_z$ [kg m$^2$]", 3, 60, 0.5, "I_z: resistance to turning. Larger = slower turns."),
            ("Xa", "usv", r"$-X_{\dot u}$ [kg]", 0, 60, 0.5, "-X_udot: added mass in surge (water pushed along when it speeds up)."),
            ("Ya", "usv", r"$-Y_{\dot v}$ [kg]", 0, 250, 1, "-Y_vdot: added mass in sway. Moving sideways pushes much more water, so it is large."),
            ("Na", "usv", r"$-N_{\dot r}$ [kg m$^2$]", 0, 80, 0.5, "-N_rdot: added inertia in yaw (water turning with the hull)."),
        ],
        "Water damping": [
            ("Xu", "usv", r"$-X_u$ [N s/m]", 0, 30, 0.5, "-X_u: linear water resistance (matters at low speed)."),
            ("Xuu", "usv", r"$-X_{|u|u}$ [N s$^2$/m$^2$]", 2, 80, 0.5, "-X_|u|u: quadratic resistance. It sets the top speed."),
            ("Yv", "usv", r"$-Y_v$ [N s/m]", 5, 200, 0.5, "-Y_v: resistance to sliding sideways. Low = the boat skids in turns."),
            ("Nr", "usv", r"$-N_r$ [N m s]", 5, 120, 0.5, "-N_r: resistance to turning."),
        ],
        "Propulsion": [
            ("Tmax", "usv", r"$T_{max}$ [N]", 5, 120, 1, "T_max: max forward thrust per propeller. Low = slow boat, weak against current."),
            ("l", "usv", r"$l$ [m]", 0.1, 1.0, 0.05, "l: propeller distance from centre line. Larger = more turning moment."),
            ("tau", "usv", r"$\tau_p$ [s]", 0.05, 2.0, 0.05, "tau_p: propeller delay to reach the commanded thrust."),
            ("munk", "usv", "check", 0, 0, 0, "Munk moment: yaw term of C_A that turns the hull sideways. Real hulls cancel it with lift forces; our simple model has none, so it is OFF by default."),
        ],
        "Sea current": [
            ("speed", "cur", r"$|V_c|$ [m/s]", 0, 1.5, 0.05, "Current speed. Blue dots on the water move with the current."),
            ("dirTo", "cur", r"to [deg]", 0, 355, 5, "Current direction, 'going TO' (sea convention). 90 = toward East."),
            ("amp", "cur", r"$\Delta V_c$ [m/s]", 0, 0.4, 0.02, "How much the current changes from place to place."),
        ],
        "Pilot": "usv_pilot",
    },
    "quad": {
        "Mass & inertia": [
            ("m", "quad", r"$m$ [kg]", 0.6, 4.0, 0.05, "m: mass. If weight > total motor thrust, the drone cannot stay up."),
            ("Jxy", "quad", r"$J_x\!=\!J_y$", 0.005, 0.15, 0.005, "J_x = J_y [kg m^2]: resistance to tilting (roll, pitch)."),
            ("Jz", "quad", r"$J_z$", 0.01, 0.25, 0.005, "J_z [kg m^2]: resistance to yaw rotation."),
            ("arm", "quad", r"arm $L$ [m]", 0.1, 0.5, 0.005, "Arm length: same thrust gives more moment with a longer arm."),
        ],
        "Motors": [
            ("Tmax", "quad", r"$T_{max}$ [N]", 2, 20, 0.1, "T_max: max thrust per motor. 4 x T_max must be well above the weight."),
            ("tau", "quad", r"$\tau_m$ [s]", 0.01, 0.4, 0.01, "tau_m: motor delay. Large = attitude control oscillates or fails."),
        ],
        "Air drag": [
            ("dlin", "quad", r"$d$ [N s/m]", 0, 1.5, 0.05, "d: linear air drag. Wind pushes the drone through this term."),
            ("cq", "quad", r"$c$ [N s$^2$/m$^2$]", 0, 0.3, 0.01, "c: quadratic air drag (high speed)."),
        ],
        "Wind": [
            ("speed", "wind", r"$W_{10}$ [m/s]", 0, 15, 0.5, "Wind speed at 10 m height. It grows with height (power law). Grey dots move with the wind."),
            ("dirFrom", "wind", r"from [deg]", 0, 355, 5, "Wind direction, 'coming FROM' (weather convention, opposite to current!). 225 = from South-West."),
            ("gust", "wind", r"gust [m/s]", 0, 5, 0.25, "Slow gust, period 60 s."),
        ],
        "Pilot": "quad_pilot",
    },
}

EXPERIMENTS = {
    "usv": [
        ("Heavy boat", "Mass x3. Watch the speed chart: slower to speed up, wider turns.",
         lambda L: L.usv_p.update(m=165.0)),
        ("Strong current", "Current 0.8 m/s to East. Crab angle grows: bow points one way, boat moves another.",
         lambda L: L.cur_p.update(speed=0.8)),
        ("Munk moment ON", "The hull becomes unstable in yaw. The boat wobbles and the pilot struggles.",
         lambda L: L.usv_p.update(munk=True)),
        ("Weak prop + current", "T_max 15 N, current 0.6 m/s. Cannot reach target speed; drifts off the path.",
         lambda L: (L.usv_p.update(Tmax=15.0), L.cur_p.update(speed=0.6))),
    ],
    "quad": [
        ("No pilot in wind", "Motors only cancel the weight. The drone drifts until airspeed = 0 (moves with the wind).",
         lambda L: L.pilot.update(quad_mode="free")),
        ("Slow motors", "Motor delay 0.09 s (about 2x). Roll and pitch ring after each turn: the pilot sees its command too late. Above 0.1 s the drone loses control.",
         lambda L: L.quad_p.update(tau=0.09)),
        ("Heavy drone", "Mass 3.2 kg, same motors. Total thrust < weight: motors saturate and the drone sinks.",
         lambda L: L.quad_p.update(m=3.2)),
        ("Strong wind", "Wind 12 m/s. Large tilt to stay on the path, slow progress upwind.",
         lambda L: L.wind_p.update(speed=12.0)),
    ],
}

HKEYS = ["t", "u_sog", "u_stw", "u_crab", "u_Tp", "u_Ts",
         "q_sog", "q_air", "q_roll", "q_pitch", "q_T0", "q_T1", "q_T2", "q_T3", "q_alt"]


# ================================================================ simulation
class Lab:
    """Holds parameters, models, pilots and the simulation state. No drawing."""
    DTU, DTQ = 0.05, 0.01

    def __init__(self):
        self.usv_p, self.quad_p = dict(USV_DEF), dict(QUAD_DEF)
        self.cur_p, self.wind_p = dict(CUR_DEF), dict(WIND_DEF)
        self.pilot = dict(PILOT_DEF)
        self.current, self.wind = CurrentField(), WindField()
        self.apply_env()
        self.rebuild_usv()
        self.rebuild_quad()
        self.reset()

    # ---- parameters -> model objects
    def apply_env(self):
        c, w = self.cur_p, self.wind_p
        d = c["dirTo"] * DEG
        self.current.mean = c["speed"] * np.array([np.cos(d), np.sin(d)])
        self.current.amp = c["amp"]
        d = w["dirFrom"] * DEG
        self.wind.w10 = -w["speed"] * np.array([np.cos(d), np.sin(d)])  # blows toward dirFrom+180
        self.wind.gust_amp = w["gust"]

    def rebuild_usv(self):
        p = self.usv_p
        self.usv = USV3DOF(USVParams(
            m=p["m"], Iz=p["Iz"], Xudot=-p["Xa"], Yvdot=-p["Ya"], Nrdot=-p["Na"],
            Xu=-p["Xu"], Xuu=-p["Xuu"], Yv=-p["Yv"], Nr=-p["Nr"],
            T_max_fwd=p["Tmax"], l_thr=p["l"], tau_thr=p["tau"], munk_moment=p["munk"]))
        if hasattr(self, "usv_ctrl"):
            self.usv_ctrl.usv = self.usv

    def rebuild_quad(self):
        p = self.quad_p
        self.quad = Quadrotor6DOF(QuadParams(
            m=p["m"], J=np.diag([p["Jxy"], p["Jxy"], p["Jz"]]), arm=p["arm"],
            T_max=p["Tmax"], tau_m=p["tau"],
            d_lin=np.array([p["dlin"], p["dlin"], 0.40]),
            c_quad=np.array([p["cq"], p["cq"], 0.08])))
        if hasattr(self, "quad_ctrl"):
            self.quad_ctrl.quad = self.quad
            self.tune_quad()

    def tune_quad(self):
        """Attitude gains scale with inertia, times the user's gain factor."""
        c, p, g = self.quad_ctrl, self.quad_p, self.pilot["att"]
        c.K_R = np.array([5 / 0.03 * p["Jxy"], 5 / 0.03 * p["Jxy"], 1 / 0.055 * p["Jz"]]) * g
        c.K_w = np.array([0.6 / 0.03 * p["Jxy"], 0.6 / 0.03 * p["Jxy"], 0.38 / 0.055 * p["Jz"]]) * np.sqrt(g)

    def set_quad_mode(self, mode):
        self.pilot["quad_mode"] = mode
        pos = self.xq[0:3]
        if mode == "hold":
            self.quad_ctrl = QuadWaypointController(self.quad, [[pos[0], pos[1], -50.0]])
        elif mode == "search":
            wp = np.array(QUAD_WP)
            k = int(np.argmin(np.linalg.norm(wp - pos, axis=1)))
            self.quad_ctrl = QuadWaypointController(self.quad, QUAD_WP)
            self.quad_ctrl.k = k
        self.tune_quad()

    def set_defaults(self, veh):
        if veh == "usv":
            self.usv_p.update(USV_DEF); self.cur_p.update(CUR_DEF)
            for k in ("usv_mode", "Ud", "Tp", "Ts"):
                self.pilot[k] = PILOT_DEF[k]
            self.rebuild_usv()
        else:
            self.quad_p.update(QUAD_DEF); self.wind_p.update(WIND_DEF)
            for k in ("quad_mode", "vmax", "att"):
                self.pilot[k] = PILOT_DEF[k]
            self.rebuild_quad()
        self.apply_env()

    # ---- simulation
    def reset(self):
        self.t = self.tU = self.tQ = 0.0
        self.xu = self.usv.initial_state()
        self.xq = self.quad.initial_state(pos=QUAD_WP[0])
        self.usv_ctrl = USVWaypointController(self.usv, USV_WP, U_d=self.pilot["Ud"])
        self.quad_ctrl = QuadWaypointController(self.quad, QUAD_WP)
        if self.pilot["quad_mode"] == "hold":
            self.set_quad_mode("hold")
        self.tune_quad()
        self.usv_fail = self.quad_fail = None
        self.hist = {k: deque(maxlen=1200) for k in HKEYS}
        self.trail_u, self.trail_q = deque(maxlen=3000), deque(maxlen=3000)
        self.next_rec = self.next_trail = 0.0

    def advance(self, sim_dt):
        target = self.t + sim_dt
        # --- USV (step 0.05 s)
        while self.tU < target - 1e-9:
            if self.usv_fail is None:
                if self.pilot["usv_mode"] == "search":
                    c = self.usv_ctrl
                    c.U_d = self.pilot["Ud"]
                    T = c(self.xu, self.DTU)
                    if c.done:                       # end of pattern: sail it backwards
                        c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                        T = c(self.xu, self.DTU)
                else:
                    T = np.array([self.pilot["Tp"], self.pilot["Ts"]])
                self.xu = self.usv.step(self.xu, T, self.tU, self.DTU, self.current)
                if not np.all(np.isfinite(self.xu)) or abs(self.xu[3]) > 60 or abs(self.xu[5]) > 30:
                    self.usv_fail = "USV became UNSTABLE. Change a parameter and press Restart."
            self.tU += self.DTU
        # --- quadrotor (step 0.01 s)
        mode = self.pilot["quad_mode"]
        while self.tQ < target - 1e-9:
            if self.quad_fail is None:
                if mode == "free":
                    T = np.full(4, self.quad.p.m * G / 4)
                else:
                    c = self.quad_ctrl
                    c.v_max = self.pilot["vmax"]
                    if mode == "search" and c.done:
                        c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                    T = c(self.xq, self.DTQ)
                self.xq = self.quad.step(self.xq, T, self.tQ, self.DTQ, self.wind)
                if not np.all(np.isfinite(self.xq)) or np.linalg.norm(self.xq[3:6]) > 80:
                    self.quad_fail = "Drone LOST CONTROL. Change a parameter and press Restart."
                elif self.xq[2] >= 0:
                    self.xq[2] = 0.0
                    self.quad_fail = "Drone HIT THE WATER: not enough thrust, or attitude lost."
            self.tQ += self.DTQ
            if self.tQ >= self.next_rec:
                self.next_rec += 0.1
                self.record()
            if self.tQ >= self.next_trail:
                self.next_trail += 0.5
                self.trail_u.append(ned2enu(self.xu[0], self.xu[1], 0.0))
                self.trail_q.append(ned2enu(*self.xq[0:3]))
        self.t = target

    def record(self):
        x, q = self.xu, self.xq
        R = rot2d(x[2])
        vg = R @ x[3:5]
        uc, vc = R.T @ self.current(x[0], x[1], self.tU)
        sog = np.hypot(*vg)
        crab = wrap_angle(np.arctan2(vg[1], vg[0]) - x[2]) / DEG if sog > 0.05 else 0.0
        W = self.wind(q[0:3], self.tQ)
        roll, pitch, _ = quat_to_euler(q[6:10])
        vals = dict(t=self.tQ, u_sog=sog, u_stw=np.hypot(x[3] - uc, x[4] - vc), u_crab=crab,
                    u_Tp=x[6], u_Ts=x[7], q_sog=np.hypot(q[3], q[4]),
                    q_air=np.hypot(q[3] - W[0], q[4] - W[1]), q_roll=roll / DEG, q_pitch=pitch / DEG,
                    q_T0=q[13], q_T1=q[14], q_T2=q[15], q_T3=q[16], q_alt=-q[2])
        for k in HKEYS:
            self.hist[k].append(vals[k])


def current_many(cur, N, E, t):
    """Same formula as CurrentField.__call__, for many points at once."""
    vn = cur.mean[0] + cur.amp * np.sin(cur.k * N + cur.w * t)
    ve = cur.mean[1] + cur.amp * np.cos(cur.k * E)
    return vn, ve


def wind_many(wind, U, t):
    """Same formula as WindField.__call__, for many heights U at once."""
    scale = (np.maximum(U, 0.5) / 10.0) ** wind.alpha
    n = np.linalg.norm(wind.w10)
    direction = wind.w10 / (n + 1e-9)
    gust = wind.gust_amp * np.sin(wind.gw * t)
    return wind.w10[0] * scale + gust * direction[0], wind.w10[1] * scale + gust * direction[1]


def ned2enu(n, e, d):
    """Plot frame: x = East, y = North, z = Up."""
    return (e, n, -d)


# ================================================================ 3D shapes
def box(cx, cy, cz, lx, ly, lz):
    """Faces of a box in body FRD coordinates."""
    x = cx + np.array([-1, 1]) * lx / 2
    y = cy + np.array([-1, 1]) * ly / 2
    z = cz + np.array([-1, 1]) * lz / 2
    v = np.array([[x[i], y[j], z[k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [v[i] for i in idx]


def boat_shape():
    faces, colors = [], []
    for sy in (-0.4, 0.4):
        f = box(-0.1, sy, -0.1, 1.8, 0.28, 0.3)
        faces += f; colors += [ORANGE] * 6
        front = np.array([[0.8, sy - 0.14, -0.25], [0.8, sy + 0.14, -0.25],
                          [0.8, sy + 0.14, 0.05], [0.8, sy - 0.14, 0.05]])
        tip = np.array([1.25, sy, -0.1])
        for i in range(4):
            faces.append(np.array([front[i], front[(i + 1) % 4], tip])); colors.append(ORANGE)
    faces += box(-0.25, 0.0, -0.29, 1.1, 1.1, 0.06); colors += ["#e9ecef"] * 6
    faces += box(-0.5, 0.0, -0.65, 0.05, 0.05, 0.7); colors += [DARK] * 6     # mast
    faces += box(-0.5, 0.0, -1.02, 0.15, 0.15, 0.12); colors += ["#ffffff"] * 6  # GNSS antenna
    return faces, colors


def drone_shapes(arm):
    d = arm / np.sqrt(2)
    motors = np.array([[d, d, -0.04], [-d, -d, -0.04], [d, -d, -0.04], [-d, d, -0.04]])
    faces = box(0, 0, 0, 0.2, 0.16, 0.07) + box(0.13, 0, -0.02, 0.06, 0.06, 0.04)
    colors = [DARK] * 6 + [ORANGE] * 6
    ang = np.linspace(0, 2 * np.pi, 25)
    rotors = [m + 0.11 * np.column_stack([np.cos(ang), np.sin(ang), 0 * ang]) for m in motors]
    arms = [np.array([motors[0], motors[1]]), np.array([motors[2], motors[3]])]
    return faces, colors, rotors, arms


def to_world(pts, pos_ned, R, scale):
    """Body FRD points -> NED -> plot ENU."""
    ned = pos_ned + (R @ (scale * np.asarray(pts)).T).T
    return np.column_stack([ned[:, 1], ned[:, 0], -ned[:, 2]])


def densify(path, step=2.0):
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1)
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


# ================================================================ window
CHARTS = {
    "usv": [("Speed", "m/s", [("u_sog", "over ground"), ("u_stw", "through water")], None,
             "gap between the lines = effect of current"),
            ("Crab angle", "deg", [("u_crab", "course - heading")], None,
             "near 0 without current (except in turns)"),
            ("Propeller thrust", "N", [("u_Tp", "port"), ("u_Ts", "starboard")], "Tmax",
             "difference turns the boat; dashed = max")],
    "quad": [("Speed", "m/s", [("q_sog", "over ground"), ("q_air", "airspeed")], None,
              "gap between the lines = effect of wind"),
             ("Body angles", "deg", [("q_roll", "roll"), ("q_pitch", "pitch")], None,
              "the drone must tilt to move or to hold in wind"),
             ("Motor thrust", "N", [("q_T0", "0"), ("q_T1", "1"), ("q_T2", "2"), ("q_T3", "3")], "Tmax",
              "dashed = max thrust per motor")],
}


class LabView:
    BOAT_SCALE, DRONE_SCALE = 7.0, 9.0

    def __init__(self, lab):
        self.lab = lab
        self.veh = "usv"
        self.group = "Mass & inertia"
        self.running, self.speed, self.cam, self.half = True, 4, "follow", 45.0
        self.dyn_axes, self.dyn_widgets = [], []
        self.last = time.perf_counter()
        self.real_speed = 0.0

        plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                             "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                             "grid.color": LINE, "axes.spines.top": False, "axes.spines.right": False})
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        try:
            self.fig.canvas.manager.set_window_title("Dynamics lab: USV 3-DOF and quadrotor 6-DOF")
        except Exception:
            pass
        self.fig.patches.append(plt.Rectangle((0, 0), 0.285, 1, transform=self.fig.transFigure,
                                              facecolor=PANEL, zorder=-1))
        self.fig.text(0.015, 0.965, "Dynamics lab", fontsize=15, weight="bold", color=INK)
        self.fig.text(0.015, 0.943, "Move a slider and watch the motion change.", color=MUTED)
        self.eq_text = self.fig.text(0.015, 0.765, "", fontsize=10, color=INK)
        self.help_text = self.fig.text(0.015, 0.415, "", fontsize=8.6, color=INK, va="top", wrap=True)
        self.fig.text(0.015, 0.215, "Suggested experiments", weight="bold", color=MUTED)

        self._build_static_widgets()
        self._build_3d()
        self._build_charts_axes()
        self.select_vehicle("usv")

        # Blitting: the left panel is drawn only when it changes. Each frame
        # redraws just the 3D view, the charts and the text boxes.
        self.bg = None
        self.anim_artists = [self.ax3, *self.cax, self.hud, self.fail_text]
        for a in self.anim_artists:
            a.set_animated(True)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        # Mouse: we rotate/zoom the 3D view ourselves (no full redraw per mouse
        # move) and mark the left panel for redraw when the mouse is used there.
        self.panel_dirty, self.drag, self.nframe = True, None, 0
        self.dirty_axes, self.help_dirty = set(), False
        self.hover_ax = self.pressed_ax = None
        self.chart_imgs = [None, None, None]
        for ev, fn in (("button_press_event", self._on_press), ("button_release_event", self._on_release),
                       ("motion_notify_event", self._on_move), ("scroll_event", self._on_scroll)):
            self.fig.canvas.mpl_connect(ev, fn)

    # ------------------------------------------------------------ widgets
    def _btn(self, rect, label, cb, color="white"):
        ax = self.fig.add_axes(rect)
        b = Button(ax, label, color=color, hovercolor="#e1e8ed")
        b.label.set_fontsize(9)
        b.drawon = False             # we redraw the panel ourselves (see frame)
        b.on_clicked(cb)
        # matplotlib keeps only a WEAK link to a widget's handler. Without this
        # list, an unnamed button is garbage-collected and stops responding.
        self.all_btns.append(b)
        return b

    def _build_static_widgets(self):
        ax = self.fig.add_axes([0.015, 0.81, 0.12, 0.08], facecolor=PANEL)
        ax.set_title("Vehicle", loc="left", fontsize=9, color=MUTED)
        self.all_btns = []
        self.rb_veh = _radio(ax, ["Boat (3-DOF)", "Drone (6-DOF)"])
        self.rb_veh.drawon = False
        self.rb_veh.on_clicked(lambda lbl: self.select_vehicle("usv" if lbl.startswith("Boat") else "quad"))
        self.ax_group = None
        y = 0.03
        self.b_pause = self._btn([0.015, y, 0.05, 0.045], "Pause", self.on_pause, color="#ffe0cc")
        self.b_restart = self._btn([0.068, y, 0.05, 0.045], "Restart", self.on_restart)
        self.b_defaults = self._btn([0.121, y, 0.05, 0.045], "Defaults", self.on_defaults)
        self.b_speed = self._btn([0.174, y, 0.05, 0.045], "Speed 4x", self.on_speed)
        self.b_cam = self._btn([0.227, y, 0.05, 0.045], "View: follow", self.on_cam)
        self.b_zin = self._btn([0.935, 0.36, 0.022, 0.035], "+", lambda e: self.zoom(1 / 1.4))
        self.b_zout = self._btn([0.96, 0.36, 0.022, 0.035], "-", lambda e: self.zoom(1.4))
        self.exp_btns = []

    def select_vehicle(self, veh):
        self.veh = veh
        self.eq_text.set_text(
            r"$M\dot\nu + C(\nu)\nu + D(\nu_r)\nu_r = \tau,\ \ \nu_r = \nu - \nu_c$" if veh == "usv" else
            r"$m\dot v = mg\,e_3 + R(q)(F_T + F_D),\ \ J\dot\omega = \tau - \omega\times J\omega$")
        if self.ax_group is not None:
            self.ax_group.remove()
        groups = list(SPEC[veh].keys())
        self.ax_group = self.fig.add_axes([0.15, 0.785, 0.13, 0.105], facecolor=PANEL)
        self.ax_group.set_title("Parameter group", loc="left", fontsize=9, color=MUTED)
        self.rb_group = _radio(self.ax_group, groups)
        self.rb_group.drawon = False
        for t in self.rb_group.labels:
            t.set_fontsize(8.5)
        self.rb_group.on_clicked(self.select_group)
        self.group = groups[0]
        self.select_group(groups[0])
        self._build_experiments()
        self._reset_charts()

    def _clear_dynamic(self):
        for a in self.dyn_axes:
            a.remove()
        self.dyn_axes, self.dyn_widgets = [], []

    def select_group(self, group):
        self.group = group
        self._clear_dynamic()
        spec = SPEC[self.veh][group]
        L = self.lab
        slots = [0.7 - i * 0.05 for i in range(6)]
        helps = []
        if spec == "usv_pilot":
            ax = self.fig.add_axes([0.015, 0.64, 0.13, 0.08], facecolor=PANEL); self.dyn_axes.append(ax)
            rb = _radio(ax, ["search pattern", "manual thrust"],
                              active=0 if L.pilot["usv_mode"] == "search" else 1)
            rb.on_clicked(lambda lbl: L.pilot.update(usv_mode="search" if lbl.startswith("search") else "manual"))
            self.dyn_widgets.append(rb)
            items = [("Ud", "pilot", r"$U_d$ [m/s]", 0.3, 3.0, 0.1, "U_d: speed the pilot holds on the search pattern."),
                     ("Tp", "pilot", r"$T_{port}$ [N]", -20, 120, 1, "Manual mode: port propeller thrust."),
                     ("Ts", "pilot", r"$T_{stbd}$ [N]", -20, 120, 1, "Manual mode: starboard thrust. Equal = straight; port > stbd = turn to starboard. Above T_max has no effect.")]
            slots = slots[2:]
        elif spec == "quad_pilot":
            ax = self.fig.add_axes([0.015, 0.615, 0.13, 0.095], facecolor=PANEL); self.dyn_axes.append(ax)
            modes = ["search", "hold", "free"]
            rb = _radio(ax, ["search pattern", "hold position", "no pilot"],
                              active=modes.index(L.pilot["quad_mode"]))
            rb.on_clicked(lambda lbl: L.set_quad_mode(modes[["search pattern", "hold position", "no pilot"].index(lbl)]))
            self.dyn_widgets.append(rb)
            helps.append("No pilot: motors give exactly the weight, no feedback. Watch the drone drift with the wind.")
            items = [("vmax", "pilot", r"$v_{max}$ [m/s]", 2, 15, 0.5, "v_max: max horizontal speed on the pattern."),
                     ("att", "pilot", r"$K_R$ gain [x]", 0.2, 3.0, 0.1, "Attitude gain: how hard the pilot keeps the body level. Too low = sloppy; high + slow motors = oscillation.")]
            slots = slots[3:]
        else:
            items = spec
        for (key, store, label, lo, hi, step, hlp), y in zip(items, slots):
            d = self._store(store)
            helps.append(hlp)
            if label == "check":
                ax = self.fig.add_axes([0.015, y - 0.01, 0.2, 0.04], facecolor=PANEL); self.dyn_axes.append(ax)
                cb = _check(ax, ["Munk moment ON"], [bool(d[key])])
                cb.on_clicked(lambda _l, d=d, key=key: self._set(d, key, not d[key]))
                self.dyn_widgets.append(cb)
                continue
            ax = self.fig.add_axes([0.105, y, 0.125, 0.025], facecolor="#e1e8ed"); self.dyn_axes.append(ax)
            dec = len(str(step).split(".")[1]) if "." in str(step) else 0
            s = Slider(ax, label, lo, hi, valinit=d[key], valstep=step, valfmt=f"%.{dec}f", color=ORANGE)
            s.label.set_fontsize(9)
            s.on_changed(lambda v, d=d, key=key: self._set(d, key, v))
            self.dyn_widgets.append(s)
        for w in self.dyn_widgets:
            w.drawon = False
        self.panel_dirty = True                      # widgets were rebuilt
        self.group_help = "\n".join(helps)
        self.show_help()

    def _store(self, name):
        L = self.lab
        return {"usv": L.usv_p, "quad": L.quad_p, "cur": L.cur_p, "wind": L.wind_p, "pilot": L.pilot}[name]

    def _set(self, d, key, v):
        L = self.lab
        d[key] = v if isinstance(v, bool) else float(v)
        if d is L.usv_p:
            L.rebuild_usv()
        elif d is L.quad_p:
            L.rebuild_quad()
        elif d is L.cur_p or d is L.wind_p:
            L.apply_env()
        elif key == "att":
            L.tune_quad()
        self.show_help()

    def show_help(self, extra=None):
        txt = extra or self.group_help
        if self.veh == "quad":
            p = self.lab.quad_p
            tw = 4 * p["Tmax"] / (p["m"] * G)
            txt += f"\n\nThrust / weight = {tw:.2f}"
            if tw < 1:
                txt += "  ->  LESS than weight: the drone cannot stay up!"
            elif tw < 1.15:
                txt += "  ->  very little margin for manoeuvres."
        new = "\n".join(textwrap.fill(par, 66) if par else "" for par in txt.split("\n"))
        if new != self.help_text.get_text():     # redraw only when the words change
            self.help_text.set_text(new)
            self.help_dirty = True

    def _build_experiments(self):
        for b in self.exp_btns:
            b.ax.remove()
        self.exp_btns = []
        rects = [[0.015, 0.155, 0.13, 0.045], [0.15, 0.155, 0.13, 0.045],
                 [0.015, 0.1, 0.13, 0.045], [0.15, 0.1, 0.13, 0.045]]
        for (title, desc, f), r in zip(EXPERIMENTS[self.veh], rects):
            self.exp_btns.append(self._btn(r, title, lambda e, f=f, desc=desc, title=title: self.run_exp(title, desc, f)))

    def run_exp(self, title, desc, f):
        L = self.lab
        L.set_defaults(self.veh)
        f(L)
        L.rebuild_usv(); L.rebuild_quad(); L.apply_env()
        L.reset()
        self.running = True; self.b_pause.label.set_text("Pause")
        self.select_group(self.group)                # refresh sliders to the new values
        self.show_help(f"EXPERIMENT: {title}\n{desc}\n\n" + self.group_help)

    def on_pause(self, e):
        self.running = not self.running
        self.b_pause.label.set_text("Pause" if self.running else "Resume")
        self.dirty_axes.add(self.b_pause.ax)

    def on_restart(self, e):
        self.lab.reset()
        self.running = True
        self.b_pause.label.set_text("Pause")
        self.chart_imgs = [None, None, None]
        self.dirty_axes.add(self.b_pause.ax)

    def on_defaults(self, e):
        self.lab.set_defaults(self.veh)
        self.select_group(self.group)

    def on_speed(self, e):
        seq = [1, 2, 4, 8]
        self.speed = seq[(seq.index(self.speed) + 1) % len(seq)]
        self.b_speed.label.set_text(f"Speed {self.speed}x")
        self.dirty_axes.add(self.b_speed.ax)

    def on_cam(self, e):
        self.cam = "overview" if self.cam == "follow" else "follow"
        self.b_cam.label.set_text(f"View: {self.cam}")
        self.dirty_axes.add(self.b_cam.ax)

    def zoom(self, f):
        self.half = float(np.clip(self.half * f, 15, 400))

    # ------------------------------------------------------------ 3D view
    def _build_3d(self):
        ax = self.ax3 = self.fig.add_axes([0.29, 0.355, 0.7, 0.625], projection="3d")
        ax.view_init(elev=28, azim=-120)
        ax.set_axis_off()            # the 50 m sea grid and the north arrow give scale and direction
        ax.patch.set_visible(False)  # so the +/- buttons behind it stay visible
        ax.disable_mouse_rotation()  # rotation is handled in _on_move without a full redraw
        self.sea = Poly3DCollection([np.zeros((4, 3))], facecolor=SEA, alpha=0.55, edgecolor="none")
        ax.add_collection3d(self.sea)
        self.grid_line, = ax.plot([], [], [], color=SEA_GRID, lw=0.6, alpha=0.8)
        self.north_line, = ax.plot([], [], [], color=INK, lw=2.5)
        self.north_text = ax.text(0, 0, 0, "N", color=INK, fontsize=11, weight="bold")
        self.wp_u = densify(np.array([[p[1], p[0], 0.0] for p in USV_WP]))
        self.wp_q = densify(np.array([[p[1], p[0], -p[2]] for p in QUAD_WP]))
        self.wpu_line, = ax.plot([], [], [], ls=(0, (4, 3)), color=MUTED, lw=1)
        self.wpq_line, = ax.plot([], [], [], ls=(0, (4, 3)), color=MUTED, lw=1)
        self.tr_u, = ax.plot([], [], [], color=ORANGE, lw=1.6)
        self.tr_q, = ax.plot([], [], [], color=BLUE, lw=1.6)
        self.boat_faces, self.boat_cols = boat_shape()
        self.boat = Poly3DCollection(self.boat_faces, facecolors=self.boat_cols, edgecolors="#333333", linewidths=0.3)
        ax.add_collection3d(self.boat)
        self.drone_body = Poly3DCollection([np.zeros((4, 3))], facecolors=DARK, edgecolors="#333333", linewidths=0.3)
        ax.add_collection3d(self.drone_body)
        self.arm_lines = [ax.plot([], [], [], color=DARK, lw=2.2)[0] for _ in range(2)]
        self.rotor_lines = [ax.plot([], [], [], color=(ORANGE if i in (0, 2) else DARK), lw=1.6)[0] for i in range(4)]
        self.arrows = {k: ax.plot([], [], [], color=c, lw=2.2, marker="o", markevery=[1], ms=4)[0]
                       for k, c in [("cur", CUR_P), ("uv", AQUA), ("wind", BLUE), ("qv", AQUA)]}
        rng = np.random.default_rng(1)
        self.pc = rng.uniform(-1, 1, (260, 2))            # current particles, unit box
        self.pw = rng.uniform(-1, 1, (160, 3))            # wind particles
        self.sc_cur = ax.scatter([], [], [], s=5, c=CUR_P, depthshade=False)
        self.sc_wind = ax.scatter([], [], [], s=4, c=WIND_P, depthshade=False, alpha=0.6)
        self.hud = self.fig.text(0.30, 0.955, "", family="monospace", fontsize=9, color=INK, va="top",
                                 bbox=dict(facecolor="white", edgecolor=LINE, boxstyle="round,pad=0.5"))
        self.fail_text = self.fig.text(0.635, 0.66, "", ha="center", fontsize=12, weight="bold", color="#b42318",
                                       bbox=dict(facecolor="white", edgecolor="#b42318", boxstyle="round,pad=0.6"))
        self.fail_text.set_visible(False)
        self.fig.text(0.985, 0.322, "vehicles drawn larger than real; grid = 50 m",
                      ha="right", fontsize=8, color=MUTED)
        self.fig.text(0.30, 0.322, "orange = boat path   blue = drone path   green = velocity   "
                      "dark blue dots = current   grey dots = wind", fontsize=8, color=MUTED)

    def _view_box(self):
        L = self.lab
        if self.cam == "overview":
            cx, cy, h = 90.0, 200.0, 270.0
            return cx, cy, h, 0.0, 90.0
        x = L.xu if self.veh == "usv" else L.xq
        cx, cy, h = x[1], x[0], self.half
        if self.veh == "usv":
            return cx, cy, h, 0.0, 0.6 * h
        alt = -L.xq[2]
        return cx, cy, h, 0.0, max(0.6 * h, alt + 0.3 * h)

    def _clip(self, P, box):
        cx, cy, h, z0, z1 = box
        P = np.array(P, dtype=float).reshape(-1, 3)
        m = (np.abs(P[:, 0] - cx) > h) | (np.abs(P[:, 1] - cy) > h) | (P[:, 2] < z0 - 1) | (P[:, 2] > z1)
        P[m] = np.nan
        return P

    def _setline(self, line, P):
        line.set_data_3d(P[:, 0], P[:, 1], P[:, 2])

    def _arrow(self, key, base, vec_ne, scale, box):
        P = np.array([base, [base[0] + vec_ne[1] * scale, base[1] + vec_ne[0] * scale, base[2]]])
        self._setline(self.arrows[key], self._clip(P, box))

    def draw_3d(self, sim_dt):
        L, ax = self.lab, self.ax3
        box = self._view_box()
        cx, cy, h, z0, z1 = box
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h); ax.set_zlim(z0, z1)
        try:
            ax.set_box_aspect((2 * h, 2 * h, z1 - z0), zoom=1.35)
        except TypeError:                       # matplotlib older than 3.6
            ax.set_box_aspect((2 * h, 2 * h, z1 - z0))
        self.sea.set_verts([[(cx - h, cy - h, 0), (cx + h, cy - h, 0), (cx + h, cy + h, 0), (cx - h, cy + h, 0)]])
        segs = []
        for gx in np.arange(np.ceil((cx - h) / 50) * 50, cx + h, 50):
            segs += [(gx, cy - h, 0), (gx, cy + h, 0), (np.nan,) * 3]
        for gy in np.arange(np.ceil((cy - h) / 50) * 50, cy + h, 50):
            segs += [(cx - h, gy, 0), (cx + h, gy, 0), (np.nan,) * 3]
        self._setline(self.grid_line, np.array(segs) if segs else np.full((1, 3), np.nan))
        nx, ny = cx - 0.85 * h, cy - 0.85 * h
        self._setline(self.north_line, np.array([[nx, ny, 0.5], [nx, ny + 0.25 * h, 0.5]]))
        self.north_text.set_position((nx, ny + 0.3 * h))
        self.north_text.set_3d_properties(0.5, None)
        self._setline(self.wpu_line, self._clip(self.wp_u, box))
        self._setline(self.wpq_line, self._clip(self.wp_q, box))
        for line, tr, cur in ((self.tr_u, L.trail_u, ned2enu(L.xu[0], L.xu[1], 0)),
                              (self.tr_q, L.trail_q, ned2enu(*L.xq[0:3]))):
            P = np.array(list(tr) + [cur])
            self._setline(line, self._clip(P, box))

        # boat
        x = L.xu
        Rb = np.array([[np.cos(x[2]), -np.sin(x[2]), 0], [np.sin(x[2]), np.cos(x[2]), 0], [0, 0, 1]])
        pos = np.array([x[0], x[1], -0.4])
        self.boat.set_verts([to_world(f, pos, Rb, self.BOAT_SCALE) for f in self.boat_faces])
        # drone
        q = L.xq
        Rq = quat_to_rot(q[6:10])
        faces, _, rotors, arms = drone_shapes(L.quad_p["arm"])
        s = self.DRONE_SCALE
        self.drone_body.set_verts([to_world(f, q[0:3], Rq, s) for f in faces[:6]])
        for ln, a in zip(self.arm_lines, arms):
            self._setline(ln, to_world(a, q[0:3], Rq, s))
        for ln, r in zip(self.rotor_lines, rotors):
            self._setline(ln, to_world(r, q[0:3], Rq, s))

        # arrows: current & boat velocity, wind & drone velocity
        bu = ned2enu(x[0], x[1], -1.0)
        self._arrow("cur", bu, L.current(x[0], x[1], L.tU), 25, box)
        self._arrow("uv", ned2enu(x[0], x[1], -4.0), rot2d(x[2]) @ x[3:5], 10, box)
        bq = ned2enu(*q[0:3])
        W = L.wind(q[0:3], L.tQ)
        self._arrow("wind", (bq[0], bq[1], bq[2] + 3), W[:2], 2.5, box)
        self._arrow("qv", (bq[0], bq[1], bq[2] - 2), q[3:5], 2.5, box)

        # particles live in the view box and wrap around it
        if sim_dt > 0:
            E, N = cx + self.pc[:, 0] * h, cy + self.pc[:, 1] * h
            vn, ve = current_many(L.current, N, E, L.tU)
            self.pc += np.column_stack([ve, vn]) * sim_dt / h
            E, N = cx + self.pw[:, 0] * h, cy + self.pw[:, 1] * h
            U = z0 + (self.pw[:, 2] + 1) / 2 * (z1 - z0)
            vn, ve = wind_many(L.wind, U, L.tQ)
            self.pw[:, :2] += np.column_stack([ve, vn]) * sim_dt / h
        self.pc = (self.pc + 1) % 2 - 1
        self.pw[:, :2] = (self.pw[:, :2] + 1) % 2 - 1
        self.sc_cur._offsets3d = (cx + self.pc[:, 0] * h, cy + self.pc[:, 1] * h, np.full(len(self.pc), 0.2))
        self.sc_wind.set_visible(self.veh == "quad" or self.cam == "overview")
        zw = z0 + (self.pw[:, 2] + 1) / 2 * (z1 - z0)
        self.sc_wind._offsets3d = (cx + self.pw[:, 0] * h, cy + self.pw[:, 1] * h, np.maximum(zw, 8.0))

    # ------------------------------------------------------------ charts
    def _build_charts_axes(self):
        self.cax = [self.fig.add_axes([0.33 + i * 0.225, 0.07, 0.185, 0.2]) for i in range(3)]
        # screen strips that hold each chart with its labels (they do not overlap)
        self.chart_ext = [(0.29, 0.522), (0.522, 0.747), (0.747, 1.0)]

    def _reset_charts(self):
        self.clines = []
        for ax, (title, unit, series, ref, note) in zip(self.cax, CHARTS[self.veh]):
            ax.cla()
            ax.set_title(f"{title} [{unit}]", loc="left", fontsize=9.5, weight="bold", color=INK)
            ax.set_xlabel(note, fontsize=8, color=MUTED)
            lines = [ax.plot([], [], color=SERIES[j], lw=1.8, label=lbl)[0] for j, (_, lbl) in enumerate(series)]
            refl = ax.axhline(0, ls="--", lw=1, color=MUTED) if ref else None
            ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=len(series))
            self.clines.append((ax, series, lines, refl, ref, unit))

    def draw_charts(self, only=None):
        H = self.lab.hist
        if len(H["t"]) < 2:
            return
        t = np.array(H["t"])
        t_end = max(t[-1], 90.0)
        m = t >= t_end - 90
        for i, (ax, series, lines, refl, ref, unit) in enumerate(self.clines):
            if only is not None and i != only:
                continue
            lo, hi = np.inf, -np.inf
            for (k, lbl), ln in zip(series, lines):
                y = np.array(H[k])[m]
                ln.set_data(t[m], y)
                ln.set_label(f"{lbl}: {y[-1]:.2f}")
                lo, hi = min(lo, y.min()), max(hi, y.max())
            if refl is not None:
                rv = (self.lab.usv_p if self.veh == "usv" else self.lab.quad_p)[ref]
                refl.set_ydata([rv, rv]); hi = max(hi, rv)
            if unit in ("N", "m/s"):
                lo = min(lo, 0)
            pad = max((hi - lo) * 0.15, 0.5)
            ax.set_xlim(t_end - 90, t_end); ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad)
            ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=len(series))

    # ------------------------------------------------------------ loop
    def hud_text(self):
        L = self.lab
        if self.veh == "usv":
            x = L.xu
            vg = rot2d(x[2]) @ x[3:5]
            rows = [("speed over ground", f"{np.hypot(*vg):6.2f} m/s"),
                    ("heading (bow)", f"{(x[2] / DEG) % 360:6.0f} deg"),
                    ("course (motion)", f"{(np.arctan2(vg[1], vg[0]) / DEG) % 360:6.0f} deg"),
                    ("yaw rate r", f"{x[5] / DEG:6.1f} deg/s")]
        else:
            q = L.xq
            W = L.wind(q[0:3], L.tQ)
            rows = [("altitude", f"{-q[2]:6.1f} m"),
                    ("speed over ground", f"{np.hypot(q[3], q[4]):6.2f} m/s"),
                    ("wind at this height", f"{np.hypot(W[0], W[1]):6.1f} m/s"),
                    ("pilot mode", f"{L.pilot['quad_mode']:>8s}")]
        rows.append(("sim time", f"{L.t:6.1f} s  (x{self.real_speed:.1f})"))
        return "\n".join(f"{k:<20s}{v}" for k, v in rows)

    def tick(self, _frame=None, dt_override=None):
        now = time.perf_counter()
        dt = dt_override if dt_override is not None else min(now - self.last, 0.1)
        self.last = now
        sim_dt = dt * self.speed if self.running else 0.0
        if sim_dt > 0:
            self.lab.advance(sim_dt)
        self.real_speed = 0.8 * self.real_speed + 0.2 * (sim_dt / max(dt, 1e-3))
        self.draw_3d(sim_dt)
        self.hud.set_text(self.hud_text())
        msg = self.lab.usv_fail if self.veh == "usv" else self.lab.quad_fail
        self.fail_text.set_visible(msg is not None)
        if msg:
            self.fail_text.set_text(msg)
        return []

    def _on_draw(self, event):
        """After a full redraw (start-up, window resize): save the background."""
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.chart_imgs = [None, None, None]
        self.draw_charts()
        for a in self.anim_artists:
            self.fig.draw_artist(a)

    # ---- mouse
    def _widget_axes(self):
        skip = (self.ax3, *self.cax)
        return [a for a in self.fig.axes if a not in skip]

    def _mark(self, ax):
        if ax is not None and ax in self._widget_axes():
            self.dirty_axes.add(ax)

    def _on_press(self, e):
        if e.inaxes is self.ax3 and e.button == 1:
            self.drag = (e.x, e.y, self.ax3.elev, self.ax3.azim)
        self.pressed_ax = e.inaxes
        self._mark(e.inaxes)

    def _on_release(self, e):
        self.drag = None
        self._mark(self.pressed_ax)
        self._mark(e.inaxes)
        self.pressed_ax = None

    def _on_move(self, e):
        if self.drag is not None and e.x is not None:
            x0, y0, el, az = self.drag
            self.ax3.view_init(elev=float(np.clip(el - (e.y - y0) * 0.3, 2, 89)), azim=az - (e.x - x0) * 0.4)
            return
        if self.pressed_ax is not None:          # dragging a slider
            self._mark(self.pressed_ax)
        if e.inaxes is not self.hover_ax:        # hover colour of buttons changes
            self._mark(self.hover_ax)
            self._mark(e.inaxes)
            self.hover_ax = e.inaxes

    def _on_scroll(self, e):
        if e.inaxes is self.ax3:
            self.zoom(1 / 1.15 if e.button == "up" else 1.15)

    # ---- one animation frame
    def _fill(self, bb, color):
        r = plt.Rectangle((bb.x0, bb.y0), bb.width, bb.height, transform=None,
                          facecolor=color, edgecolor="none")
        r.set_figure(self.fig)
        self.fig.draw_artist(r)

    def _redraw_panel(self):
        """Repaint the whole left panel (after widgets were rebuilt)."""
        c, f = self.fig.canvas, self.fig
        c.restore_region(self.bg)
        f.draw_artist(f.patches[0])
        for t in f.texts:
            if not t.get_animated() and t.get_position()[0] < 0.285:
                t.draw(c.get_renderer())
        for ax in self._widget_axes():
            f.draw_artist(ax)
        self.bg = c.copy_from_bbox(f.bbox)

    def _redraw_parts(self):
        """Repaint only the widgets that changed, and the help text if needed."""
        c, f = self.fig.canvas, self.fig
        rend = c.get_renderer()
        c.restore_region(self.bg)
        panel_px = 0.285 * f.bbox.width
        for ax in list(self.dirty_axes):
            if ax not in f.axes:                 # removed meanwhile
                continue
            bb = ax.get_tightbbox(rend).padded(3)
            self._fill(bb, PANEL if bb.x1 <= panel_px + 4 else "white")
            f.draw_artist(ax)
        if self.help_dirty:
            bb = Bbox.from_extents(0.0, 0.225, 0.285, 0.43).transformed(f.transFigure)
            self._fill(bb, PANEL)
            self.help_text.draw(rend)
        self.bg = c.copy_from_bbox(f.bbox)

    def frame(self):
        self.tick()
        c, f = self.fig.canvas, self.fig
        if self.bg is None:
            c.draw_idle()
            return
        full = False
        if self.panel_dirty:
            self.panel_dirty = False
            self.dirty_axes.clear(); self.help_dirty = False
            self._redraw_panel()
            full = True
        elif self.dirty_axes or self.help_dirty:
            self._redraw_parts()
            self.dirty_axes.clear(); self.help_dirty = False
            full = True
        c.restore_region(self.bg)
        # A chart covers 90 s, so it does not need a new picture every frame:
        # every 2nd frame one chart is redrawn (in turn); the others, and all
        # charts on the frames between, are pasted from their saved pictures.
        k = (self.nframe // 2) % 3 if self.nframe % 2 == 0 else -1
        self.nframe += 1
        boxes = []
        for i, (x0, x1) in enumerate(self.chart_ext):
            bb = Bbox.from_extents(x0, 0.0, x1, 0.315).transformed(f.transFigure)
            if i == k or self.chart_imgs[i] is None:
                self.draw_charts(only=i)
                f.draw_artist(self.cax[i])
                self.chart_imgs[i] = c.copy_from_bbox(bb)
                boxes.append(bb)
            else:
                c.restore_region(self.chart_imgs[i])
        for a in (self.ax3, self.hud, self.fail_text):
            f.draw_artist(a)
        if full:
            c.blit(f.bbox)
        else:                                 # send only what changed to the screen
            c.blit(Bbox.from_extents(0.285, 0.315, 1.0, 1.0).transformed(f.transFigure))
            for bb in boxes:
                c.blit(bb)

    def snapshot(self, path):
        self.draw_charts()
        for a in self.anim_artists:
            a.set_animated(False)
        self.fig.savefig(path, dpi=80)
        for a in self.anim_artists:
            a.set_animated(True)

    def run(self):
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.frame)
        self.timer.start()
        plt.show()


# ================================================================ main
def selftest():
    """Headless check: frames, real mouse clicks on buttons, experiments, pictures."""
    import gc
    from matplotlib.backend_bases import MouseEvent
    lab = Lab()
    v = LabView(lab)
    c = v.fig.canvas
    c.draw()                                    # full draw once, as the window does
    real_tick = v.tick
    v.tick = lambda *a, **k: real_tick(dt_override=0.1)

    def click(ax, button=1):
        bb = ax.get_window_extent()
        x, y = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
        for name in ("button_press_event", "button_release_event"):
            c.callbacks.process(name, MouseEvent(name, c, x, y, button))

    def frames(n):
        t0 = time.perf_counter()
        for _ in range(n):
            v.frame()
        return (time.perf_counter() - t0) / n * 1000

    gc.collect()                                # the bug: unnamed buttons died here
    print(f"frame, speed 4x            : {frames(150):5.1f} ms   (test step 0.1 s)")
    v.tick = lambda *a, **k: real_tick(dt_override=0.04)
    print(f"frame, speed 4x, 25 fps    : {frames(150):5.1f} ms   (realistic step 0.04 s)")
    v.tick = lambda *a, **k: real_tick(dt_override=0.1)
    t_before = lab.t
    click(v.b_restart.ax); v.frame()
    print(f"Restart button             : t {t_before:.1f} -> {lab.t:.1f} s  {'OK' if lab.t < 1 else 'FAILED'}")
    lab.usv_p["m"] = 150.0; lab.rebuild_usv()
    click(v.b_defaults.ax); v.frame()
    print(f"Defaults button            : m = {lab.usv_p['m']}  {'OK' if lab.usv_p['m'] == 55.0 else 'FAILED'}")
    h0 = v.half; click(v.b_zin.ax); h1 = v.half; click(v.b_zout.ax)
    print(f"Zoom + / - buttons         : {h0:.0f} -> {h1:.1f} -> {v.half:.0f} m  {'OK' if h1 < h0 and abs(v.half - h0) < 1e-9 else 'FAILED'}")
    click(v.b_pause.ax); t1 = lab.t; frames(5); t2 = lab.t; click(v.b_pause.ax)
    print(f"Pause button               : {'OK' if t1 == t2 else 'FAILED'}")
    click(v.b_speed.ax)
    print(f"Speed button               : {v.speed}x  {'OK' if v.speed == 8 else 'FAILED'}")
    # rotate the 3D view with a mouse drag (no full redraw)
    bb = v.ax3.get_window_extent(); x, y = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    az0 = v.ax3.azim
    c.callbacks.process("button_press_event", MouseEvent("button_press_event", c, x, y, 1))
    c.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", c, x + 100, y, 1))
    c.callbacks.process("button_release_event", MouseEvent("button_release_event", c, x + 100, y, 1))
    print(f"Mouse rotation             : azim {az0:.0f} -> {v.ax3.azim:.0f}  {'OK' if v.ax3.azim != az0 else 'FAILED'}")
    print(f"frame, speed 8x            : {frames(60):5.1f} ms")
    sl = [w for w in v.dyn_widgets if isinstance(w, Slider)][0]
    sb = sl.ax.get_window_extent(); sy = (sb.y0 + sb.y1) / 2
    c.callbacks.process("button_press_event", MouseEvent("button_press_event", c, sb.x0 + 5, sy, 1))
    t0 = time.perf_counter()
    for i in range(20):
        c.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", c, sb.x0 + 5 + 4 * i, sy, 1))
        v.frame()
    c.callbacks.process("button_release_event", MouseEvent("button_release_event", c, sb.x0 + 85, sy, 1))
    print(f"frame while dragging slider: {(time.perf_counter() - t0) / 20 * 1000:5.1f} ms   m = {lab.usv_p['m']:.0f} kg")
    t0 = time.perf_counter()
    for _ in range(5):
        v.panel_dirty = True; v.frame()
    print(f"frame with whole panel     : {(time.perf_counter() - t0) / 5 * 1000:5.1f} ms  (only when switching group)")
    click(v.b_defaults.ax); v.frame()
    t0 = time.perf_counter()
    for _ in range(5):
        c.draw()
    print(f"old way, full redraw       : {(time.perf_counter() - t0) / 5 * 1000:5.1f} ms")
    v.speed = 4
    v.snapshot("lab_usv.png")
    click(v.rb_veh.ax)                          # centre of the vehicle box ~ "Drone"
    v.select_vehicle("quad"); v.rb_veh.set_active(1)
    frames(60)
    v.rb_group.set_active(4)
    v.snapshot("lab_quad.png")
    for veh in ("usv", "quad"):
        v.select_vehicle(veh)
        for b, (title, desc, f) in zip(v.exp_btns, EXPERIMENTS[veh]):
            click(b.ax)                         # real click on the experiment button
            frames(150)
            fail = lab.usv_fail if veh == "usv" else lab.quad_fail
            print(f"{veh:4s} | {title:22s} | t={lab.t:5.1f} s | {fail or 'ok'}")
    v.cam = "overview"; v.frame()
    v.snapshot("lab_overview.png")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        LabView(Lab()).run()
