"""
nav3d_lab.py -- 3-D view of navigation with the Kalman filter (boat or drone).

The same 3-D scene as dynamics_lab.py, but now the vehicle is run by
filter_world.py: true dynamics -> sensors -> Kalman filter -> pilot.

In the 3-D view you see TWO vehicles:
    solid vehicle + black line   = the TRUE vehicle
    blue "ghost" + blue/red line = where the FILTER thinks it is
                                   (this is what the pilot steers with)
    blue ring                    = the filter's own 2-sigma uncertainty (2DRMS)
    red dotted line              = the estimation error (ghost -> true)

Put these files in the same folder:
    dynamics_lab.py, filter_world.py, nav_filter.py, sensors.py,
    usv_3dof.py, quadrotor_6dof.py, controllers.py, environment.py
Run:
    python nav3d_lab.py
"""
import sys
import time
import textwrap

import numpy as np
import matplotlib
if "--selftest" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.transforms import Bbox

from dynamics_lab import (boat_shape, drone_shapes, to_world, densify, ned2enu,
                          ORANGE, BLUE, INK, MUTED, LINE, PANEL, SEA, SEA_GRID, DARK)
from filter_world import FilterWorld, USV_WP, QUAD_WP, distance_to_path
from nav_filter import IV, IPSI
from usv_3dof import rot2d, wrap_angle
from quadrotor_6dof import quat_to_rot

G = 9.81
DEG = np.pi / 180
RED = "#c62828"
GREEN = "#1b7f4c"
OUT_BG = "#fbe3df"
GHOST = "#2a78d6"


def rot_z(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


EXPLAIN = {
    ("usv", True): (
        "GNSS ON. Five times per second GNSS tells the filter where the boat is. "
        "Between two fixes the filter moves its estimate with the IMU (gyro + accelerometer). "
        "So the blue ghost sits on the real boat and the blue ring (2DRMS) stays small, about 2 m."),
    ("usv", False): (
        "GNSS OFF = dead reckoning. The filter only integrates the IMU and uses the compass for heading. "
        "Small sensor errors add up, so the ghost slowly leaves the real boat and the ring grows.\n"
        "Pilot = FILTER: the pilot keeps the GHOST on the dashed path. The REAL boat is therefore the path "
        "shifted by the estimation error (red dotted line), and nobody on board knows it."),
    ("quad", True): (
        "GNSS ON. GNSS fixes the horizontal position, the barometer the height, the compass the yaw. "
        "The ghost sits on the real drone and the ring is small."),
    ("quad", False): (
        "GNSS OFF = dead reckoning in 3-D. The drone flies TILTED, so its accelerometer sees gravity "
        "and motion mixed together. A tilt error of only 0.3 deg lets 9.81 x sin(0.3 deg) = 0.05 m/s^2 "
        "of gravity leak into the horizontal acceleration (HUD: 'gravity leak'). After 50 s that is "
        "2.5 m/s of speed error and tens of metres of position error. It grows with time squared.\n"
        "In sharp turns the baro and compass suddenly 'see' the tilt error and the estimate JUMPS: "
        "watch the ghost and the jerk chart."),
}
TRUTH_NOTE = ("\nPilot = TRUTH: the pilot reads the true state, so the real vehicle stays on the path "
              "and only the ghost (the estimate) wanders.")


class Nav3DLab:
    BOAT_SCALE, DRONE_SCALE = 7.0, 13.0
    WINDOW = 120.0                 # seconds shown in the charts
    TRAIL_DT = 0.5

    def __init__(self, seed=1):
        self.seed = seed
        self.veh = "usv"
        self.running, self.speed, self.cam, self.half = True, 4, "follow", 45.0
        self.outage_len = 60.0
        self.real_speed = 0.0
        self.fail = None
        self.last = time.perf_counter()
        self.world = FilterWorld(seed=seed, vehicle="usv")
        self._new_trails()

        plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                             "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                             "grid.color": LINE, "axes.spines.top": False, "axes.spines.right": False})
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        try:
            self.fig.canvas.manager.set_window_title("3-D navigation lab: true vehicle vs Kalman filter estimate")
        except Exception:
            pass
        self.fig.patches.append(plt.Rectangle((0, 0), 0.285, 1, transform=self.fig.transFigure,
                                              facecolor=PANEL, zorder=-1))
        self.title = self.fig.text(0.015, 0.965, "", fontsize=15, weight="bold", color=INK)
        self.fig.text(0.015, 0.943, "Dynamics + sensors + Kalman filter + pilot, in 3-D", color=MUTED)
        legend = [(INK, "solid vehicle + black line = TRUE vehicle"),
                  (GHOST, "blue ghost + blue line = filter estimate (GNSS on)"),
                  (RED, "red line = filter estimate while GNSS is OFF"),
                  (GHOST, "blue ring = filter's own uncertainty (2DRMS)"),
                  (RED, "red dotted = estimation error (ghost -> true)"),
                  (ORANGE, "orange dots = raw GNSS fixes"),
                  (MUTED, "grey dashed = planned path")]
        for i, (c, s) in enumerate(legend):
            self.fig.text(0.015, 0.905 - i * 0.021, "■", color=c, fontsize=10)
            self.fig.text(0.03, 0.905 - i * 0.021, s, color=INK, fontsize=8.6)
        self.explain = self.fig.text(0.015, 0.735, "", fontsize=8.6, color=INK, va="top")
        self.explain_key = None

        self.all_btns = []
        self._build_widgets()
        self._build_3d()
        self._build_charts()
        self.set_vehicle("usv")

        self.bg = None
        self.need_full = True
        self.anim_artists = [self.ax3, *self.cax, self.hud, self.banner, self.fail_text]
        for a in self.anim_artists:
            a.set_animated(True)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        self.drag, self.nframe = None, 0
        self.chart_imgs = [None, None, None]
        for ev, fn in (("button_press_event", self._on_press), ("button_release_event", self._on_release),
                       ("motion_notify_event", self._on_move), ("scroll_event", self._on_scroll)):
            self.fig.canvas.mpl_connect(ev, fn)

    # ============================================================ widgets
    def _btn(self, rect, label, cb, color="white"):
        ax = self.fig.add_axes(rect)
        b = Button(ax, label, color=color, hovercolor=color)
        b.label.set_fontsize(9)
        b.drawon = False

        def wrapped(e, cb=cb):
            cb(e)
            self.need_full = True          # repaint the panel once (new labels, colours)
        b.on_clicked(wrapped)
        self.all_btns.append(b)            # matplotlib keeps only weak links to handlers
        return b

    def _build_widgets(self):
        ax = self.fig.add_axes([0.105, 0.335, 0.125, 0.022], facecolor="#e1e8ed")
        self.sl_out = Slider(ax, "outage length [s]", 10, 180, valinit=self.outage_len, valstep=5,
                             valfmt="%.0f", color=ORANGE)
        self.sl_out.label.set_fontsize(9)
        self.sl_out.drawon = False
        self.sl_out.on_changed(self._on_outage_len)
        w, h = 0.13, 0.045
        x1, x2 = 0.015, 0.15
        self.b_veh = self._btn([x1, 0.265, w, h], "", self.on_vehicle)
        self.b_pilot = self._btn([x2, 0.265, w, h], "", self.on_pilot)
        self.b_gnss = self._btn([x1, 0.21, w, h], "", self.on_gnss)
        self.b_timed = self._btn([x2, 0.21, w, h], "", self.on_timed, color="#ffe9d6")
        self.b_cur = self._btn([x1, 0.155, w, h], "", self.on_current)
        self.b_noise = self._btn([x2, 0.155, w, h], "New noise", self.on_noise)
        self.b_pause = self._btn([0.015, 0.1, 0.085, h], "Pause", self.on_pause, color="#ffe0cc")
        self.b_restart = self._btn([0.105, 0.1, 0.085, h], "Restart", self.on_restart)
        self.b_speed = self._btn([0.195, 0.1, 0.085, h], "Speed 4x", self.on_speed)
        self.b_cam = self._btn([0.015, 0.045, 0.13, h], "View: follow", self.on_cam)
        self.b_zin = self._btn([0.935, 0.36, 0.022, 0.035], "+", lambda e: self.zoom(1 / 1.4))
        self.b_zout = self._btn([0.96, 0.36, 0.022, 0.035], "-", lambda e: self.zoom(1.4))
        self.fig.text(0.15, 0.06, "drag = rotate, wheel = zoom", fontsize=8, color=MUTED)

    def _update_labels(self):
        W = self.world
        self.title.set_text("3-D navigation lab: " + ("BOAT" if self.veh == "usv" else "DRONE"))
        self.b_veh.label.set_text("Vehicle: " + ("BOAT" if self.veh == "usv" else "DRONE"))
        self.b_pilot.label.set_text("Pilot: " + ("FILTER estimate" if W.pilot_mode == "estimate" else "TRUTH"))
        self.b_gnss.label.set_text("GNSS: ON (click = cut)" if W.gnss_on else "GNSS: OFF (click = restore)")
        self.b_gnss.color = "white" if W.gnss_on else OUT_BG
        self.b_gnss.ax.set_facecolor(self.b_gnss.color)
        self.b_timed.label.set_text(f"Timed outage: {self.outage_len:.0f} s")
        env = "Current" if self.veh == "usv" else "Wind"
        self.b_cur.label.set_text(f"{env}: {'ON' if W.current_on else 'OFF'}")
        self.b_pause.label.set_text("Pause" if self.running else "Resume")
        self.b_speed.label.set_text(f"Speed {self.speed}x")
        self.b_cam.label.set_text(f"View: {self.cam}")
        self._update_explain()

    def _update_explain(self):
        W = self.world
        key = (self.veh, W.gnss_on, W.pilot_mode)
        if key == self.explain_key:
            return
        self.explain_key = key
        txt = EXPLAIN[(self.veh, W.gnss_on)] + (TRUTH_NOTE if W.pilot_mode == "truth" else "")
        self.explain.set_text("\n".join(textwrap.fill(p, 64) for p in txt.split("\n")))
        self.need_full = True

    # ---- callbacks
    def set_vehicle(self, veh):
        W = self.world
        self.veh = veh
        self.world = FilterWorld(seed=self.seed, vehicle=veh, pilot_mode=W.pilot_mode,
                                 current_on=W.current_on)
        self.half = 45.0 if veh == "usv" else 50.0
        self.fail = None
        self._new_trails()
        self._prepare_shapes()
        self._reset_chart_data()
        self.explain_key = None
        self._update_labels()

    def on_vehicle(self, e):
        self.set_vehicle("quad" if self.veh == "usv" else "usv")

    def on_pilot(self, e):
        W = self.world
        W.set_pilot("truth" if W.pilot_mode == "estimate" else "estimate")
        self._update_labels()

    def on_gnss(self, e):
        self.world.set_gnss(not self.world.gnss_on)
        self._update_labels()

    def on_timed(self, e):
        self.world.start_timed_outage(self.outage_len)
        self._update_labels()

    def on_current(self, e):
        self.world.set_current(not self.world.current_on)
        self._update_labels()

    def on_noise(self, e):
        self.seed += 1
        self.world.reset(new_seed=self.seed)
        self._after_reset()

    def on_restart(self, e):
        self.world.reset()
        self._after_reset()

    def _after_reset(self):
        self.fail = None
        self.running = True
        self._new_trails()
        self._reset_chart_data()
        self._update_labels()

    def on_pause(self, e):
        self.running = not self.running
        self._update_labels()

    def on_speed(self, e):
        seq = [1, 2, 4, 8]
        self.speed = seq[(seq.index(self.speed) + 1) % len(seq)]
        self._update_labels()

    def on_cam(self, e):
        self.cam = "overview" if self.cam == "follow" else "follow"
        self._update_labels()

    def _on_outage_len(self, v):
        self.outage_len = float(v)
        self._update_labels()
        self.need_full = True

    def zoom(self, f):
        self.half = float(np.clip(self.half * f, 10, 600))

    # ============================================================ state read-out
    def _true_ned(self):
        x = self.world.x
        return np.array([x[0], x[1], x[2]]) if self.veh == "quad" else np.array([x[0], x[1], 0.0])

    def _est_ned(self):
        kf = self.world.kf
        if not kf.ready:
            return self._true_ned()
        return kf.p.copy() if self.veh == "quad" else np.array([kf.x[0], kf.x[1], 0.0])

    def _true_R(self):
        x = self.world.x
        return quat_to_rot(x[6:10]) if self.veh == "quad" else rot_z(x[2])

    def _est_R(self):
        kf = self.world.kf
        if not kf.ready:
            return self._true_R()
        return quat_to_rot(kf.q) if self.veh == "quad" else rot_z(kf.x[IPSI])

    def errors(self):
        """Numbers for the HUD."""
        W, kf = self.world, self.world.kf
        tp, ep = self._true_ned(), self._est_ned()
        d = {"pos": float(np.hypot(*(ep[:2] - tp[:2]))),
             "drms2": float(2 * np.sqrt(max(kf.P[0, 0] + kf.P[1, 1], 0.0))) if kf.ready else 0.0,
             "xte": distance_to_path(tp[0], tp[1], self.veh), "xte_est": distance_to_path(ep[0], ep[1], self.veh)}
        x = W.x
        if self.veh == "quad":
            d["vel"] = float(np.hypot(*(kf.v[:2] - x[3:5])))
            E = self._est_R() @ self._true_R().T            # small rotation: estimate vs truth (NED)
            th = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
            d["tilt"] = float(np.degrees(np.hypot(th[0], th[1])))
            d["leak"] = float(G * np.sin(np.hypot(th[0], th[1])))
            d["yaw"] = float(np.degrees(th[2]))
            d["alt"] = float(-(ep[2] - tp[2]))
        else:
            vt = rot2d(x[2]) @ x[3:5]
            d["vel"] = float(np.hypot(*(kf.x[IV] - vt))) if kf.ready else 0.0
            d["yaw"] = float(np.degrees(wrap_angle(kf.x[IPSI] - x[2]))) if kf.ready else 0.0
        return d

    # ============================================================ simulation
    def _new_trails(self):
        self.tr_true, self.tr_est, self.tr_on = [], [], []
        self.next_trail = 0.0

    def _sample_trail(self):
        W = self.world
        if W.t + 1e-9 >= self.next_trail:
            self.next_trail = W.t + self.TRAIL_DT
            self.tr_true.append(ned2enu(*self._true_ned()))
            self.tr_est.append(ned2enu(*self._est_ned()))
            self.tr_on.append(W.gnss_on)

    def advance(self, sim_dt):
        W = self.world
        end = W.t + sim_dt
        was_on = W.gnss_on
        while W.t < end - 1e-9 and self.fail is None:
            step = min(end - W.t, max(self.next_trail - W.t, 0.01))
            W.advance(step)
            self._sample_trail()
            if self.veh == "quad" and (W.x[2] >= 0 or not np.all(np.isfinite(W.x))):
                self.fail = "Drone HIT THE WATER (or lost control). Press Restart."
            if self.veh == "usv" and not np.all(np.isfinite(W.x)):
                self.fail = "Boat simulation failed. Press Restart."
        if W.gnss_on != was_on:                      # a timed outage ended
            self._update_labels()

    # ============================================================ 3-D view
    def _build_3d(self):
        ax = self.ax3 = self.fig.add_axes([0.29, 0.355, 0.7, 0.625], projection="3d")
        ax.view_init(elev=30, azim=-120)
        ax.set_axis_off()
        ax.patch.set_visible(False)
        ax.disable_mouse_rotation()
        self.sea = Poly3DCollection([np.zeros((4, 3))], facecolor=SEA, alpha=0.55, edgecolor="none")
        ax.add_collection3d(self.sea)
        self.grid_line, = ax.plot([], [], [], color=SEA_GRID, lw=0.6, alpha=0.8)
        self.north_line, = ax.plot([], [], [], color=INK, lw=2.5)
        self.north_text = ax.text(0, 0, 0, "N", color=INK, fontsize=11, weight="bold")
        self.path_line, = ax.plot([], [], [], ls=(0, (4, 3)), color=MUTED, lw=1.2)
        self.tr_true_line, = ax.plot([], [], [], color=INK, lw=1.6)
        self.tr_on_line, = ax.plot([], [], [], color=GHOST, lw=1.6)
        self.tr_off_line, = ax.plot([], [], [], color=RED, lw=1.8)
        self.shadow_true, = ax.plot([], [], [], color=INK, lw=0.8, alpha=0.5)
        self.shadow_est, = ax.plot([], [], [], color=GHOST, lw=0.8, alpha=0.5)
        self.ring, = ax.plot([], [], [], color=GHOST, lw=1.8)
        self.ring_shadow, = ax.plot([], [], [], color=GHOST, lw=1.0, alpha=0.45, ls=(0, (3, 2)))
        self.alt_bar, = ax.plot([], [], [], color=GHOST, lw=3, alpha=0.6, solid_capstyle="butt")
        self.err_line, = ax.plot([], [], [], color=RED, lw=1.8, ls=(0, (2, 2)))
        self.err_text = ax.text(0, 0, 0, "", color=RED, fontsize=9, weight="bold",
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        self.fix_sc = ax.scatter([], [], [], s=9, c=ORANGE, depthshade=False)
        # true vehicle and ghost (shapes are filled in _prepare_shapes)
        self.true_body = Poly3DCollection([np.zeros((3, 3))], edgecolors="#333333", linewidths=0.3)
        self.ghost_body = Poly3DCollection([np.zeros((3, 3))], facecolors=GHOST, edgecolors=GHOST,
                                           linewidths=0.6, alpha=0.33)
        ax.add_collection3d(self.true_body)
        ax.add_collection3d(self.ghost_body)
        self.true_lines = [ax.plot([], [], [], color=DARK, lw=2.0)[0] for _ in range(6)]
        self.ghost_lines = [ax.plot([], [], [], color=GHOST, lw=1.6, alpha=0.75)[0] for _ in range(6)]

        self.hud = self.fig.text(0.30, 0.958, "", family="monospace", fontsize=8.8, color=INK, va="top",
                                 bbox=dict(facecolor="white", edgecolor=LINE, boxstyle="round,pad=0.5"))
        self.banner = self.fig.text(0.98, 0.958, "", ha="right", va="top", fontsize=12, weight="bold",
                                    color="white", bbox=dict(facecolor=GREEN, edgecolor="none",
                                                             boxstyle="round,pad=0.45"))
        self.fail_text = self.fig.text(0.635, 0.66, "", ha="center", fontsize=12, weight="bold", color=RED,
                                       bbox=dict(facecolor="white", edgecolor=RED, boxstyle="round,pad=0.6"))
        self.fail_text.set_visible(False)
        self.fig.text(0.985, 0.322, "vehicles drawn larger than real; grid = 50 m", ha="right",
                      fontsize=8, color=MUTED)

    def _prepare_shapes(self):
        if self.veh == "usv":
            faces, cols = boat_shape()
            self.faces, self.scale = faces, self.BOAT_SCALE
            self.lines_body = []
            self.true_body.set_facecolors(cols)
        else:
            faces, cols, rotors, arms = drone_shapes(self.world.quad.p.arm)
            self.faces, self.scale = faces[:6] + faces[6:12], self.DRONE_SCALE
            self.lines_body = arms + rotors
            self.true_body.set_facecolors(cols[:12])
        wp = USV_WP if self.veh == "usv" else QUAD_WP
        self.path_pts = densify(np.array([[p[1], p[0], (-p[2] if len(p) > 2 else 0.0)] for p in wp]))
        for ln in self.true_lines + self.ghost_lines:
            ln.set_data_3d([], [], [])

    def _view_box(self, tp, ep):
        """Centre and half-width of the visible square (East, North) and the height range."""
        t_enu, e_enu = np.array(ned2enu(*tp)), np.array(ned2enu(*ep))
        if self.cam == "overview":
            if self.veh == "usv":
                cx, cy, h = 90.0, 150.0, 190.0
            else:
                cx, cy, h = 90.0, 200.0, 240.0
            far = max(abs(t_enu[0] - cx), abs(t_enu[1] - cy), abs(e_enu[0] - cx), abs(e_enu[1] - cy))
            h = max(h, far + 30)
        else:
            cx, cy = (t_enu[0] + e_enu[0]) / 2, (t_enu[1] + e_enu[1]) / 2
            d = np.hypot(*(t_enu[:2] - e_enu[:2]))
            h = max(self.half, 0.6 * d + 15)
        if self.veh == "usv":
            return cx, cy, h, 0.0, 0.5 * h
        alt = max(t_enu[2], e_enu[2])
        return cx, cy, h, 0.0, max(0.5 * h, alt + 0.3 * h)

    @staticmethod
    def _clip(P, box):
        cx, cy, h, z0, z1 = box
        P = np.array(P, dtype=float).reshape(-1, 3)
        m = (np.abs(P[:, 0] - cx) > h) | (np.abs(P[:, 1] - cy) > h) | (P[:, 2] < z0 - 1) | (P[:, 2] > z1)
        P[m] = np.nan
        return P

    @staticmethod
    def _set(line, P):
        P = np.asarray(P, float).reshape(-1, 3)
        line.set_data_3d(P[:, 0], P[:, 1], P[:, 2])

    def _pose_world(self, ned, R):
        pos = np.array(ned, float)
        if self.veh == "usv":
            pos[2] = -0.4
        faces = [to_world(f, pos, R, self.scale) for f in self.faces]
        lines = [to_world(l, pos, R, self.scale) for l in self.lines_body]
        return faces, lines

    def draw_3d(self):
        W, ax, kf = self.world, self.ax3, self.world.kf
        tp, ep = self._true_ned(), self._est_ned()
        box = self._view_box(tp, ep)
        cx, cy, h, z0, z1 = box
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h); ax.set_zlim(z0, z1)
        zbox = min(z1 - z0, 0.9 * h)      # tall scenes (drone high above a small patch) are squeezed vertically
        try:
            ax.set_box_aspect((2 * h, 2 * h, zbox), zoom=1.35)
        except TypeError:
            ax.set_box_aspect((2 * h, 2 * h, zbox))
        self.sea.set_verts([[(cx - h, cy - h, 0), (cx + h, cy - h, 0), (cx + h, cy + h, 0), (cx - h, cy + h, 0)]])
        step = 50 if h < 400 else 100
        segs = []
        for gx in np.arange(np.ceil((cx - h) / step) * step, cx + h, step):
            segs += [(gx, cy - h, 0), (gx, cy + h, 0), (np.nan,) * 3]
        for gy in np.arange(np.ceil((cy - h) / step) * step, cy + h, step):
            segs += [(cx - h, gy, 0), (cx + h, gy, 0), (np.nan,) * 3]
        self._set(self.grid_line, np.array(segs) if segs else np.full((1, 3), np.nan))
        nx, ny = cx - 0.85 * h, cy - 0.85 * h
        self._set(self.north_line, [[nx, ny, 0.5], [nx, ny + 0.25 * h, 0.5]])
        self.north_text.set_position((nx, ny + 0.3 * h))
        self.north_text.set_3d_properties(0.5, None)
        self._set(self.path_line, self._clip(self.path_pts, box))

        # trails: true (black), estimate blue while GNSS on, red while off
        t_now, e_now = ned2enu(*tp), ned2enu(*ep)
        PT = np.array(self.tr_true + [t_now])
        PE = np.array(self.tr_est + [e_now])
        on = np.array(self.tr_on + [W.gnss_on], bool)
        off = ~on
        keep_off = off | np.r_[off[1:], False]          # join the red line to the last blue point
        keep_on = on | np.r_[on[1:], False]
        P_on, P_off = PE.copy(), PE.copy()
        P_on[~keep_on] = np.nan
        P_off[~keep_off] = np.nan
        self._set(self.tr_true_line, self._clip(PT, box))
        self._set(self.tr_on_line, self._clip(P_on, box))
        self._set(self.tr_off_line, self._clip(P_off, box))

        # vehicles
        faces_t, lines_t = self._pose_world(tp, self._true_R())
        faces_e, lines_e = self._pose_world(ep, self._est_R())
        self.true_body.set_verts(faces_t)
        self.ghost_body.set_verts(faces_e)
        for i in range(6):
            self._set(self.true_lines[i], lines_t[i] if i < len(lines_t) else np.full((1, 3), np.nan))
            self._set(self.ghost_lines[i], lines_e[i] if i < len(lines_e) else np.full((1, 3), np.nan))

        # uncertainty ring (2 sigma) around the estimate, and its shadow on the sea
        if kf.ready:
            a, b, ang = kf.pos_ellipse(2.0)
            s = np.linspace(0, 2 * np.pi, 73)
            u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            v = np.array([-u[1], u[0]])
            pts = np.outer(a * np.cos(s), u) + np.outer(b * np.sin(s), v)
            z = e_now[2] if self.veh == "quad" else 0.3
            ring = np.column_stack([e_now[0] + pts[:, 0], e_now[1] + pts[:, 1], np.full(len(s), z)])
            self._set(self.ring, self._clip(ring, box))
            if self.veh == "quad":
                sh = ring.copy(); sh[:, 2] = 0.3
                self._set(self.ring_shadow, self._clip(sh, box))
                sz = 2 * np.sqrt(max(kf.P[2, 2], 0.0))
                self._set(self.alt_bar, self._clip([[e_now[0], e_now[1], e_now[2] - sz],
                                                    [e_now[0], e_now[1], e_now[2] + sz]], box))
            else:
                self._set(self.ring_shadow, np.full((1, 3), np.nan))
                self._set(self.alt_bar, np.full((1, 3), np.nan))
        # drone: vertical drop lines to the sea help to see depth
        if self.veh == "quad":
            self._set(self.shadow_true, self._clip([[t_now[0], t_now[1], 0.2], t_now], box))
            self._set(self.shadow_est, self._clip([[e_now[0], e_now[1], 0.2], e_now], box))
        else:
            self._set(self.shadow_true, np.full((1, 3), np.nan))
            self._set(self.shadow_est, np.full((1, 3), np.nan))

        # estimation error: ghost -> true
        err = np.linalg.norm(np.array(t_now) - np.array(e_now))
        if err > 0.3:
            zt = t_now[2] + (1.5 if self.veh == "usv" else 0.0)
            ze = e_now[2] + (1.5 if self.veh == "usv" else 0.0)
            self._set(self.err_line, self._clip([[e_now[0], e_now[1], ze], [t_now[0], t_now[1], zt]], box))
            mid = ((t_now[0] + e_now[0]) / 2, (t_now[1] + e_now[1]) / 2, (zt + ze) / 2 + 0.06 * h)
            self.err_text.set_position(mid[:2]); self.err_text.set_3d_properties(mid[2], None)
            self.err_text.set_text(f"{err:.1f} m" if err > 2 else "")
        else:
            self._set(self.err_line, np.full((1, 3), np.nan))
            self.err_text.set_text("")

        # raw GNSS fixes of the last 8 s
        fx = [f for f in W.gnss_fixes[-60:] if f[0] > W.t - 8.0]
        if fx:
            F = np.array(fx)
            zf = np.full(len(F), t_now[2] if self.veh == "quad" else 0.5)
            P = self._clip(np.column_stack([F[:, 2], F[:, 1], zf]), box)
            self.fix_sc._offsets3d = (P[:, 0], P[:, 1], P[:, 2])
        else:
            self.fix_sc._offsets3d = ([], [], [])

    # ============================================================ HUD
    def hud_text(self):
        W = self.world
        d = self.errors()
        rows = [f"t = {W.t:6.1f} s  (x{self.real_speed:.1f})    pilot steers with: "
                f"{'FILTER estimate' if W.pilot_mode == 'estimate' else 'TRUTH'}",
                f"position error   {d['pos']:7.2f} m     filter's 2DRMS {d['drms2']:7.2f} m",
                f"distance from path: TRUE {d['xte']:6.2f} m,  pilot thinks {d['xte_est']:6.2f} m",
                f"velocity error   {d['vel']:7.2f} m/s"]
        if self.veh == "quad":
            rows += [f"tilt error       {d['tilt']:7.3f} deg  -> gravity leak {d['leak']:6.3f} m/s^2",
                     f"yaw error        {d['yaw']:7.2f} deg   altitude error {d['alt']:6.2f} m"]
        else:
            rows += [f"heading error    {d['yaw']:7.2f} deg"]
        return "\n".join(rows)

    def banner_text(self):
        W = self.world
        if W.gnss_on:
            return "GNSS ON", GREEN
        t0 = W.outages[-1][0] if W.outages else W.t
        s = f"GNSS OFF for {W.t - t0:4.0f} s"
        if W.outage_end is not None:
            s += f"  (back in {max(W.outage_end - W.t, 0):3.0f} s)"
        return s + "  - dead reckoning", RED

    # ============================================================ charts
    def _build_charts(self):
        self.cax = [self.fig.add_axes([0.33 + i * 0.225, 0.07, 0.185, 0.2]) for i in range(3)]
        self.chart_ext = [(0.29, 0.522), (0.522, 0.747), (0.747, 1.0)]
        titles = [("Position error  |estimate - true|  [m]", "blue = error, band = filter's 2DRMS"),
                  ("Distance from planned path  [m]", "black = TRUE, blue dashed = pilot believes"),
                  ("Jerk of the TRUE motion  [m/s$^3$]", "smoothness: peaks = turns, sudden corrections")]
        ax0, ax1, ax2 = self.cax
        for ax, (t, n) in zip(self.cax, titles):
            ax.set_title(t, loc="left", fontsize=9.5, weight="bold", color=INK)
            ax.set_xlabel("time [s]   (" + n + ")", fontsize=7.8, color=MUTED)
        self.l_err, = ax0.plot([], [], color=GHOST, lw=1.6)
        self.l_xte, = ax1.plot([], [], color=INK, lw=1.5)
        self.l_xte_e, = ax1.plot([], [], color=GHOST, lw=1.4, ls="--")
        self.l_jerk, = ax2.plot([], [], color=ORANGE, lw=1.0)
        self.chart_extra = [[], [], []]

    def _reset_chart_data(self):
        self.chart_imgs = [None, None, None]

    def draw_charts(self, only=None):
        W = self.world
        if len(W.hist) < 2:
            return
        h = W.hist.tail(("t", "pN", "pE", "eN", "eE", "sN", "sE", "gnss", "xte", "xte_est", "jerk"), self.WINDOW)
        t = h["t"]
        t_end = max(t[-1], self.WINDOW)
        m = t >= t_end - self.WINDOW
        t = t[m]
        err = np.hypot(h["eN"][m] - h["pN"][m], h["eE"][m] - h["pE"][m])
        band = 2 * np.sqrt(h["sN"][m] ** 2 + h["sE"][m] ** 2)
        off = h["gnss"][m] < 0.5
        series = {0: [(self.l_err, err)], 1: [(self.l_xte, h["xte"][m]), (self.l_xte_e, h["xte_est"][m])],
                  2: [(self.l_jerk, h["jerk"][m])]}
        for i, ax in enumerate(self.cax):
            if only is not None and i != only:
                continue
            for a in self.chart_extra[i]:
                a.remove()
            self.chart_extra[i] = []
            hi = 1.0
            for ln, y in series[i]:
                ln.set_data(t, y)
                hi = max(hi, float(np.nanmax(y)))
            if i == 0:
                hi = max(3.0, 1.3 * hi, min(float(band.max()), 2.5 * hi))
                self.chart_extra[i].append(ax.fill_between(t, 0, band, color=GHOST, alpha=0.15, lw=0))
            else:
                hi *= 1.25
            if off.any():
                self.chart_extra[i].append(ax.fill_between(t, 0, hi, where=off, color=OUT_BG, lw=0, zorder=0))
            ax.set_xlim(t_end - self.WINDOW, t_end)
            ax.set_ylim(0, hi)

    # ============================================================ loop
    def tick(self, dt_override=None):
        now = time.perf_counter()
        dt = dt_override if dt_override is not None else min(now - self.last, 0.1)
        self.last = now
        sim_dt = dt * self.speed if (self.running and self.fail is None) else 0.0
        if sim_dt > 0:
            self.advance(sim_dt)
        self.real_speed = 0.8 * self.real_speed + 0.2 * (sim_dt / max(dt, 1e-3))
        self.draw_3d()
        self.hud.set_text(self.hud_text())
        s, c = self.banner_text()
        self.banner.set_text(s)
        self.banner.get_bbox_patch().set_facecolor(c)
        self.fail_text.set_visible(self.fail is not None)
        if self.fail:
            self.fail_text.set_text(self.fail)

    def _on_draw(self, event):
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.chart_imgs = [None, None, None]
        self.draw_charts()
        for a in self.anim_artists:
            self.fig.draw_artist(a)

    def frame(self):
        self.tick()
        c, f = self.fig.canvas, self.fig
        if self.bg is None or self.need_full:
            self.need_full = False
            c.draw()                   # widgets and panel; animated parts are added in _on_draw
            c.blit(f.bbox)
            return
        c.restore_region(self.bg)
        # one chart gets a new picture every 2nd frame; the others are pasted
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
        for a in (self.ax3, self.hud, self.banner, self.fail_text):
            f.draw_artist(a)
        c.blit(Bbox.from_extents(0.285, 0.315, 1.0, 1.0).transformed(f.transFigure))
        for bb in boxes:
            c.blit(bb)

    # ---- mouse: rotate and zoom the 3-D view without a full redraw
    def _on_press(self, e):
        if e.inaxes is self.ax3 and e.button == 1:
            self.drag = (e.x, e.y, self.ax3.elev, self.ax3.azim)
        elif e.inaxes is self.sl_out.ax:
            self.need_full = True

    def _on_release(self, e):
        self.drag = None

    def _on_move(self, e):
        if self.drag is not None and e.x is not None:
            x0, y0, el, az = self.drag
            self.ax3.view_init(elev=float(np.clip(el - (e.y - y0) * 0.3, 2, 89)), azim=az - (e.x - x0) * 0.4)

    def _on_scroll(self, e):
        if e.inaxes is self.ax3:
            self.zoom(1 / 1.15 if e.button == "up" else 1.15)

    def snapshot(self, path, dpi=80):
        self.tick(dt_override=0.0)
        self.draw_charts()
        for a in self.anim_artists:
            a.set_animated(False)
        self.fig.savefig(path, dpi=dpi)
        for a in self.anim_artists:
            a.set_animated(True)
        self.need_full = True

    def run(self):
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.frame)
        self.timer.start()
        plt.show()


# ================================================================ self-test
def selftest():
    import gc
    from matplotlib.backend_bases import MouseEvent
    v = Nav3DLab(seed=1)
    c = v.fig.canvas
    c.draw()
    real_tick = v.tick
    v.tick = lambda *a, **k: real_tick(dt_override=0.1)

    def click(b):
        bb = b.ax.get_window_extent()
        x, y = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
        for name in ("button_press_event", "button_release_event"):
            c.callbacks.process(name, MouseEvent(name, c, x, y, 1))

    def frames(n):
        t0 = time.perf_counter()
        for _ in range(n):
            v.frame()
        return (time.perf_counter() - t0) / n * 1000

    def run_to(t):
        while v.world.t < t:
            v.advance(1.0)

    gc.collect()
    print(f"frame boat, speed 4x : {frames(100):5.1f} ms")
    run_to(230); frames(3)
    v.snapshot("nav3d_boat_on.png")
    click(v.b_gnss); frames(2)
    print("GNSS button          :", "OK" if not v.world.gnss_on else "FAILED")
    run_to(330); frames(3)
    v.snapshot("nav3d_boat_outage.png")
    click(v.b_gnss)
    print("GNSS restore         :", "OK" if v.world.gnss_on else "FAILED")
    click(v.b_pilot)
    print("Pilot button         :", v.world.pilot_mode)
    click(v.b_pilot)
    click(v.b_cur)
    print("Current button       :", v.world.current_on)
    click(v.b_cur)
    click(v.b_timed)
    print("Timed outage         :", "OK" if v.world.outage_end is not None else "FAILED")
    click(v.b_restart); frames(1)
    print("Restart              :", "OK" if v.world.t < 1 else "FAILED")
    click(v.b_noise)
    print("New noise            : seed", v.seed)
    click(v.b_pause); t1 = v.world.t; frames(3)
    print("Pause                :", "OK" if v.world.t == t1 else "FAILED")
    click(v.b_pause)
    click(v.b_speed); print("Speed                :", v.speed); click(v.b_speed); click(v.b_speed); click(v.b_speed)
    bb = v.ax3.get_window_extent(); x, y = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    az0 = v.ax3.azim
    for name, xx in (("button_press_event", x), ("motion_notify_event", x + 80), ("button_release_event", x + 80)):
        c.callbacks.process(name, MouseEvent(name, c, xx, y, 1))
    print("Mouse rotation       :", "OK" if v.ax3.azim != az0 else "FAILED")
    v.ax3.view_init(elev=30, azim=-120)
    click(v.b_veh)
    print("Vehicle button       :", v.veh)
    v.seed = 1; v.world.reset(new_seed=1); v._after_reset()
    print(f"frame drone, speed 4x: {frames(100):5.1f} ms")
    run_to(64); v.world.set_gnss(False); v._update_labels()
    run_to(150); frames(3)
    v.snapshot("nav3d_drone_outage.png")
    run_to(190); frames(3)
    v.cam = "overview"; v._update_labels(); frames(2)
    v.snapshot("nav3d_drone_overview.png")
    v.cam = "follow"
    click(v.b_cam); print("View button          :", v.cam)
    print("drone fail:", v.fail)
    print("all checks done")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        Nav3DLab().run()
