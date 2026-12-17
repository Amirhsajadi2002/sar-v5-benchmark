"""
filter_lab.py -- Interactive lab: the normal Kalman filter, the MODEL-BASED Kalman filter and the
MODEL-BASED filter that also ESTIMATES the water current (boat) / the wind (drone), side by side.

Needs, in the same folder:
    usv_3dof.py, quadrotor_6dof.py, controllers.py, environment.py, sensors.py,
    nav_filter.py, filter_world.py, model_nav.py, model_world.py

Two filters run on exactly the same sensor data:
    BLUE  = normal filter       (IMU predicts; GNSS, compass, barometer correct)
    GREEN = model-based filter  (the same + a virtual vehicle driven by the propeller speeds)
    PURPLE= model + current     (the same as green + the current / wind as 2 more states)
Buttons: "Pilot" chooses which estimate steers the vehicle; "Model error" makes the
filter's vehicle model wrong by 0, 10 or 20 % (random sign per parameter); the water
current / wind switch shows what happens when the model's "no current" assumption is false.

Run:
    python filter_lab.py

What you see
    * The boat sails the same path, with the same sensors, as in sensor_lab.py.
    * The sensor outputs now go into a simple GNSS/INS Kalman filter (nav_filter.py).
    * Closed loop: the pilot steers with the FILTER ESTIMATE (button "Pilot" switches
      to the true state, scenario S0, for comparison).
    * Cut the GNSS (button, or a timed outage) and watch the error and the
      filter's own uncertainty (2-sigma) grow, then shrink when GNSS returns.
    * Smoothness: the boat's true distance from the planned path, and the jerk of
      its true motion (Gorska & Theotokatos, 2026). The water current acting on the
      boat can be switched on and off (the filter never knows about it).
"""
import sys
import textwrap
import time

import numpy as np
import matplotlib
if "--selftest" in sys.argv and __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.transforms import Bbox, blended_transform_factory
from matplotlib.patches import Ellipse, Polygon
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from filter_world import FilterWorld, outage_stats, smoothness, USV_WP, QUAD_WP
from model_world import ModelWorld, gorska_jerk, gorska_table
from quadrotor_6dof import quat_to_euler
from sensors import DEG

ORANGE, BLUE, AQUA, YELLOW, RED = "#e2570f", "#2a78d6", "#1baf7a", "#eda100", "#b42318"
GREEN = "#138a4b"                    # model-based filter
PURPLE = "#7a3fb0"                   # model-based filter + current / wind estimation
INK, MUTED, LINE, PANEL = "#13212b", "#586a76", "#d3dce2", "#f4f7f9"
OUT_FILL = "#fde3df"
LEFT = 0.27
WINDOW = 300.0                       # seconds shown in the time plots


def _radio(ax, labels, active=0):
    try:
        return RadioButtons(ax, labels, active=active, useblit=False)
    except TypeError:
        return RadioButtons(ax, labels, active=active)


# what the bottom chart can show: (label, true key, estimate key, sigma key, factor, unit, kind)
#   kind "err": plot estimate - truth with +-2 sigma around zero (both filters)
#   kind "est": plot truth and estimate with +-2 sigma around the estimate
STATE_VIEWS = [
    ("Jerk of trajectories (Gorska)", "", "", "", 1.0, "m/s$^3$", "gjerk"),
    ("Jerk of TRUE motion (100 Hz)", "jerk", "jerk", "jerk", 1.0, "m/s$^3$", "jerk"),
    ("Velocity error", "vN", "evN", "svN", 1.0, "m/s", "verr"),
    ("Model: speed (virtual vs true)", "mu_true", "mu", "", 1.0, "m/s", "mspeed"),
    ("Model trust (adaptive)", "", "sb", "", 1.0, "m/s", "trust"),
    ("Current / wind: estimate vs true", "fN_true", "fN", "sfN", 1.0, "m/s", "flow"),
    ("Heading (yaw) error", "psi", "epsi", "spsi", 1 / DEG, "deg", "err"),
    ("Altitude error (drone)", "alt", "ealt", "salt", 1.0, "m", "err"),
    ("Gyro bias", "bg", "ebg", "sbg", 1 / DEG, "deg/s", "est"),
    ("Accel bias x (forward)", "bax", "ebax", "sbax", 1.0, "m/s$^2$", "est"),
    ("Accel bias y (right)", "bay", "ebay", "sbay", 1.0, "m/s$^2$", "est"),
    ("GNSS slow error North", "cN", "ecN", "scN", 1.0, "m", "est"),
    ("Compass slow error", "cpsi", "ecpsi", "scpsi", 1 / DEG, "deg", "est"),
]
VIEW_HELP = [
    "Jerk = third time derivative of the POSITION of a trajectory (Gorska & Theotokatos 2026). Computed the same "
    "way (5 Hz, third difference) for: true path (black), raw GNSS (orange), normal filter (blue), model-based "
    "filter (green), model + current (purple). Log scale. Lower is smoother, but only CLOSE TO THE BLACK LINE is right. Big spike = the "
    "estimate jumps when GNSS comes back.",
    "Jerk of the TRUE motion (100 Hz, from the true acceleration). Peaks = turns and sudden corrections. "
    "J = integral of jerk^2 dt (smaller = smoother).",
    "Velocity error |estimate - true|: blue = normal filter with its 2DRMS band, green = model-based filter "
    "(dashed green = its 2DRMS), purple = model + current. In an outage the normal filter's error grows with the unlearned accelerometer bias; "
    "the virtual vehicle holds the model-based one.",
    "Speed of the VIRTUAL vehicle (green; purple = the one of the model + current filter) and the true speed "
    "relative to the water/air (black dashed): boat = "
    "forward speed u (body frame), drone = North velocity. "
    "The model is FIXED (calibrated before the mission): with a wrong model the two speeds differ, and nothing "
    "in the model is changed to hide that; the filter only trusts the model less (view 'Model trust').",
    "Model trust: sigma_b = how much the filter thinks the model velocity may be off (a slow error, never "
    "estimated). Solid = sigma_b of green / purple, dotted = the part from the calibration uncertainty (slider). "
    "While GNSS is on, if the model keeps disagreeing with the GNSS-anchored INS (mean of the last 10 s), sigma_b "
    "grows = the model is trusted less. Without GNSS sigma_b is frozen. Button 'Adaptive' switches the growth off.",
    "The current (boat) or wind (drone) that the PURPLE filter estimates: solid purple = North, dashed purple = "
    "East, band = 2 sigma of North; black = true North, grey = true East (the filters never see these). It is "
    "learned while GNSS is on; in an outage it stays at the last value and its 2 sigma grows. The green and blue "
    "filters assume it is zero.",
    "Heading error = estimated heading - true heading (blue normal, green model-based, purple model + current). The compass keeps it "
    "bounded, so a GNSS outage hardly changes it.",
    "Altitude error of the drone (blue normal, green model-based, purple model + current): barometer and GNSS keep it bounded. The boat "
    "has no altitude state.",
    "The filter does not know the gyro bias; it learns it. Dashed = true bias. Blue normal, green model-based, "
    "purple model + current.",
    "Accelerometer bias on the forward axis (blue normal filter). Learned only while GNSS is on.",
    "Accelerometer bias on the sideways axis (blue normal filter). A bias that is NOT learned is integrated twice: "
    "position error = 1/2 b t^2.",
    "GNSS has a slow error (it wanders for about a minute). The filter keeps it as a state of its own.",
    "Hard-iron error of the compass (constant, about 3 deg) + slow drift (blue normal filter).",
]

EQ_TEXT = (r"$\mathbf{Predict}$ (IMU, 100 Hz):  $\hat{\mathbf{x}}^- = f(\hat{\mathbf{x}}, \tilde{\omega}, \tilde{\mathbf{f}})$,"
           r"   $\mathbf{P}^- = \mathbf{F}\mathbf{P}\mathbf{F}^\top+\mathbf{Q}$" "\n"
           r"$\mathbf{Correct}$ (GNSS 5 Hz, compass 20 Hz):  $\mathbf{K}=\mathbf{P}^-\mathbf{H}^\top"
           r"(\mathbf{H}\mathbf{P}^-\mathbf{H}^\top+\mathbf{R})^{-1}$" "\n"
           r"$\hat{\mathbf{x}} = \hat{\mathbf{x}}^- + \mathbf{K}(\mathbf{z}-h(\hat{\mathbf{x}}^-))$,"
           r"   $\mathbf{P} = (\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}^-$" "\n"
           r"$\mathbf{Model}$ (green, fixed): $\mathbf{M}\dot{\nu}_m=\tau(k\,n^2)-\mathbf{C}\nu_m-\mathbf{D}\nu_m$"
           r"; 10 Hz: $0=\mathbf{v}_{INS}-\nu_m-\mathbf{b}$, $\sigma_b$ adaptive" "\n"
           r"$\mathbf{+\,current}$ (purple): states $c_N, c_E$ (random walk); 10 Hz: "
           r"$0=\mathbf{R}^\top(\mathbf{v}_{INS}-\mathbf{c})-\nu_m$")


class FilterLab:
    REGIONS = {"map": (LEFT, 0.375, 0.64, 0.955), "pos": (0.64, 0.665, 1.0, 0.955),
               "vel": (0.64, 0.375, 1.0, 0.665), "state": (LEFT, 0.0, 1.0, 0.33)}

    def __init__(self, world, fig=None, reset_fn=None, embedded=False):
        """fig: draw into this matplotlib Figure (used when the lab is a tab of sar_nav_studio.py).
        reset_fn(new_seed=None): how to restart the run (the studio re-applies its parameters).
        embedded: the vehicle is chosen outside (studio left panel), not with the lab's own button."""
        self.w = world
        self.embedded = embedded
        self.reset_fn = reset_fn
        self.running, self.speed = True, 4
        self.half = 60.0 if world.vehicle == "usv" else 150.0
        self.view = 0                  # index into STATE_VIEWS (start with the Gorska jerk)
        self.outage_len = 60.0
        self.last = time.perf_counter()
        self.real_speed = 0.0
        self.all_btns, self.widgets = [], []
        self.nframe, self.bg, self.imgs = 0, None, {}
        self.panel_dirty, self.dirty_axes, self.help_dirty = True, set(), False
        self.hover_ax = self.pressed_ax = None
        self.help_clock = 0.0

        plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                             "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                             "grid.color": LINE, "axes.spines.top": False, "axes.spines.right": False})
        if fig is None:
            self.fig = plt.figure(figsize=(16, 9), facecolor="white")
            try:
                self.fig.canvas.manager.set_window_title("Kalman filter lab: normal vs model-based")
            except Exception:
                pass
        else:
            self.fig = fig
        self.fig.patches.append(plt.Rectangle((0, 0), LEFT, 1, transform=self.fig.transFigure,
                                              facecolor=PANEL, zorder=-1))
        self.title = self.fig.text(0.015, 0.965, "", fontsize=15, weight="bold", color=INK)
        self.subtitle = self.fig.text(0.015, 0.943, "", color=MUTED, fontsize=8.6)
        self._titles()
        self.fig.text(0.015, 0.918, EQ_TEXT, fontsize=8.2, color=INK, va="top", linespacing=1.6)
        self.live_text = self.fig.text(0.015, 0.79, "", fontsize=7.6, color=INK, va="top", family="monospace")
        self.help_text = self.fig.text(0.015, 0.418, "", fontsize=7.3, color=INK, va="top")
        self.hud = self.fig.text(LEFT + 0.015, 0.345, "", family="monospace", fontsize=8.6, color=INK, va="center")

        handles = [Line2D([], [], color=INK, lw=1.6, label="true"),
                   Line2D([], [], color=BLUE, lw=1.6, label="NORMAL filter"),
                   Line2D([], [], color=RED, lw=1.8, label="normal filter, GNSS OFF"),
                   Line2D([], [], color=GREEN, lw=1.8, label="MODEL-BASED filter"),
                   Line2D([], [], color=PURPLE, lw=1.8, label="MODEL + CURRENT filter"),
                   Line2D([], [], color=ORANGE, lw=0, marker=".", label="GNSS fix (raw)"),
                   Patch(color=BLUE, alpha=0.18, label="$\\pm 2\\sigma$ (2DRMS)"),
                   Line2D([], [], color=MUTED, lw=1.4, ls="--", label="what the pilot believes"),
                   Patch(color=OUT_FILL, label="GNSS outage")]
        self.fig.legend(handles=handles, loc="center left", bbox_to_anchor=(LEFT + 0.005, 0.975), ncol=9,
                        fontsize=7.3, frameon=False, handlelength=1.6, columnspacing=1.0)

        self._widgets()
        self._axes()
        self._artists()
        self.update_help()

        self.anim = [self.ax_map, self.ax_pos, self.ax_vel, self.ax_state, self.hud]
        for a in self.anim:
            a.set_animated(True)
        c = self.fig.canvas
        c.mpl_connect("draw_event", self._on_draw)
        for ev, fn in (("button_press_event", self._on_press), ("button_release_event", self._on_release),
                       ("motion_notify_event", self._on_move), ("scroll_event", self._on_scroll)):
            c.mpl_connect(ev, fn)

    # ------------------------------------------------------------ widgets
    def _btn(self, rect, label, cb, color="white"):
        ax = self.fig.add_axes(rect)
        b = Button(ax, label, color=color, hovercolor="#e1e8ed")
        b.label.set_fontsize(8.5)
        b.drawon = False
        b.on_clicked(cb)
        self.all_btns.append(b)              # keep a reference, or the button stops working
        return b

    def _logslider(self, rect, label, init, cb):
        ax = self.fig.add_axes(rect, facecolor="#e1e8ed")
        s = Slider(ax, label, -1.0, 1.0, valinit=np.log10(init), valstep=0.05, color=ORANGE)
        s.label.set_fontsize(8)
        s.valtext.set_text(f"x{init:.2g}")

        def changed(v):
            s.valtext.set_text(f"x{10 ** v:.2g}")
            cb(10 ** v)
        s.on_changed(changed)
        s.drawon = False
        self.widgets.append(s)
        return s

    def _widgets(self):
        f = self.fig
        y0, y1, y2, y3, h = 0.157, 0.111, 0.065, 0.019, 0.038
        w = 0.0615
        self.b_pilot = self._btn([0.015, y0, 0.12, h], "", self.on_pilot)
        self.b_cur = self._btn([0.14, y0, 0.12, h], "", self.on_current)
        self._mode_labels()
        self.b_gnss = self._btn([0.015, y1, 0.12, h], "GNSS: ON  (click to cut)", self.on_gnss)
        self.b_timed = self._btn([0.14, y1, 0.12, h], "Timed outage: 60 s", self.on_timed, color="#ffe0cc")
        self.b_pause = self._btn([0.015, y2, w, h], "Pause", self.on_pause, color="#ffe0cc")
        self.b_restart = self._btn([0.0805, y2, w, h], "Restart", self.on_restart)
        self.b_speed = self._btn([0.146, y2, w, h], "Speed 4x", self.on_speed)
        self.b_seed = self._btn([0.2115, y2, 0.0485, h], "New noise", self.on_seed)
        self.b_zoom = self._btn([0.015, y3, 0.058, h], "Map: follow", self.on_zoom)
        self.b_veh = self._btn([0.077, y3, 0.058, h], "", self.on_vehicle, color="#efe6fb")
        self.b_merr = self._btn([0.139, y3, 0.066, h], "", self.on_model_error, color="#e3f4ea")
        self.b_def = self._btn([0.209, y3, 0.051, h], "Q,R = 1", self.on_defaults)
        self._veh_label(); self._merr_label()

        ax = f.add_axes([0.115, 0.297, 0.085, 0.018], facecolor="#e1e8ed")
        self.sl_cal = Slider(ax, "calibration unc. [%]", 0, 30, valinit=100 * self.w.aid_used.calib, valstep=1,
                             valfmt="%.0f", color=GREEN)
        self.sl_cal.label.set_fontsize(8)
        self.sl_cal.on_changed(self._set_calib)
        self.sl_cal.drawon = False
        self.widgets.append(self.sl_cal)
        self.b_adapt = self._btn([0.207, 0.291, 0.053, 0.03], "", self.on_adaptive)
        self._adapt_label()
        ax = f.add_axes([0.115, 0.27, 0.12, 0.018], facecolor="#e1e8ed")
        self.sl_out = Slider(ax, "outage length [s]", 10, 300, valinit=self.outage_len, valstep=10,
                            valfmt="%.0f", color=ORANGE)
        self.sl_out.label.set_fontsize(8)
        self.sl_out.on_changed(self._set_outage_len)
        self.sl_out.drawon = False
        self.widgets.append(self.sl_out)
        self.s_q = self._logslider([0.115, 0.243, 0.12, 0.018], "Q scale (trust IMU less)", 1.0,
                                   lambda v: self._set_scale("q_scale", v))
        self.s_r = self._logslider([0.115, 0.216, 0.12, 0.018], "R scale (trust GNSS less)", 1.0,
                                   lambda v: self._set_scale("r_scale", v))

        ax = f.add_axes([0.015, 0.428, 0.245, 0.178], facecolor=PANEL)
        self.rb_view = _radio(ax, [v[0] for v in STATE_VIEWS], active=0)
        for t in self.rb_view.labels:
            t.set_fontsize(7.4)
        self.rb_view.drawon = False
        self.rb_view.on_clicked(self._set_view)
        self.widgets.append(self.rb_view)
        self.follow = True

    def _set_calib(self, v):
        self.w.aid_used.calib = float(v) / 100.0           # shared by both model filters, acts at once
        self.help_dirty = True

    def _adapt_label(self):
        on = self.w.aid_used.adaptive
        self.b_adapt.label.set_text("Adaptive: ON" if on else "Adaptive: OFF")
        self.b_adapt.color = "#e3f4ea" if on else "white"
        self.b_adapt.ax.set_facecolor(self.b_adapt.color)
        self.dirty_axes.add(self.b_adapt.ax)

    def on_adaptive(self, e):
        self.w.aid_used.adaptive = not self.w.aid_used.adaptive
        self._adapt_label(); self.help_dirty = True

    def _set_outage_len(self, v):
        self.outage_len = float(v)
        self.b_timed.label.set_text(f"Timed outage: {v:.0f} s")
        self.dirty_axes.add(self.b_timed.ax)

    def _set_scale(self, name, v):
        setattr(self.w.settings, name, float(v))
        self.help_dirty = True

    def _set_view(self, label):
        self.view = [v[0] for v in STATE_VIEWS].index(label)
        self._state_artists()
        self.imgs.pop("state", None)
        self.update_help()

    # ------------------------------------------------------------ buttons
    def _mode_labels(self):
        w = self.w
        if w.pilot_mode == "estimate" and w.steer == "normal":
            self.b_pilot.label.set_text("Pilot: NORMAL filter"); c = "#e3eef8"
        elif w.pilot_mode == "estimate" and w.steer == "model":
            self.b_pilot.label.set_text("Pilot: MODEL-BASED filter"); c = "#e3f4ea"
        elif w.pilot_mode == "estimate":
            self.b_pilot.label.set_text("Pilot: MODEL + CURRENT"); c = "#efe6fb"
        else:
            self.b_pilot.label.set_text("Pilot: TRUE state (S0)"); c = "#fff3c4"
        self.b_pilot.color = c; self.b_pilot.ax.set_facecolor(c)
        self.b_cur.label.set_text(f"{w.env_name}: {'ON' if w.current_on else 'OFF'}")
        c = "#e6f4ee" if w.current_on else "white"
        self.b_cur.color = c; self.b_cur.ax.set_facecolor(c)
        self.dirty_axes.update([self.b_pilot.ax, self.b_cur.ax])

    def _titles(self):
        w = self.w
        form = "ESKF" if getattr(w, "filter_type", "ekf") == "eskf" else "EKF"
        err = "error " if form == "ESKF" else ""
        km = getattr(w, "kfm", None)
        kc = getattr(w, "kfc", None)
        nc = kc.nx if kc is not None else "-"
        if w.vehicle == "usv":
            self.title.set_text("Kalman filter lab: BOAT")
            self.subtitle.set_text(f"blue: GNSS/INS {form}, {w.kf.nx} {err}states  |  green: + virtual boat "
                                   f"({km.nx if km is not None else '-'}), NO current  |  purple: + current ({nc} states)")
        else:
            self.title.set_text("Kalman filter lab: DRONE")
            self.subtitle.set_text(f"blue: GNSS/INS {form}, {w.kf.nx} {err}states  |  green: + virtual drone "
                                   f"({km.nx if km is not None else '-'}), NO wind  |  purple: + wind ({nc} states)")
        self.panel_dirty = True

    def _veh_label(self):
        self.b_veh.label.set_text("Vehicle: BOAT" if self.w.vehicle == "usv" else "Vehicle: DRONE")
        self.dirty_axes.add(self.b_veh.ax)

    def _reset(self, new_seed=None):
        if self.reset_fn is not None:
            self.reset_fn(new_seed=new_seed)
        else:
            self.w.reset(new_seed=new_seed)

    def set_world(self, w):
        """Show another world (the studio switched the vehicle or rebuilt the run)."""
        self.w = w
        self.half = 60.0 if w.vehicle == "usv" else 150.0
        wp = np.array(USV_WP if w.vehicle == "usv" else QUAD_WP)
        self.m_wp.set_data(wp[:, 1], wp[:, 0])
        self.imgs = {}
        self._titles(); self._veh_label(); self._mode_labels(); self._gnss_label(); self._merr_label()
        self._state_artists(); self.update_help()
        self.fig.canvas.draw_idle()

    def _merr_label(self):
        self.b_merr.label.set_text(f"Model error {100 * self.w.model_error:.0f} %")
        self.dirty_axes.add(self.b_merr.ax)

    def on_model_error(self, e):
        """0 % -> 10 % -> 20 % -> 0 %. A new (wrong) model needs a restart of the run."""
        seq = [0.0, 0.1, 0.2]
        i = int(np.argmin([abs(self.w.model_error - v) for v in seq]))
        self.w.set_model_error(seq[(i + 1) % 3])
        self._reset(); self.imgs = {}
        self._merr_label(); self._gnss_label(); self.update_help()

    def on_vehicle(self, e):
        if self.embedded:                    # in the studio the vehicle is chosen in the left panel
            return
        old = self.w
        veh = "quad" if old.vehicle == "usv" else "usv"
        self.w = ModelWorld(seed=old.seed, vehicle=veh, pilot_mode=old.pilot_mode, current_on=old.current_on,
                            steer=old.steer, model_error=old.model_error, third=True)
        self.w.aid_used.calib, self.w.aid_used.adaptive = old.aid_used.calib, old.aid_used.adaptive
        self.w.settings.q_scale, self.w.settings.r_scale = old.settings.q_scale, old.settings.r_scale
        self.half = 60.0 if veh == "usv" else 150.0
        wp = np.array(USV_WP if veh == "usv" else QUAD_WP)
        self.m_wp.set_data(wp[:, 1], wp[:, 0])
        self.imgs = {}
        self._titles(); self._veh_label(); self._mode_labels(); self._gnss_label()
        self._state_artists(); self.update_help()
        self.fig.canvas.draw_idle()

    def on_pilot(self, e):
        """NORMAL -> MODEL-BASED -> MODEL + CURRENT -> TRUE state (S0) -> NORMAL."""
        w = self.w
        if w.pilot_mode == "truth":
            w.set_pilot("estimate"); w.set_steer("normal")
        elif w.steer == "normal":
            w.set_steer("model")
        elif w.steer == "model" and getattr(w, "third", False):
            w.set_steer("current")
        else:
            w.set_pilot("truth")
        self._mode_labels(); self.help_dirty = True

    def on_current(self, e):
        self.w.set_current(not self.w.current_on)
        self._mode_labels(); self.help_dirty = True

    def _gnss_label(self):
        w = self.w
        if w.gnss_on:
            self.b_gnss.label.set_text("GNSS: ON  (click to cut)")
            self.b_gnss.color = "white"
        else:
            self.b_gnss.label.set_text("GNSS: OFF (click to restore)")
            self.b_gnss.color = "#ffd9d4"
        self.b_gnss.ax.set_facecolor(self.b_gnss.color)
        self.dirty_axes.add(self.b_gnss.ax)

    def on_gnss(self, e):
        self.w.set_gnss(not self.w.gnss_on)
        self._gnss_label(); self.help_dirty = True

    def on_timed(self, e):
        self.w.start_timed_outage(self.outage_len)
        self._gnss_label(); self.help_dirty = True

    def on_pause(self, e):
        self.running = not self.running
        self.b_pause.label.set_text("Pause" if self.running else "Resume")
        self.dirty_axes.add(self.b_pause.ax)

    def on_restart(self, e):
        self._reset(); self.imgs = {}; self._gnss_label(); self.update_help()

    def on_seed(self, e):
        self._reset(new_seed=self.w.seed + 1); self.imgs = {}; self._gnss_label(); self.update_help()

    def on_speed(self, e):
        seq = [1, 2, 4, 8, 16]
        self.speed = seq[(seq.index(self.speed) + 1) % len(seq)]
        self.b_speed.label.set_text(f"Speed {self.speed}x"); self.dirty_axes.add(self.b_speed.ax)

    def on_zoom(self, e):
        self.follow = not self.follow
        self.b_zoom.label.set_text("Map: follow" if self.follow else "Map: whole path")
        self.dirty_axes.add(self.b_zoom.ax)

    def on_defaults(self, e):
        for s in (self.s_q, self.s_r):
            s.set_val(0.0)
        self.dirty_axes.update([self.s_q.ax, self.s_r.ax])

    # ------------------------------------------------------------ axes and artists
    def _axes(self):
        f = self.fig
        self.ax_map = f.add_axes([LEFT + 0.05, 0.42, 0.29, 0.50])
        self.ax_pos = f.add_axes([0.685, 0.705, 0.30, 0.215])
        self.ax_vel = f.add_axes([0.685, 0.42, 0.30, 0.215])
        self.ax_state = f.add_axes([LEFT + 0.05, 0.06, 0.665, 0.215])
        for a in (self.ax_map, self.ax_pos, self.ax_vel, self.ax_state):
            a.xaxis.set_major_locator(MaxNLocator(6)); a.yaxis.set_major_locator(MaxNLocator(5))

    def _outage_patches(self, ax):
        pc = PolyCollection([], facecolor=OUT_FILL, edgecolor="none", zorder=0,
                            transform=blended_transform_factory(ax.transData, ax.transAxes))
        ax.add_collection(pc)
        return pc

    def _artists(self):
        # map
        ax = self.ax_map
        wp = np.array(USV_WP)
        self.m_wp, = ax.plot(wp[:, 1], wp[:, 0], color=LINE, lw=6, solid_capstyle="round", zorder=0)
        self.m_true, = ax.plot([], [], color=INK, lw=1.5)
        self.m_est_on, = ax.plot([], [], color=BLUE, lw=1.4)
        self.m_est_off, = ax.plot([], [], color=RED, lw=1.8)
        self.m_est_m, = ax.plot([], [], color=GREEN, lw=1.7, zorder=4)
        self.m_est_c, = ax.plot([], [], color=PURPLE, lw=1.7, zorder=4)
        self.m_fix = ax.scatter([], [], s=8, color=ORANGE, alpha=0.7, zorder=3)
        self.m_ell = Ellipse((0, 0), 1, 1, fill=True, facecolor=BLUE, alpha=0.18, edgecolor=BLUE, ls="--", lw=1)
        self.m_ell_m = Ellipse((0, 0), 1, 1, fill=True, facecolor=GREEN, alpha=0.15, edgecolor=GREEN, ls="--", lw=1)
        self.m_ell_c = Ellipse((0, 0), 1, 1, fill=True, facecolor=PURPLE, alpha=0.12, edgecolor=PURPLE, ls=":", lw=1)
        ax.add_patch(self.m_ell); ax.add_patch(self.m_ell_m); ax.add_patch(self.m_ell_c)
        self.m_head, = ax.plot([], [], color=INK, lw=2.2, solid_capstyle="round")
        self.m_pos, = ax.plot([], [], "o", ms=7, color=INK, zorder=5)
        self.m_epos, = ax.plot([], [], "o", ms=8, mfc="none", mec=BLUE, mew=2, zorder=6)
        self.m_epos_m, = ax.plot([], [], "s", ms=7, mfc="none", mec=GREEN, mew=2, zorder=6)
        self.m_epos_c, = ax.plot([], [], "D", ms=7, mfc="none", mec=PURPLE, mew=2, zorder=6)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        self.m_title = ax.set_title("", loc="left", fontsize=10, weight="bold")
        # position error
        ax = self.ax_pos
        self.p_out = self._outage_patches(ax)
        self.p_band = Polygon(np.zeros((3, 2)), closed=True, color=BLUE, alpha=0.18, lw=0)
        ax.add_patch(self.p_band)
        self.p_gnss, = ax.plot([], [], color=ORANGE, lw=0, marker=".", ms=2.5, alpha=0.6)
        self.p_err, = ax.plot([], [], color=BLUE, lw=1.6)
        self.p_r2m, = ax.plot([], [], color=GREEN, lw=1.1, ls="--")
        self.p_errm, = ax.plot([], [], color=GREEN, lw=1.8)
        self.p_r2c, = ax.plot([], [], color=PURPLE, lw=1.1, ls=":")
        self.p_errc, = ax.plot([], [], color=PURPLE, lw=1.8)
        ax.set_title("Position error  |estimate - true|  [m]", loc="left", fontsize=10, weight="bold")
        self.p_txt = ax.text(0.01, 0.95, "", transform=ax.transAxes, va="top", fontsize=7.5, color=MUTED)
        # distance from the planned path
        ax = self.ax_vel
        self.v_out = self._outage_patches(ax)
        self.v_true, = ax.plot([], [], color=INK, lw=1.6)
        self.v_est, = ax.plot([], [], color=BLUE, lw=1.3, ls="--")
        self.v_estm, = ax.plot([], [], color=GREEN, lw=1.3, ls="--")
        self.v_estc, = ax.plot([], [], color=PURPLE, lw=1.3, ls="--")
        ax.set_title("Distance from the planned path  [m]", loc="left", fontsize=10, weight="bold")
        self.v_txt = ax.text(0.01, 0.95, "black = TRUE vehicle;  dashed = what each filter believes",
                             transform=ax.transAxes, va="top", fontsize=7.5, color=MUTED)
        ax.set_xlabel("time [s]")
        self._state_artists()

    def _state_artists(self):
        ax = self.ax_state
        ax.cla()
        ax.xaxis.set_major_locator(MaxNLocator(8))
        label, tk, ek, sk, fac, unit, kind = STATE_VIEWS[self.view]
        self.s_out = self._outage_patches(ax)
        self.s_band = Polygon(np.zeros((3, 2)), closed=True, color=BLUE, alpha=0.18, lw=0)
        self.s_band2 = Polygon(np.zeros((3, 2)), closed=True, color=GREEN, alpha=0.15, lw=0)
        ax.add_patch(self.s_band); ax.add_patch(self.s_band2)
        self.s_true, = ax.plot([], [], color=INK, lw=1.6, ls="--")
        self.s_gnss, = ax.plot([], [], color=ORANGE, lw=0.9, alpha=0.8)
        self.s_est, = ax.plot([], [], color=BLUE, lw=1.6)
        self.s_est2, = ax.plot([], [], color=GREEN, lw=1.6)
        self.s_est3, = ax.plot([], [], color=PURPLE, lw=1.6)
        self.s_est4, = ax.plot([], [], color=GREEN, lw=1.3, ls="--")
        self.s_est5, = ax.plot([], [], color=PURPLE, lw=1.3, ls="--")
        self.s_true2, = ax.plot([], [], color="#9aa7b0", lw=1.4, ls="--")
        self.s_r2m, = ax.plot([], [], color=GREEN, lw=1.0, ls="--")
        if kind == "gjerk":
            ax.set_ylim(1e-2, 1e3)
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.axhline(0, color=MUTED, lw=0.7)
        what = {"err": "estimate - true (blue normal, green model-based, purple + current)",
                "est": "true (dashed) and estimates",
                "verr": "|estimate - true| (blue normal, green model-based, purple + current)",
                "jerk": "of the TRUE motion (0.1 s RMS)",
                "gjerk": "|j|: true (black), raw GNSS (orange), normal (blue), model (green), + current (purple)",
                "mspeed": "virtual vehicle (green, purple) vs true speed relative to water/air (dashed)",
                "trust": "sigma_b of the model error: green model-based, purple + current; dotted = calibration part",
                "flow": ("current" if self.w.vehicle == "usv" else "wind") + " North (solid) / East (dashed): "
                        "purple = estimate, black/grey = TRUE"}[kind]
        if kind == "jerk":
            self.s_est.set_color(ORANGE)
        self.s_txt = ax.text(0.01, 0.95, "", transform=ax.transAxes, va="top", fontsize=7.6, color=INK,
                             family="monospace", zorder=10,
                             bbox=dict(facecolor="white", alpha=0.85, edgecolor=LINE, boxstyle="round,pad=0.3"))
        ax.set_title(f"{label}: {what}  [{unit.replace('$^2$', '^2').replace('$^3$', '^3')}]", loc="left",
                     fontsize=9.5, weight="bold")
        ax.set_xlabel("time [s]")
        if self.w.vehicle == "usv" and tk == "alt":
            ax.text(0.5, 0.5, "the boat moves on the water surface: no altitude state (switch Vehicle to DRONE)",
                    transform=ax.transAxes, ha="center", color=MUTED)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _ylim(ax, *arrays, pad=0.1, floor=1e-6, zero=False):
        vals = [np.asarray(a).ravel() for a in arrays if a is not None and np.size(a)]
        if not vals:
            return
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if not len(v):
            return
        lo, hi = v.min(), v.max()
        if zero:
            lo = 0.0
        span = max(hi - lo, floor)
        ax.set_ylim(lo - (0 if zero else pad * span), hi + pad * span)

    def _set_outages(self, pc, t0, t1):
        verts = []
        for a, b in self.w.outages:
            b = self.w.t if b is None else b
            if b < t0 or a > t1:
                continue
            a, b = max(a, t0), min(b, t1)
            verts.append([(a, 0), (b, 0), (b, 1), (a, 1)])
        pc.set_verts(verts)

    def _band(self, poly, t, lo, hi):
        if len(t) > 1:
            poly.set_xy(np.column_stack([np.r_[t, t[::-1]], np.r_[lo, hi[::-1]]]))

    def _tail(self, fields):
        return self.w.hist.tail(fields, WINDOW)

    def _tail_m(self, fields):
        return self.w.hm.tail(fields, WINDOW)

    def _tail_c(self, fields):
        return self.w.hc.tail(fields, WINDOW)

    def _tails(self, f_normal, f_model, third=False):
        """Same-length tails of the normal history and the model-based history (and of the + current one)."""
        d, dm = self._tail(f_normal), self._tail_m(f_model)
        parts = [d, dm] + ([self._tail_c(f_model)] if third else [])
        n = min(len(q["t"]) for q in parts)
        return tuple({k: v[-n:] for k, v in q.items()} for q in parts)

    # ------------------------------------------------------------ drawing
    def draw_map(self):
        w = self.w
        x = w.x
        tr = np.array(w.trail) if w.trail else np.zeros((0, 6))
        if len(tr) > 1600:
            tr = tr[-1600:]
        self.m_true.set_data(tr[:, 2], tr[:, 1])
        on = tr[:, 5] > 0.5
        # estimate trail: blue where GNSS was on, red where it was off (NaN breaks the line)
        eN, eE = tr[:, 3].copy(), tr[:, 4].copy()
        on_ext = on | np.r_[False, on[:-1]] if len(on) else on
        off_ext = (~on) | np.r_[False, ~on[:-1]] if len(on) else on
        self.m_est_on.set_data(np.where(on_ext, eE, np.nan), np.where(on_ext, eN, np.nan))
        self.m_est_off.set_data(np.where(off_ext, eE, np.nan), np.where(off_ext, eN, np.nan))
        tm = np.array(w.trail_m) if w.trail_m else np.zeros((0, 4))
        if len(tm) > 1600:
            tm = tm[-1600:]
        self.m_est_m.set_data(tm[:, 2], tm[:, 1])
        tc = np.array(w.trail_c) if w.trail_c else np.zeros((0, 4))
        if len(tc) > 1600:
            tc = tc[-1600:]
        self.m_est_c.set_data(tc[:, 2], tc[:, 1])
        fx = w.gnss_fixes[-300:]                 # last 60 s at 5 Hz
        fx = [f for f in fx if f[0] > w.t - 60]
        self.m_fix.set_offsets(np.array([[f[2], f[1]] for f in fx]) if fx else np.zeros((0, 2)))
        for kf, ell, mark, pos in ((w.kf, self.m_ell, self.m_epos, w.est_pos),
                                   (w.kfm, self.m_ell_m, self.m_epos_m, w.est_pos_model),
                                   (w.kfc, self.m_ell_c, self.m_epos_c, w.est_pos_current)):
            if kf.ready:
                a, b, ang = kf.pos_ellipse(2.0)
                eN, eE = pos()
                ell.set_center((eE, eN)); ell.width = 2 * a; ell.height = 2 * b
                ell.angle = ang
                mark.set_data([eE], [eN])
        cx, cy = x[1], x[0]
        yaw = x[2] if w.vehicle == "usv" else quat_to_euler(x[6:10])[2]
        h = self.half
        L = 0.1 * h if self.follow else 15
        self.m_head.set_data([cx, cx + L * np.sin(yaw)], [cy, cy + L * np.cos(yaw)])
        self.m_pos.set_data([cx], [cy])
        if self.follow:
            self.ax_map.set_xlim(cx - h, cx + h); self.ax_map.set_ylim(cy - h, cy + h)
        else:
            if w.vehicle == "usv":
                self.ax_map.set_xlim(-110, 290); self.ax_map.set_ylim(-50, 350)
            else:
                self.ax_map.set_xlim(-160, 340); self.ax_map.set_ylim(-50, 450)
        if w.gnss_on:
            self.m_title.set_text("Top view: true path vs the three estimates"); self.m_title.set_color(INK)
        else:
            dur = w.t - w.outages[-1][0]
            self.m_title.set_text(f"Top view: GNSS OFF for {dur:.0f} s"); self.m_title.set_color(RED)

    def draw_pos(self):
        d, dm, dc = self._tails(("t", "pN", "pE", "eN", "eE", "sN", "sE"), ("t", "eN", "eE", "sN", "sE"), True)
        t = d["t"]
        t0, t1 = max(0.0, self.w.t - WINDOW), max(WINDOW, self.w.t)
        self.ax_pos.set_xlim(t0, t1)
        self._set_outages(self.p_out, t0, t1)
        if len(t) < 2:
            return
        stride = max(1, len(t) // 1500)
        t = t[::stride]
        err = np.hypot(d["eN"] - d["pN"], d["eE"] - d["pE"])[::stride]
        r2 = 2 * np.hypot(d["sN"], d["sE"])[::stride]
        errm = np.hypot(dm["eN"] - d["pN"], dm["eE"] - d["pE"])[::stride]
        r2m = 2 * np.hypot(dm["sN"], dm["sE"])[::stride]
        self._band(self.p_band, t, np.zeros_like(r2), r2)
        errc = np.hypot(dc["eN"] - d["pN"], dc["eE"] - d["pE"])[::stride]
        r2c = 2 * np.hypot(dc["sN"], dc["sE"])[::stride]
        self.p_err.set_data(t, err); self.p_errm.set_data(t, errm); self.p_r2m.set_data(t, r2m)
        self.p_errc.set_data(t, errc); self.p_r2c.set_data(t, r2c)
        k = t > 10 if (t > 10).any() else slice(None)        # ignore the start-up transient when scaling
        fx = [f for f in self.w.gnss_fixes[-int(WINDOW * 5):] if f[0] > t0]
        if fx:
            fa = np.array(fx)
            ge = np.hypot(fa[:, 1] - fa[:, 3], fa[:, 2] - fa[:, 4])
            self.p_gnss.set_data(fa[:, 0], ge)
        else:
            self.p_gnss.set_data([], []); ge = None
        self._ylim(self.ax_pos, err[k], r2[k], errm[k], r2m[k], errc[k], r2c[k], ge, zero=True, floor=0.5)
        self.p_txt.set_text(f"now: normal {err[-1]:.2f}, model {errm[-1]:.2f}, + current {errc[-1]:.2f} m"
                            "   (band / dashed / dotted = 2DRMS)")

    def draw_vel(self):
        """Distance of the TRUE vehicle from the planned path, and the distance each filter believes."""
        d, dm, dc = self._tails(("t", "xte", "xte_est"), ("t", "xte_est"), True)
        t = d["t"]
        t0, t1 = max(0.0, self.w.t - WINDOW), max(WINDOW, self.w.t)
        self.ax_vel.set_xlim(t0, t1)
        self._set_outages(self.v_out, t0, t1)
        if len(t) < 2:
            return
        stride = max(1, len(t) // 1500)
        t, xt, xe, xm = t[::stride], d["xte"][::stride], d["xte_est"][::stride], dm["xte_est"][::stride]
        xc = dc["xte_est"][::stride]
        self.v_true.set_data(t, xt); self.v_est.set_data(t, xe); self.v_estm.set_data(t, xm); self.v_estc.set_data(t, xc)
        self._ylim(self.ax_vel, xt, xe, xm, xc, zero=True, floor=1.0, pad=0.25)

    def _clear_state(self):
        for ln in (self.s_true, self.s_gnss, self.s_est, self.s_est2, self.s_est3, self.s_est4, self.s_est5,
                   self.s_true2, self.s_r2m):
            ln.set_data([], [])
        for b in (self.s_band, self.s_band2):
            b.set_xy(np.zeros((3, 2)))
        self.s_txt.set_text("")

    def draw_state(self):
        label, tk, ek, sk, fac, unit, kind = STATE_VIEWS[self.view]
        t0, t1 = max(0.0, self.w.t - WINDOW), max(WINDOW, self.w.t)
        self.ax_state.set_xlim(t0, t1)
        self._set_outages(self.s_out, t0, t1)
        self._clear_state()
        fn = {"jerk": self._draw_jerk, "verr": self._draw_verr, "gjerk": self._draw_gjerk,
              "mspeed": self._draw_mspeed, "trust": self._draw_trust, "flow": self._draw_flow}.get(kind)
        if fn is not None:
            return fn()
        model_keys = {"epsi": ("epsi", "spsi"), "ealt": ("ealt", "salt"), "ebg": ("ebg", "sbg")}
        d = self._tail(("t", tk, ek, sk))
        t = d["t"]
        if len(t) < 2:
            return
        has_m = ek in model_keys
        if has_m:
            d, dm, dc = self._tails(("t", tk, ek, sk), ("t",) + model_keys[ek], True)
            t = d["t"]
            if len(t) < 2:
                return
        stride = max(1, len(t) // 2000)
        t = t[::stride]
        tv, ev, sv = d[tk][::stride] * fac, d[ek][::stride] * fac, d[sk][::stride] * fac
        k = t > 10 if (t > 10).any() else slice(None)
        if has_m:
            em, sm_ = (dm[q][::stride] * fac for q in model_keys[ek])
            ec = dc[model_keys[ek][0]][::stride] * fac
        if kind == "err":
            e = ev - tv
            if tk == "psi":
                e = (e + 180) % 360 - 180
            self._band(self.s_band, t, -2 * sv, 2 * sv)
            self.s_est.set_data(t, e)
            arrs = [e[k], 2 * sv[k], -2 * sv[k]]
            if has_m:
                e2 = em - tv
                if tk == "psi":
                    e2 = (e2 + 180) % 360 - 180
                e3 = ec - tv
                if tk == "psi":
                    e3 = (e3 + 180) % 360 - 180
                self.s_est2.set_data(t, e2); self.s_est3.set_data(t, e3); arrs += [e2[k], e3[k]]
            self._ylim(self.ax_state, *arrs, floor=1e-3)
        else:
            self._band(self.s_band, t, ev - 2 * sv, ev + 2 * sv)
            self.s_est.set_data(t, ev); self.s_true.set_data(t, tv)
            arrs = [tv[k], (ev - 2 * sv)[k], (ev + 2 * sv)[k]]
            if has_m:
                self.s_est2.set_data(t, em); self.s_est3.set_data(t, ec); arrs += [em[k], ec[k]]
            self._ylim(self.ax_state, *arrs, floor=1e-4)

    def _draw_jerk(self):
        d = self._tail(("t", "jerk"))
        t = d["t"]
        if len(t) < 2:
            return
        j = d["jerk"]
        self.s_est.set_data(t, j)
        k = t > 10 if (t > 10).any() else slice(None)
        self._ylim(self.ax_state, j[k], zero=True, floor=0.05)
        sm = smoothness(self.w, self.w.t - 60, self.w.t)
        self.s_txt.set_text(f"last 60 s:  J = {sm['J']:.3f} m^2/s^5,  max jerk = {sm['jmax']:.2f} m/s^3")

    @staticmethod
    def _jerk_series(t, N, E, rate=5.0):
        """|j(t)| from the third difference of positions on a 5 Hz grid (as gorska_jerk)."""
        if len(t) < 8:
            return np.zeros(0), np.zeros(0)
        g = np.arange(np.ceil(t[0] * rate) / rate, t[-1] + 1e-9, 1.0 / rate)
        if len(g) < 5:
            return np.zeros(0), np.zeros(0)
        Ng, Eg = np.interp(g, t, N), np.interp(g, t, E)
        h = 1.0 / rate
        jN = (Ng[3:] - 3 * Ng[2:-1] + 3 * Ng[1:-2] - Ng[:-3]) / h ** 3
        jE = (Eg[3:] - 3 * Eg[2:-1] + 3 * Eg[1:-2] - Eg[:-3]) / h ** 3
        return g[3:], np.maximum(np.hypot(jN, jE), 1e-3)

    def _draw_gjerk(self):
        d, dm, dc = self._tails(("t", "pN", "pE", "eN", "eE"), ("t", "eN", "eE"), True)
        t = d["t"]
        if len(t) < 10:
            return
        allv = []
        for ln, (tt, NN, EE) in ((self.s_true, (t, d["pN"], d["pE"])), (self.s_est, (t, d["eN"], d["eE"])),
                                 (self.s_est2, (t, dm["eN"], dm["eE"])), (self.s_est3, (t, dc["eN"], dc["eE"]))):
            tj, j = self._jerk_series(tt, NN, EE)
            ln.set_data(tj, j); allv.append(j)
        self.s_true.set_linestyle("-")
        fx = [f for f in self.w.gnss_fixes[-int(WINDOW * 5):] if f[0] > t[0]]
        if len(fx) > 8:
            fa = np.array(fx)
            # raw GNSS only exists while GNSS is on: break the line at gaps
            tj, j = self._jerk_series(fa[:, 0], fa[:, 1], fa[:, 2])
            gap = np.r_[False, np.diff(fa[:, 0]) > 0.3]
            bad = np.zeros_like(tj, bool)
            for tg in fa[1:, 0][gap[1:]]:
                bad |= (tj > tg - 1.0) & (tj < tg + 1.0)
            j = np.where(bad, np.nan, j)
            for a, b in self.w.outages:
                b = self.w.t if b is None else b
                j = np.where((tj > a) & (tj < b + 0.8), np.nan, j)
            self.s_gnss.set_data(tj, j); allv.append(j)
        v = np.concatenate([a[np.isfinite(a)] for a in allv if len(a)]) if allv else np.zeros(0)
        if len(v):
            self.ax_state.set_ylim(max(1e-3, np.nanmin(v) * 0.5), np.nanmax(v) * 2.0)
        w = self.w
        g = gorska_table(w, w.t - 60, w.t)
        hc = w.hc.arrays()
        g["current"] = gorska_jerk(hc["t"], hc["eN"], hc["eE"], w.t - 60, w.t)
        f = lambda x: "  -  " if not np.isfinite(x) else f"{x:9.3g}"
        self.s_txt.set_text("last 60 s       J [m2/s5]  max |j| [m/s3]\n"
                            f"true path     {f(g['true'][0])}  {f(g['true'][1])}\n"
                            f"raw GNSS      {f(g['gnss'][0])}  {f(g['gnss'][1])}\n"
                            f"normal        {f(g['normal'][0])}  {f(g['normal'][1])}\n"
                            f"model-based   {f(g['model'][0])}  {f(g['model'][1])}\n"
                            f"+ current     {f(g['current'][0])}  {f(g['current'][1])}")

    def _draw_verr(self):
        d, dm, dc = self._tails(("t", "vN", "vE", "evN", "evE", "svN", "svE"), ("t", "evN", "evE", "svN", "svE"), True)
        t = d["t"]
        if len(t) < 2:
            return
        err = np.hypot(d["evN"] - d["vN"], d["evE"] - d["vE"])
        r2 = 2 * np.hypot(d["svN"], d["svE"])
        errm = np.hypot(dm["evN"] - d["vN"], dm["evE"] - d["vE"])
        r2m = 2 * np.hypot(dm["svN"], dm["svE"])
        self._band(self.s_band, t, np.zeros_like(r2), r2)
        errc = np.hypot(dc["evN"] - d["vN"], dc["evE"] - d["vE"])
        self.s_est.set_data(t, err); self.s_est2.set_data(t, errm); self.s_r2m.set_data(t, r2m)
        self.s_est3.set_data(t, errc)
        k = t > 10 if (t > 10).any() else slice(None)
        self._ylim(self.ax_state, err[k], r2[k], errm[k], r2m[k], errc[k], zero=True, floor=0.02)

    def _draw_mspeed(self):
        _, dm, dc = self._tails(("t",), ("t", "mu", "mu_true"), True)
        t = dm["t"]
        if len(t) < 2:
            return
        self.s_est2.set_data(t, dm["mu"]); self.s_est3.set_data(t, dc["mu"]); self.s_true.set_data(t, dm["mu_true"])
        k = t > 10 if (t > 10).any() else slice(None)
        self._ylim(self.ax_state, dm["mu"][k], dc["mu"][k], dm["mu_true"][k], floor=0.1)
        m = t > t[-1] - 60
        rms = lambda e: np.sqrt(np.mean(e[m] ** 2))
        self.s_txt.set_text(f"speed error of the virtual vehicle, last 60 s (RMS): model {rms(dm['mu'] - dm['mu_true']):.3f}"
                            f" m/s,  + current {rms(dc['mu'] - dm['mu_true']):.3f} m/s")

    def _draw_trust(self):
        _, dm, dc = self._tails(("t",), ("t", "sb", "sb_cal", "nis"), True)
        t = dm["t"]
        if len(t) < 2:
            return
        self.s_est2.set_data(t, dm["sb"]); self.s_est4.set_data(t, dm["sb_cal"]); self.s_est4.set_linestyle(":")
        self.s_est3.set_data(t, dc["sb"]); self.s_est5.set_data(t, dc["sb_cal"]); self.s_est5.set_linestyle(":")
        k = t > 10 if (t > 10).any() else slice(None)
        self._ylim(self.ax_state, dm["sb"][k], dc["sb"][k], np.zeros(1), zero=True, floor=0.05)
        a = self.w.aid_used
        self.s_txt.set_text(f"now  sigma_b  model-based {dm['sb'][-1]:5.2f} m/s (NIS {dm['nis'][-1]:4.1f})   "
                            f"+ current {dc['sb'][-1]:5.2f} m/s (NIS {dc['nis'][-1]:4.1f})\n"
                            f"calibration uncertainty {100 * a.calib:.0f} %,  adaptive {'ON' if a.adaptive else 'OFF'},"
                            f"  true model error {100 * self.w.model_error:.0f} %")

    def _draw_flow(self):
        dc = self._tail_c(("t", "fN", "fE", "sfN", "sfE", "fN_true", "fE_true"))
        t = dc["t"]
        if len(t) < 2:
            return
        self._band(self.s_band, t, dc["fN"] - 2 * dc["sfN"], dc["fN"] + 2 * dc["sfN"])
        self.s_band.set_color(PURPLE); self.s_band.set_alpha(0.13)
        self.s_est3.set_data(t, dc["fN"]); self.s_est5.set_data(t, dc["fE"])
        self.s_true.set_data(t, dc["fN_true"]); self.s_true2.set_data(t, dc["fE_true"])
        k = t > 10 if (t > 10).any() else slice(None)
        self._ylim(self.ax_state, dc["fN"][k], dc["fE"][k], dc["fN_true"][k], dc["fE_true"][k],
                   (dc["fN"] - 2 * dc["sfN"])[k], (dc["fN"] + 2 * dc["sfN"])[k], floor=0.2)
        e, tr = np.r_[dc["fN"][-1], dc["fE"][-1]], np.r_[dc["fN_true"][-1], dc["fE_true"][-1]]
        to = lambda v: np.degrees(np.arctan2(v[1], v[0])) % 360
        self.s_txt.set_text(f"now  estimate {np.hypot(*e):4.2f} m/s toward {to(e):3.0f} deg  |  TRUE {np.hypot(*tr):4.2f} m/s"
                            f" toward {to(tr):3.0f} deg  |  error {np.hypot(*(e - tr)):4.2f} m/s")

    def hud_text(self):
        w = self.w
        h, hm = w.hist, w.hm
        if not len(h) or not len(hm):
            return f"t = {w.t:6.1f} s   |   filters starting..."
        err = np.hypot(h.d["eN"][-1] - h.d["pN"][-1], h.d["eE"][-1] - h.d["pE"][-1])
        errm = np.hypot(hm.d["eN"][-1] - h.d["pN"][-1], hm.d["eE"][-1] - h.d["pE"][-1])
        hc = w.hc
        errc = np.hypot(hc.d["eN"][-1] - h.d["pN"][-1], hc.d["eE"][-1] - h.d["pE"][-1]) if len(hc) else np.nan
        g = "ON " if w.gnss_on else "OFF"
        pil = "TRUE (S0)" if w.pilot_mode == "truth" else {"normal": "NORMAL", "model": "MODEL-BASED",
                                                           "current": "MODEL+CURRENT"}[w.steer]
        return (f"t = {w.t:6.1f} s (x{self.real_speed:4.1f}) | GNSS {g} | error: normal {err:6.2f},"
                f" model {errm:6.2f}, + current {errc:6.2f} m | model error"
                f" {100 * w.model_error:.0f} % | pilot: {pil} | {w.env_name.lower()} {'on' if w.current_on else 'off'}"
                "")

    def update_help(self):
        w, kf, km = self.w, self.w.kf, self.w.kfm
        lines = []
        if kf.ready:
            if w.gnss_on:
                lines += ["GNSS ON: every 0.2 s a fix corrects both filters."]
            else:
                dur = w.t - w.outages[-1][0]
                left = "" if w.outage_end is None else f", {w.outage_end - w.t:.0f} s left"
                lines += [f"GNSS OFF for {dur:.0f} s{left}.",
                          " blue IMU only | green + model | purple + model + last current"]
            if len(w.hm):
                ms = km.model_state()
                y = km.last_innov.get("model")
                nis = f"{y[2]:4.1f} (~{len(y[0])})" if y is not None else "-"
                lines += [f"model trust: sigma_b green {ms['sb']:5.2f} m/s (calibration {ms['sb_cal']:4.2f})",
                          f" {'u' if w.vehicle == 'usv' else 'v_N'}: model {w.hm.d['mu'][-1]:5.2f},"
                          f" true {w.hm.d['mu_true'][-1]:5.2f} m/s; check NIS {nis}"]
                if len(w.hc):
                    mc = w.kfc.model_state()
                    yc = w.kfc.last_innov.get("model")
                    nisc = f"{yc[2]:4.1f}" if yc is not None else "-"
                    tr = np.r_[w.hc.d["fN_true"][-1], w.hc.d["fE_true"][-1]]
                    lines += [f"+ current: sigma_b {mc['sb']:5.2f} m/s  NIS {nisc}",
                              f" {w.env_name.lower()} est N {mc['fN']:5.2f} E {mc['fE']:5.2f}"
                              f" (+-{2 * mc['s_fN']:.2f}) | true {tr[0]:5.2f} {tr[1]:5.2f} m/s"]
        if len(w.hist) and len(w.hm):
            hd = w.hist.d
            lines += [f"from path: TRUE {hd['xte'][-1]:5.2f} | blue thinks {hd['xte_est'][-1]:5.2f}"
                      f" | green {w.hm.d['xte_est'][-1]:5.2f}"
                      + (f" | purple {w.hc.d['xte_est'][-1]:5.2f} m" if len(w.hc) else " m")]
        st = outage_stats(w)
        if st and len(w.hm):
            s = st[-1]
            a, b = s["start"], (w.t if s["end"] is None else s["end"])
            h, hm, errm = w.errors_model()
            _, err = w.errors()
            _, hc, errc = w.errors_current()
            n = min(len(errm), len(errc)); t = h["t"][:n]; errm = errm[:n]
            m = (t > a) & (t <= b + 1e-6) & (h["gnss"][:n] < 0.5)
            if m.sum() > 1:
                i = np.flatnonzero(m)[-1]
                lines += [f"last outage: {s['dur']:.0f} s" + ("  (running)" if s["end"] is None else ""),
                          "            max error  at end  2DRMS end",
                          f" normal      {err[:n][m].max():7.2f}  {err[i]:7.2f}  {2 * np.hypot(h['sN'][i], h['sE'][i]):7.2f} m",
                          f" model-based {errm[m].max():7.2f}  {errm[i]:7.2f}  {2 * np.hypot(hm['sN'][i], hm['sE'][i]):7.2f} m",
                          f" + current   {errc[:n][m].max():7.2f}  {errc[i]:7.2f}  {2 * np.hypot(hc['sN'][i], hc['sE'][i]):7.2f} m"]
        else:
            lines += ["no outage yet: press 'GNSS' or 'Timed outage'"]
        txt = "\n".join(lines)
        if txt != self.live_text.get_text():
            self.live_text.set_text(txt); self.help_dirty = True
        helptxt = textwrap.fill(VIEW_HELP[self.view], 78)
        if helptxt != self.help_text.get_text():
            self.help_text.set_text(helptxt); self.help_dirty = True

    # ------------------------------------------------------------ mouse
    def _widget_axes(self):
        skip = {self.ax_map, self.ax_pos, self.ax_vel, self.ax_state}
        return [a for a in self.fig.axes if a not in skip]

    def _mark(self, ax):
        if ax is not None and ax in self._widget_axes():
            self.dirty_axes.add(ax)

    def _on_press(self, e):
        self.pressed_ax = e.inaxes; self._mark(e.inaxes)

    def _on_release(self, e):
        self._mark(self.pressed_ax); self._mark(e.inaxes); self.pressed_ax = None

    def _on_move(self, e):
        if self.pressed_ax is not None:
            self._mark(self.pressed_ax)
        if e.inaxes is not self.hover_ax:
            self._mark(self.hover_ax); self._mark(e.inaxes); self.hover_ax = e.inaxes

    def _on_scroll(self, e):
        if e.inaxes is self.ax_map:
            self.half = float(np.clip(self.half * (1 / 1.2 if e.button == "up" else 1.2), 5, 400))

    # ------------------------------------------------------------ blitting
    def _on_draw(self, event):
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.imgs = {}
        for name in self.REGIONS:
            self._draw_region(name)
        self.hud.set_text(self.hud_text()); self.fig.draw_artist(self.hud)

    def _fill(self, bb, color):
        r = plt.Rectangle((bb.x0, bb.y0), bb.width, bb.height, transform=None, facecolor=color, edgecolor="none")
        r.set_figure(self.fig); self.fig.draw_artist(r)

    def _redraw_panel(self):
        c, f = self.fig.canvas, self.fig
        c.restore_region(self.bg)
        f.draw_artist(f.patches[0])
        rend = c.get_renderer()
        for t in f.texts:
            if not t.get_animated() and t.get_position()[0] < LEFT:
                t.draw(rend)
        for ax in self._widget_axes():
            f.draw_artist(ax)
        self.bg = c.copy_from_bbox(f.bbox)

    def _redraw_parts(self):
        c, f = self.fig.canvas, self.fig
        rend = c.get_renderer()
        c.restore_region(self.bg)
        for ax in list(self.dirty_axes):
            if ax in f.axes:
                bb = ax.get_tightbbox(rend).padded(3)
                self._fill(bb, PANEL if bb.x1 <= LEFT * f.bbox.width + 4 else "white")
                f.draw_artist(ax)
        if self.help_dirty:
            self._fill(Bbox.from_extents(0.0, 0.292, LEFT, 0.812).transformed(f.transFigure), PANEL)
            self.live_text.draw(rend); self.help_text.draw(rend)
            f.draw_artist(self.rb_view.ax)
        self.bg = c.copy_from_bbox(f.bbox)

    def _region_bbox(self, name):
        return Bbox.from_extents(*self.REGIONS[name]).transformed(self.fig.transFigure)

    def _restore_bg(self, bb):
        H = self.fig.bbox.height
        self.fig.canvas.restore_region(self.bg, bbox=(int(bb.x0), int(H - bb.y1), int(np.ceil(bb.x1)),
                                                      int(np.ceil(H - bb.y0))), xy=(0, 0))

    def _draw_region(self, name):
        ax = {"map": self.ax_map, "pos": self.ax_pos, "vel": self.ax_vel, "state": self.ax_state}[name]
        getattr(self, "draw_" + name)()
        self.fig.draw_artist(ax)
        self.imgs[name] = self.fig.canvas.copy_from_bbox(self._region_bbox(name))

    # ------------------------------------------------------------ one frame
    def tick(self, dt_override=None):
        now = time.perf_counter()
        dt = dt_override if dt_override is not None else min(now - self.last, 0.1)
        self.last = now
        sim_dt = dt * self.speed if self.running else 0.0
        was_on = self.w.gnss_on
        if sim_dt > 0:
            self.w.advance(sim_dt)
        if self.w.gnss_on != was_on:              # a timed outage just ended
            self._gnss_label()
        self.real_speed = 0.8 * self.real_speed + 0.2 * (sim_dt / max(dt, 1e-3))
        self.help_clock -= dt
        if self.help_clock <= 0:
            self.update_help(); self.help_clock = 0.5
        return dt

    def frame(self, dt_override=None):
        self.tick(dt_override)
        c, f = self.fig.canvas, self.fig
        if self.bg is None:
            c.draw_idle(); return
        full = False
        if self.panel_dirty:
            self.panel_dirty = False; self.dirty_axes.clear(); self.help_dirty = False
            self._redraw_panel(); full = True
        elif self.dirty_axes or self.help_dirty:
            self._redraw_parts(); self.dirty_axes.clear(); self.help_dirty = False; full = True
        k = self.nframe % 4
        self.nframe += 1
        todo = [["map", "pos"], ["map", "vel"], ["map", "state"], ["map", "pos"]][k]
        for name in self.REGIONS:
            if name not in self.imgs and name not in todo:
                todo.append(name)
        if full:
            for name, img in self.imgs.items():
                if name not in todo:
                    c.restore_region(img)
        for name in todo:
            self._restore_bg(self._region_bbox(name))
            self._draw_region(name)
        hud_bb = Bbox.from_extents(LEFT, 0.33, 1.0, 0.36).transformed(f.transFigure)
        self._restore_bg(hud_bb)
        self.hud.set_text(self.hud_text()); f.draw_artist(self.hud)
        if full:
            c.blit(f.bbox)
        else:
            for name in todo:
                c.blit(self._region_bbox(name))
            c.blit(hud_bb)

    def snapshot(self, path, dpi=80):
        for a in self.anim:
            a.set_animated(False)
        self.update_help()
        for n in self.REGIONS:
            getattr(self, "draw_" + n)()
        self.hud.set_text(self.hud_text())
        self.fig.savefig(path, dpi=dpi)
        for a in self.anim:
            a.set_animated(True)

    def run(self):
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.frame)
        self.timer.start()
        plt.show()


# ================================================================ self test
def selftest():
    import gc
    from matplotlib.backend_bases import MouseEvent
    w = ModelWorld(third=True)
    v = FilterLab(w)
    c = v.fig.canvas
    c.draw()
    gc.collect()

    def click(ax):
        bb = ax.get_window_extent(); x, y = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
        for name in ("button_press_event", "button_release_event"):
            c.callbacks.process(name, MouseEvent(name, c, x, y, 1))

    t0 = time.perf_counter()
    for _ in range(250):
        v.frame(dt_override=0.04)
    print(f"frame (speed 4x, 25 fps step): {(time.perf_counter() - t0) / 250 * 1000:.1f} ms")
    click(v.b_speed.ax); click(v.b_speed.ax)                 # 16x
    for _ in range(400):
        v.frame(dt_override=0.04)
    print(f"t = {w.t:.0f} s, filter ready: {w.kf.ready}")
    v.snapshot("filter_lab_on.png")
    click(v.b_timed.ax)
    print("timed outage started:", not w.gnss_on)
    for _ in range(80):
        v.frame(dt_override=0.04)
    v.snapshot("filter_lab_outage.png")
    for _ in range(100):
        v.frame(dt_override=0.04)
    print("GNSS back after timed outage:", w.gnss_on, "| outages:", [(round(a), round(b)) for a, b in w.outages])
    for i in range(len(STATE_VIEWS)):
        v.rb_view.set_active(i)
        for _ in range(8):
            v.frame(dt_override=0.04)
    v.rb_view.set_active(0)
    for _ in range(60):
        v.frame(dt_override=0.04)
    v.snapshot("filter_lab_after.png")
    print("pilot mode:", w.pilot_mode, "| current on:", w.current_on)
    click(v.b_pilot.ax); print("pilot -> ", w.pilot_mode, w.steer, "|", v.b_pilot.label.get_text())
    click(v.b_pilot.ax); print("pilot -> ", w.pilot_mode, w.steer, "|", v.b_pilot.label.get_text())
    click(v.b_pilot.ax); print("pilot -> ", w.pilot_mode, w.steer, "|", v.b_pilot.label.get_text())
    click(v.b_cur.ax); print("current ->", w.current_on)
    for _ in range(40):
        v.frame(dt_override=0.04)
    click(v.b_pilot.ax); click(v.b_cur.ax)
    print("back to:", w.pilot_mode, w.steer, w.current_on)
    click(v.b_merr.ax); print("model error ->", w.model_error, "| t after restart", round(w.t, 1),
                              "| thrust coeff x", w.model.factors["kT"])
    v.sl_cal.set_val(5); print("calibration ->", w.aid_used.calib, w.kfm.aid.calib)
    click(v.b_adapt.ax); print("adaptive ->", w.aid_used.adaptive); click(v.b_adapt.ax)
    for _ in range(200):
        v.frame(dt_override=0.04)
    v.rb_view.set_active(4)
    for _ in range(4):
        v.frame(dt_override=0.04)
    v.snapshot("filter_lab_model_trust.png")
    v.rb_view.set_active(0)
    click(v.b_gnss.ax)
    print("manual cut:", not w.gnss_on)
    click(v.b_gnss.ax)
    print("manual restore:", w.gnss_on)
    click(v.b_zoom.ax); v.frame(dt_override=0.04); v.snapshot("filter_lab_whole.png")
    v.s_q.set_val(1.0); print("Q scale ->", w.settings.q_scale)
    click(v.b_def.ax); print("defaults -> Q", w.settings.q_scale, "R", w.settings.r_scale)
    click(v.b_veh.ax); w2 = v.w
    print("vehicle ->", w2.vehicle, "| current button:", v.b_cur.label.get_text())
    for _ in range(300):
        v.frame(dt_override=0.04)
    print(f"drone t = {w2.t:.0f} s, filter ready: {w2.kf.ready}")
    v.snapshot("filter_lab_drone.png")
    for i in range(len(STATE_VIEWS)):
        v.rb_view.set_active(i)
        for _ in range(4):
            v.frame(dt_override=0.04)
    click(v.b_timed.ax)
    for _ in range(150):
        v.frame(dt_override=0.04)
    v.rb_view.set_active(0)
    v.snapshot("filter_lab_drone_outage.png")
    click(v.b_veh.ax); w = v.w; print("vehicle ->", w.vehicle)
    tb = w.t; click(v.b_restart.ax)
    print(f"Restart: t {tb:.1f} -> {w.t:.1f}")
    print("all checks done")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        FilterLab(ModelWorld(third=True, current_on=True, model_error=0.1)).run()
