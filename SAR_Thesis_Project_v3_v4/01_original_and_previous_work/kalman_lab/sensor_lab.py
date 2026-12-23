"""
sensor_lab.py -- Interactive lab: true values vs what the sensors measure.

Needs, in the same folder:
    usv_3dof.py, quadrotor_6dof.py, controllers.py, environment.py, sensors.py

Run:
    python sensor_lab.py

IMPORTANT: there is no navigation filter yet. The pilots still use the TRUE
state (scenario S0). The sensors only record what a real vehicle would measure.
"""
import sys
import textwrap
import time

import numpy as np
import matplotlib
if "--selftest" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons, CheckButtons
from matplotlib.transforms import Bbox
from matplotlib.patches import Circle

from usv_3dof import USV3DOF, rot2d, wrap_angle
from quadrotor_6dof import Quadrotor6DOF
from controllers import USVWaypointController, QuadWaypointController
from environment import CurrentField, WindField
from sensors import make_suite, usv_truth, quad_truth, allan_deviation, DEG, G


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

ORANGE, BLUE, AQUA, YELLOW, RED = "#e2570f", "#2a78d6", "#1baf7a", "#eda100", "#b42318"
INK, MUTED, LINE, PANEL = "#13212b", "#586a76", "#d3dce2", "#f4f7f9"


def lawnmower(x0, y0, length, spacing, n_legs, z=None):
    pts = []
    for i in range(n_legs):
        y = y0 + i * spacing
        a, b = (x0, x0 + length) if i % 2 == 0 else (x0 + length, x0)
        pts += [[a, y], [b, y]] if z is None else [[a, y, z], [b, y, z]]
    return pts


USV_WP = [[0.0, 0.0]] + lawnmower(0, 0, 300, 60, 4)
QUAD_WP = [[0.0, -60.0, -50.0]] + lawnmower(0, -60, 400, 100, 4, -50.0)


# ================================================================ simulation
class World:
    """Both vehicles, their pilots (on TRUE state) and their sensors."""
    DT = 0.01                       # 100 Hz, so a 100 Hz IMU gets a fresh sample every step

    def __init__(self, seed=1):
        self.seed = seed
        self.usv, self.quad = USV3DOF(), Quadrotor6DOF()
        self.current, self.wind = CurrentField(), WindField()
        self.suites = {"usv": make_suite("usv", seed), "quad": make_suite("quad", seed)}
        self.gnss_on, self.ideal = True, False
        self.reset()

    def sensors(self):
        for veh, suite in self.suites.items():
            for key, s in suite.items():
                yield veh, key, s

    def reset(self, new_seed=None):
        if new_seed is not None:
            shift = 1000 * (new_seed - self.seed)
            self.seed = new_seed
            for _, _, s in self.sensors():
                s.reset(seed=s.seed + shift)
        else:
            for _, _, s in self.sensors():
                s.reset()
        self.t = 0.0
        self.xu = self.usv.initial_state()
        self.xq = self.quad.initial_state(pos=QUAD_WP[0])
        self.uc = USVWaypointController(self.usv, USV_WP, U_d=1.5)
        self.qc = QuadWaypointController(self.quad, QUAD_WP)
        self.trail = {"usv": [], "quad": []}
        self.next_trail = 0.0
        self.Tu = np.zeros(2)

    def set_gnss(self, on):
        self.gnss_on = on
        for _, key, s in self.sensors():
            if key.startswith("gnss"):
                s.enabled = on

    def set_ideal(self, on):
        self.ideal = on
        for _, _, s in self.sensors():
            s.ideal = on

    def advance(self, sim_dt):
        target = self.t + sim_dt
        dt = self.DT
        while self.t < target - 1e-9:
            c = self.uc
            T = c(self.xu, dt)
            if c.done:
                c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                T = c(self.xu, dt)
            self.Tu = T
            self.xu = self.usv.step(self.xu, T, self.t, dt, self.current)
            q = self.qc
            if q.done:
                q.wp, q.k, q.done = q.wp[::-1].copy(), 1, False
            self.xq = self.quad.step(self.xq, q(self.xq, dt), self.t, dt, self.wind)
            self.t += dt
            # sensors see the true state at the new time
            tu = usv_truth(self.usv, self.xu, self.Tu, self.t, self.current)
            for k, s in self.suites["usv"].items():
                s.sample(self.t, tu[k])
            tq = quad_truth(self.quad, self.xq, self.t, self.wind)
            for k, s in self.suites["quad"].items():
                s.sample(self.t, tq[k])
            if self.t >= self.next_trail:
                self.next_trail += 0.5
                self.trail["usv"].append((self.xu[1], self.xu[0]))
                self.trail["quad"].append((self.xq[1], self.xq[0]))
                for v in self.trail.values():
                    if len(v) > 800:
                        del v[:len(v) - 800]


# ================================================================ what the panel offers
SENSORS = ["gyro", "accel", "gnss_pos", "gnss_vel", "mag", "baro"]
SENSOR_LABELS = ["Gyroscope", "Accelerometer", "GNSS position", "GNSS velocity", "Magnetometer", "Barometer"]
CHANNELS = {"gyro": ["x (roll rate)", "y (pitch rate)", "z (yaw rate)"],
            "accel": ["x (forward)", "y (right)", "z (down)"],
            "gnss_pos": ["North", "East", "Down"], "gnss_vel": ["North", "East", "Down"],
            "mag": ["heading"], "baro": ["altitude"]}
# display unit: (name, factor applied to SI values)
UNITS = {"gyro": ("deg/s", 1 / DEG), "accel": ("m/s$^2$", 1.0), "gnss_pos": ("m", 1.0),
         "gnss_vel": ("m/s", 1.0), "mag": ("deg", 1 / DEG), "baro": ("m", 1.0)}
WINDOW = {"gyro": 20, "accel": 20, "gnss_pos": 60, "gnss_vel": 60, "mag": 40, "baro": 60}

EQUATIONS = {
    "gyro": r"$\tilde{\boldsymbol{\omega}}=\boldsymbol{\omega}+\mathbf{b}_g+\mathbf{n}_g$",
    "accel": r"$\tilde{\mathbf{f}}=\mathbf{R}^{\top}(\dot{\mathbf{v}}-g\,\mathbf{e}_3)+\mathbf{b}_a+\mathbf{n}_a$",
    "gnss_pos": r"$\tilde{\mathbf{p}}=\mathbf{p}+\mathbf{b}_p+\mathbf{n}_p$",
    "gnss_vel": r"$\tilde{\mathbf{v}}=\mathbf{v}+\mathbf{n}_v$",
    "mag": r"$\tilde{\psi}=\psi+b_\psi+n_\psi$",
    "baro": r"$\tilde{h}=-z_n+b_h+n_h$",
}
HELP = {
    "gyro": "Measures the body angular rate. The boat model is 3-DOF, so its true x and y rates are zero and "
            "only the yaw rate is real. Noise is set as a DENSITY (datasheet unit); noise per sample = "
            "density * sqrt(rate). Integrating a gyro bias gives a heading error that grows linearly in time.",
    "accel": "Measures SPECIFIC FORCE, not acceleration: at rest it reads -g = -9.81 on z (z points down). "
             "A bias integrated twice gives a position error of 0.5 * b * t^2. This is why an INS alone "
             "drifts and needs GNSS.",
    "gnss_pos": "NED position. Error = slow correlated part (Gauss-Markov: atmosphere, satellite geometry) + small "
                "white noise. Vertical error ~2x horizontal. The map shows the fixes around the true path and a "
                "2-sigma circle. Use 'GNSS off' to simulate an outage (Phase 5).",
    "gnss_vel": "Velocity OVER GROUND (from Doppler), mostly white noise. Over ground, not through water/air: "
                "the difference between the two is the current or the wind.",
    "mag": "Simple heading model. The constant part is hard-iron disturbance from motors and metal on board; the "
           "slow part is local field change. Heading errors are wrapped to +-180 deg.",
    "baro": "Altitude from air pressure. Zeroed at start, then the bias drifts (random walk) because pressure "
            "changes with weather. The boat has no barometer.",
}


def slider_specs(key, s):
    """(label, min, max, step or list, getter, setter, unit text) for the selected sensor."""
    dU = DEG
    rates = {"gyro": [10, 20, 25, 50, 100], "accel": [10, 20, 25, 50, 100], "gnss_pos": [1, 2, 5, 10],
             "gnss_vel": [1, 2, 5, 10], "mag": [10, 20, 25, 50], "baro": [10, 20, 25, 50]}[key]
    sp = [("rate [Hz]", rates[0], rates[-1], rates, lambda: s.rate, None)]
    if key == "gyro":
        sp += [("noise density\n[deg/s/$\\sqrt{Hz}$]", 0, 0.05, 0.001, lambda: s.density / dU, lambda v: setattr(s, "density", v * dU)),
               ("turn-on bias $b_0$\n[deg/s]", 0, 1.0, 0.01, lambda: s.bias.b0 / dU, lambda v: setattr(s.bias, "b0", v * dU)),
               ("bias $\\sigma_b$ [deg/s]", 0, 0.2, 0.002, lambda: s.bias.sigma / dU, lambda v: setattr(s.bias, "sigma", v * dU)),
               ("bias time $T$ [s]", 10, 1000, 10, lambda: s.bias.T, lambda v: setattr(s.bias, "T", v))]
    elif key == "accel":
        sp += [("noise density\n[m/s$^2$/$\\sqrt{Hz}$]", 0, 0.02, 0.0002, lambda: s.density, lambda v: setattr(s, "density", v)),
               ("turn-on bias $b_0$\n[m/s$^2$]", 0, 0.5, 0.005, lambda: s.bias.b0, lambda v: setattr(s.bias, "b0", v)),
               ("bias $\\sigma_b$ [m/s$^2$]", 0, 0.05, 0.0005, lambda: s.bias.sigma, lambda v: setattr(s.bias, "sigma", v)),
               ("bias time $T$ [s]", 10, 1000, 10, lambda: s.bias.T, lambda v: setattr(s.bias, "T", v))]
    elif key == "gnss_pos":
        sp += [("white noise $\\sigma$ [m]", 0, 3, 0.05, lambda: s.sigma, lambda v: setattr(s, "sigma", v)),
               ("slow error $\\sigma_b$ [m]", 0, 5, 0.1, lambda: s.bias.sigma, lambda v: setattr(s.bias, "sigma", v)),
               ("slow error $T$ [s]", 5, 600, 5, lambda: s.bias.T, lambda v: setattr(s.bias, "T", v)),
               ("vertical factor [x]", 1, 3, 0.1, lambda: s.axis_scale[2], lambda v: s.axis_scale.__setitem__(2, v))]
    elif key == "gnss_vel":
        sp += [("white noise $\\sigma$ [m/s]", 0, 0.5, 0.005, lambda: s.sigma, lambda v: setattr(s, "sigma", v)),
               ("vertical factor [x]", 1, 3, 0.1, lambda: s.axis_scale[2], lambda v: s.axis_scale.__setitem__(2, v))]
    elif key == "mag":
        sp += [("white noise $\\sigma$ [deg]", 0, 5, 0.05, lambda: s.sigma / dU, lambda v: setattr(s, "sigma", v * dU)),
               ("hard-iron $b_0$ [deg]", 0, 10, 0.1, lambda: s.bias.b0 / dU, lambda v: setattr(s.bias, "b0", v * dU)),
               ("slow error $\\sigma_b$ [deg]", 0, 3, 0.05, lambda: s.bias.sigma / dU, lambda v: setattr(s.bias, "sigma", v * dU)),
               ("slow error $T$ [s]", 10, 600, 10, lambda: s.bias.T, lambda v: setattr(s.bias, "T", v))]
    elif key == "baro":
        sp += [("white noise $\\sigma$ [m]", 0, 1, 0.01, lambda: s.sigma, lambda v: setattr(s, "sigma", v)),
               ("drift $\\sigma_b$ [m/$\\sqrt{s}$]", 0, 0.1, 0.002, lambda: s.bias.sigma, lambda v: setattr(s.bias, "sigma", v)),
               ("offset $b_0$ [m]", 0, 5, 0.1, lambda: s.bias.b0, lambda v: setattr(s.bias, "b0", v)),
               ("bias time $T$ [s]", 10, 1000, 10, lambda: s.bias.T, lambda v: setattr(s.bias, "T", v))]
    return sp


# ================================================================ window
class SensorLab:
    REGIONS = {"map": (0.285, 0.50, 0.585, 1.0), "series": (0.585, 0.50, 1.0, 1.0),
               "err": (0.285, 0.0, 0.64, 0.465), "hist": (0.64, 0.0, 0.815, 0.465),
               "allan": (0.815, 0.0, 1.0, 0.465)}

    def __init__(self, world):
        self.w = world
        self.veh, self.key, self.ch = "quad", "gyro", 2
        self.running, self.speed = True, 4
        self.half = {"usv": 40.0, "quad": 90.0}
        self.last = time.perf_counter()
        self.real_speed = 0.0
        self.dyn_axes, self.dyn_widgets, self.all_btns = [], [], []
        self.allan_data, self.allan_due = None, 0.0
        self.nframe, self.bg, self.imgs = 0, None, {}
        self.panel_dirty, self.dirty_axes, self.help_dirty = True, set(), False
        self.hover_ax = self.pressed_ax = None

        plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                             "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                             "grid.color": LINE, "axes.spines.top": False, "axes.spines.right": False})
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        try:
            self.fig.canvas.manager.set_window_title("Sensor lab: true values vs measurements")
        except Exception:
            pass
        self.fig.patches.append(plt.Rectangle((0, 0), 0.285, 1, transform=self.fig.transFigure,
                                              facecolor=PANEL, zorder=-1))
        self.fig.text(0.015, 0.965, "Sensor lab", fontsize=15, weight="bold", color=INK)
        self.fig.text(0.015, 0.943, "measurement = truth + bias + noise", color=MUTED)
        self.eq_text = self.fig.text(0.015, 0.36, "", fontsize=11, color=INK)
        self.help_text = self.fig.text(0.015, 0.335, "", fontsize=8.4, color=INK, va="top")
        self.hud = self.fig.text(0.30, 0.474, "", family="monospace", fontsize=8.4, color=INK, va="center")
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [Line2D([], [], color=INK, lw=1.6, label="true"),
                   Line2D([], [], color=ORANGE, lw=1, marker=".", label="measured / GNSS fix"),
                   Line2D([], [], color=ORANGE, lw=1, ls="--", label="2$\\sigma$ GNSS circle"),
                   Line2D([], [], color=BLUE, lw=2.5, label="heading"),
                   Line2D([], [], color=BLUE, lw=2, ls="--", label="true bias"),
                   Patch(color=BLUE, alpha=0.18, label="bias $\\pm1\\sigma$ (set noise)"),
                   Line2D([], [], color=BLUE, lw=2, label="Gaussian with set $\\sigma$")]
        self.fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.295, 0.494), ncol=7,
                        fontsize=7.5, frameon=False, handlelength=1.8, columnspacing=1.4)

        self._static_widgets()
        self._build_axes()
        self.select(self.veh, self.key)

        self.anim = [self.ax_map, self.ax_err, self.ax_hist, self.ax_allan, self.hud]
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
        self.all_btns.append(b)            # keep a reference, or the button stops working
        return b

    def _static_widgets(self):
        ax = self.fig.add_axes([0.015, 0.845, 0.11, 0.065], facecolor=PANEL)
        ax.set_title("Vehicle", loc="left", fontsize=9, color=MUTED)
        self.rb_veh = _radio(ax, ["Boat (USV)", "Drone (UAV)"], active=1)
        self.rb_veh.drawon = False
        self.rb_veh.on_clicked(lambda l: self.select("usv" if l.startswith("Boat") else "quad", self.key))
        ax = self.fig.add_axes([0.135, 0.73, 0.145, 0.18], facecolor=PANEL)
        ax.set_title("Sensor", loc="left", fontsize=9, color=MUTED)
        self.rb_sensor = _radio(ax, SENSOR_LABELS, active=0)
        self.rb_sensor.drawon = False
        self.rb_sensor.on_clicked(lambda l: self.select(self.veh, SENSORS[SENSOR_LABELS.index(l)]))
        self.ax_ch = None
        w, y1, y2 = 0.064, 0.075, 0.02
        self.b_pause = self._btn([0.015, y1, w, 0.04], "Pause", self.on_pause, color="#ffe0cc")
        self.b_restart = self._btn([0.082, y1, w, 0.04], "Restart", self.on_restart)
        self.b_speed = self._btn([0.149, y1, w, 0.04], "Speed 4x", self.on_speed)
        self.b_ideal = self._btn([0.216, y1, w, 0.04], "Ideal: off", self.on_ideal)
        self.b_seed = self._btn([0.015, y2, 0.085, 0.04], "New noise", self.on_seed)
        self.b_gnss = self._btn([0.105, y2, 0.085, 0.04], "GNSS: on", self.on_gnss)
        self.b_def = self._btn([0.195, y2, 0.085, 0.04], "Defaults", self.on_defaults)

    def sensor(self):
        return self.w.suites[self.veh][self.key]

    def select(self, veh, key):
        if veh == "usv" and key == "baro":
            self.rb_sensor.eventson = False
            self.rb_sensor.set_active(SENSORS.index(self.key if self.key != "baro" else "gyro"))
            self.rb_sensor.eventson = True
            key = self.key if self.key != "baro" else "gyro"
            self.flash = "The boat has no barometer (its altitude is always 0)."
        else:
            self.flash = None
        if veh != self.veh or key != self.key:
            self.ch = 0 if key not in ("gyro",) else 2
            if key in ("accel",):
                self.ch = 0
        self.veh, self.key = veh, key
        if self.ch >= len(CHANNELS[key]):
            self.ch = 0
        self._build_series_axes()             # first the chart axes, then the widgets
        self._setup_artists()
        self._build_dynamic()
        self.allan_data, self.allan_due = None, 0.0
        self.imgs = {}
        self.panel_dirty = True

    def _clear_dynamic(self):
        for a in self.dyn_axes:
            a.remove()
        self.dyn_axes, self.dyn_widgets = [], []

    def _build_dynamic(self):
        self._clear_dynamic()
        s = self.sensor()
        f = self.fig
        # channel choice (for error / histogram / Allan)
        chans = CHANNELS[self.key]
        ax = f.add_axes([0.015, 0.725, 0.11, 0.025 + 0.022 * len(chans)], facecolor=PANEL)
        ax.set_title("Channel", loc="left", fontsize=9, color=MUTED)
        rb = _radio(ax, chans, active=self.ch)
        rb.on_clicked(lambda l: self._set_channel(chans.index(l)))
        self.dyn_axes.append(ax); self.dyn_widgets.append(rb)
        # sliders
        for i, (label, lo, hi, step, get, setv) in enumerate(slider_specs(self.key, s)):
            y = 0.685 - i * 0.052
            ax = f.add_axes([0.115, y, 0.12, 0.022], facecolor="#e1e8ed")
            if isinstance(step, list):
                sl = Slider(ax, label, lo, hi, valinit=get(), valstep=step, valfmt="%.0f", color=ORANGE)
                sl.on_changed(lambda v: self._set_rate(v))
            else:
                dec = max(0, -int(np.floor(np.log10(step)))) if step < 1 else 0
                sl = Slider(ax, label, lo, hi, valinit=get(), valstep=step, valfmt=f"%.{dec}f", color=ORANGE)
                sl.on_changed(lambda v, setv=setv: (setv(v), self._changed()))
            sl.label.set_fontsize(8)
            sl.label.set_linespacing(0.95)
            self.dyn_axes.append(ax); self.dyn_widgets.append(sl)
        # bias model
        if self.key != "gnss_vel":
            ax = f.add_axes([0.015, 0.395, 0.13, 0.085], facecolor=PANEL)
            ax.set_title("Bias model", loc="left", fontsize=9, color=MUTED)
            kinds = ["none", "constant", "random_walk", "gauss_markov"]
            rb = _radio(ax, ["no bias", "constant", "random walk", "Gauss-Markov"],
                              active=kinds.index(s.bias.kind))
            for t in rb.labels:
                t.set_fontsize(8)
            rb.on_clicked(lambda l: (setattr(s.bias, "kind",
                                             kinds[["no bias", "constant", "random walk", "Gauss-Markov"].index(l)]),
                                     self._changed()))
            self.dyn_axes.append(ax); self.dyn_widgets.append(rb)
        for wdg in self.dyn_widgets:
            wdg.drawon = False
        self.eq_text.set_text(EQUATIONS[self.key])
        self.update_help()

    def _set_channel(self, i):
        self.ch = i
        self.allan_data, self.allan_due = None, 0.0
        self._setup_artists()
        self.imgs = {}

    def _set_rate(self, v):
        s = self.sensor()
        if self.key.startswith("gnss"):                  # position and velocity come from one receiver
            for k in ("gnss_pos", "gnss_vel"):
                self.w.suites[self.veh][k].set_rate(int(v), self.w.t)
        else:
            s.set_rate(int(v), self.w.t)
        self._changed()

    def _changed(self):
        self.allan_due = 0.0
        self.update_help()

    def update_help(self):
        s = self.sensor()
        name, fac = UNITS[self.key]
        name = name.replace("$^2$", "^2")
        sig = s.sigma_sample()[min(self.ch, s.n - 1)] * fac
        lines = [HELP[self.key], ""]
        if s.density is not None:
            lines.append(f"Noise per sample = density x sqrt(rate) = {sig:.4g} {name}.")
        else:
            lines.append(f"Noise per sample = {sig:.4g} {name}.")
        b = s.bias.value(s.axis_scale)[min(self.ch, s.n - 1)] if s.bias.kind != "none" else 0.0
        if self.key == "gyro":
            lines.append(f"Current bias on this axis: {b / DEG:.3f} deg/s. Pure integration for 60 s "
                         f"would give a heading error of {abs(b / DEG) * 60:.1f} deg.")
        elif self.key == "accel":
            lines.append(f"Current bias on this axis: {b:.4f} m/s^2. Double integration for 60 s "
                         f"would give a position error of 0.5*b*t^2 = {abs(b) * 0.5 * 3600:.0f} m.")
        elif s.bias.kind != "none":
            lines.append(f"Current bias on this channel: {b * fac:.3f} {name}.")
        if self.flash:
            lines += ["", self.flash]
        txt = "\n".join(textwrap.fill(p, 62) if p else "" for p in lines)
        if txt != self.help_text.get_text():
            self.help_text.set_text(txt)
            self.help_dirty = True

    # ------------------------------------------------------------ buttons
    def on_pause(self, e):
        self.running = not self.running
        self.b_pause.label.set_text("Pause" if self.running else "Resume")
        self.dirty_axes.add(self.b_pause.ax)

    def on_restart(self, e):
        self.w.reset(); self.imgs = {}; self.allan_data = None

    def on_seed(self, e):
        self.w.reset(new_seed=self.w.seed + 1); self.imgs = {}; self.allan_data = None
        self.update_help()

    def on_speed(self, e):
        seq = [1, 2, 4, 8]
        self.speed = seq[(seq.index(self.speed) + 1) % 4]
        self.b_speed.label.set_text(f"Speed {self.speed}x"); self.dirty_axes.add(self.b_speed.ax)

    def on_ideal(self, e):
        self.w.set_ideal(not self.w.ideal)
        self.b_ideal.label.set_text(f"Ideal: {'on' if self.w.ideal else 'off'}"); self.dirty_axes.add(self.b_ideal.ax)
        self.allan_due = 0.0

    def on_gnss(self, e):
        self.w.set_gnss(not self.w.gnss_on)
        self.b_gnss.label.set_text(f"GNSS: {'on' if self.w.gnss_on else 'OFF'}")
        self.b_gnss.color = "white" if self.w.gnss_on else "#ffd9d4"
        self.b_gnss.ax.set_facecolor(self.b_gnss.color)
        self.dirty_axes.add(self.b_gnss.ax)

    def on_defaults(self, e):
        fresh = make_suite(self.veh, self.w.seed)
        for k in ([self.key] if not self.key.startswith("gnss") else ["gnss_pos", "gnss_vel"]):
            old = self.w.suites[self.veh][k]
            new = fresh[k]
            new.enabled, new.ideal = old.enabled, old.ideal
            new.next_t = self.w.t
            self.w.suites[self.veh][k] = new
        self.select(self.veh, self.key)

    # ------------------------------------------------------------ axes
    def _build_axes(self):
        f = self.fig
        self.ax_map = f.add_axes([0.325, 0.55, 0.235, 0.40])
        self.ax_err = f.add_axes([0.335, 0.08, 0.285, 0.33])
        self.ax_hist = f.add_axes([0.675, 0.08, 0.125, 0.33])
        self.ax_allan = f.add_axes([0.855, 0.08, 0.135, 0.33])
        self.series = []

    def _build_series_axes(self):
        for ax in self.series:
            ax.remove()
        n = len(CHANNELS[self.key])
        h = (0.40 - 0.035 * (n - 1)) / n
        self.series = []
        for i in range(n):
            y = 0.55 + (n - 1 - i) * (h + 0.035)
            ax = self.fig.add_axes([0.635, y, 0.35, h])
            ax.set_animated(True)
            self.series.append(ax)

    # ------------------------------------------------------------ drawing
    def _hist_data(self):
        s = self.sensor()
        t, tr, me, bi = s.hist.ordered()
        return s, t, tr, me, bi

    @staticmethod
    def _ylim(ax, *arrays, pad=0.12, floor=1e-6):
        vals = [np.asarray(a).ravel() for a in arrays if a is not None and np.size(a)]
        if not vals:
            return
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if not len(v):
            return
        lo, hi = v.min(), v.max()
        span = max(hi - lo, floor)
        ax.set_ylim(lo - pad * span, hi + pad * span)

    # ---- artists are created once per selection; frames only change their data
    def _setup_artists(self):
        unit, fac = UNITS[self.key]
        names = CHANNELS[self.key]
        # map
        ax = self.ax_map; ax.cla()
        self.m_trail, = ax.plot([], [], color=INK, lw=1.4, label="true path")
        self.m_fix = ax.scatter([], [], s=9, color=ORANGE, alpha=0.75, zorder=3, label="GNSS fixes (60 s)")
        self.m_circle = Circle((0, 0), 1, fill=False, ls="--", color=ORANGE, lw=1, label="2$\\sigma$ GNSS error")
        ax.add_patch(self.m_circle)
        self.m_head, = ax.plot([], [], color=BLUE, lw=2.5, solid_capstyle="round")
        self.m_pos, = ax.plot([], [], "o", ms=7, color=BLUE, mec=INK, zorder=4, label="true position")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        self.m_title = ax.set_title("", loc="left", fontsize=10, weight="bold")
        # series
        self.s_lines = []
        for i, ax in enumerate(self.series):
            ax.cla()
            lm, = ax.plot([], [], color=ORANGE, lw=0.8, ms=4, label="measured", alpha=0.9)
            lt, = ax.plot([], [], color=INK, lw=1.6, label="true")
            self.s_lines.append((lm, lt))
            ax.set_ylabel(f"{names[i].split(' ')[0]} [{unit}]", fontsize=8)
            if i == 0:
                self.s_title = ax.set_title("", loc="left", fontsize=10, weight="bold", color=INK)
            if i < len(self.series) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("time [s]")
            if i == self.ch and len(self.series) > 1:
                for sp in ax.spines.values():
                    sp.set_color(ORANGE)
        # error
        ax = self.ax_err; ax.cla()
        from matplotlib.patches import Polygon
        self.e_band = Polygon(np.zeros((3, 2)), closed=True, color=BLUE, alpha=0.18, lw=0,
                              label="bias $\\pm1\\sigma$ (set)")
        ax.add_patch(self.e_band)
        self.e_err, = ax.plot([], [], color=ORANGE, lw=0.7, label="error = measured - true")
        self.e_bias, = ax.plot([], [], color=BLUE, lw=2, ls="--", label="true bias")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"Error on channel '{names[self.ch].split(' ')[0]}' (last 60 s)",
                     loc="left", fontsize=10, weight="bold", color=INK)
        ax.set_ylabel(f"[{unit}]"); ax.set_xlabel("time [s]")
        # histogram
        ax = self.ax_hist; ax.cla()
        self.h_bars, = ax.plot([], [], drawstyle="steps-mid", color=ORANGE, lw=1.5)
        self.h_fill = None
        self.h_gauss, = ax.plot([], [], color=BLUE, lw=2)
        self.h_text = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=7.5, family="monospace",
                              bbox=dict(facecolor="white", edgecolor=LINE, alpha=0.9))
        ax.set_title("Noise: (error - bias)", loc="left", fontsize=10, weight="bold", color=INK)
        ax.set_xlabel(f"[{unit}]"); ax.set_yticks([])
        from matplotlib.ticker import MaxNLocator
        for a in [self.ax_map, self.ax_err, self.ax_hist, *self.series]:
            a.xaxis.set_major_locator(MaxNLocator(5)); a.yaxis.set_major_locator(MaxNLocator(4))
        # Allan
        ax = self.ax_allan; ax.cla()
        ax.set_xscale("log"); ax.set_yscale("log")
        self.a_line, = ax.plot([], [], color=ORANGE, lw=2, marker="o", ms=3)
        self.a_ref, = ax.plot([], [], ls=":", color=MUTED, lw=1)
        self.a_txt = ax.text(1, 1, "", fontsize=7, color=MUTED, va="center")
        ax.set_title(f"Allan deviation [{unit}]", loc="left", fontsize=10, weight="bold", color=INK)
        ax.set_xlabel("averaging time $\\tau$ [s]")
        ax.grid(True, which="both", alpha=0.4)

    def draw_map(self):
        w = self.w
        x = w.xu if self.veh == "usv" else w.xq
        cx, cy, h = x[1], x[0], self.half[self.veh]
        tr = np.array(w.trail[self.veh]) if w.trail[self.veh] else np.zeros((0, 2))
        self.m_trail.set_data(tr[:, 0], tr[:, 1])
        gs = w.suites[self.veh]["gnss_pos"]
        t, tru, me, bi = gs.hist.ordered()
        keep = t > w.t - 60
        self.m_fix.set_offsets(np.column_stack([me[keep, 1], me[keep, 0]]) if keep.any() else np.zeros((0, 2)))
        sig = np.hypot(gs.sigma_sample()[0], gs.bias.sigma) if gs.bias.kind != "none" else gs.sigma_sample()[0]
        self.m_circle.center = (cx, cy); self.m_circle.set_radius(max(2 * sig, 1e-3))
        yaw = x[2] if self.veh == "usv" else float(np.arctan2(2 * (x[6] * x[9] + x[7] * x[8]), 1 - 2 * (x[8] ** 2 + x[9] ** 2)))
        L = 0.12 * h
        self.m_head.set_data([cx, cx + L * np.sin(yaw)], [cy, cy + L * np.cos(yaw)])
        self.m_pos.set_data([cx], [cy])
        self.ax_map.set_xlim(cx - h, cx + h); self.ax_map.set_ylim(cy - h, cy + h)
        self.m_title.set_text("Top view: true path vs GNSS" + ("  (GNSS OFF)" if not w.gnss_on else ""))
        self.m_title.set_color(RED if not w.gnss_on else INK)

    def draw_series(self):
        s, t, tr, me, bi = self._hist_data()
        unit, fac = UNITS[self.key]
        win = WINDOW[self.key]
        m = t > self.w.t - win
        stride = max(1, int(m.sum() / 1200))
        idx = np.flatnonzero(m)[::stride]
        low_rate = s.rate <= 10
        self.s_title.set_text(f"{SENSOR_LABELS[SENSORS.index(self.key)]}: true vs measured  ({s.rate:g} Hz, last {win} s)")
        for i, (ax, (lm, lt)) in enumerate(zip(self.series, self.s_lines)):
            if i >= me.shape[1]:
                break
            lm.set_linewidth(0 if low_rate else 0.8); lm.set_marker("." if low_rate else "None")
            if len(idx) > 1:
                ym, yt = me[idx, i] * fac, tr[idx, i] * fac
                lm.set_data(t[idx], ym); lt.set_data(t[idx], yt)
                self._ylim(ax, ym, yt, floor=1e-4)
            ax.set_xlim(max(0, self.w.t - win), max(win, self.w.t))

    def draw_err(self):
        s, t, tr, me, bi = self._hist_data()
        unit, fac = UNITS[self.key]
        m = t > self.w.t - 60
        stride = max(1, int(m.sum() / 1500))
        idx = np.flatnonzero(m)[::stride]
        c = self.ch
        if len(idx) > 1:
            err = s.error(me[idx, c], tr[idx, c]) * fac
            b = bi[idx, c] * fac
            sig = s.sigma_sample()[c] * fac
            tt = t[idx]
            self.e_band.set_xy(np.column_stack([np.r_[tt, tt[::-1]], np.r_[b - sig, (b + sig)[::-1]]]))
            self.e_err.set_data(tt, err); self.e_bias.set_data(tt, b)
            self._ylim(self.ax_err, err, b - sig, b + sig, [0.0], floor=1e-4)
        self.ax_err.set_xlim(max(0, self.w.t - 60), max(60, self.w.t))

    def draw_hist(self):
        s, t, tr, me, bi = self._hist_data()
        fac = UNITS[self.key][1]
        c = self.ch
        m = t > self.w.t - 120
        if m.sum() > 20:
            noise = (s.error(me[m, c], tr[m, c]) - bi[m, c]) * fac      # white part only
            sig = s.sigma_sample()[c] * fac
            if sig > 0:
                lim = 4 * sig
                hv, edges = np.histogram(noise, bins=40, range=(-lim, lim), density=True)
                mids = 0.5 * (edges[1:] + edges[:-1])
                self.h_bars.set_data(mids, hv)
                xx = np.linspace(-lim, lim, 120)
                g = np.exp(-0.5 * (xx / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
                self.h_gauss.set_data(xx, g)
                self.ax_hist.set_xlim(-lim, lim); self.ax_hist.set_ylim(0, 1.25 * max(hv.max(), g.max()))
            else:
                self.h_bars.set_data([], []); self.h_gauss.set_data([], [])
            self.h_text.set_text(f"mean {noise.mean():+.3g}\nstd   {noise.std():.3g}\nset   {sig:.3g}\nn = {len(noise)}")

    def compute_allan(self):
        s, t, tr, me, bi = self._hist_data()
        c = self.ch
        if len(t) < 60:
            self.allan_data = None
            return
        err = s.error(me[:, c], tr[:, c]) * UNITS[self.key][1]
        self.allan_data = allan_deviation(err, 1.0 / s.rate)

    def draw_allan(self):
        if self.allan_data is not None and len(self.allan_data[0]) > 2 and np.all(self.allan_data[1] > 0):
            tau, ad = self.allan_data
            self.a_line.set_data(tau, ad)
            tt = np.array([tau[0], tau[-1]])
            ref = ad[0] * (tt / tau[0]) ** -0.5
            self.a_ref.set_data(tt, ref)
            self.a_txt.set_position((tt[-1], ref[-1])); self.a_txt.set_text(" -1/2\n white")
            self.ax_allan.set_xlim(tau[0] * 0.8, tau[-1] * 3)
            lo, hi = min(ad.min(), ref.min()), max(ad.max(), ref.max())
            self.ax_allan.set_ylim(lo / 1.6, hi * 1.6)
        else:
            self.a_line.set_data([], []); self.a_ref.set_data([], []); self.a_txt.set_text("")

    def hud_text(self):
        w = self.w
        s = self.sensor()
        status = "ON" if w.gnss_on else "OFF (outage)"
        return (f"t = {w.t:6.1f} s (x{self.real_speed:.1f})   |   pilots use the TRUE state (no navigation filter yet)"
                f"   |   GNSS: {status}   |   {s.name}: {len(s.hist)} samples stored"
                + ("   |   IDEAL SENSORS" if w.ideal else ""))

    # ------------------------------------------------------------ mouse and panel
    def _widget_axes(self):
        skip = set([self.ax_map, self.ax_err, self.ax_hist, self.ax_allan, *self.series])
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
            self.half[self.veh] = float(np.clip(self.half[self.veh] * (1 / 1.2 if e.button == "up" else 1.2), 10, 600))

    def _on_draw(self, event):
        if len(self.series) != len(CHANNELS[self.key]):
            return                            # widgets are being rebuilt; next frame redraws
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.imgs = {}
        for name in self.REGIONS:
            self._draw_region(name, cache=False)
        self.hud.set_text(self.hud_text()); self.fig.draw_artist(self.hud)

    def _fill(self, bb, color):
        r = plt.Rectangle((bb.x0, bb.y0), bb.width, bb.height, transform=None, facecolor=color, edgecolor="none")
        r.set_figure(self.fig); self.fig.draw_artist(r)

    def _redraw_panel(self):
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
        c, f = self.fig.canvas, self.fig
        rend = c.get_renderer()
        c.restore_region(self.bg)
        for ax in list(self.dirty_axes):
            if ax in f.axes:
                bb = ax.get_tightbbox(rend).padded(3)
                self._fill(bb, PANEL if bb.x1 <= 0.285 * f.bbox.width + 4 else "white")
                f.draw_artist(ax)
        if self.help_dirty:
            self._fill(Bbox.from_extents(0.0, 0.115, 0.285, 0.39).transformed(f.transFigure), PANEL)
            self.eq_text.draw(rend); self.help_text.draw(rend)
        self.bg = c.copy_from_bbox(f.bbox)

    def _region_bbox(self, name):
        return Bbox.from_extents(*self.REGIONS[name]).transformed(self.fig.transFigure)

    def _draw_region(self, name, cache=True):
        if name == "map":
            self.draw_map(); self.fig.draw_artist(self.ax_map)
        elif name == "series":
            self.draw_series()
            for ax in self.series:
                self.fig.draw_artist(ax)
        elif name == "err":
            self.draw_err(); self.fig.draw_artist(self.ax_err)
        elif name == "hist":
            self.draw_hist(); self.fig.draw_artist(self.ax_hist)
        elif name == "allan":
            self.draw_allan(); self.fig.draw_artist(self.ax_allan)
        self.imgs[name] = self.fig.canvas.copy_from_bbox(self._region_bbox(name))

    # ------------------------------------------------------------ one frame
    def tick(self, dt_override=None):
        now = time.perf_counter()
        dt = dt_override if dt_override is not None else min(now - self.last, 0.1)
        self.last = now
        sim_dt = dt * self.speed if self.running else 0.0
        if sim_dt > 0:
            self.w.advance(sim_dt)
        self.real_speed = 0.8 * self.real_speed + 0.2 * (sim_dt / max(dt, 1e-3))
        self.help_clock = getattr(self, "help_clock", 0.0) - dt
        if self.help_clock <= 0:              # live numbers in the help text: once per second is enough
            self.update_help(); self.help_clock = 1.0
        return dt

    def _restore_bg(self, bb):
        """Restore only the rectangle bb (display coords) from the clean background."""
        H = self.fig.bbox.height
        self.fig.canvas.restore_region(self.bg, bbox=(int(bb.x0), int(H - bb.y1), int(np.ceil(bb.x1)), int(np.ceil(H - bb.y0))),
                                       xy=(0, 0))

    def frame(self, dt_override=None):
        dt = self.tick(dt_override)
        c, f = self.fig.canvas, self.fig
        if self.bg is None:
            c.draw_idle(); return
        full = False
        if self.panel_dirty:
            self.panel_dirty = False; self.dirty_axes.clear(); self.help_dirty = False
            self._redraw_panel(); full = True
        elif self.dirty_axes or self.help_dirty:
            self._redraw_parts(); self.dirty_axes.clear(); self.help_dirty = False; full = True
        # One chart per frame (the map every 2nd frame). Statistics change slowly.
        k = self.nframe % 6
        self.nframe += 1
        self.allan_due -= dt
        todo = [["series"], ["map"], ["err"], ["map"], ["series"], ["map"]][k]
        if k == 5:
            if self.allan_due <= 0:
                self.compute_allan(); self.allan_due = 3.0
                todo = ["map", "allan"]
            else:
                todo = ["map", "hist"]
        for name in self.REGIONS:
            if name not in self.imgs and name not in todo:
                todo.append(name)
        if full:                              # the panel redraw wiped the charts: paste them back
            for name, img in self.imgs.items():
                if name not in todo:
                    c.restore_region(img)
        for name in todo:
            self._restore_bg(self._region_bbox(name))
            self._draw_region(name)
        hud_bb = Bbox.from_extents(0.285, 0.465, 1.0, 0.485).transformed(f.transFigure)
        self._restore_bg(hud_bb)
        self.hud.set_text(self.hud_text()); f.draw_artist(self.hud)
        if full:
            c.blit(f.bbox)
        else:                                 # send only what changed to the screen
            for name in todo:
                c.blit(self._region_bbox(name))
            c.blit(hud_bb)

    def snapshot(self, path):
        for a in self.anim + self.series:
            a.set_animated(False)
        self.draw_map(); self.draw_series(); self.draw_err(); self.draw_hist()
        self.compute_allan(); self.draw_allan(); self.hud.set_text(self.hud_text())
        self.fig.savefig(path, dpi=80)
        for a in self.anim + self.series:
            a.set_animated(True)

    def run(self):
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.frame)
        self.timer.start()
        plt.show()


# ================================================================ main
def selftest():
    import gc
    from matplotlib.backend_bases import MouseEvent
    w = World()
    v = SensorLab(w)
    c = v.fig.canvas
    c.draw()
    gc.collect()

    def click(ax):
        bb = ax.get_window_extent(); x, y = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
        for name in ("button_press_event", "button_release_event"):
            c.callbacks.process(name, MouseEvent(name, c, x, y, 1))

    t0 = time.perf_counter()
    for _ in range(300):
        v.frame(dt_override=0.04)
    print(f"frame (speed 4x, 25 fps step): {(time.perf_counter() - t0) / 300 * 1000:.1f} ms")
    v.snapshot("sensor_gyro.png")
    for key in ("accel", "gnss_pos", "gnss_vel", "mag", "baro"):
        v.rb_sensor.set_active(SENSORS.index(key))
        for _ in range(30):
            v.frame(dt_override=0.04)
    v.rb_sensor.set_active(SENSORS.index("accel"))
    v.snapshot("sensor_accel.png")
    v.rb_veh.set_active(0)                              # boat
    v.rb_sensor.set_active(SENSORS.index("gnss_pos"))
    for _ in range(300):
        v.frame(dt_override=0.04)
    v.snapshot("sensor_gnss_boat.png")
    n0 = len(v.sensor().hist)
    click(v.b_gnss.ax)
    for _ in range(100):
        v.frame(dt_override=0.04)
    print("GNSS outage: samples stopped" if len(v.sensor().hist) == n0 else "GNSS outage FAILED")
    click(v.b_gnss.ax)
    v.rb_sensor.set_active(SENSORS.index("baro"))
    print("boat barometer refused:", v.key != "baro")
    click(v.b_ideal.ax)
    for _ in range(50):
        v.frame(dt_override=0.04)
    s = v.w.suites["usv"]["gyro"]
    t, tr, me, bi = s.hist.ordered()
    print("ideal mode, last 20 gyro samples equal truth:", np.array_equal(tr[-20:], me[-20:]))
    click(v.b_ideal.ax)
    tb = w.t; click(v.b_restart.ax)
    print(f"Restart: t {tb:.1f} -> {w.t:.1f}")
    print("all checks done")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        SensorLab(World()).run()
