"""
sar_nav_studio.py -- All labs in one program, with tabs, one shared simulation and one parameter panel.

    left  : vehicle, run controls, scenario switches, ALL parameters (dynamics, current/wind,
            pilot, sensors, Kalman filter). A change acts at once on the running simulation.
    tabs  : 1 Dynamics 3D      true motion, forces, current/wind
            2 Sensors          true value vs measurement, noise, bias, Allan deviation
            3 Filter (top)     estimate vs truth from above, errors, learned biases, jerk
            4 Navigation 3D    true vehicle and the filter's "ghost" in 3-D
            5 Experiments      GNSS outage test with the same parameters (table + charts)
    Every tab looks at the SAME run:  dynamics -> sensors -> Kalman filter -> pilot.

Files needed in the same folder:
    studio_engine.py, filter_world.py, nav_filter.py, sensors.py, dynamics_lab.py,
    usv_3dof.py, quadrotor_6dof.py, controllers.py, environment.py
Run:
    python sar_nav_studio.py
Only Python, numpy and matplotlib are needed (tkinter comes with Python).
"""
import concurrent.futures as cf
import copy
import csv
import multiprocessing as mp
import os
import queue
import sys
import threading
import time

import numpy as np
sys.modules.setdefault("sar_nav_studio", sys.modules[__name__])
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.transforms import Bbox
from matplotlib.patches import Circle, Polygon, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from studio_engine import (Engine, SPEC, CONFIG_DEFAULTS, SENSOR_GROUPS, SENSOR_NAMES, default_config,
                           save_config, load_config, env_group, pilot_group, outage_experiment, summarize, DEG, G,
                           experiment_jobs, _exp_job)
from dynamics_lab import (boat_shape, drone_shapes, to_world, densify, current_many, wind_many,
                          ORANGE, BLUE, AQUA, INK, MUTED, LINE, PANEL, SEA, SEA_GRID, CUR_P, WIND_P, DARK)
from sensors import allan_deviation
from quadrotor_6dof import quat_to_rot
from usv_3dof import rot2d, wrap_angle
from nav_filter import IV, IPSI

RED, GREEN, GHOST, OUT_BG = "#c62828", "#1b7f4c", "#2a78d6", "#fbe3df"
MODEL = "#0f8a4a"                     # the model-based filter (green); the normal filter is GHOST (blue)
PURPLE = "#7a3fb0"                    # the model-based filter + current / wind (purple)
COOP_COL = "#0f9d8a"         # the cooperative filter (teal)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

matplotlib.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                            "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                            "grid.color": LINE, "axes.spines.top": False, "axes.spines.right": False})


def rot_z(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def nan3():
    return np.full((1, 3), np.nan)


def ylim_auto(ax, arrays, lo0=None, pad=0.12, floor=1e-3):
    v = [np.asarray(a, float).ravel() for a in arrays if a is not None and np.size(a)]
    if not v:
        return
    v = np.concatenate(v)
    v = v[np.isfinite(v)]
    if not len(v):
        return
    lo, hi = v.min(), v.max()
    if lo0 is not None:
        lo = min(lo, lo0)
    span = max(hi - lo, floor)
    ax.set_ylim(lo - (pad * span if lo0 is None or lo < lo0 else 0), hi + pad * span)


def outage_spans(t, gnss):
    """[(t0, t1)] where GNSS was off."""
    off = np.asarray(gnss) < 0.5
    if not off.any():
        return []
    d = np.diff(np.r_[0, off.astype(int), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [(t[a], t[b]) for a, b in zip(s, e)]


# ====================================================================== base class of a tab
class BlitView:
    """A tab with one matplotlib figure. Only the parts that change are redrawn (blitting).

    Regions are screen rectangles (figure fractions) with the artists drawn in them.
    A region with period p gets a new picture every p-th frame; otherwise its saved picture is pasted.
    """
    title = ""

    def __init__(self, app, nb):
        self.app = app
        self.page = ttk.Frame(nb)
        nb.add(self.page, text=self.title)
        self.bar = ttk.Frame(self.page)
        self.bar.pack(side="top", fill="x", padx=8, pady=(5, 2))
        self.fig = Figure(figsize=(12, 8), dpi=100, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.page)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.regions, self.imgs, self.compasses = [], {}, {}
        self.bg, self.need_full, self.n = None, True, 0
        self.build()
        for r in self.regions:
            for a in r[1]:
                a.set_animated(True)

    @property
    def E(self):
        return self.app.engine

    def region(self, name, artists, ext, period=1, offset=0):
        self.regions.append((name, artists, ext, period, offset))

    def add_compass(self, region, rect, who=None):
        """Small current / wind compass (true and estimated) inside region `region` (FlowCompass)."""
        cp = FlowCompass(self, rect, who)
        for r in self.regions:
            if r[0] == region:
                r[1].append(cp.ax)
        self.compasses.setdefault(region, []).append(cp)

    def _update(self, name):
        self.update(name)
        for cp in self.compasses.get(name, ()):
            cp.update()

    def _bbox(self, ext):
        return Bbox.from_extents(*ext).transformed(self.fig.transFigure)

    def _on_draw(self, _ev):
        c = self.canvas
        self.bg = c.copy_from_bbox(self.fig.bbox)
        self.imgs = {}
        for name, arts, ext, p, o in self.regions:
            self._update(name)
            for a in arts:
                self.fig.draw_artist(a)
            self.imgs[name] = c.copy_from_bbox(self._bbox(ext))

    def frame(self):
        c = self.canvas
        if self.bg is None or self.need_full:
            self.need_full = False
            c.draw()
            return
        c.restore_region(self.bg)
        for name, arts, ext, p, o in self.regions:
            if name not in self.imgs or self.n % p == o % p:
                self._update(name)
                for a in arts:
                    self.fig.draw_artist(a)
                self.imgs[name] = c.copy_from_bbox(self._bbox(ext))
            else:
                c.restore_region(self.imgs[name])
        c.blit(self.fig.bbox)
        self.n += 1

    # to be written by each tab
    def build(self):
        pass

    def update(self, name):
        pass

    def on_engine_rebuilt(self):
        """Vehicle switched or run restarted."""
        self.need_full = True

    def snapshot(self, path, dpi=80):
        for name, arts, ext, p, o in self.regions:
            self._update(name)
            for a in arts:
                a.set_animated(False)
        self.fig.savefig(path, dpi=dpi)
        for name, arts, ext, p, o in self.regions:
            for a in arts:
                a.set_animated(True)
        self.need_full = True


class Scene3DMixin:
    """Sea, grid, north arrow, view box and mouse rotation shared by the two 3-D tabs."""

    def build_scene(self, rect):
        ax = self.ax3 = self.fig.add_axes(rect, projection="3d")
        ax.view_init(elev=28, azim=-120)
        ax.set_axis_off()
        ax.patch.set_visible(False)
        ax.disable_mouse_rotation()
        self.sea = Poly3DCollection([np.zeros((4, 3))], facecolor=SEA, alpha=0.55, edgecolor="none")
        ax.add_collection3d(self.sea)
        self.grid_line, = ax.plot([], [], [], color=SEA_GRID, lw=0.6, alpha=0.8)
        self.north_line, = ax.plot([], [], [], color=INK, lw=2.5)
        self.north_text = ax.text(0, 0, 0, "N", color=INK, fontsize=11, weight="bold")
        self.path_line, = ax.plot([], [], [], ls=(0, (4, 3)), color=MUTED, lw=1.1)
        self.cam, self.half = "follow", 45.0
        self.drag = None
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("button_release_event", lambda e: setattr(self, "drag", None))
        self.canvas.mpl_connect("motion_notify_event", self._move)
        self.canvas.mpl_connect("scroll_event", self._scroll)

    def scene_toolbar(self):
        ttk.Label(self.bar, text="View:").pack(side="left")
        self.cam_var = tk.StringVar(value="follow")
        cb = ttk.Combobox(self.bar, textvariable=self.cam_var, values=["follow", "overview"], width=9, state="readonly")
        cb.pack(side="left", padx=(2, 8))
        cb.bind("<<ComboboxSelected>>", lambda e: setattr(self, "cam", self.cam_var.get()))
        ttk.Button(self.bar, text="zoom +", width=7, command=lambda: self.zoom(1 / 1.4)).pack(side="left")
        ttk.Button(self.bar, text="zoom -", width=7, command=lambda: self.zoom(1.4)).pack(side="left", padx=(2, 8))
        ttk.Button(self.bar, text="reset view", command=self.reset_view).pack(side="left")
        ttk.Label(self.bar, text="   drag = rotate, mouse wheel = zoom", foreground=MUTED).pack(side="left")

    def reset_view(self):
        self.ax3.view_init(elev=28, azim=-120)
        self.ozoom = 1.0
        self.half = 45.0 if self.E.vehicle == "usv" else 50.0

    def zoom(self, f):
        if getattr(self, "cam", "follow") == "overview":     # overview of the 5 x 5 km area: its own zoom
            self.ozoom = float(np.clip(getattr(self, "ozoom", 1.0) * f, 0.05, 3.0))
        else:
            self.half = float(np.clip(self.half * f, 10, 600))

    def _press(self, e):
        if e.inaxes is self.ax3 and e.button == 1:
            self.drag = (e.x, e.y, self.ax3.elev, self.ax3.azim)

    def _move(self, e):
        if self.drag is not None and e.x is not None:
            x0, y0, el, az = self.drag
            self.ax3.view_init(elev=float(np.clip(el - (e.y - y0) * 0.3, 2, 89)), azim=az - (e.x - x0) * 0.4)

    def _scroll(self, e):
        if e.inaxes is self.ax3:
            self.zoom(1 / 1.15 if e.button == "up" else 1.15)

    @staticmethod
    def clip(P, box):
        cx, cy, h, z0, z1 = box
        P = np.array(P, dtype=float).reshape(-1, 3)
        m = (np.abs(P[:, 0] - cx) > h) | (np.abs(P[:, 1] - cy) > h) | (P[:, 2] < z0 - 1) | (P[:, 2] > z1)
        P[m] = np.nan
        return P

    @staticmethod
    def setl(line, P):
        P = np.asarray(P, float).reshape(-1, 3)
        line.set_data_3d(P[:, 0], P[:, 1], P[:, 2])

    def view_box(self, points):
        """points: ENU points that must be visible (vehicle, ghost)."""
        P = np.array(points, float).reshape(-1, 3)
        if self.cam == "overview":
            Q = self.E.planned_path_enu()                  # the whole search path (5 x 5 km area)
            cx, cy = (Q[:, 0].min() + Q[:, 0].max()) / 2, (Q[:, 1].min() + Q[:, 1].max()) / 2
            h = max(np.ptp(Q[:, 0]), np.ptp(Q[:, 1])) / 2 + 60
            far = np.max(np.abs(P[:, :2] - [cx, cy]))
            h = max(h, far + 30) * getattr(self, "ozoom", 1.0)
        else:
            cx, cy = P[:, 0].mean(), P[:, 1].mean()
            d = np.max(np.hypot(P[:, 0] - cx, P[:, 1] - cy)) if len(P) > 1 else 0.0
            h = max(self.half, 1.2 * d + 15)
        if self.E.vehicle == "usv":
            return cx, cy, h, 0.0, 0.5 * h
        return cx, cy, h, 0.0, max(0.5 * h, P[:, 2].max() + 0.3 * h)

    def draw_scene(self, box):
        ax = self.ax3
        cx, cy, h, z0, z1 = box
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h); ax.set_zlim(z0, z1)
        zb = min(z1 - z0, 0.9 * h)
        try:
            ax.set_box_aspect((2 * h, 2 * h, zb), zoom=1.3)
        except TypeError:
            ax.set_box_aspect((2 * h, 2 * h, zb))
        self.sea.set_verts([[(cx - h, cy - h, 0), (cx + h, cy - h, 0), (cx + h, cy + h, 0), (cx - h, cy + h, 0)]])
        step = 50 if h < 400 else (100 if h < 1200 else 500)
        segs = []
        for gx in np.arange(np.ceil((cx - h) / step) * step, cx + h, step):
            segs += [(gx, cy - h, 0), (gx, cy + h, 0), (np.nan,) * 3]
        for gy in np.arange(np.ceil((cy - h) / step) * step, cy + h, step):
            segs += [(cx - h, gy, 0), (cx + h, gy, 0), (np.nan,) * 3]
        self.setl(self.grid_line, np.array(segs) if segs else nan3())
        nx, ny = cx - 0.85 * h, cy - 0.85 * h
        self.setl(self.north_line, [[nx, ny, 0.5], [nx, ny + 0.25 * h, 0.5]])
        self.north_text.set_position((nx, ny + 0.3 * h))
        self.north_text.set_3d_properties(0.5, None)
        self.setl(self.path_line, self.clip(self.path_pts, box))

    def prepare_vehicle(self, scale_boat=7.0, scale_drone=9.0):
        E = self.E
        if E.vehicle == "usv":
            faces, cols = boat_shape()
            self.v_faces, self.v_cols, self.v_lines, self.v_scale = faces, cols, [], scale_boat
        else:
            faces, cols, rotors, arms = drone_shapes(E.W.quad.p.arm)
            self.v_faces, self.v_cols, self.v_lines, self.v_scale = faces[:12], cols[:12], arms + rotors, scale_drone
        self.path_pts = densify(E.planned_path_enu())

    def pose(self, ned, R):
        pos = np.array(ned, float)
        if self.E.vehicle == "usv":
            pos[2] = -0.4
        return ([to_world(f, pos, R, self.v_scale) for f in self.v_faces],
                [to_world(l, pos, R, self.v_scale) for l in self.v_lines])

    def true_R(self):
        x = self.E.W.x
        return quat_to_rot(x[6:10]) if self.E.vehicle == "quad" else rot_z(x[2])

    def est_R(self):
        kf = self.E.kf(getattr(self, "which", "normal"))
        if not kf.ready:
            return self.true_R()
        return quat_to_rot(kf.q) if self.E.vehicle == "quad" else rot_z(kf.x[IPSI])


# ====================================================================== tab 1: dynamics
DYN_CHARTS = {
    "usv": [("Speed [m/s]", [("sog", "over ground"), ("stw", "through water")], None,
             "gap between the lines = effect of the current"),
            ("Crab angle [deg]", [("crab", "course - heading")], None, "the bow points one way, the boat moves another"),
            ("Propeller thrust [N]", [("Tp", "port"), ("Ts", "starboard")], "Tmax", "difference turns the boat; dashed = max")],
    "quad": [("Speed [m/s]", [("sog", "over ground"), ("air", "airspeed")], None, "gap between the lines = effect of the wind"),
             ("Body angles [deg]", [("roll", "roll"), ("pitch", "pitch")], None, "the drone must tilt to move or to hold in wind"),
             ("Rotor thrust [N]", [("T0", "1"), ("T1", "2"), ("T2", "3"), ("T3", "4")], "Tmax",
              "Ko: thrust = alpha r^2; dashed = max (mean of the 4)")],
}



class FlowCompass:
    """Small compass in a corner of a 2-D or 3-D view: the TRUE current (boat) or wind (drone) at the vehicle (black)
    and the estimates of the purple (wide) and the coop filter (the only filters that estimate it). Arrows point where the
    water / air goes TO; north is up; the longest arrow has the full radius, the numbers give the speeds."""

    def __init__(self, view, rect, who=None):
        self.view, self.who = view, who
        ax = self.ax = view.fig.add_axes(rect)
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-2.3, 1.85); ax.set_aspect("equal"); ax.axis("off")
        from matplotlib.patches import Circle, FancyBboxPatch
        ax.add_patch(FancyBboxPatch((-1.28, -2.27), 2.56, 4.1, boxstyle="round,pad=0.02", facecolor="white",
                                    edgecolor=LINE, lw=0.8, alpha=0.92))
        ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=MUTED, lw=0.8))
        for a in range(0, 360, 90):
            r = np.radians(a)
            ax.plot([0.88 * np.sin(r), np.sin(r)], [0.88 * np.cos(r), np.cos(r)], color=MUTED, lw=0.8)
        ax.text(0, 1.06, "N", ha="center", va="bottom", fontsize=7, color=INK, weight="bold")
        self.title = ax.text(0, 1.8, "", ha="center", va="top", fontsize=6.6, color=INK, weight="bold")
        self.q = {k: ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color=c, width=wd,
                               headwidth=3.2, headlength=3.8, zorder=z)
                  for k, c, wd, z in (("true", INK, 0.028, 6), ("current", PURPLE, 0.075, 4),
                                      ("coop", COOP_COL, 0.05, 5))}
        self.txt = ax.text(0, -1.1, "", ha="center", va="top", fontsize=5.9, family="monospace", color=INK)

    def _engine(self):
        if self.who is None:
            return self.view.E
        P = self.view.app.get_pair()
        return None if P is None else P.E[self.who]

    def update(self):
        E = self._engine()
        if E is None:
            for q in self.q.values():
                q.set_UVC([0], [0])
            self.title.set_text(""); self.txt.set_text("")
            return
        boat = E.vehicle == "usv"
        vec = {"true": np.asarray(E.env_vector(), float)[:2]}
        for w in ("current", "coop"):
            if E.has(w) and E.kf(w).ready:
                ms = E.kf(w).model_state()
                if "fN" in ms:
                    vec[w] = np.array([ms["fN"], ms["fE"]], float)
        m = max(max(np.hypot(*v) for v in vec.values()), 1e-6)
        lines = []
        for k, q in self.q.items():
            if k in vec:
                n, e = vec[k] / m * 0.95
                q.set_UVC([e], [n])
                sp, d = np.hypot(*vec[k]), np.degrees(np.arctan2(vec[k][1], vec[k][0])) % 360
                lines.append(f"{dict(true='true', current='purp', coop='coop')[k]:4s}{sp:5.2f} {d:3.0f}\u00b0")
            else:
                q.set_UVC([0], [0])
        self.title.set_text((("BOAT current" if boat else "DRONE wind") if self.who else
                             ("current" if boat else "wind")) + " [m/s]")
        self.txt.set_text("\n".join(lines))

class DynamicsView(Scene3DMixin, BlitView):
    title = " 1 Dynamics 3D "

    def build(self):
        self.scene_toolbar()
        f = self.fig
        self.build_scene([0.0, 0.31, 1.0, 0.69])
        ax = self.ax3
        self.trail, = ax.plot([], [], [], color=ORANGE, lw=1.6)
        self.body = Poly3DCollection([np.zeros((3, 3))], edgecolors="#333333", linewidths=0.3)
        ax.add_collection3d(self.body)
        self.lines = [ax.plot([], [], [], color=DARK, lw=2.0)[0] for _ in range(6)]
        self.a_env, = ax.plot([], [], [], color=CUR_P, lw=2.2, marker="o", markevery=[1], ms=4)
        self.a_vel, = ax.plot([], [], [], color=AQUA, lw=2.2, marker="o", markevery=[1], ms=4)
        rng = np.random.default_rng(1)
        self.pc = rng.uniform(-1, 1, (260, 2))
        self.pw = rng.uniform(-1, 1, (160, 3))
        self.sc_cur = ax.scatter([], [], [], s=5, c=CUR_P, depthshade=False)
        self.sc_wind = ax.scatter([], [], [], s=4, c=WIND_P, depthshade=False, alpha=0.6)
        self.hud = f.text(0.01, 0.985, "", family="monospace", fontsize=8.8, va="top", color=INK,
                          bbox=dict(facecolor="white", edgecolor=LINE, boxstyle="round,pad=0.5"))
        self.eq = f.text(0.5, 0.985, "", ha="center", va="top", fontsize=11, color=INK)
        self.fail = f.text(0.5, 0.65, "", ha="center", fontsize=12, weight="bold", color=RED,
                           bbox=dict(facecolor="white", edgecolor=RED, boxstyle="round,pad=0.6"))
        L = lambda **k: Line2D([], [], **k)
        handles = [(Patch(facecolor="#d9a77c", edgecolor="#333333"), "TRUE vehicle (this tab ignores the filter)"),
                   (L(color=ORANGE, lw=1.8), "path it really flew"),
                   (L(color=AQUA, lw=2.2, marker="o", ms=4), "velocity over ground (arrow)"),
                   (L(color=CUR_P, lw=2.2, marker="o", ms=4), "current (boat) or wind (drone) at the vehicle"),
                   (L(color=CUR_P, marker="o", ls="none", ms=3), "dots carried by the current / wind"),
                   (L(color=MUTED, lw=1.2, ls=(0, (4, 3))), "planned search path")]
        f.legend([h for h, _ in handles], [t for _, t in handles], loc="upper right", bbox_to_anchor=(0.995, 0.93),
                 fontsize=7.6, framealpha=0.92, title="what you see", title_fontsize=8)
        f.text(0.01, 0.315, "Vehicles are drawn larger than real; grid = 50 m (wide views 100 / 500 m).  Arrow length per 1 m/s: boat current 25 m, "
                            "boat velocity 10 m, drone 2.5 m.  Drag = rotate, wheel = zoom.", fontsize=8, color=MUTED)
        self.cax = [f.add_axes([0.05 + i * 0.333, 0.065, 0.26, 0.19]) for i in range(3)]
        self.region("3d", [self.ax3, self.hud, self.eq, self.fail], (0, 0.33, 1, 1), 1)
        self.add_compass("3d", [0.005, 0.34, 0.075, 0.19])
        for i in range(3):
            self.region(f"c{i}", [self.cax[i]], (i * 0.333, 0, (i + 1) * 0.333, 0.30), 6, 2 * i)
        self.on_engine_rebuilt()

    def on_engine_rebuilt(self):
        self.prepare_vehicle()
        self.body.set_facecolors(self.v_cols)
        self.clines = []
        for ax, (title, series, ref, note) in zip(self.cax, DYN_CHARTS[self.E.vehicle]):
            ax.cla()
            ax.set_title(title, loc="left", fontsize=9.5, weight="bold", color=INK)
            ax.set_xlabel("time [s]   (" + note + ")", fontsize=7.8, color=MUTED)
            lines = [ax.plot([], [], color=SERIES[j], lw=1.6, label=lbl)[0] for j, (_, lbl) in enumerate(series)]
            refl = ax.axhline(0, ls="--", lw=1, color=MUTED) if ref else None
            self.clines.append((ax, series, lines, refl, ref))
        self.eq.set_text(r"$M\dot\nu + C(\nu)\nu + D(\nu_r)\nu_r = \tau,\ \ \nu_r = \nu - \nu_c$"
                         if self.E.vehicle == "usv" else
                         r"$m\dot v = mg\,e_3 + R(q)(F_T + F_D),\ \ J\dot\omega = \tau - \omega\times J\omega$")
        self.need_full = True

    def hud_text(self):
        E, x = self.E, self.E.W.x
        if E.vehicle == "usv":
            vg = rot2d(x[2]) @ x[3:5]
            rows = [("speed over ground", f"{np.hypot(*vg):6.2f} m/s"), ("heading (bow)", f"{(x[2] / DEG) % 360:6.0f} deg"),
                    ("course (motion)", f"{(np.arctan2(vg[1], vg[0]) / DEG) % 360:6.0f} deg"),
                    ("yaw rate r", f"{x[5] / DEG:6.1f} deg/s")]
        else:
            Wv = E.env_vector()
            rows = [("altitude", f"{-x[2]:6.1f} m"), ("speed over ground", f"{np.hypot(x[3], x[4]):6.2f} m/s"),
                    ("wind at this height", f"{np.hypot(*Wv):6.1f} m/s"),
                    ("thrust / weight", f"{E.motor_thrust()[1].sum() / (self.app.cfg['quad']['m'] * G):6.2f}")]
        rows.append(("pilot steers with", "FILTER" if E.W.pilot_mode == "estimate" else "TRUTH"))
        rows.append(("sim time", f"{E.W.t:6.1f} s"))
        return "\n".join(f"{k:<20s}{v}" for k, v in rows)

    def update(self, name):
        if name == "3d":
            self.draw_3d()
        else:
            self.draw_chart(int(name[1]))

    def draw_3d(self):
        E, ax = self.E, self.ax3
        tp = np.array(E.true_enu())
        box = self.view_box([tp])
        self.draw_scene(box)
        cx, cy, h, z0, z1 = box
        P = np.array(E.trail_true[-1500:] + [tuple(tp)])
        self.setl(self.trail, self.clip(P, box))
        faces, lines = self.pose(E.true_ned(), self.true_R())
        self.body.set_verts(faces)
        for i, ln in enumerate(self.lines):
            self.setl(ln, lines[i] if i < len(lines) else nan3())
        env, vel = E.env_vector(), E.ground_velocity()
        if E.vehicle == "usv":
            b1, b2, s1, s2 = (tp[0], tp[1], 1.0), (tp[0], tp[1], 4.0), 25, 10
        else:
            b1, b2, s1, s2 = (tp[0], tp[1], tp[2] + 3), (tp[0], tp[1], tp[2] - 2), 2.5, 2.5
        for line, b, v, s in ((self.a_env, b1, env, s1), (self.a_vel, b2, vel, s2)):
            self.setl(line, self.clip([b, [b[0] + v[1] * s, b[1] + v[0] * s, b[2]]], box))
        # particles that move with the current / wind
        dt = getattr(self.app, "last_sim_dt", 0.0)
        W = E.W
        if E.vehicle == "usv":
            if dt > 0 and W.current_on:
                Ex, Nx = cx + self.pc[:, 0] * h, cy + self.pc[:, 1] * h
                vn, ve = current_many(W.current_field, Nx, Ex, W.t)
                self.pc += np.column_stack([ve, vn]) * dt / h
            self.pc = (self.pc + 1) % 2 - 1
            self.sc_cur._offsets3d = (cx + self.pc[:, 0] * h, cy + self.pc[:, 1] * h, np.full(len(self.pc), 0.2))
            self.sc_wind._offsets3d = ([], [], [])
        else:
            if dt > 0 and W.current_on:
                Ex, Nx = cx + self.pw[:, 0] * h, cy + self.pw[:, 1] * h
                U = z0 + (self.pw[:, 2] + 1) / 2 * (z1 - z0)
                vn, ve = wind_many(W.current_field, U, W.t)
                self.pw[:, :2] += np.column_stack([ve, vn]) * dt / h
            self.pw[:, :2] = (self.pw[:, :2] + 1) % 2 - 1
            zw = z0 + (self.pw[:, 2] + 1) / 2 * (z1 - z0)
            self.sc_wind._offsets3d = (cx + self.pw[:, 0] * h, cy + self.pw[:, 1] * h, np.maximum(zw, 8.0))
            self.sc_cur._offsets3d = ([], [], [])
        self.hud.set_text(self.hud_text())
        self.fail.set_visible(E.fail is not None)
        self.fail.set_text(E.fail or "")

    def draw_chart(self, i):
        E = self.E
        d = E.dyn
        if len(d["t"]) < 2:
            return
        ax, series, lines, refl, ref = self.clines[i]
        t = np.array(d["t"])
        t_end = max(t[-1], 90.0)
        m = t >= t_end - 90
        ys = []
        for (k, lbl), ln in zip(series, lines):
            y = np.array(d[k])[m]
            ln.set_data(t[m], y)
            ln.set_label(f"{lbl}: {y[-1]:.2f}")
            ys.append(y)
        if refl is not None:
            rv = self.app.cfg["usv"][ref] if E.vehicle == "usv" else float(np.mean(E.motor_thrust()[1]))
            refl.set_ydata([rv, rv])
            ys.append([rv])
        ylim_auto(ax, ys, lo0=0.0 if "Speed" in ax.get_title() or "thrust" in ax.get_title() else None)
        ax.set_xlim(t_end - 90, t_end)
        ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=len(series))


# ====================================================================== tab 2: sensors
SENSOR_KEYS = ["gyro", "accel", "gnss_pos", "gnss_vel", "mag", "baro"]
SENSOR_LABEL = {"gyro": "Gyroscope", "accel": "Accelerometer", "gnss_pos": "GNSS position", "gnss_vel": "GNSS velocity",
                "mag": "Magnetometer (compass)", "baro": "Barometer"}
CHANNELS = {"gyro": ["x (roll rate)", "y (pitch rate)", "z (yaw rate)"], "accel": ["x (forward)", "y (right)", "z (down)"],
            "gnss_pos": ["North", "East", "Down"], "gnss_vel": ["North", "East", "Down"], "mag": ["heading"],
            "baro": ["altitude"]}
UNITS = {"gyro": ("deg/s", 1 / DEG), "accel": ("m/s2", 1.0), "gnss_pos": ("m", 1.0), "gnss_vel": ("m/s", 1.0),
         "mag": ("deg", 1 / DEG), "baro": ("m", 1.0)}
WINDOW_S = {"gyro": 20, "accel": 20, "gnss_pos": 60, "gnss_vel": 60, "mag": 40, "baro": 60}
SENSOR_EQ = {"gyro": r"$\tilde{\omega}=\omega+b_g+n_g$",
             "accel": r"$\tilde{f}=R^{\top}(\dot{v}-g\,e_3)+b_a+n_a$",
             "gnss_pos": r"$\tilde{p}=p+b_p+n_p$", "gnss_vel": r"$\tilde{v}=v+n_v$",
             "mag": r"$\tilde{\psi}=\psi+b_\psi+n_\psi$", "baro": r"$\tilde{h}=-z_n+b_h+n_h$"}


class SensorView(BlitView):
    title = " 2 Sensors "

    def build(self):
        ttk.Label(self.bar, text="Sensor:").pack(side="left")
        self.key_var = tk.StringVar(value=SENSOR_LABEL["gyro"])
        self.cb_key = ttk.Combobox(self.bar, textvariable=self.key_var, width=22, state="readonly")
        self.cb_key.pack(side="left", padx=(2, 10))
        self.cb_key.bind("<<ComboboxSelected>>", lambda e: self.select())
        ttk.Label(self.bar, text="Channel:").pack(side="left")
        self.ch_var = tk.StringVar()
        self.cb_ch = ttk.Combobox(self.bar, textvariable=self.ch_var, width=16, state="readonly")
        self.cb_ch.pack(side="left", padx=(2, 10))
        self.cb_ch.bind("<<ComboboxSelected>>", lambda e: self.select(keep_key=True))
        ttk.Label(self.bar, text="   Sensor parameters: left panel > Parameters > Sensors.", foreground=MUTED).pack(side="left")
        f = self.fig
        self.ax_map = f.add_axes([0.06, 0.56, 0.27, 0.38])
        self.ax_err = f.add_axes([0.06, 0.07, 0.38, 0.33])
        self.ax_hist = f.add_axes([0.52, 0.07, 0.18, 0.33])
        self.ax_allan = f.add_axes([0.78, 0.07, 0.2, 0.33])
        self.hud = f.text(0.06, 0.475, "", family="monospace", fontsize=8.6, color=INK, va="center")
        self.series = []
        self.key, self.ch = "gyro", 2
        self.allan, self.allan_t = None, -1e9
        self.region("map", [self.ax_map], (0, 0.5, 0.37, 1), 2, 0)
        self.add_compass("map", [0.27, 0.565, 0.06, 0.15])
        self.region("series", [], (0.37, 0.5, 1, 1), 2, 1)
        self.region("hud", [self.hud], (0, 0.455, 1, 0.5), 1)
        self.region("err", [self.ax_err], (0, 0, 0.47, 0.455), 3, 0)
        self.region("hist", [self.ax_hist], (0.47, 0, 0.73, 0.455), 6, 2)
        self.region("allan", [self.ax_allan], (0.73, 0, 1, 0.455), 12, 5)
        self.on_engine_rebuilt()

    def on_engine_rebuilt(self):
        keys = [k for k in SENSOR_KEYS if k in self.E.W.suite]
        self.cb_key["values"] = [SENSOR_LABEL[k] for k in keys]
        if self.key not in keys:
            self.key = "gyro"
        self.key_var.set(SENSOR_LABEL[self.key])
        self.select(keep_key=False)

    def select(self, keep_key=False):
        key = {v: k for k, v in SENSOR_LABEL.items()}[self.key_var.get()]
        if keep_key:
            self.ch = CHANNELS[key].index(self.ch_var.get()) if self.ch_var.get() in CHANNELS[key] else 0
        elif key != self.key or self.ch >= len(CHANNELS[key]):
            self.ch = 2 if key in ("gyro", "accel") else 0
        self.key = key
        self.cb_ch["values"] = CHANNELS[key]
        self.ch_var.set(CHANNELS[key][self.ch])
        for ax in self.series:
            ax.remove()
        n = len(CHANNELS[key])
        hgt = (0.36 - 0.035 * (n - 1)) / n
        self.series = []
        for i in range(n):
            ax = self.fig.add_axes([0.43, 0.56 + (n - 1 - i) * (hgt + 0.035), 0.55, hgt])
            ax.set_animated(True)
            self.series.append(ax)
        self.regions = [r if r[0] != "series" else ("series", self.series, r[2], r[3], r[4]) for r in self.regions]
        self.allan, self.allan_t = None, -1e9
        self._setup()
        self.need_full = True

    def _setup(self):
        unit, fac = UNITS[self.key]
        names = CHANNELS[self.key]
        ax = self.ax_map; ax.cla()
        self.m_trail, = ax.plot([], [], color=INK, lw=1.4)
        self.m_fix = ax.scatter([], [], s=9, color=ORANGE, alpha=0.75, zorder=3)
        self.m_circle = Circle((0, 0), 1, fill=False, ls="--", color=ORANGE, lw=1)
        ax.add_patch(self.m_circle)
        self.m_pos, = ax.plot([], [], "o", ms=7, color=BLUE, mec=INK, zorder=4)
        self.m_head, = ax.plot([], [], color=BLUE, lw=2.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        self.m_title = ax.set_title("", loc="left", fontsize=9.5, weight="bold")
        self.s_lines = []
        for i, ax in enumerate(self.series):
            ax.cla()
            lm, = ax.plot([], [], color=ORANGE, lw=0.8, alpha=0.9)
            lt, = ax.plot([], [], color=INK, lw=1.6)
            self.s_lines.append((lm, lt))
            ax.set_ylabel(f"{names[i].split(' ')[0]} [{unit}]", fontsize=8)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if i == 0:
                self.s_title = ax.set_title("", loc="left", fontsize=9.5, weight="bold", color=INK)
            if i < len(self.series) - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("time [s]   (black = true, orange = measured)")
            if i == self.ch and len(self.series) > 1:
                for sp in ax.spines.values():
                    sp.set_color(ORANGE)
        ax = self.ax_err; ax.cla()
        self.e_band = Polygon(np.zeros((3, 2)), closed=True, color=BLUE, alpha=0.18, lw=0)
        ax.add_patch(self.e_band)
        self.e_err, = ax.plot([], [], color=ORANGE, lw=0.7, label="error = measured - true")
        self.e_bias, = ax.plot([], [], color=BLUE, lw=2, ls="--", label="true bias")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
        ax.set_title(f"Error on channel '{names[self.ch].split(' ')[0]}' (last 60 s)  " + SENSOR_EQ[self.key],
                     loc="left", fontsize=9.5, weight="bold", color=INK)
        ax.set_ylabel(f"[{unit}]"); ax.set_xlabel("time [s]   (band = bias +- 1 sigma of the white noise)")
        ax = self.ax_hist; ax.cla()
        self.h_bars, = ax.plot([], [], drawstyle="steps-mid", color=ORANGE, lw=1.5)
        self.h_gauss, = ax.plot([], [], color=BLUE, lw=2)
        self.h_text = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=7.5, family="monospace",
                              bbox=dict(facecolor="white", edgecolor=LINE, alpha=0.9))
        ax.set_title("White noise (error - bias)", loc="left", fontsize=9.5, weight="bold", color=INK)
        ax.set_xlabel(f"[{unit}]   blue = Gaussian with set sigma"); ax.set_yticks([])
        ax = self.ax_allan; ax.cla()
        ax.set_xscale("log"); ax.set_yscale("log")
        self.a_line, = ax.plot([], [], color=ORANGE, lw=2, marker="o", ms=3)
        self.a_ref, = ax.plot([], [], ls=":", color=MUTED, lw=1)
        ax.set_title(f"Allan deviation [{unit}]", loc="left", fontsize=9.5, weight="bold", color=INK)
        ax.set_xlabel("averaging time tau [s]   (dotted = slope -1/2, white noise)")
        ax.grid(True, which="both", alpha=0.4)

    def sensor(self):
        return self.E.W.suite[self.key]

    def update(self, name):
        if self.key not in self.E.W.suite:
            return
        getattr(self, "draw_" + name)()

    def draw_map(self):
        E = self.E
        x = E.W.x
        cx, cy = x[1], x[0]
        h = 40.0 if E.vehicle == "usv" else 90.0
        tr = np.array(E.trail_true[-800:]) if E.trail_true else np.zeros((0, 3))
        self.m_trail.set_data(tr[:, 0], tr[:, 1])
        gs = E.W.suite["gnss_pos"]
        t, tru, me, bi = gs.hist.ordered()
        keep = t > E.W.t - 60
        self.m_fix.set_offsets(np.column_stack([me[keep, 1], me[keep, 0]]) if keep.any() else np.zeros((0, 2)))
        sig = np.hypot(gs.sigma_sample()[0], gs.bias.sigma)
        self.m_circle.center = (cx, cy); self.m_circle.set_radius(max(2 * sig, 1e-3))
        yaw = x[2] if E.vehicle == "usv" else float(np.arctan2(2 * (x[6] * x[9] + x[7] * x[8]), 1 - 2 * (x[8] ** 2 + x[9] ** 2)))
        L = 0.12 * h
        self.m_head.set_data([cx, cx + L * np.sin(yaw)], [cy, cy + L * np.cos(yaw)])
        self.m_pos.set_data([cx], [cy])
        self.ax_map.set_xlim(cx - h, cx + h); self.ax_map.set_ylim(cy - h, cy + h)
        self.m_title.set_text("Top view: true path, GNSS fixes (60 s), 2-sigma circle" + ("  GNSS OFF" if not E.W.gnss_on else ""))
        self.m_title.set_color(RED if not E.W.gnss_on else INK)

    def draw_series(self):
        s = self.sensor()
        t, tr, me, bi = s.hist.ordered()
        unit, fac = UNITS[self.key]
        win = WINDOW_S[self.key]
        T = self.E.W.t
        m = t > T - win
        idx = np.flatnonzero(m)[::max(1, int(m.sum() / 1200))]
        low = s.rate <= 10
        self.s_title.set_text(f"{SENSOR_LABEL[self.key]}: true vs measured  ({s.rate:g} Hz, last {win} s)")
        for i, (ax, (lm, lt)) in enumerate(zip(self.series, self.s_lines)):
            lm.set_linewidth(0 if low else 0.8); lm.set_marker("." if low else "None")
            if len(idx) > 1 and i < me.shape[1]:
                ym, yt = me[idx, i] * fac, tr[idx, i] * fac
                lm.set_data(t[idx], ym); lt.set_data(t[idx], yt)
                ylim_auto(ax, [ym, yt], floor=1e-4)
            ax.set_xlim(max(0, T - win), max(win, T))

    def draw_hud(self):
        s = self.sensor()
        unit, fac = UNITS[self.key]
        c = min(self.ch, s.n - 1)
        sig = s.sigma_sample()[c] * fac
        b = s.bias.value(s.axis_scale)[c] * fac if s.bias.kind != "none" else 0.0
        extra = ""
        if self.key == "gyro":
            extra = f"   ->  60 s of pure integration = {abs(b) * 60:.1f} deg heading error"
        elif self.key == "accel":
            extra = f"   ->  60 s of double integration = 0.5 b t^2 = {abs(b) * 0.5 * 3600:.0f} m"
        flags = ("   GNSS OFF" if not self.E.W.gnss_on else "") + ("   IDEAL SENSORS" if self.E.ideal else "")
        self.hud.set_text(f"t = {self.E.W.t:6.1f} s   {s.name}: noise per sample {sig:.4g} {unit},  "
                          f"bias now {b:+.4g} {unit}{extra}{flags}")

    def draw_err(self):
        s = self.sensor()
        t, tr, me, bi = s.hist.ordered()
        unit, fac = UNITS[self.key]
        T = self.E.W.t
        m = t > T - 60
        idx = np.flatnonzero(m)[::max(1, int(m.sum() / 1500))]
        c = min(self.ch, s.n - 1)
        if len(idx) > 1:
            err = s.error(me[idx, c], tr[idx, c]) * fac
            b = bi[idx, c] * fac
            sig = s.sigma_sample()[c] * fac
            tt = t[idx]
            self.e_band.set_xy(np.column_stack([np.r_[tt, tt[::-1]], np.r_[b - sig, (b + sig)[::-1]]]))
            self.e_err.set_data(tt, err); self.e_bias.set_data(tt, b)
            ylim_auto(self.ax_err, [err, b - sig, b + sig, [0.0]], floor=1e-4)
        self.ax_err.set_xlim(max(0, T - 60), max(60, T))

    def draw_hist(self):
        s = self.sensor()
        t, tr, me, bi = s.hist.ordered()
        fac = UNITS[self.key][1]
        c = min(self.ch, s.n - 1)
        m = t > self.E.W.t - 120
        if m.sum() > 20:
            noise = (s.error(me[m, c], tr[m, c]) - bi[m, c]) * fac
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
            self.h_text.set_text(f"mean {noise.mean():+.3g}\nstd   {noise.std():.3g}\nset   {sig:.3g}\nn = {len(noise)}")

    def draw_allan(self):
        s = self.sensor()
        if self.E.W.t - self.allan_t > 3.0:
            self.allan_t = self.E.W.t
            t, tr, me, bi = s.hist.ordered()
            c = min(self.ch, s.n - 1)
            self.allan = allan_deviation(s.error(me[:, c], tr[:, c]) * UNITS[self.key][1], 1.0 / s.rate) if len(t) > 60 else None
        if self.allan is not None and len(self.allan[0]) > 2 and np.all(self.allan[1] > 0):
            tau, ad = self.allan
            self.a_line.set_data(tau, ad)
            tt = np.array([tau[0], tau[-1]])
            ref = ad[0] * (tt / tau[0]) ** -0.5
            self.a_ref.set_data(tt, ref)
            self.ax_allan.set_xlim(tau[0] * 0.8, tau[-1] * 1.5)
            self.ax_allan.set_ylim(min(ad.min(), ref.min()) / 1.6, max(ad.max(), ref.max()) * 1.6)
        else:
            self.a_line.set_data([], []); self.a_ref.set_data([], [])


# ====================================================================== tab 3: filter, top view
STATE_VIEWS = [
    ("Velocity error [m/s]", "verr"),
    ("Heading (yaw) error [deg]", "psi", "epsi", "spsi", 1 / DEG),
    ("Altitude error [m] (drone)", "alt", "ealt", "salt", 1.0),
    ("Gyro bias z [deg/s]", "bg", "ebg", "sbg", 1 / DEG),
    ("Accel bias x [m/s2]", "bax", "ebax", "sbax", 1.0),
    ("Accel bias y [m/s2]", "bay", "ebay", "sbay", 1.0),
    ("GNSS slow error North [m]", "cN", "ecN", "scN", 1.0),
    ("Compass slow error [deg]", "cpsi", "ecpsi", "scpsi", 1 / DEG),
]
ERR_VIEWS = ("psi", "alt")          # shown as an error (estimate - true) with a +-2 sigma band
MODEL_VIEWS = [("Model: speed, virtual vs true [m/s]", "mspeed"),
               ("Model trust: model-error sigma [m/s]", "trust")]
FLOW_VIEWS = [("Current / wind: estimate vs true [m/s]", "flow")]


class FilterView(BlitView):
    """Top view of ONE filter: the normal filter (tab 3) or, as ModelFilterView, the model-based filter (tab 5)."""
    title = " 3 Filter (top) "
    WINDOW = 120.0
    which, C, CW, NAME = "normal", GHOST, "blue", "NORMAL filter"

    def views(self):
        return STATE_VIEWS + (MODEL_VIEWS if self.which != "normal" else []) + \
            (FLOW_VIEWS if self.which == "current" else [])

    def build(self):
        ttk.Label(self.bar, text="Third chart:").pack(side="left")
        self.sv_var = tk.StringVar(value=STATE_VIEWS[3][0])
        cb = ttk.Combobox(self.bar, textvariable=self.sv_var, values=[s[0] for s in self.views()], width=32, state="readonly")
        cb.pack(side="left", padx=(2, 12))
        cb.bind("<<ComboboxSelected>>", lambda e: self._state_changed())
        ttk.Label(self.bar, text="Map:").pack(side="left")
        self.map_var = tk.StringVar(value="follow")
        cb2 = ttk.Combobox(self.bar, textvariable=self.map_var, values=["follow", "whole area"], width=11, state="readonly")
        cb2.pack(side="left", padx=(2, 4))
        ttk.Button(self.bar, text="zoom +", width=7, command=lambda: self._zoom(1 / 1.4)).pack(side="left")
        ttk.Button(self.bar, text="zoom -", width=7, command=lambda: self._zoom(1.4)).pack(side="left", padx=(2, 8))
        self.half = 40.0
        f = self.fig
        self.ax_map = f.add_axes([0.06, 0.07, 0.40, 0.86])
        self.cax = [f.add_axes([0.56, 0.79 - i * 0.235, 0.42, 0.165]) for i in range(4)]
        self.region("map", [self.ax_map], (0, 0, 0.5, 1), 1)
        self.add_compass("map", [0.385, 0.08, 0.07, 0.18])
        for i in range(4):
            self.region(f"c{i}", [self.cax[i]], (0.5, 0.745 - i * 0.235, 1, 0.98 - i * 0.235) if i < 3 else (0.5, 0.0, 1, 0.275), 4, i)
        self.on_engine_rebuilt()

    def _zoom(self, f):
        self.half = float(np.clip(self.half * f, 5, 1000))

    def _state_changed(self):
        self._setup_chart(2)
        self.need_full = True

    def on_engine_rebuilt(self):
        self.half = 40.0 if self.E.vehicle == "usv" else 80.0
        ax = self.ax_map; ax.cla()
        P = self.E.planned_path_enu()
        ax.plot(P[:, 0], P[:, 1], ls=(0, (5, 3)), color=MUTED, lw=1.2, zorder=1)
        self.m_true, = ax.plot([], [], color=INK, lw=1.6, label="true", zorder=3)
        self.m_on, = ax.plot([], [], color=self.C, lw=1.4, label="filter estimate (GNSS on)", zorder=4)
        self.m_off, = ax.plot([], [], color=RED, lw=1.6, label="filter estimate (GNSS OFF)", zorder=4)
        self.m_fix = ax.scatter([], [], s=10, color=ORANGE, alpha=0.8, zorder=5, label="GNSS fix (raw)")
        self.m_ell = Polygon(np.zeros((3, 2)), closed=True, facecolor=self.C, alpha=0.15, edgecolor=self.C, lw=1,
                             label="filter's 2-sigma ellipse", zorder=2)
        ax.add_patch(self.m_ell)
        self.m_err, = ax.plot([], [], color=RED, lw=1.5, ls=(0, (2, 2)), zorder=6)
        self.m_tp, = ax.plot([], [], "o", ms=7, color=INK, zorder=7)
        self.m_ep, = ax.plot([], [], "o", ms=8, mfc="none", mec=self.C, mew=2, zorder=7, label="where THIS filter thinks it is")
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
        self.m_title = ax.set_title("", loc="left", fontsize=10, weight="bold")
        for i in range(4):
            self._setup_chart(i)
        self.need_full = True

    def model_off(self):
        return not self.E.has(self.which)

    def off_text(self):
        return (f"{self.NAME} is OFF.  Left panel, Filter page: tick 'run the "
                f"{dict(model='MODEL-BASED', current='MODEL + CURRENT', coop='COOPERATIVE')[self.which]} filter' "
                f"(EKF only), then Restart.")

    def _note(self, ax, text):
        text = text.replace("blue", self.CW)
        ax.text(0.995, 0.96, text, transform=ax.transAxes, ha="right", va="top", fontsize=7.3, color=MUTED, zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))

    def _setup_chart(self, i):
        ax = self.cax[i]
        ax.cla()
        self.extra = getattr(self, "extra", [[], [], [], []])
        self.extra[i] = []
        if i == 0:
            ax.set_title("Position error |estimate - true| [m]", loc="left", fontsize=9.5, weight="bold")
            self._note(ax, "blue = error,  band = filter's 2DRMS,  orange = raw GNSS error")
            self.l0, = ax.plot([], [], color=self.C, lw=1.5)
            self.l0g, = ax.plot([], [], color=ORANGE, lw=0, marker=".", ms=2.5)
        elif i == 1:
            ax.set_title("Distance from the planned path [m]", loc="left", fontsize=9.5, weight="bold")
            self._note(ax, "black = TRUE vehicle,  blue dashed = what THIS filter believes")
            self.l1t, = ax.plot([], [], color=INK, lw=1.5)
            self.l1e, = ax.plot([], [], color=self.C, lw=1.4, ls="--")
        elif i == 2:
            spec = [s for s in self.views() if s[0] == self.sv_var.get()][0]
            ax.set_title(spec[0], loc="left", fontsize=9.5, weight="bold")
            note = ("green = virtual vehicle (forward speed; drone: North), dashed = TRUE speed through water/air"
                    if spec[1] == "mspeed" else
                    "blue = sigma_b (model may be off by this), dashed = calibration part; grows when the model "
                    "disagrees" if spec[1] == "trust" else
                    "blue = estimate North (+-2 sigma), dashed = TRUE North; dotted = estimate / true East"
                    if spec[1] == "flow"
                    else "blue = error, band = filter's 2DRMS" if spec[1] == "verr" else
                    "blue = estimate - true,  band = filter's +-2 sigma" if spec[1] in ERR_VIEWS else
                    "dashed = TRUE value (filter never sees it), blue = estimate +- 2 sigma")
            self._note(ax, note)
            self.l2t, = ax.plot([], [], color=INK, lw=1.4, ls="--")
            self.l2e, = ax.plot([], [], color=self.C, lw=1.5)
        else:
            ax.set_title("Jerk of the TRUE motion [m/s3]  (smoothness)", loc="left", fontsize=9.5, weight="bold")
            self._note(ax, "peaks = turns and sudden corrections"); ax.set_xlabel("time [s]")
            self.l3, = ax.plot([], [], color=ORANGE, lw=1.0)
            self.l3txt = ax.text(0.01, 0.78, "", transform=ax.transAxes, va="top", fontsize=7.5, family="monospace",
                                  bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))

    def update(self, name):
        if name == "map":
            self.draw_map()
        else:
            self.draw_chart(int(name[1]))

    def draw_map(self):
        E = self.E
        W, kf = E.W, E.kf(self.which)
        if self.model_off():
            self.m_title.set_text(self.off_text())
            self.m_title.set_color(RED)
            return
        tp, ep = np.array(E.true_enu()), np.array(E.est_enu(self.which))
        PT = np.array(E.trail_true + [tuple(tp)])
        PE = np.array(E.trail_est_of(self.which) + [tuple(ep)])
        on = np.array(E.trail_on + [W.gnss_on], bool)
        off = ~on
        ko, kn = off | np.r_[off[1:], False], on | np.r_[on[1:], False]
        A, B = PE.copy(), PE.copy()
        A[~kn] = np.nan; B[~ko] = np.nan
        self.m_true.set_data(PT[:, 0], PT[:, 1])
        self.m_on.set_data(A[:, 0], A[:, 1]); self.m_off.set_data(B[:, 0], B[:, 1])
        fx = [f for f in W.gnss_fixes[-300:] if f[0] > W.t - 30]
        self.m_fix.set_offsets(np.array([[f[2], f[1]] for f in fx]) if fx else np.zeros((0, 2)))
        if kf.ready:
            a, b, ang = kf.pos_ellipse(2.0)
            s = np.linspace(0, 2 * np.pi, 60)
            u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); v = np.array([-u[1], u[0]])
            pts = np.outer(a * np.cos(s), u) + np.outer(b * np.sin(s), v)
            self.m_ell.set_xy(pts + ep[:2])
        self.m_err.set_data([ep[0], tp[0]], [ep[1], tp[1]])
        self.m_tp.set_data([tp[0]], [tp[1]]); self.m_ep.set_data([ep[0]], [ep[1]])
        if self.map_var.get() == "follow":
            cx, cy = (tp[0] + ep[0]) / 2, (tp[1] + ep[1]) / 2
            h = max(self.half, 0.6 * np.hypot(*(tp[:2] - ep[:2])) + 10)
        else:
            P = E.planned_path_enu()
            cx, cy = P[:, 0].mean(), P[:, 1].mean()
            h = max(np.ptp(P[:, 0]), np.ptp(P[:, 1])) / 2 + 40
            h = max(h, np.max(np.abs(PT[:, :2] - [cx, cy])) + 20 if len(PT) else h)
        bb = self.ax_map.bbox                        # same metres per pixel on both axes
        r = bb.width / max(bb.height, 1.0)
        hx, hy = (h * r, h) if r >= 1 else (h, h / r)
        self.ax_map.set_xlim(cx - hx, cx + hx); self.ax_map.set_ylim(cy - hy, cy + hy)
        if W.gnss_on:
            self.m_title.set_text(f"Top view, {self.NAME}: GNSS ON"); self.m_title.set_color(INK)
        else:
            t0 = W.outages[-1][0] if W.outages else W.t
            self.m_title.set_text(f"Top view, {self.NAME}: GNSS OFF for {W.t - t0:.0f} s"); self.m_title.set_color(RED)
        if not kf.ready:
            self.m_title.set_text(f"{self.NAME} has not started: it needs a first GNSS fix"
                                  + (" (GNSS is OFF)" if not W.gnss_on else "")); self.m_title.set_color(RED)

    def draw_chart(self, i):
        E = self.E
        W = E.W
        if self.model_off() or len(E.hist(self.which)) < 3:
            return
        spec = [s for s in self.views() if s[0] == self.sv_var.get()][0]
        fields = ["t", "pN", "pE", "eN", "eE", "sN", "sE", "gnss", "xte", "xte_est", "jerk", "vN", "vE", "evN",
                  "evE", "svN", "svE"]
        if len(spec) > 2:
            fields += list(spec[1:4])
        if spec[1] in ("mspeed", "trust", "flow"):
            fields += ["mu", "mu_true", "sb", "sb_cal", "nis", "fN", "fE", "sfN", "fN_true", "fE_true"]
        h = E.hist(self.which).tail(tuple(dict.fromkeys(fields)), self.WINDOW)
        t = h["t"]
        t_end = max(t[-1], self.WINDOW)
        ax = self.cax[i]
        for a in self.extra[i]:
            a.remove()
        self.extra[i] = []
        hi = None
        if i == 0:
            err = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
            band = 2 * np.hypot(h["sN"], h["sE"])
            self.l0.set_data(t, err)
            fx = [f for f in W.gnss_fixes[-1500:] if f[0] > t_end - self.WINDOW]
            if fx:
                F = np.array(fx)
                self.l0g.set_data(F[:, 0], np.hypot(F[:, 1] - F[:, 3], F[:, 2] - F[:, 4]))
            else:
                self.l0g.set_data([], [])
            self.extra[i].append(ax.fill_between(t, 0, band, color=self.C, alpha=0.15, lw=0))
            top = max(err.max(), 1.0)
            hi = max(3.0, 1.3 * top, min(band.max(), 2.5 * top))
            lo = 0.0
        elif i == 1:
            self.l1t.set_data(t, h["xte"]); self.l1e.set_data(t, h["xte_est"])
            hi, lo = 1.25 * max(h["xte"].max(), h["xte_est"].max(), 1.0), 0.0
        elif i == 2 and spec[1] == "mspeed":
            self.l2t.set_data(t, h["mu_true"]); self.l2e.set_data(t, h["mu"])
            allv = np.r_[h["mu"], h["mu_true"]]; allv = allv[np.isfinite(allv)]
            lo, hi = (allv.min() - 0.2, allv.max() + 0.2) if len(allv) else (0, 1)
        elif i == 2 and spec[1] == "trust":
            self.l2e.set_data(t, h["sb"]); self.l2t.set_data(t, h["sb_cal"])
            allv = np.r_[h["sb"], h["sb_cal"], 0.0]; allv = allv[np.isfinite(allv)]
            lo, hi = 0.0, 1.2 * allv.max() + 0.02
        elif i == 2 and spec[1] == "flow":
            self.l2e.set_data(t, h["fN"]); self.l2t.set_data(t, h["fN_true"])
            self.extra[i].append(ax.fill_between(t, h["fN"] - 2 * h["sfN"], h["fN"] + 2 * h["sfN"], color=self.C,
                                                 alpha=0.13, lw=0))
            self.extra[i] += ax.plot(t, h["fE"], color=self.C, lw=1.2, ls=":")
            self.extra[i] += ax.plot(t, h["fE_true"], color=INK, lw=1.0, ls=":")
            allv = np.r_[h["fN"], h["fE"], h["fN_true"], h["fE_true"]]; allv = allv[np.isfinite(allv)]
            lo, hi = (allv.min() - 0.2, allv.max() + 0.2) if len(allv) else (-1, 1)
        elif i == 2:
            if spec[1] == "verr":
                y = np.hypot(h["evN"] - h["vN"], h["evE"] - h["vE"])
                band = 2 * np.hypot(h["svN"], h["svE"])
                self.l2t.set_data([], []); self.l2e.set_data(t, y)
                self.extra[i].append(ax.fill_between(t, 0, band, color=self.C, alpha=0.15, lw=0))
                hi, lo = max(1.3 * y.max(), min(band.max(), 2.5 * y.max()), 0.05), 0.0
            else:
                k_t, k_e, k_s, fac = spec[1:5]
                if not np.any(np.isfinite(h[k_e])):
                    return
                if k_t in ERR_VIEWS:
                    y = (h[k_e] - h[k_t]) if k_t != "psi" else wrap_angle(h[k_e] - h[k_t])
                    y = y * fac
                    s = 2 * h[k_s] * fac
                    self.l2t.set_data([], []); self.l2e.set_data(t, y)
                    self.extra[i].append(ax.fill_between(t, -s, s, color=self.C, alpha=0.15, lw=0))
                    m = max(np.abs(y).max(), np.median(s), 1e-3) * 1.4
                    lo, hi = -m, m
                else:
                    yt, ye, s = h[k_t] * fac, h[k_e] * fac, 2 * h[k_s] * fac
                    self.l2t.set_data(t, yt); self.l2e.set_data(t, ye)
                    self.extra[i].append(ax.fill_between(t, ye - s, ye + s, color=self.C, alpha=0.15, lw=0))
                    allv = np.r_[yt, ye - np.minimum(s, 4 * np.abs(ye).max() + 1e-9), ye + np.minimum(s, 4 * np.abs(ye).max() + 1e-9)]
                    lo, hi = allv.min(), allv.max()
                    pad = max(hi - lo, 1e-4) * 0.15
                    lo, hi = lo - pad, hi + pad
        else:
            self.l3.set_data(t, h["jerk"])
            hi, lo = 1.25 * max(h["jerk"].max(), 0.5), 0.0
            m = t > t[-1] - 60
            J = float(np.sum(h["jerk"][m] ** 2) * 0.1)
            self.l3txt.set_text(f"last 60 s: J = {J:.4g} m2/s5,  max {h['jerk'][m].max():.3g} m/s3")
        for a, b in outage_spans(t, h["gnss"]):
            self.extra[i].append(ax.axvspan(a, b, color=OUT_BG, lw=0, zorder=0))
        ax.set_xlim(t_end - self.WINDOW, t_end)
        if hi is not None and np.isfinite(hi) and np.isfinite(lo) and hi > lo:
            ax.set_ylim(lo, hi)


# ====================================================================== tab 4: navigation 3D
class Nav3DView(Scene3DMixin, BlitView):
    """3-D view of ONE filter: the normal filter (tab 4) or, as ModelNav3DView, the model-based filter (tab 6)."""
    title = " 4 Filter 3D "
    WINDOW = 120.0
    which, C, CW, NAME = "normal", GHOST, "blue", "NORMAL filter"

    def model_off(self):
        return not self.E.has(self.which)

    def off_text(self):
        return (f"{self.NAME} is OFF.  Left panel, Filter page: tick 'run the "
                f"{dict(model='MODEL-BASED', current='MODEL + CURRENT', coop='COOPERATIVE')[self.which]} filter' "
                f"(EKF only), then Restart.")

    def build(self):
        self.scene_toolbar()
        f = self.fig
        self.build_scene([0.0, 0.31, 1.0, 0.69])
        ax = self.ax3
        self.tr_true, = ax.plot([], [], [], color=INK, lw=1.6)
        self.tr_on, = ax.plot([], [], [], color=self.C, lw=1.6)
        self.tr_off, = ax.plot([], [], [], color=RED, lw=1.8)
        self.sh_true, = ax.plot([], [], [], color=INK, lw=0.8, alpha=0.5)
        self.sh_est, = ax.plot([], [], [], color=self.C, lw=0.8, alpha=0.5)
        self.ring, = ax.plot([], [], [], color=self.C, lw=1.8)
        self.ring_sh, = ax.plot([], [], [], color=self.C, lw=1.0, alpha=0.45, ls=(0, (3, 2)))
        self.alt_bar, = ax.plot([], [], [], color=self.C, lw=3, alpha=0.6)
        self.err_line, = ax.plot([], [], [], color=RED, lw=1.8, ls=(0, (2, 2)))
        self.err_text = ax.text(0, 0, 0, "", color=RED, fontsize=9, weight="bold",
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        self.fix_sc = ax.scatter([], [], [], s=9, c=ORANGE, depthshade=False)
        self.true_body = Poly3DCollection([np.zeros((3, 3))], edgecolors="#333333", linewidths=0.3)
        self.ghost_body = Poly3DCollection([np.zeros((3, 3))], facecolors=self.C, edgecolors=self.C, linewidths=0.6, alpha=0.33)
        ax.add_collection3d(self.true_body); ax.add_collection3d(self.ghost_body)
        self.true_lines = [ax.plot([], [], [], color=DARK, lw=2.0)[0] for _ in range(6)]
        self.ghost_lines = [ax.plot([], [], [], color=self.C, lw=1.6, alpha=0.75)[0] for _ in range(6)]
        self.hud = f.text(0.01, 0.985, "", family="monospace", fontsize=8.6, color=INK, va="top",
                          bbox=dict(facecolor="white", edgecolor=LINE, boxstyle="round,pad=0.5"))
        self.banner = f.text(0.99, 0.985, "", ha="right", va="top", fontsize=12, weight="bold", color="white",
                             bbox=dict(facecolor=GREEN, edgecolor="none", boxstyle="round,pad=0.45"))
        self.fail = f.text(0.5, 0.65, "", ha="center", fontsize=12, weight="bold", color=RED,
                           bbox=dict(facecolor="white", edgecolor=RED, boxstyle="round,pad=0.6"))
        L = lambda **k: Line2D([], [], **k)
        handles = [(Patch(facecolor="#d9a77c", edgecolor="#333333"), "TRUE vehicle (where it really is)"),
                   (L(color=INK, lw=1.8), "TRUE path"),
                   (Patch(facecolor=self.C, alpha=0.35, edgecolor=self.C), f"GHOST = where the {self.NAME} thinks it is"),
                   (L(color=self.C, lw=1.8), "estimated path, GNSS on"),
                   (L(color=RED, lw=1.8), "estimated path, GNSS OFF"),
                   (L(color=self.C, lw=1.8, marker="o", ms=9, mfc="none", ls="none"), "filter's 2-sigma ellipse\n(true vehicle inside ~86% of the time)"),
                   (L(color=RED, lw=1.8, ls=(0, (2, 2))), "estimation error: ghost -> true"),
                   (L(color=ORANGE, marker="o", ls="none", ms=4), "raw GNSS fixes (last 8 s)"),
                   (L(color=MUTED, lw=1.2, ls=(0, (4, 3))), "planned search path"),
                   (L(color=INK, lw=0.8, alpha=0.6), "drone only: drop lines to the sea,\nshadow of the ellipse, height bar")]
        f.legend([h for h, _ in handles], [t for _, t in handles], loc="upper right", bbox_to_anchor=(0.995, 0.93),
                 fontsize=7.6, framealpha=0.92, title="what you see", title_fontsize=8)
        f.text(0.01, 0.315, "Vehicles are drawn larger than real; grid = 50 m (wide views 100 / 500 m).  Drag = rotate, wheel = zoom.",
               fontsize=8, color=MUTED)
        self.cax = [f.add_axes([0.05 + i * 0.5, 0.065, 0.42, 0.19]) for i in range(2)]
        self.region("3d", [self.ax3, self.hud, self.banner, self.fail], (0, 0.33, 1, 1), 1)
        self.add_compass("3d", [0.005, 0.34, 0.075, 0.19])
        for i in range(2):
            self.region(f"c{i}", [self.cax[i]], (i * 0.5, 0, (i + 1) * 0.5, 0.30), 4, 2 * i)
        titles = [("Position error |estimate - true| [m]", "blue = error,  band = filter's 2DRMS"),
                  ("Distance from the planned path [m]", "black = TRUE,  blue dashed = what THIS filter believes")]
        for ax, (tt, n) in zip(self.cax, titles):
            ax.set_title(tt, loc="left", fontsize=9.5, weight="bold")
            ax.set_xlabel("time [s]   (" + n.replace("blue", self.CW) + ")", fontsize=7.8, color=MUTED)
        self.c_err, = self.cax[0].plot([], [], color=self.C, lw=1.5)
        self.c_xt, = self.cax[1].plot([], [], color=INK, lw=1.5)
        self.c_xe, = self.cax[1].plot([], [], color=self.C, lw=1.4, ls="--")
        self.extra = [[], []]
        self.on_engine_rebuilt()

    def on_engine_rebuilt(self):
        self.prepare_vehicle(7.0, 13.0)
        self.true_body.set_facecolors(self.v_cols)
        self.half = 45.0 if self.E.vehicle == "usv" else 50.0
        self.need_full = True

    def update(self, name):
        if name == "3d":
            self.draw_3d()
        else:
            self.draw_chart(int(name[1]))

    def numbers(self):
        E = self.E
        W, kf, x = E.W, E.kf(self.which), E.W.x
        d = E.summary(self.which)
        if E.vehicle == "quad":
            d["vel"] = float(np.hypot(*(kf.v[:2] - x[3:5])))
            M = self.est_R() @ self.true_R().T
            th = 0.5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
            d["tilt"] = float(np.degrees(np.hypot(th[0], th[1])))
            d["leak"] = float(G * np.sin(np.hypot(th[0], th[1])))
            d["yaw"] = float(np.degrees(th[2]))
            d["alt"] = float(-(E.est_ned(self.which)[2] - E.true_ned()[2]))
        else:
            d["vel"] = float(np.hypot(*(kf.x[IV] - rot2d(x[2]) @ x[3:5]))) if kf.ready else 0.0
            d["yaw"] = float(np.degrees(wrap_angle(kf.x[IPSI] - x[2]))) if kf.ready else 0.0
        return d

    def draw_3d(self):
        E = self.E
        if self.model_off():
            self.fail.set_visible(True)
            self.fail.set_text(self.off_text().replace(".  ", ".\n"))
            return
        W, kf = E.W, E.kf(self.which)
        tn, en = E.true_ned(), E.est_ned(self.which)
        t_now, e_now = np.array(E.true_enu()), np.array(E.est_enu(self.which))
        box = self.view_box([t_now, e_now])
        self.draw_scene(box)
        cx, cy, h, z0, z1 = box
        PT = np.array(E.trail_true + [tuple(t_now)])
        PE = np.array(E.trail_est_of(self.which) + [tuple(e_now)])
        on = np.array(E.trail_on + [W.gnss_on], bool)
        off = ~on
        ko, kn = off | np.r_[off[1:], False], on | np.r_[on[1:], False]
        A, B = PE.copy(), PE.copy()
        A[~kn] = np.nan; B[~ko] = np.nan
        self.setl(self.tr_true, self.clip(PT, box))
        self.setl(self.tr_on, self.clip(A, box))
        self.setl(self.tr_off, self.clip(B, box))
        ft, lt = self.pose(tn, self.true_R())
        fe, le = self.pose(en, self.est_R())
        self.true_body.set_verts(ft); self.ghost_body.set_verts(fe)
        for i in range(6):
            self.setl(self.true_lines[i], lt[i] if i < len(lt) else nan3())
            self.setl(self.ghost_lines[i], le[i] if i < len(le) else nan3())
        quad = E.vehicle == "quad"
        if kf.ready:
            a, b, ang = kf.pos_ellipse(2.0)
            s = np.linspace(0, 2 * np.pi, 73)
            u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); v = np.array([-u[1], u[0]])
            pts = np.outer(a * np.cos(s), u) + np.outer(b * np.sin(s), v)
            ring = np.column_stack([e_now[0] + pts[:, 0], e_now[1] + pts[:, 1], np.full(len(s), e_now[2] if quad else 0.3)])
            self.setl(self.ring, self.clip(ring, box))
            if quad:
                sh = ring.copy(); sh[:, 2] = 0.3
                self.setl(self.ring_sh, self.clip(sh, box))
                sz = 2 * np.sqrt(max(kf.P[2, 2], 0.0))
                self.setl(self.alt_bar, self.clip([[e_now[0], e_now[1], e_now[2] - sz], [e_now[0], e_now[1], e_now[2] + sz]], box))
            else:
                self.setl(self.ring_sh, nan3()); self.setl(self.alt_bar, nan3())
        if quad:
            self.setl(self.sh_true, self.clip([[t_now[0], t_now[1], 0.2], t_now], box))
            self.setl(self.sh_est, self.clip([[e_now[0], e_now[1], 0.2], e_now], box))
        else:
            self.setl(self.sh_true, nan3()); self.setl(self.sh_est, nan3())
        err = np.linalg.norm(t_now - e_now)
        if err > 0.3:
            dz = 0.0 if quad else 1.5
            self.setl(self.err_line, self.clip([[e_now[0], e_now[1], e_now[2] + dz], [t_now[0], t_now[1], t_now[2] + dz]], box))
            mid = (t_now + e_now) / 2
            self.err_text.set_position((mid[0], mid[1])); self.err_text.set_3d_properties(mid[2] + dz + 0.06 * h, None)
            self.err_text.set_text(f"{err:.1f} m" if err > 2 else "")
        else:
            self.setl(self.err_line, nan3()); self.err_text.set_text("")
        fx = [f for f in W.gnss_fixes[-60:] if f[0] > W.t - 8.0]
        if fx:
            F = np.array(fx)
            P = self.clip(np.column_stack([F[:, 2], F[:, 1], np.full(len(F), t_now[2] if quad else 0.5)]), box)
            self.fix_sc._offsets3d = (P[:, 0], P[:, 1], P[:, 2])
        else:
            self.fix_sc._offsets3d = ([], [], [])
        d = self.numbers()
        pil = {"estimate": "NORMAL filter", "model": "MODEL-BASED filter", "current": "MODEL+CURRENT filter",
               "coop": "COOP filter",
               "truth": "TRUTH"}[E.pilot_choice()]
        rows = [f"{self.NAME}:  {E.filter_name(self.which)}",
                f"t = {W.t:6.1f} s     pilot steers with: {pil}",
                f"position error   {d['err']:7.2f} m     filter's 2DRMS {d['drms2']:7.2f} m",
                f"distance from path: TRUE {d['xte']:6.2f} m,  pilot thinks {d['xte_est']:6.2f} m",
                f"velocity error   {d['vel']:7.2f} m/s"]
        if quad:
            rows += [f"tilt error       {d['tilt']:7.3f} deg  -> gravity leak {d['leak']:6.3f} m/s^2",
                     f"yaw error        {d['yaw']:7.2f} deg   altitude error {d['alt']:6.2f} m"]
        else:
            rows += [f"heading error    {d['yaw']:7.2f} deg"]
        self.hud.set_text("\n".join(rows))
        if W.gnss_on:
            self.banner.set_text("GNSS ON"); self.banner.get_bbox_patch().set_facecolor(GREEN)
        else:
            t0 = W.outages[-1][0] if W.outages else W.t
            s = f"GNSS OFF for {W.t - t0:4.0f} s"
            if W.outage_end is not None:
                s += f"  (back in {max(W.outage_end - W.t, 0):3.0f} s)"
            self.banner.set_text(s + "  - dead reckoning"); self.banner.get_bbox_patch().set_facecolor(RED)
        self.fail.set_visible(E.fail is not None)
        self.fail.set_text(E.fail or "")

    def draw_chart(self, i):
        W = self.E.W
        if self.model_off() or len(self.E.hist(self.which)) < 3:
            return
        h = self.E.hist(self.which).tail(("t", "pN", "pE", "eN", "eE", "sN", "sE", "gnss", "xte", "xte_est"), self.WINDOW)
        t = h["t"]
        t_end = max(t[-1], self.WINDOW)
        ax = self.cax[i]
        for a in self.extra[i]:
            a.remove()
        self.extra[i] = []
        if i == 0:
            err = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
            band = 2 * np.hypot(h["sN"], h["sE"])
            self.c_err.set_data(t, err)
            self.extra[i].append(ax.fill_between(t, 0, band, color=self.C, alpha=0.15, lw=0))
            top = max(err.max(), 1.0)
            hi = max(3.0, 1.3 * top, min(band.max(), 2.5 * top))
        else:
            self.c_xt.set_data(t, h["xte"]); self.c_xe.set_data(t, h["xte_est"])
            hi = 1.25 * max(h["xte"].max(), h["xte_est"].max(), 1.0)
        for a, b in outage_spans(t, h["gnss"]):
            self.extra[i].append(ax.axvspan(a, b, color=OUT_BG, lw=0, zorder=0))
        ax.set_xlim(t_end - self.WINDOW, t_end); ax.set_ylim(0, hi)


class ModelFilterView(FilterView):
    title = " 5 Model-based (top) "
    which, C, CW, NAME = "model", MODEL, "green", "MODEL-BASED filter"


class ModelNav3DView(Nav3DView):
    title = " 6 Model-based 3D "
    which, C, CW, NAME = "model", MODEL, "green", "MODEL-BASED filter"


class FlowFilterView(FilterView):
    title = " 7 Model+current (top) "
    which, C, CW, NAME = "current", PURPLE, "purple", "MODEL + CURRENT filter"


class FlowNav3DView(Nav3DView):
    title = " 8 Model+current 3D "
    which, C, CW, NAME = "current", PURPLE, "purple", "MODEL + CURRENT filter"


# ====================================================================== tabs 9, 10: the three filters side by side
class CompareMixin:
    """Shared parts of the two comparison tabs. All filters of the SAME run: they see the same sensor data and
    the same true vehicle, so every difference comes from the model (and from the current/wind states)."""
    WINDOW = 120.0
    FILT = (("normal", GHOST, "NORMAL"), ("model", MODEL, "MODEL-BASED"), ("current", PURPLE, "MODEL+CURRENT"))

    def which_list(self):
        return [f for f in self.FILT if self.E.has(f[0])]

    @staticmethod
    def _split(PE, on):
        off = ~on
        ko, kn = off | np.r_[off[1:], False], on | np.r_[on[1:], False]
        A, B = PE.copy(), PE.copy()
        A[~kn] = np.nan; B[~ko] = np.nan
        return A, B

    @staticmethod
    def _ellipse(kf, c):
        a, b, ang = kf.pos_ellipse(2.0)
        s = np.linspace(0, 2 * np.pi, 61)
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); v = np.array([-u[1], u[0]])
        return np.outer(a * np.cos(s), u) + np.outer(b * np.sin(s), v) + c[:2]

    def _charts(self, rects):
        f = self.fig
        self.cax = [f.add_axes(r) for r in rects]
        tt = [("Position error |estimate - true| [m]", "blue normal, green model-based, purple + current; bands = 2DRMS"),
              ("Distance from the planned path [m]", "black = TRUE vehicle; dashed = what each filter believes")]
        for ax, (a, b) in zip(self.cax, tt):
            ax.set_title(a, loc="left", fontsize=9.5, weight="bold")
            ax.set_xlabel("time [s]   (" + b + ")", fontsize=7.6, color=MUTED)
        self.c_err = {w: self.cax[0].plot([], [], color=c, lw=1.5)[0] for w, c, _ in self.FILT}
        self.c_xt, = self.cax[1].plot([], [], color=INK, lw=1.5)
        self.c_xe = {w: self.cax[1].plot([], [], color=c, lw=1.3, ls="--")[0] for w, c, _ in self.FILT}
        self.extra = [[], []]

    def _hud_banner(self):
        E, W = self.E, self.E.W
        pil = {"estimate": "NORMAL filter", "model": "MODEL-BASED filter", "current": "MODEL+CURRENT filter",
               "coop": "COOP filter",
               "truth": "TRUTH"}[E.pilot_choice()]
        rows = [f"t = {W.t:6.1f} s    pilot steers with: {pil}",
                f"{'':14s}{'error':>8s}{'2DRMS':>8s}{'path(believed)':>16s}"]
        est = {}
        for w, _, nm in self.which_list():
            d = E.summary(w)
            est[w] = np.array(E.est_enu(w))
            rows.append(f"{nm:14s}{d['err']:7.2f}m{d['drms2']:7.2f}m{d['xte_est']:14.2f} m")
        rows.append(f"TRUE distance from path: {E.summary('normal')['xte']:6.2f} m")
        if E.has_flow:
            k = E.kf("current")
            if k.ready:
                ms = k.model_state()
                tr = E.env_vector()
                rows.append(f"{'current' if E.vehicle == 'usv' else 'wind'} estimate {np.hypot(ms['fN'], ms['fE']):4.2f} m/s,"
                            f" TRUE {np.hypot(*tr):4.2f} m/s")
        self.hud.set_text("\n".join(rows))
        if W.gnss_on:
            self.banner.set_text("GNSS ON"); self.banner.get_bbox_patch().set_facecolor(GREEN)
        else:
            t0 = W.outages[-1][0] if W.outages else W.t
            s = f"GNSS OFF for {W.t - t0:4.0f} s"
            if W.outage_end is not None:
                s += f"  (back in {max(W.outage_end - W.t, 0):3.0f} s)"
            self.banner.set_text(s); self.banner.get_bbox_patch().set_facecolor(RED)
        missing = [nm for w, _, nm in self.FILT if not E.has(w)]
        msg = E.fail or ("" if not missing else "Not running: " + ", ".join(missing) +
                         ".\nLeft panel, Filter page: tick it (EKF only), then Restart.")
        self.fail.set_visible(bool(msg)); self.fail.set_text(msg)

    def draw_chart(self, i):
        E = self.E
        if len(E.hist("normal")) < 3:
            return
        ax = self.cax[i]
        for a in self.extra[i]:
            a.remove()
        self.extra[i] = []
        hi, t_end = 1.0, self.WINDOW
        for w, c, _ in self.FILT:
            if not E.has(w) or len(E.hist(w)) < 3:
                self.c_err[w].set_data([], []); self.c_xe[w].set_data([], [])
                continue
            h = E.hist(w).tail(("t", "pN", "pE", "eN", "eE", "sN", "sE", "gnss", "xte", "xte_est"), self.WINDOW)
            t = h["t"]; t_end = max(t_end, t[-1])
            if i == 0:
                err = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
                band = 2 * np.hypot(h["sN"], h["sE"])
                self.c_err[w].set_data(t, err)
                self.extra[i].append(ax.fill_between(t, 0, band, color=c, alpha=0.10, lw=0))
                hi = max(hi, 3.0, 1.3 * err.max(), min(band.max(), 2.5 * max(err.max(), 1.0)))
            else:
                self.c_xe[w].set_data(t, h["xte_est"])
                if w == "normal":
                    self.c_xt.set_data(t, h["xte"])
                hi = max(hi, 1.25 * max(h["xte"].max(), h["xte_est"].max(), 1.0))
            if w == "normal":
                for a, b in outage_spans(t, h["gnss"]):
                    self.extra[i].append(ax.axvspan(a, b, color=OUT_BG, lw=0, zorder=0))
        ax.set_xlim(t_end - self.WINDOW, t_end); ax.set_ylim(0, hi)

    def _texts(self, hud_xy, fail_xy):
        f = self.fig
        self.hud = f.text(*hud_xy, "", family="monospace", fontsize=8.3, color=INK, va="top",
                          bbox=dict(facecolor="white", edgecolor=LINE, boxstyle="round,pad=0.45"))
        self.banner = f.text(0.99, 0.985, "", ha="right", va="top", fontsize=11, weight="bold", color="white",
                             bbox=dict(facecolor=GREEN, edgecolor="none", boxstyle="round,pad=0.4"))
        self.fail = f.text(*fail_xy, "", ha="center", fontsize=10.5, weight="bold", color=RED,
                           bbox=dict(facecolor="white", edgecolor=RED, boxstyle="round,pad=0.6"))


class Compare2DView(CompareMixin, BlitView):
    """Tab 9: the three filters from above, on a big map."""
    title = " 9 Compare: top view "

    def build(self):
        ttk.Label(self.bar, text="Map:").pack(side="left")
        self.map_var = tk.StringVar(value="follow")
        ttk.Combobox(self.bar, textvariable=self.map_var, values=["follow", "whole area"], width=11,
                     state="readonly").pack(side="left", padx=(2, 4))
        ttk.Button(self.bar, text="zoom +", width=7, command=lambda: self._mzoom(1 / 1.4)).pack(side="left")
        ttk.Button(self.bar, text="zoom -", width=7, command=lambda: self._mzoom(1.4)).pack(side="left", padx=2)
        f = self.fig
        self.ax_map = f.add_axes([0.05, 0.07, 0.53, 0.86])
        self._texts((0.62, 0.95), (0.31, 0.5))
        self._charts([[0.65, 0.40, 0.33, 0.20], [0.65, 0.08, 0.33, 0.20]])
        L = lambda **k: Line2D([], [], **k)
        handles = [(L(color=INK, lw=1.8), "TRUE vehicle and path"),
                   (L(color=GHOST, lw=2), "NORMAL filter"), (L(color=MODEL, lw=2), "MODEL-BASED filter"),
                   (L(color=PURPLE, lw=2), "MODEL + CURRENT filter"),
                   (L(color=MUTED, lw=1.8, ls=(0, (3, 2))), "dashed = GNSS was OFF"),
                   (L(color=MUTED, lw=1.6, marker="o", ms=9, mfc="none", ls="none"), "2-sigma ellipse (2DRMS)"),
                   (L(color=MUTED, lw=1.6, ls=(0, (1, 1.5))), "error: estimate -> true")]
        self._handles = handles                     # drawn inside the map (the map is redrawn every frame)
        self.region("map", [self.ax_map, self.fail], (0, 0, 0.6, 1), 1)
        self.add_compass("map", [0.505, 0.08, 0.07, 0.18])
        self.region("hud", [self.hud, self.banner], (0.6, 0.66, 1, 1), 2, 1)
        for i in range(2):
            self.region(f"c{i}", [self.cax[i]], (0.6, 0.35 - 0.32 * i, 1, 0.66 - 0.32 * i), 4, 2 * i)
        self.on_engine_rebuilt()

    def _mzoom(self, k):
        self.mhalf = float(np.clip(self.mhalf * k, 5, 1000))

    def on_engine_rebuilt(self):
        self.mhalf = 40.0 if self.E.vehicle == "usv" else 80.0
        ax = self.ax_map; ax.cla()
        P = self.E.planned_path_enu()
        ax.plot(P[:, 0], P[:, 1], ls=(0, (5, 3)), color=MUTED, lw=1.2, zorder=1)
        self.m_true, = ax.plot([], [], color=INK, lw=1.7, zorder=3)
        self.m_tp, = ax.plot([], [], "o", ms=8, color=INK, zorder=7)
        self.m = {}
        for w, c, _ in self.FILT:
            g = dict(on=ax.plot([], [], color=c, lw=1.5, zorder=4)[0],
                     off=ax.plot([], [], color=c, lw=1.8, ls=(0, (3, 2)), zorder=4)[0],
                     ell=Polygon(np.zeros((3, 2)), closed=True, facecolor=c, alpha=0.12, edgecolor=c, lw=1, zorder=2),
                     err=ax.plot([], [], color=c, lw=1.4, ls=(0, (1, 1.5)), zorder=6)[0],
                     ep=ax.plot([], [], "o", ms=9, mfc="none", mec=c, mew=2, zorder=7)[0])
            ax.add_patch(g["ell"])
            self.m[w] = g
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        ax.legend([h for h, _ in self._handles], [t for _, t in self._handles], loc="upper left", fontsize=7.6,
                  framealpha=0.92)
        self.m_title = ax.set_title("", loc="left", fontsize=10.5, weight="bold")
        self.need_full = True

    def update(self, name):
        if name == "map":
            self.draw_map()
        elif name == "hud":
            self._hud_banner()
        else:
            self.draw_chart(int(name[1]))

    def draw_map(self):
        E = self.E
        W = E.W
        tp = np.array(E.true_enu())
        PT = np.array(E.trail_true + [tuple(tp)])
        on = np.array(E.trail_on + [W.gnss_on], bool)
        self.m_true.set_data(PT[:, 0], PT[:, 1]); self.m_tp.set_data([tp[0]], [tp[1]])
        pts = [tp]
        for w, c, _ in self.FILT:
            g = self.m[w]
            if not E.has(w):
                for k in ("on", "off", "err", "ep"):
                    g[k].set_data([], [])
                g["ell"].set_xy(np.zeros((3, 2)))
                continue
            e = np.array(E.est_enu(w)); pts.append(e)
            PE = np.array(E.trail_est_of(w) + [tuple(e)])
            n = min(len(PE), len(on))
            A, B = self._split(PE[-n:], on[-n:])
            g["on"].set_data(A[:, 0], A[:, 1]); g["off"].set_data(B[:, 0], B[:, 1])
            kf = E.kf(w)
            if kf.ready:
                g["ell"].set_xy(self._ellipse(kf, e))
            g["err"].set_data([e[0], tp[0]], [e[1], tp[1]]); g["ep"].set_data([e[0]], [e[1]])
        P2 = np.array(pts)[:, :2]
        if self.map_var.get() == "follow":
            cx, cy = P2.mean(axis=0)
            h = max(self.mhalf, 1.2 * np.max(np.hypot(*(P2 - [cx, cy]).T)) + 10)
        else:
            P = E.planned_path_enu()
            cx, cy = P[:, 0].mean(), P[:, 1].mean()
            h = max(np.ptp(P[:, 0]), np.ptp(P[:, 1])) / 2 + 40
            h = max(h, np.max(np.abs(PT[:, :2] - [cx, cy])) + 20)
        bb = self.ax_map.bbox
        r = bb.width / max(bb.height, 1.0)
        hx, hy = (h * r, h) if r >= 1 else (h, h / r)
        self.ax_map.set_xlim(cx - hx, cx + hx); self.ax_map.set_ylim(cy - hy, cy + hy)
        self.m_title.set_text("Top view: all filters of the same run" + ("" if W.gnss_on else "  (GNSS OFF)"))
        self.m_title.set_color(INK if W.gnss_on else RED)


class Compare3DView(CompareMixin, Scene3DMixin, BlitView):
    """Tab 10: the true vehicle and the three ghosts in 3-D."""
    title = " 10 Compare: 3D "

    def build(self):
        self.scene_toolbar()
        f = self.fig
        self.build_scene([0.0, 0.29, 1.0, 0.68])
        ax = self.ax3
        self.tr_true, = ax.plot([], [], [], color=INK, lw=1.6)
        self.true_body = Poly3DCollection([np.zeros((3, 3))], edgecolors="#333333", linewidths=0.3)
        ax.add_collection3d(self.true_body)
        self.true_lines = [ax.plot([], [], [], color=DARK, lw=2.0)[0] for _ in range(6)]
        self.g3 = {}
        for w, c, _ in self.FILT:
            g = dict(on=ax.plot([], [], [], color=c, lw=1.5)[0],
                     off=ax.plot([], [], [], color=c, lw=1.8, ls=(0, (3, 2)))[0],
                     ring=ax.plot([], [], [], color=c, lw=1.6)[0],
                     err=ax.plot([], [], [], color=c, lw=1.6, ls=(0, (1, 1.5)))[0],
                     body=Poly3DCollection([np.zeros((3, 3))], facecolors=c, edgecolors=c, linewidths=0.6, alpha=0.33),
                     lines=[ax.plot([], [], [], color=c, lw=1.5, alpha=0.75)[0] for _ in range(6)])
            ax.add_collection3d(g["body"])
            self.g3[w] = g
        self._texts((0.01, 0.985), (0.5, 0.62))
        L = lambda **k: Line2D([], [], **k)
        handles = [(Patch(facecolor="#d9a77c", edgecolor="#333333"), "TRUE vehicle and path"),
                   (Patch(facecolor=GHOST, alpha=0.4), "NORMAL filter (ghost)"),
                   (Patch(facecolor=MODEL, alpha=0.4), "MODEL-BASED filter (ghost)"),
                   (Patch(facecolor=PURPLE, alpha=0.4), "MODEL + CURRENT filter (ghost)"),
                   (L(color=MUTED, lw=1.8, ls=(0, (3, 2))), "dashed = GNSS was OFF"),
                   (L(color=MUTED, lw=1.6, marker="o", ms=9, mfc="none", ls="none"), "2-sigma ellipse"),
                   (L(color=MUTED, lw=1.6, ls=(0, (1, 1.5))), "error: ghost -> true")]
        f.legend([h for h, _ in handles], [t for _, t in handles], loc="upper right", bbox_to_anchor=(0.995, 0.93),
                 fontsize=7.6, framealpha=0.92, title="what you see", title_fontsize=8)
        f.text(0.01, 0.30, "Vehicles are drawn larger than real; grid = 50 m (wide views 100 / 500 m).  Drag = rotate, wheel = zoom.",
               fontsize=8, color=MUTED)
        self._charts([[0.05, 0.065, 0.42, 0.17], [0.55, 0.065, 0.42, 0.17]])
        self.region("3d", [self.ax3, self.hud, self.banner, self.fail], (0, 0.31, 1, 1), 1)
        self.add_compass("3d", [0.005, 0.32, 0.075, 0.19])
        for i in range(2):
            self.region(f"c{i}", [self.cax[i]], (i * 0.5, 0, (i + 1) * 0.5, 0.29), 4, 2 * i)
        self.on_engine_rebuilt()

    def on_engine_rebuilt(self):
        self.prepare_vehicle(7.0, 13.0)
        self.true_body.set_facecolors(self.v_cols)
        self.half = 45.0 if self.E.vehicle == "usv" else 50.0
        self.need_full = True

    def update(self, name):
        if name == "3d":
            self.draw_3d()
        else:
            self.draw_chart(int(name[1]))

    def draw_3d(self):
        E = self.E
        W = E.W
        quad = E.vehicle == "quad"
        tn, tp = E.true_ned(), np.array(E.true_enu())
        ests = {w: np.array(E.est_enu(w)) for w, _, _ in self.which_list()}
        box = self.view_box([tp] + list(ests.values()))
        self.draw_scene(box)
        PT = np.array(E.trail_true + [tuple(tp)])
        on = np.array(E.trail_on + [W.gnss_on], bool)
        self.setl(self.tr_true, self.clip(PT, box))
        ft, lt = self.pose(tn, self.true_R())
        self.true_body.set_verts(ft)
        for i in range(6):
            self.setl(self.true_lines[i], lt[i] if i < len(lt) else nan3())
        for w, c, _ in self.FILT:
            g = self.g3[w]
            if w not in ests:
                for k in ("on", "off", "ring", "err"):
                    self.setl(g[k], nan3())
                g["body"].set_verts([np.full((3, 3), np.nan)])
                for l in g["lines"]:
                    self.setl(l, nan3())
                continue
            e = ests[w]
            PE = np.array(E.trail_est_of(w) + [tuple(e)])
            n = min(len(PE), len(on))
            A, B = self._split(PE[-n:], on[-n:])
            self.setl(g["on"], self.clip(A, box)); self.setl(g["off"], self.clip(B, box))
            self.which = w
            fe, le = self.pose(E.est_ned(w), self.est_R())
            g["body"].set_verts(fe)
            for i in range(6):
                self.setl(g["lines"][i], le[i] if i < len(le) else nan3())
            kf = E.kf(w)
            if kf.ready:
                xy = self._ellipse(kf, e)
                self.setl(g["ring"], self.clip(np.column_stack([xy, np.full(len(xy), e[2] if quad else 0.3)]), box))
            dz = 0.0 if quad else 1.5
            self.setl(g["err"], self.clip([[e[0], e[1], e[2] + dz], [tp[0], tp[1], tp[2] + dz]], box))
        self.which = "normal"
        self._hud_banner()


# ====================================================================== tab 13: experiments (always the last tab)
TABLE_COLS = [("method", "method", "{}"), ("dur", "outage [s]", "{:.0f}"), ("n", "runs", "{}"), ("rmse_on", "RMSE on", "{:.2f}"),
              ("max_err", "max err", "{:.2f}"), ("end_err", "end err", "{:.2f}"),
              ("end_2drms", "2DRMS end", "{:.2f}"), ("inside", "in 2DRMS", "{}"), ("jump_m", "jump [m]", "{:.2f}"),
              ("xte_end", "true dist", "{:.2f}"), ("xte_est_end", "pilot dist", "{:.2f}"),
              ("xte_max", "max dist", "{:.2f}"), ("J_ref", "J ref", "{:.3g}"),
              ("J_end", "J end", "{:.3g}"), ("J_after", "J after", "{:.3g}"),
              ("jmax_ref", "jerk ref", "{:.3g}"), ("jmax_after", "jerk after", "{:.3g}"),
              ("Jest", "J est", "{:.3g}"),
              ("cpu_us", "CPU [us]", "{:.0f}")]
TABLE_METHOD = {"normal": "normal", "model": "model", "current": "model+flow", "coop": "coop"}  # narrow column
EXP_CAPTIONS = [
    "ERROR at the LAST MOMENT of the outage, just before GNSS comes back (outage 0 = NO outage: the error with GNSS "
    "on, at the end of the same window). Dots = single runs (one noise seed), solid line = mean, dashed = how big "
    "the filter THINKS its error is (2DRMS). Blue = normal, green = model-based, purple = model + current, teal = coop. "
    "Lower = better; solid under its own dashed line = the filter is honest.",
    "",                                  # chart 2 depends on who steers: EXP_CAP2
    "JUMP OF THE ESTIMATE when GNSS returns, in metres: how far the estimated position moves in the first second "
    "with GNSS, beyond the real motion of the vehicle. It is about as big as the error the filter had collected. "
    "A big jump = the pilot suddenly gets a new picture. Smaller = better.",
    "LARGEST JERK OF THE TRUE MOTION in the 'fly after return' window (the vehicle itself, m/s3), with grey = the "
    "SAME window of the same run WITHOUT any outage. Only a bar ABOVE its grey mark means that the correction made "
    "the vehicle jerk. Turns in the window give a high grey mark too, so compare each bar only with its own grey "
    "mark. With the pilot on TRUTH the filters do not steer: all bars equal grey.",
]
EXP_CAP2 = {
    True: "LARGEST ERROR at any moment of the outage (worst case). Dots = single runs, line = mean. If the error "
          "only grows, this is the same as the first chart; if it wanders, this one is larger. (Shown because the "
          "pilot steers with TRUTH: the vehicle then flies the same path for every filter, so 'distance from the "
          "path' would say nothing.)",
    False: "DISTANCE FROM THE SEARCH LINE at the end of the outage. Solid = the TRUE vehicle, dashed = what the "
           "filter believes. The pilot steers with a filter, so each method has its own run (it steers itself). "
           "Big gap solid-dashed = the vehicle has left its line and does not know it.",
}
WIND_MODELS = ("random gusts (lab 2, 3)", "slow sine gust (old)", "Dryden turbulence")      # Scenario box, drone

METHOD_COLOR = {"normal": GHOST, "model": MODEL, "current": PURPLE, "coop": COOP_COL}
METHOD_NAME = {"normal": "normal", "model": "model-based", "current": "model+current", "coop": "coop"}
METHOD_ORDER = ("normal", "model", "current", "coop")


class ExperimentView:
    title = " 13 Experiments "

    def __init__(self, app, nb):
        self.app = app
        self.page = ttk.Frame(nb)
        nb.add(self.page, text=self.title)
        top = ttk.Frame(self.page); top.pack(side="top", fill="x", padx=8, pady=6)
        ttk.Label(top, text="GNSS outage test", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, sticky="w", columnspan=4)
        ttk.Label(top, text="Uses the CURRENT vehicle, parameters, pilot mode, current/wind and ideal-sensor switch "
                            "from the left panel. Each run: fly with GNSS, cut it, then fly with GNSS again.",
                  foreground=MUTED).grid(row=1, column=0, columnspan=12, sticky="w", pady=(0, 4))
        self.v_dur = tk.StringVar(value="0, 15, 30, 60")
        self.v_seeds = tk.IntVar(value=2)
        self.v_start = tk.StringVar(value="240")
        self.v_after = tk.StringVar(value="30")
        items = [("outage lengths [s] (0 = no outage):", ttk.Entry(top, textvariable=self.v_dur, width=15)),
                 ("noise seeds (runs per length):", ttk.Spinbox(top, from_=1, to=20, textvariable=self.v_seeds, width=4)),
                 ("outage starts at [s]:", ttk.Entry(top, textvariable=self.v_start, width=6)),
                 ("fly after return [s]:", ttk.Entry(top, textvariable=self.v_after, width=6))]
        for j, (lbl, w) in enumerate(items):
            ttk.Label(top, text=lbl).grid(row=2, column=2 * j, sticky="e", padx=(8 if j else 0, 2))
            w.grid(row=2, column=2 * j + 1, sticky="w")
        self.b_run = ttk.Button(top, text="Run", command=self.run)
        self.b_run.grid(row=2, column=10, padx=(14, 2))
        self.b_stop = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.b_stop.grid(row=2, column=11, padx=2)
        self.b_csv = ttk.Button(top, text="Save CSV", command=self.save_csv, state="disabled")
        self.b_csv.grid(row=2, column=12, padx=2)
        self.prog = ttk.Progressbar(top, length=220, mode="determinate")
        self.prog.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.status = ttk.Label(top, text="", foreground=MUTED)
        self.status.grid(row=3, column=4, columnspan=8, sticky="w", pady=(6, 0))
        self.fig = Figure(figsize=(12, 5.0), dpi=100, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.page)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        tf = ttk.Frame(self.page); tf.pack(side="top", fill="x", padx=8, pady=(0, 8))
        ttk.Label(tf, text="Table = mean over the seeds.  RMSE on = position error [m] (RMS) in the 60 s before the outage;  "
                           "max err = largest position error [m] during the outage;  end err = error at the last moment of the outage "
                           "(before GNSS returns);  2DRMS end = the error the filter thinks it has then [m];  in 2DRMS = runs whose end "
                           "error is inside it;  jump = how far the estimate jumps when GNSS returns [m];\ntrue dist / pilot dist = TRUE "
                           "distance from the path and what the pilot believes, at the end [m];  max dist = largest TRUE distance during "
                           "outage + after;  J ref / end / after = jerk cost of the TRUE motion [m2/s5] without outage / at the end / "
                           "after the return;  jerk = largest jerk [m/s3];  J est = jerk cost of the ESTIMATED path after GNSS returns.  "
                           "Methods: normal, model (green), model+flow (purple, with current / wind).",
                  foreground=MUTED, justify="left", wraplength=1100).pack(side="top", anchor="w", pady=(0, 3))
        self.table = ttk.Treeview(tf, columns=[c[0] for c in TABLE_COLS], show="headings", height=8)
        for k, lbl, _ in TABLE_COLS:
            self.table.heading(k, text=lbl)
            self.table.column(k, width=92 if k == "method" else 66, minwidth=50, anchor="center", stretch=True)
        self.table.pack(side="left", fill="x", expand=True)
        self.axes = [self.fig.add_axes([0.045 + i * 0.25, 0.36, 0.20, 0.56]) for i in range(4)]
        import textwrap
        self.caps = [self.fig.text(0.02 + i * 0.25, 0.235, textwrap.fill(cap, 46), va="top", fontsize=7.0, color=INK,
                                   bbox=dict(facecolor="#f3f6f8", edgecolor=LINE, boxstyle="round,pad=0.5"))
                     for i, cap in enumerate(EXP_CAPTIONS)]
        self.truth = None                    # who steered in the runs on screen (None = nothing run yet)
        self.rows, self.q, self.thread, self._stop = [], queue.Queue(), None, False
        self.draw_results()

    def on_engine_rebuilt(self):
        if self.thread is None:
            self.v_start.set("240" if self.app.engine.vehicle == "usv" else "140")

    def run(self):
        try:
            durs = [float(s) for s in self.v_dur.get().replace(";", ",").split(",") if s.strip()]
            start, after, nseed = float(self.v_start.get()), float(self.v_after.get()), int(self.v_seeds.get())
        except ValueError:
            messagebox.showerror("Experiments", "Please type numbers, e.g. 15, 30, 60")
            return
        if any(d < 0 for d in durs) or not durs:
            messagebox.showerror("Experiments", "Outage lengths must be 0 or more, e.g. 0, 15, 30, 60")
            return
        E = self.app.engine
        self.ideal = E.ideal
        self.truth = E.W.pilot_mode == "truth"
        lost = self.app.gnss_who()                  # "both": the partner of the coop filter loses GNSS too
        self.meta = f"{'boat' if E.vehicle == 'usv' else 'drone'}, {E.filter_name()}" \
                    f"{' + model-based' if E.has_model else ''}, " \
                    f"pilot on {E.W.pilot_mode}, {'current' if E.vehicle == 'usv' else 'wind'} " \
                    f"{'on' if E.W.current_on else 'off'}{', partner loses GNSS too' if lost == 'both' else ''}"
        # every (method, seed) runs in its OWN process: the window stays responsive and several CPU cores work
        ctx = mp.get_context("spawn")
        self.mgr = ctx.Manager()
        self.mq, self.mstop = self.mgr.Queue(), self.mgr.Event()
        jobs, self.N = experiment_jobs(copy.deepcopy(self.app.cfg), E.vehicle, durs, list(range(1, nseed + 1)), start,
                                       E.W.pilot_mode, E.W.current_on, after, q=self.mq, stop=self.mstop, lost=lost)
        workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
        self.pool = cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
        self.futs = [self.pool.submit(_exp_job, j) for j in jobs]
        self.rows, self.n_done, self._stop, self._last_draw = [], 0, False, 0.0
        self.prog["maximum"] = self.N
        self.prog["value"] = 0
        self.status["text"] = f"starting {self.N} runs on {workers} CPU cores ..."
        self.b_run["state"], self.b_stop["state"] = "disabled", "normal"
        self.app.pause_for_batch(True)
        self.thread = threading.Thread(target=self._wait, daemon=True)
        self.thread.start()

    def _wait(self):
        """Only WAITS for the processes (uses no CPU), then tells poll() that the experiment ended."""
        err = None
        for f in self.futs:
            try:
                f.result()
            except cf.CancelledError:
                pass
            except Exception as ex:                      # show the error instead of dying silently
                err = err or repr(ex)
        self.q.put(("error", err) if err else ("done",))

    def stop(self):
        self._stop = True
        self.mstop.set()
        for f in self.futs:
            f.cancel()
        self.status["text"] = "stopping after the runs that are already going ..."

    def shutdown(self):
        if self.thread is not None:
            self.stop()
        for k in ("pool", "mgr"):
            o = getattr(self, k, None)
            if o is not None:
                try:
                    o.shutdown()
                except Exception:
                    pass

    def _drain(self):
        new = False
        while True:
            try:
                msg = self.mq.get_nowait()
            except (queue.Empty, OSError, EOFError):
                break
            rows = msg[1]
            self.rows += rows
            self.n_done += 1
            self.prog["value"] = self.n_done
            if rows:
                r = rows[0]
                self.status["text"] = (f"run {self.n_done}/{self.N}: outage {r['dur']:.0f} s, seed {r['seed']}, "
                                       + ", ".join(f"{METHOD_NAME[x['method']]} error {x['end_err']:.2f} m" for x in rows))
            new = True
        return new

    def frame(self):
        pass

    def poll(self):
        if self.thread is None:
            return
        if self._drain() and time.perf_counter() - self._last_draw > 1.0:
            self.draw_results()
            self._last_draw = time.perf_counter()
        while not self.q.empty():
            msg = self.q.get()
            self._drain()
            self.thread = None
            self.pool.shutdown(wait=False)
            self.mgr.shutdown()
            self.pool = self.mgr = None
            self.b_run["state"], self.b_stop["state"] = "normal", "disabled"
            self.app.pause_for_batch(False)
            if msg[0] == "error":
                self.status["text"] = "ERROR: " + msg[1]
            else:
                self.status["text"] = f"{'stopped' if self._stop else 'done'}: {len(self.rows)} rows ({self.meta})"
            self.b_csv["state"] = "normal" if self.rows else "disabled"
            self.rows.sort(key=lambda r: (METHOD_ORDER.index(r["method"]), r["dur"], r["seed"]))
            self.draw_results()

    def draw_results(self):
        for ax in self.axes:
            ax.cla()
        import textwrap
        truth = self.truth if self.truth is not None else self.app.engine.W.pilot_mode == "truth"
        all_rows = self.rows
        self.caps[1].set_text(textwrap.fill(EXP_CAP2[truth], 46))
        titles = ["Error at the end of the outage [m]",
                  "Largest error during the outage [m]" if truth else "Distance from path at the end [m]",
                  "ESTIMATE jump when GNSS returns [m]", "Largest TRUE jerk after return [m/s3]"]
        for ax, t in zip(self.axes, titles):
            ax.set_title(t, loc="left", fontsize=9.2, weight="bold")
            ax.set_xlabel("outage length [s]   (0 = no outage)"); ax.grid(alpha=0.25)
        for r in self.table.get_children():
            self.table.delete(r)
        if not all_rows:
            self.canvas.draw_idle()
            return
        S = summarize(all_rows)
        meths = [m for m in METHOD_ORDER if any(s["method"] == m for s in S)]
        durs = sorted({s["dur"] for s in S})
        x = np.arange(len(durs))
        w = 0.8 / len(meths)
        a0, a1, a2, a3 = self.axes
        for j, m in enumerate(meths):
            c, nm = METHOD_COLOR[m], METHOD_NAME[m]
            Sm = [s for s in S if s["method"] == m]
            d = np.array([s["dur"] for s in Sm])
            R = [r for r in all_rows if r["method"] == m]
            a0.scatter([r["dur"] for r in R], [r["end_err"] for r in R], color=c, s=16, alpha=0.45)
            a0.plot(d, [s["end_err"] for s in Sm], color=c, lw=2, marker="o", label=f"{nm}: error")
            a0.plot(d, [s["end_2drms"] for s in Sm], color=c, lw=1.3, ls="--", label=f"{nm}: its 2DRMS")
            if truth:
                a1.scatter([r["dur"] for r in R], [r["max_err"] for r in R], color=c, s=16, alpha=0.45)
                a1.plot(d, [s["max_err"] for s in Sm], color=c, lw=2, marker="o", label=nm)
            else:
                a1.plot(d, [s["xte_end"] for s in Sm], color=c, lw=2, marker="o", label=f"{nm}: TRUE")
                a1.plot(d, [s["xte_est_end"] for s in Sm], color=c, lw=1.3, ls="--", marker="x", label=f"{nm}: believed")
            k = [durs.index(s["dur"]) for s in Sm]
            off = (j - (len(meths) - 1) / 2) * w
            a2.bar(x[k] + off, [0.0 if not np.isfinite(s.get("jump_m", np.nan)) else s["jump_m"] for s in Sm],
                   width=w * 0.95, color=c, label=nm)
            # largest jerk of the TRUE motion after the return, against the same window without outage. (Before:
            # the jerk COST J on a log scale. J sums the whole window, so a planned turn in the window gave values
            # 10^7 times larger than a straight leg: the bars showed where the window fell, not the filter.)
            ja = [s["jmax_after"] for s in Sm]
            if np.isfinite(ja).any():
                a3.bar(x[k] + off, np.nan_to_num(ja), width=w * 0.95, color=c, label=nm)
                a3.scatter(x[k] + off, [s["jmax_ref"] for s in Sm], marker="_", s=500 * w, color="#59656d", lw=3,
                           zorder=5, label="same window, no outage" if j == 0 else None)
        for a in (a2, a3):
            a.set_xticks(x); a.set_xticklabels([f"{dd:.0f}" for dd in durs])
        a0.set_ylim(bottom=0); a1.set_ylim(bottom=0); a2.set_ylim(bottom=0); a3.set_ylim(bottom=0)
        if truth:
            a3.text(0.5, 0.5, "pilot on TRUTH:\nthe same for every filter", transform=a3.transAxes, ha="center",
                    va="center", fontsize=8, color=INK, zorder=10,
                    bbox=dict(facecolor="white", edgecolor=LINE, alpha=0.9, boxstyle="round,pad=0.4"))
        for a in self.axes:
            if a.get_legend_handles_labels()[0]:
                a.legend(fontsize=7, frameon=False, loc="best")
        for s in S:
            vals = dict(s, method=TABLE_METHOD[s["method"]])
            self.table.insert("", "end", values=[f.format(vals[k]) for k, _, f in TABLE_COLS])
        self.canvas.draw_idle()

    def save_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)


# ====================================================================== parameter rows
class ParamRow:
    """label | slider | number box. Typing a number + Enter works too."""

    def __init__(self, app, parent, group, spec, r):
        key, label, lo, hi, step, hlp = spec
        self.app, self.group, self.key = app, group, key
        self.lo, self.hi, self.step = lo, hi, step
        self.log = step != "check" and step < 0
        lab = ttk.Label(parent, text=label)
        lab.grid(row=r, column=0, sticky="w", padx=(2, 4), pady=1)
        ws = [lab]
        tip = f"{label}: {hlp}"
        if step == "check":
            self.iv = tk.IntVar(value=int(app.cfg[group][key]))
            cb = ttk.Checkbutton(parent, variable=self.iv, command=self._checked)
            cb.grid(row=r, column=1, sticky="w")
            ws.append(cb)
        else:
            v = float(app.cfg[group][key])
            a, b = (np.log10(lo), np.log10(hi)) if self.log else (lo, hi)
            self.pos = tk.DoubleVar(value=self._to_pos(v))
            sc = ttk.Scale(parent, from_=a, to=b, variable=self.pos, command=self._moved, length=125)
            sc.grid(row=r, column=1, sticky="we")
            self.sv = tk.StringVar(value=self._fmt(v))
            en = ttk.Entry(parent, textvariable=self.sv, width=7, justify="right")
            en.grid(row=r, column=2, sticky="e", padx=(4, 2))
            en.bind("<Return>", self._typed); en.bind("<FocusOut>", self._typed)
            ws += [sc, en]
        for w in ws:
            w.bind("<Enter>", lambda e, t=tip: app.show_help(t))

    def _to_pos(self, v):
        return np.log10(max(v, 1e-12)) if self.log else v

    def _fmt(self, v):
        if self.log:
            return f"{v:.3g}"
        dec = 0 if self.step >= 1 else int(np.ceil(-np.log10(self.step) - 1e-9))
        return f"{v:.{dec}f}"

    def _snap(self, v):
        if self.log:
            v = float(f"{np.clip(v, self.lo, self.hi):.2g}")
            return float(np.clip(v, self.lo, self.hi))
        v = self.lo + round((v - self.lo) / self.step) * self.step
        return float(np.clip(round(v, 10), self.lo, self.hi))

    def _moved(self, s):
        p = float(s)
        v = self._snap(10 ** p if self.log else p)
        if abs(v - float(self.app.cfg[self.group][self.key])) > 1e-12:
            self.sv.set(self._fmt(v))
            self.app.set_param(self.group, self.key, v)

    def _typed(self, _e=None):
        try:
            v = self._snap(float(self.sv.get()))
        except ValueError:
            v = float(self.app.cfg[self.group][self.key])
        self.pos.set(self._to_pos(v)); self.sv.set(self._fmt(v))
        if abs(v - float(self.app.cfg[self.group][self.key])) > 1e-12:
            self.app.set_param(self.group, self.key, v)

    def _checked(self):
        self.app.set_param(self.group, self.key, int(self.iv.get()))


# ====================================================================== the application
class App:
    def __init__(self, root):
        self.root = root
        self.cfg = default_config()
        self.engine = Engine(self.cfg, "usv")
        self.running, self.speed, self.batch = True, 4, False
        self.last = time.perf_counter()
        self.last_sim_dt, self.real_speed = 0.0, 0.0
        import studio_engine
        root.title(f"SAR navigation studio: dynamics, sensors, Kalman filter   [{studio_engine.BUILD}]")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{min(1600, sw - 40)}x{min(960, sh - 80)}+10+10")
        try:
            if sw < 1500 or sh < 900:
                root.state("zoomed")              # small screen: use all of it (Windows)
        except tk.TclError:
            pass
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", font=("TkDefaultFont", 9))
        st.configure("TNotebook.Tab", padding=(10, 4))
        st.configure("Panel.TFrame", background=PANEL)

        self.left = ttk.Frame(root, width=390)
        self.left.pack(side="left", fill="y", padx=(8, 4), pady=6)
        self.left.pack_propagate(False)
        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=6)
        self._build_left()
        self.status = ttk.Label(right, text="", font=("TkFixedFont", 9), anchor="w")
        self.status.pack(side="bottom", fill="x", pady=(4, 0))
        self.nb = ttk.Notebook(right)
        self.nb.pack(side="top", fill="both", expand=True)
        self._pair = None                                # view of the boat + drone of the SAME run (tabs 11, 12)
        from coop_views import CoopTopView, Coop3DView
        self.coop_types = (CoopTopView, Coop3DView)
        self.views = [DynamicsView(self, self.nb), SensorView(self, self.nb), FilterView(self, self.nb),
                      Nav3DView(self, self.nb), ModelFilterView(self, self.nb), ModelNav3DView(self, self.nb),
                      FlowFilterView(self, self.nb), FlowNav3DView(self, self.nb),
                      Compare2DView(self, self.nb), Compare3DView(self, self.nb),
                      CoopTopView(self, self.nb), Coop3DView(self, self.nb), ExperimentView(self, self.nb)]
        self.exp_view = self.views[-1]                      # the experiments are always the LAST tab
        self.nb.bind("<<NotebookTabChanged>>", self._tab_changed)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.alive = True

    # ------------------------------------------------------------ left panel
    def _build_left(self):
        L = self.left
        ttk.Label(L, text="SAR navigation studio", font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        ttk.Label(L, text="one simulation: dynamics -> sensors -> Kalman filter -> pilot.\nevery tab shows the SAME run.",
                  foreground=MUTED).pack(anchor="w", pady=(0, 4))
        f = ttk.LabelFrame(L, text="Vehicle")
        f.pack(fill="x", pady=2)
        self.veh_var = tk.StringVar(value="usv")
        ttk.Radiobutton(f, text="Boat (USV, 3-DOF)", value="usv", variable=self.veh_var,
                        command=self.on_vehicle).pack(side="left", padx=4)
        ttk.Radiobutton(f, text="Drone (6-DOF)", value="quad", variable=self.veh_var,
                        command=self.on_vehicle).pack(side="left", padx=4)
        f = ttk.LabelFrame(L, text="Run")
        f.pack(fill="x", pady=2)
        self.b_pause = ttk.Button(f, text="Pause", width=8, command=self.on_pause)
        self.b_pause.pack(side="left", padx=2, pady=3)
        ttk.Button(f, text="Restart", width=8, command=self.on_restart).pack(side="left", padx=2)
        ttk.Button(f, text="New noise", width=9, command=self.on_noise).pack(side="left", padx=2)
        ttk.Label(f, text="speed").pack(side="left", padx=(6, 1))
        self.speed_var = tk.StringVar(value="4x")
        cb = ttk.Combobox(f, textvariable=self.speed_var, values=["1x", "2x", "4x", "8x"], width=4, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: setattr(self, "speed", int(self.speed_var.get()[:-1])))
        f = ttk.LabelFrame(L, text="Scenario")
        f.pack(fill="x", pady=2)
        r1 = ttk.Frame(f); r1.pack(fill="x")
        ttk.Label(r1, text="pilot steers with:").pack(side="left", padx=2)
        self.pilot_var = tk.StringVar(value="estimate")
        r1b = ttk.Frame(f); r1b.pack(fill="x")
        for txt, val in (("NORMAL", "estimate"), ("MODEL", "model"), ("MODEL+CURRENT", "current"), ("COOP", "coop"),
                         ("TRUTH", "truth")):
            ttk.Radiobutton(r1b, text=txt, value=val, variable=self.pilot_var, command=self.on_pilot).pack(side="left")
        r2 = ttk.Frame(f); r2.pack(fill="x")
        self.env_var, self.gnss_var, self.ideal_var = tk.IntVar(value=1), tk.IntVar(value=1), tk.IntVar(value=0)
        self.cb_env = ttk.Checkbutton(r2, text="Current ON", variable=self.env_var,
                                      command=self.on_current)
        self.cb_env.pack(side="left", padx=2)
        ttk.Checkbutton(r2, text="GNSS ON", variable=self.gnss_var, command=self.on_gnss).pack(side="left", padx=6)
        ttk.Checkbutton(r2, text="ideal sensors", variable=self.ideal_var,
                        command=self.on_ideal).pack(side="left", padx=2)
        # wind model of the drone: the model as before (default) or Dryden turbulence. The same switch is the
        # check box "wind gusts: Dryden model" on the Environment page; both always show the same state.
        r2b = ttk.Frame(f); r2b.pack(fill="x", pady=(2, 0))
        ttk.Label(r2b, text="wind model (drone):").pack(side="left", padx=2)
        self.wind_model_var = tk.StringVar(value=WIND_MODELS[0])
        self.cb_wind = ttk.Combobox(r2b, textvariable=self.wind_model_var, values=list(WIND_MODELS), width=24,
                                    state="readonly")
        self.cb_wind.pack(side="left")
        self.cb_wind.bind("<<ComboboxSelected>>", lambda e: self.on_wind_model())
        self._sync_wind_model()                  # boat at start: the box is greyed out
        r3 = ttk.Frame(f); r3.pack(fill="x", pady=(1, 3))
        ttk.Label(r3, text="timed GNSS outage").pack(side="left", padx=2)
        self.out_var = tk.StringVar(value="60")
        ttk.Spinbox(r3, from_=5, to=600, increment=5, textvariable=self.out_var, width=5).pack(side="left")
        ttk.Label(r3, text="s").pack(side="left")
        ttk.Button(r3, text="Start outage", command=self.on_outage).pack(side="left", padx=6)
        # cooperative filter ON: the GNSS switch and the timed outage can act on the partner too (whole run,
        # experiments included)
        r4 = ttk.Frame(f); r4.pack(fill="x", pady=(0, 3))
        self.both_var = tk.IntVar(value=0)
        self.cb_both = ttk.Checkbutton(r4, text="partner loses GNSS too (GNSS switch, outage, experiments)",
                                       variable=self.both_var)
        self.cb_both.pack(side="left", padx=2)

        f = ttk.LabelFrame(L, text="Parameters (act at once on the running simulation)")
        f.pack(fill="both", expand=True, pady=2)
        self.pnb = ttk.Notebook(f)
        self.pnb.pack(fill="both", expand=True)
        self.pages = {}
        for name in ("Vehicle", "Environment", "Pilot", "Sensors", "Filter", "Coop"):
            pg = ttk.Frame(self.pnb)
            self.pnb.add(pg, text=name)
            self.pages[name] = pg
        self.sensor_sel = tk.StringVar(value=SENSOR_NAMES["gyro"])
        self._build_pages()
        r = ttk.Frame(L); r.pack(fill="x", pady=(2, 2))
        ttk.Button(r, text="Save settings...", command=self.on_save).pack(side="left", padx=2)
        ttk.Button(r, text="Load settings...", command=self.on_load).pack(side="left", padx=2)
        ttk.Button(r, text="All defaults", command=self.on_all_defaults).pack(side="left", padx=2)
        self.help = ttk.Label(L, text="Move the mouse over a parameter to see what it does.", wraplength=370,
                              foreground=INK, justify="left")
        self.help.pack(fill="x", pady=(4, 0))

    def _groups_of(self, page):
        v = self.engine.vehicle
        if page == "Vehicle":
            return [v]
        if page == "Environment":
            return [env_group(v)]
        if page == "Pilot":
            return [pilot_group(v)]
        if page == "Filter":
            return ["filter"]
        if page == "Coop":
            return ["radio"]
        key = {n: k for k, n in SENSOR_NAMES.items()}[self.sensor_sel.get()]
        return [key]

    def _build_pages(self):
        self.rows = []
        for name, pg in self.pages.items():
            for w in pg.winfo_children():
                w.destroy()
            body = ttk.Frame(pg)
            body.pack(fill="both", expand=True, padx=4, pady=4)
            r = 0
            if name == "Sensors":
                avail = [k for k in SENSOR_GROUPS if k != "baro" or self.engine.vehicle == "quad"]
                if {n: k for k, n in SENSOR_NAMES.items()}[self.sensor_sel.get()] not in avail:
                    self.sensor_sel.set(SENSOR_NAMES["gyro"])
                cb = ttk.Combobox(body, textvariable=self.sensor_sel, values=[SENSOR_NAMES[k] for k in avail],
                                  state="readonly", width=26)
                cb.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
                cb.bind("<<ComboboxSelected>>", lambda e: self._build_pages())
                r = 1
            for g in self._groups_of(name):
                for spec in SPEC[g]:
                    self.rows.append(ParamRow(self, body, g, spec, r))
                    r += 1
            body.columnconfigure(1, weight=1)
            ttk.Button(body, text="Defaults for this page",
                       command=lambda n=name: self.on_page_defaults(n)).grid(row=r, column=0, columnspan=3, sticky="w", pady=(8, 0))
            if name == "Environment":
                ttk.Label(body, text="The switch 'Current ON / Wind ON' (Scenario) turns it on and off.\n"
                                     "The Kalman filter never knows the current or the wind.",
                          foreground=MUTED).grid(row=r + 1, column=0, columnspan=3, sticky="w", pady=(6, 0))
            if name == "Sensors":
                ttk.Label(body, text="Sensors are shared by the boat and the drone.\nThe boat has no barometer.",
                          foreground=MUTED).grid(row=r + 1, column=0, columnspan=3, sticky="w", pady=(6, 0))
            if name == "Coop":
                ttk.Label(body, text="Radio between the vehicle chosen above and its PARTNER (the other vehicle)\n"
                                     "in the same run (Filter page: 'run the COOPERATIVE filter too').\n"
                                     "The partner flies its usual path with the pilot on TRUTH. Tabs 11, 12.",
                          foreground=MUTED).grid(row=r + 1, column=0, columnspan=3, sticky="w", pady=(6, 0))

    # ------------------------------------------------------------ cooperative tabs 11, 12 (the same run)
    def get_pair(self):
        """The boat and the drone of the CURRENT run (the vehicle chosen on the left + its partner), or None when
        the cooperative filter is off."""
        E = self.engine
        if E.partner is None:
            return None
        key = (id(E), id(E.partner), id(E.radio))
        if self._pair is None or self._pair[0] != key:
            from studio_coop import EnginePair
            self._pair = (key, EnginePair(E))
        return self._pair[1]

    def on_current(self):
        self.engine.set_current(bool(self.env_var.get()))

    def on_ideal(self):
        self.engine.set_ideal(self.ideal_var.get())

    def show_help(self, text):
        self.help["text"] = text

    # ------------------------------------------------------------ actions
    def set_param(self, group, key, value):
        self.cfg[group][key] = value
        self.engine.apply(group)
        if group == "wind" and key in ("dryden", "markov"):
            self._sync_wind_model()

    def on_wind_model(self):
        """Scenario box: wind model of the drone (random gusts as lab 2, 3 / slow sine gust / Dryden)."""
        i = WIND_MODELS.index(self.wind_model_var.get())
        self.cfg["wind"]["markov"] = int(i == 0)
        self.cfg["wind"]["dryden"] = int(i == 2)
        if self.engine.vehicle == "quad":
            self.engine.apply("wind")
        self._build_pages()                      # the check boxes on the Environment page follow

    def _sync_wind_model(self):
        w = self.cfg["wind"]
        self.wind_model_var.set(WIND_MODELS[2 if w.get("dryden", 0) else (0 if w.get("markov", 0) else 1)])
        try:
            self.cb_wind.configure(state="readonly" if self.engine.vehicle == "quad" else "disabled")
        except Exception:
            pass

    def on_page_defaults(self, page):
        for g in self._groups_of(page):
            self.cfg[g] = copy.deepcopy(CONFIG_DEFAULTS[g])
            self.engine.apply(g)
        self._build_pages()
        self._sync_wind_model()

    def on_all_defaults(self):
        for g in CONFIG_DEFAULTS:
            self.cfg[g] = copy.deepcopy(CONFIG_DEFAULTS[g])
        self.engine.apply_all()
        self._build_pages()
        self._sync_wind_model()

    def on_save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("settings", "*.json")])
        if path:
            save_config(self.cfg, path)

    def on_load(self):
        path = filedialog.askopenfilename(filetypes=[("settings", "*.json")])
        if not path:
            return
        new = load_config(path)
        for g in new:
            self.cfg[g] = new[g]
        self.engine.apply_all()
        self._build_pages()
        self._sync_wind_model()

    def on_vehicle(self):
        self.engine.set_vehicle(self.veh_var.get())
        self.cb_env["text"] = "Current ON" if self.engine.vehicle == "usv" else "Wind ON"
        self._sync_switches()
        self._build_pages()
        self._rebuilt()

    def _sync_switches(self):
        W = self.engine.W
        self._sync_wind_model()
        self.pilot_var.set(self.engine.pilot_choice())
        self.env_var.set(int(W.current_on))
        self.gnss_var.set(int(W.gnss_on))
        self.ideal_var.set(int(self.engine.ideal))
        try:                                           # the box needs a partner (cooperative filter ON)
            self.cb_both.configure(state="normal" if self.engine.partner is not None else "disabled")
        except Exception:
            pass


    def _rebuilt(self):
        for v in self.views:
            v.on_engine_rebuilt()

    def on_pilot(self):
        self.engine.set_pilot(self.pilot_var.get())
        self.pilot_var.set(self.engine.pilot_choice())        # no model-based filter -> back to FILTER

    def on_pause(self):
        self.running = not self.running
        self.b_pause["text"] = "Pause" if self.running else "Resume"

    def on_restart(self):
        self.engine.reset()
        self.running = True
        self.b_pause["text"] = "Pause"
        self._sync_switches()
        self._rebuilt()

    def on_noise(self):
        self.engine.reset(new_seed=self.engine.seed + 1)
        self._sync_switches()
        self._rebuilt()

    def gnss_who(self):
        """"both" when the box 'partner loses GNSS too' is ticked and the run has a partner, else "own"."""
        return "both" if (self.both_var.get() and self.engine.partner is not None) else "own"

    def on_gnss(self):
        self.engine.set_gnss(bool(self.gnss_var.get()), self.gnss_who())

    def on_outage(self):
        try:
            d = float(self.out_var.get())
        except ValueError:
            return
        self.engine.start_outage(d, self.gnss_who())
        self.gnss_var.set(0)

    def pause_for_batch(self, on):
        self.batch = on

    def _tab_changed(self, _e=None):
        v = self.current_view()
        if isinstance(v, BlitView):
            v.need_full = True

    def current_view(self):
        try:
            return self.views[self.nb.index(self.nb.select())]
        except (tk.TclError, IndexError):
            return self.views[0]

    def quit(self):
        self.alive = False
        self.exp_view.shutdown()
        self.root.quit()
        self.root.destroy()

    # ------------------------------------------------------------ main loop
    def step(self, dt_override=None):
        now = time.perf_counter()
        # a window tick simulates speed x the real time since the last tick. That time is capped at 0.25 s (before
        # 0.1 s): with the cap at 0.1 s a slow tick limited the run to about 2-4x whatever the speed setting.
        dt = dt_override if dt_override is not None else min(now - self.last, 0.25)
        self.last = now
        v = self.current_view()
        sim_dt = dt * self.speed if (self.running and not self.batch and self.engine.fail is None) else 0.0
        if sim_dt > 0:
            self.engine.advance(sim_dt)
        self.last_sim_dt = sim_dt
        self.real_speed = 0.8 * self.real_speed + 0.2 * (sim_dt / max(dt, 1e-3))
        if bool(self.gnss_var.get()) != self.engine.W.gnss_on:          # a timed outage ended
            self.gnss_var.set(int(self.engine.W.gnss_on))
        v.frame()
        self.exp_view.poll()
        s = self.engine.summary()
        W = self.engine.W
        self.status["text"] = (f" t = {s['t']:7.1f} s  (x{self.real_speed:3.1f})   |  "
                               f"{'BOAT' if self.engine.vehicle == 'usv' else 'DRONE'}  |  GNSS {'ON ' if W.gnss_on else 'OFF'}  |  "
                               f"pilot: {dict(estimate='NORMAL', model='MODEL', current='MODEL+CUR', coop='COOP', truth='TRUTH')[self.engine.pilot_choice()]}  |  "
                               f"{s['kind']}, {s['cpu']:.0f} us/step  |  "
                               f"error: normal {s['err']:6.2f} m (2DRMS {s['drms2']:6.2f})"
                               + (f", model {self.engine.summary('model')['err']:6.2f}" if self.engine.has_model else "")
                               + (f", +current {self.engine.summary('current')['err']:6.2f}" if self.engine.has_flow else "")
                               + (f", coop {self.engine.summary('coop')['err']:6.2f}" if self.engine.has_coop else "")
                               + " m"
                               + (f"  |  partner ({self.engine.partner_name()}): GNSS "
                                  f"{'ON' if self.engine.partner.W.gnss_on else 'OFF'}, coop "
                                  f"{self.engine.partner.summary('coop')['err']:5.2f} m" if self.engine.partner else "")
                               + "  |  "
                               f"distance from path: true {s['xte']:5.1f} m, pilot thinks {s['xte_est']:5.1f} m"
                               + ("   |  EXPERIMENT RUNNING (live run paused)" if self.batch else "")

                               + (f"   |  {self.engine.fail}" if self.engine.fail else ""))

    def loop(self):
        if not self.alive:
            return
        t0 = time.perf_counter()
        try:
            self.step()
        except tk.TclError:
            return
        wait = max(5, int(33 - (time.perf_counter() - t0) * 1000))
        self.root.after(wait, self.loop)

    def run(self):
        self.root.after(100, self.loop)
        self.root.mainloop()


# ====================================================================== self-test
def selftest():
    root = tk.Tk()
    app = App(root)
    root.update()
    out = {}

    def frames(n, dt=0.1):
        t0 = time.perf_counter()
        for _ in range(n):
            app.step(dt_override=dt)
            root.update()
        return (time.perf_counter() - t0) / n * 1000

    def tab(i):
        app.nb.select(i); root.update(); frames(2)

    for i in range(12):
        tab(i)
        out[f"tab{i + 1} boat"] = frames(25)
    print("frame time [ms]:", {k: round(v, 1) for k, v in out.items()})
    # linkage: a dynamics parameter changes the motion seen by every tab
    E = app.engine
    x0 = E.W.x.copy()
    app.set_param("usv", "Tmax", 15.0)
    app.set_param("current", "speed", 0.8)
    frames(100)
    print("boat after Tmax 15 N + current 0.8 m/s: speed", round(float(np.hypot(*E.ground_velocity())), 2),
          "m/s,  thrust limit seen by model", E.W.usv.p.T_max_fwd, ", pilot model is same object:", E.W.pilot.usv is E.W.usv)
    app.on_page_defaults("Vehicle"); app.on_page_defaults("Environment")
    # sensor change reaches sensors and filter
    app.set_param("gyro", "b0", 0.5)
    print("gyro b0 sensor / filter [deg/s]:", round(E.W.suite["gyro"].bias.b0 / DEG, 3), round(E.W.settings.gyro_b0 / DEG, 3))
    app.set_param("filter", "knows_sensors", 0)
    print("knows_sensors off -> filter b0:", round(E.W.settings.gyro_b0 / DEG, 3))
    app.on_page_defaults("Sensors"); app.on_page_defaults("Filter")
    # outage on the boat, pictures of every tab
    frames(200)
    app.out_var.set("90"); app.on_outage()
    frames(500)
    for i, v in enumerate(app.views[:12]):
        tab(i); frames(3); v.snapshot(f"studio_tab{i + 1}_boat.png")
    app.views[1].key_var.set("GNSS position"); app.views[1].select(); frames(3)
    app.views[1].snapshot("studio_tab2_gnss.png")
    # drone
    app.veh_var.set("quad"); app.on_vehicle()
    for i in range(12):
        tab(i)
        out[f"tab{i + 1} drone"] = frames(20)
    print("frame time [ms]:", {k: round(v, 1) for k, v in out.items() if "drone" in k})
    frames(400)
    app.engine.W.set_gnss(False)
    frames(250)
    for i, v in enumerate(app.views[:12]):
        tab(i); frames(3); v.snapshot(f"studio_tab{i + 1}_drone.png")
    app.set_param("quad", "m", 3.2); frames(100)
    print("drone mass 3.2 kg:", app.engine.fail)
    app.on_restart(); app.on_page_defaults("Vehicle")
    print("restart: t =", app.engine.W.t, " fail =", app.engine.fail)
    # parameter rows: slider callback and typed value
    row = [r for r in app.rows if r.group == "quad" and r.key == "rmax"][0]
    row.sv.set("9500"); row._typed()
    print("typed r_max 9500 ->", app.cfg["quad"]["rmax"], app.engine.W.quad.p.r_max)
    row._moved(str(8000.0)); print("slider r_max 8000 ->", app.cfg["quad"]["rmax"])
    lr = [r for r in app.rows if r.key == "q_scale"]
    app.pnb.select(4); root.update()
    # experiments tab (short)
    ev = app.exp_view
    tab(12)
    ev.v_dur.set("10, 20"); ev.v_seeds.set(1); ev.v_after.set("10")
    ev.run()
    t0 = time.time()
    while ev.thread is not None and time.time() - t0 < 1500:
        frames(1, dt=0.04)
        time.sleep(0.05)
    print("experiment:", ev.status["text"])
    root.update()
    ev.fig.savefig("studio_tab13_drone.png", dpi=80)
    # filter form: ESKF / EKF switch (applies at Restart)
    for veh in ("usv", "quad"):
        app.veh_var.set(veh); app.on_vehicle()
        for e in (1, 0):
            app.set_param("filter", "eskf", e); app.on_restart(); tab(2); frames(40)
            print("filter form", veh, e, "->", app.engine.filter_name(), "| status:", app.status["text"].split("|")[3].strip())
    # model-based filter in the main run: on/off, model error, pilot on the model-based estimate
    app.veh_var.set("usv"); app.on_vehicle()
    app.set_param("filter", "model_on", 1); app.on_restart()
    app.pilot_var.set("current"); app.on_pilot()
    app.set_param("filter", "model_cal", 5.0)
    print("calibration 5 % ->", app.engine.W.aid_used.calib, app.engine.W.kfc.aid.calib)
    frames(200, dt=0.1)
    print("filters:", type(app.engine.W.kfm).__name__, type(app.engine.W.kfc).__name__, "| pilot:", app.engine.pilot_choice(),
          "| summary:", {k: round(v, 2) for k, v in app.engine.summary().items() if k.endswith("_m")})
    app.out_var.set("90"); app.on_outage(); frames(400, dt=0.1)
    for i in range(4, 12):
        tab(i); frames(3); app.views[i].snapshot(f"studio_tab{i + 1}_model_boat.png")
    app.veh_var.set("quad"); app.on_vehicle(); frames(300, dt=0.1)
    app.engine.W.start_timed_outage(60); frames(300, dt=0.1)
    for i in range(4, 12):
        tab(i); frames(3); app.views[i].snapshot(f"studio_tab{i + 1}_model_drone.png")
    ev = app.exp_view; tab(12)
    ev.v_dur.set("0, 20, 40"); ev.v_seeds.set(2); ev.v_after.set("15"); ev.run()
    t0 = time.time()
    while ev.thread is not None and time.time() - t0 < 600:
        frames(1, dt=0.04); time.sleep(0.05)
    print("experiment with model:", ev.status["text"])
    ev.fig.savefig("studio_tab11_model_drone.png", dpi=80)
    app.set_param("filter", "model_on", 0); app.on_restart()
    print("model off ->", type(app.engine.W).__name__, "| pilot:", app.engine.pilot_choice())
    for i in range(4, 12):
        tab(i); frames(5)
    app.views[8].snapshot("studio_tab9_model_off.png")
    app.on_page_defaults("Filter"); app.on_restart()
    try:
        import subprocess
        subprocess.run(["import", "-window", "root", "studio_window.png"], check=False, timeout=20)
    except Exception:
        pass
    app.quit()
    print("all checks done")


if __name__ == "__main__":
    mp.freeze_support()
    if "--selftest" in sys.argv:
        selftest()
    else:
        root = tk.Tk()
        App(root).run()
