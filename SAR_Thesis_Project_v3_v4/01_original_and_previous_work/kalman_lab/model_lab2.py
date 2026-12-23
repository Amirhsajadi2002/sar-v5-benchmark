"""
model_lab2.py -- Second model lab (separate from the main studio).

    python model_lab2.py                 interactive window (Tk)
    python model_lab2.py --shot out.png  [--vehicle quad --arch B --flow 1 --sea Off --t 300 --outage 120 --tout 180]
                                         headless picture of the same views (no window)

What you see
    left  : top view (East to the right, North up): true path (black), the three filters, 2DRMS circles,
            true current / wind (black arrow) and the purple estimate (purple arrow)
    right : 3-D view: the vehicles and their paths (true vehicle drawn with its attitude)
    bottom: one time chart (choose with the buttons on the left)

Filters
    blue   normal GNSS/INS EKF (red when GNSS is off)
    green  model-based, no current / wind
    purple model-based + current / wind
    architecture A = Hegrenaes (IMU predicts, model = velocity pseudo-measurement, adaptive R_model)
    architecture B = Ko        (model predicts, IMU = measurement of the model)
Files needed in the same folder: usv_3dof.py, quadrotor_6dof.py, controllers.py, environment.py, sensors.py,
nav_filter.py, filter_world.py, model_nav.py, ko_quad.py, waves.py, m2_filters.py, m2_world.py
"""
import argparse
import sys
import time

import numpy as np
import matplotlib

from m2_world import M2World, FILTERS
from m2_filters import M2Settings
from waves import SEA_STATES
from filter_world import USV_WP, QUAD_WP
from quadrotor_6dof import quat_to_rot

COL = {"truth": "black", "normal": "#1f5fd6", "green": "#1a9e3a", "purple": "#8e2bbf", "gnss_off": "#d62728",
       "outage": "#f6c9d6"}
NAMES = {"normal": "normal EKF", "green": "model (no current)", "purple": "model + current"}
CHARTS = ("Position error", "Velocity error", "Current / wind", "Model trust (R)", "Model residual")


def filter_names(vehicle, arch):
    flow = "current" if vehicle == "usv" else "wind"
    tag = "A Hegrenaes+adaptive" if arch == "A" else "B Ko"
    return {"normal": "normal EKF", "green": f"{tag}", "purple": f"{tag} + {flow}"}


class LabFigure:
    """All drawing, independent of Tk (so a headless screenshot draws the same thing)."""

    def __init__(self, fig):
        self.fig = fig
        gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], width_ratios=[1.0, 1.15], hspace=0.28, wspace=0.12,
                              left=0.06, right=0.98, top=0.95, bottom=0.07)
        self.ax2 = fig.add_subplot(gs[0, 0])
        self.ax3 = fig.add_subplot(gs[0, 1], projection="3d")
        self.axt = fig.add_subplot(gs[1, :])
        self.chart = CHARTS[0]
        self.follow = True
        self.view_win = 120.0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _wp(world):
        return np.asarray(USV_WP if world.vehicle == "usv" else QUAD_WP, float)

    def draw(self, world):
        self.draw_top(world)
        self.draw_3d(world)
        self.draw_chart(world)

    # ------------------------------------------------------------------ top view
    def draw_top(self, w):
        ax = self.ax2
        ax.clear()
        names = filter_names(w.vehicle, w.arch)
        wp = self._wp(w)
        ax.plot(wp[:, 1], wp[:, 0], color="0.75", lw=1, ls="--", zorder=1)
        tr = np.asarray(w.trail) if w.trail else None
        if tr is not None and len(tr):
            ax.plot(tr[:, 2], tr[:, 1], color=COL["truth"], lw=1.6, label="true", zorder=5)
            g = tr[:, -1] > 0.5
            for i, k in enumerate(FILTERS):
                N, E = tr[:, 4 + 3 * i], tr[:, 5 + 3 * i]
                if k == "normal":
                    Eon, Eoff = np.where(g, E, np.nan), np.where(~g, E, np.nan)
                    ax.plot(Eon, np.where(g, N, np.nan), color=COL[k], lw=1.2, label=names[k], zorder=4)
                    ax.plot(Eoff, np.where(~g, N, np.nan), color=COL["gnss_off"], lw=1.2, zorder=4,
                            label="normal EKF, GNSS off" if (~g).any() else None)
                else:
                    ax.plot(E, N, color=COL[k], lw=1.2, label=names[k], zorder=4)
        # current estimates and 2DRMS circles
        if all(k.ready for k in w.kf.values()):
            th = np.linspace(0, 2 * np.pi, 60)
            for k in FILTERS:
                p, v, psi, s2 = w.est(k)
                ax.plot(p[1] + s2 * np.cos(th), p[0] + s2 * np.sin(th), color=COL[k], lw=0.8, ls=":", zorder=3)
                ax.plot(p[1], p[0], "o" if k == "normal" else ("s" if k == "green" else "D"), ms=5,
                        color=COL[k] if (k != "normal" or w.gnss_on) else COL["gnss_off"], zorder=6)
        tp = w.true_pos()
        ax.plot(tp[1], tp[0], marker=(3, 0, -np.degrees(self._heading(w))), ms=11, color="k", zorder=7)
        # flow arrows (true and purple estimate), drawn at the corner of the view
        if self.follow:
            c = tp[:2]
            ax.set_xlim(c[1] - self.view_win, c[1] + self.view_win)
            ax.set_ylim(c[0] - self.view_win, c[0] + self.view_win)
        else:
            lo, hi = wp.min(0) - 40, wp.max(0) + 40
            ax.set_xlim(lo[1], hi[1]); ax.set_ylim(lo[0], hi[0])
        ax.set_aspect("equal", adjustable="box")
        xl, yl = ax.get_xlim(), ax.get_ylim()
        base = np.array([xl[0] + 0.15 * (xl[1] - xl[0]), yl[0] + 0.15 * (yl[1] - yl[0])])
        scale = 0.10 * (xl[1] - xl[0]) / (0.5 if w.vehicle == "usv" else 6.0)
        fl = w.true_flow()
        if all(k.ready for k in w.kf.values()):
            fe, _ = w.flow_est()
            ax.annotate("", xy=base + scale * np.array([fe[1], fe[0]]), xytext=base,
                        arrowprops=dict(arrowstyle="->", color=COL["purple"], lw=2))
        ax.annotate("", xy=base + scale * np.array([fl[1], fl[0]]), xytext=base,
                    arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
        ax.text(base[0], base[1] - 0.10 * (yl[1] - yl[0]),
                f"{'current' if w.vehicle == 'usv' else 'wind'}: true {np.hypot(*fl):.2f} m/s (black), "
                f"purple est. (purple)", fontsize=7, ha="left")
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        sea = f", waves {w.sea}" if w.vehicle == "usv" else ""
        learn = "   (filters learning)" if w.t < w.ready_t else "   (filters ready)"
        ax.set_title(f"Top view   t = {w.t:5.0f} s   GNSS {'ON' if w.gnss_on else 'OFF'}{sea}{learn}", fontsize=9,
                     color="k" if w.gnss_on else COL["gnss_off"])
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)
        ax.grid(alpha=0.3)

    @staticmethod
    def _heading(w):
        if w.vehicle == "usv":
            return w.x[2]
        R = quat_to_rot(w.x[6:10])
        return np.arctan2(R[1, 0], R[0, 0])

    # ------------------------------------------------------------------ 3-D view
    def draw_3d(self, w):
        ax = self.ax3
        ax.clear()
        names = filter_names(w.vehicle, w.arch)
        tr = np.asarray(w.trail) if w.trail else None
        boat = w.vehicle == "usv"
        tp = w.true_pos()
        r = (25.0 if boat else 40.0) if self.follow else 250.0
        c = tp if self.follow else np.r_[self._wp(w).mean(0)[:2], tp[2]]
        zlo, zhi = (-5.0, 5.0) if boat else (-c[2] - r / 2, -c[2] + r / 2)

        def clip(N, E, U):
            # matplotlib does not clip 3-D lines: hide the parts outside the box
            out = (np.abs(N - c[0]) > r) | (np.abs(E - c[1]) > r) | (U < zlo) | (U > zhi)
            return np.where(out, np.nan, N), np.where(out, np.nan, E), np.where(out, np.nan, U)
        if tr is not None and len(tr):
            n = len(tr)
            sel = slice(max(0, n - 600), n)
            t3 = tr[sel]
            N, E, U = clip(t3[:, 1], t3[:, 2], -t3[:, 3])
            ax.plot(E, N, U, color="k", lw=1.4)
            for i, k in enumerate(FILTERS):
                N, E, U = clip(t3[:, 4 + 3 * i], t3[:, 5 + 3 * i], -t3[:, 6 + 3 * i])
                ax.plot(E, N, U, color=COL[k], lw=1.0)
        # vehicle glyphs
        if boat:
            self._boat(ax, w.x[0], w.x[1], w.x[2], 0.0, "k", 6.0)
            if all(k.ready for k in w.kf.values()):
                for k in FILTERS:
                    p, v, psi, _ = w.est(k)
                    if max(abs(p[0] - c[0]), abs(p[1] - c[1])) < r:
                        self._boat(ax, p[0], p[1], psi, 0.0, COL[k], 6.0)
        else:
            self._quad(ax, w.x[0:3], quat_to_rot(w.x[6:10]), "k", 6.0)
            if all(k.ready for k in w.kf.values()):
                for k in FILTERS:
                    kf = w.kf[k]
                    q = kf.q if hasattr(kf, "q") else None
                    p, v, psi, _ = w.est(k)
                    if q is not None and max(abs(p[0] - c[0]), abs(p[1] - c[1])) < r:
                        q = np.asarray(q) / np.linalg.norm(q)
                        self._quad(ax, p, quat_to_rot(q), COL[k], 6.0)
        ax.set_xlim(c[1] - r, c[1] + r); ax.set_ylim(c[0] - r, c[0] + r)
        ax.set_zlim(zlo, zhi)
        ax.set_xlabel("East", fontsize=7); ax.set_ylabel("North", fontsize=7); ax.set_zlabel("Up", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_title("3-D view (black = true vehicle; colours = what each filter thinks)", fontsize=9)

    @staticmethod
    def _boat(ax, N, E, psi, z, col, L):
        hull = np.array([[1.0, 0.0], [0.4, 0.35], [-1.0, 0.35], [-1.0, -0.35], [0.4, -0.35], [1.0, 0.0]]) * L / 2
        c, s = np.cos(psi), np.sin(psi)
        Rm = np.array([[c, -s], [s, c]])
        h = hull @ Rm.T + np.array([N, E])
        ax.plot(h[:, 1], h[:, 0], np.full(len(h), z), color=col, lw=1.8)
        ax.plot([E], [N], [z + 0.6], marker="o", ms=3, color=col)

    @staticmethod
    def _quad(ax, p, R, col, L):
        arm = L / 2
        tips = np.array([[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]]) * arm / np.sqrt(2)
        P = (R @ tips.T).T + p
        for a, b in ((0, 1), (2, 3)):
            ax.plot([P[a, 1], P[b, 1]], [P[a, 0], P[b, 0]], [-P[a, 2], -P[b, 2]], color=col, lw=1.6)
        nose = R @ np.array([arm * 1.2, 0, 0]) + p
        ax.plot([p[1], nose[1]], [p[0], nose[0]], [-p[2], -nose[2]], color=col, lw=2.2)
        th = np.linspace(0, 2 * np.pi, 16)
        for tp in P:
            ring = np.c_[0.35 * arm * np.cos(th), 0.35 * arm * np.sin(th), np.zeros_like(th)]
            ring = (R @ ring.T).T + tp
            ax.plot(ring[:, 1], ring[:, 0], -ring[:, 2], color=col, lw=0.8)

    # ------------------------------------------------------------------ bottom chart
    def draw_chart(self, w, window=400.0):
        ax = self.axt
        ax.clear()
        a = w.arrays()
        if len(a["t"]) < 2:
            return
        t = a["t"]
        sel = t >= t[-1] - window
        t = t[sel]
        g = a["gnss"][sel]
        # shade outages
        off = g < 0.5
        if off.any():
            edges = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
            for s0, s1 in zip(edges[::2], edges[1::2]):
                ax.axvspan(t[s0], t[min(s1, len(t) - 1)], color=COL["outage"], alpha=0.7, lw=0)
        names = filter_names(w.vehicle, w.arch)
        ch = self.chart
        if ch == "Position error":
            for k in FILTERS:
                ax.plot(t, a[f"{k}_err"][sel], color=COL[k], lw=1.2, label=names[k])
                ax.plot(t, a[f"{k}_s2d"][sel], color=COL[k], lw=0.8, ls=":")
            ax.set_ylabel("horizontal error [m]\n(dotted = 2DRMS)")
        elif ch == "Velocity error":
            for k in FILTERS:
                ax.plot(t, a[f"{k}_verr"][sel], color=COL[k], lw=1.2, label=names[k])
            ax.set_ylabel("|velocity error| [m/s]")
        elif ch == "Current / wind":
            ax.plot(t, a["flowN"][sel], color="k", lw=1.4, label="true N")
            ax.plot(t, a["flowE"][sel], color="0.5", lw=1.4, label="true E")
            for comp, ls in (("N", "-"), ("E", "--")):
                f, s = a[f"purple_f{comp}"][sel], a[f"purple_sf{comp}"][sel]
                ax.plot(t, f, color=COL["purple"], lw=1.2, ls=ls, label=f"purple {comp}")
                ax.fill_between(t, f - 2 * s, f + 2 * s, color=COL["purple"], alpha=0.12, lw=0)
            ax.set_ylabel(("current" if w.vehicle == "usv" else "wind") + " [m/s]")
        elif ch == "Model trust (R)":
            for k in ("green", "purple"):
                ax.plot(t, a[f"{k}_rN"][sel], color=COL[k], lw=1.2, label=f"{names[k]}  sqrt(R) N")
                ax.plot(t, a[f"{k}_rE"][sel], color=COL[k], lw=1.0, ls="--", label="E")
            ax.axhline(w.cfg.sigma_base if w.arch == "A" else np.nan, color="0.4", lw=0.8, ls=":")
            ax.set_ylabel("model noise std [m/s]" if w.arch == "A" else "accel. noise std [m/s2]")
        elif ch == "Model residual":
            for k in ("green", "purple"):
                ax.plot(t, a[f"{k}_yN"][sel], color=COL[k], lw=1.0, label=f"{names[k]} N")
                ax.plot(t, a[f"{k}_yE"][sel], color=COL[k], lw=0.8, ls="--", label="E")
            ax.set_ylabel("model - filter [m/s]" if w.arch == "A" else "accel. meas - model [m/s2]")
        ax.set_xlabel("time [s]   (pink = GNSS off)")
        ax.set_title(ch, fontsize=9)
        ax.legend(loc="upper left", fontsize=7, ncol=3, framealpha=0.85)
        ax.grid(alpha=0.3)


def info_text(w):
    names = filter_names(w.vehicle, w.arch)
    lines = [f"t = {w.t:6.1f} s    GNSS {'ON' if w.gnss_on else 'OFF'}"
             + (f"  (back at {w.outage_end:.0f} s)" if w.outage_end else "")
             + ("" if w.t >= w.ready_t else f"    !! filters still LEARNING (biases, current / wind): "
                                            f"start an outage after t = {w.ready_t:.0f} s")]
    early = [o for o in w.outages if o["start"] < w.ready_t]
    if early:
        lines.append("!! an outage started before the filters had learned: that result is not a fair test")
    if not all(k.ready for k in w.kf.values()):
        return "\n".join(lines + ["filters starting ..."])
    a = w.arrays()
    for k in FILTERS:
        lines.append(f"{names[k]:28s} err {a[f'{k}_err'][-1]:7.1f} m  2DRMS {a[f'{k}_s2d'][-1]:6.1f} m")
    fl = w.true_flow(); fe, sf = w.flow_est()
    lines.append(f"{'current' if w.vehicle == 'usv' else 'wind'} true ({fl[0]:+.2f}, {fl[1]:+.2f})  "
                 f"purple ({fe[0]:+.2f}, {fe[1]:+.2f}) +- {2 * sf.max():.2f} m/s")
    if hasattr(w.field, "change"):
        ch = w.field.change(w.t); d = w.field.delta
        lines.append(f"flow change in outage: ({d[0]:+.2f}, {d[1]:+.2f}) m/s, "
                     + ("waiting for a GNSS loss" if w.field.t_on is None else
                        f"starts at t = {w.field.t_on:.0f} s" if w.t < w.field.t_on else
                        f"ACTIVE since t = {w.field.t_on:.0f} s, now ({ch[0]:+.2f}, {ch[1]:+.2f})"))
    if w.vehicle == "quad" and w.flow_on:
        lines.append("wind gusts: " + ("Dryden (MIL-F-8785C)" if w.gust == "dryden" else "Gauss-Markov 15 %, 10 s (default)"))
    if w.arch == "A":
        rg = np.sqrt(np.diag(w.kf['green'].trust.R())); rp = np.sqrt(np.diag(w.kf['purple'].trust.R()))
        lines.append(f"sqrt(R_model) green ({rg[0]:.2f}, {rg[1]:.2f})  purple ({rp[0]:.2f}, {rp[1]:.2f}) m/s"
                     + ("   [frozen]" if not w.gnss_on else ""))
    elif w.vehicle == "quad":
        cp = np.sqrt(w.cfg.alpha * w.kf['purple'].trust.C)
        lines.append(f"sigma_b = sqrt(alpha C_v) purple ({cp[0]:.2f}, {cp[1]:.2f}) m/s"
                     + ("   [frozen, grows 2DRMS]" if not w.gnss_on else ""))
    for s, e, mx, fin in w.outage_table()[-3:]:
        lines.append(f"outage {s:5.0f}-{'now' if e is None else f'{e:.0f}'} s  max err: "
                     + "  ".join(f"{k[0].upper()} {mx[k]:6.1f}" for k in FILTERS))
    rt = sum(w.cpu.values()) + w.cpu_truth
    if rt > 0 and w.t > 0:
        lines.append(f"cpu per sim second: {rt / w.t:.2f} s")
    return "\n".join(lines)


# ============================================================================ Tk application
def run_app():
    import tkinter as tk
    from tkinter import ttk, filedialog
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title("Model lab 2 - Hegrenaes (A) and Ko (B), with current / wind estimation   [11 Nov 2026, version 4]")
    state = {"world": None, "running": True, "speed": 2.0, "last_draw": 0.0}

    var = {k: tk.StringVar(value=v) for k, v in
           (("vehicle", "usv"), ("arch", "A"), ("sea", "Off"), ("eps", "10"), ("pilot", "truth"),
            ("chart", CHARTS[0]), ("seed", "1"), ("gust", "Gauss-Markov"))}
    flow_on = tk.BooleanVar(value=True)
    deadzone = tk.BooleanVar(value=False)
    merr = tk.BooleanVar(value=True)
    adaptive = tk.BooleanVar(value=True)
    follow = tk.BooleanVar(value=True)

    try:                                           # start maximised (Windows: 'zoomed'; Linux: -zoomed)
        root.state("zoomed")
    except tk.TclError:
        try:
            root.attributes("-zoomed", True)
        except tk.TclError:
            pass
    # ---- left: scrollable control panel (all options reachable on any screen height)
    side = ttk.Frame(root)
    side.pack(side=tk.LEFT, fill=tk.Y)
    sc = tk.Canvas(side, width=225, highlightthickness=0)
    sb = ttk.Scrollbar(side, orient=tk.VERTICAL, command=sc.yview)
    sc.configure(yscrollcommand=sb.set)
    sb.pack(side=tk.RIGHT, fill=tk.Y)
    sc.pack(side=tk.LEFT, fill=tk.Y, expand=True)
    left = ttk.Frame(sc, padding=3)
    sc.create_window((0, 0), window=left, anchor="nw")
    left.bind("<Configure>", lambda e: (sc.configure(scrollregion=sc.bbox("all")),
                                        sc.configure(width=left.winfo_reqwidth())))

    def _wheel(e):
        if getattr(e, "num", None) == 4 or getattr(e, "delta", 0) > 0:
            sc.yview_scroll(-2, "units")
        else:
            sc.yview_scroll(2, "units")
    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        sc.bind_all(seq, lambda e: _wheel(e) if str(e.widget).startswith(str(side)) else None)
    # ---- right: info line at the bottom first (so it is never pushed off), then the figure
    info = tk.Label(root, font=("Courier", 9), justify=tk.LEFT, anchor="w")
    info.pack(side=tk.BOTTOM, fill=tk.X)
    fig = Figure(figsize=(11, 7), dpi=90)
    lab = LabFigure(fig)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    cfgs = {"usv": M2Settings("usv"), "quad": M2Settings("quad")}

    def cfg():
        return cfgs[var["vehicle"].get()]

    def new_world(*_):
        c = cfg()
        c.deadzone, c.merr_state, c.adaptive = deadzone.get(), merr.get(), adaptive.get()
        c.merr_ko = merr.get() and var["vehicle"].get() == "usv"      # b in B: boat only (it hurts the drone)
        state["world"] = M2World(vehicle=var["vehicle"].get(), arch=var["arch"].get(), seed=int(var["seed"].get()),
                                 flow_on=flow_on.get(), sea=var["sea"].get(), model_error=float(var["eps"].get()) / 100,
                                 pilot=var["pilot"].get(), cfg=c, wind_speed=env["wind"].get(),
                                 drone_speed=env["speed"].get(), current_speed=env["current"].get(),
                                 gust="dryden" if var["gust"].get() == "Dryden" else "markov",
                                 flow_step=env["step"].get() / 100.0, flow_step_turn=env["turn"].get())
        sync_sliders()
        redraw(force=True)

    def group(title):
        f = ttk.LabelFrame(left, text=title, padding=2)
        f.pack(fill=tk.X, pady=1)
        return f

    f = group("Vehicle (restarts)")
    for v, t in (("usv", "Boat"), ("quad", "Drone (Ko 2019)")):
        ttk.Radiobutton(f, text=t, value=v, variable=var["vehicle"], command=new_world).pack(anchor="w")
    f = group("Architecture (restarts)")
    for v, t in (("A", "A: Hegrenaes + adaptive R"), ("B", "B: Ko (model predicts)")):
        ttk.Radiobutton(f, text=t, value=v, variable=var["arch"], command=new_world).pack(anchor="w")
    merr_cb = ttk.Checkbutton(f, text="purple: + model-error state b\n(Hegrenaes eq. 15, 17;\nnot for B drone)",
                              variable=merr, command=new_world)
    merr_cb.pack(anchor="w")
    f = group("Environment (restarts)")
    ttk.Checkbutton(f, text="Current (boat) / wind (drone)", variable=flow_on, command=new_world).pack(anchor="w")
    ttk.Label(f, text="Waves (boat):").pack(anchor="w")
    ttk.OptionMenu(f, var["sea"], "Off", *SEA_STATES.keys(), command=lambda *_: new_world()).pack(anchor="w")
    env = {}
    for key, lab_, lo, hi, res, v0 in (("wind", "wind at 10 m [m/s] (drone)", 0.0, 8.0, 0.5, 3.0),
                                       ("speed", "drone speed [m/s]", 3.0, 14.0, 1.0, 10.0),
                                       ("current", "mean current [m/s] (boat)", 0.0, 0.8, 0.05, 0.3)):
        ttk.Label(f, text=lab_).pack(anchor="w")
        s_ = tk.Scale(f, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL, length=165, width=10, sliderlength=18)
        s_.set(v0); s_.pack(anchor="w")
        s_.bind("<ButtonRelease-1>", lambda e: new_world())
        env[key] = s_
    ttk.Label(f, text="Wind gust model (drone):").pack(anchor="w")
    ttk.OptionMenu(f, var["gust"], "Gauss-Markov", "Gauss-Markov", "Dryden", command=lambda *_: new_world()).pack(anchor="w")
    # test of "the current / wind stays the same during the outage": it changes 10 s after the GNSS loss
    for key, lab_, lo, hi, res, v0 in (("step", "current / wind CHANGE in outage\n[% of mean] (0 = none)", 0.0, 100.0, 5.0, 0.0),
                                       ("turn", "direction of the change [deg]\n(0 stronger, 180 weaker, 90 turns)", 0.0, 315.0, 45.0, 0.0)):
        ttk.Label(f, text=lab_).pack(anchor="w")
        s_ = tk.Scale(f, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL, length=165, width=10, sliderlength=18)
        s_.set(v0); s_.pack(anchor="w")
        s_.bind("<ButtonRelease-1>", lambda e: new_world())
        env[key] = s_
    ttk.Label(f, text="True model error [%]:").pack(anchor="w")
    ttk.OptionMenu(f, var["eps"], "10", "0", "5", "10", "20", command=lambda *_: new_world()).pack(anchor="w")
    ttk.Label(f, text="Seed:").pack(anchor="w")
    ttk.OptionMenu(f, var["seed"], "1", "1", "2", "3", "4", "5", command=lambda *_: new_world()).pack(anchor="w")

    f = group("GNSS")
    gbtn = [ttk.Button(f, text="GNSS ON / OFF", command=lambda: state["world"].set_gnss(not state["world"].gnss_on))]
    gbtn[0].pack(fill=tk.X)
    for d in (60, 120):
        b_ = ttk.Button(f, text=f"Outage {d} s", command=lambda d=d: state["world"].start_timed_outage(d))
        b_.pack(fill=tk.X); gbtn.append(b_)
    early = tk.BooleanVar(value=False)
    ttk.Checkbutton(f, text="allow outage before the\nfilters have learned", variable=early).pack(anchor="w")
    ready_lbl = ttk.Label(f, text="", foreground="#b03030")
    ready_lbl.pack(anchor="w")

    def update_gnss_buttons():
        w_ = state["world"]
        ok = early.get() or w_.t >= w_.ready_t or not w_.gnss_on
        for b_ in gbtn:
            b_.state(["!disabled"] if ok else ["disabled"])
        ready_lbl.config(text="" if w_.t >= w_.ready_t else f"filters learning: outage from t = {w_.ready_t:.0f} s")

    f = group("Adaptive trust (A, B drone)")
    sl = {}
    for key, lo, hi, res, lab_ in (("sigma_base", 0.02, 1.5, 0.01, "sqrt(R_base) [m/s]"), ("alpha", 0.0, 3.0, 0.1, "alpha"),
                                   ("beta", 0.002, 0.2, 0.002, "beta")):
        ttk.Label(f, text=lab_).pack(anchor="w")
        s = tk.Scale(f, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL, length=165, width=10, sliderlength=18,
                     command=lambda v, key=key: setattr(cfg(), key, float(v)))
        s.pack(anchor="w")
        sl[key] = s
    adapt_cb = ttk.Checkbutton(f, text="adaptive ON", variable=adaptive,
                               command=lambda: setattr(cfg(), "adaptive", adaptive.get()))
    adapt_cb.pack(anchor="w")
    dz_cb = ttk.Checkbutton(f, text="dead zone in outage (A)", variable=deadzone,
                            command=lambda: setattr(cfg(), "deadzone", deadzone.get()))
    dz_cb.pack(anchor="w")

    def sync_sliders():
        for key, s in sl.items():
            s.set(getattr(cfg(), key))
        # grey out what has no effect in the chosen architecture / vehicle
        a_, boat_ = var["arch"].get() == "A", var["vehicle"].get() == "usv"
        on = {"sigma_base": a_, "alpha": a_ or not boat_, "beta": a_ or not boat_}
        for key, s in sl.items():
            s.config(state="normal" if on[key] else "disabled", fg="black" if on[key] else "grey60")
        adapt_cb.state(["!disabled"] if (a_ or not boat_) else ["disabled"])
        dz_cb.state(["!disabled"] if a_ else ["disabled"])
        merr_cb.state(["!disabled"] if (a_ or boat_) else ["disabled"])

    f = group("Run")
    ttk.Button(f, text="Run / Pause", command=lambda: state.update(running=not state["running"])).pack(fill=tk.X)
    ttk.Button(f, text="Restart", command=new_world).pack(fill=tk.X)
    ttk.Label(f, text="speed (sim s per tick x10):").pack(anchor="w")
    sp = tk.Scale(f, from_=0.5, to=20, resolution=0.5, orient=tk.HORIZONTAL, length=165, width=10, sliderlength=18,
                  command=lambda v: state.update(speed=float(v)))
    sp.set(state["speed"]); sp.pack(anchor="w")
    ttk.Label(f, text="Pilot steers with:").pack(anchor="w")
    ttk.OptionMenu(f, var["pilot"], "truth", "truth", *FILTERS,
                   command=lambda v: state["world"].set_pilot(v)).pack(anchor="w")
    ttk.Checkbutton(f, text="views follow vehicle", variable=follow,
                    command=lambda: (setattr(lab, "follow", follow.get()), redraw(force=True))).pack(anchor="w")

    f = group("Bottom chart")
    for c in CHARTS:
        ttk.Radiobutton(f, text=c, value=c, variable=var["chart"],
                        command=lambda: (setattr(lab, "chart", var["chart"].get()), redraw(force=True))).pack(anchor="w")

    def save_csv():
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if p:
            state["world"].save_csv(p)

    def save_png():
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if p:
            fig.savefig(p, dpi=130)
    ttk.Button(left, text="Save CSV", command=save_csv).pack(fill=tk.X, pady=1)
    ttk.Button(left, text="Save picture", command=save_png).pack(fill=tk.X, pady=1)

    def redraw(force=False):
        now = time.time()
        if not force and now - state["last_draw"] < 0.25:
            return
        state["last_draw"] = now
        lab.draw(state["world"])
        canvas.draw_idle()
        info.config(text=info_text(state["world"]))
        update_gnss_buttons()

    def tick():
        if state["running"]:
            t0 = time.time()
            state["world"].advance(0.1 * state["speed"])
            if time.time() - t0 > 0.5:                 # keep the window responsive on slow machines
                state["speed"] = max(0.5, state["speed"] * 0.8); sp.set(state["speed"])
            redraw()
        root.after(10, tick)

    new_world()
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.after(50, tick)
    root.mainloop()


# ============================================================================ headless picture
def shot(args):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = M2Settings(args.vehicle)
    cfg.merr_state = bool(args.merr)
    w = M2World(vehicle=args.vehicle, arch=args.arch, seed=args.seed, flow_on=bool(args.flow), sea=args.sea,
                model_error=args.eps, cfg=cfg, gust=args.gust, flow_step=args.step / 100.0, flow_step_turn=args.turn)
    if args.tout is not None and args.outage > 0:
        w.advance(args.tout)
        w.start_timed_outage(args.outage)
        w.advance(max(args.t - args.tout, 0))
    else:
        w.advance(args.t)
    fig = plt.figure(figsize=(14, 9.5), dpi=100)
    lab = LabFigure(fig)
    lab.follow = not args.whole
    lab.chart = args.chart
    lab.draw(w)
    fig.text(0.06, 0.005, info_text(w).replace("\n", "   |   "), fontsize=6.5, family="monospace")
    fig.savefig(args.shot, dpi=110)
    if args.csv:
        w.save_csv(args.csv)
    print(info_text(w))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot")
    ap.add_argument("--csv")
    ap.add_argument("--vehicle", default="usv")
    ap.add_argument("--arch", default="A")
    ap.add_argument("--flow", type=int, default=1)
    ap.add_argument("--sea", default="Off")
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--merr", type=int, default=1)
    ap.add_argument("--gust", default="markov", choices=("markov", "dryden"))
    ap.add_argument("--step", type=float, default=0.0, help="current / wind change in the outage [%% of mean]")
    ap.add_argument("--turn", type=float, default=0.0, help="direction of the change [deg from the mean flow]")
    ap.add_argument("--t", type=float, default=300.0)
    ap.add_argument("--tout", type=float, default=None)
    ap.add_argument("--outage", type=float, default=0.0)
    ap.add_argument("--chart", default=CHARTS[0])
    ap.add_argument("--whole", action="store_true")
    a = ap.parse_args()
    if a.shot:
        shot(a)
    else:
        run_app()
