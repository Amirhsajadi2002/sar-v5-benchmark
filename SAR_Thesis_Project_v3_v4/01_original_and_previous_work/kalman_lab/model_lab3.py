"""
model_lab3.py -- MODEL LAB 3: cooperative navigation of a boat and a drone (interactive).

    python model_lab3.py                       window
    python model_lab3.py --shot out.png --t 520 --tout 300 --outage 300 --who quad     picture, no window

Same boat, drone, sensors, current / wind and filters as model lab 2 (architecture A). New: both agents fly
their own lawnmower path in one 5 x 5 km area, send RAW data to each other once per second, and the radio
measures their distance. Per agent three filters:
    blue    normal EKF
    purple  model-aided + current / wind + model error b, ALONE (lab 2)
    teal    COOP: the same purple filter + a copy of the partner + the radio range (coop_filters.py)
"""
import argparse
import time

import numpy as np
import matplotlib

from coop_world import CoopWorld, COOP, search_paths
from coop_filters import CoopSettings

BUILD = "12 Nov 2026, version 2 (faster window)"
COL = {"normal": "#2f6fdb", "purple": "#8a3fc4", COOP: "#0f9d8a", "true": "black"}
LAB = {"normal": "normal EKF", "purple": "purple (alone)", COOP: "coop (purple + partner + range)"}
FILT = ("normal", "purple", COOP)
AG_NAME = {"usv": "BOAT", "quad": "DRONE"}


class Trails:
    """Positions every second, for the map (true + three filters, per agent). Stored in growing numpy
    buffers, so drawing does not convert long Python lists every frame."""

    def __init__(self):
        self.n = {"usv": 0, "quad": 0}
        self.buf = {ag: {k: np.zeros((4096, 2)) for k in ("true",) + FILT} for ag in ("usv", "quad")}

    def add(self, w):
        for ag, a in w.agents.items():
            if not all(a.kf[k].ready for k in FILT):
                continue
            n = self.n[ag]
            if n >= len(self.buf[ag]["true"]):
                for k in self.buf[ag]:
                    self.buf[ag][k] = np.vstack([self.buf[ag][k], np.zeros_like(self.buf[ag][k])])
            self.buf[ag]["true"][n] = a.true_pos()[:2]
            for k in FILT:
                self.buf[ag][k][n] = a.est(k)[0][:2]
            self.n[ag] = n + 1

    def arr(self, ag, k, last=None):
        n = self.n[ag]
        lo = 0 if last is None else max(0, n - last)
        return self.buf[ag][k][lo:n]


class LabFigure:
    """Map of the whole area, two zoom views, two error charts.
    Speed: every line, marker and circle is created ONCE (setup) and only gets new data each frame (set_data).
    Clearing and re-plotting all axes every frame took about 0.25 s per frame and made the window lag."""

    def __init__(self, fig, bottom=0.06):
        self.fig = fig
        gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.85], width_ratios=[1.5, 1, 1],
                              hspace=0.42, wspace=0.28, left=0.05, right=0.99, top=0.95, bottom=bottom)
        self.ax_map = fig.add_subplot(gs[0:2, 0])
        self.ax_zb = fig.add_subplot(gs[0:2, 1])
        self.ax_zd = fig.add_subplot(gs[0:2, 2])
        self.ax_eb = fig.add_subplot(gs[2, 0:2])
        self.ax_ed = fig.add_subplot(gs[2, 2])
        self.world = None

    def setup(self, w):
        """Create all artists for a new world."""
        self.world = w
        for ax in (self.ax_map, self.ax_zb, self.ax_zd, self.ax_eb, self.ax_ed):
            ax.clear()
        A = w.area
        ax = self.ax_map
        for path, c in zip(w.paths, ("#c6d3dc", "#e0cfa8")):
            p = np.array(path)
            ax.plot(p[:, 1], p[:, 0], color=c, lw=0.6, zorder=1)
        self.map_tr = {ag: {k: ax.plot([], [], color=("black" if k == "true" else COL[k]),
                                       lw=(1.4 if k == "true" else 0.9), zorder=(3 if k == "true" else 2))[0]
                            for k in ("true",) + FILT} for ag in ("usv", "quad")}
        self.los, = ax.plot([], [], ls="--", lw=1.0, color="#e07b00", zorder=4)
        self.mk = {"usv": ax.plot([], [], marker="s", color="black", ms=6, zorder=5, ls="")[0],
                   "quad": ax.plot([], [], marker="^", color="black", ms=7, zorder=5, ls="")[0]}
        self.lbl = {ag: ax.text(0, 0, n, ha="center", fontsize=8) for ag, n in (("usv", "boat"), ("quad", "drone"))}
        ax.set_xlim(-A * 0.02, A * 1.02); ax.set_ylim(-A * 0.02, A * 1.02); ax.set_aspect("equal")
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        hs = [matplotlib.lines.Line2D([], [], color="black", lw=1.4, label="true")] + \
             [matplotlib.lines.Line2D([], [], color=COL[k], label=LAB[k]) for k in FILT] + \
             [matplotlib.lines.Line2D([], [], color="#e07b00", ls="--", label="radio range")]
        ax.legend(handles=hs, loc="upper left", fontsize=7, framealpha=0.85)
        self.zoom = {}
        for ax, ag in ((self.ax_zb, "usv"), (self.ax_zd, "quad")):
            z = {"tr": {k: ax.plot([], [], color=("black" if k == "true" else COL[k]),
                                   lw=(1.6 if k == "true" else 1.0))[0] for k in ("true",) + FILT},
                 "dot": {k: ax.plot([], [], "o", color=COL[k], ms=5)[0] for k in FILT},
                 "circ": {k: ax.add_patch(matplotlib.patches.Circle((0, 0), 1.0, fill=False, ls=":", color=COL[k],
                                                                    visible=False)) for k in FILT},
                 "true": ax.plot([], [], marker="s" if ag == "usv" else "^", color="black", ms=7, ls="")[0],
                 "copy": ax.plot([], [], "x", color=COL[COOP], ms=8, mew=2, ls="")[0]}
            ax.set_aspect("equal"); ax.set_xlabel("East [m]")
            self.zoom[ag] = z
        self.err = {}
        for ax, ag in ((self.ax_eb, "usv"), (self.ax_ed, "quad")):
            self.err[ag] = {"e": {k: ax.plot([], [], color=COL[k], lw=1.3, label=LAB[k])[0] for k in FILT},
                            "s": {k: ax.plot([], [], color=COL[k], lw=0.8, ls=":", alpha=0.8)[0] for k in FILT},
                            "spans": [], "n_out": -1}
            ax.set_title(f"{AG_NAME[ag]}: position error [m] (dotted = 2DRMS, pink = its GNSS off)", fontsize=9)
            ax.set_xlabel("time [s]"); ax.grid(alpha=0.3)
        self.ax_eb.legend(fontsize=7, loc="upper left")

    def draw(self, w, tr, zoom=150.0):
        if self.world is not w:
            self.setup(w)
        A = w.area
        # ---------------- map
        for ag in ("usv", "quad"):
            for k, line in self.map_tr[ag].items():
                P = tr.arr(ag, k)
                line.set_data(P[:, 1], P[:, 0]) if len(P) else line.set_data([], [])
        pb, pd = w.boat.true_pos(), w.drone.true_pos()
        link = bool(len(w.rlog["meas"]) and np.isfinite(w.rlog["meas"][-1]))
        self.los.set_data([pb[1], pd[1]], [pb[0], pd[0]])
        self.los.set_color("#e07b00" if link else "#bbbbbb")
        for ag, p in (("usv", pb), ("quad", pd)):
            self.mk[ag].set_data([p[1]], [p[0]])
            self.lbl[ag].set_position((p[1], p[0] - A * 0.035))
        gs = "GNSS: boat " + ("ON" if w.boat.gnss_on else "OFF") + ", drone " + ("ON" if w.drone.gnss_on else "OFF")
        self.ax_map.set_title(f"Search area   t = {w.t:5.0f} s   {gs}   radio {'LINK' if link else 'NO LINK'}",
                              fontsize=10, color="crimson" if not (w.boat.gnss_on and w.drone.gnss_on) else "black")
        # ---------------- zoom views
        for ax, ag in ((self.ax_zb, "usv"), (self.ax_zd, "quad")):
            a, z = w.agents[ag], self.zoom[ag]
            tp = a.true_pos()
            for k, line in z["tr"].items():
                P = tr.arr(ag, k, last=int(4 * zoom / 1.0) + 50)      # only the part that can be inside the view
                line.set_data(P[:, 1], P[:, 0]) if len(P) else line.set_data([], [])
            for k in FILT:
                if a.kf[k].ready:
                    p, v, psi, s2 = a.est(k)
                    z["dot"][k].set_data([p[1]], [p[0]])
                    z["circ"][k].set_center((p[1], p[0])); z["circ"][k].set_radius(max(s2, 1e-3))
                    z["circ"][k].set_visible(True)
            z["true"].set_data([tp[1]], [tp[0]])
            ko = (w.drone if ag == "usv" else w.boat).kf[COOP]
            if ko.ready and ko.partner_ready:
                cp = ko.partner_pos()
                z["copy"].set_data([cp[1]], [cp[0]])
            ax.set_xlim(tp[1] - zoom, tp[1] + zoom); ax.set_ylim(tp[0] - zoom, tp[0] + zoom)
            ax.set_title(f"{AG_NAME[ag]} (zoom +-{zoom:.0f} m)   GNSS {'ON' if a.gnss_on else 'OFF'}"
                         "\nx = the partner's copy of it, circles = 2DRMS", fontsize=9,
                         color="black" if a.gnss_on else "crimson")
        # ---------------- error charts
        for ax, ag in ((self.ax_eb, "usv"), (self.ax_ed, "quad")):
            a, E = w.agents[ag], self.err[ag]
            arr = a.arrays()
            if not arr["t"].size:
                continue
            t = arr["t"]
            for k in FILT:
                E["e"][k].set_data(t, arr[f"{k}_err"])
                E["s"][k].set_data(t, arr[f"{k}_s2d"])
            # outage shading: rebuilt only when an outage starts or ends
            sig = (len(a.outages), a.outages[-1]["end"] if a.outages else None)
            if sig != E["n_out"] or (a.outages and a.outages[-1]["end"] is None):
                for s in E["spans"]:
                    s.remove()
                E["spans"] = [ax.axvspan(o["start"], o["end"] if o["end"] is not None else w.t,
                                         color="#f6c9d5", alpha=0.6, lw=0) for o in a.outages]
                E["n_out"] = sig
            hi = max(5.0, float(np.nanmax([arr[f"{k}_err"][-600:].max() for k in FILT])) * 1.25)
            ax.set_xlim(0, max(t[-1], 10.0)); ax.set_ylim(0, hi)


def info_text(w):
    L = []
    for ag in ("usv", "quad"):
        a = w.agents[ag]
        if not all(a.kf[k].ready for k in FILT):
            L.append(f"{AG_NAME[ag]:5s}: filters starting ...")
            continue
        s = w.summary(ag)
        L.append(f"{AG_NAME[ag]:5s} GNSS {'ON ' if a.gnss_on else 'OFF'} | " +
                 " | ".join(f"{LAB[k].split(' (')[0]:6s} err {s[k][0]:7.1f} m  2DRMS {s[k][1]:7.1f}" for k in FILT))
        if a.outages:
            o = a.outages[-1]
            L[-1] += f" | outage since {o['start']:.0f} s, max: " + " ".join(
                f"{k[0].upper() if k != COOP else 'C'} {o['max'][k]:.1f}" for k in FILT)
    kb, kd = w.boat.kf[COOP], w.drone.kf[COOP]
    if w.rlog["t"]:
        z = w.rlog["meas"][-1]
        L.append(f"RADIO  true distance {w.rlog['true'][-1]:7.1f} m   measured "
                 + ("  none (no link)" if not np.isfinite(z) else f"{z:7.1f} m")
                 + f"   |  boat filter: range bias {kb.range_bias()[0]:+.2f} +- {kb.range_bias()[1]:.2f} m, "
                 f"range trust {kb.range_trust():.2f} m, used {kb.stat['range_used']}, rejected {kb.stat['range_gated']}"
                 f"   |  drone filter: bias {kd.range_bias()[0]:+.2f}, trust {kd.range_trust():.2f} m, "
                 f"used {kd.stat['range_used']}, rejected {kd.stat['range_gated']}")
    if kb.ready and kb.partner_ready and kd.ready and kd.partner_ready:
        eb = np.hypot(*(kd.partner_pos() - w.boat.x[0:2]))
        ed = np.hypot(*(kb.partner_pos() - w.drone.x[0:2]))
        L.append(f"COPIES  drone's copy of the boat: err {eb:.1f} m   |   boat's copy of the drone: err {ed:.1f} m")
    if w.t < w.ready_t:
        L.append(f"filters still LEARNING (biases, current / wind, range trust): wait until t = {w.ready_t:.0f} s "
                 "before an outage")
    if w.t > 0:
        L.append(f"cpu per sim second: {w.cpu / w.t:.2f} s")
    return "\n".join(L)


# ============================================================================ Tk application
def run_app():
    import tkinter as tk
    from tkinter import ttk, filedialog
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    root = tk.Tk()
    root.title(f"Model lab 3 - cooperative navigation, boat + drone + radio range   [{BUILD}]")
    st = {"world": None, "trails": None, "running": True, "ff": None, "allow": 0.0, "last_wall": 0.0,
          "last_draw": 0.0, "next_trail": 1.0}
    try:
        root.state("zoomed")
    except tk.TclError:
        try:
            root.attributes("-zoomed", True)
        except tk.TclError:
            pass

    side = ttk.Frame(root)
    side.pack(side=tk.LEFT, fill=tk.Y)
    sc = tk.Canvas(side, width=235, highlightthickness=0)
    sb = ttk.Scrollbar(side, orient=tk.VERTICAL, command=sc.yview)
    sc.configure(yscrollcommand=sb.set)
    sb.pack(side=tk.RIGHT, fill=tk.Y)
    sc.pack(side=tk.LEFT, fill=tk.Y, expand=True)
    left = ttk.Frame(sc, padding=3)
    sc.create_window((0, 0), window=left, anchor="nw")
    left.bind("<Configure>", lambda e: (sc.configure(scrollregion=sc.bbox("all")),
                                        sc.configure(width=left.winfo_reqwidth())))

    def _wheel(e):
        sc.yview_scroll(-2 if (getattr(e, "num", None) == 4 or getattr(e, "delta", 0) > 0) else 2, "units")
    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        sc.bind_all(seq, lambda e: _wheel(e) if str(e.widget).startswith(str(side)) else None)

    info = tk.Label(root, font=("Courier", 9), justify=tk.LEFT, anchor="w")
    info.pack(side=tk.BOTTOM, fill=tk.X)
    fig = Figure(figsize=(12, 7.5), dpi=88)
    lf = LabFigure(fig)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def group(title):
        f = ttk.LabelFrame(left, text=title, padding=3)
        f.pack(fill=tk.X, pady=2)
        return f

    def slider(f, text, lo, hi, res, v0, cmd=None, release=None):
        ttk.Label(f, text=text).pack(anchor="w")
        s = tk.Scale(f, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL, length=180, width=10,
                     sliderlength=18, command=cmd)
        s.set(v0); s.pack(anchor="w")
        if release:
            s.bind("<ButtonRelease-1>", lambda e: release())
        return s

    # ---- environment (restarts)
    f = group("Environment (restarts)")
    flow_on = tk.BooleanVar(value=True)
    ttk.Checkbutton(f, text="current (boat) and wind (drone)", variable=flow_on,
                    command=lambda: new_world()).pack(anchor="w")
    eps = tk.StringVar(value="10"); seed = tk.StringVar(value="1")
    ttk.Label(f, text="TRUE model error [%]:").pack(anchor="w")
    ttk.OptionMenu(f, eps, "10", "0", "5", "10", "20", command=lambda *_: new_world()).pack(anchor="w")
    ttk.Label(f, text="Seed:").pack(anchor="w")
    ttk.OptionMenu(f, seed, "1", *[str(i) for i in range(1, 11)], command=lambda *_: new_world()).pack(anchor="w")
    env = {}
    for key, txt, lo, hi, res, v0 in (("area", "search area side [km]", 1.0, 5.0, 0.5, 5.0),
                                      ("sb", "boat track spacing [m]", 50, 500, 50, 200),
                                      ("sd", "drone track spacing [m]", 50, 500, 50, 200),
                                      ("wind", "wind at 10 m [m/s]", 0.0, 8.0, 0.5, 3.0),
                                      ("cur", "mean current [m/s]", 0.0, 1.0, 0.05, 0.3),
                                      ("vd", "drone speed [m/s]", 4.0, 15.0, 1.0, 10.0)):
        env[key] = slider(f, txt, lo, hi, res, v0, release=lambda: new_world())

    # ---- radio (acts at once)
    ccfg = CoopSettings()
    f = group("Radio range (acts at once)")
    range_on = tk.BooleanVar(value=True)
    adapt = tk.BooleanVar(value=True)

    def set_c(key, v):
        setattr(ccfg, key, v)
    ttk.Checkbutton(f, text="coop filter uses the range", variable=range_on,
                    command=lambda: set_c("range_on", range_on.get())).pack(anchor="w")
    ttk.Checkbutton(f, text="adaptive range trust (thesis rule)", variable=adapt,
                    command=lambda: set_c("adaptive", adapt.get())).pack(anchor="w")
    slider(f, "range noise sigma [m]", 0.5, 20.0, 0.5, ccfg.sigma_r, cmd=lambda v: set_c("sigma_r", float(v)))
    slider(f, "range offset (true) [m]", 0.0, 10.0, 0.2, ccfg.bias_r, cmd=lambda v: set_c("bias_r", float(v)))
    slider(f, "large errors [% of ranges]", 0.0, 10.0, 0.5, ccfg.outlier_p * 100,
           cmd=lambda v: set_c("outlier_p", float(v) / 100))
    slider(f, "radio range [km]", 0.5, 10.0, 0.5, ccfg.max_range / 1000,
           cmd=lambda v: set_c("max_range", float(v) * 1000))
    slider(f, "lost packets [%]", 0.0, 50.0, 5.0, ccfg.loss * 100, cmd=lambda v: set_c("loss", float(v) / 100))

    # ---- GNSS
    f = group("GNSS")
    out_len = tk.StringVar(value="300")
    allow_early = tk.BooleanVar(value=False)

    def toggle(who):
        w = st["world"]
        if not _ok():
            return
        a = w.agents[who] if who != "both" else None
        if who == "both":
            on = not (w.boat.gnss_on or w.drone.gnss_on)
            w.set_gnss("both", on)
        else:
            w.set_gnss(who, not a.gnss_on)

    def timed(who):
        if _ok():
            st["world"].start_timed_outage(who, float(out_len.get()))

    def _ok():
        w = st["world"]
        return allow_early.get() or w.t >= w.ready_t

    row = ttk.Frame(f); row.pack(fill=tk.X)
    for who, txt in (("quad", "drone"), ("usv", "boat"), ("both", "both")):
        ttk.Button(row, text=f"{txt} ON/OFF", width=10, command=lambda w_=who: toggle(w_)).pack(side=tk.LEFT)
    row = ttk.Frame(f); row.pack(fill=tk.X, pady=(3, 0))
    ttk.Label(row, text="timed outage [s]").pack(side=tk.LEFT)
    ttk.Spinbox(row, from_=10, to=3000, increment=30, textvariable=out_len, width=6).pack(side=tk.LEFT)
    row = ttk.Frame(f); row.pack(fill=tk.X)
    for who, txt in (("quad", "drone"), ("usv", "boat"), ("both", "both")):
        ttk.Button(row, text=f"outage {txt}", width=10, command=lambda w_=who: timed(w_)).pack(side=tk.LEFT)
    ttk.Checkbutton(f, text="allow an outage before the\nfilters have learned (t < 300 s)",
                    variable=allow_early).pack(anchor="w")

    # ---- run
    f = group("Run")
    ttk.Button(f, text="Run / Pause", command=lambda: st.__setitem__("running", not st["running"])).pack(fill=tk.X)
    ttk.Button(f, text="Restart", command=lambda: new_world()).pack(fill=tk.X)
    spd = slider(f, "speed limit [x real time]\n(60 = as fast as the computer can)", 1, 60, 1, 60)
    zoom = slider(f, "zoom views [+- m]", 25, 1000, 25, 150)

    def skip(to):
        st["ff"] = max(to, st["world"].t + 1.0)
        st["running"] = True
    ttk.Button(f, text="Skip to t = 300 s (filters ready)\n(no drawing while skipping)",
               command=lambda: skip(st["world"].ready_t)).pack(fill=tk.X)
    ttk.Button(f, text="Skip 60 s", command=lambda: skip(st["world"].t + 60.0)).pack(fill=tk.X)

    def save_csv():
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="lab3_boat.csv")
        if p:
            st["world"].boat.save_csv(p)
            st["world"].drone.save_csv(p.replace("boat", "drone") if "boat" in p else p[:-4] + "_drone.csv")

    def save_pic():
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile="lab3.png")
        if p:
            fig.savefig(p, dpi=130)
    ttk.Button(f, text="Save CSV (boat + drone)", command=save_csv).pack(fill=tk.X)
    ttk.Button(f, text="Save picture", command=save_pic).pack(fill=tk.X)

    def new_world():
        ccfg.range_on, ccfg.adaptive = range_on.get(), adapt.get()
        st["world"] = CoopWorld(seed=int(seed.get()), flow_on=flow_on.get(), model_error=float(eps.get()) / 100,
                                area=env["area"].get() * 1000, spacing_boat=env["sb"].get(),
                                spacing_drone=env["sd"].get(), ccfg=ccfg, wind_speed=env["wind"].get(),
                                current_speed=env["cur"].get(), drone_speed=env["vd"].get())
        st["trails"] = Trails()
        st["next_trail"] = 1.0
        st["ff"] = None
        st["allow"] = 0.0
        st["last_wall"] = time.perf_counter()
        st["last_draw"] = 0.0
        redraw()

    def redraw():
        lf.draw(st["world"], st["trails"], zoom=float(zoom.get()))
        canvas.draw_idle()
        txt = info_text(st["world"])
        if st.get("ff") is not None:
            txt = f"SKIPPING to t = {st['ff']:.0f} s (no drawing) ...\n" + txt
        info.configure(text=txt)
        st["last_draw"] = time.perf_counter()

    # The window must never wait for the simulation: the simulation runs in 0.1 s pieces for at most
    # 50 ms, then the window handles clicks; the picture is redrawn twice a second (every 1.5 s while
    # skipping). Before this change one step simulated 5 s (about 1 s of computing) plus a full redraw
    # (0.25 s) without ever giving the window a chance to react.
    BUDGET, PIECE = 0.05, 0.1

    def tick():
        w = st["world"]
        now = time.perf_counter()
        wall = now - st["last_wall"]
        st["last_wall"] = now
        if st["running"] and w is not None:
            st["allow"] = min(st["allow"] + wall * float(spd.get()), 2.0)     # sim seconds we may run now
            while time.perf_counter() - now < BUDGET:
                if st["ff"] is None and (float(spd.get()) < 60 and st["allow"] < PIECE):
                    break
                w.advance(PIECE)
                st["allow"] -= PIECE
                if w.t >= st["next_trail"] - 1e-9:
                    st["trails"].add(w)
                    st["next_trail"] += 1.0
                if st["ff"] is not None and w.t >= st["ff"] - 1e-9:
                    st["ff"] = None
                    break
            gap = 1.5 if st["ff"] is not None else 0.5
            if time.perf_counter() - st["last_draw"] > gap:
                redraw()
        root.after(1, tick)

    new_world()
    root.after(100, tick)
    root.mainloop()


# ============================================================================ picture without a window
def shot(args):
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    w = CoopWorld(seed=args.seed, model_error=args.eps / 100, area=args.area * 1000)
    tr = Trails()
    while w.t < args.t - 1e-9:
        if args.outage > 0 and abs(w.t - args.tout) < 0.5:
            w.start_timed_outage(args.who, args.outage)
        w.advance(1.0)
        tr.add(w)
    fig = Figure(figsize=(16, 10), dpi=100)
    LabFigure(fig, bottom=0.13).draw(w, tr, zoom=args.zoom)
    fig.text(0.01, 0.005, info_text(w), family="monospace", fontsize=7, va="bottom")
    fig.savefig(args.shot)
    print(info_text(w))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot")
    ap.add_argument("--t", type=float, default=400)
    ap.add_argument("--tout", type=float, default=300)
    ap.add_argument("--outage", type=float, default=0)
    ap.add_argument("--who", default="quad", choices=("quad", "usv", "both"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eps", type=float, default=10)
    ap.add_argument("--area", type=float, default=5.0)
    ap.add_argument("--zoom", type=float, default=150)
    a = ap.parse_args()
    if a.shot:
        shot(a)
    else:
        run_app()
