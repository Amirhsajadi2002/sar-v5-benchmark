"""
coop_views.py -- tabs 11 and 12 of the studio: the BOAT and the DRONE search together (cooperative navigation).

The SAME run as every other tab: the vehicle chosen on the left panel and its partner (the other vehicle), both on
their usual studio paths (studio_engine.Engine with the cooperative filter ON; studio_coop.EnginePair). Shown for
each vehicle: the purple filter alone and the coop filter (= purple + a copy of the partner + the radio range).
    tab 11  top view, built like tab 9 (map: whole area / follow boat / follow drone, zoom), error charts
    tab 12  3-D, built like tab 10 (view: overview / follow boat / follow drone, zoom, drag = rotate)
Controlled by the left panel like every tab (GNSS switch and timed outage: the vehicle chosen on the left).
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import tkinter as tk
from tkinter import ttk

import sar_nav_studio as S

AG = (("usv", "BOAT"), ("quad", "DRONE"))
FILT2 = (("current", S.PURPLE, "PURPLE (alone)"), ("coop", S.COOP_COL, "COOP (+ partner + range)"))
PATH_COL = {"usv": "#8fa6b5", "quad": "#c9a96b"}
VIEWS = ("whole area", "follow boat", "follow drone")


def _ellipse(kf, c):
    a, b, ang = kf.pos_ellipse(2.0)
    s = np.linspace(0, 2 * np.pi, 61)
    u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); v = np.array([-u[1], u[0]])
    return np.outer(a * np.cos(s), u) + np.outer(b * np.sin(s), v) + np.asarray(c)[:2]


def _split(PE, on):
    return S.CompareMixin._split(PE, on)


class CoopPairMixin:
    """Shared parts of tabs 11 and 12."""
    WINDOW = 120.0                         # seconds in the error charts (as tabs 9, 10)

    @property
    def P(self):
        return self.app.get_pair()

    def _pair_charts(self, rects):
        self.pcax, self.pc, self.pextra = {}, {}, {}
        for (ag, nm), r in zip(AG, rects):
            ax = self.fig.add_axes(r)
            ax.set_title(f"{nm}: position error [m]", loc="left", fontsize=9.5, weight="bold")
            ax.set_xlabel("time [s]   (purple = alone, teal = coop; dotted = 2DRMS; pink = its GNSS OFF)",
                          fontsize=7.6, color=S.MUTED)
            self.pc[ag] = {w: (ax.plot([], [], color=c, lw=1.5)[0], ax.plot([], [], color=c, lw=0.9, ls=":")[0])
                           for w, c, _ in FILT2}
            self.pcax[ag] = ax
            self.pextra[ag] = []

    def _draw_pair_chart(self, ag):
        E, ax = self.P.E[ag], self.pcax[ag]
        for a in self.pextra[ag]:
            a.remove()
        self.pextra[ag] = []
        hi, t_end = 3.0, self.WINDOW
        for w, c, _ in FILT2:
            l1, l2 = self.pc[ag][w]
            if len(E.hist(w)) < 3:
                l1.set_data([], []); l2.set_data([], [])
                continue
            h = E.hist(w).tail(("t", "pN", "pE", "eN", "eE", "sN", "sE", "gnss"), self.WINDOW)
            t = h["t"]
            t_end = max(t_end, t[-1])
            err = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
            s2 = 2 * np.hypot(h["sN"], h["sE"])
            l1.set_data(t, err); l2.set_data(t, s2)
            hi = max(hi, 1.3 * err.max(), min(s2.max(), 2.5 * max(err.max(), 1.0)))
            if w == "current":
                for a, b in S.outage_spans(t, h["gnss"]):
                    self.pextra[ag].append(ax.axvspan(a, b, color=S.OUT_BG, lw=0, zorder=0))
        ax.set_xlim(t_end - self.WINDOW, t_end); ax.set_ylim(0, hi)

    OFF_MSG = ("COOPERATIVE filter is OFF.  Left panel, Filter page: tick 'run the COOPERATIVE filter too'\n"
               "(needs the model-based and model + current filters, EKF), then Restart.")

    def _off(self):
        """True (and the message shown) when the run has no partner."""
        if self.P is not None:
            return False
        self.fail.set_visible(True); self.fail.set_text(self.OFF_MSG)
        self.banner.set_text("")
        return True

    def _pair_text(self):
        P = self.P
        L = [f"t = {P.t:6.1f} s    {'boat' if P.main.vehicle == 'usv' else 'drone'} chosen on the left, partner on TRUTH" +
             (f"\n(filters still learning the radio offset until about t = {P.ready_t:.0f} s)" if P.t < P.ready_t else "")]
        L.append(f"{'':6s}{'GNSS':>5s}{'purple err':>12s}{'2DRMS':>8s}{'coop err':>10s}{'2DRMS':>8s}")
        for ag, nm in AG:
            E = P.E[ag]
            e1, s1 = P.err(ag, "current")
            e2, s2 = P.err(ag, "coop")
            L.append(f"{nm:6s}{'ON' if E.W.gnss_on else 'OFF':>5s}{e1:10.2f} m{s1:7.2f}m{e2:8.2f} m{s2:7.2f}m")
        R, kb = P.radio, P.Eb.kf("coop")
        if R.rlog["t"]:
            z = R.rlog["meas"][-1]
            b, sb = kb.range_bias()
            L.append(f"radio: true {R.rlog['true'][-1]:6.1f} m, measured "
                     + ("none" if not np.isfinite(z) else f"{z:6.1f} m")
                     + f", offset {b:+.2f} m (true {P.ccfg.bias_r:.1f})")
        return "\n".join(L)

    def _banner(self):
        P = self.P
        g = {ag: P.E[ag].W.gnss_on for ag, _ in AG}
        if all(g.values()):
            self.banner.set_text("GNSS ON (boat, drone)"); self.banner.get_bbox_patch().set_facecolor(S.GREEN)
        else:
            off = ", ".join(nm.lower() for ag, nm in AG if not g[ag])
            self.banner.set_text(f"GNSS OFF: {off}"); self.banner.get_bbox_patch().set_facecolor(S.RED)
        msg = P.fail or ""
        self.fail.set_visible(bool(msg)); self.fail.set_text(msg)

    def _texts(self, hud_xy, fail_xy):
        f = self.fig
        self.hud = f.text(*hud_xy, "", family="monospace", fontsize=8.0, color=S.INK, va="top",
                          bbox=dict(facecolor="white", edgecolor=S.LINE, boxstyle="round,pad=0.45"))
        self.banner = f.text(0.99, 0.985, "", ha="right", va="top", fontsize=11, weight="bold", color="white",
                             bbox=dict(facecolor=S.GREEN, edgecolor="none", boxstyle="round,pad=0.4"))
        self.fail = f.text(*fail_xy, "", ha="center", fontsize=10.5, weight="bold", color=S.RED,
                           bbox=dict(facecolor="white", edgecolor=S.RED, boxstyle="round,pad=0.6"))

    def _view_toolbar(self):
        ttk.Label(self.bar, text="View:").pack(side="left")
        self.view_var = tk.StringVar(value=VIEWS[0])
        ttk.Combobox(self.bar, textvariable=self.view_var, values=list(VIEWS), width=12,
                     state="readonly").pack(side="left", padx=(2, 4))
        ttk.Button(self.bar, text="zoom +", width=7, command=lambda: self._zoom(1 / 1.4)).pack(side="left")
        ttk.Button(self.bar, text="zoom -", width=7, command=lambda: self._zoom(1.4)).pack(side="left", padx=(2, 8))

    def _paths(self):
        return {ag: self.P.E[ag].planned_path_enu() for ag, _ in AG}

    def _whole_box(self):
        """Centre and half width that show both paths and both true tracks."""
        pts = [p[:, :2] for p in self._paths().values()]
        for ag, _ in AG:
            E = self.P.E[ag]
            if E.trail_true:
                pts.append(np.asarray(E.trail_true[-2000:], float)[:, :2])
            pts.append(np.array(E.true_enu())[None, :2])
        A = np.vstack(pts)
        lo, hi = A.min(axis=0), A.max(axis=0)
        c = (lo + hi) / 2
        return c, max(hi - lo) / 2 + 25


# ====================================================================== tab 11: top view
class CoopTopView(CoopPairMixin, S.BlitView):
    """Tab 11: boat and drone from above, as tab 9 (purple and coop filter of each)."""
    title = " 11 Coop: top view "

    def build(self):
        self._view_toolbar()
        ttk.Label(self.bar, text="boat = square, drone = triangle, x = the partner's copy of it, orange = radio",
                  foreground=S.MUTED).pack(side="left")
        self.mhalf, self.wzoom = 60.0, 1.0
        f = self.fig
        self.ax_map = f.add_axes([0.05, 0.07, 0.53, 0.86])
        self._texts((0.62, 0.95), (0.31, 0.5))
        self._pair_charts([[0.65, 0.40, 0.33, 0.20], [0.65, 0.08, 0.33, 0.20]])
        self.region("map", [self.ax_map, self.fail], (0, 0, 0.6, 1), 1)
        self.add_compass("map", [0.425, 0.08, 0.07, 0.18], "usv")
        self.add_compass("map", [0.505, 0.08, 0.07, 0.18], "quad")
        self.region("hud", [self.hud, self.banner], (0.6, 0.66, 1, 1), 2, 1)
        self.region("c_usv", [self.pcax["usv"]], (0.6, 0.35, 1, 0.66), 4, 0)
        self.region("c_quad", [self.pcax["quad"]], (0.6, 0.03, 1, 0.35), 4, 2)
        self._for = None

    def _zoom(self, k):
        if self.view_var.get() == VIEWS[0]:
            self.wzoom = float(np.clip(self.wzoom * k, 0.1, 5.0))
        else:
            self.mhalf = float(np.clip(self.mhalf * k, 5, 1000))

    def on_engine_rebuilt(self):
        self.need_full = True

    def _setup(self):
        P = self.P
        self._for = P
        ax = self.ax_map
        ax.cla()
        for ag, p in self._paths().items():
            ax.plot(p[:, 0], p[:, 1], ls=(0, (5, 3)), color=PATH_COL[ag], lw=1.2, zorder=1)
        self.m = {}
        for ag, _ in AG:
            g = {"true": ax.plot([], [], color=S.INK, lw=1.7, zorder=3)[0],
                 "tp": ax.plot([], [], ls="", marker="s" if ag == "usv" else "^", ms=9, color=S.INK, zorder=8)[0],
                 "copy": ax.plot([], [], ls="", marker="x", ms=10, mew=2.2, color=S.COOP_COL, zorder=9)[0]}
            for w, c, _ in FILT2:
                g[w] = dict(on=ax.plot([], [], color=c, lw=1.5, zorder=4)[0],
                            off=ax.plot([], [], color=c, lw=1.8, ls=(0, (3, 2)), zorder=4)[0],
                            ell=Polygon(np.zeros((3, 2)), closed=True, facecolor=c, alpha=0.12, edgecolor=c, lw=1,
                                        zorder=2),
                            err=ax.plot([], [], color=c, lw=1.4, ls=(0, (1, 1.5)), zorder=6)[0],
                            ep=ax.plot([], [], "o", ms=9, mfc="none", mec=c, mew=2, zorder=7)[0])
                ax.add_patch(g[w]["ell"])
            self.m[ag] = g
        self.m_los, = ax.plot([], [], ls="--", lw=1.2, color=S.ORANGE, zorder=5)
        L = lambda **k: Line2D([], [], **k)
        hs = [(L(color=S.INK, lw=1.8), "TRUE vehicles and paths"),
              (L(color=PATH_COL["usv"], lw=1.2, ls=(0, (5, 3))), "planned path: boat"),
              (L(color=PATH_COL["quad"], lw=1.2, ls=(0, (5, 3))), "planned path: drone")] + \
             [(L(color=c, lw=2), nm) for _, c, nm in FILT2] + \
             [(L(color=S.MUTED, lw=1.8, ls=(0, (3, 2))), "dashed = GNSS was OFF"),
              (L(color=S.COOP_COL, ls="", marker="x", ms=8, mew=2), "x = the partner's copy of this vehicle"),
              (L(color=S.ORANGE, lw=1.2, ls="--"), "radio range (grey = no link)")]
        ax.legend([h for h, _ in hs], [t for _, t in hs], loc="upper left", fontsize=7.4, framealpha=0.92)
        ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
        self.m_title = ax.set_title("", loc="left", fontsize=10.5, weight="bold")
        self.need_full = True

    def update(self, name):
        if self._off():
            return
        if self._for is not self.P:
            self._setup()
        if name == "map":
            self.draw_map()
        elif name == "hud":
            self.hud.set_text(self._pair_text())
            self._banner()
        else:
            self._draw_pair_chart(name[2:])

    def draw_map(self):
        P = self.P
        follow = {VIEWS[1]: "usv", VIEWS[2]: "quad"}.get(self.view_var.get())
        fpts = []
        for ag, _ in AG:
            E, g = P.E[ag], self.m[ag]
            tp = np.array(E.true_enu())
            PT = np.array(E.trail_true + [tuple(tp)])
            on = np.array(E.trail_on + [E.W.gnss_on], bool)
            g["true"].set_data(PT[:, 0], PT[:, 1]); g["tp"].set_data([tp[0]], [tp[1]])
            pts = [tp]
            for w, c, _ in FILT2:
                h = g[w]
                e = np.array(E.est_enu(w)); pts.append(e)
                PE = np.array(E.trail_est_of(w) + [tuple(e)])
                n = min(len(PE), len(on))
                A, B = _split(PE[-n:], on[-n:])
                h["on"].set_data(A[:, 0], A[:, 1]); h["off"].set_data(B[:, 0], B[:, 1])
                kf = E.kf(w)
                if kf.ready:
                    h["ell"].set_xy(_ellipse(kf, e))
                h["err"].set_data([e[0], tp[0]], [e[1], tp[1]]); h["ep"].set_data([e[0]], [e[1]])
            cp = P.partner_copy(ag)
            g["copy"].set_data(([cp[1]], [cp[0]]) if cp is not None else ([], []))
            if ag == follow:
                fpts = pts
        pb, pd = P.Eb.true_enu(), P.Ed.true_enu()
        self.m_los.set_data([pb[0], pd[0]], [pb[1], pd[1]])
        self.m_los.set_color(S.ORANGE if P.link() else "#bbbbbb")
        if follow:
            P2 = np.array(fpts)[:, :2]
            cx, cy = P2.mean(axis=0)
            h = max(self.mhalf, 1.2 * np.max(np.hypot(*(P2 - [cx, cy]).T)) + 10)
        else:
            (cx, cy), h = self._whole_box()
            h *= self.wzoom
        bb = self.ax_map.bbox
        r = bb.width / max(bb.height, 1.0)
        hx, hy = (h * r, h) if r >= 1 else (h, h / r)
        self.ax_map.set_xlim(cx - hx, cx + hx); self.ax_map.set_ylim(cy - hy, cy + hy)
        self.m_title.set_text(f"Top view: {P.main.vehicle == 'usv' and 'BOAT (chosen) + drone' or 'DRONE (chosen) + boat'}"
                              ", purple (alone) and coop filter of each")


# ====================================================================== tab 12: 3-D, both vehicles in one scene
class Coop3DView(CoopPairMixin, S.Scene3DMixin, S.BlitView):
    """Tab 12: both true vehicles, their paths and the purple and coop ghosts of each in ONE 3-D scene."""
    title = " 12 Coop: 3D "

    def build(self):
        self._view_toolbar()
        ttk.Button(self.bar, text="reset view", command=self.reset_view).pack(side="left")
        ttk.Label(self.bar, text="   drag = rotate, mouse wheel = zoom", foreground=S.MUTED).pack(side="left")
        self.wzoom = 1.0
        f = self.fig
        self.build_scene([0.0, 0.29, 1.0, 0.68])
        self.half = 50.0
        ax = self.ax3
        self.v = {}
        for ag, _ in AG:
            g = {"trail": ax.plot([], [], [], color=S.INK, lw=1.6)[0],
                 "body": Poly3DCollection([np.zeros((3, 3))], edgecolors="#333333", linewidths=0.3),
                 "lines": [ax.plot([], [], [], color=S.DARK, lw=2.0)[0] for _ in range(6)]}
            ax.add_collection3d(g["body"])
            for w, c, _ in FILT2:
                g[w] = dict(on=ax.plot([], [], [], color=c, lw=1.5)[0],
                            off=ax.plot([], [], [], color=c, lw=1.8, ls=(0, (3, 2)))[0],
                            ring=ax.plot([], [], [], color=c, lw=1.6)[0],
                            err=ax.plot([], [], [], color=c, lw=1.6, ls=(0, (1, 1.5)))[0],
                            body=Poly3DCollection([np.zeros((3, 3))], facecolors=c, edgecolors=c, linewidths=0.6,
                                                  alpha=0.33),
                            lines=[ax.plot([], [], [], color=c, lw=1.5, alpha=0.75)[0] for _ in range(6)])
                ax.add_collection3d(g[w]["body"])
            self.v[ag] = g
        self.paths3, = ax.plot([], [], [], ls=(0, (4, 3)), color=S.MUTED, lw=1.1)
        self.los, = ax.plot([], [], [], ls="--", color=S.ORANGE, lw=1.6)
        self._texts((0.01, 0.985), (0.5, 0.62))
        L = lambda **k: Line2D([], [], **k)
        hs = [(Patch(facecolor="#d9a77c", edgecolor="#333333"), "TRUE boat / drone and paths")] + \
             [(Patch(facecolor=c, alpha=0.4), nm + " (ghost)") for _, c, nm in FILT2] + \
             [(L(color=S.MUTED, lw=1.8, ls=(0, (3, 2))), "dashed = GNSS was OFF"),
              (L(color=S.MUTED, lw=1.6, marker="o", ms=9, mfc="none", ls="none"), "2-sigma ellipse"),
              (L(color=S.ORANGE, lw=1.6, ls="--"), "radio range (grey = no link)")]
        f.legend([h for h, _ in hs], [t for _, t in hs], loc="upper right", bbox_to_anchor=(0.995, 0.93),
                 fontsize=7.6, framealpha=0.92, title="what you see", title_fontsize=8)
        f.text(0.01, 0.30, "Vehicles are drawn larger than real.  Drag = rotate, wheel = zoom.", fontsize=8,
               color=S.MUTED)
        self._pair_charts([[0.05, 0.065, 0.42, 0.17], [0.55, 0.065, 0.42, 0.17]])
        self.region("3d", [self.ax3, self.hud, self.banner, self.fail], (0, 0.31, 1, 1), 1)
        self.add_compass("3d", [0.005, 0.32, 0.075, 0.19], "usv")
        self.add_compass("3d", [0.085, 0.32, 0.075, 0.19], "quad")
        self.region("c_usv", [self.pcax["usv"]], (0, 0, 0.5, 0.29), 4, 0)
        self.region("c_quad", [self.pcax["quad"]], (0.5, 0, 1, 0.29), 4, 2)
        self._for = None

    # the scene helpers of the studio need these
    @property
    def E(self):
        return self.app.engine

    def reset_view(self):
        self.ax3.view_init(elev=28, azim=-120)
        self.half, self.wzoom = 50.0, 1.0

    def zoom(self, f):                                    # mouse wheel
        self._zoom(f)

    def _zoom(self, k):
        if self.view_var.get() == VIEWS[0]:
            self.wzoom = float(np.clip(self.wzoom * k, 0.1, 5.0))
        else:
            self.half = float(np.clip(self.half * k, 10, 600))

    def on_engine_rebuilt(self):
        self.need_full = True

    def _setup(self):
        P = self.P
        self._for = P
        bf, bc = S.boat_shape()
        df, dc, rotors, arms = S.drone_shapes(P.Ed.W.quad.p.arm)
        self.shape = {"usv": (bf, bc, [], 7.0), "quad": (df[:12], dc[:12], arms + rotors, 13.0)}
        for ag, _ in AG:
            self.v[ag]["body"].set_facecolors(self.shape[ag][1])
        segs = []
        for p in self._paths().values():
            segs.append(S.densify(p)); segs.append(np.full((1, 3), np.nan))
        self.path_pts = np.vstack(segs)
        self.need_full = True

    def _pose(self, ag, ned, R):
        faces, _, lines, scale = self.shape[ag]
        pos = np.array(ned, float)
        if ag == "usv":
            pos[2] = -0.4
        return [S.to_world(f, pos, R, scale) for f in faces], [S.to_world(l, pos, R, scale) for l in lines]

    @staticmethod
    def _R(E, x=None, kf=None):
        if kf is not None:
            return S.quat_to_rot(kf.q) if E.vehicle == "quad" else S.rot_z(kf.x[S.IPSI])
        x = E.W.x
        return S.quat_to_rot(x[6:10]) if E.vehicle == "quad" else S.rot_z(x[2])

    def update(self, name):
        if self._off():
            return
        if self._for is not self.P:
            self._setup()
        if name == "3d":
            self.draw_3d()
            self.hud.set_text(self._pair_text())
            self._banner()
        else:
            self._draw_pair_chart(name[2:])

    def _box(self):
        P = self.P
        follow = {VIEWS[1]: "usv", VIEWS[2]: "quad"}.get(self.view_var.get())
        if follow:
            E = P.E[follow]
            pts = np.array([E.true_enu()] + [E.est_enu(w) for w, _, _ in FILT2], float)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            d = np.max(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))
            h = max(self.half, 1.2 * d + 15)
            ztop = pts[:, 2].max()
        else:
            (cx, cy), h = self._whole_box()
            h *= self.wzoom
            ztop = max(-P.Ed.W.x[2], 50.0)
        return cx, cy, h, 0.0, max(0.5 * h, ztop + 0.3 * h)

    def draw_3d(self):
        P = self.P
        box = self._box()
        self.draw_scene(box)
        for ag, _ in AG:
            E, g = P.E[ag], self.v[ag]
            quad = ag == "quad"
            tn, tp = E.true_ned(), np.array(E.true_enu())
            PT = np.array(E.trail_true + [tuple(tp)])
            on = np.array(E.trail_on + [E.W.gnss_on], bool)
            self.setl(g["trail"], self.clip(PT, box))
            ft, lt = self._pose(ag, tn, self._R(E))
            g["body"].set_verts(ft)
            for i in range(6):
                self.setl(g["lines"][i], lt[i] if i < len(lt) else S.nan3())
            for w, c, _ in FILT2:
                h, kf = g[w], E.kf(w)
                e = np.array(E.est_enu(w))
                PE = np.array(E.trail_est_of(w) + [tuple(e)])
                n = min(len(PE), len(on))
                A, B = _split(PE[-n:], on[-n:])
                self.setl(h["on"], self.clip(A, box)); self.setl(h["off"], self.clip(B, box))
                fe, le = self._pose(ag, E.est_ned(w), self._R(E, kf=kf) if kf.ready else self._R(E))
                h["body"].set_verts(fe)
                for i in range(6):
                    self.setl(h["lines"][i], le[i] if i < len(le) else S.nan3())
                if kf.ready:
                    xy = _ellipse(kf, e)
                    self.setl(h["ring"], self.clip(np.column_stack([xy, np.full(len(xy), e[2] if quad else 0.3)]), box))
                dz = 0.0 if quad else 1.5
                self.setl(h["err"], self.clip([[e[0], e[1], e[2] + dz], [tp[0], tp[1], tp[2] + dz]], box))
        pb, pd = np.array(P.Eb.true_enu()), np.array(P.Ed.true_enu())
        self.setl(self.los, self.clip([[pb[0], pb[1], 1.0], [pd[0], pd[1], pd[2]]], box))
        self.los.set_color(S.ORANGE if P.link() else "#bbbbbb")
