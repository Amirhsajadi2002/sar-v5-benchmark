"""
model_world.py -- One vehicle, one set of sensors, TWO Kalman filters side by side.

    normal filter      : nav_filter.py   (IMU predicts; GNSS, compass, barometer correct)
    model-based filter : model_nav.py    (the same + a virtual vehicle driven by the propeller speeds)

Both filters get exactly the same sensor samples at exactly the same times, so every
difference between them comes from the vehicle model only.

New sensor: propeller speed (rpm), one value per propeller, 50 Hz, white noise.
The true propeller speed is the one that gives the true thrust of the simulated
motor:  n = sqrt(T / k_T).

Who steers the vehicle (closed loop):
    steer = "normal"  the pilot uses the normal filter's estimate
    steer = "model"   the pilot uses the model-based filter's estimate
    pilot_mode = "truth"  the pilot uses the true state (scenario S0)
"""
import numpy as np

from usv_3dof import rot2d
from quadrotor_6dof import quat_to_rot, quat_to_euler
from sensors import Sensor, usv_truth, quad_truth
from nav_filter import IV, IPSI, IBG, G_NED, yaw_of
from filter_world import FilterWorld, History, distance_to_path, run_scenario
import time
from nav_filter import FILTER_CLASSES
import studio_model_filters as smf
from model_nav import (BoatCurrentEKF, QuadWindEKF, BoatModelEKF, QuadModelEKF, BoatModel, QuadModel, ModelAidSettings, model_error_signs,
                       boat_rpm_from_thrust, quad_rpm_from_thrust)

RPM_SIGMA = {"usv": 0.3, "quad": 1.0}          # rev/s per sample (about 0.6 % of full speed)


TRUTH_FIELDS = ("t", "pN", "pE", "vN", "vE", "psi", "bg", "bax", "bay", "gnss", "cN", "cE", "cpsi", "xte", "jerk",
                "jmax", "Jcum", "pilot_est", "cur", "alt")


class ModelHistory(History):
    """Same fields as filter_world.History (truth copied, estimate of the SECOND filter), plus the model part.
    So every chart made for the normal filter can show the second filter without any change."""
    FIELDS = tuple(dict.fromkeys(History.FIELDS + ("sb", "sb_cal", "nis", "mu", "mv", "mu_true", "mv_true",
                                                   "mw", "mw_true",
                                                   "fN", "fE", "sfN", "sfE", "fN_true", "fE_true")))


class ModelWorld(FilterWorld):
    LEGACY = False       # True: the OLD model filters of model_nav.py (kept only for the old scripts and reports)

    def __init__(self, seed=1, vehicle="usv", steer="normal", pilot_mode="estimate", current_on=False,
                 model_error=0.0, settings=None, aid=None, filter_type="ekf", second="model", third=False,
                 coop=None, wp=None, drone="six"):
        """filter_type: form of the normal filter ("ekf" default, or "eskf").
        second: "model" = model-based filter of the same form (default), or
                "alt"   = the normal filter in the OTHER form (EKF vs ESKF comparison).
        third:  True = a THIRD filter too: model-based + current (boat) / wind (drone) as states
                (kfc, history hc, trail trail_c; steer = "current" lets it steer).
        coop:   a coop_filters.CoopSettings -> a FOURTH filter: the purple filter + a copy of the partner + the
                radio range (kfo, history ho; cooperative tab, studio_coop.py). Needs third=True.
        wp:     own waypoint list (cooperative tab: lawnmower in one half of the search area)."""
        self.coop_cfg = coop
        self.wp_override = wp
        assert second in ("model", "alt")
        self.third = bool(third) and second == "model"
        self.steer = steer
        self.model_error = float(model_error)
        self.aid = aid
        self.second = second
        super().__init__(seed=seed, settings=settings, pilot_mode=pilot_mode, current_on=current_on, vehicle=vehicle,
                         filter_type=filter_type, drone=drone)

    # ------------------------------------------------------------------ setup
    def make_model(self):
        if self.drone == "ko":
            # Ko drone: the filter's model = Ko's equations, every coefficient wrong by model_error (mass 1 %,
            # thrust 2 %), exactly as model lab 2 (ko_quad.ko_filter_model)
            from ko_quad import ko_filter_model
            return ko_filter_model(self.model_error, self.seed, true_params=self.quad.p)
        signs = model_error_signs(self.vehicle, self.seed)
        base = self.usv.p if self.vehicle == "usv" else self.quad.p     # the true vehicle as it is NOW
        # realistic calibration (as in model lab 2 and the report): the vehicle is weighed (mass 1 %), the drone's
        # thrust coefficient comes from one hover (2 %); damping / drag / inertia / boat propeller: model_error
        if self.model_error > 0 and not self.LEGACY:
            signs = dict(signs)
            signs["m"] *= min(self.model_error, smf.CAL_MASS) / self.model_error
            if self.vehicle == "quad":
                signs["kT"] *= min(self.model_error, smf.CAL_THRUST) / self.model_error
        return (BoatModel if self.vehicle == "usv" else QuadModel)(self.model_error, signs, base=base)

    def reset(self, new_seed=None):
        super().reset(new_seed)
        nm = 2 if self.vehicle == "usv" else 4
        base = 1000 * self.seed + (0 if self.vehicle == "usv" else 500)
        if self.drone == "ko":                           # as model lab 2: rotor speed in rev/min, sigma 30 rpm
            self.rpm = Sensor("Rotor speed", nm, "rpm", 50, sigma=30.0, seed=base + 7, max_rate=50)
        else:
            self.rpm = Sensor("Propeller speed", nm, "rev/s", 50, sigma=RPM_SIGMA[self.vehicle], seed=base + 7,
                              max_rate=50)
        self.model = self.make_model()
        aid = self.aid or getattr(self, "aid_used", None) or (
            ModelAidSettings(self.vehicle) if self.LEGACY else smf.StudioAidSettings(self.vehicle))   # kept over Restart
        self.aid_used = aid                              # shared by the model filters (sliders change it live)
        if self.second == "alt":
            other = "eskf" if self.filter_type == "ekf" else "ekf"
            self.kfm = FILTER_CLASSES[(self.vehicle, other)](self.settings)
        elif self.LEGACY:
            self.kfm = (BoatModelEKF if self.vehicle == "usv" else QuadModelEKF)(self.settings, self.model, aid)
        else:
            self.kfm = smf.green(self.vehicle, self.settings, self.model, aid, filter_type=self.filter_type)   # architecture A (Hegrenaes + adaptive R)
        if self.third and self.LEGACY:
            self.kfc = (BoatCurrentEKF if self.vehicle == "usv" else QuadWindEKF)(self.settings, self.model, aid)
        elif self.third:
            self.kfc = smf.purple(self.vehicle, self.settings, self.model, aid, filter_type=self.filter_type)   # + current / wind + model error b
        if self.third:
            self.hc = ModelHistory()
            self.trail_c = []
        self.kfo = None
        if self.third and self.coop_cfg is not None and not self.LEGACY:
            self.kfo = smf.coop(self.vehicle, self.settings, self.model, aid, self.coop_cfg, filter_type=self.filter_type)
            self.ho = ModelHistory()
            self.trail_o = []
            self.raw = {}                                     # latest RAW samples, for the radio packet
        self.cpu = {"normal": 0.0, "second": 0.0, "third": 0.0, "coop": 0.0}   # seconds inside each filter
        self.n_steps = 0
        self.hm = ModelHistory()
        self.trail_m = []
        self._g_full = None

    def set_model_error(self, eps):
        """New wrong model (takes effect after Restart)."""
        self.model_error = float(eps)

    def set_steer(self, which):
        assert which in ("normal", "model") or (which == "current" and self.third) or \
            (which == "coop" and self.kfo is not None)
        self.steer = which

    def _steer_model_kf(self):
        """The model filter the pilot uses: green (model), purple (current) or teal (coop)."""
        return {"current": self.kfc, "coop": self.kfo}.get(self.steer, self.kfm)

    # ------------------------------------------------------------------ the pilot
    def pilot_view(self):
        if self.pilot_mode == "truth" or self.steer == "normal":
            return super().pilot_view()
        k = self._steer_model_kf()
        if not k.ready:
            return self.x
        if self.vehicle == "quad":
            w = (self._g if self._g is not None else np.zeros(3)) - k.bg
            return np.r_[k.p, k.v, k.q, w, self.x[13:17]]
        x = k.x
        uv = rot2d(x[IPSI]).T @ x[IV]
        r = (self._g if self._g is not None else 0.0) - x[IBG]
        return np.array([x[0], x[1], x[IPSI], uv[0], uv[1], r, 0.0, 0.0])

    def steering_kf(self):
        if self.pilot_mode != "estimate" or self.steer == "normal":
            return self.kf
        return self._steer_model_kf()

    # ------------------------------------------------------------------ one run
    def advance(self, sim_dt):
        target = self.t + sim_dt
        dt = self.DT
        kf, km = self.kf, self.kfm
        boat = self.vehicle == "usv"
        while self.t < target - 1e-9:
            c = self.pilot
            ready = self.steering_kf().ready
            if boat:
                if self.pilot_mode == "estimate" and not ready:
                    T = np.zeros(2)
                else:
                    xv = self.pilot_view()
                    T = c(xv, dt)
                    if c.done:
                        c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                        T = c(xv, dt)
                self.T = T
                self.x = self.usv.step(self.x, T, self.t, dt, self.current)
            else:
                if c.done:
                    c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                c.cmd_tau = 0.5 if self.drone == "ko" else 0.0  # Same physical LPF for truth & estimate
                c.nav_degrade = self.nav_degrade()
                T = c(self.pilot_view(), dt)
                self.T = T
                self.x = self.quad.step(self.x, T, self.t, dt, self.current)
            self.t += dt
            if self.outage_end is not None and self.t >= self.outage_end - 1e-9:
                self.set_gnss(True)
            # sensors
            if boat:
                tru = usv_truth(self.usv, self.x, self.T, self.t, self.current)
                n_true = boat_rpm_from_thrust(self.x[6:8])
                a_n = rot2d(self.x[2]) @ tru["accel"][:2]
            else:
                tru = quad_truth(self.quad, self.x, self.t, self.current)
                n_true = self.x[13:17].copy() if self.drone == "ko" else quad_rpm_from_thrust(self.x[13:17])
                a_n = (quat_to_rot(self.x[6:10]) @ tru["accel"] + G_NED)[:2]
            m = {k: s.sample(self.t, tru[k]) for k, s in self.suite.items()}
            n_meas = self.rpm.sample(self.t, n_true)
            if self.a_prev is not None:
                j = np.hypot(*(a_n - self.a_prev)) / dt
                self.j2_acc += j * j * dt
                self.jmax_acc = max(self.jmax_acc, j)
            self.a_prev = a_n
            # start both filters at the same moment
            if not kf.ready:
                if boat:
                    if m["gnss_pos"] is not None and m["mag"] is not None:
                        kf.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                        km.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                        if self.third:
                            self.kfc.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                        if self.kfo is not None:
                            self.kfo.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                else:
                    if all(m[k] is not None for k in ("gnss_pos", "accel", "mag", "baro")):
                        kf.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                        km.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                        if self.third:
                            self.kfc.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                        if self.kfo is not None:
                            self.kfo.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                if n_meas is not None and self.second == "model":
                    km.set_rpm(n_meas)
                    if self.third:
                        self.kfc.set_rpm(n_meas)
                    if self.kfo is not None:
                        self.kfo.set_rpm(n_meas)
                continue
            if n_meas is not None and self.second == "model":
                km.set_rpm(n_meas)
                if self.third:
                    self.kfc.set_rpm(n_meas)
                if self.kfo is not None:
                    self.kfo.set_rpm(n_meas)
            if m["gyro"] is not None:
                self._g = m["gyro"][2] if boat else m["gyro"]
            if m["accel"] is not None:
                self._a = m["accel"][:2] if boat else m["accel"]
            pc = time.perf_counter
            t_n = t_s = 0.0
            if self._g is not None and self._a is not None:
                c0 = pc(); kf.predict(self._g, self._a, dt); c1 = pc(); km.predict(self._g, self._a, dt); c2 = pc()
                t_n += c1 - c0; t_s += c2 - c1
            if m["gnss_pos"] is not None and m["gnss_vel"] is not None:
                zp = m["gnss_pos"][:2] if boat else m["gnss_pos"]
                zv = m["gnss_vel"][:2] if boat else m["gnss_vel"]
                c0 = pc(); kf.update_gnss(zp, zv); c1 = pc(); km.update_gnss(zp, zv); c2 = pc()
                t_n += c1 - c0; t_s += c2 - c1
                self.gnss_fixes.append((self.t, m["gnss_pos"][0], m["gnss_pos"][1], self.x[0], self.x[1]))
            if m["mag"] is not None:
                c0 = pc(); kf.update_mag(m["mag"][0]); c1 = pc(); km.update_mag(m["mag"][0]); c2 = pc()
                t_n += c1 - c0; t_s += c2 - c1
            if not boat and m["baro"] is not None:
                c0 = pc(); kf.update_baro(m["baro"][0]); c1 = pc(); km.update_baro(m["baro"][0]); c2 = pc()
                t_n += c1 - c0; t_s += c2 - c1
            if self.second == "model" and km.aid_due(self.t) and self._g is not None:
                c0 = pc(); km.update_model(self.t, self._g); t_s += pc() - c0
            if self.third:
                c0 = pc()
                self._step_third(m, dt, boat)
                self.cpu["third"] += pc() - c0
            if self.kfo is not None:
                c0 = pc()
                self._step_third(m, dt, boat, self.kfo)
                self.cpu["coop"] += pc() - c0
                for key in ("gnss_pos", "gnss_vel", "mag", "baro"):
                    v = m.get(key)
                    if v is not None:
                        self.raw[key] = (self.t, np.array(v, float))
            self.cpu["normal"] += t_n; self.cpu["second"] += t_s; self.n_steps += 1
            self.cpu_filter += t_n; self.n_filter_steps += 1          # the normal filter, as in FilterWorld
            if self.t >= self.next_log - 1e-9:
                self.next_log += self.LOG_DT
                if boat:
                    self._log()
                else:
                    self._log_quad()
                self._log_model()
                if self.third:
                    self._log_model(self.kfc, self.hc, self.trail_c)
                if self.kfo is not None:
                    self._log_model(self.kfo, self.ho, self.trail_o)

    def _step_third(self, m, dt, boat, k=None):
        """The third (and the coop) filter gets exactly the same sensor samples as the other two."""
        k = self.kfc if k is None else k
        if self._g is not None and self._a is not None:
            k.predict(self._g, self._a, dt)
        if m["gnss_pos"] is not None and m["gnss_vel"] is not None:
            k.update_gnss(m["gnss_pos"][:2] if boat else m["gnss_pos"], m["gnss_vel"][:2] if boat else m["gnss_vel"])
        if m["mag"] is not None:
            k.update_mag(m["mag"][0])
        if not boat and m["baro"] is not None:
            k.update_baro(m["baro"][0])
        if k.aid_due(self.t) and self._g is not None:
            k.update_model(self.t, self._g)

    # ------------------------------------------------------------------ logging of the model-based filter
    def _log_model(self, km=None, hist=None, trail=None):
        km = self.kfm if km is None else km
        hist = self.hm if hist is None else hist
        trail = self.trail_m if trail is None else trail
        x = self.x
        sig = km.sigma()
        nan3 = np.full(3, np.nan)
        ms = km.model_state() if self.second == "model" else dict(
            u_m=np.nan, v_m=np.nan, r_m=np.nan, vm=nan3, wm=nan3, sb=np.nan, sb_cal=np.nan, nis=np.nan)
        last = {k: self.hist.d[k][-1] for k in TRUTH_FIELDS}          # truth: the same as the normal filter's row
        if self.vehicle == "usv":
            e = km.x
            eN, eE = e[0], e[1]
            Vc = self.current(x[0], x[1], self.t)
            flow = Vc
            ur, vr = x[3:5] - rot2d(x[2]).T @ Vc
            est = dict(eN=eN, eE=eE, sN=sig[0], sE=sig[1], sNE=km.P[0, 1], evN=e[2], evE=e[3], svN=sig[2], svE=sig[3],
                       epsi=e[IPSI], spsi=sig[IPSI], ebg=e[IBG], sbg=sig[IBG], ebax=e[6], ebay=e[7], sbax=sig[6],
                       sbay=sig[7], ecN=e[8], ecE=e[9], scN=sig[8], scE=sig[9], ecpsi=e[10], scpsi=sig[10],
                       ealt=np.nan, salt=np.nan, mu=ms["u_m"], mv=ms["v_m"], mu_true=ur, mv_true=vr, mw=ms["r_m"],
                       mw_true=x[5])
        else:
            eN, eE = km.p[0], km.p[1]
            flow = self.current(x[0:3], self.t)
            vair = x[3:6] - flow
            est = dict(eN=eN, eE=eE, sN=sig[0], sE=sig[1], sNE=km.P[0, 1], evN=km.v[0], evE=km.v[1], svN=sig[3],
                       svE=sig[4], epsi=yaw_of(km.q), spsi=km.yaw_sigma(), ebg=km.bg[2], sbg=sig[14], ebax=km.ba[0],
                       ebay=km.ba[1], sbax=sig[9], sbay=sig[10], ecN=km.cp[0], ecE=km.cp[1], scN=sig[15], scE=sig[16],
                       ecpsi=km.cpsi, scpsi=sig[18], ealt=-km.p[2], salt=sig[2], mu=ms["vm"][0], mv=ms["vm"][1],
                       mu_true=vair[0], mv_true=vair[1], mw=ms["wm"][2], mw_true=x[12])
        est["xte_est"] = self.xte(eN, eE)
        est.update(fN=ms.get("fN", np.nan), fE=ms.get("fE", np.nan), sfN=ms.get("s_fN", np.nan),
                   sfE=ms.get("s_fE", np.nan), fN_true=flow[0], fE_true=flow[1])
        hist.add(sb=ms["sb"], sb_cal=ms["sb_cal"], nis=ms["nis"], **last, **est)
        if len(trail) == 0 or self.t - trail[-1][0] >= 0.5:
            trail.append((self.t, eN, eE, float(self.gnss_on)))

    def est_pos_current(self):
        k = self.kfc
        return (k.p[0], k.p[1]) if self.vehicle == "quad" else (k.x[0], k.x[1])

    def errors_current(self):
        h = self.hist.arrays()
        hc = self.hc.arrays()
        n = min(len(h["t"]), len(hc["t"]))
        return h, hc, np.hypot(hc["eN"][:n] - h["pN"][:n], hc["eE"][:n] - h["pE"][:n])

    def est_pos_model(self):
        k = self.kfm
        return (k.p[0], k.p[1]) if self.vehicle == "quad" else (k.x[0], k.x[1])

    def errors_model(self):
        h = self.hist.arrays()
        hm = self.hm.arrays()
        n = min(len(h["t"]), len(hm["t"]))
        err = np.hypot(hm["eN"][:n] - h["pN"][:n], hm["eE"][:n] - h["pE"][:n])
        return h, hm, err


# ============================================================================= numbers
def gorska_jerk(t, N, E, t0, t1, rate=5.0):
    """Jerk cost of a trajectory as in Gorska & Theotokatos (2026), eq. 14: J = integral |j|^2 dt.

    j = third time derivative of the horizontal position, from the third finite difference of
    positions sampled at `rate` (5 Hz, the GNSS rate, so raw GNSS and filters are treated alike).
    Returns J [m^2/s^5] and the largest |j| [m/s^3] in t0 < t <= t1.
    """
    t, N, E = (np.asarray(a, float) for a in (t, N, E))
    m = (t > t0 - 3.5 / rate) & (t <= t1 + 1e-6)
    t, N, E = t[m], N[m], E[m]
    if len(t) < 5:
        return np.nan, np.nan
    # resample on a regular 5 Hz grid (positions are logged at 10 Hz; GNSS fixes come at 5 Hz)
    g = np.arange(np.ceil(t[0] * rate) / rate, t[-1] + 1e-9, 1.0 / rate)
    if len(g) < 5:
        return np.nan, np.nan
    Ng, Eg = np.interp(g, t, N), np.interp(g, t, E)
    h = 1.0 / rate
    jN = (Ng[3:] - 3 * Ng[2:-1] + 3 * Ng[1:-2] - Ng[:-3]) / h ** 3
    jE = (Eg[3:] - 3 * Eg[2:-1] + 3 * Eg[1:-2] - Eg[:-3]) / h ** 3
    tj = g[3:]
    k = (tj > t0) & (tj <= t1 + 1e-6)
    if not k.any():
        return np.nan, np.nan
    j2 = jN[k] ** 2 + jE[k] ** 2
    return float(np.sum(j2) * h), float(np.sqrt(j2.max()))


def gorska_table(w, t0, t1):
    """Jerk cost J and max jerk of: true path, raw GNSS, normal filter, model-based filter."""
    h = w.hist.arrays(); hm = w.hm.arrays()
    out = {"true": gorska_jerk(h["t"], h["pN"], h["pE"], t0, t1),
           "normal": gorska_jerk(h["t"], h["eN"], h["eE"], t0, t1),
           "model": gorska_jerk(hm["t"], hm["eN"], hm["eE"], t0, t1)}
    fx = np.array([f for f in w.gnss_fixes if t0 - 1.0 < f[0] <= t1 + 1e-6]) if w.gnss_fixes else np.zeros((0, 5))
    # raw GNSS only where fixes exist without gaps (it does not exist during an outage)
    if len(fx) > 5 and np.max(np.diff(fx[:, 0])) < 0.21:
        out["gnss"] = gorska_jerk(fx[:, 0], fx[:, 1], fx[:, 2], t0, t1)
    else:
        out["gnss"] = (np.nan, np.nan)
    return out


def outage_numbers(w, t0, dur, marks=(30, 60, 120, 300)):
    """Position errors of both filters during one outage [t0, t0 + dur]."""
    h, hm, errm = w.errors_model()
    _, err = w.errors()
    n = len(errm)
    t = h["t"][:n]; err = err[:n]
    r2n = 2 * np.hypot(h["sN"][:n], h["sE"][:n])
    r2m = 2 * np.hypot(hm["sN"][:n], hm["sE"][:n])
    inside = (t > t0) & (t <= t0 + dur + 1e-6)
    out = {}
    for mk in marks:
        if mk <= dur:
            i = int(np.flatnonzero(t <= t0 + mk - 1e-6)[-1])      # last sample still inside the outage
            seg = (t > t0) & (t <= t0 + mk + 1e-6)
            dist = np.sum(np.hypot(np.diff(h["pN"][:n][seg]), np.diff(h["pE"][:n][seg])))
            out[mk] = dict(normal=float(err[i]), model=float(errm[i]), dist=float(dist),
                           r2_normal=float(r2n[i]), r2_model=float(r2m[i]))
    out["max_normal"] = float(err[inside].max()); out["max_model"] = float(errm[inside].max())
    out["inside_normal"] = float(np.mean(err[inside] <= r2n[inside]))
    out["inside_model"] = float(np.mean(errm[inside] <= r2m[inside]))
    out["rmse_normal"] = float(np.sqrt(np.mean(err[inside] ** 2)))
    out["rmse_model"] = float(np.sqrt(np.mean(errm[inside] ** 2)))
    return out


def run_pair(seed=1, vehicle="usv", steer="normal", current_on=False, model_error=0.0, t_end=600.0,
             outage=None, pilot_mode="estimate", aid=None, filter_type="ekf", second="model"):
    w = ModelWorld(seed=seed, vehicle=vehicle, steer=steer, current_on=current_on, model_error=model_error,
                   pilot_mode=pilot_mode, aid=aid, filter_type=filter_type, second=second)
    if outage is None:
        w.advance(t_end)
        return w
    t0, dur = outage
    w.advance(t0)
    w.start_timed_outage(dur)
    w.advance(t_end - t0)
    return w
