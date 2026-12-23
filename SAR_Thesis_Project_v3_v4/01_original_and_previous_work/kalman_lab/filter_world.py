"""
filter_world.py -- A vehicle (boat or drone), its pilot, its sensors and its Kalman filter, run together.

Same vehicles, same paths, same sensors and same random numbers as in
sensor_lab.py. The new thing: the sensor outputs are fed to a Kalman filter
    boat  (vehicle="usv"):  EKF PlanarINSEKF (11 states)  or ESKF BoatESKF (11 error states)
    drone (vehicle="quad"): EKF QuadQuatEKF (21 states, quaternion in the state)
                            or ESKF QuadINSEKF (20 error states)
    chosen with filter_type = "ekf" (default) or "eskf" (nav_filter.FILTER_CLASSES)

Closed loop (default): the pilot steers with the FILTER ESTIMATE, as a real boat
would. So navigation errors now move the boat: in a GNSS outage the boat follows
a drifting estimate and leaves the planned path without knowing it.
Switch pilot_mode to "truth" for scenario S0 (pilot reads the true state).

The water current (boat) or the wind (drone) acts on the TRUE vehicle only (the
filter knows nothing about it) and can be switched on and off.

Smoothness (as in Gorska & Theotokatos, 2026): jerk = time derivative of the
boat's true acceleration; jerk cost J = integral of |jerk|^2 dt.
"""
import time

import numpy as np

from usv_3dof import USV3DOF, rot2d, wrap_angle
from quadrotor_6dof import Quadrotor6DOF, quat_to_rot, quat_to_euler
from controllers import USVWaypointController, QuadWaypointController
from environment import CurrentField, no_current, WindField, no_wind
from sensors import make_suite, usv_truth, quad_truth
from nav_filter import (PlanarINSEKF, FilterSettings, IP, IV, IPSI, IBG, IBA, ICP, ICM,
                        QuadINSEKF, QuadFilterSettings, G_NED, yaw_of, QCM, FILTER_CLASSES)


def lawnmower(x0, y0, length, spacing, n_legs):
    pts = []
    for i in range(n_legs):
        y = y0 + i * spacing
        a, b = (x0, x0 + length) if i % 2 == 0 else (x0 + length, x0)
        pts += [[a, y], [b, y]]
    return pts


USV_WP = [[0.0, 0.0]] + lawnmower(0, 0, 300, 60, 4)      # identical to sensor_lab.py
QUAD_WP = [[0.0, -60.0, -50.0]] + [[a, b, -50.0] for a, b in lawnmower(0, -60, 400, 100, 4)]   # sensor_lab.py


def _segments(wp):
    w = np.array(wp, float)[:, :2]
    keep = np.hypot(*(w[1:] - w[:-1]).T) > 1e-9                     # drop zero-length legs
    return w[:-1][keep], w[1:][keep]


SEGMENTS = {"usv": _segments(USV_WP), "quad": _segments(QUAD_WP)}


def distance_to_path(N, E, vehicle="usv", seg=None):
    """Shortest horizontal distance from (N, E) to the planned path (all legs of the lawnmower).
    seg: the legs of another path (_segments(wp)); default: the standard path of the vehicle."""
    _A, _B = seg if seg is not None else SEGMENTS[vehicle]
    p = np.array([N, E])
    d = _B - _A
    s = np.clip(np.einsum("ij,ij->i", p - _A, d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
    q = _A + s[:, None] * d
    return float(np.min(np.hypot(q[:, 0] - N, q[:, 1] - E)))


class History:
    """Everything we want to plot, stored 10 times per second."""
    FIELDS = ("t", "pN", "pE", "eN", "eE", "sN", "sE", "sNE", "vN", "vE", "evN", "evE", "svN", "svE",
              "psi", "epsi", "spsi", "bg", "ebg", "sbg", "bax", "bay", "ebax", "ebay", "sbax", "sbay", "gnss",
              "cN", "cE", "ecN", "ecE", "scN", "scE", "cpsi", "ecpsi", "scpsi",
              "xte", "xte_est", "jerk", "jmax", "Jcum", "pilot_est", "cur", "alt", "ealt", "salt")

    def __init__(self):
        self.d = {k: [] for k in self.FIELDS}

    def add(self, **kw):
        for k, v in kw.items():
            self.d[k].append(v)

    def arrays(self):
        return {k: np.asarray(v, float) for k, v in self.d.items()}

    def tail(self, fields, seconds, log_dt=0.1):
        """Only the last `seconds` of some fields (fast: no copy of the whole history)."""
        n = len(self.d["t"])
        i0 = max(0, n - int(seconds / log_dt) - 2)
        return {k: np.asarray(self.d[k][i0:], float) for k in fields}

    def __len__(self):
        return len(self.d["t"])


class FilterWorld:
    DT = 0.01                # 100 Hz: the IMU gets a sample every step
    LOG_DT = 0.1

    def __init__(self, seed=1, settings=None, pilot_mode="estimate", current_on=True, vehicle="usv",
                 filter_type="ekf", drone="six", wp=None):
        """drone (only for vehicle="quad"): "six" = quadrotor_6dof.Quadrotor6DOF (old labs, default) or
        "ko" = ko_quad.KoQuad, the drone of Ko et al. (2019) exactly as in model lab 2 (main studio)."""
        assert vehicle in ("usv", "quad") and filter_type in ("ekf", "eskf") and drone in ("six", "ko")
        self.drone = drone if vehicle == "quad" else None
        if wp is not None:                   # own path (studio: lab 3's 5 x 5 km lawnmower); ModelWorld sets it itself
            self.wp_override = wp
        self.vehicle = vehicle
        self.filter_type = filter_type      # "ekf" (default) or "eskf" (error-state form), see nav_filter.py
        self.seed = seed
        if vehicle == "usv":
            self.usv = USV3DOF()
            self.current_field = CurrentField()
            self.env_name = "Water current"
            self.settings = settings or FilterSettings()
        else:
            self.quad = Quadrotor6DOF() if drone == "six" else __import__("ko_quad").KoQuad()
            self.current_field = WindField()
            self.env_name = "Wind"
            self.settings = settings or QuadFilterSettings()
        self.pilot_mode = pilot_mode
        self.set_current(current_on)
        self.suite = make_suite(vehicle, seed)
        self.gnss_on = True
        self.outage_end = None           # time when a timed outage ends (None = no timed outage)
        self.reset()

    # ----------------------------------------------------------- control
    def reset(self, new_seed=None):
        if new_seed is not None:
            shift = 1000 * (new_seed - self.seed)
            self.seed = new_seed
            for s in self.suite.values():
                s.reset(seed=s.seed + shift)
        else:
            for s in self.suite.values():
                s.reset()
        self.t = 0.0
        if hasattr(getattr(self, "flow_wrap", None), "t_on"):
            self.flow_wrap.t_on = None           # the "change in a GNSS outage" starts again after Restart
        wp = getattr(self, "wp_override", None)      # own search path (cooperative tab), else the standard one
        if self.vehicle == "usv":
            path = [list(p[:2]) for p in wp] if wp else USV_WP
            self.seg = _segments(path)
            self.x = self.usv.initial_state()
            if wp:                                    # start on the first waypoint, facing the first leg
                d = np.array(path[1]) - np.array(path[0])
                self.x = self.usv.initial_state(N=path[0][0], E=path[0][1], psi=float(np.arctan2(d[1], d[0])))
            self.pilot = USVWaypointController(self.usv, path, U_d=1.5)
            self.T = np.zeros(2)
            self.kf = FILTER_CLASSES[("usv", self.filter_type)](self.settings)
        else:
            path = [list(p) for p in wp] if wp else QUAD_WP
            self.seg = _segments(path)
            self.x = self.quad.initial_state(pos=path[0])
            # nose along the active leg (slewed at 30 deg/s), as a search drone with a forward camera flies and as
            # in Ko's flights. The turns also let a filter tell a model error (fixed to the body) from the wind
            # (fixed to the earth). pilot.follow = False keeps the nose to the north (old behaviour).
            from ko_quad import CourseYawController, scaled_controller_gains
            if self.drone == "ko":                    # exactly as model lab 2 (m2_world.M2World.reset)
                self.pilot = CourseYawController(scaled_controller_gains(
                    QuadWaypointController(self.quad, path, v_max=10.0, max_tilt_deg=35.0), self.quad.p.J))
                self.x = self._settle_hover(np.asarray(path[0], float), np.asarray(path[1], float))
            else:
                self.pilot = CourseYawController(QuadWaypointController(self.quad, path))
            self.T = np.zeros(4)
            self.kf = FILTER_CLASSES[("quad", self.filter_type)](self.settings)
        self.hist = History()
        self.next_log = 0.0
        self.trail = []
        self.gnss_fixes = []             # (t, z_N, z_E, true N, true E) of every fix the filter received
        self.outages = []                # [start, end] of every outage (end None while running)
        self.set_gnss(True)
        self.outage_end = None
        self._g = self._a = None
        self.a_prev = None               # true acceleration at the previous step (for jerk)
        self.j2_acc, self.jmax_acc = 0.0, 0.0
        self.Jcum = 0.0                  # jerk cost since start, integral of |jerk|^2 dt
        self.cpu_filter, self.n_filter_steps = 0.0, 0   # seconds spent inside the Kalman filter, IMU steps

    def steering_kf(self):
        return self.kf

    def nav_degrade(self):
        """Ko drone, pilot on a filter estimate: 0 while the steering filter's own 1-sigma horizontal velocity
        uncertainty is below 0.5 m/s, rising to 1 at 2 m/s (see controllers.QuadWaypointController.nav_degrade)."""
        if self.drone != "ko" or self.pilot_mode != "estimate":
            return 0.0
        k = self.steering_kf()
        if not k.ready:
            return 0.0
        s = float(np.sqrt(max(k.P[3, 3] + k.P[4, 4], 0.0)))
        return float(np.clip((s - 0.5) / 1.5, 0.0, 1.0))

    def xte(self, N, E):
        """Distance from (N, E) to THIS world's planned path (standard path or its own path wp)."""
        return distance_to_path(N, E, self.vehicle, seg=getattr(self, "seg", None))

    def _settle_hover(self, p0, p1, T=20.0):
        """Ko drone (as model lab 2): a real drone is already hovering steadily (tilted into the wind) before the
        mission starts: 20 s on the start point, facing the first leg, before t = 0 (no sensors, no filters)."""
        from ko_quad import scaled_controller_gains
        d = p1[:2] - p0[:2]
        yaw = float(np.arctan2(d[1], d[0]))
        hold = scaled_controller_gains(QuadWaypointController(self.quad, [p0, p0], v_max=10.0, max_tilt_deg=35.0),
                                       self.quad.p.J)
        hold.yaw_d = yaw
        x = self.quad.initial_state(pos=p0, euler=(0.0, 0.0, yaw))
        t = -T
        while t < -1e-9:
            x = self.quad.step(x, hold(x, self.DT), t, self.DT, self.current)
            t += self.DT
        self.pilot.yaw_cmd = yaw
        return x

    def set_current(self, on):
        self.current_on = bool(on)
        off = no_current if self.vehicle == "usv" else no_wind
        # flow_wrap (set by studio_engine.Engine.apply_env, None by default): the same field with the options
        # "Dryden turbulence" and "change in a GNSS outage". current_field stays the plain field (sliders, pictures).
        fw = getattr(self, "flow_wrap", None)
        self.current = (fw if fw is not None else self.current_field) if self.current_on else off

    def set_pilot(self, mode):
        assert mode in ("estimate", "truth")
        self.pilot_mode = mode

    def pilot_view(self):
        """The state the pilot steers with: the filter estimate (closed loop) or the truth (S0).

        The controller needs [N, E, psi, u, v, r]. From the filter:
            [u, v] = R(psi)^T [vN, vE]       (body-frame velocity from the NED estimate)
            r      = gyro_z - b_g            (bias-corrected gyro reading)
        """
        if self.pilot_mode == "truth" or not self.kf.ready:
            return self.x
        if self.vehicle == "quad":
            # the drone pilot needs [p, v, q, omega]; omega = gyro - b_g. Motor states are the actuators' own.
            k = self.kf
            w = (self._g if self._g is not None else np.zeros(3)) - k.bg
            return np.r_[k.p, k.v, k.q, w, self.x[13:17]]
        k = self.kf.x
        uv = rot2d(k[IPSI]).T @ k[IV]
        r = (self._g if self._g is not None else 0.0) - k[IBG]
        return np.array([k[0], k[1], k[IPSI], uv[0], uv[1], r, 0.0, 0.0])

    def set_gnss(self, on):
        if on == self.gnss_on and (self.outages or on):
            return
        self.gnss_on = on
        for k in ("gnss_pos", "gnss_vel"):
            self.suite[k].enabled = on
        if not on:
            fw = getattr(self, "flow_wrap", None)
            if hasattr(fw, "arm") and getattr(self, "current_on", False):
                fw.arm(self.t)                   # option: the current / wind changes 10 s after the GNSS loss
            self.outages.append([self.t, None])
        elif self.outages and self.outages[-1][1] is None:
            self.outages[-1][1] = self.t
        if on:
            self.outage_end = None

    def start_timed_outage(self, duration):
        self.set_gnss(False)
        self.outage_end = self.t + duration

    # ----------------------------------------------------------- one run
    def advance(self, sim_dt):
        if self.vehicle == "quad":
            return self._advance_quad(sim_dt)
        target = self.t + sim_dt
        dt = self.DT
        kf = self.kf
        while self.t < target - 1e-9:
            # 1) the pilot steers with the filter estimate (or the truth in S0)
            c = self.pilot
            if self.pilot_mode == "estimate" and not kf.ready:
                T = np.zeros(2)                    # wait for the filter to start
            else:
                xv = self.pilot_view()
                T = c(xv, dt)
                if c.done:
                    c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                    T = c(xv, dt)
            self.T = T
            self.x = self.usv.step(self.x, T, self.t, dt, self.current)
            self.t += dt
            if self.outage_end is not None and self.t >= self.outage_end - 1e-9:
                self.set_gnss(True)
            # 2) the sensors see the true state
            tru = usv_truth(self.usv, self.x, self.T, self.t, self.current)
            m = {k: s.sample(self.t, tru[k]) for k, s in self.suite.items()}
            # smoothness: jerk of the TRUE motion (true acceleration in North-East)
            a_n = rot2d(self.x[2]) @ tru["accel"][:2]
            if self.a_prev is not None:
                j = np.hypot(*(a_n - self.a_prev)) / dt
                self.j2_acc += j * j * dt
                self.jmax_acc = max(self.jmax_acc, j)
            self.a_prev = a_n
            # 3) the filter sees only the measurements
            if not kf.ready:
                if m["gnss_pos"] is not None and m["mag"] is not None:
                    kf.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                continue
            if m["gyro"] is not None:
                self._g = m["gyro"][2]
            if m["accel"] is not None:
                self._a = m["accel"][:2]
            c0 = time.perf_counter()
            if self._g is not None and self._a is not None:
                kf.predict(self._g, self._a, dt)
            if m["gnss_pos"] is not None and m["gnss_vel"] is not None:
                kf.update_gnss(m["gnss_pos"][:2], m["gnss_vel"][:2])
                self.gnss_fixes.append((self.t, m["gnss_pos"][0], m["gnss_pos"][1], self.x[0], self.x[1]))
            if m["mag"] is not None:
                kf.update_mag(m["mag"][0])
            self.cpu_filter += time.perf_counter() - c0; self.n_filter_steps += 1
            # 4) log
            if self.t >= self.next_log - 1e-9:
                self.next_log += self.LOG_DT
                self._log()

    def _advance_quad(self, sim_dt):
        target = self.t + sim_dt
        dt = self.DT
        kf = self.kf
        while self.t < target - 1e-9:
            # 1) the pilot steers with the filter estimate (or the truth in S0)
            c = self.pilot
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
            # 2) the sensors see the true state
            tru = quad_truth(self.quad, self.x, self.t, self.current)
            m = {k: s.sample(self.t, tru[k]) for k, s in self.suite.items()}
            # smoothness: jerk of the TRUE motion (true acceleration in NED, horizontal)
            a_n = (quat_to_rot(self.x[6:10]) @ tru["accel"] + G_NED)[:2]
            if self.a_prev is not None:
                j = np.hypot(*(a_n - self.a_prev)) / dt
                self.j2_acc += j * j * dt
                self.jmax_acc = max(self.jmax_acc, j)
            self.a_prev = a_n
            # 3) the filter sees only the measurements
            if not kf.ready:
                if all(m[k] is not None for k in ("gnss_pos", "accel", "mag", "baro")):
                    kf.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                continue
            if m["gyro"] is not None:
                self._g = m["gyro"]
            if m["accel"] is not None:
                self._a = m["accel"]
            c0 = time.perf_counter()
            if self._g is not None and self._a is not None:
                kf.predict(self._g, self._a, dt)
            if m["gnss_pos"] is not None and m["gnss_vel"] is not None:
                kf.update_gnss(m["gnss_pos"], m["gnss_vel"])
                self.gnss_fixes.append((self.t, m["gnss_pos"][0], m["gnss_pos"][1], self.x[0], self.x[1]))
            if m["mag"] is not None:
                kf.update_mag(m["mag"][0])
            if m["baro"] is not None:
                kf.update_baro(m["baro"][0])
            self.cpu_filter += time.perf_counter() - c0; self.n_filter_steps += 1
            # 4) log
            if self.t >= self.next_log - 1e-9:
                self.next_log += self.LOG_DT
                self._log_quad()

    def _log_quad(self):
        kf, x = self.kf, self.x
        sig = kf.sigma()
        bg, ba = self.true_biases()
        cp, cm = self.true_slow_errors()
        self.Jcum += self.j2_acc
        self.hist.add(t=self.t, pN=x[0], pE=x[1], eN=kf.p[0], eE=kf.p[1], sN=sig[0], sE=sig[1], sNE=kf.P[0, 1],
                      vN=x[3], vE=x[4], evN=kf.v[0], evE=kf.v[1], svN=sig[3], svE=sig[4],
                      psi=quat_to_euler(x[6:10])[2], epsi=yaw_of(kf.q), spsi=kf.yaw_sigma(),
                      bg=bg, ebg=kf.bg[2], sbg=sig[14], bax=ba[0], bay=ba[1],
                      ebax=kf.ba[0], ebay=kf.ba[1], sbax=sig[9], sbay=sig[10], gnss=float(self.gnss_on),
                      cN=cp[0], cE=cp[1], ecN=kf.cp[0], ecE=kf.cp[1], scN=sig[15], scE=sig[16],
                      cpsi=cm, ecpsi=kf.cpsi, scpsi=sig[QCM],
                      xte=self.xte(x[0], x[1]), xte_est=self.xte(kf.p[0], kf.p[1]),
                      jerk=np.sqrt(self.j2_acc / self.LOG_DT), jmax=self.jmax_acc, Jcum=self.Jcum,
                      pilot_est=float(self.pilot_mode == "estimate"), cur=float(self.current_on),
                      alt=-x[2], ealt=-kf.p[2], salt=sig[2])
        self.j2_acc, self.jmax_acc = 0.0, 0.0
        if len(self.trail) == 0 or self.t - self.trail[-1][0] >= 0.5:
            self.trail.append((self.t, x[0], x[1], kf.p[0], kf.p[1], float(self.gnss_on)))

    def est_pos(self):
        """Estimated North, East (both vehicles)."""
        return (self.kf.p[0], self.kf.p[1]) if self.vehicle == "quad" else (self.kf.x[0], self.kf.x[1])

    def true_biases(self):
        bg = self.suite["gyro"].bias.value()[2]
        ba = self.suite["accel"].bias.value()[:2]
        return bg, ba

    def true_slow_errors(self):
        gp = self.suite["gnss_pos"]
        cp = gp.bias.value(gp.axis_scale)[:2]
        cm = self.suite["mag"].bias.value()[0]
        return cp, cm

    def _log(self):
        kf, x = self.kf, self.x
        P = kf.P
        sig = kf.sigma()
        vn, ve = rot2d(x[2]) @ x[3:5]
        bg, ba = self.true_biases()
        self.hist.add(t=self.t, pN=x[0], pE=x[1], eN=kf.x[0], eE=kf.x[1], sN=sig[0], sE=sig[1], sNE=P[0, 1],
                      vN=vn, vE=ve, evN=kf.x[2], evE=kf.x[3], svN=sig[2], svE=sig[3],
                      psi=x[2], epsi=kf.x[IPSI], spsi=sig[IPSI],
                      bg=bg, ebg=kf.x[IBG], sbg=sig[IBG], bax=ba[0], bay=ba[1],
                      ebax=kf.x[6], ebay=kf.x[7], sbax=sig[6], sbay=sig[7], gnss=float(self.gnss_on))
        cp, cm = self.true_slow_errors()
        if kf.nx == 11:
            ec, sc = kf.x[ICP], sig[ICP]
            em, sm = kf.x[ICM], sig[ICM]
        else:
            ec, sc, em, sm = np.zeros(2), np.zeros(2), 0.0, 0.0
        self.hist.add(cN=cp[0], cE=cp[1], ecN=ec[0], ecE=ec[1], scN=sc[0], scE=sc[1],
                      cpsi=cm, ecpsi=em, scpsi=sm)
        self.Jcum += self.j2_acc
        self.hist.add(xte=self.xte(x[0], x[1]), xte_est=self.xte(kf.x[0], kf.x[1]),
                      jerk=np.sqrt(self.j2_acc / self.LOG_DT), jmax=self.jmax_acc, Jcum=self.Jcum,
                      pilot_est=float(self.pilot_mode == "estimate"), cur=float(self.current_on),
                      alt=np.nan, ealt=np.nan, salt=np.nan)
        self.j2_acc, self.jmax_acc = 0.0, 0.0
        if len(self.trail) == 0 or self.t - self.trail[-1][0] >= 0.5:
            self.trail.append((self.t, x[0], x[1], kf.x[0], kf.x[1], float(self.gnss_on)))

    # ----------------------------------------------------------- numbers
    def errors(self):
        """Position error, its 2-sigma radius and the GNSS state, per logged sample."""
        h = self.hist.arrays()
        if not len(h["t"]):
            return h, np.array([])
        err = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
        return h, err


def outage_stats(world):
    """For every outage: duration, max position error, error at the end, 2DRMS at the end."""
    h, err = world.errors()
    if not len(err):
        return []
    t = h["t"]
    r2 = 2 * np.hypot(h["sN"], h["sE"])
    out = []
    for a, b in world.outages:
        b_ = world.t if b is None else b
        m = (t > a) & (t <= b_ + 1e-6) & (h["gnss"] < 0.5)       # samples logged while GNSS was off
        if m.sum() < 2:
            continue
        i = np.flatnonzero(m)
        out.append(dict(start=a, end=b, dur=b_ - a, max_err=float(err[m].max()), end_err=float(err[i[-1]]),
                        end_2drms=float(r2[i[-1]]), start_err=float(err[max(i[0] - 1, 0)])))
    return out


def smoothness(world, t0, t1):
    """Jerk cost J [m^2/s^5], max jerk [m/s^3], RMS and max true distance from the path [m] in t0 < t <= t1."""
    h = world.hist.arrays()
    t = h["t"]
    m = (t > t0) & (t <= t1 + 1e-6)
    if m.sum() < 2:
        return dict(J=np.nan, jmax=np.nan, xte_rms=np.nan, xte_max=np.nan)
    return dict(J=float(np.sum(h["jerk"][m] ** 2) * world.LOG_DT), jmax=float(h["jmax"][m].max()),
                xte_rms=float(np.sqrt(np.mean(h["xte"][m] ** 2))), xte_max=float(h["xte"][m].max()),
                xte_est_max=float(h["xte_est"][m].max()))


def run_scenario(seed=1, t_end=600.0, outage=None, settings=None, pilot_mode="estimate", current_on=True,
                 vehicle="usv", filter_type="ekf"):
    """Run without graphics. outage = (start, duration) or None. Returns the world."""
    w = FilterWorld(seed=seed, settings=settings, pilot_mode=pilot_mode, current_on=current_on, vehicle=vehicle,
                    filter_type=filter_type)
    if outage is None:
        w.advance(t_end)
        return w
    t0, dur = outage
    w.advance(t0)
    w.start_timed_outage(dur)
    w.advance(t_end - t0)
    return w
