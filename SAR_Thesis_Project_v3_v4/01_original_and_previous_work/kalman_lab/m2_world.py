"""
m2_world.py -- One vehicle, one set of sensors, THREE filters side by side (second model lab).

    blue   : normal GNSS/INS EKF (nav_filter.py)
    green  : model-based, no current / wind      architecture A (Hegrenaes + adaptive R) or B (Ko)
    purple : model-based + current / wind state   same architecture

All three get exactly the same sensor samples at the same times.

True vehicles
    boat : usv_3dof boat (+ waves from waves.py, off by default), water current from environment.py
    drone: the Ko et al. (2019) quadrotor (ko_quad.py, Ko's coefficients), wind from environment.py
New sensor: propeller / rotor speed (boat rev/s, drone rev/min), 50 Hz, white noise.
"""
import csv
import time

import numpy as np

from usv_3dof import USVParams, rot2d, wrap_angle
from quadrotor_6dof import quat_to_rot, quat_to_euler
from controllers import USVWaypointController, QuadWaypointController
from environment import CurrentField, WindField, no_current, no_wind
from sensors import make_suite, usv_truth, quad_truth, Sensor
from nav_filter import PlanarINSEKF, FilterSettings, QuadQuatEKF, QuadFilterSettings, IP, IV, IPSI, IBG
from filter_world import USV_WP, QUAD_WP
from model_nav import BoatModel, model_error_signs, boat_rpm_from_thrust
from ko_quad import KoQuad, ko_filter_model, scaled_controller_gains, CourseYawController, CAL_MASS
from waves import WaveUSV, WaveField, SEA_STATES
from m2_filters import M2Settings, HegBoatEKF, HegQuadEKF, KoBoatEKF, KoQuadEKF

FILTERS = ("normal", "green", "purple")


class GustyWind:
    """Wind for the drone: mean wind (power law with height, as environment.WindField) + random gusts.

    mean   : speed `w10` [m/s] at 10 m height, from the south-west (blowing toward north-east, the same
             direction as environment.WindField), times (h / 10)^(1/7)
    gusts  : turbulence as a first-order Gauss-Markov process on north and east (a simple stand-in for the
             Dryden model): std = gust_frac * mean speed, correlation time T_g. Fixed by the seed.
    Assumptions: 3 m/s at 10 m = 11 km/h (light breeze, Beaufort 2); gusts 15 % of the mean, T_g = 10 s.
    """

    def __init__(self, w10=3.0, gust_frac=0.15, T_g=10.0, seed=1, t0=-60.0, t1=7200.0, dt=0.1):
        d = np.array([3.0, 4.0]) / 5.0
        self.w10 = float(w10) * d
        self.t0, self.dt = t0, dt
        n = int((t1 - t0) / dt) + 2
        rng = np.random.default_rng(55_000 + seed)
        a = np.exp(-dt / T_g)
        sig = gust_frac * float(w10) * (50.0 / 10.0) ** (1 / 7)
        g = np.zeros((n, 2))
        g[0] = rng.standard_normal(2) * sig
        e = rng.standard_normal((n, 2)) * sig * np.sqrt(1 - a * a)
        for i in range(1, n):
            g[i] = a * g[i - 1] + e[i]
        self.g = g

    def __call__(self, p, t):
        h = max(-p[2], 0.5)
        mean = self.w10 * (h / 10.0) ** (1 / 7)
        x = (t - self.t0) / self.dt
        i = int(np.clip(np.floor(x), 0, len(self.g) - 2)); f = x - i
        gust = (1 - f) * self.g[i] + f * self.g[i + 1]
        return np.array([mean[0] + gust[0], mean[1] + gust[1], 0.0])
class DrydenWind:
    """Wind for the drone: the same mean wind as GustyWind + turbulence from the DRYDEN model
    (military specification MIL-F-8785C, low altitude). Same interface as GustyWind; chosen with
    M2World(gust="dryden"). The default of the lab stays GustyWind.

    Numbers of the specification (h = height in feet, W20 = wind speed at 20 ft = 6.1 m):
        sigma_w = 0.1 W20                                     vertical turbulence strength
        sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4    horizontal strength
        L_u = L_v = h / (0.177 + 0.000823 h)^1.2                  length of a gust [ft]
    A vehicle moving at airspeed V meets a gust of length L for about tau = L / V seconds. Shaping filters
    (white noise in, gust out):
        along the wind  : sigma_u sqrt(2 tau / pi) / (1 + tau s)                      (first order)
        across the wind : sigma_v sqrt(tau / pi) (1 + sqrt(3) tau s) / (1 + tau s)^2  (second order)
    Simplifications (ours): the scale is taken at ONE height (50 m, the search height); "along" = along the
    mean wind, not along the flight path; the vertical gust is left out (as in GustyWind)."""

    def __init__(self, w10=3.0, seed=1, airspeed=10.0, height=50.0, t0=-60.0, t1=7200.0, dt=0.1,
                 direction=(0.6, 0.8)):
        d = np.asarray(direction, float)
        d = d / (np.linalg.norm(d) + 1e-12)                    # unit vector the wind blows TOWARD (north, east)
        self.w10 = float(w10) * d
        self.t0, self.dt = t0, dt
        h_ft = height / 0.3048
        w20 = float(w10) * (6.096 / 10.0) ** (1 / 7)
        k = 0.177 + 0.000823 * h_ft
        self.sigma = 0.1 * w20 / k ** 0.4                      # m/s, along and across
        self.L = h_ft / k ** 1.2 * 0.3048                      # m
        V = max(float(airspeed), float(w10), 1.0)
        self.tau = tau = self.L / V                            # s
        n = int((t1 - t0) / dt) + 2
        rng = np.random.default_rng(56_000 + seed)
        g = np.zeros((n, 2))                                   # along, across
        if self.sigma > 0:
            # along: exact first-order Gauss-Markov
            a = np.exp(-dt / tau)
            e = rng.standard_normal(n) * self.sigma * np.sqrt(1 - a * a)
            g[0, 0] = rng.standard_normal() * self.sigma
            for i in range(1, n):
                g[i, 0] = a * g[i - 1, 0] + e[i]
            # across: x'' + 2 x'/tau + x/tau^2 = n/tau^2, white noise n of strength sigma^2 tau,
            # output y = x + sqrt(3) tau x'  (variance of y = sigma^2). Exact discrete form (Van Loan).
            from scipy.linalg import expm
            A = np.array([[0.0, 1.0], [-1 / tau ** 2, -2 / tau]])
            B = np.array([[0.0], [1 / tau ** 2]])
            q = self.sigma ** 2 * tau
            Mx = np.zeros((4, 4)); Mx[:2, :2] = -A; Mx[:2, 2:] = B @ B.T * q; Mx[2:, 2:] = A.T
            E = expm(Mx * dt)
            F = E[2:, 2:].T
            Qd = F @ E[:2, 2:]
            Lq = np.linalg.cholesky(0.5 * (Qd + Qd.T))
            P0 = np.diag([q / (4 * tau), q / (4 * tau ** 3)])
            x = np.linalg.cholesky(P0) @ rng.standard_normal(2)
            w = rng.standard_normal((n, 2))
            c = np.array([1.0, np.sqrt(3.0) * tau])
            for i in range(n):
                g[i, 1] = c @ x
                x = F @ x + Lq @ w[i]
        # along / across the mean wind -> north / east
        self.g = np.column_stack([g[:, 0] * d[0] - g[:, 1] * d[1], g[:, 0] * d[1] + g[:, 1] * d[0]])

    __call__ = GustyWind.__call__


class FlowChange:
    """The current / wind of `base` + a CHANGE that starts `delay` seconds after the GNSS is lost and then
    stays (a test of the assumption "the current does not change during the outage").

    delta : the change [m/s], north / east           ramp : seconds over which it grows (0 = sudden)
    The change is armed once, at the first GNSS loss; Restart removes it."""

    def __init__(self, base, delta, delay=10.0, ramp=0.0):
        self.base, self.delta = base, np.asarray(delta, float)
        self.delay, self.ramp = float(delay), float(ramp)
        self.t_on = None

    def arm(self, t):
        if self.t_on is None:
            self.t_on = t + self.delay

    def change(self, t):
        if self.t_on is None or t < self.t_on:
            return np.zeros(2)
        s = 1.0 if self.ramp <= 0 else min((t - self.t_on) / self.ramp, 1.0)
        return s * self.delta

    def __call__(self, *a):
        v = np.array(self.base(*a), float)
        v[:2] += self.change(a[-1])
        return v


RPM_SIGMA = {"usv": 0.3, "quad": 30.0}       # boat rev/s, drone rev/min (about 0.6 % of hover speed)


class M2World:
    DT = 0.01
    LOG_DT = 0.1

    def __init__(self, vehicle="usv", arch="A", seed=1, flow_on=True, sea="Off", model_error=0.10,
                 pilot="truth", cfg=None, wind_speed=3.0, drone_speed=10.0, current_speed=0.3,
                 gust="markov", flow_step=0.0, flow_step_turn=0.0, flow_step_delay=10.0, flow_step_ramp=0.0):
        """Options for the current / wind (all can be changed here in the code, or in the lab window):
        gust            "markov" (default): GustyWind, random gusts 15 % of the mean, 10 s memory
                        "dryden"          : DrydenWind, the standard turbulence model (drone only)
        flow_step       change of the current / wind in a GNSS outage, as a FRACTION of the mean speed
                        (0 = no change, default; 0.33 with a 0.3 m/s current = 0.1 m/s)
        flow_step_turn  direction of the change, degrees clockwise from the mean current / wind
                        (0 = it gets stronger, 180 = weaker, 90 = it turns)
        flow_step_delay seconds after the GNSS loss at which the change starts
        flow_step_ramp  seconds over which it grows (0 = sudden)"""
        assert vehicle in ("usv", "quad") and arch in ("A", "B")
        self.vehicle, self.arch, self.seed = vehicle, arch, seed
        self.flow_on, self.sea, self.model_error = bool(flow_on), sea, float(model_error)
        # environment / mission (sliders in the lab): wind at 10 m height, drone cruise speed, mean current
        self.wind_speed, self.drone_speed, self.current_speed = float(wind_speed), float(drone_speed), float(current_speed)
        assert gust in ("markov", "dryden")
        self.gust = gust
        self.flow_step, self.flow_step_turn = float(flow_step), float(flow_step_turn)
        self.flow_step_delay, self.flow_step_ramp = float(flow_step_delay), float(flow_step_ramp)
        self.pilot_mode = pilot
        self.cfg = cfg or M2Settings(vehicle)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        boat = self.vehicle == "usv"
        self.t = 0.0
        self.suite = make_suite(self.vehicle, self.seed)
        base = 1000 * self.seed + (0 if boat else 500)
        self.rpm = Sensor("Rotor speed", 2 if boat else 4, "rev/s" if boat else "rpm", 50,
                          sigma=RPM_SIGMA[self.vehicle], seed=base + 7, max_rate=50)
        if boat:
            self.wave = WaveField(SEA_STATES[self.sea], seed=self.seed)
            self.veh = WaveUSV(wave=self.wave)
            self.field = CurrentField(mean=(0.0, self.current_speed)) if self.flow_on else no_current
            self.x = self.veh.initial_state()
            self.ctrl = USVWaypointController(self.veh, USV_WP, U_d=1.5)
            self.T = np.zeros(2)
            fs = FilterSettings
            signs = dict(model_error_signs("usv", self.seed))
            if self.model_error > 0:                     # the boat is weighed: mass error CAL_MASS only
                signs["m"] *= min(self.model_error, CAL_MASS) / self.model_error
            self.model = BoatModel(self.model_error, signs, base=USVParams())
            self.kf = {"normal": PlanarINSEKF(fs())}
            if self.arch == "A":
                self.kf["green"] = HegBoatEKF(fs(), self.model, self.cfg, flow=False)
                self.kf["purple"] = HegBoatEKF(fs(), self.model, self.cfg, flow=True, merr=self.cfg.merr_state)
            else:
                self.kf["green"] = KoBoatEKF(fs(), self.model, self.cfg, flow=False)
                self.kf["purple"] = KoBoatEKF(fs(), self.model, self.cfg, flow=True, merr=self.cfg.merr_ko)
        else:
            self.wave = None
            self.veh = KoQuad()
            if not self.flow_on:
                self.field = no_wind
            elif self.gust == "dryden":
                self.field = DrydenWind(self.wind_speed, seed=self.seed, airspeed=self.drone_speed)
            else:
                self.field = GustyWind(self.wind_speed, seed=self.seed)
            self.x = self.veh.initial_state(pos=QUAD_WP[0])
            self.ctrl = CourseYawController(scaled_controller_gains(
                QuadWaypointController(self.veh, QUAD_WP, v_max=self.drone_speed, max_tilt_deg=35.0), self.veh.p.J))
            # A real drone is already hovering steadily (tilted into the wind) before the mission starts:
            # settle 20 s on the start point, facing the first leg, before t = 0 (no sensors, no filters).
            self.x = self._settle_hover(np.asarray(QUAD_WP[0], float), np.asarray(QUAD_WP[1], float))
            self.T = np.zeros(4)
            fs = QuadFilterSettings
            self.model = ko_filter_model(self.model_error, self.seed)
            self.kf = {"normal": QuadQuatEKF(fs())}
            if self.arch == "A":
                self.kf["green"] = HegQuadEKF(fs(), self.model, self.cfg, flow=False)
                self.kf["purple"] = HegQuadEKF(fs(), self.model, self.cfg, flow=True, merr=self.cfg.merr_state)
            else:
                self.kf["green"] = KoQuadEKF(fs(), self.model, self.cfg, flow=False)
                self.kf["purple"] = KoQuadEKF(fs(), self.model, self.cfg, flow=True, merr=self.cfg.merr_ko)
        if self.flow_on and self.flow_step != 0.0:
            mean = (np.array([0.0, self.current_speed]) if boat
                    else self.field.w10 * (50.0 / 10.0) ** (1 / 7))          # mean current / wind at 50 m
            a = np.radians(self.flow_step_turn)
            Rt = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            self.field = FlowChange(self.field, self.flow_step * (Rt @ mean), self.flow_step_delay,
                                    self.flow_step_ramp)
        self.gnss_on = True
        self.outage_end = None
        self.outages = []
        self._g = self._a = None
        self.log = {k: [] for k in self.log_fields()}
        self.next_log = 0.0
        self.trail = []                    # (t, true N, E, D, then N, E, D of each filter, gnss)
        self.cpu = {k: 0.0 for k in FILTERS}
        self.cpu_truth = 0.0
        # the filters need time with GNSS to learn sensor biases, the IAE statistics and the current / wind
        # (the current / wind only after the vehicle has turned a few times): an outage before READY_T is a
        # test of a filter that is still learning
        self.ready_t = 200.0 if boat else 150.0

    def _settle_hover(self, p0, p1, T=20.0):
        d = p1[:2] - p0[:2]
        yaw = float(np.arctan2(d[1], d[0]))
        hold = scaled_controller_gains(QuadWaypointController(self.veh, [p0, p0], v_max=self.drone_speed, max_tilt_deg=35.0),
                                       self.veh.p.J)
        hold.yaw_d = yaw
        x = self.veh.initial_state(pos=p0, euler=(0.0, 0.0, yaw))
        t = -T
        while t < -1e-9:
            x = self.veh.step(x, hold(x, self.DT), t, self.DT, self.field)
            t += self.DT
        self.ctrl.yaw_cmd = yaw
        return x

    @staticmethod
    def log_fields():
        f = ["t", "gnss", "pN", "pE", "pD", "vN", "vE", "psi", "flowN", "flowE"]
        for k in FILTERS:
            f += [f"{k}_{a}" for a in ("N", "E", "D", "vN", "vE", "psi", "s2d", "err", "verr")]
        for k in ("green", "purple"):
            f += [f"{k}_{a}" for a in ("mvN", "mvE", "rN", "rE", "yN", "yE")]
        f += ["purple_fN", "purple_fE", "purple_sfN", "purple_sfE"]
        return f

    # ------------------------------------------------------------------ switches
    def set_gnss(self, on):
        if on == self.gnss_on:
            return
        self.gnss_on = on
        for k in ("gnss_pos", "gnss_vel"):
            self.suite[k].enabled = on
        if not on:
            if isinstance(self.field, FlowChange):
                self.field.arm(self.t)
            self.outages.append({"start": self.t, "end": None, "max": {k: 0.0 for k in FILTERS},
                                 "final": {k: 0.0 for k in FILTERS}})
        else:
            if self.outages and self.outages[-1]["end"] is None:
                self.outages[-1]["end"] = self.t
            self.outage_end = None

    def start_timed_outage(self, duration):
        self.set_gnss(False)
        self.outage_end = self.t + duration

    def set_pilot(self, mode):
        assert mode in ("truth",) + FILTERS
        self.pilot_mode = mode

    # ------------------------------------------------------------------ the pilot
    def pilot_view(self):
        """What the autopilot sees.
        truth          : the true state (clean comparison of the filters, default)
        a filter name  : that filter gives POSITION and VELOCITY (the navigation under test). The fast inner
                         loop (attitude and turn rate) uses the raw gyro and the attitude of the normal
                         filter, as in a real autopilot (its own AHRS); otherwise a poor attitude of a
                         navigation filter could crash the vehicle, which is not what is being tested."""
        k = self.kf.get(self.pilot_mode)
        kn = self.kf["normal"]
        if self.pilot_mode == "truth" or k is None or not k.ready or not kn.ready or self._g is None:
            return self.x
        p, v, psi, _ = self.est(self.pilot_mode)
        if self.vehicle == "usv":
            psi_n = kn.x[IPSI]
            uv = rot2d(psi_n).T @ v
            r = self._g - kn.x[IBG]
            return np.array([p[0], p[1], psi_n, uv[0], uv[1], r, 0.0, 0.0])
        vel3 = k.vel() if hasattr(k, "vel") and np.size(k.vel()) == 3 else np.r_[v, kn.v[2]]
        return np.r_[p, vel3, kn.q, self._g - kn.bg, self.x[13:17]]

    # ------------------------------------------------------------------ truth helpers
    def true_flow(self):
        """Current (boat, without the wave motion) or wind (drone), North-East."""
        if self.vehicle == "usv":
            return np.asarray(self.field(self.x[0], self.x[1], self.t), float)
        return np.asarray(self.field(self.x[0:3], self.t), float)[:2]

    def true_pos(self):
        return np.array([self.x[0], self.x[1], 0.0 if self.vehicle == "usv" else self.x[2]])

    def true_vel(self):
        return rot2d(self.x[2]) @ self.x[3:5] if self.vehicle == "usv" else self.x[3:5]

    # ------------------------------------------------------------------ one run
    def advance(self, sim_dt):
        target = self.t + sim_dt
        dt = self.DT
        boat = self.vehicle == "usv"
        pc = time.perf_counter
        while self.t < target - 1e-9:
            c0 = pc()
            c = self.ctrl
            xv = self.pilot_view()
            if boat:
                T = c(xv, dt)
                if c.done:
                    c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                    T = c(xv, dt)
            else:
                if c.done:
                    c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                T = c(xv, dt)
            self.T = T
            self.x = self.veh.step(self.x, T, self.t, dt, self.field)
            self.t += dt
            if self.outage_end is not None and self.t >= self.outage_end - 1e-9:
                self.set_gnss(True)
            if boat:
                tru = usv_truth(self.veh, self.x, self.T, self.t, self.field)
                n_true = boat_rpm_from_thrust(self.x[6:8])
            else:
                tru = quad_truth(self.veh, self.x, self.t, self.field)
                n_true = self.x[13:17]
            m = {k: s.sample(self.t, tru[k]) for k, s in self.suite.items()}
            n_meas = self.rpm.sample(self.t, n_true)
            self.cpu_truth += pc() - c0
            for name in FILTERS:
                c1 = pc()
                self._feed(name, self.kf[name], m, n_meas, dt)
                self.cpu[name] += pc() - c1
            if m["gyro"] is not None:
                self._g = m["gyro"][2] if boat else m["gyro"]
            if self.t >= self.next_log - 1e-9 and all(k.ready for k in self.kf.values()):
                self.next_log += self.LOG_DT
                self._log()

    def _feed(self, name, kf, m, n_meas, dt):
        boat = self.vehicle == "usv"
        if n_meas is not None and hasattr(kf, "set_rpm"):
            kf.set_rpm(n_meas)
        if not kf.ready:
            if boat and m["gnss_pos"] is not None and m["mag"] is not None:
                kf.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
            elif not boat and all(m[k] is not None for k in ("gnss_pos", "accel", "mag", "baro", "gyro")):
                if isinstance(kf, KoQuadEKF):
                    kf.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0], gyro=m["gyro"])
                else:
                    kf.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
            return
        g, a = m["gyro"], m["accel"]
        if getattr(kf, "kind", "A") == "B":
            kf.predict(dt)
            if g is not None and a is not None:
                acc = kf.__dict__.setdefault("_imu_acc", [np.zeros(3), np.zeros(3), 0])
                acc[0] = acc[0] + a; acc[1] = acc[1] + g; acc[2] += 1
                if acc[2] >= round(100.0 / kf.cfg.imu_rate):        # averaged (low-pass) IMU sample
                    am, gm = acc[0] / acc[2], acc[1] / acc[2]
                    kf.__dict__["_imu_acc"] = [np.zeros(3), np.zeros(3), 0]
                    if boat:
                        kf.update_imu(am[:2], gm[2])
                    else:
                        kf.update_imu(am, gm)
        else:
            st = kf.__dict__.setdefault("_imu_last", [None, None])
            if g is not None:
                st[0] = g[2] if boat else g
            if a is not None:
                st[1] = a[:2] if boat else a
            if st[0] is not None and st[1] is not None:
                kf.predict(st[0], st[1], dt)
        if m["gnss_pos"] is not None and m["gnss_vel"] is not None:
            if boat:
                kf.update_gnss(m["gnss_pos"][:2], m["gnss_vel"][:2])
            else:
                kf.update_gnss(m["gnss_pos"], m["gnss_vel"])
        if m["mag"] is not None:
            kf.update_mag(m["mag"][0])
        if not boat and m.get("baro") is not None:
            kf.update_baro(m["baro"][0])

    # ------------------------------------------------------------------ read-out
    def est(self, name):
        """Position (3), velocity NE (2), heading, 2DRMS of one filter."""
        k = self.kf[name]
        if isinstance(k, PlanarINSEKF):           # normal boat and HegBoatEKF
            p = np.r_[k.x[IP], 0.0]; v = k.x[IV]; psi = k.x[IPSI]; Pp = k.P[IP, IP]
        elif isinstance(k, QuadQuatEKF):          # normal drone and HegQuadEKF
            p = k.p.copy(); v = k.v[:2].copy(); psi = quat_to_euler(k.q)[2]; Pp = k.P[0:2, 0:2]
        else:
            pp = k.pos(); p = np.r_[pp, 0.0] if pp.size == 2 else pp.copy()
            v = k.vel()[:2]; psi = k.heading(); Pp = k.pos_cov()[0:2, 0:2]
        return p, v, psi, 2 * np.sqrt(max(np.trace(Pp), 0.0))

    def flow_est(self):
        k = self.kf["purple"]
        if isinstance(k, HegBoatEKF):
            return k.x[k.IC], np.sqrt(np.diag(k.P[k.IC, k.IC]))
        if isinstance(k, HegQuadEKF):
            return k.x[k.IW], np.sqrt(np.diag(k.P[k.IW, k.IW]))
        if isinstance(k, KoBoatEKF):
            return k.x[9:11], np.sqrt(np.diag(k.P[9:11, 9:11]))
        return k.x[18:20], np.sqrt(np.diag(k.P[18:20, 18:20]))

    def model_info(self, name):
        """Model velocity over ground (2), model trust sigma (2), last model residual (2)."""
        k = self.kf[name]
        mv = k.model_vel()[:2] if hasattr(k, "model_vel") else np.full(2, np.nan)
        if getattr(k, "kind", "") == "A":
            r = np.sqrt(np.diag(k.trust.R()))
        else:
            r = np.full(2, k.cfg.r_acc if self.vehicle == "usv" else k.cfg.r_acc_xy)
        y = k.last_model[0] if k.last_model is not None else np.full(2, np.nan)
        return mv, r, y

    def _log(self):
        L = self.log
        tp, tv = self.true_pos(), self.true_vel()
        fl = self.true_flow()
        psi = self.x[2] if self.vehicle == "usv" else quat_to_euler(self.x[6:10])[2]
        for k, v in zip(("t", "gnss", "pN", "pE", "pD", "vN", "vE", "psi", "flowN", "flowE"),
                        (self.t, float(self.gnss_on), tp[0], tp[1], tp[2], tv[0], tv[1], psi, fl[0], fl[1])):
            L[k].append(v)
        row = [self.t] + list(tp)
        for name in FILTERS:
            p, v, ps, s2 = self.est(name)
            err = float(np.hypot(*(p[:2] - tp[:2])))
            verr = float(np.hypot(*(v - tv)))
            for a, val in zip(("N", "E", "D", "vN", "vE", "psi", "s2d", "err", "verr"),
                              (p[0], p[1], p[2], v[0], v[1], ps, s2, err, verr)):
                L[f"{name}_{a}"].append(val)
            row += list(p)
            if self.outages and self.outages[-1]["end"] is None:
                o = self.outages[-1]
                o["max"][name] = max(o["max"][name], err)
                o["final"][name] = err
        for name in ("green", "purple"):
            mv, r, y = self.model_info(name)
            for a, val in zip(("mvN", "mvE", "rN", "rE", "yN", "yE"), (mv[0], mv[1], r[0], r[1], y[0], y[1])):
                L[f"{name}_{a}"].append(val)
        f, sf = self.flow_est()
        L["purple_fN"].append(f[0]); L["purple_fE"].append(f[1])
        L["purple_sfN"].append(sf[0]); L["purple_sfE"].append(sf[1])
        if not self.trail or self.t - self.trail[-1][0] >= 0.5:
            self.trail.append(tuple(row) + (float(self.gnss_on),))

    def arrays(self):
        return {k: np.asarray(v, float) for k, v in self.log.items()}

    def save_csv(self, path):
        keys = list(self.log.keys())
        n = len(self.log["t"])
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow([f"# vehicle={self.vehicle} arch={self.arch} seed={self.seed} flow_on={self.flow_on} "
                        f"wind10={self.wind_speed} drone_speed={self.drone_speed} current={self.current_speed} "
                        f"sea={self.sea} model_error={self.model_error} pilot={self.pilot_mode} "
                        f"sigma_base={self.cfg.sigma_base} alpha={self.cfg.alpha} beta={self.cfg.beta} "
                        f"deadzone={self.cfg.deadzone}"])
            w.writerow(keys)
            for i in range(n):
                w.writerow([f"{self.log[k][i]:.5g}" for k in keys])

    def outage_table(self):
        rows = []
        for o in self.outages:
            rows.append((o["start"], o["end"], dict(o["max"]), dict(o["final"])))
        return rows


def run_case(vehicle="usv", arch="A", flow_on=True, sea="Off", model_error=0.10, seed=1, t_out=200.0,
             dur=120.0, t_after=10.0, cfg=None, **env):
    """Batch helper: run, start an outage at t_out of length dur, return the world."""
    w = M2World(vehicle=vehicle, arch=arch, seed=seed, flow_on=flow_on, sea=sea, model_error=model_error, cfg=cfg,
                **env)
    w.advance(t_out)
    if dur > 0:
        w.start_timed_outage(dur)
    w.advance(dur + t_after)
    return w
