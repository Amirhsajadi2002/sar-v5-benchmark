"""
sensors.py -- Sensor models for Phase 1 of the thesis.

Every sensor follows the same idea:

    measurement = truth + bias + white noise        (sampled at its own rate)

Sensors read the TRUE state of the vehicle. A navigation filter (later) will
only see the measurements.

Sensors:
    gyroscope      body angular rate            omega   [rad/s]
    accelerometer  body specific force          f = R^T (a - g e3)   [m/s^2]
    GNSS position  NED position                 p       [m]
    GNSS velocity  NED velocity (over ground)   v       [m/s]
    magnetometer   heading (simple model)       psi     [rad]
    barometer      altitude (UAV only)          h = -z  [m]

All numbers in DEFAULTS are ASSUMPTIONS (orders of magnitude for MEMS / single
frequency GNSS). In the thesis, take them from a datasheet or treat them as
sensitivity parameters.

Reference: P. D. Groves, Principles of GNSS, Inertial, and Multisensor
Integrated Navigation Systems, 2nd ed., Artech House, 2013 (ch. 4, 9).
"""
import numpy as np

from usv_3dof import rot2d, wrap_angle
from quadrotor_6dof import quat_to_euler

G = 9.81
DEG = np.pi / 180


# ============================================================ bias
class BiasModel:
    """Slowly varying sensor error, one value per axis.

    total bias = turn-on part + dynamic part
      turn-on part : drawn once at start-up,  b0 * z,  z ~ N(0, 1)
      dynamic part : depends on `kind`
        "none"         no bias at all (turn-on part also off)
        "constant"     dynamic part = 0
        "random_walk"  d[k+1] = d[k] + sigma * sqrt(dt) * w      (grows without limit)
        "gauss_markov" d[k+1] = a d[k] + sigma * sqrt(1 - a^2) w,  a = exp(-dt / T)
                       (wanders, but stays near zero; sigma = steady-state std)
    """
    KINDS = ("none", "constant", "random_walk", "gauss_markov")

    def __init__(self, n, kind="gauss_markov", b0=0.0, sigma=0.0, T=100.0):
        self.n, self.kind, self.b0, self.sigma, self.T = n, kind, b0, sigma, T
        self.z0 = np.zeros(n)
        self.d = np.zeros(n)

    def reset(self, rng):
        self.z0 = rng.standard_normal(self.n)
        self.d = np.zeros(self.n)

    def step(self, dt, rng, scale=1.0):
        w = rng.standard_normal(self.n)        # always drawn: keeps random streams aligned
        if self.kind == "random_walk":
            self.d = self.d + self.sigma * scale * np.sqrt(dt) * w
        elif self.kind == "gauss_markov":
            a = np.exp(-dt / self.T)
            self.d = a * self.d + self.sigma * scale * np.sqrt(1 - a * a) * w
        else:
            self.d = np.zeros(self.n)

    def value(self, scale=1.0):
        if self.kind == "none":
            return np.zeros(self.n)
        return self.b0 * scale * self.z0 + self.d


# ============================================================ ring buffer
class Ring:
    """Fixed-size history of (t, truth, measurement, bias)."""

    def __init__(self, n, cap):
        self.cap, self.n = cap, n
        self.t = np.zeros(cap)
        self.true = np.zeros((cap, n)); self.meas = np.zeros((cap, n)); self.bias = np.zeros((cap, n))
        self.i = 0; self.full = False

    def push(self, t, true, meas, bias):
        k = self.i
        self.t[k] = t; self.true[k] = true; self.meas[k] = meas; self.bias[k] = bias
        self.i = (k + 1) % self.cap
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def ordered(self):
        if not self.full:
            s = slice(0, self.i)
            return self.t[s], self.true[s], self.meas[s], self.bias[s]
        idx = np.r_[self.i:self.cap, 0:self.i]
        return self.t[idx], self.true[idx], self.meas[idx], self.bias[idx]

    def clear(self):
        self.i = 0; self.full = False


# ============================================================ generic sensor
class Sensor:
    """A sensor with n axes.

    White noise is set either as a DENSITY (IMU datasheets: unit/sqrt(Hz)) or as
    a std PER SAMPLE (GNSS, magnetometer, barometer datasheets).
        per-sample std = density * sqrt(rate)
    So a faster IMU has more noise in each sample, but the same noise density.
    `axis_scale` lets one axis be noisier (e.g. GNSS vertical ~2x horizontal).
    """

    def __init__(self, name, n, unit, rate, *, density=None, sigma=None, bias=None,
                 axis_scale=None, scale_factor=0.0, seed=0, wrap=False, history_s=600, max_rate=100):
        self.name, self.n, self.unit = name, n, unit
        self.rate = rate
        self.density, self.sigma = density, sigma
        self.bias = bias or BiasModel(n, "none")
        self.axis_scale = np.ones(n) if axis_scale is None else np.asarray(axis_scale, float)
        self.scale_factor_std = float(scale_factor)  # fractional std (e.g. 0.001 = 1000 ppm); 0 = off
        self.sf = np.zeros(n)
        self.seed, self.wrap = seed, wrap
        self.enabled, self.ideal = True, False
        self.history_s, self.max_rate = history_s, max_rate
        self.hist = Ring(n, int(history_s * max_rate) + 10)    # 10 min of samples at the fastest rate
        self.reset()

    # ---- noise level actually used in each sample
    def sigma_sample(self):
        s = self.density * np.sqrt(self.rate) if self.density is not None else self.sigma
        return s * self.axis_scale

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.bias.reset(self.rng)
        self.sf = self.scale_factor_std * self.rng.standard_normal(self.n) if self.scale_factor_std > 0 else np.zeros(self.n)
        self.next_t = 0.0
        self.last = None
        self.hist.clear()

    def set_rate(self, rate, t_now):
        self.rate = rate
        self.next_t = t_now + 1.0 / rate

    def due(self, t):
        return t >= self.next_t - 1e-9

    def sample(self, t, truth):
        """Return a measurement for the true value `truth` (or None if not due)."""
        if not self.due(t):
            return None
        dt = 1.0 / self.rate
        self.next_t += dt
        if self.next_t <= t:                      # rate changed or long pause: resync
            self.next_t = t + dt
        truth = np.atleast_1d(np.asarray(truth, float))
        self.bias.step(dt, self.rng, self.axis_scale)
        noise = self.sigma_sample() * self.rng.standard_normal(self.n)
        if self.ideal:
            b, meas = np.zeros(self.n), truth.copy()
        else:
            b = self.bias.value(self.axis_scale)
            meas = (1.0 + self.sf) * truth + b + noise
        if self.wrap:
            meas = wrap_angle(meas)
        if not self.enabled:                     # e.g. GNSS outage: no output
            return None
        self.last = meas
        self.hist.push(t, truth, meas, b)
        return meas

    def error(self, meas, truth):
        e = meas - truth
        return wrap_angle(e) if self.wrap else e


# ============================================================ sensor suite
def make_suite(vehicle, seed=1):
    """All sensors of one vehicle, each with its own fixed random stream.

    Own stream per sensor = "common random numbers": every scenario gets the
    same noise, and switching one sensor off does not change the others.
    """
    base = 1000 * seed + (0 if vehicle == "usv" else 500)
    s = {
        "gyro": Sensor("Gyroscope", 3, "rad/s", 100, density=0.005 * DEG,          # 0.3 deg/sqrt(h)
                       bias=BiasModel(3, "gauss_markov", b0=0.1 * DEG, sigma=0.01 * DEG, T=300), seed=base + 1),
        "accel": Sensor("Accelerometer", 3, "m/s^2", 100, density=0.0008,           # 0.05 m/s/sqrt(h)
                        bias=BiasModel(3, "gauss_markov", b0=0.05, sigma=0.005, T=300), seed=base + 2),
        "gnss_pos": Sensor("GNSS position", 3, "m", 5, sigma=0.3, axis_scale=[1, 1, 2], max_rate=10,
                           bias=BiasModel(3, "gauss_markov", b0=0.0, sigma=1.5, T=60), seed=base + 3),
        "gnss_vel": Sensor("GNSS velocity", 3, "m/s", 5, sigma=0.05, axis_scale=[1, 1, 2], max_rate=10, seed=base + 4),
        "mag": Sensor("Magnetometer", 1, "rad", 20, sigma=1.0 * DEG, wrap=True, max_rate=50,
                      bias=BiasModel(1, "gauss_markov", b0=3.0 * DEG, sigma=0.5 * DEG, T=120), seed=base + 5),
    }
    if vehicle == "quad":
        s["baro"] = Sensor("Barometer", 1, "m", 20, sigma=0.3, max_rate=50,
                           bias=BiasModel(1, "random_walk", b0=0.0, sigma=0.02, T=100), seed=base + 6)
    return s


# ============================================================ truth for the sensors
def usv_truth(usv, x, T_cmd, t, current_fn):
    """True values the boat's sensors see.

    The USV model is 3-DOF: no roll, pitch or heave. So
      gyro  = [0, 0, r]
      accel = [u_dot - v r,  v_dot + u r,  -g]     (body frame, z down)
    """
    d = usv.deriv(x, T_cmd, t, current_fn)
    u, v, r = x[3:6]
    vn, ve = rot2d(x[2]) @ x[3:5]
    return {
        "gyro": np.array([0.0, 0.0, r]),
        "accel": np.array([d[3] - v * r, d[4] + u * r, -G]),
        "gnss_pos": np.array([x[0], x[1], 0.0]),
        "gnss_vel": np.array([vn, ve, 0.0]),
        "mag": np.array([x[2]]),
    }


def quad_truth(quad, x, t, wind_fn):
    """True values the drone's sensors see (full 6-DOF)."""
    return {
        "gyro": x[10:13].copy(),
        "accel": quad.specific_force_body(x, t, wind_fn),
        "gnss_pos": x[0:3].copy(),
        "gnss_vel": x[3:6].copy(),
        "mag": np.array([quat_to_euler(x[6:10])[2]]),
        "baro": np.array([-x[2]]),
    }


# ============================================================ statistics tools
def allan_deviation(x, dt, n_tau=24):
    """Overlapping Allan deviation of a signal x sampled every dt seconds.

    On a log-log plot:  white noise  -> slope -1/2
                        random walk  -> slope +1/2
                        Gauss-Markov -> a hump near tau ~ T
    """
    x = np.asarray(x, float)
    N = len(x)
    if N < 30:
        return np.array([]), np.array([])
    ms = np.unique(np.logspace(0, np.log10(N // 3), n_tau).astype(int))
    c = np.concatenate([[0.0], np.cumsum(x)])
    taus, adev = [], []
    for m in ms:
        avg = (c[m:] - c[:-m]) / m
        d = avg[m:] - avg[:-m]
        if len(d) > 2:
            taus.append(m * dt); adev.append(np.sqrt(0.5 * np.mean(d * d)))
    return np.array(taus), np.array(adev)
