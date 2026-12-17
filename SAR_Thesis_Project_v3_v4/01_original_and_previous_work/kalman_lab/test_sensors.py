"""
test_sensors.py -- Statistical checks for sensors.py (test T1 of the work plan).

Run:  python test_sensors.py
Each test generates data and compares its statistics with the settings.
"""
import numpy as np
from sensors import Sensor, BiasModel, make_suite, usv_truth, quad_truth, allan_deviation, G, DEG
from usv_3dof import USV3DOF
from quadrotor_6dof import Quadrotor6DOF
from environment import no_current, no_wind

PASS, FAIL = [], []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(f"[{'OK ' if cond else 'BAD'}] {name}  {info}")


def run(sensor, truth_fn, T, dt=0.01):
    out = []
    t = 0.0
    for _ in range(int(round(T / dt))):
        m = sensor.sample(t, truth_fn(t))
        if m is not None:
            out.append((t, m))
        t += dt
    return out


# S1: white noise only -> mean 0, std = density * sqrt(rate)
s = Sensor("g", 3, "rad/s", 100, density=0.01, seed=7)
data = np.array([m for _, m in run(s, lambda t: np.zeros(3), 600)])
std_set = 0.01 * np.sqrt(100)
N = len(data)
check("S1 white noise: mean ~ 0", np.all(np.abs(data.mean(0)) < 4 * std_set / np.sqrt(N)),
      f"mean = {data.mean(0).round(5)}")
check("S1 white noise: std = density*sqrt(rate)", np.allclose(data.std(0), std_set, rtol=0.02),
      f"std = {data.std(0).round(4)}, set = {std_set:.4f}")

# S2: same density, 4x slower rate -> half the std per sample
s25 = Sensor("g", 1, "rad/s", 25, density=0.01, seed=8)
d25 = np.array([m for _, m in run(s25, lambda t: np.zeros(1), 600)])
check("S2 density: 4x slower rate -> std / 2", abs(d25.std() / data[:, 0].std() - 0.5) < 0.03,
      f"ratio = {d25.std() / data[:, 0].std():.3f}")

# S3: random walk bias -> std across many runs grows like sigma*sqrt(t)
rng = np.random.default_rng(3)
b = BiasModel(2000, "random_walk", sigma=0.02); b.reset(rng)
for _ in range(6000):                      # 600 s at 10 Hz
    b.step(0.1, rng)
check("S3 random walk: std = sigma*sqrt(t)", abs(b.d.std() / (0.02 * np.sqrt(600)) - 1) < 0.05,
      f"std = {b.d.std():.4f}, theory = {0.02 * np.sqrt(600):.4f}")

# S4: Gauss-Markov bias -> steady std = sigma, correlation exp(-1) at lag T
b = BiasModel(4000, "gauss_markov", sigma=0.5, T=20.0); b.reset(rng)
for _ in range(1000):                      # 100 s = 5 T, reaches steady state
    b.step(0.1, rng)
d0 = b.d.copy()
for _ in range(200):                       # lag = 20 s = T
    b.step(0.1, rng)
corr = np.corrcoef(d0, b.d)[0, 1]
check("S4 Gauss-Markov: steady std = sigma", abs(b.d.std() / 0.5 - 1) < 0.05, f"std = {b.d.std():.3f}")
check("S4 Gauss-Markov: correlation at lag T = e^-1", abs(corr - np.exp(-1)) < 0.04,
      f"corr = {corr:.3f}, theory = {np.exp(-1):.3f}")

# S5: Allan deviation of white noise: value at tau = 1 s equals the density, slope -1/2
tau, ad = allan_deviation(data[:, 0], 0.01)
i1 = np.argmin(np.abs(tau - 1.0))
slope = np.polyfit(np.log(tau[2:-3]), np.log(ad[2:-3]), 1)[0]
check("S5 Allan: adev(1 s) = density", abs(ad[i1] / 0.01 - 1) < 0.08, f"adev(1s) = {ad[i1]:.4f}")
check("S5 Allan: slope -1/2 for white noise", abs(slope + 0.5) < 0.05, f"slope = {slope:.3f}")

# S6: sampling rate
s = Sensor("gnss", 3, "m", 5, sigma=0.3, seed=9)
n = len(run(s, lambda t: np.zeros(3), 10.0))
check("S6 rate: 5 Hz for 10 s -> 50 samples", n == 50, f"n = {n}")

# S7: outage -> no output
s = Sensor("gnss", 3, "m", 5, sigma=0.3, seed=9); s.enabled = False
check("S7 outage: no samples", len(run(s, lambda t: np.zeros(3), 10.0)) == 0 and len(s.hist) == 0)

# S8: ideal sensor returns the truth exactly
suite = make_suite("quad")
for k in suite:
    suite[k].ideal = True
truth = np.array([1.0, -2.0, 3.0])
ok = all(np.array_equal(suite[k].sample(0.0, truth[:suite[k].n]), truth[:suite[k].n]) for k in suite)
check("S8 ideal mode: measurement = truth", ok)

# S9: heading wraps around +-pi
s = Sensor("mag", 1, "rad", 20, sigma=2 * DEG, wrap=True, seed=4)
out = [m for _, m in run(s, lambda t: np.array([np.pi - 0.001]), 60)]
errs = np.array([s.error(m, np.pi - 0.001) for m in out]).ravel()
check("S9 heading wrap: output in [-pi, pi), small error",
      np.all(np.abs(np.array(out)) <= np.pi) and np.abs(errs).max() < 10 * DEG,
      f"max |error| = {np.degrees(np.abs(errs).max()):.1f} deg")

# S10: physics of the truth: boat at rest and drone hovering both feel -g on z
usv = USV3DOF()
tu = usv_truth(usv, usv.initial_state(), np.zeros(2), 0, no_current)
quad = Quadrotor6DOF()
tq = quad_truth(quad, quad.initial_state(), 0, no_wind)
check("S10 accel at rest / hover = [0, 0, -g]",
      np.allclose(tu["accel"], [0, 0, -G]) and np.allclose(tq["accel"], [0, 0, -G], atol=1e-9),
      f"boat {tu['accel'].round(3)}, drone {tq['accel'].round(3)}")
xf = quad.initial_state(hover=False)
check("S10 accel in free fall = 0", np.allclose(quad_truth(quad, xf, 0, no_wind)["accel"], 0, atol=1e-9))

# S11: same seed -> same noise; different sensors -> independent noise
a = make_suite("usv", seed=5); b = make_suite("usv", seed=5)
za = np.array([m for _, m in run(a["gyro"], lambda t: np.zeros(3), 20)])
zb = np.array([m for _, m in run(b["gyro"], lambda t: np.zeros(3), 20)])
zc = np.array([m for _, m in run(a["accel"], lambda t: np.zeros(3), 20)])
c = np.corrcoef(za[:, 0], zc[:, 0])[0, 1]
check("S11 same seed -> identical noise", np.array_equal(za, zb))
check("S11 different sensors -> uncorrelated", abs(c) < 0.1, f"corr = {c:.3f}")

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("Failed:", FAIL)
