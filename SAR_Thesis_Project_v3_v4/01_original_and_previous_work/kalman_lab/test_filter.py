"""
test_filter.py -- Checks for the simple Kalman filter (nav_filter.py, filter_world.py).

Run:  python test_filter.py   (takes a few minutes)
"""
import numpy as np

from nav_filter import PlanarINSEKF, FilterSettings, IP, IPSI, DEG
from filter_world import FilterWorld, run_scenario, outage_stats
from sensors import make_suite

results = []


def check(name, ok, info=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}")


# K1: the one-dimensional example of the report (weighted average of two guesses)
x_pred, p_pred = 10.0, 4.0          # prediction: 10 m, variance 4 m^2
z, r = 12.0, 1.0                    # measurement: 12 m, variance 1 m^2
k = p_pred / (p_pred + r)
x_new, p_new = x_pred + k * (z - x_pred), (1 - k) * p_pred
check("K1 scalar update (report example)", abs(k - 0.8) < 1e-12 and abs(x_new - 11.6) < 1e-12 and abs(p_new - 0.8) < 1e-12,
      f"K={k}, x={x_new}, P={p_new}")

# K2: ideal sensors -> the estimate follows the truth closely
w = FilterWorld(seed=3)
for s in w.suite.values():
    s.ideal = True
w.advance(200)
h, err = w.errors()
check("K2 ideal sensors: position error small", err[h["t"] > 20].max() < 0.3, f"max {err[h['t'] > 20].max():.3f} m")

# K3: P stays symmetric and positive definite
P = w.kf.P
check("K3 P symmetric, positive definite", np.allclose(P, P.T) and np.linalg.eigvalsh(P).min() > 0,
      f"min eig {np.linalg.eigvalsh(P).min():.2e}")

# K4: during an outage the uncertainty only grows, afterwards it shrinks again
w = run_scenario(seed=1, t_end=400, outage=(250, 60))
h, err = w.errors()
t = h["t"]
r2 = 2 * np.hypot(h["sN"], h["sE"])
m = (t > 250.2) & (t < 309.9)
grows = np.all(np.diff(r2[m]) >= -1e-9)
after = r2[np.argmin(abs(t - 320))]
check("K4 uncertainty grows in outage, shrinks after", grows and after < 0.5 * r2[m][-1],
      f"2DRMS at end of outage {r2[m][-1]:.2f} m, 10 s later {after:.2f} m")

# K5: gyro and accelerometer biases are learned (within 3 sigma) while GNSS is on
i = np.argmin(abs(t - 249))
ok = (abs(h["ebg"][i] - h["bg"][i]) < 3 * h["sbg"][i] and abs(h["ebax"][i] - h["bax"][i]) < 3 * h["sbax"][i]
      and abs(h["ebay"][i] - h["bay"][i]) < 3 * h["sbay"][i])
check("K5 biases learned", ok, f"gyro {h['bg'][i] / DEG:.3f} vs {h['ebg'][i] / DEG:.3f} deg/s")

# K6: the outage error stays inside the filter's own 2DRMS
st = outage_stats(w)[0]
check("K6 outage error inside filter's 2DRMS", st["max_err"] < st["end_2drms"],
      f"max {st['max_err']:.2f} m < 2DRMS {st['end_2drms']:.2f} m")

# K7: heading consistency, 11-state vs 8-state filter
frac = {}
for slow in (True, False):
    fs = FilterSettings(); fs.model_slow_errors = slow
    w = run_scenario(seed=2, t_end=300, settings=fs)
    h, _ = w.errors()
    mm = h["t"] > 30
    e = np.angle(np.exp(1j * (h["epsi"] - h["psi"])))
    frac[slow] = np.mean(np.abs(e[mm]) < 2 * h["spsi"][mm])
check("K7 11-state consistent, 8-state over-confident", frac[True] > 0.9 and frac[False] < 0.5,
      f"inside 2 sigma: 11-state {frac[True]:.2f}, 8-state {frac[False]:.2f}")

# K8: the filter gets exactly the same sensor data as the boat in sensor_lab.py
from sensor_lab import World
a = World(seed=1); b = FilterWorld(seed=1, pilot_mode="truth")     # S0: same boat motion as sensor_lab
a.advance(20); b.advance(20)
ta, _, ma, _ = a.suites["usv"]["gnss_pos"].hist.ordered()
tb, _, mb, _ = b.suite["gnss_pos"].hist.ordered()
n = min(len(ta), len(tb))
check("K8 same sensor data as sensor_lab", n > 90 and np.allclose(ma[:n], mb[:n]) and np.allclose(ta[:n], tb[:n]),
      f"{n} GNSS fixes compared")

# K9: closed loop (pilot uses the estimate), GNSS on, no current: the boat stays on the path
from filter_world import smoothness
w = run_scenario(seed=1, t_end=300, pilot_mode="estimate", current_on=False)
sm = smoothness(w, 30, 300)
check("K9 closed loop stays on path (GNSS on, no current)", sm["xte_rms"] < 2.0, f"RMS distance {sm['xte_rms']:.2f} m")

# K10: in a long outage the TRUE boat leaves the path further than the pilot believes
w = run_scenario(seed=1, t_end=430, outage=(300, 120), pilot_mode="estimate", current_on=False)
so = smoothness(w, 300, 420)
check("K10 outage: true deviation > believed deviation", so["xte_max"] > so["xte_est_max"],
      f"true max {so['xte_max']:.2f} m, believed max {so['xte_est_max']:.2f} m")

# K11: current switch: with the current on, the boat is pushed off the path (steady offset)
off = smoothness(run_scenario(seed=1, t_end=200, pilot_mode="truth", current_on=False), 30, 180)
on = smoothness(run_scenario(seed=1, t_end=200, pilot_mode="truth", current_on=True), 30, 180)
check("K11 current switch changes the true motion", on["xte_rms"] > off["xte_rms"] + 1.0,
      f"RMS distance from path: current off {off['xte_rms']:.2f} m, on {on['xte_rms']:.2f} m")

# ------------------------------------------------------------------ drone (3-D EKF)
# K12: drone with ideal sensors -> estimate follows the truth
w = FilterWorld(seed=3, vehicle="quad")
for s_ in w.suite.values():
    s_.ideal = True
w.advance(120)
h, err = w.errors()
check("K12 drone, ideal sensors: position error small", err[h["t"] > 10].max() < 0.5, f"max {err[h['t'] > 10].max():.3f} m")

# K13: drone filter is accurate and consistent with GNSS on
w = run_scenario(seed=1, t_end=200, vehicle="quad", pilot_mode="truth")
h, err = w.errors(); t = h["t"]; m = t > 20
r2 = 2 * np.hypot(h["sN"], h["sE"])
ey = np.angle(np.exp(1j * (h["epsi"] - h["psi"])))
rmse = np.sqrt(np.mean(err[m] ** 2)); fin = np.mean(err[m] < r2[m]); fy = np.mean(np.abs(ey[m]) < 2 * h["spsi"][m])
check("K13 drone: RMSE < 1.5 m, consistent", rmse < 1.5 and fin > 0.9 and fy > 0.9,
      f"RMSE {rmse:.2f} m, inside 2DRMS {fin:.2f}, yaw inside 2 sigma {fy:.2f}")

# K14: drone outage: uncertainty grows, error stays inside the filter's 2DRMS
w = run_scenario(seed=1, t_end=210, outage=(140, 60), vehicle="quad", pilot_mode="truth")
st = outage_stats(w)[0]
check("K14 drone outage: error inside 2DRMS", st["max_err"] < st["end_2drms"],
      f"max {st['max_err']:.1f} m, 2DRMS at end {st['end_2drms']:.1f} m")

# K15: drone closed loop (pilot uses the estimate) follows the path with GNSS on
w = run_scenario(seed=1, t_end=200, vehicle="quad", pilot_mode="estimate")
sm = smoothness(w, 20, 200)
check("K15 drone closed loop stays near path", sm["xte_rms"] < 5.0, f"RMS distance {sm['xte_rms']:.2f} m")

# ------------------------------------------------------------------ EKF and ESKF forms (both vehicles)
from nav_filter import QuadQuatEKF, dRv_dq, EQ, EBA, EBG
from quadrotor_6dof import quat_to_rot, euler_to_quat

# K16: boat ESKF = boat EKF (all errors additive, so the two forms must give the same numbers)
a = run_scenario(seed=2, t_end=200, outage=(150, 30), filter_type="ekf", current_on=False)
b = run_scenario(seed=2, t_end=200, outage=(150, 30), filter_type="eskf", current_on=False)
ha, hb = a.hist.arrays(), b.hist.arrays()
d = max(np.abs(ha["eN"] - hb["eN"]).max(), np.abs(ha["eE"] - hb["eE"]).max())
check("K16 boat: ESKF and EKF give the same estimate", d < 1e-6, f"largest difference {d:.1e} m")

# K17: drone quaternion EKF, Jacobian of R(q) v and of one prediction step
q = euler_to_quat(0.3, -0.2, 1.1); v = np.array([1.0, -2.0, 0.5]); N = np.zeros((3, 4))
for i in range(4):
    e = np.zeros(4); e[i] = 1e-6
    N[:, i] = (quat_to_rot(q + e) @ v - quat_to_rot(q - e) @ v) / 2e-6
k = QuadQuatEKF(); k.s.imu_integration = "euler"
k.initialize(0, np.zeros(3), np.array([0.5, -0.3, -9.7]), 0.4, 0.0)
k.v = np.array([3.0, -1.0, 0.5]); k.ba = np.array([0.02, -0.01, 0.03]); k.bg = np.array([0.001, -0.002, 0.0005])
g_, a_, dt_ = np.array([0.1, -0.05, 0.2]), np.array([0.5, -0.3, -9.7]), 0.01
x0 = k.x.copy()
def _step(x):
    kk = QuadQuatEKF(); kk.s.imu_integration = "euler"; kk.x = x.copy(); kk.P = np.zeros((21, 21)); kk.ready = True
    kk.predict(g_, a_, dt_); return kk.x
Fn = np.zeros((21, 21))
for i in range(21):
    e = np.zeros(21); e[i] = 1e-6
    Fn[:, i] = (_step(x0 + e) - _step(x0 - e)) / 2e-6
Fa = k._F(x0[EQ], a_ - x0[EBA], g_ - x0[EBG], dt_)
mk = np.ones((21, 21), bool); mk[0:3, :] = False
e1, e2 = np.abs(dRv_dq(q, v) - N).max(), np.abs(Fa - Fn)[mk].max()
check("K17 drone EKF Jacobians", e1 < 1e-8 and e2 < 1e-4, f"dRv/dq {e1:.1e}, F {e2:.1e}")

# K18: drone EKF keeps |q| = 1 and is accurate and consistent with GNSS on
w = run_scenario(seed=1, t_end=200, vehicle="quad", pilot_mode="truth", filter_type="ekf")
h, err = w.errors(); t = h["t"]; m = t > 20
r2 = 2 * np.hypot(h["sN"], h["sE"])
rmse = np.sqrt(np.mean(err[m] ** 2)); fin = np.mean(err[m] < r2[m]); nq = abs(np.linalg.norm(w.kf.q) - 1)
check("K18 drone EKF: RMSE < 1.5 m, consistent, |q| = 1", rmse < 1.5 and fin > 0.9 and nq < 1e-6,
      f"RMSE {rmse:.2f} m, inside 2DRMS {fin:.2f}, | |q| - 1 | = {nq:.1e}")

# K19: drone EKF and ESKF agree closely in a 60 s outage (same data)
a = run_scenario(seed=1, t_end=210, outage=(140, 60), vehicle="quad", pilot_mode="truth", filter_type="ekf")
b = run_scenario(seed=1, t_end=210, outage=(140, 60), vehicle="quad", pilot_mode="truth", filter_type="eskf")
sa, sb = outage_stats(a)[0], outage_stats(b)[0]
check("K19 drone EKF vs ESKF in an outage", abs(sa["end_err"] - sb["end_err"]) < 0.2 * max(sb["end_err"], 1.0),
      f"error at end: EKF {sa['end_err']:.2f} m, ESKF {sb['end_err']:.2f} m")

print(f"\n{sum(results)}/{len(results)} tests passed")
