"""Checks of the normal (stage-1) Kalman filters against the textbook structure of Shin (2001), ch. 2-3."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nav_filter import PlanarINSEKF, QuadINSEKF, FilterSettings, QuadFilterSettings, drot2d, IP, IV, IPSI, IBG, IBA, quat_exp, skew
from usv_3dof import rot2d, wrap_angle
from quadrotor_6dof import quat_mult, quat_to_rot
from filter_world import FilterWorld, run_scenario, outage_stats

out = {}
# ---------- V1: Jacobian F of the boat filter == numerical derivative of its own prediction
kf = PlanarINSEKF(); kf.initialize(0, np.array([3.0, -2.0]), 0.7)
rng = np.random.default_rng(0)
kf.x[:] = rng.normal(size=11) * [5, 5, 1, 1, 1, 0.01, 0.05, 0.05, 1, 1, 0.05]
x0 = kf.x.copy(); g, a, dt = 0.05, np.array([0.3, -0.2]), 0.01
def f(x):
    k = PlanarINSEKF(); k.initialize(0, x[:2], x[4]); k.x = x.copy(); k.predict(g, a, dt); return k.x
kf.predict(g, a, dt)
# recover the F used: P' = F P F^T + Q with P = I-> not direct; recompute F the same way as the code
P0 = np.eye(11); k2 = PlanarINSEKF(); k2.initialize(0, x0[:2], x0[4]); k2.x = x0.copy(); k2.P = np.zeros((11, 11)); k2.predict(g, a, dt)
Qd = k2.P.copy()
Fnum = np.zeros((11, 11))
for i in range(11):
    e = np.zeros(11); e[i] = 1e-6
    d = f(x0 + e) - f(x0 - e); d[IPSI] = wrap_angle(d[IPSI]); Fnum[:, i] = d / 2e-6
# extract the analytic F by propagating unit covariances
Fan = np.zeros((11, 11))
for i in range(11):
    k3 = PlanarINSEKF(); k3.initialize(0, x0[:2], x0[4]); k3.x = x0.copy()
    k3.P = np.zeros((11, 11)); k3.P[i, i] = 1.0; k3.predict(g, a, dt)
    col = np.sqrt(np.maximum(np.diag(k3.P - Qd), 0)) * np.sign(np.diag(k3.P - Qd) + 1e-30)
    Fan[:, i] = (k3.P - Qd)[:, i] / max(np.sqrt(k3.P[i, i] - Qd[i, i]), 1e-12)
out["V1 boat: max |F_code - F_numeric|"] = float(np.abs(Fan - Fnum).max())

# ---------- V2: drone ESKF error Jacobian vs numerical (perturb true state, see error growth)
q = QuadINSEKF(); q.initialize(0, np.zeros(3), np.array([0.5, -0.3, -9.7]), 0.4, 0.0)
q.v = np.array([3.0, -1.0, 0.5]); q.ba = np.array([0.02, -0.01, 0.03]); q.bg = np.array([0.001, -0.002, 0.0005])
gy, ac = np.array([0.1, -0.05, 0.2]), np.array([0.5, -0.3, -9.7])
def nominal(p, v, qq, ba, bg):
    w = gy - bg; fb = ac - ba; R = quat_to_rot(qq); an = R @ fb + np.array([0, 0, 9.81])
    return p + v * dt + 0.5 * an * dt * dt, v + an * dt, quat_mult(qq, quat_exp(w * dt))
p0, v0, q0, ba0, bg0 = q.p.copy(), q.v.copy(), q.q.copy(), q.ba.copy(), q.bg.copy()
P_, V_, Q_ = nominal(p0, v0, q0, ba0, bg0)
def err_after(dx):
    # true state = nominal (+) dx; propagate both; error = true - nominal
    pt, vt = p0 + dx[0:3], v0 + dx[3:6]; qt = quat_mult(q0, quat_exp(dx[6:9])); bat, bgt = ba0 + dx[9:12], bg0 + dx[12:15]
    # the TRUE vehicle sees the same sensor readings; its own (true) biases are bat, bgt
    w = gy - bgt; fb = ac - bat; R = quat_to_rot(qt); an = R @ fb + np.array([0, 0, 9.81])
    p1, v1, q1 = pt + vt * dt + 0.5 * an * dt * dt, vt + an * dt, quat_mult(qt, quat_exp(w * dt))
    dq = quat_mult(np.r_[Q_[0], -Q_[1:]], q1); dth = 2 * dq[1:] * np.sign(dq[0])
    return np.r_[p1 - P_, v1 - V_, dth, bat - ba0, bgt - bg0]
Fnum = np.zeros((15, 15))
for i in range(15):
    e = np.zeros(15); e[i] = 1e-6
    Fnum[:, i] = (err_after(e) - err_after(-e)) / 2e-6
q.P = np.zeros((20, 20)); 
# analytic F as written in the code
w = gy - q.bg; fb = ac - q.ba; R = quat_to_rot(q.q)
Fa = np.eye(15); Fa[0:3, 3:6] = np.eye(3) * dt; Fa[3:6, 6:9] = -R @ skew(fb) * dt; Fa[3:6, 9:12] = -R * dt
Fa[6:9, 6:9] = np.eye(3) - skew(w * dt); Fa[6:9, 12:15] = -np.eye(3) * dt
# the code ignores the dt^2 terms of position (first order, Shin eq. 3.38: Phi = I + F dt)
m = np.ones((15, 15), bool); m[0:3, :] = False
out["V2 drone: max |F_code - F_numeric| (velocity/attitude/bias rows)"] = float(np.abs(Fa - Fnum)[m].max())
out["V2 drone: position rows (dt^2 terms the code drops, Shin eq. 3.38)"] = float(np.abs(Fa - Fnum)[~m].max())

# ---------- V3: pure inertial navigation (no GNSS, no compass), perfect sensors, perfect start
for veh, T in (("usv", 300.0), ("quad", 120.0)):
    w = FilterWorld(seed=1, vehicle=veh, pilot_mode="truth", current_on=False)
    for s in w.suite.values(): s.ideal = True
    w.advance(5.0)
    kf = w.kf
    x = w.x
    if veh == "usv":
        kf.x[:] = 0; kf.x[0:2] = x[0:2]; kf.x[IV] = rot2d(x[2]) @ x[3:5]; kf.x[IPSI] = x[2]
    else:
        kf.p = x[0:3].copy(); kf.v = x[3:6].copy(); kf.q = x[6:10].copy(); kf.ba[:] = 0; kf.bg[:] = 0; kf.cp[:] = 0; kf.cpsi = 0; kf.bb = 0
    for k in ("gnss_pos", "gnss_vel", "mag") + (("baro",) if veh == "quad" else ()):
        w.suite[k].enabled = False
    w.advance(T)
    h, err = w.errors()
    dist = np.sum(np.hypot(np.diff(h["pN"]), np.diff(h["pE"])))
    out[f"V3 {veh}: INS only, perfect sensors, {T:.0f} s: final error [m] / distance [m]"] = (float(err[-1]), float(dist))

# ---------- V4: Monte Carlo consistency (20 seeds) of the 60 s outage: share of time inside 2DRMS
for veh in ("usv", "quad"):
    ins, nees = [], []
    for seed in range(1, 21):
        w = run_scenario(seed=seed, t_end=330 if veh == "usv" else 230, outage=(250 if veh == "usv" else 150, 60),
                         vehicle=veh, pilot_mode="truth", current_on=True)
        h, err = w.errors(); t = h["t"]; m = t > 30
        r2 = 2 * np.hypot(h["sN"], h["sE"])
        ins.append(np.mean(err[m] < r2[m]))
        eN, eE = h["eN"] - h["pN"], h["eE"] - h["pE"]
        sN2, sE2, sNE = h["sN"] ** 2, h["sE"] ** 2, h["sNE"]
        det = sN2 * sE2 - sNE ** 2
        nees.append(np.mean(((sE2 * eN ** 2 - 2 * sNE * eN * eE + sN2 * eE ** 2) / det)[m]))
    out[f"V4 {veh}: share of time inside 2DRMS (20 seeds, mean/min)"] = (float(np.mean(ins)), float(np.min(ins)))
    out[f"V4 {veh}: average position NEES (ideal = 2)"] = float(np.mean(nees))
for k, v in out.items():
    print(k, "=", v)
