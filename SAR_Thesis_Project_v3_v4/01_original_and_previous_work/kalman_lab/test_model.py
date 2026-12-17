"""
test_model.py -- Checks for the model-based filters (model_nav.py, model_world.py).

Run:  python test_model.py   (takes several minutes)
"""
import numpy as np
import model_world as _mw; _mw.ModelWorld.LEGACY = True     # this old script tests the OLD model filters

from model_nav import BoatModel, QuadModel, model_error_signs, boat_rpm_from_thrust, boat_thrust_from_rpm, \
    quad_rpm_from_thrust, QUAD_KT
from model_world import ModelWorld, run_pair, outage_numbers
from filter_world import run_scenario
from quadrotor_6dof import quat_to_rot, euler_to_quat
from nav_filter import quat_exp

results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}")


# M1: propeller law: speed -> thrust -> speed gives back the same number
T = np.array([12.0, -7.0])
check("M1 boat propeller law n <-> T", np.allclose(boat_thrust_from_rpm(boat_rpm_from_thrust(T)), T),
      f"T = {T} N -> n = {np.round(boat_rpm_from_thrust(T), 2)} rev/s")
check("M1b drone propeller law", abs(QUAD_KT * quad_rpm_from_thrust(3.7) ** 2 - 3.7) < 1e-12,
      f"hover 3.68 N -> {quad_rpm_from_thrust(3.68):.1f} rev/s")

# M2: Jacobian of the virtual boat (analytic, used by the filter) == numerical derivative
bm = BoatModel(0.15, model_error_signs("usv", 3))
nu, n = np.array([1.3, -0.2, 0.15]), np.array([35.0, 28.0])
A = bm.jacobian(nu)
An = np.zeros((3, 3))
for i in range(3):
    e = np.zeros(3); e[i] = 1e-6
    An[:, i] = (bm.nu_dot(nu + e, n) - bm.nu_dot(nu - e, n)) / 2e-6
err = np.abs(A - An).max()
check("M2 boat model Jacobian", err < 1e-6, f"max difference {err:.1e}")

# M3: Jacobians of the virtual drone, including the attitude error
qm = QuadModel(0.15, model_error_signs("quad", 3))
R = quat_to_rot(euler_to_quat(0.2, -0.15, 0.7))
vm, wm, n4 = np.array([4.0, -2.0, 0.5]), np.array([0.2, -0.1, 0.3]), np.array([110.0, 105.0, 108.0, 112.0])
vdot, wdot, A_vv, A_vth, A_ww = qm.jacobians(R, vm, wm, n4)
f = lambda R_, v_, w_: qm.derivs(R_, v_, w_, n4)[:2]
num = {"vv": np.zeros((3, 3)), "vth": np.zeros((3, 3)), "ww": np.zeros((3, 3))}
for i in range(3):
    e = np.zeros(3); e[i] = 1e-6
    num["vv"][:, i] = (f(R, vm + e, wm)[0] - f(R, vm - e, wm)[0]) / 2e-6
    Rp, Rm = R @ quat_to_rot(quat_exp(e)), R @ quat_to_rot(quat_exp(-e))
    num["vth"][:, i] = (f(Rp, vm, wm)[0] - f(Rm, vm, wm)[0]) / 2e-6
    num["ww"][:, i] = (f(R, vm, wm + e)[1] - f(R, vm, wm - e)[1]) / 2e-6
err = max(np.abs(A_vv - num["vv"]).max(), np.abs(A_vth - num["vth"]).max(), np.abs(A_ww - num["ww"]).max())
check("M3 drone model Jacobians (incl. attitude)", err < 1e-5, f"max difference {err:.1e}")

# M4: adding the second filter does not change the normal filter (same sensor data, same numbers)
a = run_scenario(seed=2, t_end=120, vehicle="usv", current_on=False)
b = run_pair(seed=2, t_end=120, vehicle="usv", current_on=False)
ha, hb = a.hist.arrays(), b.hist.arrays()
n = min(len(ha["t"]), len(hb["t"]))
check("M4 normal filter unchanged inside ModelWorld", np.allclose(ha["eN"][:n], hb["eN"][:n]) and
      np.allclose(ha["pN"][:n], hb["pN"][:n]), f"{n} samples compared")

# M5: exact model, no current: the virtual boat follows the true water-relative speed; model-error states stay 0
w = run_pair(seed=1, vehicle="usv", t_end=300, current_on=False, model_error=0.0)
hm = w.hm.arrays(); m = hm["t"] > 60
eu = np.sqrt(np.mean((hm["mu"][m] - hm["mu_true"][m]) ** 2))
km = w.kfm
check("M5 boat: virtual boat speed; model never changed", eu < 0.05 and np.all(km.x[km.ib] == 0.0),
      f"speed error RMS {eu:.3f} m/s, model-error states {km.x[km.ib]}")

# M6: with GNSS on the model-based filter is not worse than the normal filter
h, hm, errm = w.errors_model()
_, errn = w.errors()
k = h["t"][:len(errm)] > 60
rn, rm = np.sqrt(np.mean(errn[:len(errm)][k] ** 2)), np.sqrt(np.mean(errm[k] ** 2))
check("M6 GNSS on: model-based not worse", rm <= 1.1 * rn, f"RMSE normal {rn:.2f} m, model-based {rm:.2f} m")

# M7: no current/wind, outage 120 s. (a) well calibrated model (5 % error): smaller error than the normal
#     filter; (b) badly calibrated model (20 % error): maybe not better, but still HONEST (inside its 2DRMS)
for veh, t0 in (("usv", 300.0), ("quad", 200.0)):
    for eps in (0.05, 0.2):
        w = run_pair(seed=1, vehicle=veh, t_end=t0 + 125, current_on=False, model_error=eps, outage=(t0, 120))
        o = outage_numbers(w, t0, 120)
        ok = o["inside_model"] > 0.9 and (o["max_model"] < o["max_normal"] if eps < 0.1 else True)
        check(f"M7 {veh}: {100 * eps:.0f} % model error, outage 120 s", ok,
              f"max error normal {o['max_normal']:.1f} m, model-based {o['max_model']:.1f} m, "
              f"model-based inside its 2DRMS {o['inside_model']:.2f}")

# M8: current on (the model assumes none): fixed trust -> over-confident; adaptive trust -> honest again
from model_nav import ModelAidSettings
res = {}
for adapt in (False, True):
    ad = ModelAidSettings("usv"); ad.adaptive = adapt
    w = run_pair(seed=4, vehicle="usv", t_end=425, current_on=True, model_error=0.0, outage=(300, 120), aid=ad)
    res[adapt] = (outage_numbers(w, 300, 120), w.kfm.model_state()["sb"])
check("M8 current on: adaptive trust keeps the model-based filter honest",
      res[True][0]["inside_model"] > 0.9 and res[True][1] > res[False][1],
      f"inside 2DRMS fixed {res[False][0]['inside_model']:.2f} -> adaptive {res[True][0]['inside_model']:.2f}; "
      f"sigma_b {res[False][1]:.2f} -> {res[True][1]:.2f} m/s; max error {res[True][0]['max_model']:.1f} m "
      f"(normal {res[True][0]['max_normal']:.1f} m)")

# M9: drone model-based EKF (quaternion state): Jacobian of the virtual drone with respect to q
from model_nav import QuadModelEKF, MVM
from nav_filter import EQ
km = QuadModelEKF(model=qm)
km.initialize(0, np.zeros(3), np.array([0.3, -0.2, -9.7]), 0.7, 0.0)
km.q = euler_to_quat(0.2, -0.15, 0.7); km.vm = vm; km.wm = wm; km.set_rpm(n4)
km.s.imu_integration = "euler"
x0, P0 = km.x.copy(), km.P.copy()
km.predict(np.zeros(3), np.array([0.0, 0.0, -9.81]), 0.01)
Fv = None
def vm_next(x):
    k2 = QuadModelEKF(model=qm); k2.initialize(0, np.zeros(3), np.array([0.3, -0.2, -9.7]), 0.7, 0.0)
    k2.s.imu_integration = "euler"; k2.x = x.copy(); k2.set_rpm(n4)
    k2.predict(np.zeros(3), np.array([0.0, 0.0, -9.81]), 0.01); return k2.x[MVM]
Nq = np.zeros((3, 4))
for i in range(4):
    e = np.zeros(km.nx); e[6 + i] = 1e-6
    Nq[:, i] = (vm_next(x0 + e) - vm_next(x0 - e)) / 2e-6
# the filter's block: rebuild it the same way as predict() does
from nav_filter import dRv_dq, dRTv_dq
from quadrotor_6dof import quat_to_rot as _qr
q0 = x0[EQ]; R0 = _qr(q0)
_, _, Fb, vb, _ = qm.derivs(R0, vm, wm, n4)
JD = -np.diag(qm.d + 2 * qm.c * np.abs(vb))
Aq = (dRv_dq(q0, Fb) + R0 @ JD @ dRTv_dq(q0, vm)) / qm.m * 0.01
err = np.abs(Aq - Nq).max()
check("M9 drone model EKF: Jacobian of the virtual drone w.r.t. q", err < 1e-8, f"max difference {err:.1e}")

# M11: current filter: learns the current with GNSS; its model-error states also stay 0 (never estimated)
from model_world import ModelWorld
w = ModelWorld(seed=3, vehicle="usv", current_on=True, model_error=0.1, third=True, pilot_mode="truth")
w.advance(300)
ms = w.kfc.model_state(); hc = w.hc.arrays()
fe = np.hypot(ms["fN"] - hc["fN_true"][-1], ms["fE"] - hc["fE_true"][-1])
check("M11 boat + current: current estimate", fe < 0.1 and np.all(w.kfc.x[w.kfc.ib] == 0.0),
      f"estimate {ms['fN']:.2f}, {ms['fE']:.2f} | true {hc['fN_true'][-1]:.2f}, {hc['fE_true'][-1]:.2f} m/s")

print(f"\n{sum(results)}/{len(results)} checks passed")
