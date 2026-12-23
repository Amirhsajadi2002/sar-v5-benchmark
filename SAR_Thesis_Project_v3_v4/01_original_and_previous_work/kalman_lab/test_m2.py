"""
test_m2.py -- checks for the second model lab (ko_quad.py, waves.py, m2_filters.py, m2_world.py).
    python test_m2.py
"""
import numpy as np

from ko_quad import KoQuad, KoParams, ko_filter_model
from waves import WaveUSV, WaveField
from usv_3dof import USV3DOF
from environment import CurrentField, no_wind
from m2_filters import M2Settings, IAETrust
from m2_world import M2World

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {info}")


# K1: Ko coefficients from Tables 4, 5; k_l = 0.4 at hover; hover holds still
q = KoQuad()
p = KoParams()
x = q.initial_state(pos=(0, 0, -50))
x0 = x.copy()
for i in range(300):
    x = q.step(x, q.mix(p.m * p.g, np.zeros(3)), i * 0.01, 0.01, no_wind)
check("K1 Ko drone hovers with Ko's coefficients", np.abs(x[0:6] - x0[0:6]).max() < 1e-3 and abs(q.eq.kl(x[13:17]) - 0.4) < 1e-3,
      f"drift {np.abs(x[0:6] - x0[0:6]).max():.1e}, k_l {q.eq.kl(x[13:17]):.3f}")

# K2: torques of eq. (11) agree with the rotor places / mixer (roll command -> roll acceleration only)
r = q.rpm_cmd(q.mix(p.m * p.g, np.array([0.05, 0.0, 0.0])))
wd = q.eq.wdot(np.zeros(3), r)
check("K2 eq. (11) agrees with the mixer", wd[0] > 0 and abs(wd[1]) < 1e-6 and abs(wd[2]) < 1e-6, f"{wd.round(4)}")

# K3: accelerometer = Ko eq. (12)-(14): -k_l v_b in the plane
v = np.array([3.0, -1.0, 0.0])
f = q.eq.specific_force(np.array([1.0, 0, 0, 0]), v, x[13:17])
check("K3 accelerometer = -k_l v_body (eq. 12, 13)", np.allclose(f[:2], -0.4 * v[:2], atol=1e-3), f"{f.round(3)}")

# K4: the filter's model: drag / torque / inertia wrong by eps, mass by 1 % (weighed), thrust by 2 % (hover)
m = ko_filter_model(0.1, 1)
ok4 = (np.allclose(np.abs(m.alpha / p.alpha - 1), 0.02) and abs(abs(m.m / p.m - 1) - 0.01) < 1e-9
       and abs(abs(m.lam1 / p.lam1 - 1) - 0.1) < 1e-9 and np.allclose(np.abs(m.beta / p.beta - 1), 0.1))
check("K4 calibration error: thrust 2 %, mass 1 %, drag/torque 10 %", ok4,
      f"alpha {m.alpha[0] / p.alpha[0]:.3f} m {m.m / p.m:.3f} lam1 {m.lam1 / p.lam1:.3f}")

# W1: no waves = the old boat exactly
b0, b1 = USV3DOF(), WaveUSV(wave=WaveField(0.0))
xx = np.array([0, 0, 0.3, 1.2, 0.1, 0.05, 10, 12.0])
check("W1 waves off = old boat model", np.allclose(b0.deriv(xx, np.array([10, 12.0]), 5.0, CurrentField()),
                                                  b1.deriv(xx, np.array([10, 12.0]), 5.0, CurrentField())))

# W2: waves give the accelerometer pushes of a few tenths of m/s^2
wf = WaveField(0.6)
acc = np.array([np.hypot(*wf.acc(0, 0, t)) for t in np.arange(0, 200, 0.1)])
check("W2 medium waves: water acceleration 0.1-1 m/s^2 rms", 0.1 < np.sqrt(np.mean(acc ** 2)) < 1.0,
      f"rms {np.sqrt(np.mean(acc ** 2)):.2f}")

# A1: user's adaptive rule
c = M2Settings("usv"); tr = IAETrust(c)
for _ in range(500):
    tr.gnss(np.array([0.3, 0.0]))
Rn = np.diag(tr.R())
check("A1 R = R_base + alpha C_v, C_v -> e^2", abs(Rn[0] - (c.sigma_base ** 2 + c.alpha * 0.09)) < 1e-3 and
      abs(Rn[1] - c.sigma_base ** 2) < 1e-9, f"{Rn.round(4)}")

# A2: R_model is frozen in an outage
w = M2World("usv", "A", flow_on=True, model_error=0.1)
w.advance(60)
w.start_timed_outage(30)
w.advance(1)
R0 = w.kf["green"].trust.R().copy()
w.advance(20)
check("A2 R_model frozen while GNSS is off", np.allclose(R0, w.kf["green"].trust.R()))

# A3: perfect model, no current: model velocity = true water velocity
w = M2World("usv", "A", flow_on=False, model_error=0.0)
w.advance(100)
e = np.hypot(*(w.kf["green"].model_ground_vel() - w.true_vel()))
check("A3 perfect boat model gives the true velocity", e < 0.03, f"{e:.3f} m/s")

# B1: Ko boat filter follows GNSS while it is on
w = M2World("usv", "B", flow_on=False, model_error=0.1)
w.advance(100)
a = w.arrays()
check("B1 Ko-style boat filter with GNSS: mean error < 2 m", a["green_err"].mean() < 2.0, f"{a['green_err'].mean():.2f} m")


# ---- added after the bias fix and the move of architecture A into the main studio
from studio_engine import Engine, default_config
w = M2World("usv", "B", 1, True, "Off", 0.10); w.advance(224.0)
psi_err = abs(np.degrees((w.est("purple")[2] - w.x[2] + np.pi) % (2 * np.pi) - np.pi))
check("B2 Ko-style boat filter with IMU bias states: heading error < 4 deg (was 13 deg)", psi_err < 4.0, f"{psi_err:.1f} deg")
E = Engine(default_config(), vehicle="usv", seed=1, pilot_mode="truth", env_on=True)
E.advance(400.0); E.W.start_timed_outage(120.0); E.advance(119.5)
h, hc, ec = E.W.errors_current(); en = np.hypot(h["eN"] - h["pN"], h["eE"] - h["pE"])
check("S1 main studio uses architecture A; purple beats normal in a 120 s outage with current",
      type(E.W.kfc).__name__ == "StudioBoatEKF" and ec[-1] < en[-1], f"purple {ec[-1]:.1f} m, normal {en[-1]:.1f} m")
# ---- options for the wind / current (added with the flow-change test)
from m2_world import DrydenWind, GustyWind
d = DrydenWind(3.0, seed=1)
dv = np.array([3.0, 4.0]) / 5.0
s_al, s_ac = (d.g @ dv).std(), (d.g @ np.array([-dv[1], dv[0]])).std()
check("W3 Dryden gusts: std along and across the wind = the specification value (within 10 %)",
      abs(s_al / d.sigma - 1) < 0.10 and abs(s_ac / d.sigma - 1) < 0.10,
      f"spec {d.sigma:.3f}, along {s_al:.3f}, across {s_ac:.3f} m/s, gust length {d.L:.0f} m")
w0 = M2World("quad", "A", 1, True); w1 = M2World("quad", "A", 1, True, gust="markov", flow_step=0.0)
check("W4 default wind unchanged by the new options", type(w0.field) is GustyWind and np.allclose(w0.field.g, w1.field.g))
w = M2World("usv", "A", 1, True, flow_step=1 / 3, flow_step_delay=5.0)
w.advance(20.0); f0 = w.true_flow().copy(); w.set_gnss(False); w.advance(4.0); f1 = w.true_flow().copy()
w.advance(2.0); f2 = w.true_flow().copy()
check("W5 flow change: nothing before the delay, +0.1 m/s after it", abs(f1[1] - f0[1]) < 0.005 and abs(f2[1] - f0[1] - 0.1) < 0.005,
      f"east current {f0[1]:.3f} -> {f1[1]:.3f} -> {f2[1]:.3f} m/s")
print(f"\n{sum(ok)}/{len(ok)} passed")
