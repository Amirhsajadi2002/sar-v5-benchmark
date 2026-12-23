"""
test_models.py -- Physics checks for both vehicle models.

Run:  python test_models.py
Each test compares the simulation with a result we know from physics.
"""
import numpy as np
from usv_3dof import USV3DOF, wrap_angle
from quadrotor_6dof import Quadrotor6DOF, QuadParams, quat_to_euler
from environment import no_current, no_wind
from controllers import QuadWaypointController

PASS, FAIL = [], []


def check(name, cond, info=""):
    (PASS if cond else FAIL).append(name)
    print(f"[{'OK ' if cond else 'BAD'}] {name}  {info}")


def run_usv(usv, x, T_cmd, T_end, dt, current):
    t = 0.0
    while t < T_end - 1e-9:
        x = usv.step(x, T_cmd, t, dt, current)
        t += dt
    return x


def run_quad(quad, x, T_cmd, T_end, dt, wind):
    t = 0.0
    while t < T_end - 1e-9:
        x = quad.step(x, T_cmd, t, dt, wind)
        t += dt
    return x


# ======================= USV tests =======================
usv = USV3DOF()
dt = 0.05

# U1: no input, no current -> vessel stays at rest
x = run_usv(usv, usv.initial_state(), np.zeros(2), 60, dt, no_current)
check("U1 rest stays at rest", np.allclose(x[:6], 0, atol=1e-12))

# U2: no thrust, constant current -> vessel drifts WITH the current
Vc = np.array([0.2, 0.4])
cur = lambda N, E, t: Vc
x = run_usv(usv, usv.initial_state(psi=0.7), np.zeros(2), 600, dt, cur)
vg = usv.ground_velocity_ned(x)
check("U2 drifts with current", np.allclose(vg, Vc, atol=1e-3),
      f"ground vel = {vg.round(4)}, current = {Vc}")

# U3: equal thrust -> steady surge speed from  T = -Xu U - Xuu U^2
T = 30.0
x = run_usv(usv, usv.initial_state(), np.array([T, T]), 300, dt, no_current)
p = usv.p
U_th = (p.Xu + np.sqrt(p.Xu ** 2 - 4 * p.Xuu * 2 * T)) / (2 * p.Xuu)
U_th = abs(U_th)
check("U3 steady surge speed", abs(x[3] - U_th) < 1e-3,
      f"sim = {x[3]:.4f} m/s, theory = {U_th:.4f} m/s")

# U4: same thrust + current along the heading -> ground speed = U_th + Vc
cur2 = lambda N, E, t: np.array([0.3, 0.0])
x = run_usv(usv, usv.initial_state(), np.array([T, T]), 300, dt, cur2)
check("U4 speed over ground = water speed + current",
      abs(x[3] - (U_th + 0.3)) < 1e-3, f"u = {x[3]:.4f}")

# U5: differential thrust -> turns to starboard (psi increases)
x = run_usv(usv, usv.initial_state(), np.array([30.0, 10.0]), 20, dt,
            no_current)
check("U5 more port thrust turns to starboard", x[5] > 0,
      f"r = {x[5]:.3f} rad/s")

# U6: unforced motion loses energy (C does no work, D dissipates).
# Uses the FULL Fossen model (Munk moment on), where C is skew-symmetric.
from usv_3dof import USVParams
usv_full = USV3DOF(USVParams(munk_moment=True))
x = usv_full.initial_state(u=1.5, v=0.3, r=0.2)
E0 = usv_full.kinetic_energy_relative(x, no_current, 0)
ok, t = True, 0.0
for _ in range(1000):
    xn = usv_full.step(x, np.zeros(2), t, dt, no_current)
    E1 = usv_full.kinetic_energy_relative(xn, no_current, t)
    ok &= E1 <= E0 + 1e-9
    x, E0, t = xn, E1, t + dt
check("U6 kinetic energy never increases (full model)", ok)

# U7: C matrices are skew-symmetric (Fossen property, full model)
nu = np.array([1.2, -0.4, 0.3])
Crb, Ca = usv_full.C_RB(nu), usv_full.C_A(nu)
check("U7 C_RB and C_A skew-symmetric (full model)",
      np.allclose(Crb, -Crb.T) and np.allclose(Ca, -Ca.T))

# U8: default model is stable in sway-yaw at cruise speed (open loop)
U = 1.5
Tc = (-p.Xu * U - p.Xuu * U * U) / 2
x0 = usv.initial_state(u=U); x0[6:8] = Tc
f0 = usv.deriv(x0, np.array([Tc, Tc]), 0, no_current)
Jac = np.zeros((2, 2))
for j, k in enumerate([4, 5]):
    xx = x0.copy(); xx[k] += 1e-6
    Jac[:, j] = (usv.deriv(xx, np.array([Tc, Tc]), 0, no_current)[[4, 5]]
                 - f0[[4, 5]]) / 1e-6
ev = np.linalg.eigvals(Jac)
check("U8 sway-yaw open-loop stable", np.all(ev.real < 0),
      f"eigenvalues = {ev.real.round(3)}")

# ======================= Quadrotor tests =======================
quad = Quadrotor6DOF()
dtq = 0.005
qp = quad.p

# Q1: hover thrust, level -> stays still
x0 = quad.initial_state()
x = run_quad(quad, x0, quad.hover_thrust(), 10, dtq, no_wind)
check("Q1 hover stays still", np.allclose(x[:6], x0[:6], atol=1e-9))

# Q2: free fall without drag -> z = z0 + g t^2 / 2
quad_nd = Quadrotor6DOF(QuadParams(d_lin=np.zeros(3), c_quad=np.zeros(3)))
x0 = quad_nd.initial_state(hover=False)
x = run_quad(quad_nd, x0, np.zeros(4), 2.0, dtq, no_wind)
dz_th = 0.5 * qp.g * 2.0 ** 2
check("Q2 free fall", abs((x[2] - x0[2]) - dz_th) < 1e-6,
      f"dz = {x[2]-x0[2]:.5f}, theory = {dz_th:.5f}")

# Q3: pure yaw torque -> r = tau_z / Izz * t
Tz = 0.02
T_cmd = quad.mix(qp.m * qp.g, np.array([0, 0, Tz]))
x0 = quad.initial_state()
x0[13:17] = T_cmd
x = run_quad(quad, x0, T_cmd, 1.0, dtq, no_wind)
r_th = Tz / qp.J[2, 2] * 1.0
check("Q3 yaw spin-up", abs(x[12] - r_th) < 1e-6,
      f"r = {x[12]:.5f}, theory = {r_th:.5f}")

# Q4: quaternion stays unit length during a random tumble
rng = np.random.default_rng(0)
x = quad.initial_state()
x[10:13] = rng.normal(0, 3, 3)
t = 0.0
for _ in range(2000):
    x = quad.step(x, rng.uniform(0, qp.T_max, 4), t, dtq, no_wind)
    t += dtq
check("Q4 quaternion norm = 1", abs(np.linalg.norm(x[6:10]) - 1) < 1e-12)

# Q5: torque-free spin about a principal axis is constant
x0 = quad.initial_state()
x0[10:13] = [0.0, 0.0, 2.0]
x = run_quad(quad, x0, quad.hover_thrust(), 5, dtq, no_wind)
check("Q5 torque-free principal spin constant",
      np.allclose(x[10:13], [0, 0, 2.0], atol=1e-9))

# Q6: hover thrust in steady wind, no control -> drifts toward wind speed
W = np.array([4.0, -3.0, 0.0])
wind = lambda p, t: W
x = run_quad(quad, quad.initial_state(), quad.hover_thrust(), 60, dtq, wind)
check("Q6 uncontrolled drone drifts with wind",
      np.allclose(x[3:5], W[:2], atol=1e-3), f"v = {x[3:5].round(4)}")

# Q7: position hold in wind -> tilt angle matches drag / weight
Wn = 6.0
wind = lambda p, t: np.array([Wn, 0.0, 0.0])
ctrl = QuadWaypointController(quad, [[0, 0, -50]])
x = quad.initial_state()
t = 0.0
for _ in range(int(60 / dtq)):
    x = quad.step(x, ctrl(x, dtq), t, dtq, wind)
    t += dtq
roll, pitch, yaw = quat_to_euler(x[6:10])
# Wind blows toward North, so drag pushes the drone North. To hold position
# the thrust must lean South: nose UP, pitch th > 0.
# Body x = (cos th, 0, -sin th), body z = (sin th, 0, cos th) in NED.
# Airspeed in body: ub = -Wn cos th, wb = -Wn sin th.
from scipy.optimize import brentq


def tilt_eq(th):
    ub, wb = -Wn * np.cos(th), -Wn * np.sin(th)
    Fx = -qp.d_lin[0] * ub - qp.c_quad[0] * abs(ub) * ub
    Fz = -qp.d_lin[2] * wb - qp.c_quad[2] * abs(wb) * wb
    # vertical balance (NED z):  -Fx sin + Fz cos - T cos + m g = 0
    T = (qp.m * qp.g - Fx * np.sin(th) + Fz * np.cos(th)) / np.cos(th)
    # horizontal balance (NED x): Fx cos + Fz sin - T sin = 0
    return Fx * np.cos(th) + Fz * np.sin(th) - T * np.sin(th)


th_th = brentq(tilt_eq, 0.0, 0.6)
pos_err = np.linalg.norm(x[0:3] - [0, 0, -50])
check("Q7 position hold in wind: correct nose-up tilt",
      abs(pitch - th_th) < np.radians(0.1) and pos_err < 0.01,
      f"pitch = {np.degrees(pitch):.3f} deg, theory = {np.degrees(th_th):.3f} deg, "
      f"pos err = {pos_err:.4f} m")

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("Failed:", FAIL)
