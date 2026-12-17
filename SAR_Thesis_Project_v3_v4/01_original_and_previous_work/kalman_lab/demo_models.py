"""
demo_models.py -- Run both vehicles on a search pattern and plot the result.

Run:  python demo_models.py
Output: usv_demo.png, uav_demo.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from usv_3dof import USV3DOF
from quadrotor_6dof import Quadrotor6DOF, quat_to_euler
from controllers import USVWaypointController, QuadWaypointController
from environment import CurrentField, WindField, no_current, no_wind

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10,
    "legend.frameon": False,
})


def lawnmower(x0, y0, length, spacing, n_legs, z=None):
    """Back-and-forth search pattern (legs along North)."""
    pts = []
    for i in range(n_legs):
        y = y0 + i * spacing
        a, b = (x0, x0 + length) if i % 2 == 0 else (x0 + length, x0)
        pts += [[a, y], [b, y]]
    pts = np.array(pts, float)
    if z is not None:
        pts = np.column_stack([pts, np.full(len(pts), z)])
    return pts


# ============================ USV ============================
def run_usv(current, T_end=1400.0, dt=0.05):
    usv = USV3DOF()
    wp = np.vstack([[0, 0], lawnmower(0, 0, 300, 60, 4)])
    ctrl = USVWaypointController(usv, wp, U_d=1.5)
    x = usv.initial_state()
    log = {"t": [], "x": [], "Vg": []}
    t = 0.0
    while t < T_end and not ctrl.done:
        T_cmd = ctrl(x, dt)
        x = usv.step(x, T_cmd, t, dt, current)
        t += dt
        log["t"].append(t)
        log["x"].append(x.copy())
        log["Vg"].append(np.linalg.norm(usv.ground_velocity_ned(x)))
    return {k: np.array(v) for k, v in log.items()}, wp


cur = CurrentField(mean=(0.0, 0.3), amp=0.1)
usv_c, wp = run_usv(cur)
usv_0, _ = run_usv(no_current)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.6),
                       gridspec_kw={"width_ratios": [1.2, 1, 1]})
a = ax[0]
a.plot(wp[:, 1], wp[:, 0], ls=":", color=MUTED, lw=1.2, label="Waypoints")
a.plot(usv_0["x"][:, 1], usv_0["x"][:, 0], color=ORANGE, label="No current")
a.plot(usv_c["x"][:, 1], usv_c["x"][:, 0], color=BLUE,
       label="Current 0.3 m/s to East")
a.set_xlabel("East (m)"); a.set_ylabel("North (m)")
a.set_title("USV path (top view)", loc="left", color=INK)
a.set_aspect("equal")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)

a = ax[1]
a.plot(usv_0["t"], usv_0["Vg"], color=ORANGE, label="No current")
a.plot(usv_c["t"], usv_c["Vg"], color=BLUE, label="With current")
a.set_xlabel("Time (s)"); a.set_ylabel("Speed over ground (m/s)")
a.set_title("Speed over ground", loc="left", color=INK); a.legend(fontsize=8)

a = ax[2]
psi_c = np.degrees(np.unwrap(usv_c["x"][:, 2]))
Vg_ned = np.gradient(usv_c["x"][:, :2], usv_c["t"], axis=0)
course = np.degrees(np.unwrap(np.arctan2(Vg_ned[:, 1], Vg_ned[:, 0])))
a.plot(usv_c["t"], psi_c, color=BLUE, label="Heading (where bow points)")
a.plot(usv_c["t"], course, color=AQUA, lw=1.2,
       label="Course (where it moves)")
a.set_xlabel("Time (s)"); a.set_ylabel("Angle (deg)")
a.set_title("Heading vs course, with current", loc="left", color=INK)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig("usv_demo.png", dpi=130)
print("USV: legs done in", round(usv_c["t"][-1]), "s with current,",
      round(usv_0["t"][-1]), "s without")


# ============================ UAV ============================
def run_uav(wind, T_end=400.0, dt=0.01):
    quad = Quadrotor6DOF()
    wp = np.vstack([[0, 0, -50], lawnmower(0, 0, 400, 100, 4, z=-50)])
    ctrl = QuadWaypointController(quad, wp, v_max=8.0)
    x = quad.initial_state(pos=(0, 0, -50))
    log = {"t": [], "x": [], "eul": []}
    t = 0.0
    while t < T_end and not ctrl.done:
        T_cmd = ctrl(x, dt)
        x = quad.step(x, T_cmd, t, dt, wind)
        t += dt
        log["t"].append(t)
        log["x"].append(x.copy())
        log["eul"].append(quat_to_euler(x[6:10]))
    return {k: np.array(v) for k, v in log.items()}, wp


wind = WindField(w10=(3.0, 4.0), gust_amp=1.0)
uav_w, wpq = run_uav(wind)
uav_0, _ = run_uav(no_wind)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.6),
                       gridspec_kw={"width_ratios": [1.2, 1, 1]})
a = ax[0]
a.plot(wpq[:, 1], wpq[:, 0], ls=":", color=MUTED, lw=1.2, label="Waypoints")
a.plot(uav_0["x"][:, 1], uav_0["x"][:, 0], color=ORANGE, label="No wind")
a.plot(uav_w["x"][:, 1], uav_w["x"][:, 0], color=BLUE,
       label="Wind about 6 m/s from SW")
a.set_xlabel("East (m)"); a.set_ylabel("North (m)")
a.set_title("UAV path (top view, 50 m height)", loc="left", color=INK)
a.set_aspect("equal")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)

a = ax[1]
eul = np.degrees(uav_w["eul"])
a.plot(uav_w["t"], eul[:, 0], color=BLUE, label="Roll")
a.plot(uav_w["t"], eul[:, 1], color=ORANGE, label="Pitch")
a.set_xlabel("Time (s)"); a.set_ylabel("Angle (deg)")
a.set_title("Attitude in wind", loc="left", color=INK); a.legend(fontsize=8)

a = ax[2]
T = uav_w["x"][:, 13:17]
for i, c in enumerate([BLUE, ORANGE, AQUA, YELLOW]):
    a.plot(uav_w["t"], T[:, i], color=c, lw=1.2, label=f"Motor {i}")
a.axhline(Quadrotor6DOF().p.T_max, color=MUTED, ls="--", lw=1)
a.text(uav_w["t"][-1], Quadrotor6DOF().p.T_max, " max", va="center",
       color=MUTED, fontsize=8)
a.set_xlabel("Time (s)"); a.set_ylabel("Thrust (N)")
a.set_title("Motor thrusts in wind", loc="left", color=INK)
a.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig("uav_demo.png", dpi=130)
alt_err = np.max(np.abs(uav_w["x"][:, 2] + 50))
print("UAV: done in", round(uav_w["t"][-1]), "s with wind,",
      round(uav_0["t"][-1]), "s without; max altitude error",
      round(alt_err, 2), "m")
