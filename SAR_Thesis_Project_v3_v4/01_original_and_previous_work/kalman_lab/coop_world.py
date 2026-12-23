"""
coop_world.py -- model lab 3: a boat and a drone search the same sea area at the same time.

Each agent is the SAME world as model lab 2 (m2_world.M2World: same dynamics, sensors, current / wind,
autopilot, normal and purple filters), only with its own lawnmower path. Per agent three filters:
    normal  : normal EKF (INS + GNSS + compass (+ barometer))
    purple  : model-aided filter with current / wind + model error b (architecture A), alone
    coop    : the same purple filter + a copy of the partner + the radio range (coop_filters.py)
(inside M2World the coop filter sits in the slot named "green"; COOP = "green" below.)

Every 1 s: both agents send a packet of RAW data; the radio measures the range (true 3-D distance + offset
+ noise + rare large errors), if the agents are within radio range and the packet is not lost.

Default area: 5 x 5 km. Boat in the west half, drone in the east half, lawnmower legs north-south.
"""
import time

import numpy as np

import m2_world as mw
from m2_world import M2World
from coop_filters import CoopBoatEKF, CoopQuadEKF, CoopSettings
from nav_filter import FilterSettings, QuadFilterSettings

COOP = "green"                 # slot of the coop filter inside M2World
NAMES = {"normal": "normal EKF", "purple": "purple (alone)", COOP: "coop (purple + partner + range)"}
DRONE_ALT = 50.0


def lawnmower_legs(e_from, e_to, n0, n1, spacing):
    """North-south legs from easting e_from toward e_to, every `spacing` metres."""
    step = spacing if e_to > e_from else -spacing
    es = np.arange(e_from, e_to + 1e-6 * step, step)
    pts = []
    for i, e in enumerate(es):
        a, b = (n0, n1) if i % 2 == 0 else (n1, n0)
        pts += [[a, float(e)], [b, float(e)]]
    return pts


def search_paths(area=5000.0, spacing_boat=200.0, spacing_drone=200.0, margin=100.0):
    """Boat: west half, starts near the middle and works west. Drone: east half, starts near the middle and
    works east. Both start at the south edge, 2 x margin apart."""
    half = area / 2
    boat = lawnmower_legs(half - margin, margin, margin, area - margin, spacing_boat)
    drone = lawnmower_legs(half + margin, area - margin, margin, area - margin, spacing_drone)
    return boat, [[n, e, -DRONE_ALT] for n, e in drone]


class AgentWorld(M2World):
    """One agent of lab 3: M2World (architecture A) with its own path and the coop filter."""

    def __init__(self, vehicle, seed, wp, ccfg, **kw):
        self.wp = [list(map(float, p)) for p in wp]
        self.ccfg = ccfg
        super().__init__(vehicle, "A", seed, **kw)

    def reset(self):
        boat = self.vehicle == "usv"
        old = (mw.USV_WP, mw.QUAD_WP)
        if boat:
            mw.USV_WP = [p[:2] for p in self.wp]
        else:
            mw.QUAD_WP = self.wp
        try:
            super().reset()
        finally:
            mw.USV_WP, mw.QUAD_WP = old
        if boat:                                      # start on the first waypoint, facing the first leg
            p0, p1 = np.array(self.wp[0][:2]), np.array(self.wp[1][:2])
            d = p1 - p0
            self.x = self.veh.initial_state(N=p0[0], E=p0[1], psi=float(np.arctan2(d[1], d[0])))
            self.kf[COOP] = CoopBoatEKF(FilterSettings(), self.model, self.cfg, self.ccfg)
        else:
            self.kf[COOP] = CoopQuadEKF(QuadFilterSettings(), self.model, self.cfg, self.ccfg)
        self.raw = {}

    def _feed(self, name, kf, m, n_meas, dt):
        if name == "normal":                          # keep the latest RAW samples for the radio packet
            for k in ("gnss_pos", "gnss_vel", "mag", "baro"):
                if m.get(k) is not None:
                    self.raw[k] = (self.t, np.array(m[k], float))
        super()._feed(name, kf, m, n_meas, dt)

    def packet(self):
        """RAW data sent to the partner (None until the coop filter runs)."""
        k = self.kf[COOP]
        if not k.ready:
            return None

        def fresh(key, age):
            v = self.raw.get(key)
            return v[1] if v is not None and self.t - v[0] <= age else None

        mag = fresh("mag", 0.5)
        if mag is None:
            return None
        baro = fresh("baro", 0.5)
        return dict(t=self.t, kind=self.vehicle,
                    vm=(k.nu_m[:2].copy() if self.vehicle == "usv" else k.v_m.copy()),
                    mag=float(mag[0]), baro=None if baro is None else float(baro[0]),
                    gnss_pos=fresh("gnss_pos", 0.5) if self.gnss_on else None,
                    gnss_vel=fresh("gnss_vel", 0.5) if self.gnss_on else None)

    def antenna_true(self):
        if self.vehicle == "usv":
            return np.array([self.x[0], self.x[1], -self.ccfg.h_boat_ant])
        return np.array(self.x[0:3], float)


class CoopWorld:
    """Boat + drone + radio. advance() moves both agents in 1 s steps and runs the radio tick."""

    def __init__(self, seed=1, flow_on=True, model_error=0.10, area=5000.0, spacing_boat=200.0,
                 spacing_drone=200.0, ccfg=None, wind_speed=3.0, current_speed=0.3, drone_speed=10.0,
                 gust="markov", flow_step=0.0, flow_step_turn=0.0):
        self.seed = seed
        self.ccfg = ccfg or CoopSettings()
        self.area = float(area)
        self.paths = search_paths(area, spacing_boat, spacing_drone)
        common = dict(flow_on=flow_on, sea="Off", model_error=model_error, flow_step=flow_step,
                      flow_step_turn=flow_step_turn)
        self.boat = AgentWorld("usv", seed, self.paths[0], self.ccfg, current_speed=current_speed, **common)
        self.drone = AgentWorld("quad", seed, self.paths[1], self.ccfg, wind_speed=wind_speed,
                                drone_speed=drone_speed, gust=gust, **common)
        self.agents = {"usv": self.boat, "quad": self.drone}
        self.rng = np.random.default_rng(77_000 + seed)
        self.t = 0.0
        self._k = 0                           # radio ticks done
        self.ready_t = 300.0                  # both filters have learned (biases, IAE, range trust)
        self.rlog = {k: [] for k in ("t", "true", "meas", "used_b", "used_d")}
        self.cpu = 0.0

    # ------------------------------------------------------------------ GNSS switches
    def set_gnss(self, who, on):
        for a in self._who(who):
            a.set_gnss(on)

    def start_timed_outage(self, who, duration):
        for a in self._who(who):
            a.start_timed_outage(duration)

    def _who(self, who):
        return {"usv": [self.boat], "quad": [self.drone], "both": [self.boat, self.drone]}[who]

    # ------------------------------------------------------------------ run
    def advance(self, sim_dt):
        """Move both agents by sim_dt seconds (any size, e.g. 0.1 s pieces for a smooth window). The radio tick
        still happens exactly every 1 / rate seconds of simulated time, so the results do not depend on the
        size of the pieces."""
        c0 = time.perf_counter()
        target = self.t + sim_dt
        step = 1.0 / self.ccfg.rate
        while self.t < target - 1e-9:
            t_radio = (self._k + 1) * step
            t_next = min(t_radio, target)
            h = t_next - self.t
            self.boat.advance(h)
            self.drone.advance(h)
            self.t = t_next
            if abs(self.t - t_radio) < 1e-9:
                self._k += 1
                self.t = t_radio
                self._radio(step)
        self.cpu += time.perf_counter() - c0

    def _radio(self, dt):
        c = self.ccfg
        d_true = float(np.linalg.norm(self.boat.antenna_true() - self.drone.antenna_true()))
        link = d_true <= c.max_range and self.rng.random() >= c.loss
        link = link and getattr(c, "link_on", True)
        z = None
        if link:
            z = d_true + c.bias_r + c.sigma_r * self.rng.standard_normal()
            if self.rng.random() < c.outlier_p:
                z += c.outlier_amp * self.rng.uniform(-1.0, 1.0)
        pb, pd = (self.boat.packet(), self.drone.packet()) if link else (None, None)
        kb, kd = self.boat.kf[COOP], self.drone.kf[COOP]
        ub, ud = kb.stat["range_used"], kd.stat["range_used"]
        kb.coop_step(pd, z, dt)
        kd.coop_step(pb, z, dt)
        L = self.rlog
        L["t"].append(self.t); L["true"].append(d_true); L["meas"].append(np.nan if z is None else z)
        L["used_b"].append(kb.stat["range_used"] > ub); L["used_d"].append(kd.stat["range_used"] > ud)

    # ------------------------------------------------------------------ read-out
    def arrays(self, who):
        return self.agents[who].arrays()

    def summary(self, who):
        """Current error and 2DRMS of the three filters of one agent."""
        a = self.agents[who]
        tp = a.true_pos()
        out = {}
        for k in ("normal", "purple", COOP):
            p, v, psi, s2 = a.est(k)
            out[k] = (float(np.hypot(*(p[:2] - tp[:2]))), s2)
        return out
