"""
studio_coop.py -- the radio between a studio Engine and its PARTNER (cooperative filter, tabs 9 and 10).

When the COOP filter runs (left panel, Filter page), studio_engine.Engine builds a second Engine for the OTHER
vehicle (the partner: drone for the boat, boat for the drone) on its own standard path, pilot on TRUTH, with
the same panel parameters. Engine.move() moves both in the same steps and calls the radio tick of this file
exactly once per second of simulated time.

The radio tick is coop_world.CoopWorld._radio (model lab 3), unchanged: true 3-D distance + offset + noise +
rare large errors, range limit, lost packets, a packet of RAW data from each vehicle, the two coop updates
(coop_filters.py). StudioAgent gives a studio Engine the interface that _radio needs.
"""
import copy
import time

import numpy as np

from coop_world import CoopWorld, COOP

# filter names: lab-3 key -> studio key
KEYS = {"normal": "normal", "model": "model", "purple": "current", COOP: "coop"}
METHODS_COOP = ("normal", "model", "current", "coop")


class StudioAgent:
    """One agent, with the interface of coop_world.AgentWorld (what CoopWorld and the lab-3 picture use)."""

    def __init__(self, E):
        self.E = E
        self.vehicle = E.vehicle
        self.ccfg = E.ccfg

    W = property(lambda s: s.E.W)
    x = property(lambda s: s.E.W.x)
    t = property(lambda s: s.E.W.t)
    gnss_on = property(lambda s: s.E.W.gnss_on)

    @property
    def kf(self):
        W = self.W
        return {"normal": W.kf, "model": W.kfm, "purple": W.kfc, COOP: W.kfo, "current": W.kfc, "coop": W.kfo}

    def advance(self, h):
        self.W.advance(h)

    def set_gnss(self, on):
        self.W.set_gnss(on)

    def start_timed_outage(self, d):
        self.W.start_timed_outage(d)

    def true_pos(self):
        return self.E.true_ned()

    def true_flow(self):
        x = self.W.x
        return self.W.current(x[0], x[1], self.W.t) if self.vehicle == "usv" else self.W.current(x[0:3], self.W.t)

    def est(self, k):
        f = self.kf[k]
        p = np.array(f.p[:2] if self.vehicle == "quad" else f.x[0:2], float)
        return p, None, None, float(2.0 * np.sqrt(f.P[0, 0] + f.P[1, 1]))

    def antenna_true(self):
        x = self.W.x
        return np.array([x[0], x[1], -self.ccfg.h_boat_ant]) if self.vehicle == "usv" else np.array(x[0:3], float)

    def packet(self):
        """RAW data for the partner (see coop_filters.py)."""
        W = self.W
        k = W.kfo
        if k is None or not k.ready:
            return None

        def fresh(key, age):
            v = W.raw.get(key)
            return v[1] if v is not None and W.t - v[0] <= age else None

        mag = fresh("mag", 0.5)
        if mag is None:
            return None
        baro = fresh("baro", 0.5)
        return dict(t=W.t, kind=self.vehicle,
                    vm=(k.nu_m[:2].copy() if self.vehicle == "usv" else k.v_m.copy()),
                    mag=float(mag[0]), baro=None if baro is None else float(baro[0]),
                    gnss_pos=fresh("gnss_pos", 0.5) if W.gnss_on else None,
                    gnss_vel=fresh("gnss_vel", 0.5) if W.gnss_on else None)

    def arrays(self):
        """t, gnss, and for every filter (lab-3 keys and studio keys): error, 2DRMS and estimate."""
        W = self.W
        h = W.hist.arrays()
        hs = {"normal": h, "model": W.hm.arrays(), "current": W.hc.arrays(), "coop": W.ho.arrays()}
        n = min(len(v["t"]) for v in hs.values())
        out = dict(t=h["t"][:n], gnss=h["gnss"][:n], pN=h["pN"][:n], pE=h["pE"][:n])
        for lab, sk in KEYS.items():
            a = hs[sk]
            e = np.hypot(a["eN"][:n] - out["pN"], a["eE"][:n] - out["pE"])
            s2 = 2 * np.hypot(a["sN"][:n], a["sE"][:n])
            for key in {lab, sk}:
                out[f"{key}_err"], out[f"{key}_s2d"] = e, s2
                out[f"{key}_eN"], out[f"{key}_eE"] = a["eN"][:n], a["eE"][:n]
        return out

    @property
    def outages(self):
        """[{start, end, max: {filter: largest error}}] for the info line of the lab-3 picture."""
        res = []
        a = None
        for s, e in self.W.outages:
            if a is None:
                a = self.arrays()
            t = a["t"]
            m = (t >= s) & (t <= (e if e is not None else t[-1] if len(t) else s))
            res.append(dict(start=s, end=e, max={k: float(a[f"{k}_err"][m].max()) if m.any() else 0.0
                                                 for k in ("normal", "purple", COOP)}))
        return res

    def save_csv(self, path):
        a = self.arrays()
        keys = ["t", "gnss", "pN", "pE"] + [f"{k}_{q}" for k in METHODS_COOP for q in ("eN", "eE", "err", "s2d")]
        np.savetxt(path, np.column_stack([a[k] for k in keys]), delimiter=",", header=",".join(keys), comments="")


class RadioLink(CoopWorld):
    """The radio between a studio Engine and its PARTNER Engine (studio_engine.Engine.move()).
    The radio tick itself (true distance, offset, noise, rare large errors, range limit, lost packets, the two
    packets of RAW data, the two coop updates) is CoopWorld._radio, unchanged."""

    def __init__(self, E, P, ccfg, seed):
        b, d = (E, P) if E.vehicle == "usv" else (P, E)
        self.boat, self.drone = StudioAgent(b), StudioAgent(d)
        self.agents = {"usv": self.boat, "quad": self.drone}
        self.ccfg = ccfg
        self.cpu = 0.0
        self.restart(seed)

    def restart(self, seed):
        """After a new start of both worlds: new radio noise, and each coop filter again gets the PARTNER's
        model settings (its R_base, current / wind memory, b)."""
        self.boat.W.kfo.pcfg = self.drone.W.aid_used
        self.drone.W.kfo.pcfg = self.boat.W.aid_used
        self.rng = np.random.default_rng(77_000 + seed)
        self.t = 0.0
        self._k = 0
        self.rlog = {k: [] for k in ("t", "true", "meas", "used_b", "used_d")}


class EnginePair:
    """Tabs 11, 12: the boat and the drone of the CURRENT run of the studio = the Engine of the vehicle chosen on the
    left panel and its partner (studio_engine.Engine._build_partner). Read-only: the run is controlled by the left
    panel like every other tab."""

    def __init__(self, E):
        self.main, P = E, E.partner
        self.E = {E.vehicle: E, P.vehicle: P}
        self.Eb, self.Ed = self.E["usv"], self.E["quad"]
        self.radio, self.ccfg = E.radio, E.ccfg
        self.ready_t = 300.0          # the filters have learnt the radio offset and trust by about this time

    @property
    def t(self):
        return self.main.W.t

    @property
    def fail(self):
        return self.main.fail

    def err(self, who, which):
        s = self.E[who].summary(which)
        return s["err"], s["drms2"]

    def partner_copy(self, who):
        """Where the OTHER vehicle's coop filter thinks `who` is (N, E), or None."""
        k = self.E["quad" if who == "usv" else "usv"].kf("coop")
        return k.partner_pos().copy() if (k.ready and k.partner_ready) else None

    def link(self):
        m = self.radio.rlog["meas"]
        return bool(m) and np.isfinite(m[-1])
