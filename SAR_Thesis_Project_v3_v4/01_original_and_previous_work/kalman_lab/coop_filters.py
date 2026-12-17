"""
coop_filters.py -- cooperative version of the purple filter (architecture A), for model lab 3.

COOP filter of one agent = its own PURPLE filter (Hegrenaes model-aided INS + current / wind + model error b,
unchanged)  +  a small copy of the PARTNER (9 states)  +  the inter-agent radio range.

    partner states:  p_partner (N, E)   current (boat) or wind (drone) of the partner (2)
                     model error b of the partner (2, partner body frame)   range bias b_r (1)
                     slow error of the partner's GNSS (2): 1st-order Gauss-Markov, the SAME model and numbers as
                     in the partner's own filter (state augmentation for time-correlated measurement error:
                     Bar-Shalom, Li, Kirubarajan 2001, sec. 8.3; Simon 2006, sec. 7.2). The partner GNSS
                     position is then used with its white noise only.
The copy is moved from the previous radio tick to this one with the MEAN of the model velocity in the previous
and in the new packet (trapezoidal rule) when the new packet arrived, else with the previous one.

What the partner sends once per second by radio (RAW data, never its estimate -> no double counting):
    vm     its dynamic-model velocity (boat: body u, v from the propeller speeds; drone: NED air velocity
           of the virtual Ko drone)
    mag    its raw magnetometer heading      baro  its raw barometer altitude (drone)
    gnss   its raw GNSS position / velocity, only while its GNSS works

Partner prediction (same model as the partner's own model pseudo-measurement, Hegrenaes):
    boat partner :  p_dot = R(psi_mag) (vm + b) + c
    drone partner:  p_dot = vm + R(psi_mag) b + w
A heading bias of the partner's compass is NOT a separate state: at constant speed it acts exactly like the
sideways part of b (u * dpsi), so the two cannot be told apart and b takes it.

Range (radio round-trip time, no clock synchronisation needed):
    r = | p_own - p_partner | (3-D, heights from the own state / partner barometer / boat antenna) + b_r + noise
Trust in the range (the thesis' adaptive rule, scalar):
    with BOTH GNSS:  e = r - b_r - r_GNSS,   C <- (1 - beta) C + beta e^2,   R = sigma_r^2 + alpha C
    in an outage C is frozen. Innovation gate: |y| > gate * sqrt(S) -> the range is not used (outliers).
"""
import numpy as np

from m2_filters import HegBoatEKF, HegQuadEKF, HegBoatESKF, HegQuadESKF, M2Settings, rot2
from nav_filter import IP, IPSI, wrap_angle


class CoopSettings:
    """Radio link + cooperative filter. Every number can be changed in the lab (sliders) or here."""

    def __init__(self):
        self.rate = 1.0            # Hz, packets and ranges
        # --- radio range (WiFi round-trip time). Horn (MIT): about 3 m noise, 2.8 m offset, outdoors, short
        # distances; at km distances over water NOT verified -> sliders
        self.sigma_r = 3.0         # m, white noise of one range
        self.bias_r = 2.8          # m, constant offset (true world)
        self.outlier_p = 0.01      # share of ranges with a large error (reflection from the sea)
        self.outlier_amp = 20.0    # m, size of those errors (uniform +-)
        self.max_range = 7500.0    # m (diagonal of a 5 x 5 km area = 7.07 km)
        self.loss = 0.0            # share of lost packets (link both ways)
        self.h_boat_ant = 1.0      # m, antenna height of the boat above the sea
        self.range_schmidt = True  # consider-update (positions + b_r only) when NEITHER vehicle has GNSS
        self.schmidt_all = True    # ... and also when one or both vehicles have GNSS (version 14)
        self.link_on = True        # False: the radio link is switched off (no packets, no ranges)
        self.range_on = True       # False: the coop filter gets no range (must then equal the purple filter)
        # --- filter side
        self.adaptive = True       # adaptive trust in the range (the thesis rule)
        self.alpha = 1.0
        self.beta = 0.02
        self.gate = 3.0            # innovation gate in sigmas
        self.rb_p0 = 5.0           # m, start uncertainty of the range bias
        self.rb_q = 1e-4           # m^2/s, random walk of the range bias
        self.pos_p0 = 10.0         # m, partner position uncertainty at the first partner GNSS fix


class CoopMixin:
    """Adds the partner block to HegBoatEKF / HegQuadEKF. Must be set up after the base __init__."""

    def _coop_setup(self, partner, ccfg):
        n = self.nx
        self.n_own = n
        self.IPP, self.IPF, self.IPB, self.IRB = slice(n, n + 2), slice(n + 2, n + 4), slice(n + 4, n + 6), n + 6
        self.IPG = slice(n + 7, n + 9)               # slow error of the partner's GNSS (N, E)
        self.partner = partner                      # "usv" or "quad"
        self.pcfg = M2Settings(partner)              # the partner's model numbers (sigma_base, q_flow, b ...)
        # wind gust of a DRONE partner (2, Gauss-Markov): the same gust model as in the drone's own purple filter
        self.IPU = slice(n + 9, n + 11) if (getattr(self.pcfg, "gust_state", False)
                                                     and getattr(ccfg, "partner_gust", True)) else None
        self.nx = n + (11 if self.IPU is not None else 9)
        x = np.zeros(self.nx); x[:n] = self.x
        P = np.eye(self.nx); P[:n, :n] = self.P
        self.x, self.P = x, P
        self.ccfg = ccfg
        self.partner_ready = False
        self.hold = None                             # last packet received (zero-order hold between packets)
        self.C_r = 0.0
        self.n_C = 0
        self.own_gnss = None                         # (t, own GNSS position 3-D) for the adaptive rule
        self.stat = dict(range_used=0, range_gated=0, packets=0, lost=0)
        self.last_range = None                       # (innovation, sqrt(S), R) of the last range
        self.n_upd["range"] = 0
        self.n_upd["partner"] = 0

    def _partner_prior(self):
        n = self.n_own
        self.x[n:] = 0.0
        self.P[n:, :] = 0.0; self.P[:, n:] = 0.0
        d = [self.ccfg.pos_p0 ** 2] * 2 + [self.pcfg.flow_p0 ** 2] * 2 + [self.pcfg.merr_sigma ** 2] * 2 \
            + [self.ccfg.rb_p0 ** 2] + [self.s.gnss_slow_sigma ** 2] * 2
        if self.IPU is not None:
            d += [self._pgust_sigma() ** 2] * 2
        self.P[n:, n:] = np.diag(d)
        self.partner_ready = False
        self.hold = None

    # ------------------------------------------------------------------ partner model
    def _pgust_sigma(self):
        """Gust sigma of the drone partner = gust_frac x estimated mean wind speed of the partner."""
        return max(self.pcfg.gust_frac * float(np.linalg.norm(self.x[self.IPF])), 0.01)

    def _pwind_scale(self):
        """Strong-wind scale factor s_w = max(1.0, |w_hat_p| / wind_ref) for a quadrotor partner."""
        if self.partner != "quad":
            return 1.0
        w_ref = getattr(self.pcfg, "wind_ref", 3.0 * (50.0 / 10.0) ** (1.0 / 7.0))
        if w_ref <= 0.0:
            return 1.0
        return max(1.0, float(np.linalg.norm(self.x[self.IPF])) / w_ref)

    def _partner_vel(self, x, pkt):
        """Velocity over ground of the partner (2) and its Jacobian rows for (flow, b)."""
        Rm = rot2(pkt["mag"])
        b, f = x[self.IPB], x[self.IPF]
        if self.IPU is not None:
            f = f + x[self.IPU]                      # wind now = mean + gust
        if self.partner == "usv":
            return Rm @ (pkt["vm"] + b) + f, Rm
        return pkt["vm"] + Rm @ b + f, Rm

    def _partner_alt_d(self, pkt):
        """Down coordinate of the partner's antenna."""
        if self.partner == "usv":
            return -self.ccfg.h_boat_ant
        return -float(pkt["baro"]) if pkt.get("baro") is not None else -50.0

    def _own_pos3(self, x=None):
        raise NotImplementedError

    # ------------------------------------------------------------------ one radio tick
    def coop_step(self, pkt, z, dt):
        """pkt: packet received now (None if lost); z: measured range now (None if none)."""
        if not self.ready:
            return
        st = self.stat
        if pkt is None:
            st["lost"] += 1
        else:
            st["packets"] += 1
        if not self.partner_ready:
            if pkt is not None and pkt.get("gnss_pos") is not None:
                self.x[self.IPP] = np.asarray(pkt["gnss_pos"])[:2]
                self.partner_ready = True
                self.hold = pkt
            return
        self._propagate_partner(dt, pkt)
        if pkt is not None:
            if pkt.get("gnss_pos") is not None:
                self._partner_gnss(pkt)
            if z is not None and self.ccfg.range_on:
                self._range(z, pkt)
            self.hold = pkt

    def _propagate_partner(self, dt, new=None):
        pkt = self.hold
        if pkt is None:
            return
        c, pc = self.ccfg, self.pcfg
        v, Rm = self._partner_vel(self.x, pkt)
        if new is not None:                  # trapezoidal rule: mean of the velocity at both ends of the step
            v2, Rm2 = self._partner_vel(self.x, new)
            v, Rm = 0.5 * (v + v2), 0.5 * (Rm + Rm2)
        F = np.eye(self.nx)
        F[self.IPP, self.IPF] = dt * np.eye(2)
        F[self.IPP, self.IPB] = dt * Rm
        a = np.exp(-dt / pc.merr_T)
        F[self.IPB, self.IPB] = a * np.eye(2)
        self.x[self.IPP] = self.x[self.IPP] + dt * v
        self.x[self.IPB] = a * self.x[self.IPB]
        Q = np.zeros((self.nx, self.nx))
        # white part of the partner's model velocity (its R_base) and of its compass (1 deg)
        sw = self._pwind_scale()
        sv2 = (pc.sigma_base * sw) ** 2 + (np.linalg.norm(v) * self.s.mag_sigma) ** 2
        age = self.t - pkt["t"]
        if age > 1.5:                        # packets lost: the held velocity gets older
            sv2 *= age
        Q[self.IPP, self.IPP] = np.eye(2) * sv2 * dt * dt
        Q[self.IPF, self.IPF] = np.eye(2) * pc.q_flow * (sw ** 2) * dt
        Q[self.IPB, self.IPB] = np.eye(2) * (pc.merr_sigma * sw) ** 2 * (1 - a * a)
        if self.IPU is not None:
            au = np.exp(-dt / pc.gust_T)
            F[self.IPP, self.IPU] = dt * np.eye(2)
            F[self.IPU, self.IPU] = au * np.eye(2)
            self.x[self.IPU] = au * self.x[self.IPU]
            Q[self.IPU, self.IPU] = np.eye(2) * self._pgust_sigma() ** 2 * (1 - au * au)
        Q[self.IRB, self.IRB] = c.rb_q * dt
        ag = np.exp(-dt / self.s.gnss_slow_T)            # slow GNSS error of the partner: Gauss-Markov
        F[self.IPG, self.IPG] = ag * np.eye(2)
        self.x[self.IPG] = ag * self.x[self.IPG]
        Q[self.IPG, self.IPG] = np.eye(2) * self.s.gnss_slow_sigma ** 2 * (1 - ag * ag)
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _partner_gnss(self, pkt):
        s = self.s
        # partner GNSS position = partner position + slow GNSS error (state) + white noise
        y = np.asarray(pkt["gnss_pos"])[:2] - self.x[self.IPP] - self.x[self.IPG]
        H = np.zeros((2, self.nx)); H[:, self.IPP] = np.eye(2); H[:, self.IPG] = np.eye(2)
        self._update(y, H, np.eye(2) * s.gnss_pos_sigma ** 2, "partner")
        if pkt.get("gnss_vel") is not None:
            v, Rm = self._partner_vel(self.x, pkt)
            y = np.asarray(pkt["gnss_vel"])[:2] - v
            H = np.zeros((2, self.nx)); H[:, self.IPF] = np.eye(2); H[:, self.IPB] = Rm
            if self.IPU is not None:
                H[:, self.IPU] = np.eye(2)
            sw = self._pwind_scale()
            R = np.eye(2) * (s.gnss_vel_sigma ** 2 + (self.pcfg.sigma_base * sw) ** 2)
            self._update(y, H, R, "partner")
        self.n_upd["partner"] += 1

    def _range(self, z, pkt):
        c = self.ccfg
        if float(np.linalg.norm(self._range_model(self.x, pkt)[1])) < 1.0:
            return
        # adaptive trust: only while BOTH have GNSS (the true distance is then known from the two GNSS)
        og = self.own_gnss
        if og is not None and self.t - og[0] < 1.0 and pkt.get("gnss_pos") is not None:
            pg = np.asarray(pkt["gnss_pos"], float)
            pg3 = np.r_[pg[:2], pg[2] if (self.partner == "quad" and pg.size > 2) else self._partner_alt_d(pkt)]
            r_g = float(np.linalg.norm(og[1] - pg3))
            e = z - self.x[self.IRB] - r_g
            self.C_r = (1 - c.beta) * self.C_r + c.beta * e * e
            self.n_C += 1
        R = c.sigma_r ** 2 + (c.alpha * self.C_r if c.adaptive else 0.0)
        H, h = self._range_model(self.x, pkt)
        y = np.array([z - h])
        S = float((H @ self.P @ H.T)[0, 0]) + R
        self.last_range = (float(y[0]), np.sqrt(S), np.sqrt(R))
        if y[0] ** 2 > c.gate ** 2 * S:
            self.stat["range_gated"] += 1
            return
        # RADIAL-ONLY gain for the two positions. One range says nothing (to first order) about the position
        # ACROSS the line of sight: the estimate may slide along the circle around the other agent. The plain
        # EKF gain still moves the positions across the line of sight through old correlations, and in the
        # first test this ran away (the boat's copy of the drone slid 300 m sideways in 30 s while the filter
        # claimed 95 m). So the position parts of the gain are projected onto the line of sight; every other
        # state keeps the normal gain. The covariance uses the Joseph form, which is exact for ANY gain, so
        # the filter stays honest about what it did not use.
        K = (self.P @ H.T)[:, 0] / S
        u = self._los_unit(self.x, pkt)
        Pi = np.outer(u, u)
        own = list(self._own_idx())[:2]
        K[own] = Pi @ K[own]
        K[self.IPP] = Pi @ K[self.IPP]
        og = self.own_gnss
        both_lost = pkt.get("gnss_pos") is None and (og is None or self.t - og[0] > 1.0)
        if getattr(c, "range_schmidt", True) and (both_lost or getattr(c, "schmidt_all", True)):
            # Version 14: by default the consider-update is used in EVERY case. 30-seed result of version 13
            # (full update when the partner has GNSS): the drone's coop was worse than its purple filter in
            # 6 of 30 runs (up to 74 m) with the boat on GNSS, but in only 2 of 30 (up to 10 m) without it.
            # Schmidt-Kalman ("consider") update when NEITHER vehicle has GNSS. A range between two vehicles
            # without any absolute fix observes only RELATIVE quantities: the common position and the absolute
            # wind / current / model errors are unobservable from it. Updating them from the range let the
            # partner's (worse) model errors leak into them (measured: the drone's coop estimate drifted sideways
            # 3x faster than its purple filter). So the range then corrects ONLY the positions and the range
            # offset b_r; every other state keeps its value, but its uncertainty and correlations stay in P
            # (Joseph form, exact for any gain). Schmidt 1966; Simon 2006 (Schmidt-Kalman / consider filter);
            # observability-based design: Huang, Mourikis, Roumeliotis, Autonomous Robots 2011.
            keep = np.zeros(self.nx, bool)
            keep[list(self._own_idx())] = True
            keep[self.IPP] = True
            keep[self.IRB] = True
            K[~keep] = 0.0
        self._apply_gain(K, float(y[0]), H, R)
        self.n_upd["range"] += 1
        self.stat["range_used"] += 1

    def _los_unit(self, x, pkt):
        d = self._own_pos3(x)[:2] - x[self.IPP]
        return d / max(float(np.linalg.norm(d)), 1e-6)

    def _apply_gain(self, K, y, H, R):
        """x <- x + K y,  P <- (I - K H) P (I - K H)^T + K R K^T  (Joseph: right for any K)."""
        self.x = self.x + K * y
        IKH = np.eye(self.nx) - np.outer(K, H[0])
        self.P = IKH @ self.P @ IKH.T + R * np.outer(K, K)
        self.P = 0.5 * (self.P + self.P.T)
        self._normalise()


    def _range_model(self, x, pkt):
        """Predicted range h(x) (with the range bias) and its Jacobian H (1 x nx), at the state x."""
        po = self._own_pos3(x)
        pp = np.r_[x[self.IPP], self._partner_alt_d(pkt)]
        d = po - pp
        r = max(float(np.linalg.norm(d)), 1e-6)
        u = d / r
        H = np.zeros((1, self.nx))
        for j, i in enumerate(self._own_idx()):
            H[0, i] = u[j]
        H[0, self.IPP] = -u[:2]
        H[0, self.IRB] = 1.0
        return H, r + float(x[self.IRB])

    def _pos_ids(self):
        return list(self._own_idx()) + [self.IPP.start, self.IPP.start + 1, self.IRB]

    # read-out of the partner copy
    def partner_pos(self): return self.x[self.IPP]
    def partner_pos_cov(self): return self.P[self.IPP, self.IPP]
    def range_bias(self): return float(self.x[self.IRB]), float(np.sqrt(self.P[self.IRB, self.IRB]))
    def range_trust(self): return float(np.sqrt(self.ccfg.sigma_r ** 2 + self.ccfg.alpha * self.C_r))


class CoopBoatEKF(CoopMixin, HegBoatEKF):
    def _normalise(self):
        self.x[IPSI] = wrap_angle(self.x[IPSI])

    """Boat: own purple filter (15 states) + drone copy (9) = 24 states."""

    def __init__(self, fs, model, cfg, ccfg):
        HegBoatEKF.__init__(self, fs, model, cfg, flow=True, merr=cfg.merr_state)
        self._coop_setup("quad", ccfg)

    def initialize(self, t, p_gnss, psi_mag):
        HegBoatEKF.initialize(self, t, p_gnss, psi_mag)
        self._partner_prior()

    def update_gnss(self, pos_ne, vel_ne):
        self.own_gnss = (self.t, np.r_[np.asarray(pos_ne, float)[:2], -self.ccfg.h_boat_ant])
        HegBoatEKF.update_gnss(self, pos_ne, vel_ne)

    def _own_pos3(self, x=None):
        x = self.x if x is None else x
        return np.r_[x[IP], -self.ccfg.h_boat_ant]

    def _own_idx(self):
        return (0, 1)                                  # IP = 0:2; the boat's height is not a state


class CoopQuadEKF(CoopMixin, HegQuadEKF):
    def _normalise(self):
        q = self.q
        self.q = q + 0.5 * (1.0 - q @ q) * q          # as QuadQuatEKF._update (Ko eq. 26)
        if abs(1.0 - float(self.q @ self.q)) > 1e-2:
            self.q = self.q / np.linalg.norm(self.q)

    """Drone: own purple filter (25 states) + boat copy (9) = 34 states."""

    def __init__(self, fs, model, cfg, ccfg):
        HegQuadEKF.__init__(self, fs, model, cfg, flow=True, merr=cfg.merr_state)
        self._coop_setup("usv", ccfg)

    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        HegQuadEKF.initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro)
        self._partner_prior()

    def update_gnss(self, pos, vel):
        self.own_gnss = (self.t, np.asarray(pos, float).copy())
        HegQuadEKF.update_gnss(self, pos, vel)

    def _own_pos3(self, x=None):
        x = self.x if x is None else x
        return np.array(x[0:3], float)

    def _own_idx(self):
        return (0, 1, 2)                               # p = 0:3 (N, E, D)


class CoopBoatESKF(CoopMixin, HegBoatESKF):
    """Error-state cooperative filter for the boat (15 own error states + partner block)."""

    def _normalise(self):
        self.x[IPSI] = wrap_angle(self.x[IPSI])

    def __init__(self, fs, model, cfg, ccfg):
        HegBoatESKF.__init__(self, fs, model, cfg, flow=True, merr=cfg.merr_state)
        self._coop_setup("quad", ccfg)

    def initialize(self, t, p_gnss, psi_mag):
        HegBoatESKF.initialize(self, t, p_gnss, psi_mag)
        self._partner_prior()

    def update_gnss(self, pos_ne, vel_ne):
        self.own_gnss = (self.t, np.r_[np.asarray(pos_ne, float)[:2], -self.ccfg.h_boat_ant])
        HegBoatESKF.update_gnss(self, pos_ne, vel_ne)

    def _own_pos3(self, x=None):
        x = self.x if x is None else x
        return np.r_[x[IP], -self.ccfg.h_boat_ant]

    def _own_idx(self):
        return (0, 1)


class CoopQuadESKF(CoopMixin, HegQuadESKF):
    """Error-state cooperative filter for the drone (own ESKF error states + boat partner block)."""

    def _normalise(self):
        pass  # quaternion norm & ESKF reset handled inside _inject_and_reset

    def __init__(self, fs, model, cfg, ccfg):
        HegQuadESKF.__init__(self, fs, model, cfg, flow=True, merr=cfg.merr_state)
        self._coop_setup("usv", ccfg)

    def initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro):
        HegQuadESKF.initialize(self, t, p_gnss, f_acc, psi_mag, alt_baro)
        self._partner_prior()

    def update_gnss(self, pos, vel):
        self.own_gnss = (self.t, np.asarray(pos, float).copy())
        HegQuadESKF.update_gnss(self, pos, vel)

    def _apply_gain(self, K, y, H, R):
        """ESKF range update with arbitrary gain K (Joseph covariance + SO(3) injection & reset)."""
        dx = K * y
        IKH = np.eye(self.nx) - np.outer(K, H[0])
        P_upd = IKH @ self.P @ IKH.T + R * np.outer(K, K)
        self._inject_and_reset(dx, P_upd)

    def _own_pos3(self, x=None):
        if x is None:
            return np.array(self.p, float)
        return np.array(x[0:3], float)

    def _own_idx(self):
        return (0, 1, 2)
