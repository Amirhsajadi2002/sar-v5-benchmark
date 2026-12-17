"""
studio_model_filters.py -- the model-aided filters of model lab 2 (architecture A), for the main studio.

Architecture A (Hegrenaes & Hallingstad 2011 + the user's adaptive rule):
    normal INS (IMU predicts)  +  a virtual vehicle driven by the measured propeller speeds
    +  "INS velocity = model velocity (+ current / wind) (+ model error b)" as a pseudo-measurement, 1 Hz
    R_model = R_base + alpha C_v,   C_v = (1 - beta) C_v + beta (V_gnss - V_model)^2   (frozen in an outage)

GREEN  = model only (assumes no current / wind)
PURPLE = model + current (boat) / wind (drone) + model-error state b (Hegrenaes eq. 15, 17, 18)

These classes only ADAPT m2_filters.HegBoatEKF / HegQuadEKF to the interface that model_world.ModelWorld
expects (the filters themselves are unchanged and are the ones tested in the lab and in the report).
The old filters of model_nav.py (BoatModelEKF, QuadModelEKF ...) are no longer used by the studio.
"""
import numpy as np

from quadrotor_6dof import quat_to_rot
from m2_filters import M2Settings, HegBoatEKF, HegQuadEKF, HegBoatESKF, HegQuadESKF
from coop_filters import CoopBoatEKF, CoopQuadEKF, CoopBoatESKF, CoopQuadESKF

CAL_MASS = 0.01          # the vehicle is weighed: mass known to 1 %
CAL_THRUST = 0.02        # drone thrust coefficient from one hover: 2 % (boat propeller: full model error)
CAL_REF = 0.07           # panel value of the model calibration uncertainty that gives model lab 2's numbers


class StudioAidSettings(M2Settings):
    """M2Settings + the two numbers the studio panel changes live.
    calib = "calibration uncertainty the filter assumes" as a fraction of the cruise speed -> sqrt(R_base)."""

    def __init__(self, vehicle="usv", cruise=None):
        super().__init__(vehicle)
        self.cruise = float(cruise if cruise is not None else (1.5 if vehicle == "usv" else 8.0))
        # 7 % on the panel = the calibrated values of model lab 2 (M2Settings: boat 0.10, drone 0.60 m/s);
        # other values scale them. (Before: 7 % of the cruise speed = boat 0.105, drone 0.70 m/s.)
        self._base0 = self.sigma_base
        self._calib = CAL_REF

    @property
    def calib(self):
        return self._calib

    @calib.setter
    def calib(self, c):
        self._calib = float(c)
        self.sigma_base = max(self._base0 * self._calib / CAL_REF, 0.01)


class _SlowStatesOn:
    """The INS inside the model filters always has the slow GNSS / compass error states (11 boat states).
    Everything else is read live from the shared filter settings of the studio."""

    def __init__(self, base):
        object.__setattr__(self, "_base", base)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_base"), k)

    def __setattr__(self, k, v):
        if k != "model_slow_errors":
            setattr(object.__getattribute__(self, "_base"), k, v)

    model_slow_errors = True


class _QuadModelAsKo:
    """Gives the studio drone model (model_nav.QuadModel) the one function HegQuadEKF needs:
    vdot(q, v_air, n) = acceleration (NED) of a drone with attitude q moving at v_air through the air."""

    def __init__(self, qm):
        self.qm = qm

    def vdot(self, q, v_air, n):
        return self.qm.derivs(quat_to_rot(q), np.asarray(v_air, float), np.zeros(3), n)[0]


def _as_ko(model):
    """Ko drone: the model already IS Ko's equations (vdot); old studio drone: wrap model_nav.QuadModel."""
    return model if hasattr(model, "vdot") else _QuadModelAsKo(model)


class _StudioMixin:
    """Interface of the old studio model filters."""

    def aid_due(self, t):
        return False                      # the model update runs inside predict() at cfg.aid_rate

    def update_model(self, *a):
        if a:                             # old call update_model(t, gyro): nothing to do
            return
        super().update_model()

    def _trust_dict(self):
        sw = self.wind_scale() if hasattr(self, "wind_scale") else 1.0
        r = np.sqrt(np.diag(self.trust.R(scale=sw)))
        li = self.last_innov.get("model") if hasattr(self, "last_innov") else None
        return dict(sb=float(np.linalg.norm(r)), sb_cal=float(self.cfg.sigma_base * sw * np.sqrt(2.0)),
                    nis=float(li[2]) if li is not None else np.nan)

    def _flow_dict(self, sl):
        if sl is None:
            return {}
        return dict(fN=self.x[sl][0], fE=self.x[sl][1], s_fN=np.sqrt(self.P[sl, sl][0, 0]),
                    s_fE=np.sqrt(self.P[sl, sl][1, 1]))


class StudioBoatEKF(_StudioMixin, HegBoatEKF):
    def __init__(self, settings, model, aid, flow=False):
        HegBoatEKF.__init__(self, _SlowStatesOn(settings), model, aid, flow=flow, merr=flow and aid.merr_state)
        self.aid = aid

    def model_state(self):
        return dict(u_m=self.nu_m[0], v_m=self.nu_m[1], r_m=self.nu_m[2], **self._trust_dict(),
                    **self._flow_dict(self.IC))


class StudioQuadEKF(_StudioMixin, HegQuadEKF):
    def __init__(self, settings, model, aid, flow=False):
        HegQuadEKF.__init__(self, settings, _as_ko(model), aid, flow=flow, merr=flow and aid.merr_state)
        self.aid = aid

    def model_state(self):
        nan3 = np.full(3, np.nan)
        return dict(vm=np.r_[self.v_m, 0.0], wm=nan3, **self._trust_dict(), **self._flow_dict(self.IW))


class StudioBoatESKF(_StudioMixin, HegBoatESKF):
    def __init__(self, settings, model, aid, flow=False):
        HegBoatESKF.__init__(self, _SlowStatesOn(settings), model, aid, flow=flow, merr=flow and aid.merr_state)
        self.aid = aid

    model_state = StudioBoatEKF.model_state


class StudioQuadESKF(_StudioMixin, HegQuadESKF):
    def __init__(self, settings, model, aid, flow=False):
        HegQuadESKF.__init__(self, settings, _as_ko(model), aid, flow=flow, merr=flow and aid.merr_state)
        self.aid = aid

    model_state = StudioQuadEKF.model_state


def green(vehicle, settings, model, aid, filter_type="ekf"):
    if filter_type == "eskf":
        cls = StudioBoatESKF if vehicle == "usv" else StudioQuadESKF
    else:
        cls = StudioBoatEKF if vehicle == "usv" else StudioQuadEKF
    return cls(settings, model, aid, flow=False)


def purple(vehicle, settings, model, aid, filter_type="ekf"):
    if filter_type == "eskf":
        cls = StudioBoatESKF if vehicle == "usv" else StudioQuadESKF
    else:
        cls = StudioBoatEKF if vehicle == "usv" else StudioQuadEKF
    return cls(settings, model, aid, flow=True)


# ---------------------------------------------------------------------------- cooperative tab (studio_coop.py)
class StudioCoopBoatEKF(_StudioMixin, CoopBoatEKF):
    """COOP filter of the boat: the purple filter above + a copy of the drone + the radio range (coop_filters.py)."""

    def __init__(self, settings, model, aid, ccfg):
        CoopBoatEKF.__init__(self, _SlowStatesOn(settings), model, aid, ccfg)
        self.aid = aid

    model_state = StudioBoatEKF.model_state


class StudioCoopQuadEKF(_StudioMixin, CoopQuadEKF):
    """COOP filter of the drone: the purple filter above + a copy of the boat + the radio range."""

    def __init__(self, settings, model, aid, ccfg):
        CoopQuadEKF.__init__(self, settings, _as_ko(model), aid, ccfg)
        self.aid = aid

    model_state = StudioQuadEKF.model_state


class StudioCoopBoatESKF(_StudioMixin, CoopBoatESKF):
    """COOP ESKF filter of the boat: purple ESKF + copy of the drone + radio range."""

    def __init__(self, settings, model, aid, ccfg):
        CoopBoatESKF.__init__(self, _SlowStatesOn(settings), model, aid, ccfg)
        self.aid = aid

    model_state = StudioBoatEKF.model_state


class StudioCoopQuadESKF(_StudioMixin, CoopQuadESKF):
    """COOP ESKF filter of the drone: purple ESKF + copy of the boat + radio range."""

    def __init__(self, settings, model, aid, ccfg):
        CoopQuadESKF.__init__(self, settings, _as_ko(model), aid, ccfg)
        self.aid = aid

    model_state = StudioQuadEKF.model_state


def coop(vehicle, settings, model, aid, ccfg, filter_type="ekf"):
    if filter_type == "eskf":
        cls = StudioCoopBoatESKF if vehicle == "usv" else StudioCoopQuadESKF
    else:
        cls = StudioCoopBoatEKF if vehicle == "usv" else StudioCoopQuadEKF
    return cls(settings, model, aid, ccfg)
