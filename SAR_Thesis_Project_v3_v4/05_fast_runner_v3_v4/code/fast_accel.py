#!/usr/bin/env python3
"""fast_accel.py -- Lossless Runtime Accelerator for kalman_lab Closed-Loop Benchmarks.

Applies strictly lossless, equation-preserving runtime optimizations WITHOUT
modifying any file in `01_original_and_previous_work/`:

  1. Active-Filter-Only Gating (Option 1):
     In batch closed-loop Monte Carlo runs, each run steers by ONE filter
     (`normal` -> kf, `model` -> kfm, `purple` -> kfc, `coop` -> kfo, or
     `oracle` -> truth / no filter). The original `ModelWorld.advance` updates
     all 4 filters simultaneously for the live GUI Studio. Gating updates to
     ONLY the active filter eliminates ~75% of redundant filter math while
     preserving sensor RNG sampling order and active-filter math bit-for-bit.

  2. Disable Unused GUI History / Trail Logging:
     Skips `_log`, `_log_quad`, `_log_model`, `_log_dyn`, and GUI trail list
     appends during headless batch benchmarks (never read by the SAR loop).

  3. Optional Numba JIT Kernels (Option 3):
     When `numba` is installed (e.g. GitHub Actions, Kaggle, Colab), compiles
     the hot 100 Hz quaternion/rotation and RK4 inner physics kernels with
     `@njit(cache=True)` using the exact same IEEE-754 float64 equations.
     Gracefully falls back to original NumPy functions if `numba` is absent.

All physical laws, constants, noise draws, and filter equations remain 100%
unchanged. Verified by `verify_equivalence_and_speed.py`.
"""
from __future__ import annotations

import math
import time
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


if HAS_NUMBA:
    @njit(cache=True)
    def _quat_mult_njit(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        pw, px, py, pz = p[0], p[1], p[2], p[3]
        qw, qx, qy, qz = q[0], q[1], q[2], q[3]
        out = np.empty(4, dtype=np.float64)
        out[0] = pw * qw - px * qx - py * qy - pz * qz
        out[1] = pw * qx + px * qw + py * qz - pz * qy
        out[2] = pw * qy - px * qz + py * qw + pz * qx
        out[3] = pw * qz + px * qy - py * qx + pz * qw
        return out

    @njit(cache=True)
    def _quat_to_rot_njit(q: np.ndarray) -> np.ndarray:
        w, x, y, z = q[0], q[1], q[2], q[3]
        R = np.empty((3, 3), dtype=np.float64)
        R[0, 0] = 1.0 - 2.0 * (y * y + z * z)
        R[0, 1] = 2.0 * (x * y - w * z)
        R[0, 2] = 2.0 * (x * z + w * y)
        R[1, 0] = 2.0 * (x * y + w * z)
        R[1, 1] = 1.0 - 2.0 * (x * x + z * z)
        R[1, 2] = 2.0 * (y * z - w * x)
        R[2, 0] = 2.0 * (x * z - w * y)
        R[2, 1] = 2.0 * (y * z + w * x)
        R[2, 2] = 1.0 - 2.0 * (x * x + y * y)
        return R

    @njit(cache=True)
    def _rot2d_njit(psi: float) -> np.ndarray:
        c = math.cos(psi)
        s = math.sin(psi)
        R = np.empty((2, 2), dtype=np.float64)
        R[0, 0] = c; R[0, 1] = -s
        R[1, 0] = s; R[1, 1] = c
        return R

    @njit(cache=True)
    def _gusty_wind_njit(pos: np.ndarray, t: float, w10: np.ndarray, t0: float, dt_w: float, g_arr: np.ndarray) -> np.ndarray:
        h = -pos[2]
        if h < 0.5:
            h = 0.5
        scale = (h / 10.0) ** (1.0 / 7.0)
        xw = (t - t0) / dt_w
        nmax = g_arr.shape[0] - 2
        fl = math.floor(xw)
        if fl < 0.0:
            fl = 0.0
        elif fl > nmax:
            fl = float(nmax)
        i = int(fl)
        f = xw - i
        out = np.empty(3, dtype=np.float64)
        out[0] = w10[0] * scale + (1.0 - f) * g_arr[i, 0] + f * g_arr[i + 1, 0]
        out[1] = w10[1] * scale + (1.0 - f) * g_arr[i, 1] + f * g_arr[i + 1, 1]
        out[2] = 0.0
        return out

    @njit(cache=True)
    def _ko_specific_force_njit(
        q: np.ndarray, v_air: np.ndarray, r: np.ndarray,
        m: float, lam1: float, alpha: np.ndarray
    ) -> np.ndarray:
        R = _quat_to_rot_njit(q)
        vb0 = R[0, 0] * v_air[0] + R[1, 0] * v_air[1] + R[2, 0] * v_air[2]
        vb1 = R[0, 1] * v_air[0] + R[1, 1] * v_air[1] + R[2, 1] * v_air[2]
        f_sum = (
            alpha[0] * r[0] * r[0]
            + alpha[1] * r[1] * r[1]
            + alpha[2] * r[2] * r[2]
            + alpha[3] * r[3] * r[3]
        )
        k = lam1 * (r[0] + r[1] + r[2] + r[3]) / m
        sf = np.empty(3, dtype=np.float64)
        sf[0] = -k * vb0
        sf[1] = -k * vb1
        sf[2] = -f_sum / m
        return sf

    @njit(cache=True)
    def _ko_deriv_gusty_njit(
        x: np.ndarray, r_cmd: np.ndarray, t: float,
        m: float, g: float, Jd: np.ndarray, d_arm: float,
        alpha: np.ndarray, beta: np.ndarray, lam1: float, tau_m: float,
        w10: np.ndarray, t0_w: float, dt_w: float, g_arr: np.ndarray
    ) -> np.ndarray:
        pos = x[0:3]
        vel = x[3:6]
        q = x[6:10]
        w = x[10:13]
        r = x[13:17]
        wnd = _gusty_wind_njit(pos, t, w10, t0_w, dt_w, g_arr)
        v_air = vel - wnd
        R = _quat_to_rot_njit(q)
        sf = _ko_specific_force_njit(q, v_air, r, m, lam1, alpha)
        vdot = np.empty(3, dtype=np.float64)
        vdot[0] = R[0, 0] * sf[0] + R[0, 1] * sf[1] + R[0, 2] * sf[2]
        vdot[1] = R[1, 0] * sf[0] + R[1, 1] * sf[1] + R[1, 2] * sf[2]
        vdot[2] = g + R[2, 0] * sf[0] + R[2, 1] * sf[1] + R[2, 2] * sf[2]

        wq = np.empty(4, dtype=np.float64)
        wq[0] = 0.0; wq[1] = w[0]; wq[2] = w[1]; wq[3] = w[2]
        qdot = 0.5 * _quat_mult_njit(q, wq)

        f0 = alpha[0] * r[0] * r[0]
        f1 = alpha[1] * r[1] * r[1]
        f2 = alpha[2] * r[2] * r[2]
        f3 = alpha[3] * r[3] * r[3]
        t0r = beta[0] * r[0] * r[0]
        t1r = beta[1] * r[1] * r[1]
        t2r = beta[2] * r[2] * r[2]
        t3r = beta[3] * r[3] * r[3]
        Ixx, Iyy, Izz = Jd[0], Jd[1], Jd[2]
        wdot = np.empty(3, dtype=np.float64)
        wdot[0] = (Iyy - Izz) / Ixx * w[1] * w[2] + (d_arm * (f1 + f2) - d_arm * (f0 + f3)) / Ixx
        wdot[1] = (Izz - Ixx) / Iyy * w[0] * w[2] + (d_arm * (f2 + f3) - d_arm * (f0 + f1)) / Iyy
        wdot[2] = (Ixx - Iyy) / Izz * w[0] * w[1] + (-t0r + t1r - t2r + t3r) / Izz

        out = np.empty(17, dtype=np.float64)
        out[0:3] = vel
        out[3:6] = vdot
        out[6:10] = qdot
        out[10:13] = wdot
        for i in range(4):
            out[13 + i] = (r_cmd[i] - r[i]) / tau_m
        return out

    @njit(cache=True)
    def _ko_step_gusty_njit(
        x: np.ndarray, f_cmd: np.ndarray, t: float, dt: float,
        f_max: np.ndarray, m: float, g: float, Jd: np.ndarray, d_arm: float,
        alpha: np.ndarray, beta: np.ndarray, lam1: float, tau_m: float,
        w10: np.ndarray, t0_w: float, dt_w: float, g_arr: np.ndarray
    ) -> np.ndarray:
        r_cmd = np.empty(4, dtype=np.float64)
        for i in range(4):
            fi = f_cmd[i]
            if fi < 0.0:
                fi = 0.0
            elif fi > f_max[i]:
                fi = f_max[i]
            r_cmd[i] = math.sqrt(fi / alpha[i])
        k1 = _ko_deriv_gusty_njit(x, r_cmd, t, m, g, Jd, d_arm, alpha, beta, lam1, tau_m, w10, t0_w, dt_w, g_arr)
        k2 = _ko_deriv_gusty_njit(x + 0.5 * dt * k1, r_cmd, t + 0.5 * dt, m, g, Jd, d_arm, alpha, beta, lam1, tau_m, w10, t0_w, dt_w, g_arr)
        k3 = _ko_deriv_gusty_njit(x + 0.5 * dt * k2, r_cmd, t + 0.5 * dt, m, g, Jd, d_arm, alpha, beta, lam1, tau_m, w10, t0_w, dt_w, g_arr)
        k4 = _ko_deriv_gusty_njit(x + dt * k3, r_cmd, t + dt, m, g, Jd, d_arm, alpha, beta, lam1, tau_m, w10, t0_w, dt_w, g_arr)
        xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        qn = math.sqrt(xn[6] * xn[6] + xn[7] * xn[7] + xn[8] * xn[8] + xn[9] * xn[9])
        xn[6:10] /= qn
        return xn

    @njit(cache=True)
    def _sarv6_current_ned_njit(
        x_N: float, y_E: float, t: float,
        x0: float, y0: float, t0_abs: float,
        Lx: float, Ly: float, GX: float, GY: float,
        TIME_SCALE: float, S: float, biasX: float, biasY: float
    ) -> np.ndarray:
        X = x0 + y_E
        if X < 0.0:
            X = 0.0
        elif X > Lx:
            X = Lx
        Y = y0 + x_N
        if Y < 0.0:
            Y = 0.0
        elif Y > Ly:
            Y = Ly
        ta = t0_abs + t
        twopi = 2.0 * math.pi
        vx = (0.20 * S + 0.045 * S * math.sin(twopi * Y / Ly)
              + 0.025 * S * math.sin(twopi * ta / (600.0 * TIME_SCALE)))
        br = math.exp(-(((X - 520.0 * GX) / (330.0 * GX)) ** 2))
        vy = (0.14 * S * math.tanh((Y - 500.0 * GY) / (100.0 * GY)) * br
              + 0.045 * S * math.sin(twopi * X / Lx + twopi * ta / (900.0 * TIME_SCALE))
              + 0.020 * S * math.sin(twopi * Y / (500.0 * GY)))
        dvx = biasX + 0.008 * S * math.sin(twopi * Y / Ly + twopi * ta / (700.0 * TIME_SCALE))
        dvy = biasY + 0.010 * S * math.cos(twopi * X / Lx - twopi * ta / (800.0 * TIME_SCALE))
        out = np.empty(2, dtype=np.float64)
        out[0] = vy + dvy
        out[1] = vx + dvx
        return out

    @njit(cache=True)
    def _usv_deriv_sarv6_njit(
        x: np.ndarray, T_cmd: np.ndarray, t: float,
        m: float, xg: float, Xudot: float, Yvdot: float,
        Xu: float, Xuu: float, Yv: float, Yvv: float, Nr: float, Nrr: float,
        l_thr: float, T_max_rev: float, T_max_fwd: float, tau_thr: float, munk: bool,
        M_A: np.ndarray, M_inv: np.ndarray,
        x0: float, y0: float, t0_abs: float, Lx: float, Ly: float, GX: float, GY: float,
        TIME_SCALE: float, S: float, biasX: float, biasY: float
    ) -> np.ndarray:
        N, E, psi = x[0], x[1], x[2]
        u, v, r = x[3], x[4], x[5]
        T0, T1 = x[6], x[7]
        c = math.cos(psi)
        s = math.sin(psi)
        Vc = _sarv6_current_ned_njit(N, E, t, x0, y0, t0_abs, Lx, Ly, GX, GY, TIME_SCALE, S, biasX, biasY)
        uc = c * Vc[0] + s * Vc[1]
        vc = -s * Vc[0] + c * Vc[1]
        ur = u - uc
        vr = v - vc
        tau0 = T0 + T1
        tau1 = 0.0
        tau2 = l_thr * (T0 - T1)
        crb0 = -m * (xg * r + v) * r
        crb1 = m * u * r
        crb2 = m * (xg * r + v) * u - m * u * v
        ca0 = Yvdot * vr * r
        ca1 = -Xudot * ur * r
        ca2 = (-Yvdot * vr * ur + Xudot * ur * vr) if munk else 0.0
        d0 = -(Xu + Xuu * abs(ur)) * ur
        d1 = -(Yv + Yvv * abs(vr)) * vr
        d2 = -(Nr + Nrr * abs(r)) * r
        ma0 = M_A[0, 0] * (r * vc)
        ma1 = M_A[1, 1] * (-r * uc)
        rhs0 = tau0 - crb0 - ca0 - d0 + ma0
        rhs1 = tau1 - crb1 - ca1 - d1 + ma1
        rhs2 = tau2 - crb2 - ca2 - d2
        out = np.empty(8, dtype=np.float64)
        out[0] = c * u - s * v
        out[1] = s * u + c * v
        out[2] = r
        out[3] = M_inv[0, 0] * rhs0 + M_inv[0, 1] * rhs1 + M_inv[0, 2] * rhs2
        out[4] = M_inv[1, 0] * rhs0 + M_inv[1, 1] * rhs1 + M_inv[1, 2] * rhs2
        out[5] = M_inv[2, 0] * rhs0 + M_inv[2, 1] * rhs1 + M_inv[2, 2] * rhs2
        tc0 = T_cmd[0]
        if tc0 < -T_max_rev:
            tc0 = -T_max_rev
        elif tc0 > T_max_fwd:
            tc0 = T_max_fwd
        tc1 = T_cmd[1]
        if tc1 < -T_max_rev:
            tc1 = -T_max_rev
        elif tc1 > T_max_fwd:
            tc1 = T_max_fwd
        out[6] = (tc0 - T0) / tau_thr
        out[7] = (tc1 - T1) / tau_thr
        return out

    @njit(cache=True)
    def _usv_step_sarv6_njit(
        x: np.ndarray, T_cmd: np.ndarray, t: float, dt: float,
        m: float, xg: float, Xudot: float, Yvdot: float,
        Xu: float, Xuu: float, Yv: float, Yvv: float, Nr: float, Nrr: float,
        l_thr: float, T_max_rev: float, T_max_fwd: float, tau_thr: float, munk: bool,
        M_A: np.ndarray, M_inv: np.ndarray,
        x0: float, y0: float, t0_abs: float, Lx: float, Ly: float, GX: float, GY: float,
        TIME_SCALE: float, S: float, biasX: float, biasY: float
    ) -> np.ndarray:
        k1 = _usv_deriv_sarv6_njit(x, T_cmd, t, m, xg, Xudot, Yvdot, Xu, Xuu, Yv, Yvv, Nr, Nrr, l_thr, T_max_rev, T_max_fwd, tau_thr, munk, M_A, M_inv, x0, y0, t0_abs, Lx, Ly, GX, GY, TIME_SCALE, S, biasX, biasY)
        k2 = _usv_deriv_sarv6_njit(x + 0.5 * dt * k1, T_cmd, t + 0.5 * dt, m, xg, Xudot, Yvdot, Xu, Xuu, Yv, Yvv, Nr, Nrr, l_thr, T_max_rev, T_max_fwd, tau_thr, munk, M_A, M_inv, x0, y0, t0_abs, Lx, Ly, GX, GY, TIME_SCALE, S, biasX, biasY)
        k3 = _usv_deriv_sarv6_njit(x + 0.5 * dt * k2, T_cmd, t + 0.5 * dt, m, xg, Xudot, Yvdot, Xu, Xuu, Yv, Yvv, Nr, Nrr, l_thr, T_max_rev, T_max_fwd, tau_thr, munk, M_A, M_inv, x0, y0, t0_abs, Lx, Ly, GX, GY, TIME_SCALE, S, biasX, biasY)
        k4 = _usv_deriv_sarv6_njit(x + dt * k3, T_cmd, t + dt, m, xg, Xudot, Yvdot, Xu, Xuu, Yv, Yvv, Nr, Nrr, l_thr, T_max_rev, T_max_fwd, tau_thr, munk, M_A, M_inv, x0, y0, t0_abs, Lx, Ly, GX, GY, TIME_SCALE, S, biasX, biasY)
        xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xn[2] = (xn[2] + math.pi) % (2.0 * math.pi) - math.pi
        return xn


def enable_numba_kernels() -> bool:
    """Attach optional Numba JIT kernels to kalman_lab helper modules if available."""
    if not HAS_NUMBA:
        return False
    import importlib

    # Warm up JIT compilation once
    _quat_to_rot_njit(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    _rot2d_njit(0.0)

    quat_mods = (
        "quadrotor_6dof", "ko_quad", "model_world", "nav_filter",
        "model_nav", "m2_filters", "studio_model_filters", "controllers",
    )
    rot2d_mods = (
        "usv_3dof", "model_world", "nav_filter", "model_nav",
        "m2_filters", "sensors", "studio_engine",
    )
    for mname in quat_mods:
        try:
            mod = importlib.import_module(mname)
            if hasattr(mod, "quat_to_rot"):
                mod.quat_to_rot = _quat_to_rot_njit
        except ImportError:
            pass
    for mname in rot2d_mods:
        try:
            mod = importlib.import_module(mname)
            if hasattr(mod, "rot2d"):
                mod.rot2d = _rot2d_njit
        except ImportError:
            pass

    # Install equation-preserving 100 Hz RK4 physics & headless sensor ring kernels in memory
    try:
        import ko_quad
        import m2_world
        import ocean_currents
        import sensors
        import usv_3dof

        if not getattr(ko_quad.KoQuad, "_fast_rk4_patched", False):
            orig_ko_step = ko_quad.KoQuad.step
            orig_ko_sf = ko_quad.KoQuad.specific_force_body

            def _fast_ko_step(self, x, f_cmd, t, dt, wind_fn):
                if type(wind_fn) is m2_world.GustyWind:
                    p, eq = self.p, self.eq
                    return _ko_step_gusty_njit(
                        x, np.asarray(f_cmd, dtype=np.float64), float(t), float(dt),
                        self.f_max, eq.m, eq.g, eq.Jd, eq.d,
                        eq.alpha, eq.beta, eq.lam1, p.tau_m,
                        wind_fn.w10, float(wind_fn.t0), float(wind_fn.dt), wind_fn.g,
                    )
                return orig_ko_step(self, x, f_cmd, t, dt, wind_fn)

            def _fast_ko_sf(self, x, t, wind_fn):
                if type(wind_fn) is m2_world.GustyWind:
                    eq = self.eq
                    wnd = _gusty_wind_njit(x[0:3], float(t), wind_fn.w10, float(wind_fn.t0), float(wind_fn.dt), wind_fn.g)
                    return _ko_specific_force_njit(x[6:10], x[3:6] - wnd, x[13:17], eq.m, eq.lam1, eq.alpha)
                return orig_ko_sf(self, x, t, wind_fn)

            ko_quad.KoQuad.step = _fast_ko_step
            ko_quad.KoQuad.specific_force_body = _fast_ko_sf
            ko_quad.KoQuad._fast_rk4_patched = True

        if not getattr(usv_3dof.USV3DOF, "_fast_rk4_patched", False):
            orig_usv_step = usv_3dof.USV3DOF.step
            orig_usv_deriv = usv_3dof.USV3DOF.deriv

            def _fast_usv_step(self, x, T_cmd, t, dt, current_fn):
                if type(current_fn) is ocean_currents.SARUnifiedCurrentField:
                    p, sar_mod = self.p, current_fn.sar
                    return _usv_step_sarv6_njit(
                        x, np.asarray(T_cmd, dtype=np.float64), float(t), float(dt),
                        p.m, p.xg, p.Xudot, p.Yvdot, p.Xu, p.Xuu, p.Yv, p.Yvv, p.Nr, p.Nrr,
                        p.l_thr, p.T_max_rev, p.T_max_fwd, p.tau_thr, bool(p.munk_moment),
                        self.M_A, self.M_inv,
                        current_fn.x0, current_fn.y0, current_fn.t0_abs,
                        float(sar_mod.Lx), float(sar_mod.Ly), float(sar_mod.GX), float(sar_mod.GY),
                        float(sar_mod.TIME_SCALE), float(sar_mod.SPEED_SCALE),
                        float(getattr(current_fn, "bias_x", sar_mod.truthBiasX)),
                        float(getattr(current_fn, "bias_y", sar_mod.truthBiasY)),
                    )
                return orig_usv_step(self, x, T_cmd, t, dt, current_fn)

            def _fast_usv_deriv(self, x, T_cmd, t, current_fn):
                if type(current_fn) is ocean_currents.SARUnifiedCurrentField:
                    p, sar_mod = self.p, current_fn.sar
                    return _usv_deriv_sarv6_njit(
                        x, np.asarray(T_cmd, dtype=np.float64), float(t),
                        p.m, p.xg, p.Xudot, p.Yvdot, p.Xu, p.Xuu, p.Yv, p.Yvv, p.Nr, p.Nrr,
                        p.l_thr, p.T_max_rev, p.T_max_fwd, p.tau_thr, bool(p.munk_moment),
                        self.M_A, self.M_inv,
                        current_fn.x0, current_fn.y0, current_fn.t0_abs,
                        float(sar_mod.Lx), float(sar_mod.Ly), float(sar_mod.GX), float(sar_mod.GY),
                        float(sar_mod.TIME_SCALE), float(sar_mod.SPEED_SCALE),
                        float(getattr(current_fn, "bias_x", sar_mod.truthBiasX)),
                        float(getattr(current_fn, "bias_y", sar_mod.truthBiasY)),
                    )
                return orig_usv_deriv(self, x, T_cmd, t, current_fn)

            usv_3dof.USV3DOF.step = _fast_usv_step
            usv_3dof.USV3DOF.deriv = _fast_usv_deriv
            usv_3dof.USV3DOF._fast_rk4_patched = True

        if not getattr(sensors.Sensor, "_fast_ring_patched", False):
            orig_sample = sensors.Sensor.sample

            def _fast_sample(self, t, truth):
                if not getattr(self, "_no_ring", False):
                    return orig_sample(self, t, truth)
                if t < self.next_t - 1e-9:
                    return None
                dt_s = 1.0 / self.rate
                self.next_t += dt_s
                if self.next_t <= t:
                    self.next_t = t + dt_s
                truth_arr = np.atleast_1d(np.asarray(truth, float))
                self.bias.step(dt_s, self.rng, self.axis_scale)
                noise = self.sigma_sample() * self.rng.standard_normal(self.n)
                if self.ideal:
                    meas = truth_arr.copy()
                else:
                    b = self.bias.value(self.axis_scale)
                    meas = (1.0 + self.sf) * truth_arr + b + noise
                if self.wrap:
                    meas = (meas + np.pi) % (2.0 * np.pi) - np.pi
                if not self.enabled:
                    return None
                self.last = meas
                return meas

            sensors.Sensor.sample = _fast_sample
            sensors.Sensor._fast_ring_patched = True
    except ImportError:
        pass
    return True


def install_fast_engine_patches(use_numba: bool = True) -> bool:
    """Monkey-patch ModelWorld.advance and Engine.move/advance in memory only.

    Original files in `01_original_and_previous_work/` are NEVER modified.
    Behavior is controlled per-instance via:
      - `W._fast_active_filter`: one of `"all"`, `"none"`, `"normal"`, `"model"`, `"purple"`, `"coop"`
      - `W._fast_no_log`: bool (default False; set True during headless batch runs)
      - `E._fast_no_log`: bool (default False; set True during headless batch runs)

    Returns True if Numba kernels were activated, False otherwise.
    """
    import model_world as mw
    import studio_engine as se

    numba_active = enable_numba_kernels() if use_numba else False

    if getattr(mw.ModelWorld, "_fast_patched", False):
        return numba_active

    orig_mw_advance = mw.ModelWorld.advance
    orig_se_advance = se.Engine.advance
    orig_se_move = se.Engine.move

    def _fast_mw_advance(self, sim_dt):
        af = getattr(self, "_fast_active_filter", "all")
        no_log = getattr(self, "_fast_no_log", False)
        if af == "all" and not no_log:
            return orig_mw_advance(self, sim_dt)

        target = self.t + sim_dt
        dt = self.DT
        kf, km = self.kf, self.kfm
        boat = self.vehicle == "usv"
        run_normal = af in ("all", "normal")
        run_model = af in ("all", "model")
        run_purple = af in ("all", "purple")
        run_coop = af in ("all", "coop")

        while self.t < target - 1e-9:
            c = self.pilot
            ready = True if af == "none" else self.steering_kf().ready
            if boat:
                if self.pilot_mode == "estimate" and not ready:
                    T = np.zeros(2)
                else:
                    xv = self.pilot_view()
                    T = c(xv, dt)
                    if c.done:
                        c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                        T = c(xv, dt)
                self.T = T
                self.x = self.usv.step(self.x, T, self.t, dt, self.current)
            else:
                if c.done:
                    c.wp, c.k, c.done = c.wp[::-1].copy(), 1, False
                c.cmd_tau = 0.5 if self.drone == "ko" else 0.0  # Same physical LPF for truth & estimate
                c.nav_degrade = self.nav_degrade()
                T = c(self.pilot_view(), dt)
                self.T = T
                self.x = self.quad.step(self.x, T, self.t, dt, self.current)
            self.t += dt
            if self.outage_end is not None and self.t >= self.outage_end - 1e-9:
                self.set_gnss(True)

            # Keep sensor sampling identical to preserve RNG state bit-for-bit
            if boat:
                tru = mw.usv_truth(self.usv, self.x, self.T, self.t, self.current)
                n_true = mw.boat_rpm_from_thrust(self.x[6:8])
            else:
                tru = mw.quad_truth(self.quad, self.x, self.t, self.current)
                n_true = self.x[13:17].copy() if self.drone == "ko" else mw.quad_rpm_from_thrust(self.x[13:17])
            m = {k: s.sample(self.t, tru[k]) for k, s in self.suite.items()}
            n_meas = self.rpm.sample(self.t, n_true)

            if af == "none":
                continue

            # Warm-up always initializes kf.ready == True before gating starts;
            # keep initialization branch identical if called before warm-up completes.
            if not kf.ready:
                if boat:
                    if m["gnss_pos"] is not None and m["mag"] is not None:
                        kf.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                        km.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                        if self.third:
                            self.kfc.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                        if self.kfo is not None:
                            self.kfo.initialize(self.t, m["gnss_pos"][:2], m["mag"][0])
                else:
                    if all(m[k] is not None for k in ("gnss_pos", "accel", "mag", "baro")):
                        kf.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                        km.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                        if self.third:
                            self.kfc.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                        if self.kfo is not None:
                            self.kfo.initialize(self.t, m["gnss_pos"], m["accel"], m["mag"][0], m["baro"][0])
                if n_meas is not None and self.second == "model":
                    km.set_rpm(n_meas)
                    if self.third:
                        self.kfc.set_rpm(n_meas)
                    if self.kfo is not None:
                        self.kfo.set_rpm(n_meas)
                continue

            if n_meas is not None and self.second == "model":
                if run_model:
                    km.set_rpm(n_meas)
                if run_purple and self.third:
                    self.kfc.set_rpm(n_meas)
                if run_coop and self.kfo is not None:
                    self.kfo.set_rpm(n_meas)
            if m["gyro"] is not None:
                self._g = m["gyro"][2] if boat else m["gyro"]
            if m["accel"] is not None:
                self._a = m["accel"][:2] if boat else m["accel"]

            if run_normal or run_model:
                if self._g is not None and self._a is not None:
                    if run_normal:
                        kf.predict(self._g, self._a, dt)
                    if run_model:
                        km.predict(self._g, self._a, dt)
                if m["gnss_pos"] is not None and m["gnss_vel"] is not None:
                    zp = m["gnss_pos"][:2] if boat else m["gnss_pos"]
                    zv = m["gnss_vel"][:2] if boat else m["gnss_vel"]
                    if run_normal:
                        kf.update_gnss(zp, zv)
                    if run_model:
                        km.update_gnss(zp, zv)
                if m["mag"] is not None:
                    if run_normal:
                        kf.update_mag(m["mag"][0])
                    if run_model:
                        km.update_mag(m["mag"][0])
                if not boat and m["baro"] is not None:
                    if run_normal:
                        kf.update_baro(m["baro"][0])
                    if run_model:
                        km.update_baro(m["baro"][0])
                if run_model and self.second == "model" and km.aid_due(self.t) and self._g is not None:
                    km.update_model(self.t, self._g)

            if run_purple and self.third:
                self._step_third(m, dt, boat)
            if run_coop and self.kfo is not None:
                self._step_third(m, dt, boat, self.kfo)
                for key in ("gnss_pos", "gnss_vel", "mag", "baro"):
                    v = m.get(key)
                    if v is not None:
                        self.raw[key] = (self.t, np.array(v, float))

            self.n_steps += 1
            if not no_log and self.t >= self.next_log - 1e-9:
                self.next_log += self.LOG_DT
                if boat:
                    self._log()
                else:
                    self._log_quad()
                self._log_model()
                if self.third:
                    self._log_model(self.kfc, self.hc, self.trail_c)
                if self.kfo is not None:
                    self._log_model(self.kfo, self.ho, self.trail_o)

    def _fast_se_advance(self, sim_dt):
        if getattr(self, "_fast_no_log", False):
            return self.move(sim_dt)
        return orig_se_advance(self, sim_dt)

    def _fast_se_move(self, sim_dt):
        if not getattr(self, "_fast_no_log", False) or self.partner is None:
            return orig_se_move(self, sim_dt)
        W, R = self.W, self.radio
        af = getattr(W, "_fast_active_filter", "all")
        run_radio = af in ("all", "coop")
        target = W.t + sim_dt
        step = 1.0 / self.ccfg.rate
        while W.t < target - 1e-9:
            t_radio = (R._k + 1) * step
            h = min(t_radio, target) - W.t
            W.advance(h)
            self.partner.W.advance(h)
            if W.t >= t_radio - 1e-9:
                R._k += 1
                R.t = W.t
                if run_radio:
                    R._radio(step)

    mw.ModelWorld.advance = _fast_mw_advance
    mw.ModelWorld._fast_patched = True
    se.Engine.advance = _fast_se_advance
    se.Engine.move = _fast_se_move
    return numba_active


def configure_fast_engine(E, filter_key: str) -> None:
    """Activate lossless active-filter gating and headless no-log mode on E & partner."""
    af = "none" if filter_key == "oracle" else filter_key
    E._fast_no_log = True
    E.W._fast_no_log = True
    E.W._fast_active_filter = af
    for s in E.W.suite.values():
        s._no_ring = True
    if hasattr(E.W, "rpm"):
        E.W.rpm._no_ring = True
    if getattr(E, "partner", None) is not None:
        E.partner._fast_no_log = True
        E.partner.W._fast_no_log = True
        E.partner.W._fast_active_filter = af
        for s in E.partner.W.suite.values():
            s._no_ring = True
        if hasattr(E.partner.W, "rpm"):
            E.partner.W.rpm._no_ring = True
