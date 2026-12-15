import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
controllers.py - Unified 2R Manipulator Controller Benchmark Suite.

Implements all 8 reactive/nominal controllers from the Reactive Adaptive Control
architecture alongside the 7-state EKF Payload-Adaptive CTC and Original CTC from
team1.pptx / kin2r_core.py, evaluated on the exact CAD/RecurDyn-verified 2R
vertical-plane manipulator dynamics.

Controllers:
  1. PD+gravity           : Joint PD + nominal gravity compensation G0(q)
  2. Original-CTC         : Paper baseline (Kalman q_hat, true vel, PID 250/200/35, fixed TH0, Ts=10ms)
  3. CTC                  : Nominal pole-placed CTC (wc=20 rad/s, TH0, filtered vel)
  4. CTC-fixed-comp       : Nominal CTC + 50% oracle payload gravity compensation
  5. CTC-DO               : Nominal CTC + residual disturbance observer (omega_o=18 rad/s)
  6. Proposed-DO-adaptive : CTC + residual observer + unfiltered adaptive robust term
  7. Proposed-DO-adaptive-LPF       : + 25 ms first-order output LPF on robust correction
  8. Proposed-DO-adaptive-LPF-DZ    : + dead-zone adaptation (delta = 0.025 rad/s)
  9. Proposed-DO-adaptive-LPF-DZ-RL : + adaptive gain-rate bound (r_rho_max)
 10. Adaptive-CTC-EKF     : 7-state EKF mass + residual estimator + scheduled CTC (team1.pptx)
"""

import os
import sys

# Ensure conda environment Library\bin is discoverable when invoked directly
_env_root = os.path.dirname(sys.executable)
for _sub in ("Library\\bin", "DLLs", "Library\\mingw-w64\\bin"):
    _p = os.path.join(_env_root, _sub)
    if os.path.isdir(_p):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_p)

import numpy as np

KIN2R_APP = _os.path.join(_REPO, "app")
if KIN2R_APP not in sys.path:
    sys.path.insert(0, KIN2R_APP)

import kin2r_core as K2


def solve_2x2(M, b):
    """Fast analytic 2x2 linear solve for M x = b (avoids LAPACK overhead in RK4 loops)."""
    a, b12 = M[0, 0], M[0, 1]
    c, d = M[1, 0], M[1, 1]
    det = a * d - b12 * c
    return np.array([(d * b[0] - b12 * b[1]) / det, (-c * b[0] + a * b[1]) / det])


class PrecomputedRef:
    """Cache K2.refgen(t) on a uniform Ts grid so multi-seed sweeps run ~6x faster."""

    def __init__(self, T=15.0, Ts=0.001, ref=K2.REF):
        self.Ts = float(Ts)
        n = int(round(T / Ts)) + 2
        self.qr = np.zeros((n, 2))
        self.dqr = np.zeros((n, 2))
        self.ddqr = np.zeros((n, 2))
        for k in range(n):
            t = k * Ts
            q, dq, ddq = ref(t) if callable(ref) else K2.refgen(t, ref)
            self.qr[k] = q
            self.dqr[k] = dq
            self.ddqr[k] = ddq

    def __call__(self, t):
        k = min(int(round(t / self.Ts)), len(self.qr) - 1)
        return self.qr[k], self.dqr[k], self.ddqr[k]


def make_default_params(N=3.0, Ts=0.001, tau_motor=0.40, Jm=5.4e-6,
                        sigma_q=0.002, cpr=4096, use_gmo=True):
    """Return physical + controller parameters scaled consistently to the 2R NEMA 17 setup."""
    tau_max = float(N) * float(tau_motor)
    Jr = (float(N) ** 2) * float(Jm)
    scale = max(1.0, float(N) / 3.0)
    return dict(
        N=float(N),
        Ts=float(Ts),
        tau_motor=float(tau_motor),
        tau_max=tau_max,
        Jm=float(Jm),
        Jr=Jr,
        sigma_q=float(sigma_q),
        cpr=int(cpr),
        # Actuator torque slew limit [N m / s]
        slew_max=50.0 * scale,
        # Nominal PD-CTC gains (critically damped error dynamics: e'' + Kd e' + Kp e = 0, wn=20 rad/s)
        wc=20.0,
        Kp=np.array([400.0, 400.0]),
        Kd=np.array([40.0, 40.0]),
        # PD+gravity gains (well-tuned for 2R arm, matching recurdyn_validation/compare_controllers.py)
        Kp_pd=np.array([3.5, 1.6]),
        Kd_pd=np.array([0.18, 0.075]),
        # Causal filtered state differentiation matched to noisy AS5600 encoder
        vel_cutoff=65.0,    # rad/s (~10 Hz LPF on finite-diff velocity)
        acc_cutoff=45.0,    # rad/s LPF on velocity derivative for Eq. (8)-(9) observer
        # Residual observer (Eq. 8-9 / GMO)
        omega_o=18.0,       # rad/s
        use_gmo=bool(use_gmo),
        # Adaptive robust correction (Eq. 10-16) inertia-scaled for lightweight 2R links
        lam=6.0,            # sliding slope [1/s]
        phi=0.20,           # boundary layer [rad/s]
        gamma=np.array([1.2, 0.40]) * scale,    # gain adaptation rate [N m / rad]
        sigma=1.5,          # leakage [1/s]
        rho_min=0.0,
        rho_max=np.array([0.55, 0.22]) * scale, # per-joint adaptive ceiling [N m]
        tau_f=0.025,        # 25 ms robust output LPF time constant [s]
        delta=0.025,        # dead-zone threshold [rad/s]
        r_rho_max=np.array([1.5, 0.60]) * scale,  # gain-rate cap [N m / s]
        no_sat=False,       # True disables torque saturation & slew limit (ablation)
        ideal_do=False,     # True injects zero-lag exact disturbance (ablation)
    )


class ReactiveController2R:
    """Unified implementation of controllers 1..9 on the 2R CAD model (TH0)."""

    MODES = (
        "PD+gravity",
        "CTC",
        "CTC-fixed-comp",
        "CTC-DO",
        "Proposed-DO-adaptive",
        "Proposed-DO-adaptive-LPF",
        "Proposed-DO-adaptive-LPF-DZ",
        "Proposed-DO-adaptive-LPF-DZ-RL",
    )

    def __init__(self, mode, cfg=None):
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.c = dict(make_default_params(), **(cfg or {}))
        self.reset()

    def reset(self):
        c = self.c
        self.qm_prev = None
        self.vf = np.zeros(2)
        self.vf_prev = np.zeros(2)
        self.af = np.zeros(2)
        self.d_hat = np.zeros(2)
        self.tau_prev = np.zeros(2)
        self.rho = np.full(2, c["rho_min"], dtype=float)
        self.tau_rob_filt = np.zeros(2)
        # Generalized momentum observer state (if use_gmo=True)
        self.p_obs = np.zeros(2)
        self.gmo_init = False

    def _update_kinematics_filter(self, qm):
        c = self.c
        Ts = c["Ts"]
        if self.qm_prev is None:
            self.qm_prev = qm.copy()
            self.vf = np.zeros(2)
            self.vf_prev = np.zeros(2)
            self.af = np.zeros(2)
            return qm.copy(), self.vf.copy(), self.af.copy()

        v_raw = (qm - self.qm_prev) / Ts
        av = (c["vel_cutoff"] * Ts) / (1.0 + c["vel_cutoff"] * Ts)
        self.vf = (1.0 - av) * self.vf + av * v_raw

        a_raw = (self.vf - self.vf_prev) / Ts
        aa = (c["acc_cutoff"] * Ts) / (1.0 + c["acc_cutoff"] * Ts)
        self.af = (1.0 - aa) * self.af + aa * a_raw

        self.qm_prev = qm.copy()
        self.vf_prev = self.vf.copy()
        return qm.copy(), self.vf.copy(), self.af.copy()

    def _update_observer(self, q, qd, qdd, d_exact=None):
        c = self.c
        Ts = c["Ts"]
        M0, Cqd0, G0, F0 = K2.dynth(q, qd, K2.TH0)
        M0 = M0 + c["Jr"] * np.eye(2)

        if c.get("ideal_do", False) and d_exact is not None:
            self.d_hat = np.asarray(d_exact, dtype=float).copy()
            return M0, Cqd0, G0, F0

        if not c["use_gmo"]:
            # Eq. (8)-(9): residual observer r_k = M0 qdd + C0 qd + G0 + F0 - tau_{k-1}
            r_k = M0 @ qdd + Cqd0 + G0 + F0 - self.tau_prev
            alpha = (c["omega_o"] * Ts) / (1.0 + c["omega_o"] * Ts)
            self.d_hat = self.d_hat + alpha * (r_k - self.d_hat)
        else:
            # Acceleration-free Generalized Momentum Observer (exact continuous equivalent)
            # p = M0 qd; p_dot = tau + C0^T qd - G0 - F0 + d  =>  d_hat = K_o (p - integral(tau + C0^T qd - G0 - F0 + d_hat))
            # Using numerical M_dot via Christoffel symmetry: M0_dot qd = C0 qd + C0^T qd
            a3 = K2.TH0[2]
            s2 = np.sin(q[1])
            C0_mat = np.array([
                [-a3 * s2 * qd[1], -a3 * s2 * (qd[0] + qd[1])],
                [a3 * s2 * qd[0], 0.0]
            ])
            p_now = M0 @ qd
            if not self.gmo_init:
                self.p_obs = p_now.copy()
                self.gmo_init = True
            # Note: tau_prev + d_hat is predicted driving force; sign aligns with d = M qdd + C qd + G + F - tau
            p_dot_hat = self.tau_prev + C0_mat.T @ qd - G0 - F0 + self.d_hat
            self.p_obs = self.p_obs + Ts * p_dot_hat
            self.d_hat = c["omega_o"] * (p_now - self.p_obs)

        return M0, Cqd0, G0, F0

    def step(self, qm, qr, dqr, ddqr, mp_true=0.0, d_exact=None):
        c = self.c
        Ts = c["Ts"]
        q, qd, qdd = self._update_kinematics_filter(qm)
        M0, Cqd0, G0, F0 = self._update_observer(q, qd, qdd, d_exact=d_exact)

        # Eq. (5)-(6): e = q - q_r, edot = qdot - qdot_r
        e = q - qr
        ed = qd - dqr

        if self.mode == "PD+gravity":
            tau_raw = -c["Kp_pd"] * e - c["Kd_pd"] * ed + G0 + F0
            tau_rob = np.zeros(2)
            tau_comp = np.zeros(2)
        else:
            # Eq. (6)-(7): nominal CTC
            v = ddqr - c["Kd"] * ed - c["Kp"] * e
            tau_ctc = M0 @ v + Cqd0 + G0 + F0

            if self.mode == "CTC":
                tau_comp = np.zeros(2)
                tau_rob = np.zeros(2)
            elif self.mode == "CTC-fixed-comp":
                # 50% oracle payload gravity compensation from simulated plant
                _, _, G_true, _ = K2.dynth(q, qd, K2.theta_from_plant(mp_true))
                tau_comp = 0.5 * (G_true - G0)
                tau_rob = np.zeros(2)
            elif self.mode == "CTC-DO":
                tau_comp = -self.d_hat
                tau_rob = np.zeros(2)
            else:
                # Eq. (10)-(12): adaptive robust correction
                s = ed + c["lam"] * e
                sat_s = np.clip(s / c["phi"], -1.0, 1.0)
                tau_rob_inst = -self.rho * sat_s

                # Adaptation law (Eq. 12 / 15 / 16)
                if "DZ" in self.mode:
                    eff_s = np.maximum(np.abs(s) - c["delta"], 0.0)
                else:
                    eff_s = np.abs(s)

                rho_dot = c["gamma"] * eff_s - c["sigma"] * (self.rho - c["rho_min"])
                if "RL" in self.mode:
                    rho_dot = np.clip(rho_dot, -c["r_rho_max"], c["r_rho_max"])
                self.rho = np.clip(self.rho + rho_dot * Ts, c["rho_min"], c["rho_max"])

                # Output LPF (Eq. 13-14)
                if "LPF" in self.mode:
                    beta = Ts / (c["tau_f"] + Ts)
                    self.tau_rob_filt = self.tau_rob_filt + beta * (tau_rob_inst - self.tau_rob_filt)
                    tau_rob = self.tau_rob_filt.copy()
                else:
                    tau_rob = tau_rob_inst

                tau_comp = -self.d_hat + tau_rob

            tau_raw = tau_ctc + tau_comp

        # Eq. (17): torque saturation + actuator slew rate limit
        sat_hit = (np.abs(tau_raw) > c["tau_max"] - 1e-6)
        if c.get("no_sat", False):
            tau = tau_raw.copy()
        else:
            tau_sat = np.clip(tau_raw, -c["tau_max"], c["tau_max"])
            max_dtau = c["slew_max"] * Ts
            tau = self.tau_prev + np.clip(tau_sat - self.tau_prev, -max_dtau, max_dtau)
        self.tau_prev = tau.copy()

        return tau, dict(
            qh=q,
            vh=qd,
            dh=self.d_hat.copy(),
            rho=self.rho.copy(),
            tau_rob=tau_rob.copy(),
            tau_comp=tau_comp.copy(),
            mhat=0.0,
            sat=sat_hit.astype(float),
        )


class AdaptiveCTC_EKF_GMDO:
    """Hybrid controller: 7-state EKF parametric payload ID + GMDO residual disturbance compensation."""

    def __init__(self, ekf_cfg, omega_o=18.0):
        cfg = dict(ekf_cfg, use_dist=False)
        self.ekf = K2.EnhancedController(cfg)
        self.ekf.c["tau_max"] = ekf_cfg["tau_max_joint"]
        self.omega_o = float(omega_o)
        self.Ts = float(ekf_cfg["Ts"])
        self.Jr = float(ekf_cfg["N"]) ** 2 * float(ekf_cfg["Jm"])
        self.p_obs = np.zeros(2)
        self.d_hat = np.zeros(2)
        self.tau_prev = np.zeros(2)
        self.gmo_init = False

    def step(self, qm, qd_ref, dqd_ref, ddqd_ref):
        x = self.ekf.estimate(qm)
        qh, vh, mh = x[0:2].copy(), x[2:4].copy(), float(x[4])
        th_hat = self.ekf.theta()
        M, Cq, Gv, F = K2.dynth(qh, vh, th_hat)
        M0, _, _, _ = K2.dynth(qh, vh, K2.TH0)
        M = M + self.Jr * np.eye(2)
        M0 = M0 + self.Jr * np.eye(2)

        # Acceleration-free GMDO on the EKF-identified model (M, C, G, F)
        a3 = th_hat[2]
        s2 = np.sin(qh[1])
        C_mat = np.array([
            [-a3 * s2 * vh[1], -a3 * s2 * (vh[0] + vh[1])],
            [a3 * s2 * vh[0], 0.0],
        ])
        p_now = M @ vh
        if not self.gmo_init:
            self.p_obs = p_now.copy()
            self.gmo_init = True
        p_dot_hat = self.tau_prev + C_mat.T @ vh - Gv - F + self.d_hat
        self.p_obs = self.p_obs + self.Ts * p_dot_hat
        self.d_hat = self.omega_o * (p_now - self.p_obs)

        c = self.ekf.c
        wc = max(c["wc_min"], c["wc"] * (np.trace(M0) / np.trace(M)) ** c["sched"])
        Kp, Ki, Kd = 3 * wc ** 2, wc ** 3, 3 * wc
        e = qd_ref - qh
        ed = dqd_ref - vh
        v = ddqd_ref + Kp * e + Kd * ed + Ki * self.ekf.z
        tau_c = M @ v + Cq + Gv + F - self.d_hat
        tau = np.clip(tau_c, -c["tau_max"], c["tau_max"])
        sat = (np.abs(tau_c) > c["tau_max"]) & (np.sign(tau_c) == np.sign(e))
        self.ekf.z += np.where(sat, 0.0, e) * self.Ts
        self.ekf.tau_prev = tau.copy()
        return tau, dict(
            qh=qh,
            vh=vh,
            dh=self.d_hat.copy(),
            mhat=mh,
            sat=(np.abs(tau_c) > c["tau_max"] - 1e-6).astype(float),
        )


def simulate_2r_controller(
    method,
    T=15.0,
    events=((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0)),
    disturbance_fn=None,
    plant_override=None,
    cfg=None,
    ref=K2.REF,
    seed=11,
    dt=0.00025,
):
    """Run closed-loop RK4 plant simulation for any of the 10 controllers.

    Supports:
      - dynamic payload attach/release events
      - external joint torque disturbance d(t)
      - plant parameter perturbation (e.g., off-center payload lp, friction shift)
      - 12-bit/10-bit AS5600 quantization + Gaussian encoder noise
      - NEMA 17 torque saturation + slew rate limiting
    """
    rng = np.random.default_rng(seed)
    base_cfg = make_default_params()
    if cfg:
        base_cfg.update(cfg)
    Ts = base_cfg["Ts"]
    Jr = base_cfg["Jr"]

    if method == "Adaptive-CTC-EKF":
        ekf_cfg = dict(
            K2.DEFAULT_CFG,
            Ts=Ts,
            tau_max=base_cfg["tau_motor"],
            N=base_cfg["N"],
            Jm=base_cfg["Jm"],
            sigma_q=base_cfg["sigma_q"],
            cpr=base_cfg["cpr"],
        )
        ctl = K2.EnhancedController(ekf_cfg)
        ctl.c["tau_max"] = base_cfg["tau_max"]
    elif method == "Adaptive-CTC-EKF-GMDO":
        ekf_cfg = dict(
            K2.DEFAULT_CFG,
            Ts=Ts,
            tau_max=base_cfg["tau_motor"],
            tau_max_joint=base_cfg["tau_max"],
            N=base_cfg["N"],
            Jm=base_cfg["Jm"],
            sigma_q=base_cfg["sigma_q"],
            cpr=base_cfg["cpr"],
        )
        ctl = AdaptiveCTC_EKF_GMDO(ekf_cfg, omega_o=base_cfg.get("omega_o", 18.0))
    elif method == "Original-CTC":
        ctl = K2.OriginalController(Ts=0.01)
        Ts = ctl.Ts
    else:
        ctl = ReactiveController2R(method, base_cfg)

    plant_p = dict(K2.PLANT)
    payload_g = dict(K2.PAYLOAD_GEOM)
    if plant_override:
        for k, v in plant_override.items():
            if k in plant_p:
                plant_p[k] = v
            if k in payload_g:
                payload_g[k] = v

    n = int(round(T / dt))
    every = max(1, int(round(Ts / dt)))
    if ref is K2.REF or isinstance(ref, dict):
        ref_eval = PrecomputedRef(T=T, Ts=Ts, ref=ref)
    else:
        ref_eval = ref
    q = np.zeros(2)
    qd = np.zeros(2)
    tau = np.zeros(2)
    tau_prev_slew = np.zeros(2)

    log = {
        k: []
        for k in (
            "t", "q", "qd", "qref", "qdref", "tau", "mp", "mhat",
            "dh", "rho", "tau_rob", "d_ext", "x", "xref", "sat"
        )
    }

    p_m1, p_lc1, p_I1c = plant_p["m1"], plant_p["lc1"], plant_p["I1c"]
    p_ms, p_Is, p_l1 = plant_p["ms"], plant_p["Is"], plant_p["l1"]
    p_m2, p_lc2, p_I2c = plant_p["m2"], plant_p["lc2"], plant_p["I2c"]
    p_fv1, p_fv2 = plant_p["fv"]
    g_w, g_h, g_lp = payload_g["w"], payload_g["h"], payload_g["lp"]
    cI_p = (g_w * g_w + g_h * g_h) / 12.0
    mc1_c = p_m1 * p_lc1 + p_ms * p_l1
    J1_c = p_I1c + p_m1 * p_lc1 * p_lc1 + p_Is + p_ms * p_l1 * p_l1
    I2_base = p_I2c + p_m2 * p_lc2 * p_lc2
    mc2_base = p_m2 * p_lc2
    l1_sq = p_l1 * p_l1
    g_lp_sq = g_lp * g_lp
    g0_c = 9.81

    for k in range(n):
        t = k * dt
        d_ext_now = np.zeros(2) if disturbance_fn is None else np.asarray(disturbance_fn(t), float)

        if k % every == 0:
            qr, dqr, ddqr = ref_eval(t)
            qm = q + rng.normal(0.0, base_cfg["sigma_q"], 2)
            if base_cfg["cpr"] > 0:
                qstep = 2.0 * np.pi / base_cfg["cpr"]
                qm = np.round(qm / qstep) * qstep

            mp = K2.payload_mass(t, events)
            if method in ("Adaptive-CTC-EKF", "Adaptive-CTC-EKF-GMDO"):
                tau_sat, inf = ctl.step(qm, qr, dqr, ddqr)
                max_dtau = base_cfg["slew_max"] * Ts
                tau = tau_prev_slew + np.clip(tau_sat - tau_prev_slew, -max_dtau, max_dtau)
                tau_prev_slew = tau.copy()
                if method == "Adaptive-CTC-EKF":
                    ctl.tau_prev = tau.copy()
                else:
                    ctl.tau_prev = tau.copy()
                    ctl.ekf.tau_prev = tau.copy()
                inf["rho"] = np.zeros(2)
                inf["tau_rob"] = np.zeros(2)
            elif method == "Original-CTC":
                tau_raw, inf = ctl.step(qm, qr, dqr, ddqr, qd.copy())
                tau = np.clip(tau_raw, -base_cfg["tau_max"], base_cfg["tau_max"])
                inf["rho"] = np.zeros(2)
                inf["tau_rob"] = np.zeros(2)
                inf["sat"] = (np.abs(tau_raw) > base_cfg["tau_max"] - 1e-6).astype(float)
            else:
                d_exact = None
                if base_cfg.get("ideal_do", False):
                    # Exact instantaneous mismatch + external disturbance for zero-lag DO ablation
                    Ip_e = mp * cI_p
                    mt2_e = p_m2 + mp
                    mc2_e = mc2_base + mp * g_lp
                    J2_e = I2_base + Ip_e + mp * g_lp_sq
                    a1_e = J1_c + J2_e + mt2_e * l1_sq
                    a2_e = J2_e
                    a3_e = mc2_e * p_l1
                    a4_e = mc1_c + mt2_e * p_l1
                    a5_e = mc2_e
                    c2_e, s2_e, c12_e = np.cos(q[1]), np.sin(q[1]), np.cos(q[0] + q[1])
                    M_e = np.array([[a1_e + 2.0 * a3_e * c2_e + Jr, a2_e + a3_e * c2_e],
                                    [a2_e + a3_e * c2_e, a2_e + Jr]])
                    C_e = np.array([-a3_e * s2_e * (2.0 * qd[0] * qd[1] + qd[1] ** 2),
                                    a3_e * s2_e * (qd[0] ** 2)])
                    G_e = np.array([a4_e * g0_c * np.cos(q[0]) + a5_e * g0_c * c12_e,
                                    a5_e * g0_c * c12_e])
                    F_e = np.array([p_fv1 * qd[0], p_fv2 * qd[1]])
                    qdd_true_now = solve_2x2(M_e, tau + d_ext_now - C_e - G_e - F_e)
                    # Note: d_ext_now enters plant as +d_ext; observer convention d_hat = (M0 qdd + C0 qd + G0 + F0) - tau
                    # Wait: M_e qdd + C_e + G_e + F_e = tau + d_ext => tau = M_e qdd + C_e + G_e + F_e - d_ext
                    # So M0 qdd + C0 + G0 + F0 - tau = (M0 - M_e)qdd + (C0 - C_e) + (G0 - G_e) + (F0 - F_e) + d_ext?
                    # Wait: M qdd + C + G + F = tau + d_ext => M0 qdd + C0 + G0 + F0 - tau = (M0 - M) qdd + ... + d_ext.
                    # Wait! In _update_observer: r_k = M0 qdd + C0 + G0 + F0 - tau_prev, and tau_comp = -d_hat!
                    # Check sign! If d_ext > 0 assists motion, qdd is larger, M0 qdd - tau > 0, so r_k = +d_ext, and tau_comp = -d_hat cancels +d_ext!
                    # And if mp > 0, M_e > M0, G_e > G0, for same tau, qdd is smaller, M0 qdd + G0 - tau = (M0 - M_e)qdd + (G0 - G_e) < 0, so tau_comp = -d_hat > 0!
                    M0_e, C0_e, G0_e, F0_e = K2.dynth(q, qd, K2.TH0)
                    M0_e = M0_e + Jr * np.eye(2)
                    d_exact = M0_e @ qdd_true_now + C0_e + G0_e + F0_e - tau
                tau, inf = ctl.step(qm, qr, dqr, ddqr, mp_true=mp, d_exact=d_exact)

            log["t"].append(t)
            log["q"].append(q.copy())
            log["qd"].append(qd.copy())
            log["qref"].append(qr.copy())
            log["qdref"].append(dqr.copy())
            log["tau"].append(tau.copy())
            log["mp"].append(mp)
            log["mhat"].append(inf.get("mhat", 0.0))
            log["dh"].append(inf.get("dh", np.zeros(2)))
            log["rho"].append(inf.get("rho", np.zeros(2)))
            log["tau_rob"].append(inf.get("tau_rob", np.zeros(2)))
            log["d_ext"].append(d_ext_now.copy())
            log["x"].append(K2.fkin(q))
            log["xref"].append(K2.fkin(qr))
            log["sat"].append(inf.get("sat", np.zeros(2)))

        tau0, tau1 = float(tau[0]), float(tau[1])

        def rhs(tt, q0s, q1s, v0s, v1s):
            mp_tt = 0.0
            for t_on, dm, tr in events:
                if tr <= 0.0:
                    if tt >= t_on:
                        mp_tt += dm
                else:
                    s_ev = (tt - t_on) / tr
                    if s_ev > 0.0:
                        mp_tt += dm * (1.0 if s_ev >= 1.0 else s_ev)
            if mp_tt < 0.0:
                mp_tt = 0.0
            Ip_tt = mp_tt * cI_p
            mt2_tt = p_m2 + mp_tt
            mc2_tt = mc2_base + mp_tt * g_lp
            J2_tt = I2_base + Ip_tt + mp_tt * g_lp_sq
            a1 = J1_c + J2_tt + mt2_tt * l1_sq
            a2 = J2_tt
            a3 = mc2_tt * p_l1
            a4 = mc1_c + mt2_tt * p_l1
            a5 = mc2_tt
            c2 = np.cos(q1s)
            s2 = np.sin(q1s)
            c12 = np.cos(q0s + q1s)
            m11 = a1 + 2.0 * a3 * c2 + Jr
            m12 = a2 + a3 * c2
            m22 = a2 + Jr
            cq0 = -a3 * s2 * (2.0 * v0s * v1s + v1s * v1s)
            cq1 = a3 * s2 * (v0s * v0s)
            gv0 = a4 * g0_c * np.cos(q0s) + a5 * g0_c * c12
            gv1 = a5 * g0_c * c12
            if disturbance_fn is None:
                d0, d1 = 0.0, 0.0
            else:
                dd = disturbance_fn(tt)
                d0, d1 = float(dd[0]), float(dd[1])
            b0 = tau0 + d0 - cq0 - gv0 - p_fv1 * v0s
            b1 = tau1 + d1 - cq1 - gv1 - p_fv2 * v1s
            det = m11 * m22 - m12 * m12
            return v0s, v1s, (m22 * b0 - m12 * b1) / det, (-m12 * b0 + m11 * b1) / det

        q0s, q1s, v0s, v1s = float(q[0]), float(q[1]), float(qd[0]), float(qd[1])
        k1_0, k1_1, k1_2, k1_3 = rhs(t, q0s, q1s, v0s, v1s)
        h2 = 0.5 * dt
        k2_0, k2_1, k2_2, k2_3 = rhs(t + h2, q0s + h2 * k1_0, q1s + h2 * k1_1, v0s + h2 * k1_2, v1s + h2 * k1_3)
        k3_0, k3_1, k3_2, k3_3 = rhs(t + h2, q0s + h2 * k2_0, q1s + h2 * k2_1, v0s + h2 * k2_2, v1s + h2 * k2_3)
        k4_0, k4_1, k4_2, k4_3 = rhs(t + dt, q0s + dt * k3_0, q1s + dt * k3_1, v0s + dt * k3_2, v1s + dt * k3_3)
        dt6 = dt / 6.0
        q[0] = q0s + dt6 * (k1_0 + 2.0 * k2_0 + 2.0 * k3_0 + k4_0)
        q[1] = q1s + dt6 * (k1_1 + 2.0 * k2_1 + 2.0 * k3_1 + k4_1)
        qd[0] = v0s + dt6 * (k1_2 + 2.0 * k2_2 + 2.0 * k3_2 + k4_2)
        qd[1] = v1s + dt6 * (k1_3 + 2.0 * k2_3 + 2.0 * k3_3 + k4_3)

    return {k: np.array(v) for k, v in log.items()}


def compute_metrics(log, event_times=(), steady_thresh_rad=0.010):
    """Compute exact tracking, smoothness, and recovery metrics matching Eqs. (18)-(22)."""
    t = log["t"]
    dt_s = float(np.median(np.diff(t)))
    e = log["q"] - log["qref"]       # (N, 2)
    ee_mm = 1e3 * np.linalg.norm(log["x"] - log["xref"], axis=1)
    tau = log["tau"]

    # Eq. (18): RMSE = sqrt(1/(2N) sum_k sum_i e_{i,k}^2)
    rmse_rad = float(np.sqrt(np.mean(e ** 2)))
    rmse_j = np.sqrt(np.mean(e ** 2, axis=0))
    # Eq. (19): IAE = int sum_i |e_i| dt
    iae_rads = float(np.sum(np.abs(e)) * dt_s)
    # Eq. (20): ISE = int sum_i e_i^2 dt
    ise_rad2s = float(np.sum(e ** 2) * dt_s)

    # Torque metrics (Eq. 21-22)
    peak_tau = float(np.max(np.abs(tau)))
    rms_tau = float(np.sqrt(np.mean(tau ** 2)))
    dtau = np.diff(tau, axis=0)
    tv_tau = float(np.sum(np.abs(dtau)))
    rms_slew = float(np.sqrt(np.mean((dtau / dt_s) ** 2)))

    # End-effector metrics
    rms_ee_mm = float(np.sqrt(np.mean(ee_mm ** 2)))
    max_ee_mm = float(np.max(ee_mm))

    # Residual observer RMS & saturation duty cycle
    rms_dhat = float(np.sqrt(np.mean(log["dh"] ** 2)))
    sat_arr = log.get("sat", np.zeros_like(tau))
    sat_pct = float(100.0 * np.mean(np.any(sat_arr > 0.5, axis=1)))

    # Recovery times after each event (last time norm_inf(|e|) > thresh inside [t_ev, t_ev+2.5s])
    rec_times = []
    peak_after = []
    for t_ev in event_times:
        w = (t >= t_ev) & (t <= t_ev + 2.5)
        if not np.any(w):
            rec_times.append(np.nan)
            peak_after.append(np.nan)
            continue
        ew = np.max(np.abs(e[w]), axis=1)
        peak_after.append(float(np.max(ew)))
        tw = t[w]
        bad = np.where(ew > steady_thresh_rad)[0]
        if len(bad) == 0:
            rec_times.append(0.0)
        elif bad[-1] >= len(tw) - 2:
            rec_times.append(np.inf)
        else:
            rec_times.append(float(tw[bad[-1]] - t_ev))

    finite_recs = [r for r in rec_times if np.isfinite(r)]
    mean_rec = float(np.mean(finite_recs)) if (len(finite_recs) == len(rec_times) and rec_times) else np.inf

    return dict(
        rmse_rad=rmse_rad,
        rmse_mrad=1e3 * rmse_rad,
        rmse_j1_mrad=1e3 * float(rmse_j[0]),
        rmse_j2_mrad=1e3 * float(rmse_j[1]),
        iae_rads=iae_rads,
        ise_rad2s=ise_rad2s,
        rms_ee_mm=rms_ee_mm,
        max_ee_mm=max_ee_mm,
        peak_tau=peak_tau,
        rms_tau=rms_tau,
        tv_tau=tv_tau,
        rms_slew=rms_slew,
        rms_dhat=rms_dhat,
        sat_pct=sat_pct,
        rec_times=rec_times,
        mean_rec_s=mean_rec,
        peak_after_mrad=[1e3 * p for p in peak_after],
    )
