"""
kin2r_core.py - 2R planar (vertical plane) manipulator: kinematics, Euler-Lagrange dynamics,
payload model, and the payload-adaptive CTC controller (ESO-Kalman + RLS mass identification).

The numbers and equations mirror the Simulink model LS_CTC_2R_payload_enhanced.slx exactly
(the MATLAB Function blocks are a line-by-line port of this file).
"""
import numpy as np

G0 = 9.81

# ---------------------------------------------------------------- physical parameters (from the .slx / CAD)
PLANT = dict(m1=0.0638, lc1=0.0735, I1c=0.0001538, ms=0.0099, Is=5.6e-06, l1=0.15,
             m2=0.0629, lc2=0.0775, I2c=0.0001486, l2=0.15, fv=(0.002, 0.002))
# identified (least-squares) base parameters used by the original CTC block (no payload)
TH0 = np.array([0.0027086104, 0.00049777566, 0.00071687739, 0.015600143,
                0.0048791014, 0.0018942511, 0.0020336176])
# gripper / payload geometry (known), mass unknown to the controller
PAYLOAD_GEOM = dict(w=0.05, h=0.058, lp=0.15)


def theta_from_plant(mp=0.0, p=PLANT, g=PAYLOAD_GEOM):
    """Base-parameter vector th(1..7) from physical parameters + payload mass (Euler-Lagrange lumping)."""
    Ip = mp * (g['w'] ** 2 + g['h'] ** 2) / 12.0
    lp, l1 = g['lp'], p['l1']
    mc1 = p['m1'] * p['lc1'] + p['ms'] * l1
    J1 = p['I1c'] + p['m1'] * p['lc1'] ** 2 + p['Is'] + p['ms'] * l1 ** 2
    mt2 = p['m2'] + mp
    mc2 = p['m2'] * p['lc2'] + mp * lp
    J2 = p['I2c'] + p['m2'] * p['lc2'] ** 2 + Ip + mp * lp ** 2
    return np.array([J1 + J2 + mt2 * l1 ** 2, J2, mc2 * l1, mc1 + mt2 * l1, mc2, p['fv'][0], p['fv'][1]])


def payload_basis(p=PLANT, g=PAYLOAD_GEOM):
    """phi = d(theta)/d(mp): theta is affine in payload mass -> linear-in-parameters regressor."""
    cI = (g['w'] ** 2 + g['h'] ** 2) / 12.0
    lp, l1 = g['lp'], p['l1']
    return np.array([cI + lp ** 2 + l1 ** 2, cI + lp ** 2, lp * l1, l1, lp, 0.0, 0.0])


def dynth(q, qd, th, g=G0):
    """M(q), C(q,qd)qd, G(q), F(qd) of the 2R arm in base-parameter form (Euler-Lagrange)."""
    a1, a2, a3, a4, a5 = th[:5]
    c2, s2, c12 = np.cos(q[1]), np.sin(q[1]), np.cos(q[0] + q[1])
    M = np.array([[a1 + 2 * a3 * c2, a2 + a3 * c2], [a2 + a3 * c2, a2]])
    Cqd = np.array([-a3 * s2 * (2 * qd[0] * qd[1] + qd[1] ** 2), a3 * s2 * qd[0] ** 2])
    Gv = np.array([a4 * g * np.cos(q[0]) + a5 * g * c12, a5 * g * c12])
    F = np.array([th[5] * qd[0], th[6] * qd[1]])
    return M, Cqd, Gv, F


# ---------------------------------------------------------------- kinematics
def fkin(q, l1=PLANT['l1'], l2=PLANT['l2']):
    x = l1 * np.cos(q[0]) + l2 * np.cos(q[0] + q[1])
    y = l1 * np.sin(q[0]) + l2 * np.sin(q[0] + q[1])
    return np.array([x, y])


def ikin(p, elbow=+1, l1=PLANT['l1'], l2=PLANT['l2']):
    """Analytic IK. elbow=+1 -> q2>0 (elbow 'down' in the paper's convention), -1 other branch."""
    x, y = p
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c2) > 1:
        raise ValueError('target outside workspace')
    s2 = elbow * np.sqrt(max(0.0, 1 - c2 * c2))
    q2 = np.arctan2(s2, c2)
    q1 = np.arctan2(y, x) - np.arctan2(l2 * s2, l1 + l2 * c2)
    return np.array([q1, q2])


def jacobian(q, l1=PLANT['l1'], l2=PLANT['l2']):
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])


def jacobian_dot(q, qd, l1=PLANT['l1'], l2=PLANT['l2']):
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    w1, w12 = qd[0], qd[0] + qd[1]
    return np.array([[-l1 * c1 * w1 - l2 * c12 * w12, -l2 * c12 * w12],
                     [-l1 * s1 * w1 - l2 * s12 * w12, -l2 * s12 * w12]])


def manipulability(q, l1=PLANT['l1'], l2=PLANT['l2']):
    return abs(l1 * l2 * np.sin(q[1]))


# ---------------------------------------------------------------- reference: joint quintic + Cartesian circle (IK + Jacobian)
REF = dict(qf=np.array([1.0, 0.8]), T1=3.0, tc0=5.0, tc1=13.0, R=0.025, laps=2.0)


def _quintic(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4), (60 * s - 180 * s ** 2 + 120 * s ** 3)


def refgen(t, ref=REF):
    qf, T1 = ref['qf'], ref['T1']
    if t < ref['tc0']:
        s, ds, dds = _quintic(t / T1)
        if t >= T1:
            ds = dds = 0.0
        return qf * s, qf * ds / T1, qf * dds / T1 ** 2
    # Cartesian circle starting/ending at the hold point; angle uses a quintic time-scaling (zero vel/acc at ends)
    p0 = fkin(qf)
    D = ref['tc1'] - ref['tc0']
    s, ds, dds = _quintic((t - ref['tc0']) / D)
    if t >= ref['tc1']:
        ds = dds = 0.0
    th = 2 * np.pi * ref['laps'] * s
    thd = 2 * np.pi * ref['laps'] * ds / D
    thdd = 2 * np.pi * ref['laps'] * dds / D ** 2
    R = ref['R']
    u = p0 / np.linalg.norm(p0)                   # circle centre moved inward (towards base) so th=0 is p0
    c = p0 - R * u
    a0 = np.arctan2(u[1], u[0])
    x = c + R * np.array([np.cos(a0 + th), np.sin(a0 + th)])
    xd = R * np.array([-np.sin(a0 + th), np.cos(a0 + th)]) * thd
    xdd = R * (np.array([-np.cos(a0 + th), -np.sin(a0 + th)]) * thd ** 2 + np.array([-np.sin(a0 + th), np.cos(a0 + th)]) * thdd)
    q = ikin(x, elbow=+1)
    J = jacobian(q)
    qd = np.linalg.solve(J, xd)
    qdd = np.linalg.solve(J, xdd - jacobian_dot(q, qd) @ qd)
    return q, qd, qdd


# ---------------------------------------------------------------- payload schedule (dynamic attach/detach)
def payload_mass(t, events):
    """events: list of (t_on, delta_mass, ramp_time). Returns current payload mass (>=0)."""
    m = 0.0
    for t_on, dm, tr in events:
        s = (1.0 if t >= t_on else 0.0) if tr <= 0 else min(max((t - t_on) / tr, 0.0), 1.0)
        m += dm * s
    return max(m, 0.0)


# ---------------------------------------------------------------- controller configuration
def pole_place(wc):
    """Triple closed-loop pole at -wc for e''' + Kd e'' + Kp e' + Ki e = 0."""
    return dict(Kp=3 * wc ** 2, Ki=wc ** 3, Kd=3 * wc)


DEFAULT_CFG = dict(
    Ts=0.001, tau_max=0.40, sigma_q=0.002, cpr=4096,
    wc=20.0,                 # closed-loop error-dynamics bandwidth (triple pole), rad/s
    use_mass=True,           # EKF payload-mass state -> adaptive CTC model
    use_dist=True,           # EKF residual-disturbance states -> cancelled in the control law
    qw=1.0,                  # process noise on joint velocity   (rad/s)^2 / s
    qm=0.005,                # process noise on payload mass      kg^2 / s   (random walk)
    qd=1.0,                  # process noise on residual accel    (rad/s^2)^2 / s
    gate=5.0,                # threshold on low-pass-filtered NIS (E[NIS]=2) -> adaptive fading of mass covariance
    nis_alpha=0.1,           # NIS low-pass factor (rejects single-sample outliers)
    fade=2000.0,              # mass-covariance inflation factor when the gate trips (event detected)
    m_max=2.0,
    N=1.0,                   # gear / belt ratio (joint torque limit = N*tau_motor, rotor inertia N^2*Jm)
    Jm=5.4e-6,
    sched=0.25,              # payload-scheduled bandwidth: wc_eff = wc*(trM0/trM(m_hat))^sched  (0 = off)
    wc_min=8.0,
)


def _ekf_f(x, tau, Ts, phi, Jr=0.0):
    """Discrete transition of the EKF state x=[q1,q2,w1,w2,m,d1,d2]."""
    q, w, m, d = x[0:2], x[2:4], x[4], x[5:7]
    th = TH0 + m * phi
    M, Cq, Gv, F = dynth(q, w, th)
    M = M + Jr * np.eye(2)
    a = np.linalg.solve(M, tau - Cq - Gv - F) + d
    xn = x.copy()
    xn[0:2] = q + Ts * w + 0.5 * Ts * Ts * a
    xn[2:4] = w + Ts * a
    return xn


class EnhancedController:
    """Discrete payload-adaptive computed-torque controller (runs at cfg['Ts']).

    Estimator : 7-state EKF  x=[q, qdot, m_payload, d]  driven by the applied torque and corrected
                by the (noisy, quantised) joint-position sensor only.  The innovation gate (heritage of
                the paper's adaptive-R Kalman) inflates the mass covariance when a load change is seen,
                so a new payload is identified in tens of milliseconds.
    Control   : tau = M(qh,mh)(qdd_ref + Kp e + Kd edot + Ki int e - d_hat) + C(qh,vh,mh) + G(qh,mh) + F(vh)
                gains by pole placement (triple pole at -wc), torque saturation + conditional-integration anti-windup.
    """

    def __init__(self, cfg=None):
        self.c = dict(DEFAULT_CFG, **(cfg or {}))
        g = pole_place(self.c['wc'])
        self.Kp, self.Ki, self.Kd = g['Kp'], g['Ki'], g['Kd']
        self.phi = payload_basis()
        self.Jr = self.c['N'] ** 2 * self.c['Jm']
        self.reset()

    def reset(self):
        c = self.c
        self.x = np.zeros(7)
        self.P = np.diag([1e-6, 1e-6, 1e-4, 1e-4, 1e-4, 1e-2, 1e-2])   # starts at rest, unloaded
        self.Rm = c['sigma_q'] ** 2 + (2 * np.pi / c['cpr']) ** 2 / 12
        self.z = np.zeros(2)
        self.tau_prev = np.zeros(2)
        self.init = False
        self.nis = 0.0
        self.nisf = 2.0

    def theta(self):
        return TH0 + self.x[4] * self.phi

    def estimate(self, qm):
        c, Ts = self.c, self.c['Ts']
        if not self.init:
            self.x[0:2] = qm
            self.init = True
        x, P = self.x, self.P
        # ---- predict (numerical Jacobian of the discrete transition)
        xp = _ekf_f(x, self.tau_prev, Ts, self.phi, self.Jr)
        Fj = np.eye(7)
        for i in range(7):
            dx = np.zeros(7); h = 1e-6 if i < 4 else 1e-5
            dx[i] = h
            Fj[:, i] = (_ekf_f(x + dx, self.tau_prev, Ts, self.phi, self.Jr) - xp) / h
        Q = np.diag([0, 0, c['qw'] * Ts, c['qw'] * Ts,
                     c['qm'] * Ts if c['use_mass'] else 0.0,
                     c['qd'] * Ts if c['use_dist'] else 0.0, c['qd'] * Ts if c['use_dist'] else 0.0])
        Pp = Fj @ P @ Fj.T + Q
        # ---- update with position measurement
        nu = qm - xp[0:2]
        S = Pp[0:2, 0:2] + self.Rm * np.eye(2)
        Sinv = np.linalg.inv(S)
        self.nis = float(nu @ Sinv @ nu)
        self.nisf = (1 - c['nis_alpha']) * self.nisf + c['nis_alpha'] * self.nis
        if c['use_mass'] and self.nisf > c['gate']:
            # adaptive fading: innovation too large for the current model -> a payload change; reopen mass covariance
            Pp[4, 4] += c['fade'] * c['qm'] * Ts
        K = Pp[:, 0:2] @ Sinv
        x = xp + K @ nu
        IKH = np.eye(7); IKH[:, 0:2] -= K
        P = IKH @ Pp @ IKH.T + self.Rm * K @ K.T       # Joseph form (numerically safe)
        if not c['use_mass']:
            x[4] = 0.0
        x[4] = min(max(x[4], 0.0), c['m_max'])
        if not c['use_dist']:
            x[5:7] = 0.0
        self.x, self.P = x, P
        return x

    def step(self, qm, qd_ref, dqd_ref, ddqd_ref):
        c, Ts = self.c, self.c['Ts']
        x = self.estimate(qm)
        qh, vh, mh, dh = x[0:2].copy(), x[2:4].copy(), float(x[4]), x[5:7].copy()
        M, Cq, Gv, F = dynth(qh, vh, self.theta())
        M0, _, _, _ = dynth(qh, vh, TH0)
        M = M + self.Jr * np.eye(2); M0 = M0 + self.Jr * np.eye(2)
        # payload-scheduled pole placement (adaptive gains): keep torque-noise ~ M*wc^2 bounded
        wc = max(c['wc_min'], c['wc'] * (np.trace(M0) / np.trace(M)) ** c['sched'])
        self.Kp, self.Ki, self.Kd = 3 * wc ** 2, wc ** 3, 3 * wc
        self.wc_eff = wc
        e = qd_ref - qh
        ed = dqd_ref - vh
        v = ddqd_ref + self.Kp * e + self.Kd * ed + self.Ki * self.z - dh
        tau_c = M @ v + Cq + Gv + F
        tau = np.clip(tau_c, -c['tau_max'], c['tau_max'])
        sat = (np.abs(tau_c) > c['tau_max']) & (np.sign(tau_c) == np.sign(e))
        self.z += np.where(sat, 0.0, e) * Ts
        self.tau_prev = tau
        return tau, dict(qh=qh, vh=vh, dh=dh, mhat=mh)


class OriginalController:
    """Port of the original model: Kalman(qhat) + PID(250/200/35) on qhat, TRUE velocity, fixed CTC, Ts=0.01."""

    def __init__(self, Ts=0.01):
        self.Ts = Ts
        self.Kp, self.Ki, self.Kd = 250., 200., 35.
        self.reset()

    def reset(self):
        self.qh = None; self.P = 1e-4 * np.ones(2); self.R = 4e-6 * np.ones(2); self.z = np.zeros(2)

    def step(self, qm, qd_ref, dqd_ref, ddqd_ref, v_true):
        if self.qh is None:
            self.qh = qm.copy()
        Pp = self.P + 0.001 * self.Ts
        nu = qm - self.qh
        K = Pp / (Pp + self.R)
        self.qh = self.qh + K * nu
        self.P = (1 - K) * Pp
        e = qd_ref - self.qh
        self.z = np.clip(self.z + e * self.Ts, -5, 5)
        v = ddqd_ref + self.Kp * e + self.Ki * self.z + self.Kd * (dqd_ref - v_true)
        M, Cq, Gv, F = dynth(self.qh, v_true, TH0)
        return M @ v + Cq + Gv + F, dict(qh=self.qh.copy(), vh=v_true.copy(), dh=np.zeros(2), mhat=0.0)


def plant_qdd(q, qd, tau, mp, Jr=0.0):
    th = theta_from_plant(mp)
    M, Cq, Gv, F = dynth(q, qd, th)
    M = M + Jr * np.eye(2)
    return np.linalg.solve(M, tau - Cq - Gv - F)


def simulate(T=15.0, events=((4.0, 0.2, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0)),
             controller='enhanced', cfg=None, ref=REF, seed=11, dt=0.00025, tau_limit=None, progress=None, stop=None,
             q0=None):
    """Closed-loop simulation. Plant integrated with RK4 at dt; controller is sampled (ZOH).
    ref: REF-style dict (built-in quintic + circle) or a callable t -> (q, qd, qdd).  q0: start pose (at rest)."""
    rng = np.random.default_rng(seed)
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    Jr = cfg['N'] ** 2 * cfg['Jm']
    if controller == 'enhanced':
        ctl = EnhancedController(cfg); Ts = cfg['Ts']
    else:
        ctl = OriginalController(); Ts = ctl.Ts
    taumax = cfg['N'] * cfg['tau_max'] if tau_limit is None else tau_limit
    if controller == 'enhanced':
        ctl.c['tau_max'] = taumax
    n = int(round(T / dt)); every = int(round(Ts / dt))
    q = np.zeros(2) if q0 is None else np.array(q0, float); qd = np.zeros(2); tau = np.zeros(2)
    log = {k: [] for k in ('t', 'q', 'qd', 'qref', 'tau', 'mp', 'mhat', 'qh', 'dh', 'x', 'xref')}
    for k in range(n):
        t = k * dt
        if progress is not None and k % max(1, n // 100) == 0:
            progress(k / n)
        if stop is not None and stop():
            break
        if k % every == 0:
            qr, dqr, ddqr = ref(t) if callable(ref) else refgen(t, ref)
            qm = q + rng.normal(0, cfg['sigma_q'], 2)
            if controller == 'enhanced':
                qm = np.round(qm / (2 * np.pi / cfg['cpr'])) * (2 * np.pi / cfg['cpr'])
                tau, inf = ctl.step(qm, qr, dqr, ddqr)
            else:
                tau, inf = ctl.step(qm, qr, dqr, ddqr, qd.copy())
                if taumax is not None and taumax < np.inf:
                    tau = np.clip(tau, -taumax, taumax)
            mp = payload_mass(t, events)
            log['t'].append(t); log['q'].append(q.copy()); log['qd'].append(qd.copy())
            log['qref'].append(qr); log['tau'].append(tau.copy()); log['mp'].append(mp)
            log['mhat'].append(inf['mhat']); log['qh'].append(inf['qh']); log['dh'].append(inf['dh'])
            log['x'].append(fkin(q)); log['xref'].append(fkin(qr))
        # RK4 on plant with payload evaluated at the stage time
        def f(tt, s):
            return np.concatenate([s[2:], plant_qdd(s[:2], s[2:], tau, payload_mass(tt, events), Jr)])
        s = np.concatenate([q, qd])
        k1 = f(t, s); k2 = f(t + dt / 2, s + dt / 2 * k1); k3 = f(t + dt / 2, s + dt / 2 * k2); k4 = f(t + dt, s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q, qd = s[:2], s[2:]
    return {k: np.array(v) for k, v in log.items()}


def metrics(log, events):
    t = log['t']; e = log['qref'] - log['q']
    ex = np.linalg.norm(log['xref'] - log['x'], axis=1)
    out = dict(rms_e=np.sqrt(np.mean(e[t > 0.5] ** 2, axis=0)), max_ex_mm=1e3 * ex[t > 0.5].max(),
               peak_tau=np.abs(log['tau']).max(axis=0), final_mhat=log['mhat'][-1])
    rec = []
    for t_on, dm, tr in events:
        w = (t >= t_on) & (t < t_on + 1.0)
        pk = np.abs(e[w]).max()
        # recovery: first time after which |e|<5 mrad for both joints within window
        idx = np.where(w)[0]
        bad = np.where(np.abs(e[idx]).max(axis=1) > 0.005)[0]
        trec = (t[idx[bad[-1]]] - t_on) if len(bad) else 0.0
        if len(bad) and bad[-1] >= len(idx) - 2:
            trec = float('inf')          # still outside the band at the end of the window
        rec.append((t_on, dm, pk, trec))
    out['events'] = rec
    return out


if __name__ == '__main__':
    import time
    ev = [(4.0, 0.2, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0)]
    t0 = time.time(); L = simulate(events=ev); print('sim time', time.time() - t0)
    m = metrics(L, ev)
    print(m)
