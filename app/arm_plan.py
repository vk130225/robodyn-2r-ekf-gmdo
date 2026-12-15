"""
arm_plan.py - waypoint path planning and pre-check for the real 2R arm (two NEMA 17, open-loop steppers).

plan_path : current pose -> waypoint 1 -> ... -> waypoint n  (each segment quintic, joint- or Cartesian-interpolated),
            durations stretched automatically so step rate / acceleration stay inside the limits.
precheck  : kinematic checks (reach, joint limits, singularity, step rate) + inverse dynamics WITH the payload
            (Euler-Lagrange model of kin2r_core) compared with the stepper's speed-dependent torque, holding torque
            at every waypoint, and optionally a closed-loop simulation with the payload-adaptive CTC controller.
"""
import numpy as np

import kin2r_core as K2

L1, L2 = K2.PLANT['l1'], K2.PLANT['l2']
RMAX, RMIN = L1 + L2, abs(L1 - L2)


def _quintic(n):
    s = np.linspace(0, 1, n)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def clamp_reach(p, margin=0.002):
    p = np.asarray(p, float)
    r = np.linalg.norm(p)
    lo, hi = RMIN + margin, RMAX - margin
    if r < 1e-9:
        return np.array([lo, 0.0])
    return p * (min(max(r, lo), hi) / r)


def ik_near(p, elbow, q_ref):
    """Analytic IK on the requested elbow branch, q1 unwrapped to be nearest q_ref[0]."""
    q = K2.ikin(p, elbow)
    q[0] += 2 * np.pi * np.round((q_ref[0] - q[0]) / (2 * np.pi))
    return q


def _segment(qa, pb, opt, T, elbow):
    """One segment from joint pose qa to Cartesian target pb. Returns Q (n,2) sampled at opt['dt']."""
    n = max(2, int(round(T / opt['dt'])) + 1)
    s = _quintic(n)
    if opt['interp'] == 'cartesian':
        pa = K2.fkin(qa)
        X = pa[None, :] + s[:, None] * (pb - pa)[None, :]
        br = 1 if np.sin(qa[1]) >= 0 else -1          # a straight line cannot cross the elbow singularity
        Q = np.zeros((n, 2)); qp = qa.copy()
        for k in range(n):
            Q[k] = ik_near(clamp_reach(X[k], 1e-9), br, qp); qp = Q[k]
        Q[0] = qa
        return Q
    qb = ik_near(pb, elbow, qa)
    return qa[None, :] + s[:, None] * (qb - qa)[None, :]


def plan_path(q_start, waypoints, jm, elbow=1, interp='joint', dwell=0.5, vlim=600.0, alim=1500.0,
              tmin=0.8, dt=0.01, joint_goals=None):
    """Returns dict(t, Q, QD, QDD, X, seg_end_idx, wp, notes) or raises ValueError.
    joint_goals: optional list of joint poses [rad] used instead of Cartesian waypoints (joint quintic each)."""
    opt = dict(interp=interp, dt=dt)
    q = np.array(q_start, float)
    notes = []
    Qs = [q[None, :]]
    seg_end = []
    if joint_goals is not None:
        interp = opt['interp'] = 'joint'
        waypoints = [K2.fkin(np.asarray(g, float)) for g in joint_goals]
    for i, w in enumerate(waypoints):
        pb = np.asarray(w, float)
        if joint_goals is not None:
            qb = np.asarray(joint_goals[i], float)
            dsteps = np.abs(jm.q_to_steps(qb) - jm.q_to_steps(q))
            T = max(tmin, 1.875 * dsteps.max() / vlim, np.sqrt(5.774 * dsteps.max() / alim))
            n = max(2, int(round(T / dt)) + 1)
            Q = q[None, :] + _quintic(n)[:, None] * (qb - q)[None, :]
            Qs.append(Q[1:]); q = Q[-1].copy()
            if dwell > 0:
                Qs.append(np.repeat(q[None, :], int(round(dwell / dt)), axis=0))
            seg_end.append(sum(len(a) for a in Qs) - 1)
            continue
        r = np.linalg.norm(pb)
        if r > RMAX - 1e-4 or r < RMIN + 1e-4:
            raise ValueError(f'waypoint {i + 1} at r = {1e3 * r:.1f} mm is outside the reachable ring '
                             f'{1e3 * RMIN:.0f}..{1e3 * RMAX:.0f} mm')
        if interp == 'cartesian':
            br = 1 if np.sin(q[1]) >= 0 else -1
            if br != elbow:
                notes.append(f'segment {i + 1}: Cartesian line keeps the current elbow branch ({br:+d}); '
                             'use joint interpolation to change branch')
        # first guess of duration from the joint displacement, then stretch until limits hold
        qb = ik_near(pb, elbow if interp == 'joint' else (1 if np.sin(q[1]) >= 0 else -1), q)
        dsteps = np.abs(jm.q_to_steps(qb) - jm.q_to_steps(q))
        T = max(tmin, 1.875 * dsteps.max() / vlim, np.sqrt(5.774 * dsteps.max() / alim))
        for _ in range(10):
            Q = _segment(q, pb, opt, T, elbow)
            sps = np.abs(np.gradient(Q, dt, axis=0)) * (jm.spr / (2 * np.pi))
            acc = np.abs(np.gradient(np.gradient(Q, dt, axis=0), dt, axis=0)) * (jm.spr / (2 * np.pi))
            ratio = max(sps.max() / vlim, np.sqrt(acc[2:-2].max() / alim) if len(acc) > 4 else 0)
            if ratio <= 1.0:
                break
            T *= ratio * 1.03
        Qs.append(Q[1:])
        q = Q[-1].copy()
        if dwell > 0:
            Qs.append(np.repeat(q[None, :], int(round(dwell / dt)), axis=0))
        seg_end.append(sum(len(a) for a in Qs) - 1)
    Q = np.vstack(Qs)
    t = np.arange(len(Q)) * dt
    QD = np.gradient(Q, dt, axis=0)
    QDD = np.gradient(QD, dt, axis=0)
    X = np.array([K2.fkin(qq) for qq in Q])
    return dict(t=t, Q=Q, QD=QD, QDD=QDD, X=X, seg_end_idx=seg_end, wp=np.array(waypoints, float).reshape(-1, 2),
                notes=notes, elbow=elbow, interp=interp)


def stepper_torque(sps, tau_hold, derate):
    """Approx. pull-out torque vs speed: linear from tau_hold at 0 to derate*tau_hold at 1000 full steps/s."""
    x = np.minimum(np.abs(sps) / 1000.0, 1.5)
    return tau_hold * np.maximum(1 - (1 - derate) * x, 0.05)


def precheck(plan, jm, payload=0.0, tau_hold=0.30, derate=0.5, margin=0.7, qlim=None, vlim=600.0, Jm=5.4e-6):
    """Returns dict(status 'PASS'|'WARN'|'FAIL', lines[], tau_motor (N,2), tau_avail (N,2), sps (N,2), hold[])."""
    t, Q, QD, QDD = plan['t'], plan['Q'], plan['QD'], plan['QDD']
    lines, worst = [], 0      # 0 pass, 1 warn, 2 fail

    def flag(level, msg):
        nonlocal worst
        worst = max(worst, level)
        lines.append(('PASS ' if level == 0 else 'WARN ' if level == 1 else 'FAIL ') + msg)

    lines += [f'  {n}' for n in plan['notes']]
    th = K2.theta_from_plant(payload)
    gear = jm.gear
    Jr = np.diag(Jm * gear ** 2)
    tau = np.zeros_like(Q)
    for k in range(len(t)):
        M, Cq, Gv, F = K2.dynth(Q[k], QD[k], th)
        tau[k] = (M + Jr) @ QDD[k] + Cq + Gv + F
    tau_m = tau / gear                                         # motor-side torque
    sps = QD * (jm.spr / (2 * np.pi))
    avail = stepper_torque(sps, tau_hold, derate)
    use = np.abs(tau_m) / avail
    # ---- kinematics
    flag(0, f'path: {len(plan["wp"])} waypoint(s), {plan["interp"]} interpolation, duration {t[-1]:.2f} s')
    if qlim is not None:
        for j in range(2):
            lo, hi = qlim[j]
            mn, mx = Q[:, j].min(), Q[:, j].max()
            if mn < lo - 1e-6 or mx > hi + 1e-6:
                flag(2, f'joint {j + 1} range {np.degrees(mn):.1f}..{np.degrees(mx):.1f} deg exceeds limit '
                        f'{np.degrees(lo):.0f}..{np.degrees(hi):.0f} deg')
            else:
                flag(0, f'joint {j + 1} stays in {np.degrees(mn):.1f}..{np.degrees(mx):.1f} deg (limits ok)')
    s2 = np.abs(np.sin(Q[:, 1]))
    if s2.min() < 0.05 and plan['interp'] == 'cartesian':
        flag(1, f'passes near the elbow singularity (|sin q2| min {s2.min():.3f}) - joint speeds spike there')
    pk = np.abs(sps).max(0)
    lvl = 2 if pk.max() > 1000 else 1 if pk.max() > vlim * 1.02 else 0
    flag(lvl, f'peak step rate {pk[0]:.0f} / {pk[1]:.0f} steps/s (limit {vlim:.0f}, firmware cap 1200)')
    # ---- torque
    for j in range(2):
        u = use[:, j].max(); k = use[:, j].argmax()
        msg = (f'joint {j + 1}: peak motor torque {abs(tau_m[k, j]):.3f} N m at t={t[k]:.2f}s = {100 * u:.0f}% of '
               f'available {avail[k, j]:.3f} N m')
        flag(2 if u > 1.0 else 1 if u > margin else 0, msg + ('  -> WILL SKIP STEPS' if u > 1.0 else
                                                              f'  (above {100 * margin:.0f}% margin)' if u > margin else ''))
    # ---- holding at each waypoint (final one is held indefinitely)
    hold = []
    for i, k in enumerate(plan['seg_end_idx']):
        _, _, Gv, _ = K2.dynth(Q[k], np.zeros(2), th)
        h = np.abs(Gv / gear) / tau_hold
        hold.append(h)
        tag = 'final hold' if i == len(plan['seg_end_idx']) - 1 else f'waypoint {i + 1}'
        flag(2 if h.max() > 1.0 else 1 if h.max() > margin else 0,
             f'{tag}: gravity holding torque {np.round(np.abs(Gv / gear), 3)} N m = {np.round(100 * h).astype(int)}% of hold')
    # static capacity at the final pose
    qf = Q[-1]
    G0 = K2.dynth(qf, np.zeros(2), K2.theta_from_plant(0.0))[2] / gear
    G1 = K2.dynth(qf, np.zeros(2), K2.theta_from_plant(1.0))[2] / gear
    dG = G1 - G0
    cap = min([(tau_hold * margin * np.sign(d) - g) / d for g, d in zip(G0, dG) if abs(d) > 1e-9] + [np.inf])
    lines.append(f'  max payload you could hold at the final pose (with {100 * margin:.0f}% margin): ' +
                 (f'{max(cap, 0):.3f} kg' if np.isfinite(cap) else 'no gravity torque here (arm vertical)'))
    status = ['PASS', 'WARN', 'FAIL'][worst]
    return dict(status=status, lines=lines, tau_motor=tau_m, tau_avail=avail, sps=sps, hold=hold, use=use)


def ctc_sim(plan, payload, tau_hold, gear=1.0, progress=None, stop=None):
    """Closed-loop sim of the planned motion with the payload-adaptive CTC (EKF mass identification)."""
    t, Q, QD, QDD = plan['t'], plan['Q'], plan['QD'], plan['QDD']

    def ref(tt):
        if tt >= t[-1]:
            return Q[-1].copy(), np.zeros(2), np.zeros(2)
        return (np.array([np.interp(tt, t, Q[:, j]) for j in range(2)]),
                np.array([np.interp(tt, t, QD[:, j]) for j in range(2)]),
                np.array([np.interp(tt, t, QDD[:, j]) for j in range(2)]))
    return K2.simulate(T=t[-1] + 0.5, events=[(0.0, payload, 0.0)] if payload > 0 else [], controller='enhanced',
                       cfg=dict(tau_max=tau_hold, N=gear), ref=ref, q0=Q[0], dt=0.0005, progress=progress, stop=stop)


def ctc_worker(plan, payload, tau_hold, gear, q):
    """Runs ctc_sim in a separate process (keeps the UI responsive); reports through a multiprocessing queue."""
    try:
        last = [0.0]

        def prog(x):
            if x - last[0] >= 0.02:
                last[0] = x; q.put(('p', x))
        L = ctc_sim(plan, payload, tau_hold, gear, progress=prog)
        q.put(('done', L))
    except Exception as e:  # noqa
        q.put(('err', repr(e)))
