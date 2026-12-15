import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
hil_robodyn_tests.py - Study 5: RoboDyn Studio Firmware-Protocol HIL & Precheck Feasibility Matrix.

Uses RoboDyn Studio's real modules (arm_plan.py, hw_link.py, kin2r_core.py) to:
  1. Sweep payload mass (0..500 g) and belt/gear ratio (N = 1, 2, 3, 5) through
     arm_plan.plan_path() + arm_plan.precheck() against NEMA 17 speed-dependent pull-out torque.
  2. Stream trajectories via SerialLink -> VirtualNano (exact line-level emulation of
     Arduino/nema17_arm/nema17_arm.ino: 25 ms T-packets, 50 ms P/S/E/M reports,
     TRACK_KP=8.0, HARD_MAX=1200 steps/s, AS5600 10-bit ADC readout).
  3. Evaluate step-tracking accuracy, AS5600 encoder residual, and hardware-ready feasibility.
"""

import os
import sys
import time
import json
import csv

_env_root = os.path.dirname(sys.executable)
for _sub in ("Library\\bin", "DLLs"):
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
import arm_plan as AP
import hw_link as H

OUT_DIR = _os.path.join(_REPO, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def run_precheck_matrix():
    """Evaluate RoboDyn Studio precheck across payload masses and gear ratios."""
    masses = [0.0, 0.0338, 0.10, 0.20, 0.35, 0.50]
    ratios = [1.0, 2.0, 3.0, 5.0]
    # Pick-and-place waypoints in vertical workspace [m]
    wps = [np.array([0.22, 0.10]), np.array([0.047, 0.2723]), np.array([0.0, 0.295])]
    q0 = np.array([0.0, 0.0])

    rows = []
    for N in ratios:
        jm = H.JointMap(steps_rev=200, micro=(1, 1), gear=(N, N), sign=(1, 1), q_zero=(0.0, 0.0))
        plan = AP.plan_path(q0, wps, jm, elbow=1, interp="joint", dwell=0.5, vlim=400.0, alim=1200.0, tmin=1.0)
        for mp in masses:
            chk = AP.precheck(
                plan, jm, payload=mp, tau_hold=0.30, derate=0.5, margin=0.70,
                qlim=[(-np.pi, np.pi), (-170 * np.pi / 180, 170 * np.pi / 180)],
                vlim=400.0, Jm=5.4e-6
            )
            peak_use_pct = 100.0 * float(np.max(chk["use"]))
            peak_tau_m1 = float(np.max(np.abs(chk["tau_motor"][:, 0])))
            peak_tau_m2 = float(np.max(np.abs(chk["tau_motor"][:, 1])))
            peak_sps = [float(np.max(np.abs(chk["sps"][:, 0]))), float(np.max(np.abs(chk["sps"][:, 1])))]
            rows.append(dict(
                N=N,
                mp_kg=mp,
                status=chk["status"],
                duration_s=float(plan["t"][-1]),
                peak_tau_m1=peak_tau_m1,
                peak_tau_m2=peak_tau_m2,
                peak_use_pct=peak_use_pct,
                peak_sps_1=peak_sps[0],
                peak_sps_2=peak_sps[1],
            ))
    with open(os.path.join(OUT_DIR, "hil_precheck_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_virtual_nano_streaming_trials():
    """Execute actual VirtualNano + SerialLink streaming runs for representative trajectories."""
    trials = [
        dict(name="HIL_N1_unloaded_pick_place", N=1.0, mp=0.0, micro=(4, 4),
             wps=[np.array([0.22, 0.10]), np.array([0.047, 0.2723])]),
        dict(name="HIL_N3_200g_pick_place", N=3.0, mp=0.20, micro=(4, 4),
             wps=[np.array([0.22, 0.10]), np.array([0.047, 0.2723])]),
        dict(name="HIL_N3_350g_pick_place", N=3.0, mp=0.35, micro=(4, 4),
             wps=[np.array([0.22, 0.10]), np.array([0.047, 0.2723])]),
    ]

    summary = []
    for tr in trials:
        jm = H.JointMap(steps_rev=200, micro=tr["micro"], gear=(tr["N"], tr["N"]), sign=(1, 1), q_zero=(0.0, 0.0))
        q0 = np.array([0.0, 0.0])
        plan = AP.plan_path(q0, tr["wps"], jm, elbow=1, interp="joint", dwell=0.4, vlim=600.0, alim=1500.0, tmin=0.8)
        chk = AP.precheck(plan, jm, payload=tr["mp"], tau_hold=0.40, derate=0.5, margin=0.75, vlim=600.0)

        link = H.SerialLink()
        link.connect(H.VIRTUAL)
        time.sleep(0.35)
        link.zero(0)
        time.sleep(0.15)
        enc_zero = link.enc_acc.copy()

        P = jm.q_to_steps(plan["Q"])
        P += (link.pos - P[0])
        V = jm.qd_to_sps(plan["QD"])

        done_flag = [False]
        link.play(plan["t"], P, V, done_cb=lambda: done_flag.__setitem__(0, True))
        t_wait0 = time.time()
        while not done_flag[0] and (time.time() - t_wait0) < (plan["t"][-1] + 2.5):
            time.sleep(0.05)
        time.sleep(0.35)

        hist = link.history()
        link.disconnect()

        # hist columns: t, p1, p2, s1, s2, enc1, enc2, mode, cmd1, cmd2, playing
        t_h = hist[:, 0]
        p_exec = hist[:, 1:3]
        cmd_s = hist[:, 8:10]
        valid = np.all(np.isfinite(cmd_s), axis=1)
        q_exec = jm.steps_to_q(p_exec[valid])
        q_cmd = jm.steps_to_q(cmd_s[valid])
        q_enc = jm.enc_to_q(hist[valid, 5:7], enc_zero)
        step_err_deg = np.rad2deg(q_cmd - q_exec)
        # Note: VirtualNano's internal encoder formula scales ENC_COUNTS/200 steps; compute step follow error directly
        step_diff = cmd_s[valid] - p_exec[valid]

        # Save trace CSV
        trace_path = os.path.join(OUT_DIR, f"{tr['name']}_trace.csv")
        np.savetxt(
            trace_path,
            np.column_stack([t_h[valid], q_cmd, q_exec, q_enc, step_diff, hist[valid, 3:5]]),
            delimiter=",",
            header="t_s,q_cmd1_rad,q_cmd2_rad,q_exec1_rad,q_exec2_rad,q_enc1_rad,q_enc2_rad,err_steps1,err_steps2,spd1_sps,spd2_sps",
            comments="",
        )

        rec = dict(
            trial=tr["name"],
            N=tr["N"],
            mp_kg=tr["mp"],
            precheck_status=chk["status"],
            duration_s=float(plan["t"][-1]),
            samples=int(np.sum(valid)),
            rms_follow_err_steps=float(np.sqrt(np.mean(step_diff ** 2))),
            max_follow_err_steps=float(np.max(np.abs(step_diff))),
            rms_follow_err_deg=float(np.sqrt(np.mean(step_err_deg ** 2))),
            max_follow_err_deg=float(np.max(np.abs(step_err_deg))),
            peak_tau_motor_Nm=[float(np.max(np.abs(chk["tau_motor"][:, 0]))), float(np.max(np.abs(chk["tau_motor"][:, 1])))],
            peak_usage_pct=100.0 * float(np.max(chk["use"])),
        )
        summary.append(rec)
        print(f"HIL {tr['name']}: status={rec['precheck_status']} | RMS err={rec['rms_follow_err_deg']:.3f} deg "
              f"({rec['rms_follow_err_steps']:.2f} steps) | peak usage={rec['peak_usage_pct']:.1f}%", flush=True)

    with open(os.path.join(OUT_DIR, "hil_streaming_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print("=== Running Study 5: RoboDyn Studio Precheck Matrix ===")
    mat = run_precheck_matrix()
    for r in mat:
        print(f"N={r['N']:.0f} mp={r['mp_kg']*1e3:5.1f}g -> {r['status']:4s} | peak use={r['peak_use_pct']:5.1f}% | tau_m=({r['peak_tau_m1']:.3f},{r['peak_tau_m2']:.3f}) Nm")
    print("\n=== Running Study 5b: VirtualNano SerialLink Streaming ===")
    run_virtual_nano_streaming_trials()
