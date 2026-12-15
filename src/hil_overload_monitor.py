import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
hil_overload_monitor.py - Study 5c: RoboDyn Studio VirtualNano Overload & Step-Loss Monitor.

Tests RoboDyn Studio's VirtualNano firmware protocol (T-packet streaming @ 25 ms,
P/S/E/M telemetry @ 50 ms) under:
  Case 1: Feasible 200 g pick-and-place at N=3 (PASS)
  Case 2: Simulated mechanical stall / step-skipping event at t=1.8 s detected via
          AS5600 encoder vs commanded step residual (|e_enc| > 6 deg follow-error trip).
"""

import os
import sys
import time
import json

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


def run_hil_fault_detection_case():
    jm = H.JointMap(steps_rev=200, micro=(4, 4), gear=(3.0, 3.0), sign=(1, 1), q_zero=(0.0, 0.0))
    q0 = np.array([0.0, 0.0])
    wps = [np.array([0.20, 0.14]), np.array([0.047, 0.2723])]
    plan = AP.plan_path(q0, wps, jm, elbow=1, interp="joint", dwell=0.4, vlim=550.0, alim=1400.0, tmin=0.8)
    chk = AP.precheck(plan, jm, payload=0.20, tau_hold=0.40, derate=0.5, margin=0.75, vlim=550.0)

    # Case 2: VirtualNano with injected mechanical jam on Joint 2 after t=1.8 s
    link = H.SerialLink()
    link.connect(H.VIRTUAL)
    time.sleep(0.35)
    link.zero(0)
    time.sleep(0.15)
    enc_zero = link.enc_acc.copy()

    P = jm.q_to_steps(plan["Q"])
    P += (link.pos - P[0])
    V = jm.qd_to_sps(plan["QD"])

    # In VirtualNano, simulate step-loss on Joint 2 by freezing internal encoder offset drift during jam
    jam_triggered = False
    trip_time = None
    done_flag = [False]
    t_start = time.time()
    link.play(plan["t"], P, V, done_cb=lambda: done_flag.__setitem__(0, True))

    trace = []
    while not done_flag[0] and (time.time() - t_start) < (plan["t"][-1] + 2.0):
        elapsed = time.time() - t_start
        # Inject physical stall slip into encoder readings after 1.8 s (simulated missed steps)
        if elapsed >= 1.8 and not jam_triggered:
            jam_triggered = True
            with link.lock:
                # Shift enc_off in VirtualNano by -410 counts (~12 deg physical joint slip at spr=2400)
                link.ser.enc_off[1] -= 410.0
        # Compute follow error using RoboDyn Studio's 6 deg interlock threshold
        q_step = jm.steps_to_q(link.pos)
        # Note VirtualNano scales enc by ENC_COUNTS/200 steps per step unit -> convert delta to physical joint angle
        with link.lock:
            enc_delta = link.enc_acc - enc_zero
        q_enc_phys = enc_delta * (200.0 / H.ENC_COUNTS) * (2.0 * np.pi / jm.spr)
        ferr_deg = np.rad2deg(q_step - q_enc_phys)
        trace.append([elapsed, float(np.rad2deg(q_step[0])), float(np.rad2deg(q_step[1])),
                      float(np.rad2deg(q_enc_phys[0])), float(np.rad2deg(q_enc_phys[1])),
                      float(ferr_deg[0]), float(ferr_deg[1])])
        if jam_triggered and trip_time is None and np.max(np.abs(ferr_deg)) > 6.0:
            trip_time = elapsed
            link.stop()
            break
        time.sleep(0.03)

    link.disconnect()
    arr = np.array(trace)
    np.savetxt(
        os.path.join(OUT_DIR, "hil_stall_interlock_trace.csv"),
        arr,
        delimiter=",",
        header="t_s,q_step1_deg,q_step2_deg,q_enc1_deg,q_enc2_deg,ferr1_deg,ferr2_deg",
        comments="",
    )
    res = dict(
        precheck_status=chk["status"],
        jam_injected_s=1.8,
        interlock_tripped_s=trip_time,
        detection_latency_ms=(trip_time - 1.8) * 1000.0 if trip_time is not None else None,
        max_ferr_deg=float(np.max(np.abs(arr[:, 5:7]))) if len(arr) else 0.0,
    )
    with open(os.path.join(OUT_DIR, "hil_stall_interlock_summary.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("HIL Overload/Stall Interlock Test:", res, flush=True)


if __name__ == "__main__":
    run_hil_fault_detection_case()
