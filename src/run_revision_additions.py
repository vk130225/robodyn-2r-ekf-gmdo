import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
run_revision_additions.py - Fast targeted additions for reviewer revisions:
  1) TOST equivalence test (delta_eq = +/-0.50 mrad) on Scenario B (study2b_per_seed.csv)
  2) Exact crossover phase lag & omega_max in Study 4B (study4b_stability_margins.csv)
  3) Study 2D: Observer bandwidth sweep (omega_o = 18..200 rad/s) on Scenario A (N=3, 5 seeds)
  4) Rename Residual-Eq8 -> Residual-Eq6 in study3b_sensor_observer_ablation.csv for equation numbering consistency.
"""

import os
import sys
import csv
import concurrent.futures
import numpy as np
from scipy import stats

sys.path.insert(0, _os.path.join(_REPO, "src"))
import controllers as C
import run_all_studies as R

OUT_DIR = R.OUT_DIR


def update_tost_stats():
    with open(os.path.join(OUT_DIR, "study2b_per_seed.csv"), "r", newline="") as f:
        rows_b = list(csv.DictReader(f))
    by_m = {}
    for r in rows_b:
        by_m.setdefault(r["method"], {})[int(r["seed"])] = r
    seeds = sorted(by_m["Proposed-DO-adaptive"].keys())
    a = np.array([float(by_m["Proposed-DO-adaptive"][s]["rmse_mrad"]) for s in seeds])
    b = np.array([float(by_m["Adaptive-CTC-EKF"][s]["rmse_mrad"]) for s in seeds])
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    se_d = float(np.std(diff, ddof=1) / np.sqrt(n))
    delta_eq = 0.50  # mrad (~0.029 deg, 0.25x encoder noise sigma_q)
    t1 = (mean_d - (-delta_eq)) / se_d
    t2 = (delta_eq - mean_d) / se_d
    p1 = float(1.0 - stats.t.cdf(t1, df=n - 1))
    p2 = float(1.0 - stats.t.cdf(t2, df=n - 1))
    p_tost = max(p1, p2)
    ci90_half = float(stats.t.ppf(0.95, df=n - 1) * se_d)
    print(
        f"[TOST Scenario B] Proposed-DO-adaptive vs Adaptive-CTC-EKF: "
        f"diff={mean_d:+.3f} mrad, 90%CI=[{mean_d - ci90_half:+.3f}, {mean_d + ci90_half:+.3f}], "
        f"margin=+/-{delta_eq:.2f} mrad, p_TOST={p_tost:.4g}"
    )

    with open(os.path.join(OUT_DIR, "study_stats_tests.csv"), "r", newline="") as f:
        st_rows = list(csv.DictReader(f))
    for r in st_rows:
        if r["scenario"] == "Scenario_B_N1" and r["method_a"] == "Proposed-DO-adaptive" and r["method_b"] == "Adaptive-CTC-EKF":
            r["tost_margin_mrad"] = f"{delta_eq:.2f}"
            r["p_tost"] = f"{p_tost:.6g}"
            r["ci90_low"] = f"{mean_d - ci90_half:.4f}"
            r["ci90_high"] = f"{mean_d + ci90_half:.4f}"
        else:
            r["tost_margin_mrad"] = ""
            r["p_tost"] = ""
            r["ci90_low"] = ""
            r["ci90_high"] = ""
    with open(os.path.join(OUT_DIR, "study_stats_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(st_rows[0].keys()))
        w.writeheader()
        w.writerows(st_rows)


def update_study_4b():
    w_grid = np.logspace(-1, 3, 4000)
    s_grid = 1j * w_grid
    th0 = C.K2.TH0
    qh = np.array([1.0, 0.8])
    cfg = R.scenario_a_cfg(N=3.0, use_gmo=True)
    M0_h = C.K2.dynth(qh, np.zeros(2), th0)[0] + cfg["Jr"] * np.eye(2)
    omega_o = 18.0
    Kp, Kd = 900.0, 60.0
    Ts = 0.001

    stab_rows = []
    for mp in np.linspace(0.0, 0.50, 21):
        th_t = C.K2.theta_from_plant(mp)
        Mt_h = C.K2.dynth(qh, np.zeros(2), th_t)[0] + cfg["Jr"] * np.eye(2)
        rho_M = float(Mt_h[1, 1] / M0_h[1, 1])

        Q_s = omega_o / (s_grid + omega_o)
        delay = np.exp(-1.5 * Ts * s_grid)
        M_ratio_dob = rho_M * (1.0 - Q_s * np.exp(-Ts * s_grid)) + Q_s
        L_ctc = (Kd * s_grid + Kp) / (s_grid ** 2) * delay / rho_M
        L_dob = (Kd * s_grid + Kp) / (s_grid ** 2) * delay / M_ratio_dob

        def pm_from_L(L):
            mag = np.abs(L)
            idx = np.where((mag[:-1] >= 1.0) & (mag[1:] < 1.0))[0]
            if len(idx) == 0:
                return float("nan"), float("nan")
            k = idx[-1]
            wc_cross = float(w_grid[k])
            ph = float(np.angle(L[k], deg=True))
            if ph > 0:
                ph -= 360.0
            return float(180.0 + ph), wc_cross

        pm_ctc, wc_ctc = pm_from_L(L_ctc)
        pm_dob, wc_dob = pm_from_L(L_dob)
        max_dob_lag = float(np.degrees(np.arcsin((rho_M - 1.0) / (rho_M + 1.0)))) if rho_M > 1.0 else 0.0
        omega_max = float(omega_o / np.sqrt(rho_M))
        # Exact continuous-time DOB lag at wc_dob and at 20 rad/s
        dob_lag_gc = float(np.degrees(np.arctan(rho_M * wc_dob / omega_o) - np.arctan(wc_dob / omega_o))) if np.isfinite(wc_dob) else 0.0
        dob_lag_20 = float(np.degrees(np.arctan(rho_M * 20.0 / omega_o) - np.arctan(20.0 / omega_o)))
        stab_rows.append(dict(
            mp_kg=float(mp), rho_M=rho_M, omega_max_rads=omega_max,
            max_dob_lag_deg=max_dob_lag, dob_lag_at_gc_deg=dob_lag_gc, dob_lag_at_20_deg=dob_lag_20,
            pm_ctc_deg=pm_ctc, wc_ctc=wc_ctc, pm_dob_deg=pm_dob, wc_dob=wc_dob
        ))
    with open(os.path.join(OUT_DIR, "study4b_stability_margins.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stab_rows[0].keys()))
        w.writeheader()
        w.writerows(stab_rows)
    for r in stab_rows:
        if round(r["mp_kg"], 3) in (0.175, 0.200, 0.350, 0.500):
            print(
                f"  [Study 4B] mp={r['mp_kg']:.3f}kg rho_M={r['rho_M']:5.2f} | "
                f"w_max={r['omega_max_rads']:4.2f} | max_lag={r['max_dob_lag_deg']:4.1f}deg | "
                f"lag@gc({r['wc_dob']:4.1f})={r['dob_lag_at_gc_deg']:4.1f}deg | lag@20={r['dob_lag_at_20_deg']:4.1f}deg | "
                f"PM_dob={r['pm_dob_deg']:+5.2f}deg"
            )


def run_study_2d_omega_sweep():
    print("\n=== Study 2D: Observer Bandwidth Sweep (omega_o = 18..200 rad/s, Scenario A, 5 seeds) ===", flush=True)
    events = ((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0))
    omegas = [18.0, 30.0, 50.0, 80.0, 120.0, 200.0]
    tasks, meta = [], []
    for m in ["CTC-DO", "Proposed-DO-adaptive"]:
        for wo in omegas:
            cfg = R.scenario_a_cfg(N=3.0, use_gmo=True)
            cfg["omega_o"] = wo
            for sd in R.SEEDS_10[:5]:
                tasks.append((m, 15.0, events, "a", None, cfg, None, sd, 0.0005, [4.0, 8.0, 9.5, 12.0]))
                meta.append((m, wo, sd))

    raw = R._run_parallel(tasks)
    grouped = {}
    for (m, wo, sd), (_, _, met, _) in zip(meta, raw):
        grouped.setdefault((m, wo), []).append(met)

    out_rows = []
    for (m, wo), mets in grouped.items():
        agg = R.agg_metrics(mets)
        agg["method"] = m
        agg["omega_o"] = wo
        out_rows.append(agg)
        print(
            f"  {m:22s} | wo={wo:5.1f} rad/s | RMSE={agg['rmse_mrad_mean']:8.2f}+-{agg['rmse_mrad_std']:6.2f} mrad | "
            f"TV={agg['tv_tau_mean']:8.1f} | sat={agg['sat_pct_mean']:5.1f}%",
            flush=True
        )
    fields = ["method", "omega_o"] + [k for k in out_rows[0].keys() if k not in ("method", "omega_o")]
    with open(os.path.join(OUT_DIR, "study2d_omega_o_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)


def fix_eq_label_3b():
    p = os.path.join(OUT_DIR, "study3b_sensor_observer_ablation.csv")
    with open(p, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["observer"] == "Residual-Eq8":
            r["observer"] = "Residual-Eq6"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    update_tost_stats()
    update_study_4b()
    run_study_2d_omega_sweep()
    fix_eq_label_3b()
