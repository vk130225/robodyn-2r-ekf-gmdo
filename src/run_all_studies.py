import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
run_all_studies.py - Comprehensive Multi-Seed Benchmark, Ablation, Stress & Stability Suite
for the 2R Vertical-Plane Manipulator (kinematics_2R CAD/RecurDyn/NEMA-17 setup).

Generates all quantitative CSV/JSON datasets and full time-series logs in:
    <repo>/results/
"""

import os
import sys
import json
import csv
import time
import concurrent.futures
import numpy as np
from scipy import stats

sys.path.insert(0, _os.path.join(_REPO, "src"))
import controllers as C

OUT_DIR = _os.path.join(_REPO, "results")
os.makedirs(OUT_DIR, exist_ok=True)

ALL_METHODS = [
    "PD+gravity",
    "Original-CTC",
    "CTC",
    "CTC-fixed-comp",
    "CTC-DO",
    "Proposed-DO-adaptive",
    "Proposed-DO-adaptive-LPF",
    "Proposed-DO-adaptive-LPF-DZ",
    "Proposed-DO-adaptive-LPF-DZ-RL",
    "Adaptive-CTC-EKF",
    "Adaptive-CTC-EKF-GMDO",
]

SEEDS_10 = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]


def scenario_a_cfg(N=3.0, use_gmo=True, vel_cutoff=180.0, tau_f=0.025):
    """Coordinated 2R configuration for Scenario A (N=3 belt drive, 0..350 g + disturbance)."""
    cfg = C.make_default_params(N=N, use_gmo=use_gmo)
    cfg.update(
        vel_cutoff=vel_cutoff,
        acc_cutoff=100.0,
        Kp=np.array([900.0, 900.0]),
        Kd=np.array([60.0, 60.0]),
        omega_o=18.0,
        lam=6.0,
        phi=0.25,
        gamma=np.array([0.80, 0.25]),
        sigma=1.5,
        rho_max=np.array([0.45, 0.18]),
        tau_f=tau_f,
        delta=0.025,
        r_rho_max=np.array([1.20, 0.50]),
    )
    return cfg


def scenario_b_cfg(N=1.0, use_gmo=True):
    """Direct-drive NEMA 17 configuration (N=1, tau_max=0.40 N m, 0->150 g step + disturbance)."""
    cfg = C.make_default_params(N=N, use_gmo=use_gmo)
    cfg.update(
        vel_cutoff=180.0,
        acc_cutoff=100.0,
        Kp=np.array([900.0, 900.0]),
        Kd=np.array([60.0, 60.0]),
        Kp_pd=np.array([3.0, 1.4]),
        Kd_pd=np.array([0.14, 0.06]),
        omega_o=18.0,
        lam=6.0,
        phi=0.25,
        gamma=np.array([0.45, 0.15]),
        sigma=1.5,
        rho_max=np.array([0.22, 0.10]),
        tau_f=0.025,
        delta=0.025,
        r_rho_max=np.array([0.60, 0.25]),
    )
    return cfg


def agg_metrics(list_of_dicts):
    keys = [
        "rmse_mrad", "rmse_j1_mrad", "rmse_j2_mrad", "iae_rads", "ise_rad2s",
        "rms_ee_mm", "max_ee_mm", "peak_tau", "rms_tau", "tv_tau",
        "rms_slew", "rms_dhat", "sat_pct", "mean_rec_s"
    ]
    out = {}
    for k in keys:
        vals = [d[k] for d in list_of_dicts]
        finite = [v for v in vals if np.isfinite(v)]
        if len(finite) == len(vals):
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        else:
            out[f"{k}_mean"] = float("inf")
            out[f"{k}_std"] = float("nan")
    return out


def _sim_worker(args):
    method, T, events, dist_kind, plant_override, cfg, ref_dict, seed, dt, event_times = args
    if dist_kind == "a":
        dist_fn = lambda t: [0.25, 0.12] if 9.5 <= t <= 10.5 else [0.0, 0.0]
    elif dist_kind == "b":
        dist_fn = lambda t: [0.08, 0.05] if 5.5 <= t <= 6.5 else [0.0, 0.0]
    elif dist_kind == "cyclic":
        dist_fn = lambda t: ([0.22 * np.sin(2.0 * np.pi * 0.8 * (t - 5.0)),
                              0.12 * np.cos(2.0 * np.pi * 0.8 * (t - 5.0))]
                             if 5.0 <= t <= 12.0 else [0.0, 0.0])
    else:
        dist_fn = None

    ref_arg = C.K2.REF if ref_dict is None else ref_dict
    log = C.simulate_2r_controller(
        method, T=T, events=events, disturbance_fn=dist_fn,
        plant_override=plant_override, cfg=cfg, ref=ref_arg, seed=seed, dt=dt
    )
    met = C.compute_metrics(log, event_times=event_times, steady_thresh_rad=0.025)
    return method, seed, met, (log if seed == 11 else None)


def _run_parallel(tasks, max_workers=12):
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_sim_worker, tasks):
            results.append(res)
    return results


def compute_paired_stats(per_seed_rows, scenario_label, pairs):
    """Compute paired Wilcoxon, paired t-test, 95% CI, and Holm-Bonferroni corrected p-values."""
    by_m = {}
    for r in per_seed_rows:
        by_m.setdefault(r["method"], {})[int(r["seed"])] = r

    stat_rows = []
    for m_a, m_b, metric in pairs:
        seeds = sorted(set(by_m[m_a].keys()) & set(by_m[m_b].keys()))
        a = np.array([float(by_m[m_a][s][metric]) for s in seeds])
        b = np.array([float(by_m[m_b][s][metric]) for s in seeds])
        diff = a - b
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        se_diff = sd_diff / np.sqrt(len(diff))
        ci_half = float(stats.t.ppf(0.975, df=len(diff) - 1) * se_diff)
        t_stat, p_t = stats.ttest_rel(a, b)
        try:
            w_stat, p_w = stats.wilcoxon(a, b)
        except ValueError:
            w_stat, p_w = 0.0, 1.0
        stat_rows.append(dict(
            scenario=scenario_label, method_a=m_a, method_b=m_b, metric=metric, n=len(seeds),
            mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
            mean_diff=mean_diff, ci95_low=mean_diff - ci_half, ci95_high=mean_diff + ci_half,
            t_stat=float(t_stat), p_ttest=float(p_t),
            w_stat=float(w_stat), p_wilcoxon=float(p_w),
        ))

    # Holm-Bonferroni correction on p_wilcoxon and p_ttest within scenario
    for p_col, adj_col in [("p_wilcoxon", "p_wilcoxon_holm"), ("p_ttest", "p_ttest_holm")]:
        order = np.argsort([r[p_col] for r in stat_rows])
        m_cnt = len(stat_rows)
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, (m_cnt - rank) * stat_rows[idx][p_col])
            running_max = max(running_max, adj)
            stat_rows[idx][adj_col] = float(running_max)
    return stat_rows


def run_study_2a():
    """Study 2A: 11-controller 10-seed benchmark on Scenario A (N=3, multi-event + ext disturbance)."""
    print("=== Study 2A: 11-Controller Benchmark (Scenario A, 10 seeds) ===", flush=True)
    events = ((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0))
    cfg = scenario_a_cfg(N=3.0, use_gmo=True)
    tasks = []
    for m in ALL_METHODS:
        for idx, sd in enumerate(SEEDS_10):
            dt_step = 0.00025 if idx == 0 else 0.0005
            tasks.append((m, 15.0, events, "a", None, cfg, None, sd, dt_step, [4.0, 8.0, 9.5, 12.0]))

    raw = _run_parallel(tasks)
    by_m = {m: [] for m in ALL_METHODS}
    per_seed_rows = []
    headline_traces = {}
    for m, sd, met, log in raw:
        by_m[m].append(met)
        per_seed_rows.append(dict(method=m, seed=sd, **{k: v for k, v in met.items() if np.isscalar(v)}))
        if log is not None:
            headline_traces[m] = log

    summary_rows = []
    for m in ALL_METHODS:
        agg = agg_metrics(by_m[m])
        agg["method"] = m
        summary_rows.append(agg)
        print(
            f"  {m:32s} | RMSE={agg['rmse_mrad_mean']:7.2f}+-{agg['rmse_mrad_std']:5.2f} mrad | "
            f"EE={agg['rms_ee_mm_mean']:6.2f} mm | TV={agg['tv_tau_mean']:7.2f} | "
            f"sat={agg['sat_pct_mean']:4.1f}% | rec={agg['mean_rec_s_mean']:5.3f}s",
            flush=True
        )

    fields = ["method"] + [k for k in summary_rows[0].keys() if k != "method"]
    with open(os.path.join(OUT_DIR, "study2a_scenarioA_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)
    with open(os.path.join(OUT_DIR, "study2a_per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    np.savez_compressed(
        os.path.join(OUT_DIR, "study2a_seed11_traces.npz"),
        **{f"{m}__{k}": v for m, lg in headline_traces.items() for k, v in lg.items()}
    )
    stats_a = compute_paired_stats(per_seed_rows, "Scenario_A_N3", [
        ("Proposed-DO-adaptive", "Adaptive-CTC-EKF", "rmse_mrad"),
        ("Adaptive-CTC-EKF-GMDO", "Adaptive-CTC-EKF", "rmse_mrad"),
        ("Proposed-DO-adaptive", "Adaptive-CTC-EKF-GMDO", "rmse_mrad"),
        ("Proposed-DO-adaptive", "CTC", "rmse_mrad"),
        ("Proposed-DO-adaptive", "PD+gravity", "rmse_mrad"),
        ("Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "rmse_mrad"),
        ("Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "tv_tau"),
    ])
    return summary_rows, stats_a


def run_study_2b():
    """Study 2B: Direct-Drive NEMA 17 (N=1, tau_max=0.40 Nm, 10 seeds) step payload + disturbance."""
    print("\n=== Study 2B: Direct-Drive NEMA 17 Benchmark (N=1, 10 seeds) ===", flush=True)
    ref_b_dict = dict(qf=np.array([1.0, 0.8]), T1=2.0, tc0=20.0, tc1=25.0, R=0.025, laps=1.0)
    events_b = ((3.5, 0.12, 0.0),)
    cfg = scenario_b_cfg(N=1.0, use_gmo=True)

    tasks = [(m, 8.5, events_b, "b", None, cfg, ref_b_dict, sd, 0.0005, [3.5, 5.5])
             for m in ALL_METHODS for sd in SEEDS_10]
    raw = _run_parallel(tasks)
    by_m = {m: [] for m in ALL_METHODS}
    per_seed_rows = []
    traces_b = {}
    for m, sd, met, log in raw:
        by_m[m].append(met)
        per_seed_rows.append(dict(method=m, seed=sd, **{k: v for k, v in met.items() if np.isscalar(v)}))
        if log is not None:
            traces_b[m] = log

    rows = []
    for m in ALL_METHODS:
        agg = agg_metrics(by_m[m])
        agg["method"] = m
        rows.append(agg)
        print(
            f"  {m:32s} | RMSE={agg['rmse_mrad_mean']:7.2f}+-{agg['rmse_mrad_std']:5.2f} mrad | "
            f"EE={agg['rms_ee_mm_mean']:6.2f} mm | peak_tau={agg['peak_tau_mean']:5.3f} Nm | TV={agg['tv_tau_mean']:6.2f}",
            flush=True
        )

    fields = ["method"] + [k for k in rows[0].keys() if k != "method"]
    with open(os.path.join(OUT_DIR, "study2b_direct_drive_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "study2b_per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)
    np.savez_compressed(
        os.path.join(OUT_DIR, "study2b_seed11_traces.npz"),
        **{f"{m}__{k}": v for m, lg in traces_b.items() for k, v in lg.items()}
    )
    stats_b = compute_paired_stats(per_seed_rows, "Scenario_B_N1", [
        ("Proposed-DO-adaptive", "Adaptive-CTC-EKF", "rmse_mrad"),
        ("Adaptive-CTC-EKF-GMDO", "Adaptive-CTC-EKF", "rmse_mrad"),
        ("Proposed-DO-adaptive", "CTC", "rmse_mrad"),
        ("Proposed-DO-adaptive", "PD+gravity", "rmse_mrad"),
    ])
    return rows, stats_b


def run_study_2c():
    """Study 2C: 2x2 Ablation isolating Observer Phase Lag vs. Torque Saturation (Eq. 11 causality)."""
    print("\n=== Study 2C: Phase-Lag vs. Torque-Saturation 2x2 Ablation (Scenario A, 5 seeds) ===", flush=True)
    events = ((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0))
    conditions = [
        ("PhaseLag+Sat (Nominal)", False, False),
        ("PhaseLag_Only (No Sat)", False, True),
        ("Sat_Only (Zero-Lag DO)", True, False),
        ("Neither (Zero-Lag, No Sat)", True, True),
    ]
    tasks = []
    meta = []
    for m in ["CTC-DO", "Proposed-DO-adaptive"]:
        for label, ideal_do, no_sat in conditions:
            cfg = scenario_a_cfg(N=3.0, use_gmo=True)
            cfg["ideal_do"] = ideal_do
            cfg["no_sat"] = no_sat
            for sd in SEEDS_10[:5]:
                tasks.append((m, 15.0, events, "a", None, cfg, None, sd, 0.0005, [4.0, 8.0, 9.5, 12.0]))
                meta.append((m, label, ideal_do, no_sat, sd))

    raw = _run_parallel(tasks)
    grouped = {}
    for (m, label, ideal_do, no_sat, sd), (_, _, met, _) in zip(meta, raw):
        grouped.setdefault((m, label, ideal_do, no_sat), []).append(met)

    out_rows = []
    for (m, label, ideal_do, no_sat), mets in grouped.items():
        agg = agg_metrics(mets)
        agg["method"] = m
        agg["condition"] = label
        agg["ideal_do"] = ideal_do
        agg["no_sat"] = no_sat
        out_rows.append(agg)
        print(
            f"  {m:22s} | {label:28s} | RMSE={agg['rmse_mrad_mean']:8.2f}+-{agg['rmse_mrad_std']:6.2f} mrad | "
            f"peak_tau={agg['peak_tau_mean']:6.2f} Nm | sat={agg['sat_pct_mean']:5.1f}%",
            flush=True
        )

    fields = ["method", "condition", "ideal_do", "no_sat"] + [
        k for k in out_rows[0].keys() if k not in ("method", "condition", "ideal_do", "no_sat")
    ]
    with open(os.path.join(OUT_DIR, "study2c_sat_vs_lag.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    return out_rows


def run_study_3():
    """Study 3: LPF Pareto sweep + Observer/Sensor Quantization Ablation."""
    print("\n=== Study 3A: Output LPF Time-Constant Sweep (tau_f = 0..40 ms) ===", flush=True)
    events = ((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0))
    def dist_a(t):
        return [0.25, 0.12] if 9.5 <= t <= 10.5 else [0.0, 0.0]
    ref_a = C.PrecomputedRef(T=15.0, Ts=0.001)

    pareto_rows = []
    for bw_label, Kp_val, Kd_val in [("wc20", 400.0, 40.0), ("wc30", 900.0, 60.0)]:
        for tf_ms in [0.0, 2.0, 5.0, 8.0, 12.0, 18.0, 25.0, 35.0, 45.0]:
            sm = []
            for sd in [11, 22, 33]:
                cfg = scenario_a_cfg(N=3.0, use_gmo=True, tau_f=tf_ms / 1000.0)
                cfg["Kp"] = np.array([Kp_val, Kp_val])
                cfg["Kd"] = np.array([Kd_val, Kd_val])
                mode = "Proposed-DO-adaptive" if tf_ms == 0.0 else "Proposed-DO-adaptive-LPF"
                log = C.simulate_2r_controller(mode, T=15.0, events=events, disturbance_fn=dist_a, cfg=cfg, ref=ref_a, seed=sd, dt=0.0005)
                sm.append(C.compute_metrics(log, event_times=[4.0, 8.0, 9.5, 12.0], steady_thresh_rad=0.025))
            agg = agg_metrics(sm)
            agg["bandwidth"] = bw_label
            agg["tau_f_ms"] = tf_ms
            pareto_rows.append(agg)
            print(f"  [{bw_label}] tau_f={tf_ms:4.1f} ms | RMSE={agg['rmse_mrad_mean']:6.2f} mrad | TV={agg['tv_tau_mean']:7.2f} | slew={agg['rms_slew_mean']:6.2f}", flush=True)

    fields = ["bandwidth", "tau_f_ms"] + [k for k in pareto_rows[0].keys() if k not in ("bandwidth", "tau_f_ms")]
    with open(os.path.join(OUT_DIR, "study3a_lpf_pareto.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(pareto_rows)

    print("\n=== Study 3B: Sensor Resolution & Observer Variant Ablation ===", flush=True)
    sensors = [
        ("Ideal (no noise)", 0.0, 0),
        ("12-bit AS5600 I2C (4096 CPR, 2 mrad)", 0.002, 4096),
        ("10-bit AS5600 Analog (1024 CPR, 3 mrad)", 0.003, 1024),
    ]
    abl_rows = []
    for s_label, sig_q, cpr in sensors:
        for use_gmo in (False, True):
            for m in ["CTC-DO", "Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "Proposed-DO-adaptive-LPF-DZ-RL"]:
                sm = []
                for sd in [11, 22, 33]:
                    cfg = scenario_a_cfg(N=3.0, use_gmo=use_gmo)
                    cfg["sigma_q"] = sig_q
                    cfg["cpr"] = cpr
                    log = C.simulate_2r_controller(m, T=15.0, events=events, disturbance_fn=dist_a, cfg=cfg, ref=ref_a, seed=sd, dt=0.0005)
                    sm.append(C.compute_metrics(log, event_times=[4.0, 8.0, 9.5, 12.0], steady_thresh_rad=0.025))
                agg = agg_metrics(sm)
                agg["sensor"] = s_label
                agg["observer"] = "GMO" if use_gmo else "Residual-Eq8"
                agg["method"] = m
                abl_rows.append(agg)
                print(f"  {s_label:38s} | {agg['observer']:12s} | {m:30s} | RMSE={agg['rmse_mrad_mean']:7.2f} | TV={agg['tv_tau_mean']:7.2f}", flush=True)

    fields_b = ["sensor", "observer", "method"] + [k for k in abl_rows[0].keys() if k not in ("sensor", "observer", "method")]
    with open(os.path.join(OUT_DIR, "study3b_sensor_observer_ablation.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields_b)
        w.writeheader()
        w.writerows(abl_rows)


def run_study_4():
    """Study 4: Parametric & Geometry Mismatch Stress Test (10 seeds) + Analytical Frequency-Domain Stability."""
    print("\n=== Study 4A: Off-Center CoM & Friction Shift Stress Test (10 seeds) ===", flush=True)
    events = ((4.0, 0.25, 0.0), (8.0, 0.10, 0.0), (12.0, -0.35, 0.0))

    # Plant has eccentric payload lever arm lp=0.23 m (vs assumed 0.15 m) and 2.5x viscous friction!
    plant_ov = dict(lp=0.23, fv=(0.005, 0.005))
    cfg = scenario_a_cfg(N=3.0, use_gmo=True)

    stress_methods = [
        "CTC", "CTC-DO", "Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF",
        "Proposed-DO-adaptive-LPF-DZ-RL", "Adaptive-CTC-EKF", "Adaptive-CTC-EKF-GMDO"
    ]
    tasks = [(m, 15.0, events, "cyclic", plant_ov, cfg, None, sd, 0.0005, [4.0, 8.0, 12.0])
             for m in stress_methods for sd in SEEDS_10]
    raw = _run_parallel(tasks)
    by_m = {m: [] for m in stress_methods}
    per_seed_rows = []
    traces_s = {}
    for m, sd, met, log in raw:
        by_m[m].append(met)
        per_seed_rows.append(dict(method=m, seed=sd, **{k: v for k, v in met.items() if np.isscalar(v)}))
        if log is not None:
            traces_s[m] = log

    rows = []
    for m in stress_methods:
        agg = agg_metrics(by_m[m])
        agg["method"] = m
        rows.append(agg)
        print(
            f"  {m:32s} | RMSE={agg['rmse_mrad_mean']:7.2f}+-{agg['rmse_mrad_std']:5.2f} | "
            f"EE={agg['rms_ee_mm_mean']:6.2f} mm | TV={agg['tv_tau_mean']:7.2f}",
            flush=True
        )

    fields = ["method"] + [k for k in rows[0].keys() if k != "method"]
    with open(os.path.join(OUT_DIR, "study4a_stress_test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "study4a_per_seed.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)
    np.savez_compressed(
        os.path.join(OUT_DIR, "study4a_seed11_traces.npz"),
        **{f"{m}__{k}": v for m, lg in traces_s.items() for k, v in lg.items()}
    )
    stats_4a = compute_paired_stats(per_seed_rows, "Study_4A_Stress", [
        ("Adaptive-CTC-EKF-GMDO", "Adaptive-CTC-EKF", "rmse_mrad"),
        ("Adaptive-CTC-EKF-GMDO", "Proposed-DO-adaptive", "rmse_mrad"),
        ("Adaptive-CTC-EKF", "Proposed-DO-adaptive", "rmse_mrad"),
    ])

    print("\n=== Study 4B: Frequency-Domain Phase-Margin vs Inertia Ratio rho_M ===", flush=True)
    # Analytical closed-loop margin evaluation for Joint 2 across m_p in [0, 0.50 kg]
    w_grid = np.logspace(-1, 3, 2000)
    s_grid = 1j * w_grid
    th0 = C.K2.TH0
    phi = C.K2.payload_basis()
    qh = np.array([1.0, 0.8])
    M0_h = C.K2.dynth(qh, np.zeros(2), th0)[0] + cfg["Jr"] * np.eye(2)
    omega_o = 18.0
    Kp, Kd = 900.0, 60.0
    Ts = 0.001

    stab_rows = []
    for mp in np.linspace(0.0, 0.50, 21):
        th_t = C.K2.theta_from_plant(mp)
        Mt_h = C.K2.dynth(qh, np.zeros(2), th_t)[0] + cfg["Jr"] * np.eye(2)
        rho_M = float(Mt_h[1, 1] / M0_h[1, 1])

        # Effective inertia ratio in CTC-DO loop: M_eff(s)/M0 = (rho_M*s + omega_o*exp(-s*Ts)*...)/(s+omega_o)
        Q_s = omega_o / (s_grid + omega_o)
        delay = np.exp(-1.5 * Ts * s_grid)
        M_ratio_dob = rho_M * (1.0 - Q_s * np.exp(-Ts * s_grid)) + Q_s
        L_ctc = (Kd * s_grid + Kp) / (s_grid ** 2) * delay / rho_M
        L_dob = (Kd * s_grid + Kp) / (s_grid ** 2) * delay / M_ratio_dob

        # Phase margin at gain crossover (|L| >= 1 -> last crossing < 1)
        def pm_from_L(L):
            mag = np.abs(L)
            idx = np.where((mag[:-1] >= 1.0) & (mag[1:] < 1.0))[0]
            if len(idx) == 0:
                return float("nan"), float("nan")
            k = idx[-1]
            wc_cross = float(w_grid[k])
            ph = float(np.angle(L[k], deg=True))
            return float(180.0 + ph), wc_cross

        pm_ctc, wc_ctc = pm_from_L(L_ctc)
        pm_dob, wc_dob = pm_from_L(L_dob)
        max_dob_lag = float(np.degrees(np.arcsin((rho_M - 1.0) / (rho_M + 1.0)))) if rho_M > 1.0 else 0.0
        stab_rows.append(dict(
            mp_kg=float(mp), rho_M=rho_M, max_dob_lag_deg=max_dob_lag,
            pm_ctc_deg=pm_ctc, wc_ctc=wc_ctc, pm_dob_deg=pm_dob, wc_dob=wc_dob
        ))
    with open(os.path.join(OUT_DIR, "study4b_stability_margins.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stab_rows[0].keys()))
        w.writeheader()
        w.writerows(stab_rows)
    print(f"  Saved {len(stab_rows)} stability margin points (rho_M = 1.00 .. {stab_rows[-1]['rho_M']:.2f}).", flush=True)
    return stats_4a


if __name__ == "__main__":
    t_start = time.time()
    _, stats_a = run_study_2a()
    _, stats_b = run_study_2b()
    run_study_2c()
    run_study_3()
    stats_4a = run_study_4()

    all_stats = stats_a + stats_b + stats_4a
    with open(os.path.join(OUT_DIR, "study_stats_tests.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_stats[0].keys()))
        w.writeheader()
        w.writerows(all_stats)
    print("\n=== Statistical Tests (Holm-Bonferroni corrected) ===")
    for r in all_stats:
        print(
            f"  [{r['scenario']:14s}] {r['method_a']} vs {r['method_b']} ({r['metric']}): "
            f"diff={r['mean_diff']:+.3f} 95%CI[{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] | "
            f"p_W_holm={r['p_wilcoxon_holm']:.4g} | p_t_holm={r['p_ttest_holm']:.4g}",
            flush=True
        )
    print(f"\nALL STUDIES COMPLETED in {time.time() - t_start:.1f} s.", flush=True)
