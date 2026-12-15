import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
run_study_2e_ideal_sweep.py - Study 2E (rev3 self-review addition).

Eq. (10) predicts the DO phase lag at crossover persists until omega_o >> rho_M * omega_c
(~280-470 rad/s for rho_M = 9.5-15.8, omega_c = 30 rad/s). The 12-bit sweep in Study 2D
(18..200 rad/s) therefore cannot by itself separate phase lag from encoder-noise saturation.
This study repeats the sweep with an IDEAL sensor (sigma_q = 0, no quantization) and extends
omega_o to 500 rad/s. Deterministic plant + ideal sensor -> one run per point.
"""
import os
import sys
import csv

sys.path.insert(0, _os.path.join(_REPO, "src"))
import run_all_studies as R

OUT = os.path.join(R.OUT_DIR, "study2e_ideal_sensor_omega_sweep.csv")

if __name__ == "__main__":
    events = ((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0))
    omegas = [18.0, 50.0, 120.0, 200.0, 350.0, 500.0]
    tasks, meta = [], []
    for m in ["CTC-DO", "Proposed-DO-adaptive"]:
        for wo in omegas:
            cfg = R.scenario_a_cfg(N=3.0, use_gmo=True)
            cfg["omega_o"] = wo
            cfg["sigma_q"] = 0.0
            cfg["cpr"] = 0
            tasks.append((m, 15.0, events, "a", None, cfg, None, 11, 0.0005, [4.0, 8.0, 9.5, 12.0]))
            meta.append((m, wo))
    raw = R._run_parallel(tasks)
    rows = []
    for (m, wo), (_, _, met, _) in zip(meta, raw):
        rows.append(dict(method=m, omega_o=wo, rmse_mrad=met["rmse_mrad"], rms_ee_mm=met["rms_ee_mm"],
                         peak_tau=met["peak_tau"], tv_tau=met["tv_tau"], sat_pct=met["sat_pct"]))
        print(f"{m:22s} wo={wo:5.0f} RMSE={met['rmse_mrad']:9.2f} mrad sat={met['sat_pct']:5.1f}% TV={met['tv_tau']:7.1f}", flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", OUT)
