import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""Study 2D extension (rev3): 12-bit quantized CTC-DO / Proposed at omega_o = 350, 500 rad/s (5 seeds)."""
import os, sys, csv
sys.path.insert(0, _os.path.join(_REPO, "src"))
import run_all_studies as R
if __name__ == "__main__":
    events = ((4.0, 0.20, 0.0), (8.0, 0.15, 0.0), (12.0, -0.35, 0.0))
    tasks, meta = [], []
    for m in ["CTC-DO", "Proposed-DO-adaptive"]:
        for wo in [350.0, 500.0]:
            cfg = R.scenario_a_cfg(N=3.0, use_gmo=True); cfg["omega_o"] = wo
            for sd in R.SEEDS_10[:5]:
                tasks.append((m, 15.0, events, "a", None, cfg, None, sd, 0.0005, [4.0, 8.0, 9.5, 12.0])); meta.append((m, wo))
    raw = R._run_parallel(tasks)
    g = {}
    for k, (_, _, met, _) in zip(meta, raw): g.setdefault(k, []).append(met)
    rows = []
    for (m, wo), mets in g.items():
        a = R.agg_metrics(mets); a["method"] = m; a["omega_o"] = wo; rows.append(a)
        print(f"{m:22s} wo={wo:5.0f} RMSE={a['rmse_mrad_mean']:8.2f}+-{a['rmse_mrad_std']:6.2f} sat={a['sat_pct_mean']:5.1f}%", flush=True)
    fields = ["method", "omega_o"] + [k for k in rows[0] if k not in ("method", "omega_o")]
    with open(os.path.join(R.OUT_DIR, "study2d_omega_o_sweep_ext.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
