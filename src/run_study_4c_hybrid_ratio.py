import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
Study 4C (rev4): effective residual inertia ratio seen by the GMDO inside the EKF-GMDO hybrid.
rho_res(t) = M22_true(m_p(t)) / M22_hat(m_hat(t)); then Eq.(10)-(11) lag and phase margin with rho_res
instead of rho_M, using the same loop model as Study 4B (Kp=900, Kd=60, omega_o=18, 1.5 ms delay).
"""
import os, sys, csv, json
import numpy as np
sys.path.insert(0, _os.path.join(_REPO, "src"))
import controllers as C
import run_all_studies as R
K2 = C.K2
cfg = R.scenario_a_cfg(N=3.0)
Jr = cfg["Jr"]; qh = np.array([1.0, 0.8])
def m22(th): return K2.dynth(qh, np.zeros(2), th)[0][1, 1] + Jr
M0 = m22(K2.TH0)
phi = K2.payload_basis()
w = np.logspace(-1, 3, 6000); s = 1j * w; Ts = 1e-3
def pm(rho, wo=18.0):
    Q = wo / (s + wo); Mr = rho * (1 - Q * np.exp(-Ts * s)) + Q
    L = (60 * s + 900) / s**2 * np.exp(-1.5 * Ts * s) / Mr
    mag = np.abs(L); idx = np.where((mag[:-1] >= 1) & (mag[1:] < 1))[0]; k = idx[-1]
    ph = np.angle(L[k], deg=True); ph = ph - 360 if ph > 0 else ph
    return 180 + ph, w[k]
out = {}
for tag, f, G in [("ScenarioA", _os.path.join(_REPO, "results") + "/study2a_seed11_traces.npz", K2.PAYLOAD_GEOM), ("Study4A", _os.path.join(_REPO, "results") + "/study4a_seed11_traces.npz", dict(K2.PAYLOAD_GEOM, lp=0.23))]:
    d = np.load(f, allow_pickle=True)
    for m in ["Adaptive-CTC-EKF", "Adaptive-CTC-EKF-GMDO"]:
        if m + "__mhat" not in d: continue
        t = d[m + "__t"]; mp = d[m + "__mp"]; mh = d[m + "__mhat"]
        rho_true = np.array([m22(K2.theta_from_plant(x, g=G)) for x in mp[::20]]) / M0
        rho_res = np.array([m22(K2.theta_from_plant(x, g=G)) / m22(K2.TH0 + y * phi) for x, y in zip(mp[::20], mh[::20])])
        tt = t[::20]
        # exclude 0.5 s after each event (EKF convergence transient)
        ev = [4.0, 8.0, 12.0]; mask = np.ones_like(tt, bool)
        for e in ev: mask &= ~((tt >= e) & (tt < e + 0.5))
        r = dict(rho_true_max=float(rho_true.max()),
                 rho_res_median=float(np.median(rho_res[mask])),
                 rho_res_p95=float(np.percentile(rho_res[mask], 95)),
                 rho_res_p05=float(np.percentile(rho_res[mask], 5)),
                 mhat_final_err_g=float(1000 * np.median(np.abs(mh[::20] - mp[::20])[mask])))
        out[f"{tag}/{m}"] = r
        print(tag, m, {k: round(v, 3) for k, v in r.items()})
rows = []
for rho in [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 6.5, 9.47, 15.78]:
    p, wc = pm(rho)
    lag = np.degrees(np.arctan(rho * wc / 18) - np.arctan(wc / 18))
    rows.append(dict(rho=rho, pm_deg=float(p), wgc=float(wc), lag_at_gc_deg=float(lag)))
    print(f"rho={rho:5.2f} PM={p:6.2f} deg wgc={wc:5.1f} lag@gc={lag:5.1f}")
json.dump(dict(traces=out, margins=rows), open(_os.path.join(_REPO, "results", "study4c_hybrid_effective_ratio.json"), "w"), indent=2)
