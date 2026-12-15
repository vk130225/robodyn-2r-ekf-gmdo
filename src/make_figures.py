import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
"""
make_figures.py - Generate all 7 publication-grade figures (300 DPI) for the
Engineered Science Q1 journal manuscript from verified study outputs and hardware media.
"""

import os
import sys
import csv
import json

_env_root = os.path.dirname(sys.executable)
for _sub in ("Library\\bin", "DLLs"):
    _p = os.path.join(_env_root, _sub)
    if os.path.isdir(_p):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_p)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

sys.path.insert(0, _os.path.join(_REPO, "src"))
sys.path.insert(0, _os.path.join(_REPO, "app"))
import kin2r_core as K2

RES_DIR = _os.path.join(_REPO, "results")
FIG_DIR = _os.path.join(_REPO, "figures")
MEDIA_DIR = _os.path.join(_REPO, "assets", "team1_media")
RD_DIR = _os.path.join(_REPO, "recurdyn_validation")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})

PALETTE = {
    "PD+gravity": "#64748B",
    "Original-CTC": "#DC2626",
    "CTC": "#F97316",
    "CTC-fixed-comp": "#EAB308",
    "CTC-DO": "#B45309",
    "Proposed-DO-adaptive": "#2563EB",
    "Proposed-DO-adaptive-LPF": "#0284C7",
    "Proposed-DO-adaptive-LPF-DZ": "#7C3AED",
    "Proposed-DO-adaptive-LPF-DZ-RL": "#9333EA",
    "Adaptive-CTC-EKF": "#059669",
    "Adaptive-CTC-EKF-GMDO": "#0D9488",
}

SHORT_LABELS = {
    "PD+gravity": "PD+Gravity",
    "Original-CTC": "Original-CTC",
    "CTC": "Nominal CTC",
    "CTC-fixed-comp": "CTC-Fixed-50%",
    "CTC-DO": "CTC-DO",
    "Proposed-DO-adaptive": "DO-Adapt (Unfilt.)",
    "Proposed-DO-adaptive-LPF": "DO-Adapt+LPF",
    "Proposed-DO-adaptive-LPF-DZ": "DO-Adapt+LPF+DZ",
    "Proposed-DO-adaptive-LPF-DZ-RL": "DO-Adapt+LPF+DZ+RL",
    "Adaptive-CTC-EKF": "Adaptive CTC+EKF",
    "Adaptive-CTC-EKF-GMDO": "EKF+GMDO Hybrid",
}


def read_csv_dicts(path):
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def make_fig1_hardware_architecture():
    """Fig. 1: CAD virtual assembly, physical 2R dual-NEMA-17 prototype, live GUI sync, and dual-domain architecture."""
    fig = plt.figure(figsize=(13.5, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.95], hspace=0.22, wspace=0.14,
                          left=0.03, right=0.98, top=0.95, bottom=0.04)

    # (a) CAD assembly
    ax_a = fig.add_subplot(gs[0, 0])
    im_cad = Image.open(os.path.join(MEDIA_DIR, "image1.jpg"))
    ax_a.imshow(im_cad)
    ax_a.set_title("(a) Fusion 360 4-Body CAD Model", color="#0F2744", pad=6)
    ax_a.axis("off")

    # (b) Physical prototype with gamepad & payload platform
    ax_b = fig.add_subplot(gs[0, 1])
    im_hw = Image.open(os.path.join(MEDIA_DIR, "image18.png"))
    ax_b.imshow(im_hw)
    ax_b.set_title("(b) Dual NEMA 17 Physical Prototype & Payload Tray", color="#0F2744", pad=6)
    ax_b.axis("off")

    # (c) Physical prototype open-loop bench sync
    ax_c = fig.add_subplot(gs[0, 2])
    im_live = Image.open(os.path.join(MEDIA_DIR, "image20.png"))
    ax_c.imshow(im_live)
    ax_c.set_title("(c) Physical Prototype Open-Loop Trajectory Bench", color="#0F2744", pad=6)
    ax_c.axis("off")

    # (d) Block diagram spanning bottom row
    ax_d = fig.add_subplot(gs[1, :])
    ax_d.set_xlim(0, 100)
    ax_d.set_ylim(0, 36)
    ax_d.axis("off")
    ax_d.set_title("(d) Three-Tier Verification: Physical Open-Loop Prototype, RecurDyn 2026 & MATLAB/Simulink", color="#0F2744", pad=4)

    def box(x, y, w, h, title, sub, fc="#F8FAFC", ec="#1E3A8A", tc="#0F2744"):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                   facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax_d.add_patch(r)
        ax_d.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
        ax_d.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.6, color="#334155")

    def arrow(x1, y1, x2, y2, lbl="", col="#334155", rad=0.0):
        ax_d.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4,
                                      connectionstyle=f"arc3,rad={rad}"))
        if lbl:
            ax_d.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.4, lbl, ha="center", va="bottom", fontsize=7.3, color=col, fontweight="bold")

    box(1, 19, 16, 11, "Quintic & Circle Ref.", "q_r, dq_r, ddq_r\nAnalytic IK + J^-1", fc="#EFF6FF", ec="#2563EB")
    box(21, 21, 20, 11, "Reactive DO + Adaptive", "Nominal CTC + GMDO d_hat\n+ tau_rob LPF (25 ms) + DZ/RL", fc="#EEF2FF", ec="#4F46E5")
    box(21, 5, 20, 11, "7-State EKF / Hybrid", "x = [q, dq, m_p, d] + GMDO\nNIS Gate + Scheduled wc", fc="#ECFDF5", ec="#059669")
    box(52, 13, 20, 14, "2R CAD / RecurDyn Plant", "4-Body M(q), C, G, F\nNEMA 17 Sat. (N*0.40 Nm)\n12-bit / 10-bit Encoder", fc="#FFF7ED", ec="#C2410C")
    box(80, 13, 19, 14, "MATLAB & Hardware Bench", "Simulink R2026a (.slx)\nMATLAB RK4 Cross-Solver\nArduino Nano Open-Loop", fc="#F8FAFC", ec="#0F2744")

    arrow(17.7, 25.5, 20.3, 26.5)
    arrow(17.7, 22.0, 20.3, 11.5)
    arrow(41.7, 26.5, 51.3, 22.5, "tau_cmd (Sim)")
    ax_d.annotate("", xy=(51.3, 17.0), xytext=(41.7, 10.5),
                  arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.4))
    ax_d.text(46.0, 15.2, "tau_cmd (EKF)", ha="center", va="bottom", fontsize=7.3, color="#334155", fontweight="bold")
    arrow(72.7, 20.0, 79.3, 20.0, "T / P-S-E-M")
    arrow(62.0, 12.2, 31.0, 4.2, "", col="#64748B", rad=-0.12)
    ax_d.text(46.5, 1.8, "Measured q_m (12-bit / 10-bit AS5600 feedback)", ha="center", fontsize=7.5, color="#475569", style="italic")

    fig.savefig(os.path.join(FIG_DIR, "fig1_system_hardware.png"), dpi=300)
    plt.close(fig)


def make_fig2_plant_validation():
    """Fig. 2: Cross-platform plant verification (RecurDyn 2026 vs Euler-Lagrange Python/MATLAB)."""
    fd = np.genfromtxt(os.path.join(RD_DIR, "recurdyn_q1_fd.csv"), delimiter=",", names=True)
    idd = np.genfromtxt(os.path.join(RD_DIR, "recurdyn_q2_id.csv"), delimiter=",", names=True)

    # Integrate exact Python Euler-Lagrange free-fall (tau=0, 200g payload, q0=[0,0]) for 2.2 s
    dt = 0.0005
    t_sim = np.arange(0, 2.2 + dt, dt)
    th_200 = K2.theta_from_plant(0.20)
    q = np.zeros(2)
    qd = np.zeros(2)
    Q_fd = np.zeros((len(t_sim), 2))
    for k in range(len(t_sim)):
        Q_fd[k] = q
        def f_fd(qq, qqd):
            M, Cq, Gv, _ = K2.dynth(qq, qqd, th_200)   # RecurDyn model has zero viscous friction
            return np.linalg.solve(M, -Cq - Gv)
        k1v = f_fd(q, qd); k1x = qd
        k2v = f_fd(q + 0.5 * dt * k1x, qd + 0.5 * dt * k1v); k2x = qd + 0.5 * dt * k1v
        k3v = f_fd(q + 0.5 * dt * k2x, qd + 0.5 * dt * k2v); k3x = qd + 0.5 * dt * k2v
        k4v = f_fd(q + dt * k3x, qd + dt * k3v); k4x = qd + dt * k3v
        q = q + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        qd = qd + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

    # Inverse dynamics from RecurDyn trajectory (Pos1_Relative in deg; Vel/Acc in rad/s, rad/s^2)
    tau_el = np.zeros((len(idd["t"]), 2))
    for k in range(len(idd["t"])):
        qk = np.deg2rad([idd["q1"][k], idd["q2"][k]])
        dqk = np.array([idd["qd1"][k], idd["qd2"][k]])
        ddqk = np.array([idd["qdd1"][k], idd["qdd2"][k]])
        M, Cq, Gv, _ = K2.dynth(qk, dqk, th_200)
        tau_el[k] = M @ ddqk + Cq + Gv

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.14, wspace=0.25)

    # (a) Q1 Free Fall
    ax = axes[0]
    m_fd = fd["t"] <= 2.2
    ax.plot(t_sim, np.rad2deg(Q_fd[:, 0]), color="#2563EB", lw=1.8, label="EL Python J1")
    ax.plot(t_sim, np.rad2deg(Q_fd[:, 1]), color="#059669", lw=1.8, label="EL Python J2")
    ax.plot(fd["t"][m_fd][::4], fd["q1"][m_fd][::4], "o", ms=3.5, mfc="none", mec="#DC2626", label="RecurDyn J1")
    ax.plot(fd["t"][m_fd][::4], fd["q2"][m_fd][::4], "s", ms=3.5, mfc="none", mec="#D97706", label="RecurDyn J2")
    ax.set_title("(a) Free Fall Forward Dynamics (200 g)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Joint Angle (deg)")
    ax.grid(True, alpha=0.3); ax.legend(loc="best", fontsize=7.5)

    # (b) Q2 Inverse Dynamics Driving Torque
    ax = axes[1]
    ax.plot(idd["t"], tau_el[:, 0], color="#2563EB", lw=1.8, label="EL J1 Torque")
    ax.plot(idd["t"], tau_el[:, 1], color="#059669", lw=1.8, label="EL J2 Torque")
    ax.plot(idd["t"][::16], idd["tau1"][::16], "o", ms=3.5, mfc="none", mec="#DC2626", label="RecurDyn J1")
    ax.plot(idd["t"][::16], idd["tau2"][::16], "s", ms=3.5, mfc="none", mec="#D97706", label="RecurDyn J2")
    ax.set_title("(b) Inverse Dynamics Driving Torque (200 g)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Driving Torque (N m)")
    ax.grid(True, alpha=0.3); ax.legend(loc="best", fontsize=7.5)

    # (c) Torque residual
    ax = axes[2]
    err1 = 1e3 * (tau_el[:, 0] - idd["tau1"])
    err2 = 1e3 * (tau_el[:, 1] - idd["tau2"])
    ax.plot(idd["t"], err1, color="#2563EB", lw=1.3, label=f"J1 Residual (max {np.max(np.abs(err1)):.3f} mN m)")
    ax.plot(idd["t"], err2, color="#059669", lw=1.3, label=f"J2 Residual (max {np.max(np.abs(err2)):.3f} mN m)")
    ax.set_title("(c) EL vs. RecurDyn 2026 Torque Residual")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Torque Residual (mN m)")
    ax.grid(True, alpha=0.3); ax.legend(loc="best", fontsize=7.5)

    fig.savefig(os.path.join(FIG_DIR, "fig2_plant_validation.png"), dpi=300)
    plt.close(fig)


def make_fig3_scenarioA_tracking():
    """Fig. 3: Scenario A 10-controller tracking benchmark (EE error, J2 zoom, circle, 5-seed bar chart)."""
    z = np.load(os.path.join(RES_DIR, "study2a_seed11_traces.npz"))
    rows = read_csv_dicts(os.path.join(RES_DIR, "study2a_scenarioA_summary.csv"))

    show_methods = [
        "Original-CTC", "CTC", "CTC-DO", "PD+gravity",
        "Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF",
        "Proposed-DO-adaptive-LPF-DZ-RL", "Adaptive-CTC-EKF"
    ]

    fig = plt.figure(figsize=(13.8, 8.8), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.32, left=0.065, right=0.98, top=0.94, bottom=0.08)

    # (a) Log EE tracking error
    ax1 = fig.add_subplot(gs[0, 0])
    for m in show_methods:
        t = z[f"{m}__t"]
        ee_mm = np.maximum(1e3 * np.linalg.norm(z[f"{m}__x"] - z[f"{m}__xref"], axis=1), 0.05)
        lw = 2.0 if m.startswith("Proposed") or m == "Adaptive-CTC-EKF" else 1.2
        ls = "--" if m in ("Original-CTC", "CTC-DO", "PD+gravity") else "-"
        ax1.plot(t, ee_mm, color=PALETTE[m], lw=lw, ls=ls, label=SHORT_LABELS[m])
    for tev, txt, yy in [(4.0, "+200 g", 500), (8.0, "+150 g", 500), (9.5, "d_ext", 320), (12.0, "-350 g", 500)]:
        ax1.axvline(tev, color="#94A3B8", ls=":", lw=1.0)
        ax1.text(tev + 0.12, yy, txt, fontsize=7.5, color="#0F2744", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    ax1.set_yscale("log"); ax1.set_xlim(0, 15); ax1.set_ylim(0.08, 850)
    ax1.set_title("(a) End-Effector Position Error (Log Scale, Scenario A)")
    ax1.set_xlabel("Time (s)"); ax1.set_ylabel("EE Error (mm)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", ncol=2, fontsize=7.0, framealpha=0.92)

    # (b) Joint 2 tracking zoom across +150g + d_ext + release (t=7.5..13.5 s)
    ax2 = fig.add_subplot(gs[0, 1])
    for m in ["PD+gravity", "CTC", "Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "Proposed-DO-adaptive-LPF-DZ-RL", "Adaptive-CTC-EKF"]:
        t = z[f"{m}__t"]
        mask = (t >= 7.5) & (t <= 13.5)
        e2 = 1e3 * (z[f"{m}__q"][mask, 1] - z[f"{m}__qref"][mask, 1])
        lw = 1.8 if m.startswith("Proposed") or m == "Adaptive-CTC-EKF" else 1.2
        ax2.plot(t[mask], e2, color=PALETTE[m], lw=lw, label=SHORT_LABELS[m])
    ax2.axvspan(9.5, 10.5, color="#FEE2E2", alpha=0.55, label="Ext. dist. (9.5-10.5 s)")
    ax2.axvline(8.0, color="#64748B", ls=":", lw=1.0)
    ax2.axvline(12.0, color="#64748B", ls=":", lw=1.0)
    ax2.set_xlim(7.5, 13.5); ax2.set_ylim(-250, 250)
    ax2.set_title("(b) Joint-2 Error Under Mid-Circle Load (+150 g), Disturbance & Release")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Joint-2 Error (mrad)")
    ax2.grid(True, alpha=0.3); ax2.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    # (c) Cartesian circle path (t=5..13 s)
    ax3 = fig.add_subplot(gs[1, 0])
    t_ref = z["Adaptive-CTC-EKF__t"]
    mc = (t_ref >= 5.0) & (t_ref <= 13.0)
    xref = 1e3 * z["Adaptive-CTC-EKF__xref"][mc]
    ax3.plot(xref[:, 0], xref[:, 1], "k--", lw=1.8, label="Reference Circle")
    for m in ["CTC", "PD+gravity", "Proposed-DO-adaptive-LPF", "Adaptive-CTC-EKF"]:
        t = z[f"{m}__t"]
        mm = (t >= 5.0) & (t <= 13.0)
        x = 1e3 * z[f"{m}__x"][mm]
        ax3.plot(x[:, 0], x[:, 1], color=PALETTE[m], lw=1.4, label=SHORT_LABELS[m])
    ax3.set_aspect("equal", "box")
    ax3.set_title("(c) 2-Lap Cartesian Circle Tracking (t = 5-13 s)")
    ax3.set_xlabel("x (mm)"); ax3.set_ylabel("y (mm)")
    ax3.grid(True, alpha=0.3); ax3.legend(loc="best", fontsize=7.5)

    # (d) 5-seed bar comparison across all 10 methods
    ax4 = fig.add_subplot(gs[1, 1])
    names = [SHORT_LABELS[r["method"]] for r in rows]
    means = [float(r["rmse_mrad_mean"]) for r in rows]
    stds = [float(r["rmse_mrad_std"]) for r in rows]
    cols = [PALETTE[r["method"]] for r in rows]
    y_pos = np.arange(len(names))
    ax4.barh(y_pos, means, xerr=stds, color=cols, alpha=0.88, capsize=3)
    ax4.set_yticks(y_pos); ax4.set_yticklabels(names, fontsize=8.0)
    ax4.invert_yaxis()
    ax4.set_xscale("log")
    ax4.set_xlim(5.0, 4200.0)
    ax4.set_title("(d) 10-Seed Joint Tracking RMSE (Mean +/- SD, Log Scale)")
    ax4.set_xlabel("Joint-Space RMSE (mrad)")
    ax4.grid(True, axis="x", which="both", alpha=0.3)
    for yp, mn, sd in zip(y_pos, means, stds):
        ax4.text(max(mn + sd, mn) * 1.16, yp, f"{mn:.1f}", va="center", fontsize=7.5, fontweight="bold")

    fig.savefig(os.path.join(FIG_DIR, "fig3_scenarioA_tracking.png"), dpi=300)
    plt.close(fig)


def make_fig4_smoothness_pareto():
    """Fig. 4: Torque smoothness, observer residual, adaptive gain evolution, and LPF Pareto curve."""
    z = np.load(os.path.join(RES_DIR, "study2a_seed11_traces.npz"))
    rows = read_csv_dicts(os.path.join(RES_DIR, "study2a_scenarioA_summary.csv"))
    pareto = read_csv_dicts(os.path.join(RES_DIR, "study3a_lpf_pareto.csv"))

    fig = plt.figure(figsize=(14.0, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.28, left=0.145, right=0.965, top=0.94, bottom=0.08)

    # (a) Torque TV bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    names = [SHORT_LABELS[r["method"]] for r in rows]
    tvs = [float(r["tv_tau_mean"]) for r in rows]
    tv_s = [float(r["tv_tau_std"]) for r in rows]
    cols = [PALETTE[r["method"]] for r in rows]
    yp = np.arange(len(names))
    ax1.barh(yp, tvs, xerr=tv_s, color=cols, alpha=0.88, capsize=3)
    ax1.set_yticks(yp); ax1.set_yticklabels(names, fontsize=8.0); ax1.invert_yaxis()
    ax1.set_title("(a) Control Smoothness: Torque Total Variation (TV)")
    ax1.set_xlabel("Torque Total Variation TV(tau) (N m)")
    ax1.grid(True, axis="x", alpha=0.3)

    # (b) Torque zoom around disturbance (t=9.2..11.0 s) on Joint 1
    ax2 = fig.add_subplot(gs[0, 1])
    for m in ["Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "Proposed-DO-adaptive-LPF-DZ-RL", "Adaptive-CTC-EKF"]:
        t = z[f"{m}__t"]
        mask = (t >= 9.2) & (t <= 11.0)
        ax2.plot(t[mask], z[f"{m}__tau"][mask, 0], color=PALETTE[m], lw=1.3, label=SHORT_LABELS[m])
    ax2.axvspan(9.5, 10.5, color="#FEE2E2", alpha=0.45)
    ax2.set_title("(b) Joint-1 Torque Waveform During External Disturbance")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Joint-1 Torque (N m)")
    ax2.grid(True, alpha=0.3); ax2.legend(loc="best", fontsize=7.5)

    # (c) Observer residual & adaptive gain rho(t)
    ax3 = fig.add_subplot(gs[1, 0])
    for m, ls in [("Proposed-DO-adaptive", "-"), ("Proposed-DO-adaptive-LPF", "--"), ("Proposed-DO-adaptive-LPF-DZ-RL", ":")]:
        t = z[f"{m}__t"]
        ax3.plot(t, z[f"{m}__rho"][:, 0], color=PALETTE[m], ls=ls, lw=1.6, label=f"rho_1 ({SHORT_LABELS[m]})")
    ax3_r = ax3.twinx()
    t_lpf = z["Proposed-DO-adaptive-LPF__t"]
    ax3_r.plot(t_lpf, z["Proposed-DO-adaptive-LPF__dh"][:, 0], color="#475569", lw=1.0, alpha=0.65, label="GMDO d_hat_1")
    ax3.set_title("(c) Adaptive Gain rho_1 & GMDO Residual d_hat_1 Evolution")
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("Adaptive Gain rho_1 (N m)")
    ax3_r.set_ylabel("Observer Estimate d_hat_1 (N m)", color="#475569")
    ax3.grid(True, alpha=0.3)
    h1, l1 = ax3.get_legend_handles_labels(); h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2)

    # (d) Study 3A Pareto curve
    ax4 = fig.add_subplot(gs[1, 1])
    for bw, col, mk in [("wc20", "#DC2626", "o"), ("wc30", "#2563EB", "s")]:
        sub = [r for r in pareto if r["bandwidth"] == bw]
        tv_p = [float(r["tv_tau_mean"]) for r in sub]
        rm_p = [float(r["rmse_mrad_mean"]) for r in sub]
        tfs = [float(r["tau_f_ms"]) for r in sub]
        ax4.plot(tv_p, rm_p, color=col, marker=mk, lw=1.8, label=f"CTC BW = {bw[2:]} rad/s")
        for x, y, tf in zip(tv_p, rm_p, tfs):
            if tf in (0.0, 8.0, 18.0, 25.0, 45.0):
                if bw == "wc30" and tf == 25.0:
                    off = (-14, -13)
                elif bw == "wc30" and tf == 18.0:
                    off = (2, 10)
                elif bw == "wc20" and tf == 25.0:
                    off = (4, 6)
                else:
                    off = (4, 4)
                ax4.annotate(f"{tf:.0f} ms", (x, y), textcoords="offset points", xytext=off, fontsize=7.2, color=col, fontweight="bold")
    ax4.set_title("(d) LPF Pareto Trade-off: Tracking RMSE vs. Torque TV")
    ax4.set_xlabel("Torque Total Variation TV(tau) (N m)"); ax4.set_ylabel("Joint RMSE (mrad)")
    ax4.grid(True, alpha=0.3); ax4.legend(loc="upper right", fontsize=8.0)

    fig.savefig(os.path.join(FIG_DIR, "fig4_smoothness_observer.png"), dpi=300)
    plt.close(fig)


def make_fig5_directdrive_stability():
    """Fig. 5: Direct-drive N=1 benchmark, DOB phase-margin vs rho_M, and sensor/observer ablation."""
    zb = np.load(os.path.join(RES_DIR, "study2b_seed11_traces.npz"))
    stab = read_csv_dicts(os.path.join(RES_DIR, "study4b_stability_margins.csv"))
    abl = read_csv_dicts(os.path.join(RES_DIR, "study3b_sensor_observer_ablation.csv"))

    fig = plt.figure(figsize=(13.5, 4.3), dpi=300)
    gs = fig.add_gridspec(1, 3, wspace=0.28, left=0.055, right=0.985, top=0.86, bottom=0.16)

    # (a) Direct drive N=1 Joint 2 error after 120 g step at 3.5s + dist at 5.5..6.5s
    ax1 = fig.add_subplot(gs[0, 0])
    for m in ["CTC", "CTC-DO", "Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "Adaptive-CTC-EKF", "Adaptive-CTC-EKF-GMDO"]:
        t = zb[f"{m}__t"]
        mk = (t >= 2.5) & (t <= 8.5)
        e2 = 1e3 * (zb[f"{m}__q"][mk, 1] - zb[f"{m}__qref"][mk, 1])
        ax1.plot(t[mk], e2, color=PALETTE[m], lw=1.5, label=SHORT_LABELS[m])
    ax1.axvline(3.5, color="#64748B", ls=":", lw=1.0)
    ax1.axvspan(5.5, 6.5, color="#FEE2E2", alpha=0.45)
    ax1.set_ylim(-600, 600)
    ax1.set_title("(a) Direct Drive (N=1, 0.40 Nm): 120 g Step + Dist.")
    ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Joint-2 Error (mrad)")
    ax1.grid(True, alpha=0.3); ax1.legend(loc="lower right", fontsize=6.8)

    # (b) Analytical phase margin & DOB lag vs inertia ratio rho_M
    ax2 = fig.add_subplot(gs[0, 1])
    rho_m = [float(r["rho_M"]) for r in stab]
    pm_ctc = [float(r["pm_ctc_deg"]) for r in stab]
    pm_dob = [float(r["pm_dob_deg"]) - 360.0 if float(r["pm_dob_deg"]) > 180.0 else float(r["pm_dob_deg"]) for r in stab]
    lag_dob_gc = [float(r["dob_lag_at_gc_deg"]) for r in stab]
    lag_dob_max = [float(r["max_dob_lag_deg"]) for r in stab]
    ax2.plot(rho_m, pm_ctc, color="#F97316", lw=1.8, label="Nominal CTC PM (deg)")
    ax2.plot(rho_m, pm_dob, color="#B45309", lw=1.8, label="CTC+DO PM (deg)")
    ax2.plot(rho_m, lag_dob_gc, color="#2563EB", ls="-", lw=1.5, label="DOB Lag @ Crossover")
    ax2.plot(rho_m, lag_dob_max, color="#60A5FA", ls="--", lw=1.3, label="Peak DOB Lag (Eq. 11)")
    ax2.axhline(0, color="#DC2626", ls=":", lw=1.1)
    ax2.set_ylim(-35, 80)
    ax2.set_title("(b) Analytical Phase Margin vs. Inertia Ratio")
    ax2.set_xlabel("Inertia Mismatch Ratio  M22,true / M22,0"); ax2.set_ylabel("Angle (deg)")
    ax2.grid(True, alpha=0.3); ax2.legend(loc="best", fontsize=6.6)

    # (c) Sensor quantization & observer ablation
    ax3 = fig.add_subplot(gs[0, 2])
    sensors_short = ["Ideal (no noise)", "12-bit AS5600 I2C (4096 CPR, 2 mrad)", "10-bit AS5600 Analog (1024 CPR, 3 mrad)"]
    x_labels = ["Ideal", "12-bit AS5600\n(4096 CPR)", "10-bit AS5600\n(1024 CPR)"]
    x = np.arange(3)
    w = 0.20
    combos = [
        ("Residual-Eq6", "Proposed-DO-adaptive-LPF", "Eq(6) + LPF", "#94A3B8"),
        ("GMO", "Proposed-DO-adaptive", "GMO (Unfilt.)", "#2563EB"),
        ("GMO", "Proposed-DO-adaptive-LPF", "GMO + LPF", "#0284C7"),
        ("GMO", "Proposed-DO-adaptive-LPF-DZ-RL", "GMO + LPF+DZ+RL", "#7C3AED"),
    ]
    for j, (obs, meth, lbl, col) in enumerate(combos):
        vals = []
        for s in sensors_short:
            match = [r for r in abl if r["sensor"] == s and r["observer"] == obs and r["method"] == meth]
            v = float(match[0]["rmse_mrad_mean"]) if match else np.nan
            vals.append(min(v, 500.0) if np.isfinite(v) else 500.0)
        ax3.bar(x + (j - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax3.set_xticks(x); ax3.set_xticklabels(x_labels)
    ax3.set_yscale("log")
    ax3.set_title("(c) Encoder Quantization & Observer Ablation")
    ax3.set_ylabel("Joint RMSE (mrad, log)")
    ax3.grid(True, axis="y", which="both", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=6.8)

    fig.savefig(os.path.join(FIG_DIR, "fig5_directdrive_stability.png"), dpi=300)
    plt.close(fig)


def make_fig6_stress_test():
    """Fig. 6: Study 4A eccentric payload lever arm (lp=0.23m vs 0.15m) + 2.5x friction + cyclic disturbance."""
    zs = np.load(os.path.join(RES_DIR, "study4a_seed11_traces.npz"))
    rows = read_csv_dicts(os.path.join(RES_DIR, "study4a_stress_test.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.24)

    ax1 = axes[0]
    for m in ["CTC", "Proposed-DO-adaptive", "Proposed-DO-adaptive-LPF", "Proposed-DO-adaptive-LPF-DZ-RL", "Adaptive-CTC-EKF", "Adaptive-CTC-EKF-GMDO"]:
        t = zs[f"{m}__t"]
        ee = np.maximum(1e3 * np.linalg.norm(zs[f"{m}__x"] - zs[f"{m}__xref"], axis=1), 0.1)
        ax1.plot(t, ee, color=PALETTE[m], lw=1.6, label=SHORT_LABELS[m])
    ax1.axvspan(5.0, 12.0, color="#FEF3C7", alpha=0.5, label="Cyclic dist. (5-12 s)")
    ax1.set_yscale("log"); ax1.set_xlim(0, 15); ax1.set_ylim(0.1, 600)
    ax1.set_title("(a) EE Error Under Eccentric Payload (lp=0.23 m) & Cyclic Dist.")
    ax1.set_xlabel("Time (s)"); ax1.set_ylabel("EE Error (mm)")
    ax1.grid(True, which="both", alpha=0.25); ax1.legend(loc="lower left", fontsize=7.5)

    ax2 = axes[1]
    names = [SHORT_LABELS[r["method"]] for r in rows]
    ee_rms = [float(r["rms_ee_mm_mean"]) for r in rows]
    ee_std = [float(r["rms_ee_mm_std"]) for r in rows]
    cols = [PALETTE[r["method"]] for r in rows]
    yp = np.arange(len(names))
    ax2.barh(yp, ee_rms, xerr=ee_std, color=cols, alpha=0.88, capsize=3)
    ax2.set_yticks(yp); ax2.set_yticklabels(names, fontsize=8.5); ax2.invert_yaxis()
    ax2.set_xlim(0, 330)
    ax2.set_title("(b) 10-Seed Mean EE RMS Error (Parametric Mismatch Stress Test)")
    ax2.set_xlabel("End-Effector RMS Error (mm)")
    ax2.grid(True, axis="x", alpha=0.3)
    for yv, val, sd in zip(yp, ee_rms, ee_std):
        ax2.text(val + sd + 5.0, yv, f"{val:.2f} mm", va="center", fontsize=7.8, fontweight="bold")

    fig.savefig(os.path.join(FIG_DIR, "fig6_stress_test.png"), dpi=300)
    plt.close(fig)


def make_fig7_matlab_sat_lag():
    """Fig. 7: Study 2C Saturation-vs-Phase-Lag, Study 2D omega_o sweep, and MATLAB R2026a cross-verification."""
    sat_lag = read_csv_dicts(os.path.join(RES_DIR, "study2c_sat_vs_lag.csv"))
    wo_sw = read_csv_dicts(os.path.join(RES_DIR, "study2d_omega_o_sweep.csv"))
    mat_v = read_csv_dicts(os.path.join(RES_DIR, "matlab_cross_verify.csv"))
    py_v = {r["method"]: r for r in read_csv_dicts(os.path.join(RES_DIR, "study2a_scenarioA_summary.csv"))}
    mat_tr = np.loadtxt(os.path.join(RES_DIR, "matlab_scenarioA_traces.csv"), delimiter=",")
    z_py = np.load(os.path.join(RES_DIR, "study2a_seed11_traces.npz"))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.955, top=0.93, bottom=0.09, hspace=0.34, wspace=0.25)

    # (a) 2x2 Saturation vs Phase-Lag Ablation
    ax1 = axes[0, 0]
    conds = ["PhaseLag+Sat (Nominal)", "PhaseLag_Only (No Sat)", "Sat_Only (Zero-Lag DO)", "Neither (Zero-Lag, No Sat)"]
    c_lbls = ["Lag + Sat\n(Nominal)", "Lag Only\n(No Sat)", "Sat Only\n(Zero-Lag)", "Neither\n(Ideal)"]
    x = np.arange(len(conds))
    w = 0.34
    for j, (meth, lbl, col) in enumerate([("CTC-DO", "CTC-DO", "#B45309"), ("Proposed-DO-adaptive", "DO-Adapt", "#2563EB")]):
        vals = []
        for cnd in conds:
            row = [r for r in sat_lag if r["method"] == meth and r["condition"] == cnd][0]
            vals.append(float(row["rmse_mrad_mean"]))
        bars = ax1.bar(x + (j - 0.5) * w, vals, width=w, color=col, alpha=0.88, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(c_lbls, fontsize=8.0)
    ax1.set_yscale("log"); ax1.set_ylim(0.4, 5000.0)
    ax1.set_title("(a) Study 2C: Phase-Lag vs. Torque-Saturation")
    ax1.set_ylabel("Joint RMSE (mrad, log)"); ax1.grid(True, axis="y", which="both", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.0)

    # (b) Study 2D: Observer Bandwidth Sweep (omega_o = 18..200 rad/s)
    ax2 = axes[0, 1]
    wo_ext = read_csv_dicts(os.path.join(RES_DIR, "study2d_omega_o_sweep_ext.csv"))
    wo_ideal = read_csv_dicts(os.path.join(RES_DIR, "study2e_ideal_sensor_omega_sweep.csv"))
    ax2.axvspan(285.0, 470.0, color="#E5E7EB", alpha=0.8, label=r"Eq. (10): $\omega_o \approx \rho_M\omega_c$")
    for meth, lbl, col, mk in [("CTC-DO", "CTC-DO", "#B45309", "o"), ("Proposed-DO-adaptive", "DO-Adaptive", "#2563EB", "s")]:
        sub = sorted([r for r in wo_sw + wo_ext if r["method"] == meth], key=lambda r: float(r["omega_o"]))
        ax2.plot([float(r["omega_o"]) for r in sub], [float(r["rmse_mrad_mean"]) for r in sub],
                 color=col, marker=mk, lw=1.8, label=f"{lbl}, 12-bit encoder")
        sub_i = sorted([r for r in wo_ideal if r["method"] == meth], key=lambda r: float(r["omega_o"]))
        ax2.plot([float(r["omega_o"]) for r in sub_i], [float(r["rmse_mrad"]) for r in sub_i],
                 color=col, marker=mk, mfc="white", ls="--", lw=1.5, label=f"{lbl}, ideal sensor")
    hyb = float(py_v["Adaptive-CTC-EKF-GMDO"]["rmse_mrad_mean"])
    ax2.plot([18.0], [hyb], marker="*", ms=15, color="#059669", ls="none",
             label=f"EKF-GMDO hybrid, 12-bit ({hyb:.2f} mrad)")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(0.6, 60000.0); ax2.set_xlim(14, 650)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    _tk = [18, 30, 50, 80, 120, 200, 350, 500]
    ax2.xaxis.set_major_locator(FixedLocator(_tk)); ax2.xaxis.set_major_formatter(FixedFormatter([str(v) for v in _tk]))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.set_title("(b) Studies 2D-2E: Observer Bandwidth Sweep")
    ax2.set_xlabel(r"Observer bandwidth $\omega_o$ (rad/s)"); ax2.set_ylabel("Joint RMSE (mrad, log)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper center", fontsize=6.4, ncol=2, framealpha=0.95)

    # (c) Python RK4 vs MATLAB R2026a cross-solver bar comparison
    ax3 = axes[1, 0]
    m_list = [r["method"] for r in mat_v]
    x2 = np.arange(len(m_list))
    py_vals = [float(py_v[m]["rmse_mrad_mean"]) for m in m_list]
    mat_vals = [float(r["rmse_mrad"]) for r in mat_v]
    ax3.bar(x2 - 0.18, py_vals, width=0.35, color="#2563EB", alpha=0.88, label="Python RK4 (10-seed)")
    ax3.bar(x2 + 0.18, mat_vals, width=0.35, color="#EA580C", alpha=0.88, label="MATLAB R2026a RK4")
    ax3.set_xticks(x2); ax3.set_xticklabels([SHORT_LABELS[m] for m in m_list], rotation=12, ha="right", fontsize=8.0)
    ax3.set_yscale("log"); ax3.set_ylim(10.0, 4000.0)
    ax3.set_title("(c) Cross-Solver Agreement: Python vs. MATLAB")
    ax3.set_ylabel("Joint RMSE (mrad, log)"); ax3.grid(True, axis="y", which="both", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=8.0)

    # (d) EE error waveform overlay: Python vs MATLAB for DO-Adapt (Unfilt.)
    ax4 = axes[1, 1]
    t_m = mat_tr[:, 0]
    ee_m_doadapt = mat_tr[:, 1 + 2 * 3]
    t_p = z_py["Proposed-DO-adaptive__t"]
    ee_p = 1e3 * np.linalg.norm(z_py["Proposed-DO-adaptive__x"] - z_py["Proposed-DO-adaptive__xref"], axis=1)
    ax4.plot(t_p, ee_p, color="#2563EB", lw=1.6, label="Python RK4 (DO-Adapt)")
    ax4.plot(t_m, ee_m_doadapt, color="#EA580C", ls="--", lw=1.3, label="MATLAB R2026a (DO-Adapt)")
    ax4.axvspan(9.5, 10.5, color="#FEE2E2", alpha=0.45, label="Ext. dist. (9.5-10.5 s)")
    ax4.set_xlim(0, 15); ax4.set_title("(d) Waveform Cross-Check (Scenario A, N=3)")
    ax4.set_xlabel("Time (s)"); ax4.set_ylabel("End-Effector Error (mm)")
    ax4.grid(True, alpha=0.3); ax4.legend(loc="upper right", fontsize=8.0)

    fig.savefig(os.path.join(FIG_DIR, "fig7_matlab_sat_lag.png"), dpi=300)
    plt.close(fig)


def make_fig8_hybrid_mechanism():
    """Fig. 8 (rev4): why the EKF-GMDO hybrid works - EKF inertia pre-conditioning of the momentum observer."""
    import json
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import controllers as Cm
    import run_all_studies as Rm
    K2m = Cm.K2
    Jr = Rm.scenario_a_cfg(N=3.0)["Jr"]
    qh = np.array([1.0, 0.8])
    def m22(th): return K2m.dynth(qh, np.zeros(2), th)[0][1, 1] + Jr
    M0 = m22(K2m.TH0); phi = K2m.payload_basis()
    res = json.load(open(os.path.join(RES_DIR, "study4c_hybrid_effective_ratio.json")))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.15, wspace=0.28)
    for ax, (tag, fn, G, ttl) in zip(axes[:2], [
            ("A", "study2a_seed11_traces.npz", K2m.PAYLOAD_GEOM, "(a) Scenario A: 0-200-350-0 g, lp = 0.15 m"),
            ("4A", "study4a_seed11_traces.npz", dict(K2m.PAYLOAD_GEOM, lp=0.23), "(b) Study 4A: eccentric lp = 0.23 m")]):
        z = np.load(os.path.join(RES_DIR, fn))
        m = "Adaptive-CTC-EKF-GMDO"
        t = z[m + "__t"][::10]; mp = z[m + "__mp"][::10]; mh = z[m + "__mhat"][::10]
        r_true = np.array([m22(K2m.theta_from_plant(x, g=G)) for x in mp]) / M0
        r_res = np.array([m22(K2m.theta_from_plant(x, g=G)) / m22(K2m.TH0 + y * phi) for x, y in zip(mp, mh)])
        ax.plot(t, r_true, color="#B45309", lw=1.8, label=r"$\rho_M$ seen by fixed-model DO (CTC-DO)")
        ax.plot(t, r_res, color="#059669", lw=1.6, label=r"$\rho_{res}$ seen by GMDO in EKF-GMDO hybrid")
        ax.axhline(9.0, color="#DC2626", ls=":", lw=1.2, label=r"CTC-DO stability limit $\rho_M \approx 9$")
        ax.set_yscale("log"); ax.set_ylim(0.4, 60); ax.set_xlim(0, 15)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Joint-2 inertia ratio (log)")
        ax.set_title(ttl); ax.grid(True, which="both", alpha=0.25)
        if tag == "A":
            ax.legend(loc="upper left", fontsize=7.2)
    ax = axes[2]
    mg = res["margins"]
    rr = [r["rho"] for r in mg]; pmv = [r["pm_deg"] for r in mg]
    ax.plot(rr, pmv, color="#374151", marker="o", lw=1.6, label="Phase margin of DO loop (Eq. 10, ωo = 18 rad/s)")
    ax.axhline(0, color="#DC2626", ls=":", lw=1.2)
    tr = res["traces"]
    hyA = tr["ScenarioA/Adaptive-CTC-EKF-GMDO"]["rho_res_median"]; hy4 = tr["Study4A/Adaptive-CTC-EKF-GMDO"]["rho_res_median"]
    ax.axvspan(0.95, 1.15, color="#D1FAE5", alpha=0.9, label=f"Hybrid median ρres = {hyA:.2f}-{hy4:.2f}")
    ax.axvspan(9.47, 35.3, color="#FEE2E2", alpha=0.7, label="CTC-DO range in Scenario A / Study 4A")
    ax.set_xscale("log"); ax.set_xlim(0.9, 40); ax.set_ylim(-25, 80)
    ax.set_xlabel(r"Inertia ratio seen by observer, $\rho$"); ax.set_ylabel("Phase margin (deg)")
    ax.set_title("(c) DO-loop phase margin vs. observed ratio"); ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=6.8)
    fig.savefig(os.path.join(FIG_DIR, "fig8_hybrid_mechanism.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__" and len(sys.argv) > 1:
    for name in sys.argv[1:]:
        globals()[name]()
    sys.exit(0)

if __name__ == "__main__":
    make_fig1_hardware_architecture()
    make_fig2_plant_validation()
    make_fig3_scenarioA_tracking()
    make_fig4_smoothness_pareto()
    make_fig5_directdrive_stability()
    make_fig6_stress_test()
    make_fig7_matlab_sat_lag()
    print("All 7 figures saved to", FIG_DIR, flush=True)
