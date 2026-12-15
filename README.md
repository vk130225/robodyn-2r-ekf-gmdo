# robodyn-2r-ekf-gmdo

Code and data for the paper

> **EKF-Preconditioned Momentum-Observer Control of a Low-Cost 2R Manipulator under Large Payload Inertia Ratios: Observer Bandwidth Limits and Multi-Platform Verification**
> K S Viswa, Jannapureddy Anwita Reddy, Ravi Kumar V — Amrita School of Engineering, Bengaluru.

The repository reproduces every table and figure of the paper: the 11-controller, 10-seed benchmarks, the phase-lag/saturation
ablation, the observer-bandwidth sweeps (12-bit and ideal sensor), the residual-inertia-ratio analysis of the proposed
EKF-GMDO controller, the MATLAB/Simulink cross-checks and the firmware-in-the-loop tests.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Controllers (`controllers.py`), study runners, figure generation, firmware-in-the-loop tests, MATLAB cross-check (`matlab_cross_verify.m`) |
| `app/` | Plant model and EKF (`kin2r_core.py`), trajectory planner and torque precheck (`arm_plan.py`), serial link and VirtualNano firmware emulator (`hw_link.py`) |
| `results/` | All CSV/JSON/NPZ result files used in the paper |
| `figures/` | 300-dpi figures |
| `recurdyn_validation/` | RecurDyn 2026 forward/inverse-dynamics exports and validation metrics |
| `simulink/` | `LS_CTC_2R_payload_enhanced.slx`, its build script and parameters |
| `firmware/nema17_arm/` | Arduino Nano firmware (DRV8825 STEP/DIR, serial protocol) |

## Reproducing the results

Python 3.11 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python src/run_all_studies.py            # Studies 2A, 2B, 2C, 3A, 3B, 4A, 4B (~1-2 h on 12 cores)
python src/run_revision_additions.py     # TOST, Study 4B margins, Study 2D sweep (18-200 rad/s)
python src/run_study_2d_ext.py           # Study 2D extension (350, 500 rad/s, 12-bit encoder)
python src/run_study_2e_ideal_sweep.py   # Study 2E (ideal sensor sweep)
python src/run_study_4c_hybrid_ratio.py  # Study 4C (residual inertia ratio of EKF-GMDO)
python src/hil_robodyn_tests.py          # Firmware-in-the-loop and precheck matrix
python src/make_figures.py               # All figures (Fig. 1 needs the CAD/prototype photos, not distributed)
```

The MATLAB cross-check runs in MATLAB R2026a (`src/matlab_cross_verify.m`); the Simulink model is rebuilt with
`simulink/build_enhanced_model.m`.

## Controller naming

| Paper | Code |
|---|---|
| DO-Adaptive (-LPF, -LPF-DZ, -LPF-DZ-RL) | `Proposed-DO-adaptive...` |
| EKF-CTC | `Adaptive-CTC-EKF` |
| EKF-GMDO (proposed) | `Adaptive-CTC-EKF-GMDO` |

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).
