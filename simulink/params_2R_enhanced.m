% params_2R_enhanced.m  -  parameters for LS_CTC_2R_payload_enhanced.slx
% Runs automatically from the model's InitFcn. Edit here (or overwrite P.* in the base workspace
% and set P.keep = true before sim) to change payload events, gains, sensor and actuator limits.
if exist('P','var') && isstruct(P) && isfield(P,'keep') && P.keep
    return;   % user supplied P from a script (e.g. run_scenarios.m)
end
P = struct();
P.keep = false;
% ---------------- controller / estimator  (cp vector order is fixed - see block code)
P.Ts      = 1e-3;    % controller + sensor sample time [s]
P.N       = 1;       % gear / belt reduction per joint (1 = direct drive, as in the CAD)
P.tau_motor = 0.40;  % NEMA 17 usable torque [N m]
P.Jm      = 5.4e-6;  % NEMA 17 rotor inertia [kg m^2] (54 g cm^2)
P.tau_max = P.N*P.tau_motor;   % joint torque limit
P.Jr      = P.N^2*P.Jm;        % reflected rotor inertia
P.sigma_q = 0.002;   % encoder noise std [rad]  (same variance 4e-6 as the original model)
P.cpr     = 4096;    % encoder counts/rev (12-bit magnetic encoder, e.g. AS5600)
P.wc      = 20;      % closed-loop error bandwidth (triple pole at -wc) [rad/s]
P.qw      = 1.0;     % EKF process noise: velocity
P.qm      = 0.005;   % EKF process noise: payload mass random walk
P.qd      = 1.0;     % EKF process noise: residual disturbance
P.gate    = 5.0;     % threshold on low-pass-filtered NIS (E[NIS] = 2)
P.nis_alpha = 0.1;   % NIS low-pass factor
P.fade    = 2000;    % mass-covariance inflation when the gate trips
P.m_max   = 2.0;     % max identifiable payload [kg]
P.sched   = 0.25;    % payload-scheduled bandwidth exponent (0 = fixed gains)
P.wc_min  = 8;       % lower bound on scheduled bandwidth [rad/s]
P.useMass = 1;       % 1 = identify payload mass online
P.useDist = 1;       % 1 = estimate + cancel residual disturbance
P.cp = [P.Ts P.tau_max P.sigma_q P.cpr P.wc P.qw P.qm P.qd P.gate P.fade P.m_max P.sched P.wc_min P.useMass P.useDist P.Jr P.nis_alpha];
% ---------------- geometry
P.l1 = 0.15; P.l2 = 0.15;
P.pg = [0.05 0.058 0.15 P.l1];            % payload block w, h, lever arm lp, l1
% ---------------- payload events: rows [t_on  delta_mass(kg)  ramp_time(s)]  (negative = release)
P.events = [ 4.0   0.20  0.0 ;    % pick 200 g while HOLDING
             8.0   0.15  0.0 ;    % add 150 g DURING the Cartesian circle
            12.0  -0.35  0.0 ;    % release everything during motion
           100.0   0.00  0.0 ];   % (unused slot)
P.pl = [P.pg(1:3) reshape(P.events.',1,[]) P.Jr];
% ---------------- reference: quintic joint move -> hold -> Cartesian circle (IK + Jacobian) -> hold
P.ref = [1.0 0.8  3.0  5.0 13.0  0.025 2  P.l1 P.l2];
P.Tend = 15;
P.dt   = P.Ts/4;      % plant integration step (ode4)
