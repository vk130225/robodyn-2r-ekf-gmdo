function matlab_cross_verify()
% Cross-solver & Simulink R2026a verification for the 2R Manipulator Benchmark.
% 1) Runs LS_CTC_2R_payload_enhanced.slx across N=1 and N=3 operating regimes.
% 2) Implements and runs Scenario A (N=3, 0->200->350->0 g + ext dist) in native MATLAB
%    to independently cross-verify the Python RK4 controller suite.

here = fileparts(mfilename('fullpath'));
sl_dir = fullfile(here, '..', 'simulink');
res_dir = fullfile(here, 'results');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end
addpath(sl_dir);

%% Part 1: Simulink LS_CTC_2R_payload_enhanced.slx verification
enh = 'LS_CTC_2R_payload_enhanced';
load_system(enh);

sl_cases = {
    'Simulink_N3_MultiEvent',   3.0, [4 0.20 0; 8 0.15 0; 12 -0.35 0; 100 0 0], [1.0 0.8 3.0 5.0 13.0 0.025 2 0.15 0.15], 15.0;
    'Simulink_N1_120g_Step',    1.0, [3.5 0.12 0; 100 0 0; 100 0 0; 100 0 0],  [1.0 0.8 2.0 20.0 25.0 0.025 1 0.15 0.15], 8.5;
    'Simulink_N3_350g_Step',    3.0, [4 0.35 0; 100 0 0; 100 0 0; 100 0 0],    [1.0 0.8 3.0 5.0 13.0 0.025 2 0.15 0.15], 15.0;
    'Simulink_N5_500g_Step',    5.0, [4 0.50 0; 100 0 0; 100 0 0; 100 0 0],    [1.0 0.8 3.0 5.0 13.0 0.025 2 0.15 0.15], 15.0;
};

sl_rows = cell(size(sl_cases,1), 8);
for k = 1:size(sl_cases,1)
    evalin('base', 'clear P');
    run(fullfile(sl_dir, 'params_2R_enhanced.m'));
    P.N = sl_cases{k,2};
    P.events = sl_cases{k,3};
    P.ref = sl_cases{k,4};
    P.Tend = sl_cases{k,5};
    P.tau_max = P.N * P.tau_motor;
    P.Jr = P.N^2 * P.Jm;
    P.pl = [P.pg(1:3) reshape(P.events.',1,[]) P.Jr];
    P.cp = [P.Ts P.tau_max P.sigma_q P.cpr P.wc P.qw P.qm P.qd P.gate P.fade P.m_max P.sched P.wc_min P.useMass P.useDist P.Jr P.nis_alpha];
    P.keep = true;
    assignin('base', 'P', P);

    out = sim(enh, 'ReturnWorkspaceOutputs', 'on');
    A = out.kinlog;
    if ndims(A) == 3, A = squeeze(A).'; elseif size(A,2) == 1, A = reshape(A,25,[]).'; end
    [~, iu] = unique(A(:,1), 'last'); A = A(iu, :);
    t = A(:,1); qref = A(:,2:3); q = A(:,4:5); tau = A(:,10:11); mh = A(:,13); eex = A(:,22);
    e = qref - q;
    rmse_mrad = 1e3 * sqrt(mean(e(:).^2));
    rms_ee_mm = sqrt(mean(eex.^2));
    max_ee_mm = max(eex);
    peak_tau = max(abs(tau(:)));
    tv_tau = sum(sum(abs(diff(tau))));
    sat_pct = 100 * mean(any(abs(tau) >= P.tau_max - 1e-6, 2));
    sl_rows(k,:) = {sl_cases{k,1}, P.N, rmse_mrad, rms_ee_mm, max_ee_mm, peak_tau, tv_tau, sat_pct};
    fprintf('[Simulink] %-24s | N=%.0f | RMSE=%6.2f mrad | EE=%5.2f mm | sat=%4.1f%%\n', ...
        sl_cases{k,1}, P.N, rmse_mrad, rms_ee_mm, sat_pct);
end
T_sl = cell2table(sl_rows, 'VariableNames', {'case_name','N','rmse_mrad','rms_ee_mm','max_ee_mm','peak_tau','tv_tau','sat_pct'});
writetable(T_sl, fullfile(res_dir, 'matlab_simulink_summary.csv'));

%% Part 2: Native MATLAB RK4 Cross-Verification on Scenario A (N=3)
methods = {'CTC', 'CTC-DO', 'Proposed-DO-adaptive', 'Proposed-DO-adaptive-LPF'};
m_rows = cell(numel(methods), 6);
traces_out = [];

for im = 1:numel(methods)
    mname = methods{im};
    [t_vec, q_log, qr_log, tau_log, ee_mm] = run_matlab_scenarioA(mname, 11);
    e = q_log - qr_log;
    rmse_mrad = 1e3 * sqrt(mean(e(:).^2));
    rms_ee = sqrt(mean(ee_mm.^2));
    tv_tau = sum(sum(abs(diff(tau_log))));
    peak_tau = max(abs(tau_log(:)));
    sat_pct = 100 * mean(any(abs(tau_log) >= 1.20 - 1e-6, 2));
    m_rows(im,:) = {mname, rmse_mrad, rms_ee, peak_tau, tv_tau, sat_pct};
    fprintf('[MATLAB RK4] %-26s | RMSE=%7.2f mrad | EE=%6.2f mm | TV=%7.2f\n', ...
        mname, rmse_mrad, rms_ee, tv_tau);
    if isempty(traces_out)
        traces_out = [t_vec, ee_mm, tau_log];
    else
        traces_out = [traces_out, ee_mm, tau_log]; %#ok<AGROW>
    end
end
T_m = cell2table(m_rows, 'VariableNames', {'method','rmse_mrad','rms_ee_mm','peak_tau','tv_tau','sat_pct'});
writetable(T_m, fullfile(res_dir, 'matlab_cross_verify.csv'));
writematrix(traces_out, fullfile(res_dir, 'matlab_scenarioA_traces.csv'));
fprintf('MATLAB R2026a cross-verification complete.\n');
end

function [t_log, q_log, qr_log, tau_log, ee_mm] = run_matlab_scenarioA(method, seed)
rng(seed, 'twister');
Ts = 0.001; dt = 0.0005; T = 15.0;
N = 3.0; tau_max = 1.20; Jm = 5.4e-6; Jr = N^2 * Jm;
slew_max = 50.0; cpr = 4096; sigma_q = 0.002;
Kp = [900; 900]; Kd = [60; 60];
omega_o = 18.0; vel_cut = 180.0;
lam = 6.0; phi = 0.25; gamma = [0.80; 0.25]; sigma = 1.5;
rho_max = [0.45; 0.18]; tau_f = 0.025;

% Plant parameters (matching kin2r_core.py / params_2R_enhanced.m)
m1 = 0.0638; lc1 = 0.0735; I1c = 0.0001538;
ms = 0.0099; Is = 5.6e-6; l1 = 0.15; l2 = 0.15;
m2 = 0.0629; lc2 = 0.0775; I2c = 0.0001486;
fv = [0.002; 0.002]; g0 = 9.81;
w_p = 0.05; h_p = 0.058; lp = 0.15;
th0 = [0.0027086104; 0.00049777566; 0.00071687739; 0.015600143; 0.0048791014];

n = round(T / dt); every = round(Ts / dt);
n_ctrl = floor((n - 1) / every) + 1;
t_log = zeros(n_ctrl, 1); q_log = zeros(n_ctrl, 2); qr_log = zeros(n_ctrl, 2);
tau_log = zeros(n_ctrl, 2); ee_mm = zeros(n_ctrl, 1);

q = [0; 0]; qd = [0; 0]; tau = [0; 0];
qm_prev = []; vf = [0; 0];
p_obs = [0; 0]; d_hat = [0; 0]; gmo_init = false;
rho = [0; 0]; tau_rob_filt = [0; 0]; tau_prev = [0; 0];
idx_c = 0;

for k = 0:n-1
    t = k * dt;
    if mod(k, every) == 0
        idx_c = idx_c + 1;
        [qr, dqr, ddqr] = refgen_2r(t);
        qm = q + sigma_q * randn(2,1);
        qstep = 2*pi / cpr;
        qm = round(qm / qstep) * qstep;
        if isempty(qm_prev)
            qm_prev = qm; vf = [0; 0];
        else
            v_raw = (qm - qm_prev) / Ts;
            av = (vel_cut * Ts) / (1 + vel_cut * Ts);
            vf = (1 - av) * vf + av * v_raw;
            qm_prev = qm;
        end
        [M0, Cqd0, G0, F0] = dynth_2r(qm, vf, th0, fv, g0);
        M0 = M0 + Jr * eye(2);
        a3 = th0(3); s2 = sin(qm(2));
        C0_mat = [-a3*s2*vf(2), -a3*s2*(vf(1)+vf(2)); a3*s2*vf(1), 0];
        p_now = M0 * vf;
        if ~gmo_init, p_obs = p_now; gmo_init = true; end
        p_dot_hat = tau_prev + C0_mat.' * vf - G0 - F0 + d_hat;
        p_obs = p_obs + Ts * p_dot_hat;
        d_hat = omega_o * (p_now - p_obs);

        e = qm - qr; ed = vf - dqr;
        v = ddqr - Kd .* ed - Kp .* e;
        tau_ctc = M0 * v + Cqd0 + G0 + F0;

        if strcmp(method, 'CTC')
            tau_raw = tau_ctc;
        elseif strcmp(method, 'CTC-DO')
            tau_raw = tau_ctc - d_hat;
        else
            s = ed + lam * e;
            sat_s = max(-1, min(1, s / phi));
            tau_rob_inst = -rho .* sat_s;
            rho_dot = gamma .* abs(s) - sigma * rho;
            rho = max(0, min(rho_max, rho + rho_dot * Ts));
            if contains(method, 'LPF')
                beta = Ts / (tau_f + Ts);
                tau_rob_filt = tau_rob_filt + beta * (tau_rob_inst - tau_rob_filt);
                tau_rob = tau_rob_filt;
            else
                tau_rob = tau_rob_inst;
            end
            tau_raw = tau_ctc - d_hat + tau_rob;
        end
        tau_sat = max(-tau_max, min(tau_max, tau_raw));
        max_dtau = slew_max * Ts;
        tau = tau_prev + max(-max_dtau, min(max_dtau, tau_sat - tau_prev));
        tau_prev = tau;

        x = [l1*cos(q(1)) + l2*cos(q(1)+q(2)); l1*sin(q(1)) + l2*sin(q(1)+q(2))];
        xr = [l1*cos(qr(1)) + l2*cos(qr(1)+qr(2)); l1*sin(qr(1)) + l2*sin(qr(1)+qr(2))];
        t_log(idx_c) = t; q_log(idx_c,:) = q.'; qr_log(idx_c,:) = qr.';
        tau_log(idx_c,:) = tau.'; ee_mm(idx_c) = 1e3 * norm(x - xr);
    end

    % RK4 step
    [k1q, k1v] = rhs_2r(t, q, qd, tau, Jr, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, fv, g0, w_p, h_p, lp);
    [k2q, k2v] = rhs_2r(t+0.5*dt, q+0.5*dt*k1q, qd+0.5*dt*k1v, tau, Jr, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, fv, g0, w_p, h_p, lp);
    [k3q, k3v] = rhs_2r(t+0.5*dt, q+0.5*dt*k2q, qd+0.5*dt*k2v, tau, Jr, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, fv, g0, w_p, h_p, lp);
    [k4q, k4v] = rhs_2r(t+dt, q+dt*k3q, qd+dt*k3v, tau, Jr, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, fv, g0, w_p, h_p, lp);
    q  = q  + (dt/6) * (k1q + 2*k2q + 2*k3q + k4q);
    qd = qd + (dt/6) * (k1v + 2*k2v + 2*k3v + k4v);
end
end

function [qd, qdd] = rhs_2r(t, q, qd, tau, Jr, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, fv, g0, w_p, h_p, lp)
mp = 0.0;
if t >= 4.0, mp = mp + 0.20; end
if t >= 8.0, mp = mp + 0.15; end
if t >= 12.0, mp = mp - 0.35; end
mp = max(0.0, mp);
d_ext = [0; 0];
if t >= 9.5 && t <= 10.5, d_ext = [0.25; 0.12]; end
th = th_from_mp(mp, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, w_p, h_p, lp);
[M, Cqd, G, F] = dynth_2r(q, qd, th, fv, g0);
M = M + Jr * eye(2);
qdd = M \ (tau + d_ext - Cqd - G - F);
end

function th = th_from_mp(mp, m1, lc1, I1c, ms, Is, l1, m2, lc2, I2c, w_p, h_p, lp)
Ip = mp * (w_p^2 + h_p^2) / 12;
mt2 = m2 + mp; mc2 = m2*lc2 + mp*lp;
J2 = I2c + m2*lc2^2 + Ip + mp*lp^2;
J1 = I1c + m1*lc1^2 + Is + ms*l1^2;
th = [J1 + J2 + mt2*l1^2; J2; mc2*l1; m1*lc1 + ms*l1 + mt2*l1; mc2];
end

function [M, Cqd, G, F] = dynth_2r(q, qd, th, fv, g0)
c2 = cos(q(2)); s2 = sin(q(2)); c12 = cos(q(1)+q(2));
M = [th(1)+2*th(3)*c2, th(2)+th(3)*c2; th(2)+th(3)*c2, th(2)];
Cqd = [-th(3)*s2*(2*qd(1)*qd(2)+qd(2)^2); th(3)*s2*qd(1)^2];
G = [th(4)*g0*cos(q(1)) + th(5)*g0*c12; th(5)*g0*c12];
F = fv .* qd;
end

function [qr, dqr, ddqr] = refgen_2r(t)
T1 = 3.0; qf = [1.0; 0.8]; tc0 = 5.0; tc1 = 13.0; R = 0.025; laps = 2.0;
l1 = 0.15; l2 = 0.15;
if t < tc0
    u = max(0, min(1, t/T1));
    s = 10*u^3 - 15*u^4 + 6*u^5;
    sd = (30*u^2 - 60*u^3 + 30*u^4)/T1;
    sdd = (60*u - 180*u^2 + 120*u^3)/T1^2;
    if t >= T1, sd = 0; sdd = 0; end
    qr = qf*s; dqr = qf*sd; ddqr = qf*sdd;
else
    D = tc1 - tc0; u = max(0, min(1, (t - tc0)/D));
    s = 10*u^3 - 15*u^4 + 6*u^5;
    sd = (30*u^2 - 60*u^3 + 30*u^4)/D;
    sdd = (60*u - 180*u^2 + 120*u^3)/D^2;
    if t >= tc1, sd = 0; sdd = 0; end
    th = 2*pi*laps*s; thd = 2*pi*laps*sd; thdd = 2*pi*laps*sdd;
    p0 = [l1*cos(qf(1)) + l2*cos(qf(1)+qf(2)); l1*sin(qf(1)) + l2*sin(qf(1)+qf(2))];
    u_vec = p0 / norm(p0);
    c_pt = p0 - R * u_vec;
    phi0 = atan2(u_vec(2), u_vec(1));
    ang = phi0 + th;
    x = c_pt(1) + R*cos(ang); y = c_pt(2) + R*sin(ang);
    xd = -R*sin(ang)*thd; yd = R*cos(ang)*thd;
    xdd = -R*cos(ang)*thd^2 - R*sin(ang)*thdd; ydd = -R*sin(ang)*thd^2 + R*cos(ang)*thdd;
    c2 = max(-1, min(1, (x^2+y^2-l1^2-l2^2)/(2*l1*l2)));
    q2 = acos(c2); q1 = atan2(y,x) - atan2(l2*sin(q2), l1+l2*cos(q2));
    J = [-l1*sin(q1)-l2*sin(q1+q2), -l2*sin(q1+q2); l1*cos(q1)+l2*cos(q1+q2), l2*cos(q1+q2)];
    qr = [q1; q2]; dqr = J \ [xd; yd];
    Jd = [-(l1*cos(q1)+l2*cos(q1+q2))*dqr(1)-l2*cos(q1+q2)*dqr(2), -l2*cos(q1+q2)*(dqr(1)+dqr(2));
          -(l1*sin(q1)+l2*sin(q1+q2))*dqr(1)-l2*sin(q1+q2)*dqr(2), -l2*sin(q1+q2)*(dqr(1)+dqr(2))];
    ddqr = J \ ([xdd; ydd] - Jd*dqr);
end
end
