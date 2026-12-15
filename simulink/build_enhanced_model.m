function build_enhanced_model()
% Builds LS_CTC_2R_payload_enhanced.slx programmatically from block_src/*.txt
here = fileparts(mfilename('fullpath'));
src  = fullfile(here,'block_src');
mdl  = 'LS_CTC_2R_payload_enhanced';
if bdIsLoaded(mdl), close_system(mdl,0); end
f = fullfile(here,[mdl '.slx']); if exist(f,'file'), delete(f); end
new_system(mdl); load_system(mdl);
run(fullfile(here,'params_2R_enhanced.m')); assignin('base','P',P);

shared = fileread(fullfile(src,'dynth_shared.txt'));
mf = @(name,file,pos,addShared) addMF(mdl,name,[fileread(fullfile(src,file)) ifelse(addShared,shared,'')],pos);

% ---------------- sources / parameters
add_block('simulink/Sources/Clock',          [mdl '/Clock'],      'Position',[30 40 60 70]);
add_block('simulink/Sources/Digital Clock',  [mdl '/DigitalClock'],'Position',[30 120 80 150],'SampleTime','P.Ts');
add_block('simulink/Sources/Constant',       [mdl '/RefParams'],  'Position',[30 180 110 210],'Value','P.ref','VectorParams1D','on');
add_block('simulink/Sources/Constant',       [mdl '/PayloadEvents'],'Position',[700 470 800 500],'Value','P.pl');
add_block('simulink/Sources/Constant',       [mdl '/CtlParams'],  'Position',[400 560 480 590],'Value','P.cp');
add_block('simulink/Sources/Constant',       [mdl '/PayloadGeom'],'Position',[400 620 480 650],'Value','P.pg');
add_block('simulink/Sources/Constant',       [mdl '/LinkLengths'],'Position',[1150 520 1230 550],'Value','[P.l1;P.l2]');

% ---------------- MATLAB Function blocks
mf('RefGen_IK_Jacobian','refgen.txt',[160 110 300 230],false);
mf('EKF_PayloadEstimator','ekf.txt',[400 330 560 470],true);
mf('AdaptiveCTC','actc.txt',[640 100 800 300],true);
mf('Plant_EulerLagrange','plant.txt',[1000 360 1160 500],true);
mf('FKin_TaskError','fkin_blk.txt',[1300 420 1440 520],false);

% ---------------- actuator, plant integrators, sensor
add_block('simulink/Discontinuities/Saturation',[mdl '/NEMA17_TorqueLimit'],'Position',[880 185 930 215],...
    'UpperLimit','P.tau_max','LowerLimit','-P.tau_max');
add_block('simulink/Continuous/Integrator',[mdl '/IntVel'],'Position',[1220 380 1260 420],'InitialCondition','[0;0]');
add_block('simulink/Continuous/Integrator',[mdl '/IntPos'],'Position',[1300 300 1340 340],'InitialCondition','[0;0]');
add_block('simulink/Sources/Random Number',[mdl '/EncoderNoise'],'Position',[1300 200 1340 230],...
    'Variance','P.sigma_q^2','Seed','[11 22]','SampleTime','P.Ts','Mean','[0 0]');
add_block('simulink/Math Operations/Sum',[mdl '/Sum_noise'],'Position',[1400 260 1420 280],'Inputs','++');
add_block('simulink/Discontinuities/Quantizer',[mdl '/EncoderQuantizer'],'Position',[1450 255 1500 285],'QuantizationInterval','2*pi/P.cpr');
add_block('simulink/Discrete/Zero-Order Hold',[mdl '/ZOH_sensor'],'Position',[1530 255 1570 285],'SampleTime','P.Ts');
add_block('simulink/Discrete/Unit Delay',[mdl '/TauDelay'],'Position',[880 400 920 440],'SampleTime','P.Ts','InitialCondition','[0;0]');

% ---------------- logging & scopes
add_block('simulink/Signal Routing/Mux',[mdl '/LogMux'],'Position',[1650 560 1660 900],'Inputs','16');
add_block('simulink/Sinks/To Workspace',[mdl '/kinlog'],'Position',[1700 715 1770 745],...
    'VariableName','kinlog','SaveFormat','Array','SampleTime','P.Ts','MaxDataPoints','inf');
try, set_param([mdl '/kinlog'],'Save2DSignal','2-D array (concatenate along first dimension)'); catch, end
add_block('simulink/Signal Routing/Mux',[mdl '/MuxQ'],'Position',[1450 60 1460 120],'Inputs','2');
add_block('simulink/Signal Routing/Mux',[mdl '/MuxM'],'Position',[1450 140 1460 180],'Inputs','2');
add_block('simulink/Sinks/Scope',[mdl '/Scope_q_tau_mass'],'Position',[1520 60 1570 180],'NumInputPorts','4');
add_block('simulink/Signal Routing/Demux',[mdl '/DemuxX'],'Position',[1480 420 1485 470],'Outputs','2');
add_block('simulink/Sinks/XY Graph',[mdl '/EE_Path_XY'],'Position',[1520 420 1570 470]);
try, set_param([mdl '/Scope_q_tau_mass'],'LayoutDimensions','[4 1]'); catch, end

L = @(a,b) add_line(mdl,a,b,'autorouting','smart');
% reference
L('DigitalClock/1','RefGen_IK_Jacobian/1'); L('RefParams/1','RefGen_IK_Jacobian/2');
L('RefGen_IK_Jacobian/1','AdaptiveCTC/1'); L('RefGen_IK_Jacobian/2','AdaptiveCTC/2'); L('RefGen_IK_Jacobian/3','AdaptiveCTC/3');
% estimator -> controller
L('EKF_PayloadEstimator/1','AdaptiveCTC/4'); L('EKF_PayloadEstimator/2','AdaptiveCTC/5');
L('EKF_PayloadEstimator/3','AdaptiveCTC/6'); L('EKF_PayloadEstimator/4','AdaptiveCTC/7');
L('CtlParams/1','AdaptiveCTC/8'); L('PayloadGeom/1','AdaptiveCTC/9');
L('CtlParams/1','EKF_PayloadEstimator/3'); L('PayloadGeom/1','EKF_PayloadEstimator/4');
% actuator -> plant
L('AdaptiveCTC/1','NEMA17_TorqueLimit/1');
L('NEMA17_TorqueLimit/1','Plant_EulerLagrange/3');
L('NEMA17_TorqueLimit/1','TauDelay/1'); L('TauDelay/1','EKF_PayloadEstimator/2');
L('Plant_EulerLagrange/1','IntVel/1'); L('IntVel/1','IntPos/1');
L('IntPos/1','Plant_EulerLagrange/1'); L('IntVel/1','Plant_EulerLagrange/2');
L('Clock/1','Plant_EulerLagrange/4'); L('PayloadEvents/1','Plant_EulerLagrange/5');
% sensor (position only) -> EKF
L('IntPos/1','Sum_noise/1'); L('EncoderNoise/1','Sum_noise/2');
L('Sum_noise/1','EncoderQuantizer/1'); L('EncoderQuantizer/1','ZOH_sensor/1'); L('ZOH_sensor/1','EKF_PayloadEstimator/1');
% kinematics
L('IntPos/1','FKin_TaskError/1'); L('RefGen_IK_Jacobian/4','FKin_TaskError/2'); L('LinkLengths/1','FKin_TaskError/3');
L('FKin_TaskError/1','DemuxX/1'); L('DemuxX/1','EE_Path_XY/1'); L('DemuxX/2','EE_Path_XY/2');
% scopes
L('RefGen_IK_Jacobian/1','MuxQ/1'); L('IntPos/1','MuxQ/2'); L('MuxQ/1','Scope_q_tau_mass/1');
L('NEMA17_TorqueLimit/1','Scope_q_tau_mass/2');
L('Plant_EulerLagrange/2','MuxM/1'); L('EKF_PayloadEstimator/3','MuxM/2'); L('MuxM/1','Scope_q_tau_mass/3');
L('FKin_TaskError/2','Scope_q_tau_mass/4');
% log vector: [t qref(2) q(2) qh(2) vh(2) tau(2) mp mh x(2) xref(2) dh(2) nis wc eex manip qdot(2)] = 25 cols
srcs = {'DigitalClock/1','RefGen_IK_Jacobian/1','IntPos/1','EKF_PayloadEstimator/1','EKF_PayloadEstimator/2',...
        'NEMA17_TorqueLimit/1','Plant_EulerLagrange/2','EKF_PayloadEstimator/3','FKin_TaskError/1','RefGen_IK_Jacobian/4',...
        'EKF_PayloadEstimator/4','EKF_PayloadEstimator/5','AdaptiveCTC/2','FKin_TaskError/2','FKin_TaskError/3','IntVel/1'};
for k = 1:numel(srcs), L(srcs{k},sprintf('LogMux/%d',k)); end
L('LogMux/1','kinlog/1');

% ---------------- solver, callbacks, notes
set_param(mdl,'SolverType','Fixed-step','Solver','ode4','FixedStep','P.dt','StopTime','P.Tend',...
    'InitFcn','run(fullfile(fileparts(get_param(bdroot,''FileName'')),''params_2R_enhanced.m'')); assignin(''base'',''P'',P);',...
    'PreLoadFcn','run(fullfile(fileparts(get_param(bdroot,''FileName'')),''params_2R_enhanced.m'')); assignin(''base'',''P'',P);');
note = Simulink.Annotation([mdl '/Notes']);
note.Text = sprintf(['Payload-adaptive CTC for the 2R arm (enhanced from LS_CTC_paperPID_2R_payload)\n' ...
  'Plant: Euler-Lagrange (unchanged dynth), payload attach/release events from P.events\n' ...
  'Sensor: joint position only (noise + 12-bit quantisation, 1 kHz)\n' ...
  'EKF: 7 states [q, qdot, m_payload, d] with innovation-gated adaptive fading\n' ...
  'Control: tau = M(m_hat)(qdd_r + PID - d_hat) + C + G + F, pole placement, payload-scheduled gains, anti-windup\n' ...
  'Reference: quintic joint move, then Cartesian circle via IKIN + Jacobian.  Edit params_2R_enhanced.m']);
note.Position = [30 700 700 800];
save_system(mdl, f);
fprintf('Saved %s\n', f);
end

function addMF(mdl,name,code,pos)
blk = [mdl '/' name];
add_block('simulink/User-Defined Functions/MATLAB Function', blk, 'Position', pos);
rt = sfroot;
ch = rt.find('-isa','Stateflow.EMChart','Path',blk);
ch.Script = code;
end

function o = ifelse(c,a,b)
if c, o = a; else, o = b; end
end
