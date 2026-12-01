%% Damping and P(Fine) of one Gated trial, before and after the smoothers.
% Damping: bd_desired (force map) vs bd_applied (after the 2 Hz second-order
% filter). P(Fine): fine_probability (classifier) vs the gate after the jerk
% budget, recovered from bd_max (the gate itself is not logged).
%
% Inputs:
%   - data/raw_data_archive/s14_2026-11-29b/ur5e_gaze_assisted_chen_vac_2d_
%     9feat_held_out_fine_gross_and_s14_on_wide_fine_gross_shape_fine10_rep1.csv
%
% Outputs:
%   - two figures (damping; P(Fine)), nothing written to disk
%
% Depends on:
%   - none

clc;
clear;
close all;

% -------------------- Start User Settings --------------------
read_robot_csv = "C:\Users\Hamidjoon\projects\ICRA27\data\raw_data_archive\" + ...
    "s14_2026-11-29b\ur5e_gaze_assisted_chen_vac_2d_9feat_held_out_" + ...
    "fine_gross_and_s14_on_wide_fine_gross_shape_fine10_rep1.csv";  % TODO Gated trial

fine_upper_n_s_m = 200;  % TODO upper Fine bound of that run [N s/m]
gross_upper_n_s_m = 150;  % TODO upper Gross bound of that run [N s/m], < fine
time_window_s = [20, 32];  % TODO zoom [s], [] = whole trial
trial_label = "Gated + filter, wide fine\_gross, rep 1";  % titles only
smoother_label = "2 Hz filter, jerk budget 1.0 m/s^3";  % titles only
% -------------------- End User Settings --------------------

fprintf('reading:\n  %s\n', read_robot_csv);
fprintf('writing:\n  nothing (figures only)\n');

opts = detectImportOptions(read_robot_csv);
opts.SelectedVariableNames = ["time_s", "bd_desired_Ns_m", ...
    "bd_applied_Ns_m", "fine_probability", "bd_max_Ns_m"];
opts = setvartype(opts, opts.SelectedVariableNames, 'double');
T = readtable(read_robot_csv, opts);

% gate after the jerk budget: bd_max = gate*fine_upper + (1 - gate)*gross_upper
gate = (T.bd_max_Ns_m - gross_upper_n_s_m) / ...
    (fine_upper_n_s_m - gross_upper_n_s_m);


% damping before and after the 2 Hz filter:
figure('Name', 'damping_desired_vs_applied');
hold on;
plot(T.time_s, T.bd_desired_Ns_m, 'Color', [0.6 0.6 0.6]);
plot(T.time_s, T.bd_applied_Ns_m, 'Color', 'b', 'LineWidth', 1.5);
xlabel('time [s]');
ylabel('damping [N s/m]');
legend(["desired (force map)", "applied (after 2 Hz filter)"]);
title(trial_label + ", " + smoother_label);
grid on;
if ~isempty(time_window_s)
    xlim(time_window_s);
end


% P(Fine) before and after the jerk budget:
figure('Name', 'p_fine_raw_vs_gate');
hold on;
plot(T.time_s, T.fine_probability, 'Color', [0.6 0.6 0.6]);
plot(T.time_s, gate, 'Color', 'b', 'LineWidth', 1.5);
xlabel('time [s]');
ylabel('P(Fine)');
ylim([-0.05, 1.05]);
legend(["classifier P(Fine)", "gate (after jerk budget)"]);
title(trial_label + ", " + smoother_label);
grid on;
if ~isempty(time_window_s)
    xlim(time_window_s);
end
