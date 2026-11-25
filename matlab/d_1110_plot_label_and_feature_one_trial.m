%% One training trial: hand label and one classifier feature over time.
% The feature is computed here, window by window, with
% classifier_feature_bank_fun on the stage-1 windows
% (build_modality_feature_datasets.py).
%
% Inputs:
%   - data/processed_data/ur5e_chen_var_adm_2d_live_labeled_<trial>.csv
%   - data/processed_data/tobii_chen_var_adm_2d_live_labeled_<trial>.csv
%   - data/calibrations/tobii_coppelia_reference_calibration_<trial>.json
%   - data/shapes/<bandwidth>_<shape>_shape.obj
%   - data/trial_manifest.csv (shape offset)
%
% Outputs:
%   - four figures (shape; label, TCP x, TCP y, each with the feature),
%     nothing written to disk
%
% Depends on:
%   - functions/classifier_feature_bank_fun.m
%   - functions/parse_vector_column.m
%   - functions/point_is_on_display.m
%   - functions/read_shape_band_obj.m

clc;
clear;
close all;

script_directory = fileparts(mfilename('fullpath'));
addpath(fullfile(script_directory, 'functions'));
data_directory = fullfile(script_directory, '..', 'data');
shape_directory = fullfile(data_directory, 'shapes');

%% User Setting
% Trial identity
subject_id = 10;  % 10 to 18
shape = "fine_gross";  % ellipse, pear, fine_gross
bandwidth = "wide";  % narrow, wide
direction = "clockwise";  % clockwise, counter_clockwise

% Feature: its bank and its field name in classifier_feature_bank_fun.m
% robot: direction_concentration, std_curvature, ...
% gaze: gaze_path_efficiency, p90_gaze_ee_distance, ...
% joint: lookahead_distance_over_speed, fraction_gaze_ahead, ...
feature_bank = "joint";  % robot, gaze, joint
feature_name = 'lookahead_distance_over_speed';
window_size_s = 1.0;  % deployed models: 1.0 [s]
window_step_s = 0.1;  % classifier update period [s]
% host: tobii time_s, as the controller and stage 1 (since 2026-11-10);
% old_stage1: system_time_stamp from the first gaze sample, as stage 1
% before 2026-11-10 (~0.35 s earlier than host)
gaze_clock = "host";  % host, old_stage1

% as stage 1
edge_trim_s = 1.5;
minimum_robot_samples = 10;
minimum_gaze_samples = 6;

trial_tag = sprintf('%s_%s_shape_%s_s%d', bandwidth, shape, direction, ...
    subject_id);
read_robot_csv = fullfile(data_directory, 'processed_data', ...
    ['ur5e_chen_var_adm_2d_live_labeled_', trial_tag, '.csv']);
read_gaze_csv = fullfile(data_directory, 'processed_data', ...
    ['tobii_chen_var_adm_2d_live_labeled_', trial_tag, '.csv']);
read_calibration_json = fullfile(data_directory, 'calibrations', ...
    ['tobii_coppelia_reference_calibration_', trial_tag, '.json']);
read_shape_obj = fullfile(shape_directory, ...
    sprintf('%s_%s_shape.obj', bandwidth, shape));
read_manifest_csv = fullfile(data_directory, 'trial_manifest.csv');
centerline_spacing_m = 5e-4;  % shape resample spacing [m]

% End User Setting
%% Main Body

fprintf('reading:\n  %s\n  %s\n  %s\n  %s\n  %s\n', read_robot_csv, ...
    read_gaze_csv, read_calibration_json, read_shape_obj, read_manifest_csv);
fprintf('writing:\n  nothing (figure only)\n');

R = readtable(read_robot_csv, 'Delimiter', ',', 'TextType', 'string');
G = readtable(read_gaze_csv, 'Delimiter', ',', 'TextType', 'string');
calibration = jsondecode(fileread(read_calibration_json));

% Shape in the CoppeliaSim frame; the manifest has one offset per shape
% and bandwidth (same placement in the training sessions)
M = readtable(read_manifest_csv, 'TextType', 'string');
M = M(M.shape == shape & M.bandwidth == bandwidth, :);
offset_xy_m = [M.offset_x(1), M.offset_y(1)];
[outer_xy_m, inner_xy_m, center_xy_m] = read_shape_band_obj( ...
    read_shape_obj, centerline_spacing_m);
center_xy_m = center_xy_m + offset_xy_m;
outer_xy_m = outer_xy_m + offset_xy_m;
inner_xy_m = inner_xy_m + offset_xy_m;

% Robot samples, CoppeliaSim frame (as stage 1 and the controller)
Pt = R.time_s;
Px = R.coppeliasim_x_m;
Py = R.coppeliasim_y_m;
Vx = R.tcp_vx_actual_m_s;
Vy = R.tcp_vy_actual_m_s;
Fx = R.Fx_filt_N;
Fy = R.Fy_filt_N;
Vcx = R.vx_cmd_m_s;
Vcy = R.vy_cmd_m_s;
Wmag = zeros(size(Pt));  % TCP angular velocity is not logged

% Gaze: both eyes valid and on the display, mapped to CoppeliaSim [m]
left_mm = parse_vector_column(G.left_gaze_point_in_user_coordinate_system, 3);
right_mm = parse_vector_column(G.right_gaze_point_in_user_coordinate_system, 3);
left_valid = G.left_gaze_point_validity == 1 & all(isfinite(left_mm), 2) & ...
    point_is_on_display(parse_vector_column( ...
    G.left_gaze_point_on_display_area, 2));
right_valid = G.right_gaze_point_validity == 1 & ...
    all(isfinite(right_mm), 2) & point_is_on_display(parse_vector_column( ...
    G.right_gaze_point_on_display_area, 2));
if gaze_clock == "host"
    gaze_time_s = G.time_s;
else
    gaze_time_s = (G.system_time_stamp - G.system_time_stamp(1)) * 1e-6;
end
valid = left_valid & right_valid;
gaze_mm = 0.5 * (left_mm(valid, 1:2) + right_mm(valid, 1:2));
Gt = gaze_time_s(valid);
Gx = calibration.manual_coppelia_reference_xy_m(1) + ...
    (gaze_mm(:, 1) - calibration.manual_tobii_reference_xy_mm(1)) * 1e-3;
Gy = calibration.manual_coppelia_reference_xy_m(2) + ...
    (gaze_mm(:, 2) - calibration.manual_tobii_reference_xy_mm(2)) * 1e-3;

% Feature thresholds as stage 1 (half extent 0.20 m, the rest default)
config = classifier_feature_bank_fun("config", ...
    calibration.manual_coppelia_reference_xy_m);
config.workspace_half_extent_m = 0.20;

% Windows as stage 1: [start, start + W), stepped, inside the edge trim
first_start_s = max(min(Gt), min(Pt)) + edge_trim_s;
last_end_s = min(max(Gt), max(Pt)) - edge_trim_s;
window_count = ceil((last_end_s - window_size_s - first_start_s) / ...
    window_step_s);
window_start_s = first_start_s + (0:window_count - 1)' * window_step_s;
window_end_s = window_start_s + window_size_s;

% Feature per window, from its own bank
feature_value = NaN(window_count, 1);
for k = 1:window_count
    r = Pt >= window_start_s(k) & Pt < window_end_s(k);
    g = Gt >= window_start_s(k) & Gt < window_end_s(k);
    if nnz(r) < minimum_robot_samples || nnz(g) < minimum_gaze_samples
        continue;
    end
    if feature_bank == "robot"
        f = classifier_feature_bank_fun("robot", config, Px(r), Py(r), ...
            Pt(r), Vx(r), Vy(r), Fx(r), Fy(r), Wmag(r), Vcx(r), Vcy(r));
    elseif feature_bank == "gaze"
        f = classifier_feature_bank_fun("gaze", config, Gx(g), Gy(g), ...
            Gt(g), Px(r), Py(r), Pt(r));
    else
        f = classifier_feature_bank_fun("joint", config, Gx(g), Gy(g), ...
            Gt(g), Px(r), Py(r), Pt(r), Vx(r), Vy(r), Fx(r), Fy(r), ...
            Wmag(r), Vcx(r), Vcy(r));
    end
    feature_value(k) = f.(feature_name);
end

% Hand label: Fine = 1, Gross = 0, None = NaN
reference_label = NaN(size(Pt));
reference_label(R.label == "Fine") = 1;
reference_label(R.label == "Gross") = 0;

%% Plot
figure('Name', sprintf('shape_%s', trial_tag));
hold on;
plot(outer_xy_m(:, 1), outer_xy_m(:, 2), 'k');
plot(inner_xy_m(:, 1), inner_xy_m(:, 2), 'k');
plot(center_xy_m(:, 1), center_xy_m(:, 2), 'b--');
axis equal;
xlabel('x [m]');
ylabel('y [m]');
title(sprintf('%s %s, CoppeliaSim frame', bandwidth, ...
    replace(shape, "_", " ")));
legend(["outer edge", "inner edge", "centerline"]);
grid on;

figure('Name', sprintf('label_and_%s_%s_%s', feature_bank, feature_name, ...
    trial_tag));

yyaxis left;
plot(Pt, reference_label, 'r');
yticks([0, 1]);
yticklabels(["Gross", "Fine"]);
ylim([-0.2, 1.2]);
ylabel('hand label');
set(gca, 'YColor', 'r');

yyaxis right;
plot(window_end_s, feature_value, 'b');
ylabel(replace(feature_bank + " " + feature_name, "_", " "));
set(gca, 'YColor', 'b');

xlabel('time [s] (feature at window end)');
title({sprintf('s%d, %s %s, %s', subject_id, bandwidth, ...
    replace(shape, "_", " "), replace(direction, "_", " ")), ...
    sprintf('W = %.2f s, step %.2f s, gaze clock: %s', window_size_s, ...
    window_step_s, gaze_clock)});
legend(["ref label", "feature"]);
grid on;

figure('Name', sprintf('x_and_%s_%s_%s', feature_bank, feature_name, ...
    trial_tag));

yyaxis left;
plot(Pt, Px, 'r');
ylabel('TCP x [m]');
set(gca, 'YColor', 'r');

yyaxis right;
plot(window_end_s, feature_value, 'b');
ylabel(replace(feature_bank + " " + feature_name, "_", " "));
set(gca, 'YColor', 'b');

xlabel('time [s] (feature at window end)');
title({sprintf('s%d, %s %s, %s', subject_id, bandwidth, ...
    replace(shape, "_", " "), replace(direction, "_", " ")), ...
    sprintf('W = %.2f s, step %.2f s, gaze clock: %s', window_size_s, ...
    window_step_s, gaze_clock)});
legend(["TCP x", "feature"]);
grid on;

figure('Name', sprintf('y_and_%s_%s_%s', feature_bank, feature_name, ...
    trial_tag));

yyaxis left;
plot(Pt, Py, 'r');
ylabel('TCP y [m]');
set(gca, 'YColor', 'r');

yyaxis right;
plot(window_end_s(1:end-1,1), diff(feature_value), 'b');
ylabel(replace(feature_bank + " " + feature_name, "_", " "));
set(gca, 'YColor', 'b');

xlabel('time [s] (feature at window end)');
title({sprintf('s%d, %s %s, %s', subject_id, bandwidth, ...
    replace(shape, "_", " "), replace(direction, "_", " ")), ...
    sprintf('W = %.2f s, step %.2f s, gaze clock: %s', window_size_s, ...
    window_step_s, gaze_clock)});
legend(["TCP y", "feature"]);
grid on;
