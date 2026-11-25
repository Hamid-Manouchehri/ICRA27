%% Replay one Gated trial: a logged feature over time and on the shape.
% Top: TCP path on the shape band, colored by the feature value the
% controller logged (black dot = TCP now). Bottom: the feature vs time,
% gray = fine area (fine_mask_fun), red line = replay time.
%
% Inputs:
%   - data/trial_manifest.csv (shape_obj and offset of the shape)
%   - data/raw_data/<Gated robot CSV, built in User Setting>
%   - data/shapes/<shape_obj>
%
% Outputs:
%   - animation only, nothing written to disk
%
% Depends on:
%   - functions/read_shape_band_obj.m
%   - functions/fine_mask_fun.m

clc;
clear;
close all;

script_directory = fileparts(mfilename('fullpath'));
addpath(fullfile(script_directory, 'functions'));
data_directory = fullfile(script_directory, '..', 'data');

%% User Setting
subject_id = 14;  % 14 (9-feature session, 2026-11-25)
shape = "ellipse";  % ellipse, pear, fine_gross
bandwidth = "wide";  % narrow, wide
feature_column = "gaze_gaze_speed_lag1_autocorrelation";  % logged column:
% gaze_gaze_path_efficiency, gaze_gaze_speed_lag1_autocorrelation,
% gaze_p90_gaze_ee_distance, robot_speed_lag1_autocorrelation,
% robot_std_curvature, robot_power_law_r2,
% robot_mean_heading_rate_last_0p3s, joint_mean_velocity_cosine_similarity,
% joint_mean_lookahead_distance, fine_probability, bd_applied_Ns_m

time_window_s = [0, Inf];  % replayed part of the trial [s]
playback_speed = 2;  % 1 = real time
frame_step_samples = 25;  % samples per frame (500 Hz log: 25 = 50 ms)

read_robot_csv = fullfile(data_directory, 'raw_data', sprintf(['ur5e_' ...
    'gaze_assisted_chen_vac_2d_9feat_held_out_%s_and_s%d_on_%s_%s_' ...
    'shape.csv'], shape, subject_id, bandwidth, shape));
manifest_file = fullfile(data_directory, 'trial_manifest.csv');
shape_directory = fullfile(data_directory, 'shapes');

% End User Setting
%% Main Body

M = readtable(manifest_file, 'TextType', 'string');
trial = M(M.subject == subject_id & M.shape == shape & ...
    M.bandwidth == bandwidth, :);
read_shape_obj = fullfile(shape_directory, trial.shape_obj(1));

fprintf('reading:\n  %s\n  %s\n  %s\n', manifest_file, read_robot_csv, ...
    read_shape_obj);
fprintf('writing:\n  nothing (animation only)\n');

T = readtable(read_robot_csv);
time_s = T.time_s - T.time_s(1);
x_m = T.coppeliasim_x_m;
y_m = T.coppeliasim_y_m;
value = T.(feature_column);
dt_s = median(diff(time_s));

% Shape band in the CoppeliaSim frame.
[outer_xy_m, inner_xy_m] = read_shape_band_obj(read_shape_obj, 5e-4);
offset_xy_m = [trial.offset_x(1), trial.offset_y(1)];
outer_xy_m = outer_xy_m + offset_xy_m;
inner_xy_m = inner_xy_m + offset_xy_m;

% Fine-area periods, for the gray patches.
fine = fine_mask_fun(x_m, y_m, ...
    find(["fine_gross", "pear", "ellipse"] == shape));
edges = diff([0; double(fine); 0]);
fine_first = find(edges == 1);
fine_last = find(edges == -1) - 1;

first_index = find(time_s >= time_window_s(1), 1);
last_index = find(time_s <= time_window_s(2), 1, 'last');
shown = first_index:last_index;
value_limits = [min(value(shown)), max(value(shown))];
y_limits = value_limits + [-0.05, 0.05] * diff(value_limits);

%% Plot
figure('Name', sprintf('replay_%s_s%d_%s_%s', feature_column, ...
    subject_id, bandwidth, shape), 'Color', 'w');

subplot(3, 1, [1, 2]);
hold on;
plot(outer_xy_m([1:end, 1], 1), outer_xy_m([1:end, 1], 2), 'k');
plot(inner_xy_m([1:end, 1], 1), inner_xy_m([1:end, 1], 2), 'k');
plot(x_m(shown), y_m(shown), 'Color', [0.85, 0.85, 0.85]);
trail = scatter(x_m(first_index), y_m(first_index), 15, ...
    value(first_index), 'filled');
cursor = plot(x_m(first_index), y_m(first_index), 'ko', ...
    'MarkerFaceColor', 'k');
axis equal;
xlim([min(outer_xy_m(:, 1)), max(outer_xy_m(:, 1))] + [-0.01, 0.01]);
ylim([min(outer_xy_m(:, 2)), max(outer_xy_m(:, 2))] + [-0.01, 0.01]);
caxis(value_limits);
color_bar = colorbar;
color_bar.Label.String = feature_column;
color_bar.Label.Interpreter = 'none';
xlabel('x [m]');
ylabel('y [m]');
grid on;
shape_title = title('', 'Interpreter', 'none');

subplot(3, 1, 3);
hold on;
for s = 1:numel(fine_first)
    fine_patch = patch(time_s([fine_first(s), fine_last(s), ...
        fine_last(s), fine_first(s)])', y_limits([1, 1, 2, 2]), ...
        [0.9, 0.9, 0.9], 'EdgeColor', 'none');
end
whole_line = plot(time_s(shown), value(shown), 'Color', [0.6, 0.6, 0.6]);
played_line = plot(NaN, NaN, 'b');
time_line = plot(time_s([first_index, first_index]), y_limits, 'r');
xlim(time_s([first_index, last_index]));
ylim(y_limits);
xlabel('time [s]');
ylabel(feature_column, 'Interpreter', 'none');
grid on;
legend([fine_patch, whole_line, played_line, time_line], ...
    {'fine area (fine_mask_fun)', 'whole trial', 'replayed', 'now'}, ...
    'Interpreter', 'none', 'Location', 'eastoutside');

for i = first_index:frame_step_samples:last_index
    if ~ishandle(cursor)
        break;  % figure closed
    end

    played = first_index:frame_step_samples:i;
    set(trail, 'XData', x_m(played), 'YData', y_m(played), ...
        'CData', value(played));
    set(cursor, 'XData', x_m(i), 'YData', y_m(i));
    set(played_line, 'XData', time_s(first_index:i), ...
        'YData', value(first_index:i));
    set(time_line, 'XData', time_s([i, i]));
    shape_title.String = sprintf(['s%d Gated, %s %s: %s = %.3g at ' ...
        't = %.1f s'], subject_id, bandwidth, shape, feature_column, ...
        value(i), time_s(i));

    drawnow;
    pause(frame_step_samples * dt_s / playback_speed);
end
