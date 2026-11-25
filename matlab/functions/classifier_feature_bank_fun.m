function out = classifier_feature_bank_fun(bank, varargin)
%CLASSIFIER_FEATURE_BANK_FUN MATLAB port of scripts/classifier_feature_bank.py:
% the 251 windowed features (102 gaze + 98 robot + 51 joint) and the two
% stage-1 extras (DSJ, mean EE speed), with the same names, order,
% formulas and NaN rules as the Python file (numpy's gradient and
% percentile rules reproduced).
%
% Inputs:
%   - bank: "config" | "gaze" | "robot" | "joint" | "extras"
%   - "config": center_xy_m [m] -> default FeatureConfig (stage 1 sets
%     workspace_half_extent_m = 0.20)
%   - "gaze":   config, Gx, Gy, Gt, Ex, Ey, Et (gaze and EE position [m],
%     their times [s])
%   - "robot":  config, Px, Py, Pt, Vx, Vy, Fx, Fy, Wmag, Vcx, Vcy
%   - "joint":  config, Gx, Gy, Gt, Px, Py, Pt, Vx, Vy, Fx, Fy, Wmag, Vcx,
%     Vcy
%   - "extras": x_m, y_m, Pt, Px, Py (robot-base and CoppeliaSim position)
%
% Outputs:
%   - struct, one field per feature (bank name, no prefix) in the Python
%     order; or the config struct
%
% Depends on:
%   - none (ported from scripts/classifier_feature_bank.py at ef0f749 plus
%     the 2026-11-09 joint gaze-velocity fix and the 2026-11-13 robot
%     features 097-098)

switch string(bank)
    case "config"
        out = default_config(varargin{1});
    case "gaze"
        out = gaze_bank(varargin{:});
    case "robot"
        out = robot_bank(varargin{:});
    case "joint"
        out = joint_bank(varargin{:});
    case "extras"
        out = extras(varargin{:});
    otherwise
        error('unknown bank "%s"', bank);
end
end


%% ---------------- configuration ----------------
function c = default_config(center_xy_m)
c = struct('workspace_center_xy_m', center_xy_m(:)', ...
    'workspace_half_extent_m', 0.15, ...
    'low_speed_threshold_m_s', 0.05, 'high_speed_threshold_m_s', 0.30, ...
    'close_thresholds_m', [0.01, 0.02, 0.05], ...
    'spatial_bin_count_coarse', 10, 'spatial_bin_count_fine', 40, ...
    'robot_low_speed_threshold_m_s', 0.02, ...
    'robot_high_speed_threshold_m_s', 0.08, ...
    'robot_spatial_bin_count_coarse', 10, ...
    'robot_spatial_bin_count_fine', 40, ...
    'joint_close_threshold_m', 0.02);
end


%% ---------------- gaze bank (102) ----------------
function f = gaze_bank(c, Gx, Gy, Gt, Ex, Ey, Et)
Gx = col(Gx); Gy = col(Gy); Gt = col(Gt);
cx = c.workspace_center_xy_m(1); cy = c.workspace_center_xy_m(2);
h = c.workspace_half_extent_m;
low_v = c.low_speed_threshold_m_s; high_v = c.high_speed_threshold_m_s;
close_m = c.close_thresholds_m;
bins_coarse = c.spatial_bin_count_coarse; bins_fine = c.spatial_bin_count_fine;
f = struct();

% 001-024: gaze position distribution
f.mean_gaze_x = safe_mean(Gx);
f.mean_gaze_y = safe_mean(Gy);
f.std_gaze_x = safe_std(Gx);
f.std_gaze_y = safe_std(Gy);
f.variance_gaze_x = safe_variance(Gx);
f.variance_gaze_y = safe_variance(Gy);
f.minimum_gaze_x = safe_minimum(Gx);
f.maximum_gaze_x = safe_maximum(Gx);
f.range_gaze_x = safe_range(Gx);
f.minimum_gaze_y = safe_minimum(Gy);
f.maximum_gaze_y = safe_maximum(Gy);
f.range_gaze_y = safe_range(Gy);
f.median_gaze_x = safe_median(Gx);
f.median_gaze_y = safe_median(Gy);
f.iqr_gaze_x = safe_interquartile_range(Gx);
f.iqr_gaze_y = safe_interquartile_range(Gy);
f.mad_gaze_x = safe_median_absolute_deviation(Gx);
f.mad_gaze_y = safe_median_absolute_deviation(Gy);
f.skewness_gaze_x = safe_skewness(Gx);
f.skewness_gaze_y = safe_skewness(Gy);
f.kurtosis_gaze_x = safe_kurtosis(Gx);
f.kurtosis_gaze_y = safe_kurtosis(Gy);
f.covariance_gaze_xy = safe_covariance(Gx, Gy);
f.correlation_gaze_xy = pearson_correlation(Gx, Gy);

% 025-029: dispersion / path
f.gaze_dispersion_rms = safe_root_mean_square( ...
    hypot(Gx - safe_mean(Gx), Gy - safe_mean(Gy)));
f.bcea_68 = bcea_68(Gx, Gy);
[x, y, t] = clean_planar_time_series(Gx, Gy, Gt);
f.gaze_path_length = planar_path_length(x, y);
f.gaze_net_displacement = planar_net_displacement(x, y);
f.gaze_path_efficiency = safe_ratio( ...
    planar_net_displacement(x, y), planar_path_length(x, y));

% 030-043: gaze speed / acceleration / jerk
m = calculate_planar_motion(Gx, Gy, Gt);
f.mean_gaze_speed = safe_mean(m.speed);
f.std_gaze_speed = safe_std(m.speed);
f.max_gaze_speed = safe_maximum(m.speed);
f.median_gaze_speed = safe_median(m.speed);
f.p90_gaze_speed = percentile_value(m.speed, 90);
f.rms_gaze_speed = safe_root_mean_square(m.speed);
f.mean_gaze_acceleration = safe_mean(m.acceleration);
f.std_gaze_acceleration = safe_std(m.acceleration);
f.max_gaze_acceleration = safe_maximum(m.acceleration);
f.rms_gaze_acceleration = safe_root_mean_square(m.acceleration);
f.mean_gaze_jerk = safe_mean(m.jerk);
f.std_gaze_jerk = safe_std(m.jerk);
f.max_gaze_jerk = safe_maximum(m.jerk);
f.rms_gaze_jerk = safe_root_mean_square(m.jerk);

% 044-047: velocity components
f.mean_gaze_velocity_x = safe_mean(m.velocity_x);
f.mean_gaze_velocity_y = safe_mean(m.velocity_y);
f.std_gaze_velocity_x = safe_std(m.velocity_x);
f.std_gaze_velocity_y = safe_std(m.velocity_y);

% 048-050: direction
f.mean_gaze_direction = circular_mean(m.direction);
f.gaze_direction_concentration = circular_concentration(m.direction);
f.mean_absolute_direction_change = mean_absolute_direction_change(m.direction);

% 051-054: speed-threshold fractions / event counts
f.low_speed_fraction = safe_mean(double(m.speed < low_v));
f.high_speed_fraction = safe_mean(double(m.speed > high_v));
f.high_speed_event_count = count_true_runs(m.speed > high_v);
f.low_speed_event_count = count_true_runs(m.speed < low_v);

% 055-057: gaze sample quality
f.gaze_missing_time_fraction = missing_time_fraction(t);
f.gaze_gap_count = sample_gap_count(t);
f.gaze_sample_rate = sample_rate(t);

% 058-061: 10x10-equivalent entropy over the workspace box
f.gaze_x_shannon_entropy = one_dimensional_display_entropy( ...
    Gx, cx, h, bins_coarse);
f.gaze_y_shannon_entropy = one_dimensional_display_entropy( ...
    Gy, cy, h, bins_coarse);
states = spatial_gaze_states(Gx, Gy, cx, cy, h, bins_coarse);
f.stationary_shannon_entropy = shannon_entropy_from_states( ...
    states, bins_coarse ^ 2);
f.transitional_shannon_entropy = transition_shannon_entropy( ...
    states, bins_coarse ^ 2);

% 062-065: workspace-center distance / bounds ("display" = workspace box)
r_center = hypot(Gx - cx, Gy - cy);
f.mean_distance_from_display_center = safe_mean(r_center);
f.std_distance_from_display_center = safe_std(r_center);
f.display_center_fraction = safe_mean(double(r_center <= 0.5 * h));
f.outside_display_fraction = safe_mean(double(Gx < cx - h | ...
    Gx > cx + h | Gy < cy - h | Gy > cy + h));

% 066-070: crossings / autocorrelation
f.gaze_x_mean_crossing_count = mean_crossing_count(Gx);
f.gaze_y_mean_crossing_count = mean_crossing_count(Gy);
f.gaze_x_lag1_autocorrelation = lag_one_autocorrelation(Gx);
f.gaze_y_lag1_autocorrelation = lag_one_autocorrelation(Gy);
f.gaze_speed_lag1_autocorrelation = lag_one_autocorrelation(m.speed);

% 071-074: relative (gaze - EE) offsets
s = synchronize_gaze_and_end_effector(Gx, Gy, Gt, Ex, Ey, Et);
rx = s.gx - s.ex; ry = s.gy - s.ey; d = hypot(rx, ry);
f.mean_relative_x = safe_mean(rx);
f.mean_relative_y = safe_mean(ry);
f.std_relative_x = safe_std(rx);
f.std_relative_y = safe_std(ry);

% 075-086: gaze-to-EE distance stats / close-fraction bands
f.mean_gaze_ee_distance = safe_mean(d);
f.std_gaze_ee_distance = safe_std(d);
f.median_gaze_ee_distance = safe_median(d);
f.max_gaze_ee_distance = safe_maximum(d);
f.rms_gaze_ee_distance = safe_root_mean_square(d);
f.p90_gaze_ee_distance = percentile_value(d, 90);
f.min_gaze_ee_distance = safe_minimum(d);
f.final_gaze_ee_distance = last_value(d);
f.gaze_ee_distance_slope = linear_slope(s.t, d);
f.fraction_within_0p05 = safe_mean(double(d <= close_m(1)));
f.fraction_within_0p10 = safe_mean(double(d <= close_m(2)));
f.fraction_within_0p20 = safe_mean(double(d <= close_m(3)));

% 087-095: gaze-EE correlation / alignment
f.gaze_ee_x_correlation = pearson_correlation(s.gx, s.ex);
f.gaze_ee_y_correlation = pearson_correlation(s.gy, s.ey);
gm = calculate_planar_motion(s.gx, s.gy, s.t);
em = calculate_planar_motion(s.ex, s.ey, s.t);
f.gaze_ee_speed_correlation = pearson_correlation(gm.speed, em.speed);
f.relative_path_length = planar_path_length(rx, ry);
rm = calculate_planar_motion(rx, ry, s.t);
f.mean_relative_speed = safe_mean(rm.speed);
f.std_relative_speed = safe_std(rm.speed);
cosine = velocity_cosine(gm, em.velocity_x, em.velocity_y, em.speed);
f.mean_velocity_cosine_similarity = safe_mean(cosine);
f.aligned_velocity_fraction = safe_mean(double(cosine > 0));
f.gaze_to_ee_speed_ratio = safe_ratio(safe_mean(gm.speed), safe_mean(em.speed));

% 096-100: cross-correlation / lead-lag (+ lag = gaze leads)
[f.max_x_cross_correlation, f.x_lead_at_max_correlation_s] = ...
    best_lagged_correlation(s.gx, s.ex, s.t, 0.25);
[f.max_y_cross_correlation, f.y_lead_at_max_correlation_s] = ...
    best_lagged_correlation(s.gy, s.ey, s.t, 0.25);
moving = em.speed > 1e-9;
lead = nan(size(em.speed));
lead(moving) = (rx(moving) .* em.velocity_x(moving) + ...
    ry(moving) .* em.velocity_y(moving)) ./ em.speed(moving);
f.mean_gaze_lead_along_ee_motion = safe_mean(lead);

% 101-102: 40x40-equivalent entropy over the workspace box
states = spatial_gaze_states(Gx, Gy, cx, cy, h, bins_fine);
f.stationary_shannon_entropy_40x40 = shannon_entropy_from_states( ...
    states, bins_fine ^ 2);
f.transitional_shannon_entropy_40x40 = transition_shannon_entropy( ...
    states, bins_fine ^ 2);
end


%% ---------------- robot bank (98) ----------------
function f = robot_bank(c, Px, Py, Pt, Vx, Vy, Fx, Fy, Wmag, Vcx, Vcy)
Px = col(Px); Py = col(Py); Pt = col(Pt); Vx = col(Vx); Vy = col(Vy);
Fx = col(Fx); Fy = col(Fy); Wmag = col(Wmag); Vcx = col(Vcx); Vcy = col(Vcy);
low_v = c.robot_low_speed_threshold_m_s;
high_v = c.robot_high_speed_threshold_m_s;
bins_coarse = c.robot_spatial_bin_count_coarse;
bins_fine = c.robot_spatial_bin_count_fine;
f = struct();

% 001-024: position distribution
f.mean_position_x = safe_mean(Px);
f.mean_position_y = safe_mean(Py);
f.std_position_x = safe_std(Px);
f.std_position_y = safe_std(Py);
f.variance_position_x = safe_variance(Px);
f.variance_position_y = safe_variance(Py);
f.minimum_position_x = safe_minimum(Px);
f.maximum_position_x = safe_maximum(Px);
f.range_position_x = safe_range(Px);
f.minimum_position_y = safe_minimum(Py);
f.maximum_position_y = safe_maximum(Py);
f.range_position_y = safe_range(Py);
f.median_position_x = safe_median(Px);
f.median_position_y = safe_median(Py);
f.iqr_position_x = safe_interquartile_range(Px);
f.iqr_position_y = safe_interquartile_range(Py);
f.mad_position_x = safe_median_absolute_deviation(Px);
f.mad_position_y = safe_median_absolute_deviation(Py);
f.skewness_position_x = safe_skewness(Px);
f.skewness_position_y = safe_skewness(Py);
f.kurtosis_position_x = safe_kurtosis(Px);
f.kurtosis_position_y = safe_kurtosis(Py);
f.covariance_position_xy = safe_covariance(Px, Py);
f.correlation_position_xy = pearson_correlation(Px, Py);

% 025-029: dispersion / path
f.position_dispersion_rms = safe_root_mean_square( ...
    hypot(Px - safe_mean(Px), Py - safe_mean(Py)));
f.position_bcea_68 = bcea_68(Px, Py);
[x, y, t] = clean_planar_time_series(Px, Py, Pt);
path_length_m = planar_path_length(x, y);
f.path_length = path_length_m;
f.net_displacement = planar_net_displacement(x, y);
f.path_efficiency = safe_ratio(planar_net_displacement(x, y), path_length_m);

% 030-043: speed / acceleration / jerk (from measured velocity)
m = calculate_robot_motion(Vx, Vy, Pt);
f.mean_speed = safe_mean(m.speed);
f.std_speed = safe_std(m.speed);
f.max_speed = safe_maximum(m.speed);
f.median_speed = safe_median(m.speed);
f.p90_speed = percentile_value(m.speed, 90);
f.rms_speed = safe_root_mean_square(m.speed);
f.mean_acceleration = safe_mean(m.acceleration);
f.std_acceleration = safe_std(m.acceleration);
f.max_acceleration = safe_maximum(m.acceleration);
f.rms_acceleration = safe_root_mean_square(m.acceleration);
f.mean_jerk = safe_mean(m.jerk);
f.std_jerk = safe_std(m.jerk);
f.max_jerk = safe_maximum(m.jerk);
f.rms_jerk = safe_root_mean_square(m.jerk);

% 044-047: velocity components
f.mean_velocity_x = safe_mean(Vx);
f.mean_velocity_y = safe_mean(Vy);
f.std_velocity_x = safe_std(Vx);
f.std_velocity_y = safe_std(Vy);

% 048-050: direction
f.mean_direction = circular_mean(m.direction);
f.direction_concentration = circular_concentration(m.direction);
f.mean_absolute_direction_change = mean_absolute_direction_change(m.direction);

% 051-054: speed-threshold fractions / event counts
f.low_speed_fraction = safe_mean(double(m.speed < low_v));
f.high_speed_fraction = safe_mean(double(m.speed > high_v));
f.high_speed_event_count = count_true_runs(m.speed > high_v);
f.low_speed_event_count = count_true_runs(m.speed < low_v);

% 055-057: sample quality
f.missing_time_fraction = missing_time_fraction(t);
f.gap_count = sample_gap_count(t);
f.sample_rate = sample_rate(t);

% 058-061: 10x10-equivalent entropy over this window's own range
f.position_x_shannon_entropy = one_dimensional_entropy_over_range( ...
    Px, bins_coarse);
f.position_y_shannon_entropy = one_dimensional_entropy_over_range( ...
    Py, bins_coarse);
states = spatial_states_over_range(Px, Py, bins_coarse);
f.stationary_shannon_entropy = shannon_entropy_from_states( ...
    states, bins_coarse ^ 2);
f.transitional_shannon_entropy = transition_shannon_entropy( ...
    states, bins_coarse ^ 2);

% 062-066: crossings / autocorrelation
f.position_x_mean_crossing_count = mean_crossing_count(Px);
f.position_y_mean_crossing_count = mean_crossing_count(Py);
f.position_x_lag1_autocorrelation = lag_one_autocorrelation(Px);
f.position_y_lag1_autocorrelation = lag_one_autocorrelation(Py);
f.speed_lag1_autocorrelation = lag_one_autocorrelation(m.speed);

% 067-073: curvature
f.mean_curvature = safe_mean(m.curvature);
f.std_curvature = safe_std(m.curvature);
f.median_absolute_curvature = safe_median(abs(m.curvature));
f.max_absolute_curvature = safe_maximum(abs(m.curvature));
f.mean_curvature_dot = safe_mean(m.curvature_dot);
f.std_curvature_dot = safe_std(m.curvature_dot);
valid_curvature = m.curvature(isfinite(m.curvature));
if numel(valid_curvature) < 2 || ~isfinite(path_length_m) || ...
        path_length_m <= 0
    f.curvature_sign_reversal_rate = NaN;
else
    f.curvature_sign_reversal_rate = ...
        sum(diff(sign(valid_curvature)) ~= 0) / path_length_m;
end

% 074-075: power-law fit
[f.power_law_r2, f.power_law_exponent] = fit_power_law(m.speed, m.curvature);

% 076-080: angular speed
f.mean_angular_speed = safe_mean(Wmag);
f.std_angular_speed = safe_std(Wmag);
f.max_angular_speed = safe_maximum(Wmag);
f.rms_angular_speed = safe_root_mean_square(Wmag);
f.angular_speed_lag1_autocorrelation = lag_one_autocorrelation(Wmag);

% 081-082: 40x40-equivalent entropy over this window's own range
states = spatial_states_over_range(Px, Py, bins_fine);
f.stationary_shannon_entropy_40x40 = shannon_entropy_from_states( ...
    states, bins_fine ^ 2);
f.transitional_shannon_entropy_40x40 = transition_shannon_entropy( ...
    states, bins_fine ^ 2);

% 083-091: force (damping-confounded)
force_n = hypot(Fx, Fy);
f.mean_force_magnitude = safe_mean(force_n);
f.std_force_magnitude = safe_std(force_n);
f.max_force_magnitude = safe_maximum(force_n);
f.median_force_magnitude = safe_median(force_n);
f.rms_force_magnitude = safe_root_mean_square(force_n);
f.mean_force_x = safe_mean(Fx);
f.mean_force_y = safe_mean(Fy);
f.std_force_x = safe_std(Fx);
f.std_force_y = safe_std(Fy);

% 092-093: power (damping-confounded)
power_w = Fx .* Vx + Fy .* Vy;
f.mean_power = safe_mean(power_w);
f.std_power = safe_std(power_w);

% 094-096: command tracking (damping-confounded)
tracking_error = hypot(Vcx - Vx, Vcy - Vy);
f.mean_tracking_error = safe_mean(tracking_error);
f.std_tracking_error = safe_std(tracking_error);
f.commanded_actual_speed_correlation = pearson_correlation( ...
    hypot(Vcx, Vcy), hypot(Vx, Vy));

% 097-098: recent slowing and turning, over the window's end (2026-11-13)
f.speed_drop_last_0p3s = speed_drop_last_0p3s(Vx, Vy, Pt);
f.mean_heading_rate_last_0p3s = mean_heading_rate_last_0p3s(Vx, Vy, Pt);
end


%% ---------------- joint bank (51) ----------------
function f = joint_bank(c, Gx, Gy, Gt, Px, Py, Pt, Vx, Vy, Fx, Fy, Wmag, ...
    Vcx, Vcy)
close_m = c.joint_close_threshold_m;
s = synchronize_robot_onto_gaze(Gx, Gy, Gt, Px, Py, Pt, Vx, Vy, Fx, Fy, ...
    Wmag, Vcx, Vcy);
rx = s.gaze_x - s.robot_x; ry = s.gaze_y - s.robot_y;
d = hypot(rx, ry);
f = struct();

% 001-030: gaze-vs-robot position/speed relationship
f.mean_gaze_ee_distance = safe_mean(d);
f.std_gaze_ee_distance = safe_std(d);
f.median_gaze_ee_distance = safe_median(d);
f.max_gaze_ee_distance = safe_maximum(d);
f.rms_gaze_ee_distance = safe_root_mean_square(d);
f.p90_gaze_ee_distance = percentile_value(d, 90);
f.min_gaze_ee_distance = safe_minimum(d);
f.final_gaze_ee_distance = last_value(d);
f.gaze_ee_distance_slope = linear_slope(s.time_s, d);
f.mean_relative_x = safe_mean(rx);
f.mean_relative_y = safe_mean(ry);
f.std_relative_x = safe_std(rx);
f.std_relative_y = safe_std(ry);
f.relative_path_length = planar_path_length(rx, ry);
if numel(s.time_s) >= 2
    rm = calculate_robot_motion(np_gradient(rx, s.time_s), ...
        np_gradient(ry, s.time_s), s.time_s);
    relative_speed = rm.speed;
else
    relative_speed = [];
end
f.mean_relative_speed = safe_mean(relative_speed);
f.std_relative_speed = safe_std(relative_speed);
f.fraction_within_0p01 = safe_mean(double(d <= 0.01));
f.fraction_within_0p02 = safe_mean(double(d <= 0.02));
f.fraction_within_0p05 = safe_mean(double(d <= 0.05));
f.gaze_ee_x_correlation = pearson_correlation(s.gaze_x, s.robot_x);
f.gaze_ee_y_correlation = pearson_correlation(s.gaze_y, s.robot_y);
% gaze has no measured velocity: differentiate position (2026-11-09 fix)
gm = calculate_planar_motion(s.gaze_x, s.gaze_y, s.time_s);
f.gaze_ee_speed_correlation = pearson_correlation(gm.speed, s.speed);
cosine = velocity_cosine(gm, s.velocity_x, s.velocity_y, s.speed);
f.mean_velocity_cosine_similarity = safe_mean(cosine);
f.aligned_velocity_fraction = safe_mean(double(cosine > 0));
f.gaze_to_ee_speed_ratio = safe_ratio(safe_mean(gm.speed), safe_mean(s.speed));
[f.max_x_cross_correlation, f.x_lead_at_max_correlation_s] = ...
    best_lagged_correlation(s.gaze_x, s.robot_x, s.time_s, 0.25);
[f.max_y_cross_correlation, f.y_lead_at_max_correlation_s] = ...
    best_lagged_correlation(s.gaze_y, s.robot_y, s.time_s, 0.25);
moving = s.speed > 1e-9;
lead = nan(size(s.speed));
lead(moving) = (rx(moving) .* s.velocity_x(moving) + ...
    ry(moving) .* s.velocity_y(moving)) ./ s.speed(moving);
f.mean_gaze_lead_along_ee_motion = safe_mean(lead);

% 031-036: gaze vs robot path curvature
f.correlation_gaze_ee_distance_curvature = pearson_correlation( ...
    d, abs(s.curvature));
f.correlation_gaze_speed_absolute_curvature = pearson_correlation( ...
    gm.speed, abs(s.curvature));
f.mean_curvature_when_gaze_close = curvature_conditioned_on_distance( ...
    d, s.curvature, true);
f.mean_curvature_when_gaze_far = curvature_conditioned_on_distance( ...
    d, s.curvature, false);
f.fraction_gaze_close_during_high_curvature = ...
    fraction_close_during_high_reference(d, abs(s.curvature), close_m);
angle_to_velocity_deg = signed_angle_series(s.velocity_x, s.velocity_y, ...
    rx, ry);
f.correlation_gaze_offset_angle_curvature = pearson_correlation( ...
    s.curvature, angle_to_velocity_deg);

% 037-042: gaze vs robot force (damping-confounded)
angle_to_force_deg = signed_angle_series(s.force_x, s.force_y, rx, ry);
angle_to_force_deg(s.force_magnitude < 0.5) = NaN;
f.angle_gaze_offset_to_force = safe_mean(angle_to_force_deg);
f.correlation_gaze_ee_distance_force = pearson_correlation( ...
    d, s.force_magnitude);
f.correlation_gaze_speed_force = pearson_correlation( ...
    gm.speed, s.force_magnitude);
f.mean_gaze_ee_distance_high_force = value_conditioned_on_reference( ...
    d, s.force_magnitude, false);
f.mean_gaze_ee_distance_low_force = value_conditioned_on_reference( ...
    d, s.force_magnitude, true);
f.fraction_gaze_close_during_high_force = ...
    fraction_close_during_high_reference(d, s.force_magnitude, close_m);

% 043-044: gaze vs robot angular speed
f.correlation_gaze_speed_angular_speed = pearson_correlation( ...
    gm.speed, s.angular_speed);
f.correlation_gaze_ee_distance_angular_speed = pearson_correlation( ...
    d, s.angular_speed);

% 045-046: gaze vs command-tracking error (damping-confounded)
f.correlation_gaze_speed_tracking_error = pearson_correlation( ...
    gm.speed, s.tracking_error);
f.correlation_gaze_ee_distance_tracking_error = pearson_correlation( ...
    d, s.tracking_error);

% 047-051: gaze lookahead along the robot's velocity direction
angle_to_velocity_deg(s.speed < 0.005) = NaN;
f.angle_gaze_offset_to_velocity = safe_mean(angle_to_velocity_deg);
moving = s.speed >= 0.005;
lookahead = nan(size(s.speed));
lookahead(moving) = rx(moving) .* (s.velocity_x(moving) ./ s.speed(moving)) ...
    + ry(moving) .* (s.velocity_y(moving) ./ s.speed(moving));
f.mean_lookahead_distance = safe_mean(lookahead);
valid_lookahead = lookahead(isfinite(lookahead));
if isempty(valid_lookahead)
    f.fraction_gaze_ahead = NaN;
else
    f.fraction_gaze_ahead = mean(valid_lookahead > 0);
end
ratio = nan(size(lookahead));
ratio(moving) = lookahead(moving) ./ s.speed(moving);
f.lookahead_distance_over_speed = safe_mean(ratio);
f.lookahead_times_curvature = safe_mean(lookahead .* s.curvature);
end


%% ---------------- stage-1 extras ----------------
function f = extras(x_m, y_m, Pt, Px, Py)
f = struct();
f.DSJ = calculate_planar_dsj(x_m, y_m, Pt);
m = calculate_planar_motion(Px, Py, Pt);
f.mean_ee_speed_m_s = safe_mean(m.speed);
end

function value = calculate_planar_dsj(x_m, y_m, time_s)
m = calculate_planar_motion(x_m, y_m, time_s);
duration_s = safe_range(m.time_s);
path_length_m = planar_path_length(m.x, m.y);
if numel(m.time_s) < 4 || ~isfinite(duration_s) || duration_s <= 0 || ...
        ~isfinite(path_length_m) || path_length_m <= 1e-12 || ...
        any(~isfinite(m.jerk))
    value = NaN;
    return;
end
value = duration_s ^ 5 * trapz(m.time_s, m.jerk .^ 2) / path_length_m ^ 2;
end


%% ---------------- finite-value statistics ----------------
function v = col(x)
v = double(x(:));
end

function v = finite_values(x)
v = col(x);
v = v(isfinite(v));
end

function value = safe_mean(x)
v = finite_values(x);
value = NaN;
if ~isempty(v), value = mean(v); end
end

function value = safe_std(x)
v = finite_values(x);
value = NaN;
if numel(v) >= 2, value = std(v); end
end

function value = safe_variance(x)
value = safe_std(x) ^ 2;
end

function value = safe_minimum(x)
v = finite_values(x);
value = NaN;
if ~isempty(v), value = min(v); end
end

function value = safe_maximum(x)
v = finite_values(x);
value = NaN;
if ~isempty(v), value = max(v); end
end

function value = safe_range(x)
value = safe_maximum(x) - safe_minimum(x);
end

function value = safe_median(x)
v = finite_values(x);
value = NaN;
if ~isempty(v), value = median(v); end
end

function value = percentile_value(x, percentile)
% numpy.percentile, method 'linear' (virtual index n*q + (1-q) - 1)
v = sort(finite_values(x));
n = numel(v);
if n == 0, value = NaN; return; end
q = min(max(percentile, 0), 100) / 100;
virtual_index = n * q + (1 - q) - 1;
if virtual_index >= n - 1
    value = v(n);
elseif virtual_index < 0
    value = v(1);
else
    previous = floor(virtual_index);
    gamma = virtual_index - previous;
    a = v(previous + 1); b = v(previous + 2);
    if gamma >= 0.5
        value = b - (b - a) * (1 - gamma);
    else
        value = a + (b - a) * gamma;
    end
end
end

function value = safe_interquartile_range(x)
value = percentile_value(x, 75) - percentile_value(x, 25);
end

function value = safe_median_absolute_deviation(x)
v = finite_values(x);
value = NaN;
if ~isempty(v), value = median(abs(v - median(v))); end
end

function value = safe_skewness(x)
v = finite_values(x);
value = NaN;
if numel(v) < 3, return; end
centered = v - mean(v);
second_moment = mean(centered .^ 2);
if second_moment <= 0, return; end
value = mean(centered .^ 3) / second_moment ^ 1.5;
end

function value = safe_kurtosis(x)
v = finite_values(x);
value = NaN;
if numel(v) < 4, return; end
centered = v - mean(v);
second_moment = mean(centered .^ 2);
if second_moment <= 0, return; end
value = mean(centered .^ 4) / second_moment ^ 2;
end

function value = safe_covariance(a, b)
a = col(a); b = col(b);
valid = isfinite(a) & isfinite(b);
a = a(valid); b = b(valid);
value = NaN;
if numel(a) < 2, return; end
C = cov(a, b);
value = C(1, 2);
end

function value = pearson_correlation(a, b)
a = col(a); b = col(b);
valid = isfinite(a) & isfinite(b);
a = a(valid); b = b(valid);
value = NaN;
if numel(a) < 3, return; end
da = a - mean(a); db = b - mean(b);
denominator = sqrt(sum(da .^ 2) * sum(db .^ 2));
if denominator <= 0, return; end
value = sum(da .* db) / denominator;
end

function value = safe_root_mean_square(x)
v = finite_values(x);
value = NaN;
if ~isempty(v), value = sqrt(mean(v .^ 2)); end
end

function value = safe_ratio(numerator, denominator)
value = NaN;
if ~isfinite(numerator) || ~isfinite(denominator) || ...
        abs(denominator) <= 1e-12
    return;
end
value = numerator / denominator;
end

function value = last_value(x)
value = NaN;
if ~isempty(x), value = x(end); end
end

function value = bcea_68(x, y)
sigma_x = safe_std(x); sigma_y = safe_std(y);
rho_xy = pearson_correlation(x, y);
value = NaN;
if ~isfinite(sigma_x) || ~isfinite(sigma_y) || ~isfinite(rho_xy), return; end
ellipse_factor = -log(1.0 - 0.68);
value = 2.0 * pi * ellipse_factor * sigma_x * sigma_y * ...
    sqrt(max(0.0, 1.0 - rho_xy ^ 2));
end


%% ---------------- planar time series ----------------
function [x, y, t] = clean_planar_time_series(x, y, t)
% finite rows, sorted by time (stable), first of duplicate timestamps
x = col(x); y = col(y); t = col(t);
valid = isfinite(x) & isfinite(y) & isfinite(t);
x = x(valid); y = y(valid); t = t(valid);
[t, order] = sort(t);
x = x(order); y = y(order);
[~, first] = unique(t, 'first');
keep = sort(first);
x = x(keep); y = y(keep); t = t(keep);
end

function index = clean_time_indices(t)
t = col(t);
valid_index = find(isfinite(t));
[~, order] = sort(t(valid_index));
sorted_index = valid_index(order);
[~, first] = unique(t(sorted_index), 'first');
index = sorted_index(sort(first));
end

function g = np_gradient(f, x)
% numpy.gradient(f, x), edge_order 1 (uniform-spacing branch included)
f = col(f); x = col(x);
n = numel(f);
g = zeros(n, 1);
dx = diff(x);
if all(dx == dx(1))
    g(2:n - 1) = (f(3:n) - f(1:n - 2)) / (2 * dx(1));
    g(1) = (f(2) - f(1)) / dx(1);
    g(n) = (f(n) - f(n - 1)) / dx(1);
else
    dx1 = dx(1:end - 1); dx2 = dx(2:end);
    a = -dx2 ./ (dx1 .* (dx1 + dx2));
    b = (dx2 - dx1) ./ (dx1 .* dx2);
    c = dx1 ./ (dx2 .* (dx1 + dx2));
    g(2:n - 1) = a .* f(1:n - 2) + b .* f(2:n - 1) + c .* f(3:n);
    g(1) = (f(2) - f(1)) / dx(1);
    g(n) = (f(n) - f(n - 1)) / dx(end);
end
end

function m = calculate_planar_motion(x, y, t)
% derivatives from POSITION (gaze bank, extras)
[x, y, t] = clean_planar_time_series(x, y, t);
n = numel(t);
m = struct('x', x, 'y', y, 'time_s', t, 'velocity_x', nan(n, 1), ...
    'velocity_y', nan(n, 1), 'speed', nan(n, 1), ...
    'acceleration', nan(n, 1), 'jerk', nan(n, 1), 'direction', nan(n, 1));
if n < 2, return; end
vx = np_gradient(x, t); vy = np_gradient(y, t);
m.velocity_x = vx; m.velocity_y = vy; m.speed = hypot(vx, vy);
moving = m.speed > 1e-12;
m.direction(moving) = atan2(vy(moving), vx(moving));
if n < 3, return; end
ax = np_gradient(vx, t); ay = np_gradient(vy, t);
m.acceleration = hypot(ax, ay);
if n < 4, return; end
m.jerk = hypot(np_gradient(ax, t), np_gradient(ay, t));
end

function m = calculate_robot_motion(Vx, Vy, Pt)
% derivatives from MEASURED velocity; curvature NaN below 0.005 m/s
[Vx, Vy, Pt] = clean_planar_time_series(Vx, Vy, Pt);
n = numel(Pt);
m = struct('time_s', Pt, 'velocity_x', Vx, 'velocity_y', Vy, ...
    'speed', hypot(Vx, Vy), 'acceleration', nan(n, 1), ...
    'jerk', nan(n, 1), 'direction', nan(n, 1), 'curvature', nan(n, 1), ...
    'curvature_dot', nan(n, 1));
moving = m.speed > 1e-12;
m.direction(moving) = atan2(Vy(moving), Vx(moving));
if n < 3, return; end
ax = np_gradient(Vx, Pt); ay = np_gradient(Vy, Pt);
m.acceleration = hypot(ax, ay);
curvature = (Vx .* ay - Vy .* ax) ./ m.speed .^ 3;
curvature(m.speed < 0.005) = NaN;
m.curvature = curvature;
m.curvature_dot = np_gradient(curvature, Pt);
if n < 4, return; end
m.jerk = hypot(np_gradient(ax, Pt), np_gradient(ay, Pt));
end

function value = planar_path_length(x, y)
x = col(x); y = col(y);
valid = isfinite(x) & isfinite(y);
x = x(valid); y = y(valid);
value = NaN;
if numel(x) < 2, return; end
value = sum(hypot(diff(x), diff(y)));
end

function value = planar_net_displacement(x, y)
x = col(x); y = col(y);
valid = isfinite(x) & isfinite(y);
x = x(valid); y = y(valid);
value = NaN;
if numel(x) < 2, return; end
value = hypot(x(end) - x(1), y(end) - y(1));
end

function value = circular_mean(angles_rad)
a = finite_values(angles_rad);
value = NaN;
if ~isempty(a), value = atan2(mean(sin(a)), mean(cos(a))); end
end

function value = circular_concentration(angles_rad)
a = finite_values(angles_rad);
value = NaN;
if ~isempty(a), value = hypot(mean(cos(a)), mean(sin(a))); end
end

function value = mean_absolute_direction_change(direction)
change = diff(direction);
value = safe_mean(abs(atan2(sin(change), cos(change))));
end

function value = speed_drop_last_0p3s(Vx, Vy, Pt)
% ln(mean speed of the rest of the window + 0.001) - ln(mean speed of the
% last 0.3 s + 0.001); positive = slowing down, NaN if a part is empty
RECENT_S = 0.3;
SPEED_FLOOR_M_S = 1e-3;
[Vx, Vy, Pt] = clean_planar_time_series(Vx, Vy, Pt);
value = NaN;
if isempty(Pt), return; end
speed_m_s = hypot(Vx, Vy);
is_recent = Pt > Pt(end) - RECENT_S;
recent_speed_m_s = safe_mean(speed_m_s(is_recent));
earlier_speed_m_s = safe_mean(speed_m_s(~is_recent));
value = log(earlier_speed_m_s + SPEED_FLOOR_M_S) - ...
    log(recent_speed_m_s + SPEED_FLOOR_M_S);
end

function value = mean_heading_rate_last_0p3s(Vx, Vy, Pt)
% mean |turning rate| of the velocity direction in the last 0.3 s [rad/s]:
% velocity averaged in 0.02 s bins back from the last sample (16 bins,
% 15 turns); a turn counts only if its later bin moves at >= 0.01 m/s
RECENT_S = 0.3;
BIN_S = 0.02;
MINIMUM_SPEED_M_S = 0.01;
[Vx, Vy, Pt] = clean_planar_time_series(Vx, Vy, Pt);
value = NaN;
if isempty(Pt), return; end
bin_count = round(RECENT_S / BIN_S) + 1;
age_bin = floor((Pt(end) - Pt) / BIN_S);  % 0 = newest bin
bin_vx = nan(bin_count, 1);
bin_vy = nan(bin_count, 1);
for k = 1:bin_count  % k = 1 is the oldest bin
    in_bin = age_bin == bin_count - k;
    bin_vx(k) = safe_mean(Vx(in_bin));
    bin_vy(k) = safe_mean(Vy(in_bin));
end
cross_product = bin_vx(1:end - 1) .* bin_vy(2:end) - ...
    bin_vy(1:end - 1) .* bin_vx(2:end);
dot_product = bin_vx(1:end - 1) .* bin_vx(2:end) + ...
    bin_vy(1:end - 1) .* bin_vy(2:end);
turn_rad = atan2(cross_product, dot_product);
is_moving = hypot(bin_vx(2:end), bin_vy(2:end)) >= MINIMUM_SPEED_M_S;
value = safe_mean(abs(turn_rad(is_moving)) / BIN_S);
end

function value = count_true_runs(b)
b = logical(b(:));
value = NaN;
if isempty(b), return; end
value = double(b(1)) + sum(~b(1:end - 1) & b(2:end));
end

function value = missing_time_fraction(t)
t = sort(finite_values(t));
value = NaN;
if numel(t) < 3 || t(end) <= t(1), return; end
intervals = diff(t);
nominal_interval_s = median(intervals);
is_gap = intervals > 1.5 * nominal_interval_s;
value = sum(intervals(is_gap) - nominal_interval_s) / (t(end) - t(1));
end

function value = sample_gap_count(t)
t = sort(finite_values(t));
value = NaN;
if numel(t) < 3, return; end
intervals = diff(t);
value = sum(intervals > 1.5 * median(intervals));
end

function value = sample_rate(t)
value = NaN;
if numel(t) < 2 || t(end) <= t(1), return; end
value = (numel(t) - 1) / (t(end) - t(1));
end

function value = mean_crossing_count(x)
v = finite_values(x);
value = NaN;
if numel(v) < 2, return; end
centered_sign = sign(v - mean(v));
centered_sign = centered_sign(centered_sign ~= 0);
value = 0;
if numel(centered_sign) < 2, return; end
value = sum(centered_sign(1:end - 1) .* centered_sign(2:end) < 0);
end

function value = lag_one_autocorrelation(x)
v = finite_values(x);
value = NaN;
if numel(v) < 4, return; end
value = pearson_correlation(v(1:end - 1), v(2:end));
end

function value = linear_slope(t, v)
t = col(t); v = col(v);
valid = isfinite(t) & isfinite(v);
t = t(valid); v = v(valid);
value = NaN;
if numel(t) < 2, return; end
centered_t = t - mean(t);
denominator = sum(centered_t .^ 2);
if denominator <= 0, return; end
value = sum(centered_t .* (v - mean(v))) / denominator;
end

function [best_correlation, best_lag_s] = best_lagged_correlation( ...
    gaze, ee, t, maximum_lag_s)
% best Pearson r over +/- maximum_lag_s; + lag = gaze leads
gaze = col(gaze); ee = col(ee); t = col(t);
valid = isfinite(gaze) & isfinite(ee) & isfinite(t);
gaze = gaze(valid); ee = ee(valid); t = t(valid);
best_correlation = NaN; best_lag_s = NaN;
if numel(t) < 4, return; end
nominal_interval_s = median(diff(t));
if ~isfinite(nominal_interval_s) || nominal_interval_s <= 0, return; end
maximum_lag = min(floor(maximum_lag_s / nominal_interval_s), numel(t) - 3);
lags = -maximum_lag:maximum_lag;
correlations = nan(size(lags));
for k = 1:numel(lags)
    lag = lags(k);
    if lag >= 0
        correlations(k) = pearson_correlation( ...
            gaze(1:end - lag), ee(1 + lag:end));
    else
        correlations(k) = pearson_correlation( ...
            gaze(1 - lag:end), ee(1:end + lag));
    end
end
finite_index = find(isfinite(correlations));
if isempty(finite_index), return; end
[~, j] = max(correlations(finite_index));
best = finite_index(j);
best_correlation = correlations(best);
best_lag_s = lags(best) * nominal_interval_s;
end

function cosine = velocity_cosine(motion, vx, vy, speed)
speed_product = motion.speed .* speed;
valid = isfinite(speed_product) & speed_product > 1e-12;
cosine = (motion.velocity_x(valid) .* vx(valid) + ...
    motion.velocity_y(valid) .* vy(valid)) ./ speed_product(valid);
cosine = min(max(cosine, -1), 1);
end


%% ---------------- entropy ----------------
function value = entropy_from_probabilities(p)
p = col(p);
p = p(isfinite(p) & p > 0);
value = 0;
if ~isempty(p), value = -sum(p .* log2(p)); end
end

function value = shannon_entropy_from_states(states, state_count)
s = col(states);
s = round(s(isfinite(s) & s >= 1 & s <= state_count));
value = NaN;
if isempty(s), return; end
counts = accumarray(s, 1, [state_count, 1]);
value = entropy_from_probabilities(counts / sum(counts));
end

function value = transition_shannon_entropy(states, state_count)
s = col(states);
s = round(s(isfinite(s) & s >= 1 & s <= state_count));
value = NaN;
if numel(s) < 2, return; end
counts = accumarray([s(1:end - 1), s(2:end)], 1, ...
    [state_count, state_count], [], 0, true);
from_counts = full(sum(counts, 2));
total = sum(from_counts);
if total <= 0, return; end
conditional = zeros(state_count, 1);
for i = find(from_counts > 0)'
    row = full(counts(i, :));
    conditional(i) = entropy_from_probabilities( ...
        row(row > 0) / from_counts(i));
end
value = sum((from_counts / total) .* conditional);
end

function states = spatial_gaze_states(x, y, cx, cy, half_extent, bins)
% grid cells over the FIXED workspace box, outside samples clamped
x = col(x); y = col(y);
valid = isfinite(x) & isfinite(y);
nx = (x(valid) - (cx - half_extent)) / (2.0 * half_extent);
ny = (y(valid) - (cy - half_extent)) / (2.0 * half_extent);
nx = min(max(nx, 0.0), 1.0 - 1e-12);
ny = min(max(ny, 0.0), 1.0 - 1e-12);
x_bin = floor(nx * bins) + 1;
y_bin = floor(ny * bins) + 1;
states = x_bin + (y_bin - 1) * bins;
end

function value = one_dimensional_display_entropy(x, center, half_extent, ...
    bins)
v = finite_values(x);
value = NaN;
if isempty(v), return; end
normalized = (v - (center - half_extent)) / (2.0 * half_extent);
normalized = min(max(normalized, 0.0), 1.0 - 1e-12);
value = shannon_entropy_from_states(floor(normalized * bins) + 1, bins);
end

function value = one_dimensional_entropy_over_range(x, bins)
% bins over THIS window's own range (robot bank)
v = finite_values(x);
value = NaN;
if numel(v) < 2, return; end
value_range = max(v) - min(v);
value = 0.0;
if value_range <= 0, return; end
normalized = min(max((v - min(v)) / value_range, 0.0), 1.0 - 1e-12);
value = shannon_entropy_from_states(floor(normalized * bins) + 1, bins);
end

function states = spatial_states_over_range(x, y, bins)
x = col(x); y = col(y);
valid = isfinite(x) & isfinite(y);
x = x(valid); y = y(valid);
states = [];
if numel(x) < 2, return; end
x_range = max(x) - min(x); y_range = max(y) - min(y);
if x_range > 0, nx = (x - min(x)) / x_range; else, nx = zeros(size(x)); end
if y_range > 0, ny = (y - min(y)) / y_range; else, ny = zeros(size(y)); end
nx = min(max(nx, 0.0), 1.0 - 1e-12);
ny = min(max(ny, 0.0), 1.0 - 1e-12);
x_bin = floor(nx * bins) + 1;
y_bin = floor(ny * bins) + 1;
states = x_bin + (y_bin - 1) * bins;
end


%% ---------------- power law ----------------
function [r_squared, beta] = fit_power_law(speed_m_s, curvature_1_m)
valid = speed_m_s > 0.005 & isfinite(curvature_1_m) & curvature_1_m ~= 0;
log_speed = log(speed_m_s(valid));
log_curvature = log(abs(curvature_1_m(valid)));
n = numel(log_speed);
r_squared = NaN; beta = NaN;
if n < 10, return; end
sum_x = sum(log_curvature); sum_y = sum(log_speed);
sum_xx = sum(log_curvature .^ 2); sum_xy = sum(log_curvature .* log_speed);
denominator = n * sum_xx - sum_x ^ 2;
if abs(denominator) < 1e-9, return; end
slope = (n * sum_xy - sum_x * sum_y) / denominator;
intercept = (sum_y - slope * sum_x) / n;
beta = -slope;
residual = sum((log_speed - (intercept + slope * log_curvature)) .^ 2);
total = sum((log_speed - mean(log_speed)) .^ 2);
if total >= 1e-12, r_squared = 1.0 - residual / total; end
end


%% ---------------- synchronization ----------------
function s = synchronize_gaze_and_end_effector(Gx, Gy, Gt, Ex, Ey, Et)
% EE position interpolated at gaze times, overlap of both clocks only
[gx, gy, gaze_t] = clean_planar_time_series(Gx, Gy, Gt);
[ex_source, ey_source, ee_t] = clean_planar_time_series(Ex, Ey, Et);
s = struct('gx', zeros(0, 1), 'gy', zeros(0, 1), 'ex', zeros(0, 1), ...
    'ey', zeros(0, 1), 't', zeros(0, 1));
if isempty(gaze_t) || numel(ee_t) < 2, return; end
in_overlap = gaze_t >= ee_t(1) & gaze_t <= ee_t(end);
gx = gx(in_overlap); gy = gy(in_overlap); t = gaze_t(in_overlap);
ex = col(interp1(ee_t, ex_source, t));
ey = col(interp1(ee_t, ey_source, t));
valid = isfinite(gx) & isfinite(gy) & isfinite(ex) & isfinite(ey) & ...
    isfinite(t);
s = struct('gx', gx(valid), 'gy', gy(valid), 'ex', ex(valid), ...
    'ey', ey(valid), 't', t(valid));
end

function s = synchronize_robot_onto_gaze(Gx, Gy, Gt, Px, Py, Pt, Vx, Vy, ...
    Fx, Fy, Wmag, Vcx, Vcy)
% every robot signal interpolated onto gaze times (NaN outside its range)
names = {'gaze_x', 'gaze_y', 'time_s', 'robot_x', 'robot_y', 'speed', ...
    'curvature', 'velocity_x', 'velocity_y', 'force_x', 'force_y', ...
    'force_magnitude', 'angular_speed', 'tracking_error'};
s = cell2struct(repmat({zeros(0, 1)}, numel(names), 1), names, 1);
[gx, gy, gaze_t] = clean_planar_time_series(Gx, Gy, Gt);
Pt = col(Pt);
robot_index = clean_time_indices(Pt);
if numel(robot_index) < 2 || isempty(gaze_t), return; end
robot_t = Pt(robot_index);
m = calculate_robot_motion(Vx, Vy, Pt);
in_overlap = gaze_t >= m.time_s(1) & gaze_t <= m.time_s(end);
gt = gaze_t(in_overlap); gx = gx(in_overlap); gy = gy(in_overlap);
if isempty(gt), return; end
Px = col(Px); Py = col(Py); Fx = col(Fx); Fy = col(Fy); Wmag = col(Wmag);
Vcx = col(Vcx); Vcy = col(Vcy);
interp = @(xp, fp) col(interp1(xp, fp, gt));
px = interp(robot_t, Px(robot_index));
py = interp(robot_t, Py(robot_index));
speed = interp(m.time_s, m.speed);
curvature = interp(m.time_s, m.curvature);
vx = interp(m.time_s, m.velocity_x);
vy = interp(m.time_s, m.velocity_y);
fx = interp(robot_t, Fx(robot_index));
fy = interp(robot_t, Fy(robot_index));
w = interp(robot_t, Wmag(robot_index));
vcx = interp(robot_t, Vcx(robot_index));
vcy = interp(robot_t, Vcy(robot_index));
valid = isfinite(gx) & isfinite(gy) & isfinite(px) & isfinite(py);
s.gaze_x = gx(valid); s.gaze_y = gy(valid); s.time_s = gt(valid);
s.robot_x = px(valid); s.robot_y = py(valid);
s.speed = speed(valid); s.curvature = curvature(valid);
s.velocity_x = vx(valid); s.velocity_y = vy(valid);
s.force_x = fx(valid); s.force_y = fy(valid);
s.force_magnitude = hypot(fx(valid), fy(valid));
s.angular_speed = w(valid);
s.tracking_error = hypot(vcx(valid) - vx(valid), vcy(valid) - vy(valid));
end

function value = curvature_conditioned_on_distance(distance, curvature, ...
    want_close)
valid = isfinite(distance) & isfinite(curvature);
distance = distance(valid); curvature = curvature(valid);
value = NaN;
if numel(distance) < 2, return; end
if want_close
    selected = distance <= median(distance);
else
    selected = distance > median(distance);
end
if ~any(selected), return; end
value = mean(abs(curvature(selected)));
end

function value = value_conditioned_on_reference(values, reference, ...
    want_low_reference)
valid = isfinite(values) & isfinite(reference);
values = values(valid); reference = reference(valid);
value = NaN;
if numel(values) < 2, return; end
if want_low_reference
    selected = reference <= median(reference);
else
    selected = reference > median(reference);
end
if ~any(selected), return; end
value = mean(values(selected));
end

function value = fraction_close_during_high_reference(distance, reference, ...
    close_threshold_m)
valid = isfinite(distance) & isfinite(reference);
distance = distance(valid); reference = reference(valid);
value = NaN;
if numel(distance) < 2, return; end
high = reference > median(reference);
if ~any(high), return; end
value = mean(distance(high) <= close_threshold_m);
end

function angle_deg = signed_angle_series(ref_x, ref_y, target_x, target_y)
% signed angle from ref to target [deg]; NaN for near-zero vectors
cross_value = ref_x .* target_y - ref_y .* target_x;
dot_value = ref_x .* target_x + ref_y .* target_y;
angle_deg = rad2deg(atan2(cross_value, dot_value));
angle_deg(hypot(ref_x, ref_y) < 1e-9 | hypot(target_x, target_y) < 1e-9) = NaN;
end
