%% Any logged metric vs time on one shared time grid, Chen vs Gated.
% Both trials are interpolated onto a common time grid (t_common).
% Figures: 1 metric vs time, FFT and spectral power (2x3); 2 its diff;
% 3 metric vs force; 4 the same as 1 for the force |F|; 5 I_R (Memar &
% Esfahani 2018) per sliding window; 6 its band powers; 7 the same index on
% damping, HFDR. Figures 5 and 7 shade the fine area (HSO commented out).
%
% Inputs:
%   - data/raw_data/test_subjects/: one Chen and one Gated robot CSV
%     (read_chen_csv, read_gated_csv in User Setting)
%
% Outputs:
%   - figure only, nothing written to disk
%
% Depends on:
%   - functions/common_time_interp_fun.m
%   - functions/fine_mask_fun.m (fine-area shading of the I_R and HFDR figures)

clc;
clear;
close all;

script_directory = fileparts(mfilename('fullpath'));
addpath(fullfile(script_directory, 'functions'));
raw_data_directory = fullfile(script_directory, '..', 'data', 'raw_data_archive','s14_2026-11-29b');

%% User Setting
% 1. Which two trials
read_chen_csv = fullfile(raw_data_directory, ...
    'ur5e_gaze_assisted_chen_vac_2d_gating_off_filter_wide_pear_shape_s14_rep2.csv');
read_gated_csv = fullfile(raw_data_directory, ...
    'ur5e_gaze_assisted_chen_vac_2d_9feat_held_out_pear_and_s14_on_wide_pear_shape_fine10_rep2.csv');
shape_code = 3;  % TODO shape of both trials, for the fine-area shading: fine_gross 1, pear 2, ellipse 3

% 2. Metric for figures 1 to 3 (time + FFT, diff, metric vs force)
metric_column = "bd_applied_Ns_m";  % any CSV column, e.g. bd_desired_Ns_m
metric_label = 'b_d [N s/m]';  % y-axis label
use_hann_window = true;  % Hann window before the whole-trial FFT, false = none
moving_average_window_s = 0.1;  % smoothing before the diff figure [s]

% 3. Instability index I_R of the interaction force (figures 5 and 6; its
%    window and omega_c also drive the force spectra in figure 4)
cross_frequency_hz = 2.0;  % TODO omega_c: above = oscillation, below = voluntary motion [Hz], paper 2.27
index_window_s = 2;  % TODO sliding window length [s], paper 2
index_overlap_fraction = 0.5;  % TODO window overlap, 0 to < 1, paper 0.5
max_index_frequency_hz = 10;  % omega_m: top of both sums [Hz], paper 10
index_on_force = true;  % true = |F| (paper), false = metric_column below

% 4. High-frequency damping power ratio HFDR (figure 7), same formula as I_R
hfdr_column = "bd_applied_Ns_m";  % TODO damping column, bd_desired_Ns_m = before the filter
hfdr_cross_frequency_hz = 1.0;  % TODO omega_c for damping [Hz]
hfdr_window_s = 2;  % TODO sliding window length [s]
hfdr_overlap_fraction = 0.0;  % TODO window overlap, 0 to < 1
hfdr_max_frequency_hz = 10;  % omega_m for damping: top of both sums [Hz]

% 5. Shared, rarely changed
dt_common_s = 0.002;  % common time grid step [s], 0.002 = 500 Hz
trim_start_s = 2;  % start transient left out of the FFT and I_R [s], 0 = none

% Off for now (code commented out or unused):
% max_frequency_hz = 5;  % unused: the FFT x-limit is set by xlim([2, 10]) at the figure
% power_band_hz = [0, 10];  % whole-trial band power
% hso_window_s = 2.0; hso_step_s = 0.1; unstable_frequency_hz = 5;  % HSO

% End User Setting
%% Main Body

fprintf('reading:\n  %s\n  %s\n', read_chen_csv, read_gated_csv);
fprintf('writing:\n  nothing (figure only)\n');

chen = readtable(read_chen_csv);
gated = readtable(read_gated_csv);

[t_common_s, chen_common, gated_common] = common_time_interp_fun( ...
    chen.time_s, chen.(metric_column), gated.time_s, gated.(metric_column), ...
    dt_common_s);

% Single-sided FFT amplitude spectrum of the metric after the start trim,
% mean removed, Hann-windowed. Bin width = 1 / FFT duration.
keep = t_common_s >= t_common_s(1) + trim_start_s;
chen_fft_input = chen_common(keep) - mean(chen_common(keep));
gated_fft_input = gated_common(keep) - mean(gated_common(keep));
sample_count = numel(chen_fft_input);
fft_weight = ones(sample_count, 1);
if use_hann_window
    fft_weight = 0.5 - 0.5 * cos(2 * pi * (0:sample_count - 1)' / ...
        (sample_count - 1));
end
frequency_hz = (0:floor(sample_count / 2))' / (sample_count * dt_common_s);
max(frequency_hz)
chen_fft = fft(chen_fft_input .* fft_weight);
gated_fft = fft(gated_fft_input .* fft_weight);
chen_amplitude = 2 * abs(chen_fft(1:numel(frequency_hz))) / sum(fft_weight);
gated_amplitude = 2 * abs(gated_fft(1:numel(frequency_hz))) / sum(fft_weight);

% Frequency below which 90% of the variation (power) lies.
chen_power = cumsum(chen_amplitude .^ 2) / sum(chen_amplitude .^ 2);
gated_power = cumsum(gated_amplitude .^ 2) / sum(gated_amplitude .^ 2);
fprintf('90%% power below: Chen %.2f Hz, Gated %.2f Hz\n', ...
    frequency_hz(find(chen_power >= 0.9, 1)), ...
    frequency_hz(find(gated_power >= 0.9, 1)));

% Band power off for now.
%{
% Power in power_band_hz: one-sided PSD, window-corrected, summed over the
% band; summed over all bins it equals the variance of the trimmed metric.
psd_scale = 2 * dt_common_s / sum(fft_weight .^ 2);
chen_psd = psd_scale * abs(chen_fft(1:numel(frequency_hz))) .^ 2;
gated_psd = psd_scale * abs(gated_fft(1:numel(frequency_hz))) .^ 2;
bin_width_hz = 1 / (sample_count * dt_common_s);
in_band = frequency_hz >= power_band_hz(1) & frequency_hz <= power_band_hz(2);
chen_band_power = sum(chen_psd(in_band)) * bin_width_hz;
gated_band_power = sum(gated_psd(in_band)) * bin_width_hz;
fprintf('power %.2f-%.2f Hz [unit^2]: Chen %.4g (%.1f%% of total, RMS %.3g), Gated %.4g (%.1f%% of total, RMS %.3g)\n', ...
    power_band_hz(1), power_band_hz(2), ...
    chen_band_power, 100 * chen_band_power / (sum(chen_psd) * bin_width_hz), sqrt(chen_band_power), ...
    gated_band_power, 100 * gated_band_power / (sum(gated_psd) * bin_width_hz), sqrt(gated_band_power));
%}

% HSO off for now (focus on I_R of the interaction force).
%{
% HSO instability index per sliding window (after the start trim):
% sum of DFT magnitudes with f > unstable_frequency_hz / sum of all
% magnitudes, window mean removed, DC left out, same Hann setting as above.
% NaN when the metric is flat in the window (e.g. held at a bound).
hso_count = round(hso_window_s / dt_common_s);
hso_frequency_hz = (1:floor(hso_count / 2))' / (hso_count * dt_common_s);
unstable = hso_frequency_hz > unstable_frequency_hz;
hso_weight = ones(hso_count, 1);
if use_hann_window
    hso_weight = 0.5 - 0.5 * cos(2 * pi * (0:hso_count - 1)' / (hso_count - 1));
end
hso_start = find(keep, 1):round(hso_step_s / dt_common_s):(numel(t_common_s) - hso_count + 1);
hso_time_s = t_common_s(hso_start + hso_count - 1);  % window end
chen_hso = zeros(numel(hso_start), 1);
gated_hso = zeros(numel(hso_start), 1);
for i = 1:numel(hso_start)
    rows = hso_start(i):hso_start(i) + hso_count - 1;
    chen_magnitude = abs(fft((chen_common(rows) - mean(chen_common(rows))) .* hso_weight));
    gated_magnitude = abs(fft((gated_common(rows) - mean(gated_common(rows))) .* hso_weight));
    chen_magnitude = chen_magnitude(2:numel(hso_frequency_hz) + 1);
    gated_magnitude = gated_magnitude(2:numel(hso_frequency_hz) + 1);
    chen_hso(i) = sum(chen_magnitude(unstable)) / sum(chen_magnitude);
    gated_hso(i) = sum(gated_magnitude(unstable)) / sum(gated_magnitude);
end
fprintf('HSO (%.2f s window, f > %.1f Hz): Chen mean %.3f, median %.3f | Gated mean %.3f, median %.3f\n', ...
    hso_window_s, unstable_frequency_hz, mean(chen_hso, 'omitnan'), median(chen_hso, 'omitnan'), ...
    mean(gated_hso, 'omitnan'), median(gated_hso, 'omitnan'));
%}

% Instability index I_R (Memar & Esfahani 2018, eq. 3) per sliding window
% (after the start trim): sum P(cross..max) / sum P(first nonzero bin..max),
% P = |FFT|^2 of the Hamming-windowed window, window mean removed (else the
% mean leaks into the lowest bins and dominates the denominator).
if index_on_force
    [~, chen_index_input, gated_index_input] = common_time_interp_fun( ...
        chen.time_s, hypot(chen.Fx_filt_N, chen.Fy_filt_N), ...
        gated.time_s, hypot(gated.Fx_filt_N, gated.Fy_filt_N), dt_common_s);
    index_label = '|F|';
else
    chen_index_input = chen_common;
    gated_index_input = gated_common;
    index_label = strrep(char(metric_column), '_', '\_');
end
index_count = round(index_window_s / dt_common_s);
index_step = max(1, round(index_count * (1 - index_overlap_fraction)));
index_weight = 0.54 - 0.46 * cos(2 * pi * (0:index_count - 1)' / (index_count - 1));
index_frequency_hz = (0:floor(index_count / 2))' / (index_count * dt_common_s);
high_band = index_frequency_hz >= cross_frequency_hz & index_frequency_hz <= max_index_frequency_hz;
index_band = index_frequency_hz > 0 & index_frequency_hz <= max_index_frequency_hz;
index_start = find(keep, 1):index_step:(numel(t_common_s) - index_count + 1);
index_time_s = t_common_s(index_start + floor(index_count / 2));  % window centre
% Band powers in signal units^2 (one-sided PSD summed x bin width =
% 2 |X|^2 / (N sum(w^2))): high = cross..max (I_R numerator), total =
% first nonzero bin..max (I_R denominator).
power_scale = 2 / (index_count * sum(index_weight .^ 2));
chen_high_power = zeros(numel(index_start), 1);
gated_high_power = zeros(numel(index_start), 1);
chen_total_power = zeros(numel(index_start), 1);
gated_total_power = zeros(numel(index_start), 1);
for i = 1:numel(index_start)
    rows = index_start(i):index_start(i) + index_count - 1;
    chen_window_power = abs(fft((chen_index_input(rows) - mean(chen_index_input(rows))) .* index_weight)) .^ 2;
    gated_window_power = abs(fft((gated_index_input(rows) - mean(gated_index_input(rows))) .* index_weight)) .^ 2;
    chen_window_power = power_scale * chen_window_power(1:numel(index_frequency_hz));
    gated_window_power = power_scale * gated_window_power(1:numel(index_frequency_hz));
    chen_high_power(i) = sum(chen_window_power(high_band));
    gated_high_power(i) = sum(gated_window_power(high_band));
    chen_total_power(i) = sum(chen_window_power(index_band));
    gated_total_power(i) = sum(gated_window_power(index_band));
end
chen_index = chen_high_power ./ chen_total_power;
gated_index = gated_high_power ./ gated_total_power;
fprintf('I_R of %s, mean over %d windows: Chen %.3f, Gated %.3f\n', ...
    index_label, numel(index_start), mean(chen_index, 'omitnan'), mean(gated_index, 'omitnan'));
fprintf('high power (%.2f-%.0f Hz) [unit^2]: Chen %.4g, Gated %.4g | total power (0-%.0f Hz): Chen %.4g, Gated %.4g\n', ...
    cross_frequency_hz, max_index_frequency_hz, mean(chen_high_power), mean(gated_high_power), ...
    max_index_frequency_hz, mean(chen_total_power), mean(gated_total_power));

% High-frequency damping power ratio (HFDR): the I_R formula applied to the
% damping profile (hfdr_column), with its own window and bands (hfdr_*).
[~, chen_damping, gated_damping] = common_time_interp_fun( ...
    chen.time_s, chen.(hfdr_column), gated.time_s, gated.(hfdr_column), dt_common_s);
hfdr_count = round(hfdr_window_s / dt_common_s);
hfdr_step = max(1, round(hfdr_count * (1 - hfdr_overlap_fraction)));
hfdr_weight = 0.54 - 0.46 * cos(2 * pi * (0:hfdr_count - 1)' / (hfdr_count - 1));
hfdr_frequency_hz = (0:floor(hfdr_count / 2))' / (hfdr_count * dt_common_s);
hfdr_high_band = hfdr_frequency_hz >= hfdr_cross_frequency_hz & hfdr_frequency_hz <= hfdr_max_frequency_hz;
hfdr_band = hfdr_frequency_hz > 0 & hfdr_frequency_hz <= hfdr_max_frequency_hz;
hfdr_start = find(keep, 1):hfdr_step:(numel(t_common_s) - hfdr_count + 1);
hfdr_time_s = t_common_s(hfdr_start + floor(hfdr_count / 2));  % window centre
chen_hfdr = zeros(numel(hfdr_start), 1);
gated_hfdr = zeros(numel(hfdr_start), 1);
chen_power_sum = zeros(numel(hfdr_frequency_hz), 1);
gated_power_sum = zeros(numel(hfdr_frequency_hz), 1);
for i = 1:numel(hfdr_start)
    rows = hfdr_start(i):hfdr_start(i) + hfdr_count - 1;
    chen_window_power = abs(fft((chen_damping(rows) - mean(chen_damping(rows))) .* hfdr_weight)) .^ 2;
    gated_window_power = abs(fft((gated_damping(rows) - mean(gated_damping(rows))) .* hfdr_weight)) .^ 2;
    chen_window_power = chen_window_power(1:numel(hfdr_frequency_hz));
    gated_window_power = gated_window_power(1:numel(hfdr_frequency_hz));
    chen_hfdr(i) = sum(chen_window_power(hfdr_high_band)) / sum(chen_window_power(hfdr_band));
    gated_hfdr(i) = sum(gated_window_power(hfdr_high_band)) / sum(gated_window_power(hfdr_band));
    chen_power_sum = chen_power_sum + chen_window_power;
    gated_power_sum = gated_power_sum + gated_window_power;
end
fprintf('HFDR of %s, mean over %d windows: Chen %.3f, Gated %.3f\n', ...
    hfdr_column, numel(hfdr_start), mean(chen_hfdr, 'omitnan'), mean(gated_hfdr, 'omitnan'));

% Damping spectral power (Welch, as Fig. 6 top row of Memar & Esfahani 2018):
% the HFDR windows' periodograms averaged, one-sided PSD [unit^2/Hz] in dB.
psd_scale = 2 * dt_common_s / sum(hfdr_weight .^ 2);
chen_damping_psd_db = 10 * log10(psd_scale * chen_power_sum / numel(hfdr_start));
gated_damping_psd_db = 10 * log10(psd_scale * gated_power_sum / numel(hfdr_start));

% Fine area of each trial on the common grid (geometry rule, fine_mask_fun),
% for the shading of the I_R and HFDR figures; the two trials pass the fine
% areas at different times, so each gets its own panel and shading.
[~, chen_xy_m, gated_xy_m] = common_time_interp_fun( ...
    chen.time_s, [chen.coppeliasim_x_m, chen.coppeliasim_y_m], ...
    gated.time_s, [gated.coppeliasim_x_m, gated.coppeliasim_y_m], dt_common_s);
chen_fine = fine_mask_fun(chen_xy_m(:, 1), chen_xy_m(:, 2), shape_code);
gated_fine = fine_mask_fun(gated_xy_m(:, 1), gated_xy_m(:, 2), shape_code);

% Columns: metric vs time; its FFT amplitude spectrum; damping spectral
% power (dB, log frequency) with the HFDR omega_c. Rows: Chen, Gated.
figure('Name', 'time_and_fft');
sgtitle('time and FFT');
subplot(2,3,1)
plot(t_common_s, chen_common, 'Color', 'r');
xlabel('time [s]');
ylabel(metric_label);
legend("Chen");
grid on


subplot(2,3,4)
plot(t_common_s, gated_common, 'Color', 'b');
xlabel('time [s]');
ylabel(metric_label);
legend("Gated");
% legend(["Chen", "Gated"])
grid on;

ax_chen_fft = subplot(2,3,2);

plot(frequency_hz, chen_amplitude, 'Color', 'r');
xlabel('frequency [Hz]');
ylabel('amplitude');
legend("Chen");
grid on;

ax_gated_fft = subplot(2,3,5);
plot(frequency_hz, gated_amplitude, 'Color', 'b');
xlabel('frequency [Hz]');
ylabel('amplitude');
legend("Gated");
grid on;
linkaxes([ax_chen_fft, ax_gated_fft], 'xy');
xlim([0, 10]);
% ylim([0 1])

psd_bins = hfdr_frequency_hz > 0;  % f = 0 has no place on a log axis
damping_label = strrep(char(hfdr_column), '_', '\_');
ax_chen_psd = subplot(2,3,3);
plot(hfdr_frequency_hz(psd_bins), chen_damping_psd_db(psd_bins), 'Color', 'r');
xline(hfdr_cross_frequency_hz, '--k', '\omega_c');
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re 1 (N s/m)^2/Hz]');
title(sprintf('%s, Welch %.1f s windows', damping_label, hfdr_window_s));
legend("Chen");
grid on;

ax_gated_psd = subplot(2,3,6);
plot(hfdr_frequency_hz(psd_bins), gated_damping_psd_db(psd_bins), 'Color', 'b');
xline(hfdr_cross_frequency_hz, '--k', '\omega_c');
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re 1 (N s/m)^2/Hz]');
legend("Gated");
grid on;
linkaxes([ax_chen_psd, ax_gated_psd], 'xy');



% Force |F| for figure 4, the same three columns as figure 1: whole-trial
% FFT amplitude (trimmed, mean removed, same Hann setting) and Welch
% spectral power with the I_R windows (index_*).
[~, chen_force_common, gated_force_common] = common_time_interp_fun( ...
    chen.time_s, hypot(chen.Fx_filt_N, chen.Fy_filt_N), ...
    gated.time_s, hypot(gated.Fx_filt_N, gated.Fy_filt_N), dt_common_s);
chen_force_fft = fft((chen_force_common(keep) - mean(chen_force_common(keep))) .* fft_weight);
gated_force_fft = fft((gated_force_common(keep) - mean(gated_force_common(keep))) .* fft_weight);
chen_force_amplitude = 2 * abs(chen_force_fft(1:numel(frequency_hz))) / sum(fft_weight);
gated_force_amplitude = 2 * abs(gated_force_fft(1:numel(frequency_hz))) / sum(fft_weight);
chen_force_power_sum = zeros(numel(index_frequency_hz), 1);
gated_force_power_sum = zeros(numel(index_frequency_hz), 1);
for i = 1:numel(index_start)
    rows = index_start(i):index_start(i) + index_count - 1;
    chen_window_power = abs(fft((chen_force_common(rows) - mean(chen_force_common(rows))) .* index_weight)) .^ 2;
    gated_window_power = abs(fft((gated_force_common(rows) - mean(gated_force_common(rows))) .* index_weight)) .^ 2;
    chen_force_power_sum = chen_force_power_sum + chen_window_power(1:numel(index_frequency_hz));
    gated_force_power_sum = gated_force_power_sum + gated_window_power(1:numel(index_frequency_hz));
end
force_psd_scale = 2 * dt_common_s / sum(index_weight .^ 2);
chen_force_psd_db = 10 * log10(force_psd_scale * chen_force_power_sum / numel(index_start));
gated_force_psd_db = 10 * log10(force_psd_scale * gated_force_power_sum / numel(index_start));


% Moving average (low-pass) first, then the step-to-step difference.
window_samples = round(moving_average_window_s / dt_common_s);
chen_smooth = movmean(chen_common, window_samples);
gated_smooth = movmean(gated_common, window_samples);

figure('Name', 'diff');
sgtitle('diff');
subplot(2,1,1)
plot(t_common_s(2:end), diff(chen_smooth), 'Color', 'r');
xlabel('time [s]');
ylabel('diff');
legend("Chen");
grid on;

subplot(2,1,2)
plot(t_common_s(2:end), diff(gated_smooth), 'Color', 'b');
xlabel('time [s]');
ylabel('diff');
legend("Gated");
grid on;


% Metric vs filtered force magnitude, every logged sample.
chen_force_n = hypot(chen.Fx_filt_N, chen.Fy_filt_N);
gated_force_n = hypot(gated.Fx_filt_N, gated.Fy_filt_N);

figure('Name', 'metric_vs_force');
sgtitle('metric vs force');
ax1 = subplot(2,1,1);
plot(chen_force_n, chen.(metric_column), '.', 'Color', 'r', 'MarkerSize', 4);
xlabel('force [N]');
ylabel(metric_label);
legend("Chen");
grid on;

ax2 = subplot(2,1,2);
plot(gated_force_n, gated.(metric_column), '.', 'Color', 'b', 'MarkerSize', 4);
xlabel('force [N]');
ylabel(metric_label);
legend("Gated");
grid on;
linkaxes([ax1, ax2], 'xy');


% HSO figure off for now.
%{
% HSO instability index over time, one value per window (at its end).
figure('Name', 'hso_instability_index');
sgtitle(sprintf('HSO instability index, %.2f s window, f > %.1f Hz', ...
    hso_window_s, unstable_frequency_hz));
hold on;
plot(hso_time_s, chen_hso, 'Color', 'r');
plot(hso_time_s, gated_hso, 'Color', 'b');
xlabel('time [s]');
ylabel('HSO index [-]');
legend(["Chen", "Gated"]);
% ylim([0 1]);
grid on;
%}


% Figure 4, force: |F| vs time; its FFT amplitude spectrum; its spectral
% power (dB, log frequency) with the I_R omega_c. Rows: Chen, Gated.
figure('Name', 'force_time_and_fft');
sgtitle('force: time and FFT');
ax_chen_force = subplot(2,3,1);
plot(t_common_s, chen_force_common, 'Color', 'r');
xlabel('time [s]');
ylabel('|F| [N]');
legend("Chen");
grid on;

ax_gated_force = subplot(2,3,4);
plot(t_common_s, gated_force_common, 'Color', 'b');
xlabel('time [s]');
ylabel('|F| [N]');
legend("Gated");
grid on;
linkaxes([ax_chen_force, ax_gated_force], 'xy');

ax_chen_force_fft = subplot(2,3,2);
plot(frequency_hz, chen_force_amplitude, 'Color', 'r');
xlabel('frequency [Hz]');
ylabel('amplitude [N]');
legend("Chen");
grid on;

ax_gated_force_fft = subplot(2,3,5);
plot(frequency_hz, gated_force_amplitude, 'Color', 'b');
xlabel('frequency [Hz]');
ylabel('amplitude [N]');
legend("Gated");
grid on;
linkaxes([ax_chen_force_fft, ax_gated_force_fft], 'xy');
xlim([0, 10]);

force_psd_bins = index_frequency_hz > 0;  % f = 0 has no place on a log axis
ax_chen_force_psd = subplot(2,3,3);
plot(index_frequency_hz(force_psd_bins), chen_force_psd_db(force_psd_bins), 'Color', 'r');
xline(cross_frequency_hz, '--k', '\omega_c');
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re 1 N^2/Hz]');
title(sprintf('|F|, Welch %.1f s windows', index_window_s));
legend("Chen");
grid on;

ax_gated_force_psd = subplot(2,3,6);
plot(index_frequency_hz(force_psd_bins), gated_force_psd_db(force_psd_bins), 'Color', 'b');
xline(cross_frequency_hz, '--k', '\omega_c');
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re 1 N^2/Hz]');
legend("Gated");
grid on;
linkaxes([ax_chen_force_psd, ax_gated_force_psd], 'xy');


% Figure 5, I_R over time, one value per window (at its centre), dashed =
% trial mean, light gray = fine area.
index_top = 1.1 * max([chen_index; gated_index]);
figure('Name', 'instability_index_chen_vs_gated');
sgtitle({'One trial each: read\_chen\_csv vs read\_gated\_csv', ...
    sprintf('I_R of %s, %.1f s window, %.0f%% overlap, \\omega_c %.2f Hz, \\omega_m %.0f Hz', ...
    index_label, index_window_s, 100 * index_overlap_fraction, cross_frequency_hz, max_index_frequency_hz)});

ax_chen_index = subplot(2,1,1);
hold on;
edges = diff([0; chen_fine; 0]);
fine_first = find(edges == 1);
fine_last = find(edges == -1) - 1;
patch([t_common_s(fine_first)'; t_common_s(fine_last)'; t_common_s(fine_last)'; t_common_s(fine_first)'], ...
    repmat([0; 0; index_top; index_top], 1, numel(fine_first)), [0.88 0.88 0.88], 'EdgeColor', 'none');
plot(index_time_s, chen_index, 'Color', 'r', 'LineWidth', 1.2);
yline(mean(chen_index, 'omitnan'), '--r', 'LineWidth', 1.2);
ylabel('I_R [-]');
legend(["fine area", "Chen", sprintf('Chen mean %.3f', mean(chen_index, 'omitnan'))]);
grid on;

ax_gated_index = subplot(2,1,2);
hold on;
edges = diff([0; gated_fine; 0]);
fine_first = find(edges == 1);
fine_last = find(edges == -1) - 1;
patch([t_common_s(fine_first)'; t_common_s(fine_last)'; t_common_s(fine_last)'; t_common_s(fine_first)'], ...
    repmat([0; 0; index_top; index_top], 1, numel(fine_first)), [0.88 0.88 0.88], 'EdgeColor', 'none');
plot(index_time_s, gated_index, 'Color', 'b', 'LineWidth', 1.2);
yline(mean(gated_index, 'omitnan'), '--b', 'LineWidth', 1.2);
xlabel('time [s]');
ylabel('I_R [-]');
legend(["fine area", "Gated", sprintf('Gated mean %.3f', mean(gated_index, 'omitnan'))]);
grid on;
linkaxes([ax_chen_index, ax_gated_index], 'xy');
ylim([0, index_top]);


% I_R numerator (high-frequency power) and denominator (total power) over
% time, one value per window (at its centre), dashed = trial mean.
figure('Name', 'high_and_total_power_chen_vs_gated');
sgtitle({'One trial each: read\_chen\_csv vs read\_gated\_csv', ...
    sprintf('band power of %s, %.1f s window, %.0f%% overlap', ...
    index_label, index_window_s, 100 * index_overlap_fraction)});
ax_high = subplot(2,1,1);
hold on;
plot(index_time_s, chen_high_power, 'Color', 'r', 'LineWidth', 1.2);
plot(index_time_s, gated_high_power, 'Color', 'b', 'LineWidth', 1.2);
yline(mean(chen_high_power), '--r', 'LineWidth', 1.2);
yline(mean(gated_high_power), '--b', 'LineWidth', 1.2);
ylabel(sprintf('power %.2f-%.0f Hz [unit^2]', cross_frequency_hz, max_index_frequency_hz));
legend(["Chen", "Gated", sprintf('Chen mean %.3g', mean(chen_high_power)), ...
    sprintf('Gated mean %.3g', mean(gated_high_power))]);
grid on;

ax_total = subplot(2,1,2);
hold on;
plot(index_time_s, chen_total_power, 'Color', 'r');
plot(index_time_s, gated_total_power, 'Color', 'b');
yline(mean(chen_total_power), '--r', 'LineWidth', 1.2);
yline(mean(gated_total_power), '--b', 'LineWidth', 1.2);
xlabel('time [s]');
ylabel(sprintf('power 0-%.0f Hz [unit^2]', max_index_frequency_hz));
legend(["Chen", "Gated", sprintf('Chen mean %.3g', mean(chen_total_power)), ...
    sprintf('Gated mean %.3g', mean(gated_total_power))]);
grid on;
linkaxes([ax_high, ax_total], 'x');


hfdr_top = 1.1 * max([chen_hfdr; gated_hfdr]);

% HFDR over time, one value per window (at its centre), dashed = trial mean,
% light gray = fine area.
figure('Name', 'hfdr_chen_vs_gated');
sgtitle({'One trial each: read\_chen\_csv vs read\_gated\_csv', ...
    sprintf('HFDR of %s, %.1f s window, %.0f%% overlap, \\omega_c %.2f Hz, \\omega_m %.0f Hz', ...
    strrep(char(hfdr_column), '_', '\_'), hfdr_window_s, 100 * hfdr_overlap_fraction, ...
    hfdr_cross_frequency_hz, hfdr_max_frequency_hz)});

ax_chen_hfdr = subplot(2,1,1);
hold on;
edges = diff([0; chen_fine; 0]);
fine_first = find(edges == 1);
fine_last = find(edges == -1) - 1;
patch([t_common_s(fine_first)'; t_common_s(fine_last)'; t_common_s(fine_last)'; t_common_s(fine_first)'], ...
    repmat([0; 0; hfdr_top; hfdr_top], 1, numel(fine_first)), [0.88 0.88 0.88], 'EdgeColor', 'none');
plot(hfdr_time_s, chen_hfdr, 'Color', 'r', 'LineWidth', 1.2);
yline(mean(chen_hfdr, 'omitnan'), '--r', 'LineWidth', 1.2);
ylabel('HFDR [-]');
legend(["fine area", "Chen", sprintf('Chen mean %.3f', mean(chen_hfdr, 'omitnan'))]);
grid on;

ax_gated_hfdr = subplot(2,1,2);
hold on;
edges = diff([0; gated_fine; 0]);
fine_first = find(edges == 1);
fine_last = find(edges == -1) - 1;
patch([t_common_s(fine_first)'; t_common_s(fine_last)'; t_common_s(fine_last)'; t_common_s(fine_first)'], ...
    repmat([0; 0; hfdr_top; hfdr_top], 1, numel(fine_first)), [0.88 0.88 0.88], 'EdgeColor', 'none');
plot(hfdr_time_s, gated_hfdr, 'Color', 'b', 'LineWidth', 1.2);
yline(mean(gated_hfdr, 'omitnan'), '--b', 'LineWidth', 1.2);
xlabel('time [s]');
ylabel('HFDR [-]');
legend(["fine area", "Gated", sprintf('Gated mean %.3f', mean(gated_hfdr, 'omitnan'))]);
grid on;
linkaxes([ax_chen_hfdr, ax_gated_hfdr], 'xy');
ylim([0, hfdr_top]);
