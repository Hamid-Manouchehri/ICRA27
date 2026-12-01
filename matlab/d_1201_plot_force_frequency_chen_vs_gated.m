%% Frequency analysis of the interaction force |F|, Chen vs Gated, one trial each.
% Figure 1: |F| vs time, its FFT amplitude, its spectral power (Welch).
% Figure 2: individualized cross-over frequency (Memar & Esfahani 2018), one
% ANOVA per trial: F statistic of fine vs gross window I_R for each omega_c.
%
% Inputs:
%   - data/raw_data_archive/s14_2026-11-29b/ur5e_chen_vac_2d_wide_pear_shape_s14_rep2.csv
%   - data/raw_data_archive/s14_2026-11-29b/ur5e_gaze_assisted_chen_vac_2d_
%     9feat_held_out_pear_and_s14_on_wide_pear_shape_fine10_rep2.csv
%
% Outputs:
%   - two figures and the printed omega_c of each trial, nothing written to disk
%
% Depends on:
%   - functions/common_time_interp_fun.m
%   - functions/fine_mask_fun.m

clc;
clear;
close all;

script_directory = fileparts(mfilename('fullpath'));
addpath(fullfile(script_directory, 'functions'));

%% User Setting
% 1. Which two trials
read_chen_csv = "C:\Users\Hamidjoon\projects\ICRA27\data\raw_data_archive\s14_2026-11-29b\" + ...
    "ur5e_chen_vac_2d_narrow_pear_shape_s14_rep2.csv";
read_gated_csv = "C:\Users\Hamidjoon\projects\ICRA27\data\raw_data_archive\s14_2026-11-29b\" + ...
    "ur5e_gaze_assisted_chen_vac_2d_9feat_held_out_pear_and_s14_on_narrow_pear_shape_fine10_rep2.csv";
shape_index = 2;  % TODO shape of both trials: fine_gross 1, pear 2, ellipse 3

% 2. Welch windows
window_s = 2;  % Welch window length [s], paper 2
overlap_fraction = 0.5;  % Welch window overlap, 0 to < 1, paper 0.5

% 3. I_R and the omega_c search (figure 2)
candidate_cross_frequency_hz = 0.5:0.25:5;  % omega_c values searched [Hz], paper 0.5:0.25:4
% (2 s windows give 0.5 Hz bins: neighboring candidates tie, the lower one is
% reported; 0.5 Hz makes I_R = 1 in every window, so its F is NaN and skipped)
max_index_frequency_hz = 10;  % omega_m, top of the I_R sums [Hz], paper 10
fine_share_threshold = 0.8;  % TODO window is fine if >= this share is in the fine area, gross if <= 1 - this; 0.5 to 1

% 4. Shared, rarely changed
trim_start_s = 2;  % start transient left out [s]
dt_s = 0.002;  % common time step [s], 0.002 = 500 Hz
%% End User Setting

fprintf('reading:\n  %s\n  %s\n', read_chen_csv, read_gated_csv);
fprintf('writing:\n  nothing (figure only)\n');

chen = readtable(read_chen_csv);
gated = readtable(read_gated_csv);

% force magnitude and TCP position of both trials on one time grid
[t_s, chen_force_n, gated_force_n] = common_time_interp_fun( ...
    chen.time_s, hypot(chen.Fx_filt_N, chen.Fy_filt_N), ...
    gated.time_s, hypot(gated.Fx_filt_N, gated.Fy_filt_N), dt_s);
[~, chen_xy_m, gated_xy_m] = common_time_interp_fun( ...
    chen.time_s, [chen.coppeliasim_x_m, chen.coppeliasim_y_m], ...
    gated.time_s, [gated.coppeliasim_x_m, gated.coppeliasim_y_m], dt_s);

% fine area of each trial (geometry rule)
chen_fine = fine_mask_fun(chen_xy_m(:, 1), chen_xy_m(:, 2), shape_index);
gated_fine = fine_mask_fun(gated_xy_m(:, 1), gated_xy_m(:, 2), shape_index);

% leave out the start transient
keep = t_s >= t_s(1) + trim_start_s;
t_s = t_s(keep);
chen_force_n = chen_force_n(keep);
gated_force_n = gated_force_n(keep);
chen_fine = chen_fine(keep);
gated_fine = gated_fine(keep);


% FFT amplitude of the whole trial (mean removed, Hamming window as in Welch)
sample_count = numel(t_s);
trial_hamming_weight = 0.54 - 0.46 * cos(2 * pi * (0:sample_count - 1)' / (sample_count - 1));
frequency_hz = (0:floor(sample_count / 2))' / (sample_count * dt_s);

chen_fft = fft((chen_force_n - mean(chen_force_n)) .* trial_hamming_weight);
gated_fft = fft((gated_force_n - mean(gated_force_n)) .* trial_hamming_weight);
chen_amplitude_n = 2 * abs(chen_fft(1:numel(frequency_hz))) / sum(trial_hamming_weight);
gated_amplitude_n = 2 * abs(gated_fft(1:numel(frequency_hz))) / sum(trial_hamming_weight);


% spectral power (Welch): average power of overlapping Hamming windows,
% each window's mean removed
window_count = round(window_s / dt_s);
step_count = round(window_count * (1 - overlap_fraction));
hamming_weight = 0.54 - 0.46 * cos(2 * pi * (0:window_count - 1)' / (window_count - 1));
welch_frequency_hz = (0:floor(window_count / 2))' / (window_count * dt_s);
window_starts = 1:step_count:sample_count - window_count + 1;

% power of each window (one column per window) and its share in the fine area
chen_window_power = zeros(numel(welch_frequency_hz), numel(window_starts));
gated_window_power = zeros(numel(welch_frequency_hz), numel(window_starts));
chen_fine_share = zeros(numel(window_starts), 1);
gated_fine_share = zeros(numel(window_starts), 1);

for k = 1:numel(window_starts)
    rows = window_starts(k):window_starts(k) + window_count - 1;
    chen_window_fft = fft((chen_force_n(rows) - mean(chen_force_n(rows))) .* hamming_weight);
    gated_window_fft = fft((gated_force_n(rows) - mean(gated_force_n(rows))) .* hamming_weight);
    chen_window_power(:, k) = abs(chen_window_fft(1:numel(welch_frequency_hz))) .^ 2;
    gated_window_power(:, k) = abs(gated_window_fft(1:numel(welch_frequency_hz))) .^ 2;
    chen_fine_share(k) = mean(chen_fine(rows));
    gated_fine_share(k) = mean(gated_fine(rows));
end

chen_power_db = 10 * log10(2 * dt_s * mean(chen_window_power, 2) / sum(hamming_weight .^ 2));
gated_power_db = 10 * log10(2 * dt_s * mean(gated_window_power, 2) / sum(hamming_weight .^ 2));


% individualized cross-over frequency (Memar & Esfahani 2018, Sec. III-B),
% one ANOVA per trial: for each candidate omega_c, I_R of every window, then
% the F statistic of a one-way ANOVA between that trial's fine and gross
% windows; the best omega_c is where F is largest
% (the paper's two groups are high vs low damping, not fine vs gross)
chen_is_fine = chen_fine_share >= fine_share_threshold;
chen_is_gross = chen_fine_share <= 1 - fine_share_threshold;
gated_is_fine = gated_fine_share >= fine_share_threshold;
gated_is_gross = gated_fine_share <= 1 - fine_share_threshold;
chen_used = chen_is_fine | chen_is_gross;  % mixed windows left out
gated_used = gated_is_fine | gated_is_gross;

total_band = welch_frequency_hz > 0 & welch_frequency_hz <= max_index_frequency_hz;
chen_f_statistic = zeros(numel(candidate_cross_frequency_hz), 1);
gated_f_statistic = zeros(numel(candidate_cross_frequency_hz), 1);
chen_ir_all = zeros(numel(window_starts), numel(candidate_cross_frequency_hz));  % window x omega_c
gated_ir_all = zeros(numel(window_starts), numel(candidate_cross_frequency_hz));

for c = 1:numel(candidate_cross_frequency_hz)
    high_band = welch_frequency_hz >= candidate_cross_frequency_hz(c) & ...
        welch_frequency_hz <= max_index_frequency_hz;
    chen_ir = (sum(chen_window_power(high_band, :), 1) ./ sum(chen_window_power(total_band, :), 1))';
    gated_ir = (sum(gated_window_power(high_band, :), 1) ./ sum(gated_window_power(total_band, :), 1))';
    % group: true = fine window, false = gross window; 'off' = no ANOVA figure
    [~, chen_table] = anova1(chen_ir(chen_used), chen_is_fine(chen_used), 'off');
    [~, gated_table] = anova1(gated_ir(gated_used), gated_is_fine(gated_used), 'off');
    chen_f_statistic(c) = chen_table{2, 5};  % row 2 = groups, column 5 = F
    gated_f_statistic(c) = gated_table{2, 5};
    chen_ir_all(:, c) = chen_ir;
    gated_ir_all(:, c) = gated_ir;
end

[~, chen_best] = max(chen_f_statistic);
[~, gated_best] = max(gated_f_statistic);
chen_cross_frequency_hz = candidate_cross_frequency_hz(chen_best);
gated_cross_frequency_hz = candidate_cross_frequency_hz(gated_best);


fprintf('Chen:  omega_c %.2f Hz (F = %.2f; %d fine, %d gross windows); mean I_R there: fine %.3f, gross %.3f\n', ...
    chen_cross_frequency_hz, chen_f_statistic(chen_best), sum(chen_is_fine), sum(chen_is_gross), ...
    mean(chen_ir_all(chen_is_fine, chen_best)), mean(chen_ir_all(chen_is_gross, chen_best)));
fprintf('Gated: omega_c %.2f Hz (F = %.2f; %d fine, %d gross windows); mean I_R there: fine %.3f, gross %.3f\n', ...
    gated_cross_frequency_hz, gated_f_statistic(gated_best), sum(gated_is_fine), sum(gated_is_gross), ...
    mean(gated_ir_all(gated_is_fine, gated_best)), mean(gated_ir_all(gated_is_gross, gated_best)));


% figure: rows Chen, Gated; columns time, FFT amplitude, spectral power
figure('Name', 'force_frequency');
sgtitle('One trial each, wide pear rep 2: interaction force |F|');

ax1 = subplot(2,3,1);
plot(t_s, chen_force_n, 'Color', 'r');
xlabel('time [s]');
ylabel('|F| [N]');
legend("Chen");
grid on;

ax4 = subplot(2,3,4);
plot(t_s, gated_force_n, 'Color', 'b');
xlabel('time [s]');
ylabel('|F| [N]');
legend("Gated");
grid on;
linkaxes([ax1, ax4], 'xy');

ax2 = subplot(2,3,2);
plot(frequency_hz, chen_amplitude_n, 'Color', 'r');
xlabel('frequency [Hz]');
ylabel('FFT amplitude [N]');
legend("Chen");
grid on;

ax5 = subplot(2,3,5);
plot(frequency_hz, gated_amplitude_n, 'Color', 'b');
xlabel('frequency [Hz]');
ylabel('FFT amplitude [N]');
legend("Gated");
grid on;
linkaxes([ax2, ax5], 'xy');
xlim([0, 10]);

ax3 = subplot(2,3,3);
plot(welch_frequency_hz(2:end), chen_power_db(2:end), 'Color', 'r');
xline(chen_cross_frequency_hz, '-m', 'individual \omega_c');
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re 1 N^2/Hz]');
title(sprintf('Welch, %.1f s windows, %.0f%% overlap', window_s, 100 * overlap_fraction));
legend("Chen");
grid on;

ax6 = subplot(2,3,6);
plot(welch_frequency_hz(2:end), gated_power_db(2:end), 'Color', 'b');
xline(gated_cross_frequency_hz, '-m', 'individual \omega_c');
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re 1 N^2/Hz]');
legend("Gated");
grid on;
linkaxes([ax3, ax6], 'xy');


% figure: F statistic vs candidate omega_c, one ANOVA per trial
% (as Fig. 6, bottom row, of the paper)
figure('Name', 'individual_cross_frequency');
sgtitle({'One trial each, wide pear rep 2: fine vs gross window I_R of |F|', ...
    sprintf('%.1f s windows, %.0f%% overlap, \\omega_m %.0f Hz', ...
    window_s, 100 * overlap_fraction, max_index_frequency_hz)});

subplot(1,2,1);
plot(candidate_cross_frequency_hz, chen_f_statistic, '-o', 'Color', 'r');
xline(chen_cross_frequency_hz, '-m', sprintf('%.2f Hz', chen_cross_frequency_hz));
xlabel('\omega_c [Hz]');
ylabel('F statistic, fine vs gross windows');
title('Chen');
grid on;

subplot(1,2,2);
plot(candidate_cross_frequency_hz, gated_f_statistic, '-o', 'Color', 'b');
xline(gated_cross_frequency_hz, '-m', sprintf('%.2f Hz', gated_cross_frequency_hz));
xlabel('\omega_c [Hz]');
ylabel('F statistic, fine vs gross windows');
title('Gated');
grid on;
