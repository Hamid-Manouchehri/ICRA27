%% Spectral power of the interaction force per arm, s14 29 Nov b (Fig. 5 of Memar & Esfahani 2018).
% |F| down-sampled to 128 Hz, 2 s Hamming epochs with 50% overlap, averaged
% periodograms (Welch); mean +- 1 SD over the 12 trials of each arm.
% Also prints the paper's instability index I_R (eq. 3) per arm.
%
% Inputs:
%   - data/raw_data_archive/s14_2026-11-29b/: the 12 robot CSVs of each arm,
%     matched by read_*_pattern (every file is printed before reading)
%
% Outputs:
%   - two figures (unscaled; scaled by each trial's DC power), nothing
%     written to disk
%
% Depends on:
%   - none

clc;
clear;
close all;

% -------------------- Start User Settings --------------------
session_directory = "C:\Users\Hamidjoon\projects\ICRA27\data\raw_data_archive\s14_2026-11-29b";
read_chen_pattern = "ur5e_chen_vac_2d_*_shape_s14_rep*.csv";  % TODO arm A, 12 files
read_chen_filter_pattern = "ur5e_gaze_assisted_chen_vac_2d_gating_off_filter_*_rep*.csv";  % TODO arm B, 12 files
read_gated_pattern = "ur5e_gaze_assisted_chen_vac_2d_9feat_held_out_*_fine10_rep*.csv";  % TODO arm C, 12 files

sample_rate_hz = 128;  % down-sampled rate [Hz], paper: 128
epoch_s = 2;  % Welch epoch [s], paper: 2 (0.5 Hz bins)
overlap_fraction = 0.5;  % epoch overlap, 0 to < 1, paper: 0.5
trim_start_s = 2;  % start transient left out [s], 0 = none
cross_frequency_hz = 2.27;  % I_R omega_c [Hz], paper: 0.5 to 4, average 2.27
max_index_frequency_hz = 10;  % I_R omega_m [Hz], paper: 10
max_plot_frequency_hz = 30;  % x-axis limit [Hz], <= sample_rate_hz / 2
% -------------------- End User Settings --------------------

arm_pattern = [read_chen_pattern, read_chen_filter_pattern, read_gated_pattern];
arm_label = ["Chen", "Chen + filter", "Gated + filter"];
arm_color = {[0.84 0.15 0.16], [1.00 0.62 0.11], [0.12 0.47 0.71]};

listing = cell(1, 3);
fprintf('reading:\n');
for a = 1:3
    listing{a} = dir(fullfile(session_directory, arm_pattern(a)));
    fprintf('  %s (%d files):\n', arm_label(a), numel(listing{a}));
    fprintf('    %s\n', listing{a}.name);
end
fprintf('writing:\n  nothing (figures only)\n');

epoch_count = round(epoch_s * sample_rate_hz);
step_count = round(epoch_count * (1 - overlap_fraction));
hamming_weight = 0.54 - 0.46 * cos(2 * pi * (0:epoch_count - 1)' / (epoch_count - 1));
frequency_hz = (0:floor(epoch_count / 2))' / epoch_s;
psd_scale = 1 / (sample_rate_hz * sum(hamming_weight .^ 2));  % one-sided PSD [N^2/Hz]
high_band = frequency_hz >= cross_frequency_hz & frequency_hz <= max_index_frequency_hz;
index_band = frequency_hz > 0 & frequency_hz <= max_index_frequency_hz;

% PSD per trial (DC kept, as the paper scales by it) and I_R per trial
% (epoch mean removed: otherwise the mean force leaks into the lowest bins
% and dominates the denominator).
psd = cell(1, 3);  % [frequency x trial] per arm
index_r = cell(1, 3);
for a = 1:3
    for k = 1:numel(listing{a})
        read_csv = fullfile(listing{a}(k).folder, listing{a}(k).name);
        opts = detectImportOptions(read_csv);
        opts.SelectedVariableNames = ["time_s", "Fx_filt_N", "Fy_filt_N"];
        T = readtable(read_csv, opts);
        t_s = (T.time_s(1) + trim_start_s:1 / sample_rate_hz:T.time_s(end))';
        force_n = interp1(T.time_s, hypot(T.Fx_filt_N, T.Fy_filt_N), t_s);

        epoch_start = 1:step_count:numel(force_n) - epoch_count + 1;
        power = zeros(numel(frequency_hz), 1);
        power_no_mean = zeros(numel(frequency_hz), 1);
        for s = epoch_start
            epoch_n = force_n(s:s + epoch_count - 1);
            spectrum = fft(epoch_n .* hamming_weight);
            spectrum_no_mean = fft((epoch_n - mean(epoch_n)) .* hamming_weight);
            power = power + abs(spectrum(1:numel(frequency_hz))) .^ 2;
            power_no_mean = power_no_mean + abs(spectrum_no_mean(1:numel(frequency_hz))) .^ 2;
        end
        power = psd_scale * power / numel(epoch_start);
        power(2:end) = 2 * power(2:end);
        psd{a}(:, k) = power;
        index_r{a}(k) = sum(power_no_mean(high_band)) / sum(power_no_mean(index_band));
    end
end

fprintf('I_R (omega_c %.2f Hz, omega_m %.0f Hz), mean (SD) over trials:\n', ...
    cross_frequency_hz, max_index_frequency_hz);
for a = 1:3
    fprintf('  %-15s %.3f (%.3f), n = %d\n', arm_label(a), mean(index_r{a}), ...
        std(index_r{a}), numel(index_r{a}));
end

plot_bins = frequency_hz > 0 & frequency_hz <= max_plot_frequency_hz;
f_hz = frequency_hz(plot_bins);
chen_dc = mean(psd{1}(1, :));


% (a) unscaled: dB re Chen's mean DC power, so force level shows as a shift
figure('Name', 'force_spectral_power_unscaled');
hold on;
for a = 1:3
    power_db = 10 * log10(psd{a}(plot_bins, :) / chen_dc);
    m = mean(power_db, 2);
    s = std(power_db, 0, 2);
    fill([f_hz; flipud(f_hz)], [m - s; flipud(m + s)], arm_color{a}, ...
        'FaceAlpha', 0.2, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(f_hz, m, 'Color', arm_color{a}, 'LineWidth', 1.5);
end
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re Chen DC]');
legend(arm_label);
title({'Average of 12 trials per arm (s14, 29 Nov b), \pm1 SD', ...
    '|F| spectral power, unscaled'});
grid on;


% (b) scaled: each trial divided by its own DC power (paper: DC-ratio scaling)
figure('Name', 'force_spectral_power_scaled');
hold on;
for a = 1:3
    power_db = 10 * log10(psd{a}(plot_bins, :) ./ psd{a}(1, :));
    m = mean(power_db, 2);
    s = std(power_db, 0, 2);
    fill([f_hz; flipud(f_hz)], [m - s; flipud(m + s)], arm_color{a}, ...
        'FaceAlpha', 0.2, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(f_hz, m, 'Color', arm_color{a}, 'LineWidth', 1.5);
end
set(gca, 'XScale', 'log');
xlabel('frequency [Hz]');
ylabel('power [dB re own DC]');
legend(arm_label);
title({'Average of 12 trials per arm (s14, 29 Nov b), \pm1 SD', ...
    '|F| spectral power, scaled by DC'});
grid on;
