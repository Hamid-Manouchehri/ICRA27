%% Each metric with vs without gaze features, one mean per subject.
% Wilcoxon signed-rank test on the per-subject means of f1-f5 (with gaze)
% minus f3-f5 (without gaze), one block per metric.
%
% Inputs:
%   - data/processed_data/gaze_trial_metrics_f1_f5_vs_f3_f5_s10_s18_step_1s.csv
%
% Outputs:
%   - results printed, nothing written to disk
%
% Depends on:
%   - none

clc;
clear;
close all;

%% User Setting
% step_1s = non-overlapping 1 s windows; without it: a 1 s window every 0.1 s
read_csv = "C:\Users\Hamidjoon\projects\ICRA27\data\processed_data\" + ...
    "gaze_trial_metrics_f1_f5_vs_f3_f5_s10_s18_step_1s.csv";

with_gaze_code = 1;  % model: f1-f5 (with gaze): 1, f3-f5 (without gaze): 2
without_gaze_code = 2;

% End User Setting
%% Main Body

fprintf('reading:\n  %s\n', read_csv);
fprintf('writing:\n  nothing (printout only)\n');

T = readtable(read_csv);

% mean of every column per subject (empty values skipped), one row each
W = groupsummary(T(T.model == with_gaze_code, :), 'subject', 'mean');
N = groupsummary(T(T.model == without_gaze_code, :), 'subject', 'mean');

fprintf('\nwith - without gaze (mean of %d subjects), Wilcoxon p\n', height(W));

%% accuracy
d = W.mean_accuracy - N.mean_accuracy;
fprintf('accuracy: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% balanced accuracy
d = W.mean_balanced_accuracy - N.mean_balanced_accuracy;
fprintf('balanced accuracy: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% precision (Fine)
d = W.mean_precision_fine - N.mean_precision_fine;
fprintf('precision: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% recall (Fine)
d = W.mean_recall_fine - N.mean_recall_fine;
fprintf('recall: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% false positive rate
d = W.mean_false_positive_rate - N.mean_false_positive_rate;
fprintf('false positive rate: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% ROC-AUC
d = W.mean_roc_auc - N.mean_roc_auc;
fprintf('ROC-AUC: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% fine-entry delay [s], entries detected by both models
d = W.mean_fine_entry_delay_paired_s - N.mean_fine_entry_delay_paired_s;
fprintf('fine-entry delay: %+.3f s, p = %.3f\n', mean(d), signrank(d));

%% fine-exit delay [s], exits detected by both models
d = W.mean_fine_exit_delay_paired_s - N.mean_fine_exit_delay_paired_s;
fprintf('fine-exit delay: %+.3f s, p = %.3f\n', mean(d), signrank(d));

%% missed fine-entry rate
d = W.mean_missed_fine_entry_rate - N.mean_missed_fine_entry_rate;
fprintf('missed entry rate: %+.4f, p = %.3f\n', mean(d), signrank(d));

%% false switches per minute
d = W.mean_false_switches_per_min - N.mean_false_switches_per_min;
fprintf('false switches/min: %+.3f, p = %.3f\n', mean(d), signrank(d));
