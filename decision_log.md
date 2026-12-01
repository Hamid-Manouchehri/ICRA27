# Decision Log

** chain of reasoning that justifies a modeling choice! **

Running record of decisions, findings, assumptions, actions and outputs,
kept as the project's context backup. Claude appends an entry after each
one, without asking, and reads this file first when session context is
lost. Git history still records *what* changed in code; entries here
record the why, the evidence, and where the output lives.

Entry format: `### YYYY-MM-DD [tag] — title`, then 2-6 terse lines.
Tags: decision, finding, assumption, action, open. Every number names its
source (script + file). Numbers from chat or scratchpad analysis are
marked "not paper-grade" (see the 2026-09-12 rule below).

Entries before 2026-09-11 are reconstructed retroactively from project
history, not contemporaneous. 2026-09-14 to 2026-11-01 were not logged
(see git log). Entries 2026-11-02 to 2026-11-05 were backfilled on
2026-11-05 from session notes; their days are approximate.

## Current state (overwritten in place; last updated 2026-11-08)
- Pipeline now: hand labels (0) -> W 1 s features (1) -> hold-out split
  (2) -> logistic regression (3), all offline; controller runs the model
  online (4); MATLAB analysis of those sessions (5), offline.
  PIPELINE.md covers only the older LOSO/LOSHO pipeline.
- Decided 2026-11-05: "Fine" = labeler judgment. A trial's own hand
  labels are its ground truth; fine_mask_fun geometry is only a proxy.
- Main thread (2026-11-06..08): cut the P(Fine) delay (today = 1s_base,
  ellipse: enter Fine 0.7 s, leave 0.3 s). Small levers only: window-end
  labels (-0.1 s enter), threshold, causal filters. 0.5 s window: enter
  0.5 / leave 0.0 s, but extra switches 0.9 -> 2.5/min. Stages 2/3/eval
  point at W 0.5 s, new rule (settings only, uncommitted).
- Gaze features change ~0.5 s before robot/force at entering Fine, but no
  admissible feature changes well before the label. Lead targets (label at
  t + L) raise error and flicker for every feature set (2026-11-08); all-
  window training enters 0.1-0.3 s earlier at higher error and 1.6-3x
  flicker. Best rule-compliant set (old rule, 1-SE k=7) is more accurate
  (ellipse MAE 0.189 vs 0.202, AUC 0.895 vs 0.862), not earlier. Feature
  searches must apply the POSITIONAL/FORCE lists (2026-11-08).
  Enter/leave asymmetry: a ~0.2-0.35 s behavior/label shift plus lopsided
  max/p90 window statistics.
- Next (user to choose): confound boundary for position-derived features
  not on the lists (gaze_gaze_net_displacement, robot_*_shannon_entropy*,
  robot speed); adopt 0.5 s, the only lever that cut both delays
  (controller classifier_window_s must match; confirm on another hold-out),
  optionally with the k=7 features rebuilt at 0.5 s; fix the explainer
  page's AUC figure. Explainer: doc/html/enter_leave_timing.html.
- Ellipse hold-out has been used for many development decisions; a paper
  number needs another hold-out.
- Open: hand-label the 66 Gated test trials (the labeling tool needs a
  path/naming change first; user said not yet, 2026-11-05).
- Open: all labels are from one labeler, the user (an author); no
  agreement data exists. An independent second labeler on a subset is
  needed for the paper.
- Open: paper aims to predict regime changes before the force does; the
  lag of P(Fine) vs force has not been measured (several gaze features
  change before force, 2026-11-06, offline).
- Open: excluded_trial_stems vs chen_manual names; s24/s23 path mismatch.
- Later candidates: recency weighting inside the window (lag only).
- Next (older): user runs d_1029 (ROC) and
  d_1019_feature_timing_at_regime_change.m; check the September
  lead-time sweep.
- Not paper-grade yet: the 0.6 s lag, online AUC, and all scratchpad
  numbers (offline, one hold-out).
- On hold, resume only if asked: eq. (7)/(11) offline replay; all-trials
  guidance analysis.
- Offered, not started: all-trials AUC script; lag-shifted ROC in d_1029;
  offline replay script; current-pipeline section in PIPELINE.md; moving
  the lag-check scripts into the repo.

---

### 2026-09-07 — Switch from Otsu/automatic labeling to manual labeling
Damping `B` is a deterministic function of filtered force magnitude (Chen
controller law), so an Otsu threshold on force-derived signal produces
labels that are circular with force-derived features — the classifier
would just decode the control law, not detect task demand. Switched to
hand-labeling from trace/video replay instead.

### 2026-09-08 — Exclude positional + force features (robot, and mirrored gaze positional)
Same root cause as above: TCP position and force enter the admittance law
directly, so leaving them in lets the classifier trivially recover the
label from the control law rather than from task-demand signal. Split into
`POSITIONAL_FEATURE_NAMES` / `FORCE_FEATURE_NAMES` with independent
toggles so future confound categories can be added without touching call
sites.

### 2026-09-08 — Rank features per-fold, not on pooled data, before top-N selection
Ranking on pooled data before splitting leaks the held-out LOSO subject's
information into the feature list. Every optimal-feature-count and top-N
result reflects only the training folds.

### 2026-09-09 — Add LOSHO (leave-one-shape-out) alongside LOSO
LOSO tests generalization to a new subject on shapes already seen in
training — it doesn't test generalization to unseen task geometry, which
is the actual claim of interest. Per-shape class balance is uneven
(ellipse 41/59, fine_gross 77/23, pear 20/80), so per-shape majority
baseline is reported alongside accuracy; a single global baseline would be
misleading given the imbalance.

### 2026-09-09 — Merge build_modality_feature_dataset_all.py into build_modality_feature_datasets.py
Reduces pipeline complexity by one fewer script to keep in sync. Verified
byte-identical output (64 windows x 262 columns, 0 cell differences)
before switching over.

### 2026-09-11 — Add persistence baseline ("assume label didn't change")
Majority-class baseline alone is misleading for anticipation: at short
lead times the label mostly hasn't changed yet, so persistence reaches
~100% and is the real bar the classifier must beat, not majority-class.
Required for the lead-time sweep and for LOSHO's imbalanced per-shape test
sets.

### 2026-09-11 — Fix lead_time_sweep_s / window_step_s mismatch in compare_loso_feature_sets.py
`window_step_s` changed to 2.0 s but the lead-time sweep still had a stale
local value (0.5), silently doubling every reported lead time. Separately,
`round(lead_s / window_step_s)` was collapsing sweep points that should
stay distinct (1s->0, 3s->2), so sweep points were changed to (0, 2, 4, 6)
s — exact multiples of window_step_s.

### 2026-09-11 — Extend compare_loso_feature_sets.py in place for lead-time analysis, not a new script
Initially built as a standalone script; reverted to modifying the existing
one, since duplicate lead-time logic living in two places drifts out of
sync (e.g. the window_step_s bug above would then need fixing twice).

### 2026-09-11 — Removed "significantly improves the VAC controller" claim from abstract draft
Checked against raw_data: 0 trials exist under the gaze-assisted
closed-loop controller (`ur5e_gaze_assisted_adm_2d`) — only the reactive
Chen controller has trials. No closed-loop experiment exists to support a
controller-improvement claim. Replaced with the supported claim: gaze
extends the horizon over which task demand is predictable (W_2s lead-time
sweep: +2.7 pts at 4s, +4.4 pts at 6s over robot-only).

### 2026-09-12 — Persistence baseline is degenerate at window offsets 0 and 1
At offset 0 it scores the label against itself. At offset 1, with contiguous
non-overlapping windows (window_step_s >= window_size_s), the purity filter
removes every window containing a label change, so no surviving consecutive
pair can disagree. Confirmed: exactly 1.000 in all 16 fold-rows at 0 s and
2 s, versus 0.48-0.71 at 4 s and 6 s. build_paper_results.py flags these
horizons and writes NaN for the vs-persistence statistics instead of
quoting a baseline that carries no information.

### 2026-09-12 — Paper numbers come from files, never from analysis run in chat
Several reported values (Chen damping AUC, the Fine/Gross damping
difference, every p-value) existed only in a terminal transcript and were
not reproducible or checkable. build_paper_results.py now regenerates every
quoted number into paper_fig*/paper_tab* CSVs plus paper_claims_W_2s.csv,
which maps each claim to its source file, column, and row filter.

### 2026-09-12 — Report per-fold mean, not pooled accuracy
Pooled (micro) LOSO accuracy concatenates every fold's predictions and
scores once (robot: 98.01%); the mean of per-fold accuracies is 98.11%.
Only per-fold values support the paired across-subject tests, so the paper
uses per-fold mean +/- SD throughout and never mixes the two conventions.

### 2026-09-12 — Analysed trial count is 86, not 103
103 trials were recorded; 12 belong to excluded s18; of the remaining 91,
five produced zero windows in the built dataset: s10 narrow/ellipse/cw,
s11 wide/ellipse/cw, s13 wide/fine_gross/cw, s15 narrow/pear/cw and
narrow/pear/ccw. s13's is explained (no tobii label file). The other four
have valid labels, 94.6-99.8% gaze validity, full 120 s duration, and
normal robot/gaze stream overlap -- cause not yet identified.

### 2026-09-13 — s18 reinstated with a new recording session
A new s18 session was recorded and manually labeled today: 24 raw files
+ 24 labeled files, full 12-condition coverage (3 shapes x 2 bandwidths
x 2 directions), all robot/tobii pairs present -- verified clean, unlike
the exhaustive-check issues found in some s10-s17 trials. This is a
DIFFERENT recording session from the s18 excluded on 2026-09-11 (that
exclusion reason -- uniform "fine" behavior throughout, performance well
below other subjects -- was never independently confirmed as a
pre-registered, classifier-independent criterion; see that entry). s18
is included going forward: expected_subjects in build_paper_results.py
updated to (10..18). Steps 2-5 must be re-run to fold it into any
result; nothing downstream reflects it yet.

### 2026-11-02 [finding] — 1win_ahead label shift is a no-op (hold-out pipeline)
`num_win_label_moveforward = 1` in build_holdout_feature_dataset.py
changes 0 of 4,953 window labels in features_all_{train,test}_W_1s.csv
and drops 2,054 windows (29%). Same mechanism as the 2026-09-12
persistence entry: the purity filter plus the 0.5 s post-change margin
leave no adjacent pair with different labels. Every
*_1win_ahead_W_1s.joblib model, including those run online, is a
current-phase classifier with no anticipation.

### 2026-11-02 [finding] — Online P(Fine) lags the TCP by ~0.6 s
Per Gated trial: AUC of P(Fine)(t + L) vs a reference r(t), for L = -3..3 s
in 0.1 s steps; best lag = argmax. Geometry reference (fine_mask_fun),
66 trials: median 0.6 s, 62/66 positive, AUC 0.83 at L = 0, 0.92 at best L.
Hand labels moved by position (50-NN majority, s11, s14-18, 36 trials):
median 0.6 s (0.3-1.0), AUC 0.84 -> 0.95. Not paper-grade: scratchpad
check_pfine.py and check_labels.py (temp dir, not in repo).

### 2026-11-03 [finding] — The lag comes from the training target
Each window is labeled with its own label, so online the target is the
majority label of the trailing 1 s window: lag ~ W/2 + 10 Hz hold
(0.57 s measured). Aligned on label changes, P(Fine) crosses 0.5 at
+0.76 s entering Fine and +0.28 s leaving it. Removing the transition
filter alone would not remove the lag. Not paper-grade: scratchpad
check_window_lag.py.

### 2026-11-03 [finding] — Offline hold-out AUC overstates online performance
Held-out-shape test AUC is 0.96-0.97 (predictions CSVs), but those test
windows exclude every transition, where the online errors are. Online vs
geometry: 0.83 at L = 0. Outliers: s21 (P(Fine) high everywhere); s19
and s20 narrow pear have the lowest AUCs (0.65-0.71).

### 2026-11-04 [decision] — Hand labels dropped from d_1029; geometry is the test reference
Hand labels exist only for the training-session Chen recordings (s10-18),
not the test trials, and s23 has none. Moving them by position onto a
different recording was judged meaningless (user's call), so all label
code was removed. Gated test trials are scored against fine_mask_fun
(fine_gross, pear: x > 0.06; ellipse: x > 0.08 or x < -0.11).

### 2026-11-04 [action] — d_1029_plot_damping_vs_position_chen_vs_gated.m updated
Added a per-lap figure (laps from lap_times_by_start_crossing_fun) and a
per-trial ROC of Gated P(Fine) vs the geometric fine area (perfcurve);
removed the label code. Output: figures only. Uncommitted.

### 2026-11-05 [open] — Test plan for a retrained classifier (recommended, not confirmed)
First an offline replay: run the model every 0.1 s on trailing windows
over the hand-labeled s10-18 Chen recordings (same-trial labels); measure
switch times, AUC with transitions, false switches. The old model should
reproduce ~0.6 s. Then new online Gated sessions, which alone support
controller-performance claims. The replay script does not exist yet.

### 2026-11-05 [open] — What "Fine" means: labeler judgment or geometric region
Sets the training target and whether test trials need hand labels. On the
labeled recordings, labels vs geometry agree 0.80 on fine_gross (65% vs
49% Fine) and ~0.90 on pear and ellipse, with a 0.0-0.1 s timing offset.
The labeling tool shows only the TCP path. If labeler judgment: label the
Gated trials blind, with a second labeler on 10-20%. No inter-rater data
is known for the training labels.

### 2026-11-05 [open] — Controller output paths mismatch (s24 robot, s23 Tobii)
ur5e_gaze_assisted_chen_vac_2d.py line 275 writes the
..._s24_on_narrow_pear_shape robot CSV; line 290 writes the
..._s23_on_narrow_pear_shape Tobii CSV. Fix before the next recording.

### 2026-11-05 [assumption] — Which model each test subject ran
From the controller's comments: s11 and s14-18 ran held-out shape+subject
models; s19-23 ran held-out shape only. Not checked against session logs.

### 2026-11-05 [open] — Check the September lead-time sweep before a new target
compare_loso_feature_sets.py already labels at a lead (0/2/4/6 s, W 2 s);
4 and 6 s were non-degenerate (2026-09-11 and 09-12 entries). Check how
it built its targets before writing a new one.

### 2026-11-05 [decision] — decision_log.md becomes the context backup
User asked that decisions, findings, assumptions, actions and outputs be
logged here from now on, without asking, and read after context loss.
Header rewritten for the wider scope; "Current state" block added.

### 2026-11-05 [decision] — "Fine" is the labeler's judgment; geometry is a proxy
User's decision. Matches writing/test/main.tex line 313 (labels judged
visually "with the local geometry of the shape as reference"). A trial's
own hand labels are its ground truth; fine_mask_fun results (0.6 s lag,
AUC 0.83) remain a proxy check. Supersedes the reference choice in the
2026-11-04 entry; not using labels moved from other recordings stands.
Consequence: scoring the online classifier needs hand-labeled Gated trials.

### 2026-11-05 [finding] — Labeling tool can't read the test-session files as is
manual_label_chen_var_adm_2d_by_live_replay.py reads data/raw_data/ with
the training-session file naming; test trials are in
raw_data/test_subjects/ under other names. Labeled files exist for s10-18
only. Current playback settings: 80x, stride 80 samples; whether the
training labels used these settings is unknown.

### 2026-11-05 [open] — Paper's anticipation aim vs force not yet measured
main.tex line 296 (as of 2026-11-05): "aiming to predict regime changes
before they appear in the interaction force". Online P(Fine) lags the TCP
by ~0.6 s (geometry and labels); its timing relative to force changes has
not been measured.

### 2026-11-05 [finding] — All hand labels come from one labeler, the user
s10-18 were labeled by the user alone, who is also an author and knows the
hypotheses. No inter-rater data exists. An independent second labeler on
a subset (training and test trials) is needed to report agreement;
re-labeling by the same person only gives intra-rater consistency.

### 2026-11-05 [decision] — Labeling tool not adapted for test trials yet
User's call: keep manual_label_chen_var_adm_2d_by_live_replay.py as is
for now. The Gated test trials stay unlabeled until this is revisited.

### 2026-11-05 [finding] — The model is dominated by a reactive robot feature
Standardized LR coefficients (3 ellipse held-out models; coef_ is for
"Gross"): robot_direction_concentration +4.3 to +4.6; gaze path
efficiency +1.2, gaze p90 gaze-EE distance +1.3 to +1.5, robot
std_curvature -1.1 to -1.2. Medians over all windows, Fine vs Gross:
direction concentration 0.83 vs 0.99, p90 distance 0.019 vs 0.034 m,
path efficiency 0.21 vs 0.40, std curvature 335 vs 59 (1/m). Direction
concentration measures how much the TCP turned in the last window, so it
can only react after the TCP is in the curvy section.

### 2026-11-05 [open] — Recency weighting inside the window (user's idea)
Weight samples by age (linear ramp, newest = 1, oldest = 0). For a feature
that is a plain average, a step reaches half weight at 0.29 W instead of
0.5 W, and 3/4 weight at 0.5 W instead of 0.75 W. Noise std is x1.15,
the same as a uniform 0.75 W window. The four deployed features aren't
plain averages, so this is a guide only. Expected: lag ~0.6 -> ~0.4 s,
no anticipation. Works with pure-window training (no target change).
Needs the same weights in classifier_feature_bank for training and the
controller, then a retrain. Not started.

### 2026-11-05 [decision] — Retrain with a target at the window end (+ lead)
User chose this over weighting first. Plan for build_modality_feature_
datasets.py: step 0.1 s (the controller's 10 Hz); target = per-sample
label at window end + lead (lead 0 first, then a sweep); drop the purity
filter (windows may contain a change); drop only windows whose target is
None or within a small margin of a change. Keep W = 1 s on the first run
so only the target changes. In stage 2 set num_win_label_moveforward = 0
(the lead now lives in stage 1). User drafts, Claude debugs.

### 2026-11-05 [finding] — A 0.5 s post-change margin would defeat the new target
With the target at the window end, dropping targets in the 0.5 s after a
change removes exactly the "just entered Fine" windows the model must
learn to call early. Labels vs geometry differ by only 0.0-0.1 s, so a
small margin (about +/-0.2 s, or none) is enough. Test windows should
keep everything except None targets, so their predictions act as the
offline replay.

### 2026-11-05 [action] — Visual explainer of the window-end fix published
Private page: https://claude.ai/artifact/QqWjk7n3P3tNm5uLGe2PEB (local
copy: doc/html/window_end_labeling.html). Schematic P(Fine) curves,
today's vs new window labeling, a slider for one window, the three
setting changes, the 3-step check. Curves are illustrative, not data.

### 2026-11-05 [finding] — Switch timing vs the geometric fine area: common lag + shape part
62 Gated trials, 610 clean entries/exits (fine_mask rule; P(Fine) crosses
0.5 and stays >= 0.3 s). Enter Fine: median 0.90 s after, window then 90%
Fine. Leave Fine: 0.24 s after, window 76% Fine. Per shape (enter/leave):
ellipse 0.81/0.30 s, fine_gross 0.68/0.50 s, pear 1.48/-0.28 s.
Interpretation: half the sum, ~0.55-0.60 s for every shape, is a common
lag (window); half the difference, 0.09 / 0.26 / 0.88 s, is a Fine zone
narrower than the geometric area, largest on pear (it drops to Gross
before the TCP leaves). The earlier "3/4 of the window" and +0.76/+0.28 s
came from labels moved from other recordings; vs geometry ~3/4 holds for
the ellipse only. Not paper-grade: scratchpad check_fine_share_at_switch.py.
Explainer page captions corrected to match.

### 2026-11-05 [finding] — Why the window rules were chosen originally
The classifier pipeline dates from 2026-08-31, for the offline question
"can the features tell Fine from Gross?"; the online controller came on
2026-09-16 and reused it. Pure windows + margin: "to remove ambiguous
transitions" (main.tex line 313); margin size adapted from earlier label
sets (code comment, build_modality_feature_datasets.py lines 150-153);
clean-sample rule copied from KD_test. Non-overlapping step: PIPELINE.md
gives no reason; likely (inference) to avoid near-duplicate windows
leaking across stage 1's random window-level split.

### 2026-11-05 [action] — Stage 1 rewritten for window-end labels
build_modality_feature_datasets.py: window_step_s 1.0 -> 0.1; new
label_lead_s = 0.0 and target_margin_s = 0.2; trial_class_label = label of
the last robot sample at or before window end + lead; windows with a
change are kept. New columns: target_time_s, target_near_change,
window_is_pure (old rule, for the baseline). Outputs renamed
*_W_1s_step_0p1s_lead_0s.csv (old W_1s files untouched). Checked on
s14 wide fine_gross (in memory, no files written): end labels correct,
pure windows keep their own label, 1157 windows, step 0.100 s. Not run in
full yet. Stage 2 still needs: num_win_label_moveforward = 0 and a
train-row filter (new: drop target_near_change; baseline: pure only).

### 2026-11-05 [finding] — fine_gross hand labels change about every second
s14 wide fine_gross: 67 label changes in 120 s; Fine segments median
0.96 s (0.48-5.45), Gross 1.28 s. Ellipse (s16 narrow) and pear (s18 wide)
segments are 3-11 s. A 1 s window is as long as the fine_gross segments,
so on that shape only ~1/3 of windows are pure and 23% of targets fall
within 0.2 s of a change. Argues for trying a shorter window on fine_gross.

### 2026-11-05 [decision] — HTML pages live in doc/html/
User asked that visual pages be kept in the project. New pages are
written in doc/html/ and published from there. doc/* is git-ignored
(.gitignore line 5), so they are local only unless an exception is added.

### 2026-11-06 [finding] — Stage 1 full run done and checked
User ran build_modality_feature_datasets.py (manifest
data/json/build_modality_feature_datasets_20261105_203410.json): 98 trials,
112,519 windows, 6,252 s. Pure 62%, near a change 11%, Fine 46% (pear: 78%
pure, 27% Fine; ellipse 54%/45%; fine_gross 55%/66%). Check vs the old
features_robot_*_W_1s.csv: every 10th pure window = the old 7,007 rows,
7,007/7,007 matched, same start times and labels; direction_concentration
equal except 7 NaN-in-both and 2 diffs < 1e-4. So window_is_pure is a
faithful baseline. Note: at 0.1 s step, num_win_label_moveforward = 1 would
now shift labels by 0.1 s (no longer a no-op); stage 2 must set it to 0.

### 2026-11-06 [finding] — Stage 1's random split is never used as a split
User asked whether stage 1's window-level split leaks. On its own it would
(at 0.1 s step, neighbors share 90% of samples). But every consumer pools
train+test back first: build_holdout_feature_dataset.py (lines 128-129,
then whole-trial split by shape/subject), compare_loso_feature_sets.py and
find_optimal_feature_count.py (pool, then leave-one-subject-out), and the
d_1019 MATLAB scripts (pool, per-feature AUC). Remaining caveat: a
shape-only hold-out keeps the test subjects in train (other shapes); with
shape+subject (union) only the intersection cells are fully unseen. Fine
for baseline-vs-new (same split); for a paper number, score the
intersection.

### 2026-11-06 [action] — Stage 2 updated for the new target
build_holdout_feature_dataset.py (user asked): reads the
*_W_1s_step_0p1s_lead_0s.csv pair; num_win_label_moveforward 1 -> 0;
held_out_criteria = {"shape": ["ellipse"]} (subject 11 dropped); new
setting train_rows = "new" (drop target_near_change) | "baseline"
(window_is_pure only), applied to train rows only. Test file has no rule
tag (identical for both rules). Dry run, no files written: ellipse test
37,633 rows (4,718 near a change, kept); train new 62,544 (balanced from
67,667), baseline 44,340 (from 49,811); train has no ellipse; test
identical across rules. Baseline train still has 2,257 near-change rows:
expected, since purity looks inside the window and the margin is ±0.2 s.

### 2026-11-06 [finding] — Why lead 0 first; a lead sweep needs no stage-1 rebuild
User asked why label_lead_s = 0 if the goal is earlier detection. Lead 0
targets the lag (old pure-window rule ~ "label of the whole window", so
P(Fine) switches ~0.6 s late); lead > 0 is anticipation, planned as the
next step (lead sweep). Correction to the stage-2 comment written today:
at 0.1 s step, num_win_label_moveforward = k gives the same label as
label_lead_s = 0.1*k (window i+k ends 0.1*k s later), so a sweep can run
in stage 2 (~1 min) instead of a 1.7 h stage-1 rebuild per lead, provided
target_near_change is shifted with the label (currently it is not).

### 2026-11-06 [action] — Stage 2 baseline run (ellipse held out)
User ran build_holdout_feature_dataset.py with train_rows = "baseline":
wrote features_all_train_held_out_ellipse_shape_baseline_W_1s_step_0p1s_
lead_0s.csv and features_all_test_held_out_ellipse_shape_W_1s_step_0p1s_
lead_0s.csv (12:28). The "new" train file is not written yet.

### 2026-11-06 [action] — Stage 3 settings for the new target
train_logistic_regression.py (user asked): reads the ellipse-held-out
new/baseline train file + shared test file; outputs named
logistic_regression_held_out_ellipse_shape_{new,baseline}_W_1s_step_0p1s_
lead_0s*; identifying_columns += window_end_s, target_near_change,
window_is_pure. Set to "new"; user swaps _new_/_baseline_ in 4 names.
Dry run (nothing written): test accuracy on all 37,569 ellipse windows
new 0.818, baseline 0.815. Not paper-grade; delay is the metric that
matters, accuracy barely differs.

### 2026-11-06 [action] — Stage 3 run: ellipse new + baseline models
User trained both (14:22): data/models/logistic_regression_held_out_
ellipse_shape_{new,baseline}_W_1s_step_0p1s_lead_0s.joblib, with
_coefficients.csv and _predictions.csv in data/processed_data/. Next:
evaluation (delay entering/leaving Fine vs hand labels, per test trial).

### 2026-11-06 [finding] — Window-end labels barely reduce the delay (ellipse)
New script scripts/evaluate_switch_delay.py (user asked Claude to write
it); dry run, no files written. Ellipse held out, 33 test trials, delay =
P(Fine) crosses 0.5 and holds 0.3 s, vs hand label at window end:
enter Fine baseline +0.70 s (IQR 0.50-1.00) vs new +0.60 s (0.50-0.90),
paired new-baseline -0.10 s; leave Fine +0.30 s both, paired 0.00 s.
Best lag (lag scan) 0.5 s for both; AUC at lag 0 0.88 vs 0.89; unmatched
switches/min 1.04 vs 0.53. Baseline matches the online ~0.6 s (enter
0.90 / leave 0.24 vs geometry), so the measurement looks sound.
Interpretation (not verified): the lag comes mostly from the 1 s window
and features, not from the labeling rule. Enter is ~2x slower than leave.
Not paper-grade: offline, one hold-out, 0.1 s resolution.

### 2026-11-06 [finding] — Lowering the Fine threshold barely helps
Threshold sweep 0.5 -> 0.3 on the ellipse models (evaluate_switch_delay
logic, in memory): new enter 0.6 -> 0.5 s but leave 0.3 -> 0.4 s, missed
events 6 -> 25, switches/min 19.5 -> 21.9; baseline enter stays 0.7 s.
P(Fine) passes 0.3-0.5 quickly, so the lag is in when P starts to move
(window/features), not in the threshold. Not pursued further.

### 2026-11-06 [action] — Stage 1 set to a 0.5 s window (not run)
User chose to try a shorter window. build_modality_feature_datasets.py:
window_size_s 1.0 -> 0.5, outputs *_W_0p5s_step_0p1s_lead_0s.csv (1 s
files untouched). 1 s windows hold ~60 gaze / ~500 robot samples, so the
6/10 minimum-sample gates still pass at 0.5 s. Online use would need the
controller's classifier_window_s = 0.5 too. evaluate_switch_delay.py now
rounds change_time_s so events pair across window sizes.

### 2026-11-06 [open] — excluded_trial_stems does not match chen_manual names
The two audit-flagged trials (s14 narrow and s16 wide fine_gross ccw) are
listed with "otsu_labeled" stems, so chen_manual ("live_labeled") never
excludes them; both are in the W 1 s build (609 and 576 windows). No log
entry says whether that was intended. Decide before the next stage-1 run.

### 2026-11-06 [action] — Stage 1 computes only the model's features
build_modality_feature_datasets.py (user chose option 1 of 4 to cut the
1.7 h build): new setting features_to_compute ("all"-table names; () =
every feature). Default = the 4 model features + robot_mean_position_x/y
(6 of 249 bank features; DSJ and mean speed skipped too). Unknown names
fail at startup; the setting is in the cache fingerprint and the run
manifest. Speed-up not measured yet. Output files keep their names but
hold only these columns, so they cannot be used for feature exploration.

### 2026-11-06 [finding] — Stage 1 W 0.5 s ran; feature filter cut the build to ~2-6 min
User ran stage 1 twice with features_to_compute (6 features): 388 s, then
120 s (manifests 20261106_153857 / _170233), vs 6252 s for the full W 1 s
build. 112759 windows (W 1 s: 112519). Pooled over train+test, 112278
window_end_s values match the W 1 s build (same 0.1 s grid, labels 100%
equal), so events pair across builds. (Test files alone match only ~58%
because stage 1's random split differs; stage 2 re-pools, so no issue.)
excluded_trial_stems left as is (audit trials kept, same as W 1 s).

### 2026-11-06 [action] — Stages 2/3/eval pointed at W 0.5 s, new rule
build_holdout_feature_dataset.py reads *_W_0p5s_* and writes
..._ellipse_shape_new_W_0p5s_... (train) and ..._ellipse_shape_W_0p5s_...
(test); train_rows = "new". train_logistic_regression.py reads those,
writes logistic_regression_held_out_ellipse_shape_new_W_0p5s_.... 
evaluate_switch_delay.py compares 1s_base (reference, ~deployed) vs
1s_new vs 0.5s_new; writes switch_delay_*_W_1s_vs_0p5s_.... Baseline
rule not built for 0.5 s (window_is_pure depends on window length).

### 2026-11-06 [finding] — 0.5 s window cuts the delay, with more false flips
evaluate_switch_delay.py, ellipse held out (33 trials), threshold 0.5,
hold 0.3 s. Median delay vs hand label: enter Fine 1s_base 0.7 / 1s_new
0.6 / 0.5s_new 0.5 s; leave Fine 0.3 / 0.3 / 0.0 s. Paired 0.5s_new -
1s_base: enter -0.2 s (92% of 458 events faster, none slower), leave
-0.4 s (86% of 419 faster). Lag scan best lag 0.5 -> 0.2 s; AUC lag 0
0.88 -> 0.93, AUC at best lag 0.96 -> 0.94. Cost: unmatched switches
median 1.04 -> 1.55/min (mean 1.1 -> 2.5; 22 of 33 trials worse than
1s_new); worst s15 narrow cw/ccw 16/12 per min, s10 narrow ccw 7; missed
leave events 2 -> 8 of 443. Caveat: the controller has no debounce
(fine_probability_lpf_alpha = 1.0), so online flips shorter than 0.3 s
also act; the eval counts only held ones. Window chosen on the ellipse
hold-out must be confirmed on other hold-outs before paper use.

### 2026-11-06 [finding] — Window sweep 0.3/0.5/0.7 s: 0.5 s is the knee; a debounce would eat the gain
Run in the scratchpad (driver imports the project scripts, overrides
settings in memory; no project file changed; driver's 0.5 s model
reproduced the project 0.5 s predictions exactly, max |dP| = 0). Ellipse
held out, new rule, 4 features. Delay = onset of a switch held 0.3 s.
  window     enter  leave  paired vs 1s_base   extra switches/min
                                 (enter/leave)  held 0.3 s / raw
  1 s base   0.7    0.3    -                   0.9 / 1.7
  1 s new    0.6    0.3    -0.1 / 0.0          1.1 / 6.6
  0.7 s new  0.6    0.1    -0.1 / -0.2         1.9 / 10.1
  0.5 s new  0.5    0.0    -0.2 / -0.4         2.5 / 13.5
  0.3 s new  0.5    -0.1   -0.2 / -0.5         2.8 / 19.7
(extra = P switches/min - label changes/min, mean of 33 trials.) Enter
Fine stops improving below 0.5 s; 0.3 s only adds flips and missed
leave events (2 -> 13). The new rule itself makes raw P much jumpier
than the old rule (1.7 -> 6.6/min at 1 s). Interpretation: the
controller has no filter, so online it sees the raw flips; a causal
0.3 s hold would add 0.3 s to every switch (0.5 s new -> enter ~0.8 s,
worse than 1 s base's 0.7 s unfiltered). The fair comparison is
actuation delay with a causal filter vs flips; not yet measured. Not
tested: 0.5 s window with the old (pure-window) rule.
Files: scratchpad window_sweep/ (run_window.py, eval_sweep.py, out/).

### 2026-11-06 [finding] — Filter test: at today's jitter, the gain is mostly on leaving Fine
Premise fix: the controller does not threshold P(Fine); it blends the
damping bounds (P*fine + (1-P)*gross, update_damping_bounds), so jitter
is now measured as P travel (sum |dP| per min) minus label changes/min;
delay = P crossing 0.5 (bounds half-way). Scratchpad filter_test.py, 5
models x causal filters (EMA = controller's fine_probability_lpf_alpha
at 10 Hz; hold n updates and hysteresis would need new controller code,
binary output). Today = 1s_base, no filter: enter 0.7 / leave 0.3 s,
extra travel 4.3/min, missed leave 1 of ~440. Gains (paired, same
label change) vs today, at extra travel <= today:
  0.5 s old rule + EMA 0.3:   enter 0.0, leave -0.2, travel 2.7, missed leave 8
  0.5 s new rule + EMA 0.3:   enter 0.0, leave -0.1, travel 3.8, missed 12
  0.7 s new + hyst 0.4/0.6:   enter -0.1, leave -0.2, travel 2.5, missed 8
  0.5 s old + hyst 0.4/0.6:   enter -0.1, leave -0.4, travel 3.1, missed 11
  today + hyst 0.4/0.6:       enter 0.0, leave 0.0, travel 1.0, missed 3
Unfiltered 0.5 s: old rule is smoother than new (travel 12.9 vs 19.0) at
nearly the same delay, so the new rule does not pay off at 0.5 s.
Interpretation: window/filter tuning cannot fix the ~0.6-0.7 s enter-Fine
lag; that needs anticipation (label lead) or different features. Gains
are on measured events only (missed ones excluded). Offline, one
hold-out, 0.1 s resolution; travel of a 0/1 output may feel worse than
the same travel spread over small wobbles.
Files: scratchpad window_sweep/ (run_rule_0p5s_baseline.py,
filter_test.py, out/filter_test_{summary,events}.csv).

### 2026-11-06 [finding] — Gaze features change ~0.5 s before robot/force features
Scratchpad feature_timing.py on the full W 1 s build (all features),
hand labels, stable changes (label constant 1.5 s each side). Per-trial
z-score, subject-averaged curve, t50 = half-way from before to after
level (- = before the label). Screened on pear + fine_gross (558 enter /
531 leave), confirmed on ellipse (517 / 507). Check: today's P(Fine) on
ellipse t50 +0.62 enter / +0.28 leave, matching the measured delays.
Enter Fine: gaze features cluster at t50 -0.2..+0.1 s, robot features at
+0.5..+0.9 s (a mean over a 1 s window of a step at 0 gives +0.5 s).
Best early-and-separating: gaze_gaze_dispersion_rms and
gaze_gaze_net_displacement (enter t50 +0.02 screen / +0.12 ellipse,
leave ~0, AUC 0.80-0.81 screen / 0.88 ellipse), gaze_std_gaze_speed,
gaze_gaze_path_efficiency. Robot speed/force: AUC 0.82-0.83, enter t50
+0.55. Leave Fine: earliest gaze_high_speed_event_count (-0.58 screen,
-0.22 ellipse), gaze_final_gaze_ee_distance (-0.46 / -0.10), lower AUC
(0.65-0.68). Screen-to-ellipse t50s shrink toward 0 (expected selection
effect). Axis/location features look earliest but are shape-specific
(excluded). Today's model is dominated by robot_direction_concentration
(coef 4.47), the slowest enter feature (t50 +0.90). Force magnitude t50
+0.54 enter / +0.26 leave: several gaze features change before force
(offline, Chen-controller sessions; relevant to the paper's force aim).
Caveat: one labeler; "before the label" may partly be labeling habit.
Files: scratchpad window_sweep/feature_timing.py, out/feature_timing.{csv,png}.

### 2026-11-06 [finding] — Old feature selection could not see delay; proposed method
find_optimal_feature_count.py and compare_loso_feature_sets.py rank by
random-forest feature_importances_ and score accuracy on the old
pure-window files, so a late feature is never penalized. The log does not
say how today's 4 features were picked. Also from feature_timing.csv: the
gaze look-ahead features are not early for entering Fine
(joint_mean_lookahead_distance +0.64 s); the earliest cue is the trend
gaze_gaze_ee_distance_slope (-0.45 enter / -0.92 leave) but AUC 0.58.
gaze_*_gaze_ee_distance and joint_*_gaze_ee_distance give identical
timing/AUC (likely duplicates). Proposed to the user (not run):
score = mean |P(t) - label(t)| over all windows (= average damping-bound
error as a fraction of the Fine-Gross gap, since bounds blend with P);
pool = non-axis/location, de-duplicated; greedy forward selection with
logistic regression, leave-one-subject-out on pear + fine_gross; stop by
1-SE rule; confirm once on ellipse (delay, jitter, score vs today's 4).

### 2026-11-07 [finding] - Feature ablation of today's model (corrected)
A first counterfactual run picked features by list index, so "without
direction concentration" really removed gaze path efficiency; that run is
void (caught before reporting). Correct run, by name, 1 s, old rule,
ellipse held out, hold 0.3 s (delay enter/leave, missed exits, extra
switches/min): all 4: 0.7/0.3, 2, 0.86. Without path_eff 0.8/0.4, 3, 0.76.
Without p90_dist 0.7/0.3, 1, 0.73. Without dir_conc 0.7/0.3 (paired enter
-0.1), 23, 0.33. Without curv_std 0.7/0.3, 0, 1.24. Only path_eff 0.3/0.0,
31, 9.50. Only p90_dist 0.8/0.1, 87, 2.83. Only dir_conc 0.8/0.3, 0, 3.36.
Only curv_std 0.7/0.4, 13, 0.36. Conclusion: dir_conc dominates the weights
(4.47) and is slow alone, but does NOT explain the lag (removing it keeps
0.7 s and raises missed exits 2 -> 23); curv_std alone is as slow. The 2026-
11-06 claim "largely explains the 0.6-0.7 s lag" is withdrawn.

### 2026-11-07 [finding] - Why entering Fine is slower than leaving
Today's P(Fine) levels: 0.057 in Gross, 0.947 in Fine, so the 0.5 threshold
sits half-way and adds no asymmetry. (1) Mean-type features (symmetric
window response) put the behavior change relative to the labels at: hand
speed +0.06 s (enter) / -0.14 s (leave), gaze speed -0.42 / -0.62, force
+0.08 / -0.27 (ellipse): a ~0.2-0.35 s shift in all modalities (behavior
or labeling; cannot tell). (2) Max/p90 of hand speed and force are 0.2-0.35
s more lopsided than their means (rise fast, drop slowly); gaze speed and
gaze-hand distance mixed. (3) dir_conc +0.90/+0.10 (screen), +0.74/+0.19
(ellipse); a 90 deg/s turn simulation gives ~0.6/0.4 at W 1 s, so labels
may add more (open). Gaze-first, same statistic (mean speed), per subject:
entering 8/8 (median 0.64 s, pear+fine_gross) and 8/9 (0.47, ellipse);
leaving 9/9 (0.66) and 6/8 (0.45). Dispersion vs hand speed 9/9 in all four.

### 2026-11-07 [action] - Explainer page published
doc/html/enter_leave_timing.html -> https://claude.ai/artifact/3QTdqAWyQachLVAeDftUju
(enter vs leave, ablation selectors, window-statistic simulation, per-
subject gaze-first evidence, AUC explainer and lag scan). Data computed by
a one-off inline script (not saved) from the project CSVs. The session
scratchpad was removed by the system, so the 2026-11-06 sweep/filter/
feature-timing scratch files are gone; their numbers are in this log.
Feature definitions PDF: doc/classifier_feature_bank_mathematical_definitions.pdf.

### 2026-11-07 [action] - Greedy feature selection search launched (background)
User asked to run the proposed search. Inline script, no files written.
Data: full W 1 s bank (only window size with all features). Score: mean
|P(Fine) - label at window end| over ALL windows of the held-out subject
(lateness counts). Train: pure windows (old rule, as today's model),
balanced, capped 15k/class/fold, median-imputed, standardized; logistic
regression. CV: leave-one-subject-out on pear + fine_gross; ellipse
untouched until a single confirmation. Pool: no axis/location, no
logging-artifact features, <= 5% missing, de-duplicated at |r| > 0.95
(gaze_ kept over joint_). robot_DSJ / robot_mean_ee_speed_m_s kept (the
controller computes them online). Greedy to 12 features; reports the
paired-gain stop, the 1-SE rule and best-CV sets, then confirms each vs
today's 4 on the ellipse (MAE, AUC, delays, misses, jitter).

### 2026-11-07 [finding] - Feature search: more reliable, not earlier
Greedy search finished (14 min). Pool 253 -> 143 -> 96 after de-dup. CV
score (mean |P - label|, LOSO pear + fine_gross): today's 4 = 0.1929.
Path: k1 robot_path_efficiency 0.2241, k2 +robot_transitional_shannon_
entropy 0.2095, k3 +gaze_gaze_dispersion_rms 0.2028, k4 +robot_direction_
concentration 0.1951 (still worse than today's 4: greedy is myopic), k5
+gaze_gaze_path_efficiency 0.1911, k6 +robot_speed_lag1_autocorrelation
0.1881, k7 +robot_stationary_shannon_entropy_40x40 0.1853, k8 +robot_power_
law_r2 0.1838; k9 gain 0.0009 < SE 0.0011 -> paired stop at k=8 (1-SE rule
k=7; k=12 0.1795, still falling slowly). Ellipse confirmation (one look),
today's 4 vs k=8: score 0.2018 -> 0.1834, AUC 0.862 -> 0.899, extra
switches/min 0.95 -> 0.86, extra P travel/min 4.47 -> 6.61 (wobblier P),
delays unchanged (enter 0.7 / leave 0.3 s, paired 0.0), missed exits 2 ->
1. Robot features keep the big weights (path_efficiency -3.2, transitional
entropy -2.3); gaze features small (-0.7). Interpretation: an all-windows
score is dominated by steady-state accuracy, so it buys reliability, not
timing. Earliness needs the target to ask for it (label lead, or weighting
transition windows) or a shorter window.

### 2026-11-08 [finding] - Page AUCs are per-trial z; global-scale AUCs differ
The explainer page's AUC figure pools all 37,633 windows of the 33
ellipse trials (9 subjects; s10-s12 have 3 trials each) after z-scoring
each feature within its own trial. The online classifier cannot do that
(it would need the whole trial); it uses one global StandardScaler
(train_logistic_regression.py:122), so its single-feature AUC equals the
raw-value AUC. Ellipse, raw / per-trial z / within-trial median (range):
robot_direction_concentration 0.853 / 0.811 / 0.870 (0.66-0.94);
gaze_gaze_dispersion_rms 0.833 / 0.876 / 0.902 (0.71-0.95);
robot_mean_speed 0.732 / 0.846 / 0.861 (0.77-0.94);
gaze_mean_gaze_speed 0.699 / 0.762 / 0.800 (0.46-0.93);
gaze_p90_gaze_ee_distance 0.668 / 0.708 / 0.752 (0.40-0.90).
Only 3% of the Fine-Gross pairs in a pooled AUC are within one trial.
Gaze speed is weakest in s17 (all 4 trials 0.46-0.60) and s13 narrow
(0.52, 0.56). Correction: the chat claim "gaze speed 0.76 vs hand speed
0.85" compared per-trial-z values; on the global scale it is 0.70 vs
0.73. The AUC filter in the feature-timing screen (>= 0.65) used
per-trial z as well. Page not changed yet.

### 2026-11-08 [finding] - 2026-11-06/07 scratch scripts still exist
Correction to 2026-11-07 "Explainer page published": the scratch scripts
were not lost. run_window.py, eval_sweep.py, run_rule_0p5s_baseline.py,
filter_test.py, feature_timing.py and enter_leave_evidence.py (page data)
are in C:\Users\HAMIDJ~1\AppData\Local\Temp\claude\5b116b43d3fb3be0\
93966c09-c538-443b-807a-8a8168f41270\scratchpad\window_sweep\ (a temp
folder; it can be wiped).

### 2026-11-08 [action] - Lead-target feature search started (scratchpad)
User chose option 1 (search with a target that rewards earliness). Script:
C:\Users\HAMIDJ~1\AppData\Local\Temp\claude\5b116b43d3fb3be0\15fcab13-
b65d-4535-a791-ee49a89b83e5\scratchpad\lead_search\lead_target_search.py
(no project file changed). Train target = hand label at window end + lead
L, all windows except those whose target time is within 0.2 s of a change
(target_near_change shifted with the lead). Score unchanged = mean
|P(Fine) - label NOW| over all windows of the held-out subject (LOSO, pear
+ fine_gross), so anticipation must pay off against the current label
(assumption: the label now is ground truth, per 2026-11-05). Same pool
filters, de-dup and balancing as the 2026-11-07 search. Step 1, CV only:
leads 0-1.0 s x fixed sets (today's 4, previous k=8, gaze/robot/all pool).
Step 2: greedy per chosen lead, then one ellipse confirmation.

### 2026-11-08 [finding] - Lead sweep: leads > 0 do not pay; all-window training does, with many features
lead_target_search.py (scratchpad), mode sweep: CV LOSO on pear + fine_gross,
score mean |P - label now|. Reproduces 2026-11-07 (old rule today's 4
0.1929, prev k=8 0.1838). (1) Any lead > 0 raises MAE for every set,
monotonically: today's 4 0.243 (L 0) / 0.283 (0.3) / 0.308 (0.5) / 0.361
(1.0); all 96 features 0.187 / 0.215 / 0.244 / 0.324. Mostly far-from-change
error (all 96: 0.113 -> 0.168 at L 0.5) and flicker (extra switches 3.5 ->
7.0/min); entering moves only +0.3 -> +0.1 s. Fits 2026-11-06: no feature
changes well before the label (gaze t50 -0.2..+0.1 s). The 0.2 s target
margin moves with the lead, so the effective look-ahead is L - 0.2 s
(relabeled train rows: L 0.2 0.0%, 0.3 2.7%, 0.5 8.0%). (2) At lead 0,
all windows vs pure windows: all 96 features -> same MAE (0.1867 vs 0.1846,
d +0.002 SE 0.006), lower error near changes (0.288 vs 0.338), entering
+0.3 vs +0.9 s (paired -0.5 s), leaving unchanged, extra switches 1.6 ->
3.5/min. Today's 4: MAE +0.05, entering only -0.1 s. Corrections:
"lag is not mainly from labels" (2026-11-06) holds for today's 4 only; and
42% of pear + fine_gross windows are within 1 s of a change, carrying ~73%
of today's CV error, so "an all-windows score is dominated by steady-state
accuracy" (2026-11-07) was wrong. Greedy at leads 0 / 0.3 / 0.5 running.
Not paper-grade (CV, offline).

### 2026-11-08 [finding] - Both feature searches ignored the project's confound lists
find_optimal_feature_count.py, compare_loso_feature_sets.py and
check_overfitting_vs_feature_count.py all set exclude_positional_features =
exclude_force_features = True, with identical POSITIONAL/FORCE_FEATURE_NAMES
(reason: 2026-09-08). The 2026-11-07 search and today's first lead-0 greedy
did not apply them. 2026-11-07 k=8 contains gaze_gaze_dispersion_rms
(positional list). Today's lead-0 k=12 contains gaze_gaze_dispersion_rms,
robot_position_bcea_68, gaze_bcea_68 (positional) and
robot_std_force_magnitude, joint_correlation_gaze_ee_distance_force (force).
Today's 4 (deployed) is clean. Those sets and the "all 96 features" sweep
rows are not admissible. Rerun with the lists applied, also dropping
near-duplicates (|r| > 0.95) of banned features. The lead conclusion
(leads > 0 raise MAE) already holds for today's 4, which is clean.

### 2026-11-08 [finding] - Rule-compliant search: leads fail; best set is more accurate, not earlier
Rerun with the project's positional/force lists (79 features) plus 16
near-duplicates (|r| > 0.95) of banned ones (incl. robot mean/median/p90/
rms speed, path length, net displacement, which track the banned robot
position dispersion); pool 85. Sweep, CV pear + fine_gross, all 85: MAE
0.199 (lead 0) / 0.235 (0.3) / 0.265 (0.5) vs 0.185 old rule; entering
+0.4 / +0.2 / +0.1 vs +0.9 s; extra switches 3.8 / 5.8 / 7.6 vs 1.9/min.
Greedy, old rule: k=12 CV 0.1814; 1-SE k=7 0.1880 = robot_path_efficiency,
robot_transitional_shannon_entropy, gaze_gaze_net_displacement,
robot_direction_concentration, robot_power_law_r2,
robot_stationary_shannon_entropy_40x40, robot_speed_lag1_autocorrelation.
Ellipse, k=7 vs deployed: MAE 0.189 vs 0.202, AUC 0.895 vs 0.862, paired
delays 0.0 / 0.0, missed exits 3 vs 2, extra switches 0.82 vs 0.95, extra
P travel 7.4 vs 4.5/min. Greedy, lead 0 (all windows): k=12 CV 0.2072;
ellipse MAE 0.196, AUC 0.901, enter paired -0.2 s, leave 0.0, missed exits
8, switches 1.51, travel 12.7. Conclusion: with W 1 s features no
admissible set detects earlier without losing reliability; option 1 (lead
target) fails for every set. Supersedes the inadmissible numbers above
(lead 0: -0.3 s on ellipse; -0.5 s at equal MAE with all 96). Open (user):
are gaze_gaze_net_displacement (gaze movement, same family as the banned
dispersion), robot_*_shannon_entropy* (path occupancy binned within the
window's own box, location-free) and robot speed (near-duplicate of the
banned position dispersion) admissible? Outputs: scratchpad
lead_search/out/lead_sweep.csv, lead_greedy_L{old,0p0}.csv.

### 2026-11-08 [action] - Full feature-bank reference PDF
doc/classifier_feature_bank_full_reference.pdf (user asked; 35 pages, A4
landscape): all 249 bank features + robot_DSJ / robot_mean_ee_speed_m_s.
Per feature: CSV column, registering function and source lines (parsed
from classifier_feature_bank.py at ef0f749 via ast), definition as
implemented, parameters with stage-1 values, output unit, flags (deployed
model, POSITIONAL/FORCE lists, DAMPING-CONFOUNDED, bug, omega = 0, QC, name
mismatch, axis/location). Front matter: signals and frames, windows,
parameter table, derived signals, operators, 7 implementation notes.
Generator (scratchpad, not in the project): C:\Users\HAMIDJ~1\AppData\
Local\Temp\claude\5b116b43d3fb3be0\15fcab13-b65d-4535-a791-ee49a89b83e5\
scratchpad\feature_reference\make_feature_reference.py (HTML + matplotlib
math + Edge headless print; asserts names/order match the bank and that
quoted constants exist in the source). Supersedes the 2026-09-14 PDF.

### 2026-11-08 [finding] - Feature bank: joint "gaze velocity" is gaze position; other traps
classifier_feature_bank.py: 8 joint features (gaze_ee_speed_correlation,
mean_velocity_cosine_similarity, aligned_velocity_fraction,
gaze_to_ee_speed_ratio, correlation_gaze_speed_{absolute_curvature, force,
angular_speed, tracking_error}) pass synced gaze POSITION to
calculate_robot_motion(), which treats its inputs as velocity: their "gaze
speed" is ||g|| (distance from the frame origin) and "gaze velocity" is
the position vector (call sites L2369, 2587, 2610, 2715, 2827, 2884, 2915;
already noted in the 2026-09-14 PDF). None is in today's model or in any
2026-11-07/08 selected set, but they were search candidates. Also:
gaze_fraction_within_0p05/0p10/0p20 use 0.01/0.02/0.05 m; angular-speed
features are 0 / NaN (Chen logs lack TCP angular velocity; stage 1 fills
0); power / tracking-error / commanded-actual features are DAMPING-
CONFOUNDED in the bank but not on the selection scripts' FORCE list. In the
checked trial (s11 narrow ellipse cw) coppeliasim_x/y = x_m/y_m and
d(position)/dt matches tcp_v*_actual (r 0.97-0.99): same frame. Robot
position_dispersion_rms vs mean_speed r = 0.991 (W_1s). Not fixed (user).

### 2026-11-09 [action] - Joint-bank gaze-velocity bug fixed; 8 features recomputed (scratchpad)
User asked to fix only the changed features. classifier_feature_bank.py:
the 7 joint call sites now use calculate_planar_motion() (differentiates
gaze position, as the gaze bank does) instead of calculate_robot_motion()
(read position as velocity); one comment at joint_gaze_ee_velocity_cosine.
Synthetic check vs an independent numpy reference: 6 testable features
match to <= 1e-5. Recomputed only the 8 features with stage 1 at W 1 s via a
scratchpad driver (settings as the 2026-11-05 W_1s build; 7.7 min):
scratchpad joint_fix/out/features_all_{train,test}_W_1s_step_0p1s_lead_0s_
jointfix.csv. Check vs the full W_1s CSVs: 112,519/112,519 windows matched,
identical window_end_s and labels. Agreement with the gaze-bank twins (r
over windows) old -> new: speed correlation 0.06 -> 0.975, velocity cosine
0.03 -> 0.997, aligned fraction 0.04 -> 0.992; speed ratio Spearman 1.0
(median 2.23 both). Not yet written into the project CSVs (asked user).
matlab/joint_feature_extraction.m has the same bug (7 sites, e.g. line 717);
not changed, so the Python port now differs from it for these 8 features.
New issue: gaze_to_ee_speed_ratio (gaze and joint) is unbounded when the
hand is still (ratio > 100 in 60-79 windows, median hand speed 4e-5 m/s;
joint max 1.6e8); the 1e-12 guard is too small.

### 2026-11-09 [finding] - No travel-direction bias; d_1029's half split mixes direction, entry side and geometry
User asked (d_1029) whether direction biases the classifier. Scratchpad
direction_bias/direction_bias.py + inline checks. All 66 Gated trials are
clockwise, so top/bottom half = +x/-x travel = entry/exit side. (1) Direction
alone (training sessions, hand labels, pure windows, cw vs ccw in the same
half and label, shape-held-out deployed models): |dP(Fine)| <= 0.025, no
consistent sign. The 4 model features are direction-invariant by
construction; only gaze_p90_gaze_ee_distance shifts with direction (Gross
windows, fine_gross/pear, 0.2-0.3 logit), negligible for P. (2) fine_gross
online: top half of the fine area reads less Fine (median -0.15, 22/22;
s11 narrow 0.77 vs 0.98, carried by robot_direction_concentration +1.6
logit); 100% of fine-area entries are in the top half, and the gap vanishes
beyond 1.5 s after entry (-0.005, 10/22): it is the entering lag placed on
the entry side, not a direction bias. Ellipse: entries 50/50, no effect.
(3) Pear online: bottom half reads less Fine away from entries (+0.17 top -
bottom after 1.5 s, 19/22); not seen in training labels (geometric fine
area labeled Fine 72% in both halves): unresolved (closed loop or the
geometric reference). (4) Gross area: top slightly more Fine (+0.03, 45/66),
a location effect (also offline, ellipse Gross +0.037, 14/18). Side: logged
P(Fine) reproduced exactly from logged features + stored model in 42/66
Gated trials; the rest within ~0.05 (not investigated). A ccw Gated session
would separate direction from location.

### 2026-11-09 [action] - d_1029: animation of Gated damping vs x
User asked. New last figure in d_1029_plot_damping_vs_position_chen_vs_gated.m:
Gated bd_applied_Ns_m vs x_m, gray = all samples, blue = last
animation_trail_s (1.0 s), black dot = current sample, title = time and
P(Fine); new settings animation_step (25 samples = 50 ms per frame) and
animation_trail_s. Not run (MATLAB needs the user).

### 2026-11-09 [action] - d_1029 animation split into 1x2
User asked. Left: shape band (outer/inner edges + centerline, CoppeliaSim
frame with the manifest offset) with the Gated TCP trail and current
point; right: the damping-vs-x animation as before, both driven by the same
frame loop. read_shape_band_obj now also returns outer/inner (offset added).
coppeliasim_x/y_m = x_m/y_m exactly in the s11 fine_gross narrow Gated
trial, so both panels share x. Not run (MATLAB needs the user).

### 2026-11-09 [action] - MATLAB port of the feature bank, verified against Python
User asked; chose: port the current Python bank, all in one MATLAB file,
Claude may run MATLAB for the test. matlab/functions/classifier_feature_bank_fun.m
(one entry point: "config" | "gaze" | "robot" | "joint" | "extras"; struct
of features with the Python names/order; helpers as local functions;
numpy's gradient/percentile/lerp rules reproduced; includes the 2026-11-09
joint fix). Parity (scratchpad matlab_parity/: make_parity_reference.py,
parity_test.m, run with matlab -batch): 696 real 1 s windows from 6 labeled
trials (2 per shape) + 9 edge cases x 251 features. Real windows: all 251
features match, max |diff|/max(1,|py|) = 6.3e-11, no NaN-pattern mismatch,
no MATLAB errors. Edge cases: 8/9 match; the synthetic constant-position
window differs in 8 features because a constant signal's rounded mean
leaves 1e-17 noise that passes the exact-zero variance guards (Python
returns skewness/correlation = +1, MATLAB -1). Same fragility in the Python
bank; 0 of 112,519 W_1s windows have constant robot position. The old
matlab/*_feature_extraction.m scripts are unchanged (old frame, thresholds
and joint bug).

### 2026-11-09 [action] — Retrained the shape + s14 hold-outs (current stage 1, old rule)
User asked: hold out s14 plus each shape. Ran stage 2 + stage 3 via the
scratchpad driver holdout_s14/run_holdout_s14.py, which sets the User
Settings in memory (project scripts not edited). Input:
features_all_{train,test}_W_1s_step_0p1s_lead_0s.csv. train_rows =
"baseline" (pure windows), no label shift, the 4 deployed features. The
test set is the union of all s14 windows and the held-out shape for every
subject (~46-47k windows). Outputs, per shape in {pear, fine_gross,
ellipse}:
- processed_data/features_all_train_held_out_<shape>_shape_and_s14_baseline_W_1s_step_0p1s_lead_0s.csv
- processed_data/features_all_test_held_out_<shape>_shape_and_s14_W_1s_step_0p1s_lead_0s.csv
- models/logistic_regression_held_out_<shape>_shape_and_s14_baseline_W_1s_step_0p1s_lead_0s.joblib
- processed_data/logistic_regression_held_out_<shape>_shape_and_s14_baseline_W_1s_step_0p1s_lead_0s_{coefficients,predictions}.csv
Test accuracy (all windows): pear 0.833, fine_gross 0.809, ellipse 0.813.
On s14 windows of the held-out shape only (new subject and new shape):
acc 0.856 / 0.747 / 0.763, AUC 0.841 / 0.822 / 0.848; on their pure
windows only, acc 0.969 / 0.976 / 0.982, so errors sit near label
changes. Standardized logit(Gross) coefs [path_eff, p90, dir_conc,
curv_std] vs deployed *_and_s14_1win_ahead_W_1s: same signs; dir_conc
larger (2.99/5.48/4.67 vs 2.47/3.70/4.06), p90 smaller. Not identical to
the deployed models: those used the old 1 s-step W_1s build.

### 2026-11-09 [finding] — Ablation: shape + s14 hold-outs without direction concentration
Stage 3 rerun on the same stage-2 files (2026-11-09 action above) with
3 features (dir_conc removed); driver holdout_s14/run_holdout_s14_no_dir_conc.py
(in-memory settings, scripts not edited). Outputs:
models/ and processed_data/logistic_regression_held_out_<shape>_shape_and_s14_baseline_no_dir_conc_W_1s_step_0p1s_lead_0s{.joblib,_coefficients.csv,_predictions.csv};
switch-delay events/trials CSVs (4 vs 3 features) in the scratchpad only.
Facts (4 -> 3 features; pear / fine_gross / ellipse):
- test accuracy 0.833/0.809/0.813 -> 0.739/0.764/0.766; Fine recall
  0.56/0.76/0.73 -> 0.28/0.66/0.64.
- s14 windows of the held-out shape: acc 0.856/0.747/0.763 ->
  0.722/0.597/0.750, but AUC 0.841/0.822/0.848 -> 0.897/0.855/0.898;
  mean P(Fine) on Fine windows 0.55/0.70/0.70 -> 0.12/0.39/0.48.
  Other subjects on the held-out shape change less (acc -0.02 to -0.07).
- missed Fine entries 22/5/2 -> 156/43/36; leave-Fine "already switched"
  74/135/23 -> 209/171/76; paired delays unchanged for fine_gross and
  ellipse, pear +0.2 s entering; median per-trial AUC 0.89/0.88/0.88 ->
  0.89/0.89/0.89.
- std_curvature coef grows from -1.6/-1.6/-2.0 to -3.5/-3.9/-3.8.
Interpretation (not verified further): without dir_conc, P(Fine) still
ranks windows within a trial as well, but its level for the new subject
(s14) shifts toward Gross, so the 0.5 threshold misses Fine segments;
dir_conc seems to keep P at the right level across subjects. One held-out
subject, one split per shape, open loop.

### 2026-11-09 [finding] — New s14 no_dir_conc session (12 trials) checked
Files in data/raw_data/ (not test_subjects/), not in trial_manifest.csv;
names = old s14 names + "_no_dir_conc" (Chen: before .csv; Gated: before
"_on_"). All 12 exist, 60 s / 30,000 rows, have the columns d_1029 reads;
TCP paths lie 0.5-0.8 mm (median) from the old s14 paths, same travel
direction, so the old manifest offsets/shape_obj apply. Gated logs hold 3
features; logged P(Fine) reproduced to ~1e-16 by the matching-shape
no_dir_conc model in all 6 (other shapes' models 1e-3 to 1e-1), so the
right model ran in each trial. Calibration used cannot be checked from the
logs. Mean online P(Fine): ellipse 0.39/0.31, fine_gross 0.49/0.30, pear
0.13/0.11 (narrow/wide); pear's low P matches the offline prediction
(s14 + pear mean P|Fine 0.12 without dir_conc).

### 2026-11-09 [finding] — Top/bottom P(Fine) gap, s14 old vs new (no_dir_conc) session
User observed P(Fine) now nearly equal in the top (left->right) and bottom
(right->left) halves. Scratchpad direction_bias/direction_sensitivity_sessions.py:
per Gated trial, mean P top - bottom within the geometric fine/gross area,
rank AUC top vs bottom, and the gap >1.5 s after entering the area; online
P plus open-loop replays of the new 4f and 3f s14 models on both sessions
(new session's dir_conc recomputed from the log; std_curvature recomputed
to 2e-13 rel. err, so the windowing matches). Facts (old -> new online,
narrow/wide):
- fine_gross gross area: gap -0.08/-0.22 -> +0.05/-0.07 (settled
  -0.18/-0.30 -> +0.05/-0.03). Same-data replay 4f -> 3f reproduces it
  in both sessions, so this part is the model (dir_conc).
- fine_gross fine area: -0.23/-0.23 -> -0.22/-0.16, unchanged (entering
  lag on the entry side, 2026-11-09 direction-bias entry).
- pear fine area: +0.08/+0.37 -> +0.03/+0.13, but the fine-gross P
  contrast shrank too (0.23/0.46 -> 0.11/0.15; mean P 0.13/0.21 ->
  0.13/0.11, corrected 2026-11-10); rank AUC
  0.57/0.72 -> 0.60/0.65; same-data replay 4f -> 3f AUC 0.58/0.72 ->
  0.61/0.71: mostly a floor effect, not removed asymmetry.
- ellipse: small before and after.
Interpretation: dir_conc (R = |mean e^{i theta}|) is identical for opposite
travel directions, so the change is in location (half-specific geometry/
movement) effects, not direction sensitivity; all s14 trials are cw, so
direction and location are confounded. One subject, 6 trials.

### 2026-11-10 [finding] — Stage-1 gaze clock is ~0.35 s early vs the robot
build_modality_feature_datasets.py load_calibrated_streams() sets gaze time
= system_time_stamp minus the FIRST gaze sample's stamp, i.e. origin = first
gaze sample, while robot time_s starts at trial start. Facts: in all 102
live_labeled training tobii CSVs, tobii time_s (host clock, same origin as
robot time_s) minus that stage-1 gaze time = 0.345 s median at the first
sample (0.328-0.389), 0.350 s within-trial median, drift 0.035 s median.
The controller (ur5e_gaze_assisted_chen_vac_2d.py, gaze callback) stamps
gaze on the host clock from trial start, so training windows pair robot
samples with gaze ~0.35 s later than online windows do. MATLAB fixation
code (detect_fixations_coppelia_xy) uses tobii time_s, so it is unaffected.
Inference, not checked: gaze/joint training features carry ~0.35 s of
artificial gaze lead; offline switch delays may understate online lag; the
2026-11-07 gaze-first timings may include this offset if they used stage-1
times. Not fixed (stage 1 untouched); decision pending.

### 2026-11-10 [action] — d_1110_plot_label_and_feature_one_trial.m
New MATLAB script: one live_labeled training trial, hand label (top) and
one feature computed per window with classifier_feature_bank_fun (bottom),
stage-1 windows. Setting gaze_clock = "host" (tobii time_s, as the
controller) or "stage1" (as the training CSVs). Python replica of its
window logic with "stage1" matches the stage-1 CSV for narrow fine_gross
cw s10: 1155 windows, window ends within 2e-13 s, dir_conc within 1e-16.
The MATLAB file itself has not been run yet.

### 2026-11-10 [finding] — gaze_dispersion_rms: one hump per Gross gap, peaks before Fine starts
From the user's d_1110 plot (s10 wide fine_gross cw, host clock) and a
scratch check (disp_timing.py, session scratchpad dispersion_read/; host
clock, W 1 s, step 0.1 s, feature at window end). Median dispersion Fine /
Gross: 0.0069 / 0.0153 m (this trial), 0.0082 / 0.0178 m (102 training
trials). Peak in [-2, +1.5] s around each Fine onset: median -0.69 s (this
trial, 19 entries), -0.49 s (1527 entries; 1113 stable entries -0.59 s).
r(dispersion, mean hand speed per window) median 0.73 (0.22-0.90). Leave
timing not measured (short Gross gaps put the next entry's hump in range).
Eyeballed: first 8 s Gross stay low; short Fine segments (1-2 s) often
carry a spike. The feature is on the positional confound list
(2026-09-08), so deployed/rule-compliant models exclude it; open question
whether a translation-invariant spread belongs on that list.

### 2026-11-10 [action] — d_1110: TCP x / y vs feature figures
Added figures 3 and 4 to d_1110_plot_label_and_feature_one_trial.m: TCP x
(CoppeliaSim frame) vs time and TCP y vs time, each with the feature on a
right axis (window end), same title as figure 2. Not run.

### 2026-11-10 [action] — Time-sync explainer page published
doc/html/d_1110_time_sync.html -> https://claude.ai/artifact/67on4aLr85qhhKzdFMuHTM
(how d_1110 aligns robot and gaze by host time stamps; draggable window,
host vs stage1 gaze clock, W 1.0 / 0.5 s). Synthetic example signal (gaze
jump 4.0 s, label change 4.6 s); rates, W, step, trim and the 0.35 s
offset are the script's / measured values.

### 2026-11-10 [finding] — Anticipation search (host clock): gaze look-ahead for entering Fine, robot kinematics for leaving, nothing past ~1-1.5 s
User asked for a brute-force search for features with anticipatory info,
excluding position and force. Scratchpad anticipation/ (no project file
changed). (1) Full bank rebuilt with gaze on the host clock (stage-1 code,
gaze time = tobii time_s; 98 trials, W 1 s and 0.5 s; offset removed 0.33-
0.39 s; check: gaze features match stage-1 one window index later, r 0.9999).
(2) Excluded: project POSITIONAL/FORCE lists, 7 bank-marked DAMPING-
CONFOUNDED (power, command tracking), their |r| > 0.95 proxies (robot speed,
path length, net displacement), single-axis/heading features (encode location
on the closed path), logging artifacts; 114 admissible. (3) Two designs were
confounded and discarded: "change in tau" vs "no change > 2.5 s" (tracks time
since the last change; oracle AUC 0.88) and the same stratified by elapsed
time (tracks pace; speed AUC 0.90 at every horizon). (4) Used: within-segment
paired test, segments >= 4.5 s, feature 0-2 s before the change vs 2.5-3 s
before; score = share of segments moving in the direction learned on the
other two shapes, mean of 3 shapes; null for the best of 114 by sign-flip
permutation (95th pct ~0.63); drift control 4.5-5 -> 2.5-3 s. Segments:
enter 102/21/238 (ellipse/fine_gross/pear), leave 39/191/60.
Results, W 1 s (0-0.5 / 0.5-1 / 1-1.5 s): enter Fine:
joint_lookahead_distance_over_speed up 0.70/0.70/0.64 (9/9 subjects at
0.5-1 s; ellipse/pear 0.71-0.81, fine_gross ~0.52 with 21 gaps; drift 0.58),
joint_fraction_gaze_ahead 0.69/0.66/0.64, gaze_std_gaze_ee_distance
0.69/0.65/0.60. Robot speed does not drop before entering (paired ~0.5).
Leave Fine: robot_max_speed up 0.80/0.67/0.57 (9/9), std_curvature_dot down
0.76/0.67/0.56, mean_absolute_direction_change down 0.72/0.67/0.62. Nothing
passes the null at 1.5-2 s. Deployed features: none anticipates entering
(p90 gaze-EE distance only drifts); robot_std_curvature anticipates leaving
(0.76 at 0-0.5 s). Exhaustive pairs (78 de-duplicated, 3003 pairs, leave-
one-shape-out LR): best pair +0.02-0.06 over best single (within selection
noise); all 78 together overfit (0.50-0.63). W 0.5 s: same families, no gain
past 1 s. Caveats: offline, one labeler, Chen sessions, only long segments
(short fine_gross gaps cannot be tested at these horizons).

### 2026-11-10 [action] — Stage-1 gaze clock fixed; W 1 s rebuilt; s14 hold-outs retrained (_hostclock)
User approved. build_modality_feature_datasets.py: load_calibrated_streams()
now takes gaze time from tobii time_s (host clock from trial start, as
robot time_s and the controller) instead of system_time_stamp minus the
first sample; cache fingerprint gets a clock tag (old caches invalid); User
Settings now W 1 s with *_W_1s_step_0p1s_lead_0s_hostclock.csv outputs
(default 4 features + 2 positions; full bank not rebuilt in the project).
Rebuild: 112,523 windows, 98 trials, 3.9 min; equals the scratchpad host-
clock bank to <= 5e-13. Retrained via scratchpad holdout_s14/
run_holdout_s14_hostclock.py (stage 2/3 in-memory settings; baseline rule;
4 features and no_dir_conc), outputs per shape:
- processed_data/features_all_{train_held_out_<shape>_shape_and_s14_baseline,test_held_out_<shape>_shape_and_s14}_W_1s_step_0p1s_lead_0s_hostclock.csv
- models/logistic_regression_held_out_<shape>_shape_and_s14_baseline[_no_dir_conc]_W_1s_step_0p1s_lead_0s_hostclock.joblib
- processed_data/logistic_regression_..._hostclock_{coefficients,predictions}.csv
Result (old models scored on host-clock features = what they got online,
vs new models, same windows): paired switch delays 0.00 s for every
shape, both transitions, 4 and 3 features; accuracy within 0.012; s14
held-out-shape AUC within 0.006. Old models on the old shifted windows had
the same median delays (enter 1.0/0.8/0.7, pear/fine_gross/ellipse; 0.7
online for fine_gross). Coefficients: gaze path efficiency +0.13 to +0.33,
p90 gaze-EE distance -0.03 to -0.16 (4 features), robot terms slightly
larger. Conclusion: the shift did not change these models' behavior (gaze
terms are small next to dir_conc and curvature); recorded s14 sessions
stay valid. It matters for gaze timing analyses (see the anticipation
entry). Not changed: controller model paths; legacy MATLAB extractors
(gaze/joint_feature_extraction.m, detect_tobii_fixations_ivt.m).
Evaluation files: scratchpad holdout_s14/hostclock_eval/.

### 2026-11-10 [action] — Full feature bank rebuilt on the host clock (project)
User asked (parallel driver + manifest). Scratchpad stage1_parallel/
run_stage1_full_bank_parallel.py: the fixed stage-1 code with
features_to_compute = () in memory, per-trial loop on 18 workers, the
script's own split and output names; 32.5 min (estimate was 15-20).
Outputs: processed_data/features_{robot,gaze,joint,all}_{train,test}_W_1s_step_0p1s_lead_0s_hostclock.csv
(112,523 windows, 98 trials; all 265 columns; 52,136 train / 60,387 test)
and json/build_modality_feature_datasets_20261110_201905.json (has a
run_by field naming the driver). These replace the 4-feature files of the
same names written earlier today; all 253 feature columns equal the
scratchpad host-clock bank (max relative diff 0, same NaN pattern), so the
_hostclock hold-out CSVs and models built today stay consistent.

### 2026-11-10 [decision] — No re-recording with the _hostclock models; d_1110 set to look-ahead
Claude's recommendation; the user asked for it to be logged. Do not redo
robot sessions with the retrained models. The controller already stamped
gaze on the host clock online, and replaying the old and new models on the
same host-clock windows gave identical switch delays (0.00 s), accuracy
within 0.012 and AUC within 0.006 (see the stage-1 fix entry). Not checked
closed loop, where P(Fine) drives the damping and so shapes the features;
inferred to be small because P(Fine) barely changes. If more participants
are recorded for the same Chen vs Gated comparison, keep the model they
have been using (the controller is currently set to
logistic_regression_held_out_pear_shape_and_s14_baseline_no_dir_conc_W_1s_step_0p1s_lead_0s.joblib,
line 314), so all participants get the same controller; switch to
_hostclock only for a new batch.
d_1110_plot_label_and_feature_one_trial.m loads no model and was already
on the host clock, so no model change was needed. Edited: the gaze_clock
comment (stage 1 now uses host; the old option is renamed old_stage1), and
the feature set to joint lookahead_distance_over_speed. That is the top
enter-Fine anticipator: paired AUC 0.70 at 0-1 s before the change,
strongest on ellipse/pear, about 0.52 on fine_gross.

### 2026-11-11 [open] — Proactive damping from new features: recommended plan (not confirmed)
User asked whether to test new feature sets on the controller for
proactive (ahead-of-TCP) damping. Claude's view: expect a shorter lag, not
real look-ahead. Facts: on the host clock, anticipation reaches <= 1-1.5 s,
mainly for entering Fine on ellipse/pear (2026-11-10). For
joint_mean_lookahead_distance the drift control (0.67) equals the score
near the change (0.69/0.68), so its rise is slow drift. Lead targets
failed for every admissible set (2026-11-08, old clock). Verified today:
window_sweep/feature_timing.py read the old-clock
features_all_*_W_1s_step_0p1s_lead_0s.csv, so the 2026-11-06
gaze-before-robot margins include the ~0.35 s gaze offset (not
re-measured).
Inference: joint_lookahead_distance_over_speed divides by TCP speed. In
closed loop, higher damping slows the TCP, which raises the feature and
then P(Fine), and would also delay leaving Fine.
joint_fraction_gaze_ahead (0.69/0.66/0.64) uses only the direction of
motion. The leave-Fine cues (robot max speed, curvature) depend on the
damping too.
Plan:
1. Rerun feature_timing.py on the _hostclock bank.
2. Offline replay of the controller's features + fraction_gaze_ahead
   (switch delay, extra switches, leave-one-shape-out), with the go/no-go
   fixed beforehand.
3. Only then a robot pilot (lock-in check; when damping changes vs entry
   into the geometric fine area) and a counterbalanced study with a
   questionnaire for intuitiveness.

### 2026-11-11 [action] — Explainer page: offline replay vs closed loop
The user asked how features can be tested offline when the human and the
robot are coupled. Answer: split the loop. Offline replay tests the sensing
half (sensors -> features -> P(Fine)) on recordings where the candidate
did not act. The acting half (damping -> robot -> person) only exists live.
Three tests, cheapest first; each can only rule a candidate out:
1. Replay Chen sessions vs hand labels.
2. Replay Gated sessions vs the geometric fine area (the damping there
   followed P(Fine), so it shows part of the coupling).
3. Closed loop on the robot.
Evidence that replay predicted the robot's classifier output: lag 0.5 s
offline vs 0.6 s online (2026-11-02/06); s14 pear level 0.12 vs
0.13/0.11 (2026-11-09).
Page: doc/html/offline_replay_vs_closed_loop.html ->
https://claude.ai/artifact/Fghso3oc6StKHBDVTDAnMJ (schematic; the numbers
come from this log).

### 2026-11-12 [open] — Plan: deployed 3 features + joint lookahead_distance_over_speed
The user asked how to train a classifier on p90 gaze-TCP distance,
lookahead distance over speed, curvature variability and gaze path
efficiency, and measure how early it detects regime changes.
Assumption: "curvature variability" = robot_std_curvature. Then the set
is the deployed no_dir_conc model plus joint_lookahead_distance_over_speed,
so the test is one paired ablation.
Facts checked: all four columns are already in
features_all_*_hostclock.csv (265 columns), and the three held-out-shape
hostclock splits plus their no_dir_conc predictions already exist, so
stage 1 needs no rerun.
Plan (not run):
1. train_logistic_regression.py x3 (held-out ellipse / pear /
   fine_gross, hostclock), the 4 features, new *_plus_lookahead_* names.
2. evaluate_switch_delay.py per shape: no_dir_conc vs plus_lookahead.
   Read enter/leave delay (negative = ahead), extra switches, AUC.
3. Fix the pass rule before looking, on all 3 held-out shapes.
Caveats: the 1 s trailing window gives an inherent lag; past lead sweep
(2026-11-08, old clock) raised MAE and doubled extra switches; the
feature divides by TCP speed (closed-loop lock-in risk offline can't
show).

### 2026-11-12 [open] — Plan: subject split of s10-18, train, switch delay
User asked for an 80/20 subject split of "the test data (s10-18)", any
feature set, and how early the classifier detects regime changes.
Flagged: s10-18 are the hand-labeled Chen training sessions (the Gated
test sessions s11, s14-23 have no hand labels); 9 subjects -> 7/2, one
2-subject test is noisy (recommend rotating folds and pooling the test
predictions); choosing features on the test subjects spends the test;
build_holdout_feature_dataset.py still reads the old-clock files.
Facts checked: features_all_{train,test}_W_1s_step_0p1s_lead_0s_hostclock
.csv = 9 subjects, 98 trials, 112,523 windows (stage-1 train + test is
a partition of every labeled window); window label = hand label at
window end; build_holdout keeps every test row; evaluate_switch_delay
groups by trial, so any subject split works. NaN rate < 0.1% for
path_eff, p90 dist, std_curv, dir_conc, lookahead/speed, frac_ahead.
Pipeline (not run): build_holdout_feature_dataset.py (held_out_criteria
{"subject": [a, b]}) -> train_logistic_regression.py x2 (deployed 3
features vs candidate, same split) -> evaluate_switch_delay.py (paired).

### 2026-11-12 [decision] — How the subject folds are scored (recommended)
Pool, don't average: each fold predicts only its held-out subjects, so
after 5 folds every trial has one P(Fine) series from a model that never
saw that subject. Concatenate them into one predictions CSV per feature
set and run evaluate_switch_delay.py once (each event weighted equally;
paired comparison over all events). Use the per-subject breakdown
(subject column in the events CSV) only to show spread/consistency.
The folds score the recipe (feature set + training rule), not one
model; the deployable model is retrained on all subjects afterwards.
Same pooling as train_modality_classifiers_loso.py's docstring.

### 2026-11-12 [finding] — Correction: held-out-shape hostclock splits have 6 features only
The first 2026-11-12 [open] entry said the three held-out-shape hostclock
splits exist and could be trained on with the 4 features. Wrong:
features_all_{train,test}_held_out_<shape>_shape_and_s14_*_hostclock.csv
have 20 columns (path_eff, p90 dist, dir_conc, std_curv, 2 positions);
they predate the full-bank rebuild (19:30 vs 20:18 on 2026-11-10).
joint_lookahead_distance_over_speed is only in the full bank
features_all_{train,test}_W_1s_step_0p1s_lead_0s_hostclock.csv, so any
split must be re-cut from it with build_holdout_feature_dataset.py.

### 2026-11-12 [action] — 5-fold subject split + training started
User asked to run split + training: 80/20 by subject with folds and
pooling, hostclock, features p90 gaze-TCP distance, lookahead distance
over speed, std curvature, gaze path efficiency, on s10-18.
Scratchpad driver subject_folds/run_subject_folds.py (in-memory
settings; project scripts unchanged): folds {10,11} {12,13} {14,15}
{16,17} {18}; build_holdout_feature_dataset.py (train_rows baseline,
balanced, lead 0) then train_logistic_regression.py for
no_dir_conc (reference: path_eff, p90 dist, std_curv) and
no_dir_conc_plus_lookahead (+ joint_lookahead_distance_over_speed).
Feature check (all 112,523 windows): Spearman |rho| <= 0.62
(path_eff vs std_curv); lookahead/speed vs the others <= 0.29; skew
2.6-3.7 for p90 dist, std_curv, lookahead/speed (no transform).

### 2026-11-12 [finding] — 5-fold subject split: adding lookahead/speed does not help at lag 0
Run finished (112 s, exit 0). Every window tested once: 24,289 / 22,867 /
24,902 / 26,558 / 13,907 = 112,523; 98 trials pooled. Train per fold =
balanced window_is_pure draw (46,664-53,332 windows).
Pooled (5 models mixed): no_dir_conc acc 0.779, AUC 0.828 (Fine recall
0.66, Gross 0.88); plus_lookahead acc 0.776, AUC 0.822 (same recalls).
Per-subject AUC: plus_lookahead lower in 8 of 9 subjects, tied in s17
(e.g. s18 0.866 -> 0.850, s11 0.822 -> 0.809).
Standardized coefficients (+ = Gross), same sign in all 5 folds:
std_curv -3.9 to -4.4; path_eff +0.75 to +0.96; p90 dist +0.53 to +0.79
(+0.33 to +0.64 with lookahead); lookahead/speed +0.28 to +0.48.
Univariate, pooled windows: std_curv AUC(Fine) 0.832 (>= the 3-feature
model's 0.828); path_eff 0.250; p90 dist 0.348; lookahead/speed 0.577
(median Fine 0.125 vs Gross 0.052 s), i.e. its sign flips in the model.
Interpretation: at lag 0 the window ranking is carried by std_curv; the
gaze features add little there. Timing (switch delay) not run yet.
Outputs: data/processed_data/features_all_{train,test}_held_out_<fold>_*
_hostclock.csv (10, 1.6 GB with the rest), logistic_regression_held_out_
<fold>_baseline_<set>_*_hostclock{.joblib,_coefficients.csv,
_predictions.csv}, pooled logistic_regression_5fold_subject_baseline_
<set>_W_1s_step_0p1s_lead_0s_hostclock_predictions.csv.

### 2026-11-12 [finding] — Stage 3 on the 5-fold subject split: no early detection, look-ahead changes nothing
User asked for stage 3 (how early the new feature set detects the regime
change) with plots under data/images/figures/.
evaluate_switch_delay.py (threshold 0.5, hold 0.3 s, look back 1 s, look
ahead 2 s) on the two pooled prediction CSVs, 98 trials, each subject
predicted by a model that never saw it.
Enter Fine (973 stable label changes): median delay +0.80 s (IQR +0.60 to
+1.10) for both no_dir_conc and plus_lookahead; 4% of measured switches
come before the label; missed 94 / 96; mean P(Fine) crosses 0.5 at
+0.75 / +0.78 s and is 0.14 at the label change.
Leave Fine (941): median +0.30 s (IQR -0.10 to +0.60) for both; 27% / 26%
before the label; "already switched" 262 / 272 (model not in Fine during
the 1 s before; mostly short Fine segments it never entered); mean P
crosses 0.5 at +0.15 / +0.17 s and starts falling about 0.7 s before.
Paired plus_lookahead - no_dir_conc: 0.00 s (IQR 0.00 to 0.00), n = 827
enter, 630 leave. Per trial medians: best lag 0.5 vs 0.6 s, AUC at lag 0
0.87 vs 0.86, at best lag 0.94 both, unmatched switches 1.55/min both.
Per subject, entering Fine: plus_lookahead earlier only for s14 (1.05 ->
1.00 s), later for s10, s12, s16, s18 (by 0.05-0.10 s).
Interpretation: detection is reactive on entry (consistent with the
0.7-0.8 s lag found before); adding lookahead/speed does not make it
earlier. "Early" is relative to the single labeler's hand labels.
Outputs: processed_data/switch_delay_{events,trials}_5fold_subject_
baseline_no_dir_conc_vs_plus_lookahead_W_1s_step_0p1s_lead_0s_hostclock
.csv; data/images/figures/plot_subject_fold_switch_delay/subject_fold_
switch_delay_{event_aligned_p_fine,ecdf,by_subject}_no_dir_conc_vs_plus_
lookahead_W_1s_hostclock.png and ..._example_trial_..._wide_fine_gross_
shape_clockwise_s10.png (the d_1110 trial, fixed in advance).
Scratchpad scripts (not in the repo): subject_folds/run_subject_fold_
switch_delay.py, plot_subject_fold_switch_delay.py.

### 2026-11-12 [finding] — Early-detection feature exploration (scratchpad early_signals/, exploratory)
User asked which features keep accuracy and detect early; free to add
features outside the bank. All offline, s10-18, host clock; features were
chosen after looking at these subjects, so everything needs confirmation
on untouched data (s19-23 sessions) and on the robot.
(1) Unwindowed signals aligned on stable label changes (1014 enter / 962
leave, per-trial z, 9-subject mean). Enter Fine half-change time t50:
gaze speed -0.10 s, gaze spread (last 0.3 s) +0.03, gaze-TCP distance
+0.13, TCP speed +0.17, force +0.21, heading change rate +0.45,
force-velocity alignment +0.43, pupil +0.58. TCP speed peaks ~1.0 s before
the label then falls; gaze look-ahead builds from -1.5 s and peaks at
-0.3 s. Per subject, entering: gaze speed before force 8/9 (median lead
0.36 s), gaze spread 8/9 (0.19 s). Leaving: heading rate and alignment
before force 9/9; gaze after force (1-3 of 9). Pupil is logged (60 Hz,
99% valid), not in the bank; it is slow and added nothing.
(2) New causal features on a 0.02 s grid (scratch definitions, not the
bank): speed_ratio_log = log(mean speed last 0.3 s / mean speed of the
1.0 s before), force_ratio_log (same on force), heading_rate_0p3s,
gaze_dispersion_0p3s_log, gaze_speed_0p3s_log, gaze_tcp_distance_0p3s,
lookahead_0p5s, lookahead_trend, tcp_acceleration_0p5s, pupil_relative.
(3) 5-fold subject hold-out, project scoring (evaluate_trial). Reference
deployed 3, pure-window rule: acc 0.778, enter +0.8 s, leave +0.3 s,
missed entries 9.9%, extra switches 1.55/min, extra P travel 8.2/min.
Training on pure windows (deployed rule) gives no timing gain for any
set; the "new" rule (all windows, target at window end) is required.
compact7 = deployed 3 + speed_ratio_log + heading_rate_0p3s +
gaze_dispersion_0p3s_log + lookahead_0p5s, LR, new rule: acc 0.829,
enter +0.4 (paired mean -0.46 s; earlier for 9/9 subjects), leave -0.2,
missed 0.9%, extra switches 1.61, travel 21.1. With P low-pass alpha 0.4
(equal travel 7.4): enter +0.5 (-0.36 s), leave 0.0, acc 0.832.
Boosted trees (depth 3) on compact7: acc 0.849, enter +0.2; with a 0.3 s
lead target and alpha 0.4: acc 0.857, enter +0.1 (34% of entries before
the label), travel 9.6, extra switches 2.6. Leave-one-shape-out agrees
(acc 0.82-0.84, enter 0.0-0.5). force_ratio_log performs like
speed_ratio_log. Gaze adds little: robot-only 4 features acc 0.824,
enter +0.4; gaze-only 5 features acc 0.725, 8.5 extra switches/min.
No speed/force/dispersion (deployed 3 + heading_rate_0p3s + gaze speed,
gaze-TCP distance, look-ahead): acc 0.814, enter +0.6 (-0.28 s).
LR coefficients (compact7, + = Fine, 5 folds): std_curvature +1.6..1.9,
heading_rate +1.2..1.7, speed_ratio -1.0..-1.1, path_eff -0.6..-0.7,
p90 dist -0.3..-0.6, lookahead +0.3..0.4, gaze dispersion ~-0.1.
(4) Caveat, pear: short-window features add ~10-18 extra switches/min on
pear in both hold-out schemes (long Gross runs, median 10.6 s), none on
ellipse / fine_gross. (5) Caveats for the robot (inference): speed and
force trends are the families the project excluded (damping-coupled;
Chen law already maps force to damping), a speed trend feeds back
through damping; a force trend conflicts with the paper's aim of
predicting before force changes.
Figures: data/images/figures/plot_early_feature_candidates/ (3 PNGs; the
two P(Fine) figures were written but not visually checked).
Scripts and outputs: scratchpad early_signals/ (raw_signal_timing.py,
fast_feature_fold_test*.py, evalkit.py, diagnose_shapes.py,
pear_and_tradeoff.py, per_subject_leads.py, how_early.py,
plot_early_feature_candidates.py, out/).

### 2026-11-13 [finding] — Follow-up notes to the early-detection exploration
The three figures in data/images/figures/plot_early_feature_candidates/
were checked by eye (layout fine). Example trials (s10 wide, clockwise):
on fine_gross the 7-feature model crosses 0.5 inside most 1-2 s Fine
segments the deployed model misses; on pear it rises earlier on every
Fine segment but sits at 0.1-0.4 in the long Gross stretches with
occasional blips above 0.5. Its level 1 s before entering Fine is 0.18
vs 0.11 for the deployed model.
Corrections: (a) the 2026-11-10 note "robot speed does not drop before
entering" compared 0-2 s before with 2.5-3 s before; unwindowed, TCP
speed peaks ~1.0 s before the label and is 38% of the way down at the
label. (b) The 2026-11-12 stage-3 result (look-ahead adds nothing) used
the pure-window training rule, which cannot reward an early feature;
with the all-window rule lookahead_0p5s gets a small positive weight
(+0.3 toward Fine) and remains a minor contributor.

### 2026-11-13 [assumption] — User's stated reasons for the exclusion lists
User (2026-11-13): force features are out because force is directly
coupled with damping; position features are out so the classifier does
not learn the geometry and instead learns intention from hand movement.
Note: the 2026-09-08 entry gives one reason for both (they enter the
control law); the geometry reason for position was not logged before.
Robot speed was never ruled on: dropped 2026-11-08 only as a
near-duplicate (|r| > 0.95) of banned position dispersion, question left
open. Applied to speed_ratio_log (Claude's inference, not measured):
passes the geometry reason (location-free, relative, gain holds on a
held-out shape); fails the damping reason (admittance: speed ~ force /
damping, so a gate-driven damping change moves the feature).
heading_rate_0p3s = curvature x speed, so partly speed-coupled, in the
stabilizing direction (more damping -> lower rate -> toward Gross).

### 2026-11-13 [finding] — Without speed/force/heading-rate features the timing gain nearly vanishes
Scratchpad early_signals/rule_clean_check.py (out/rule_clean_check.csv),
same folds and scoring as how_early.py, all-window rule, LR unless noted.
Subject hold-out, unfiltered / EMA 0.4 (ref deployed3 pure: acc 0.778,
enter +0.8, leave +0.3, missed entries 9.9%, travel 8.2):
- deployed3 + gaze speed 0.3 s, gaze-TCP distance 0.3 s, look-ahead
  0.5 s (6): acc 0.777 / 0.766, enter +0.7 / +0.8 (paired -0.23 /
  -0.09 s), leave +0.3 / +0.4, missed 6.1 / 7.4%, travel 11.9 / 1.5.
- + gaze dispersion 0.3 s, dispersion contrast, look-ahead trend (9):
  0.781 / 0.767, enter +0.6 / +0.8. Trees on the 9: 0.790 / 0.779,
  +0.6 / +0.7; trees + 0.3 s lead: 0.780 / 0.781, +0.5 / +0.6 (14 / 11%
  of entries before the label), extra switches 3.1 / 2.1 per min.
- the 6 + heading_rate_0p3s: 0.814 / 0.809, enter +0.6 / +0.7, leave
  0.0 / +0.2, missed 1.7 / 2.5%, travel 21.1 / 5.8.
- compact7 (with speed_ratio_log): 0.829 / 0.832, enter +0.4 / +0.5,
  leave -0.2 / 0.0, missed 0.9 / 0.8%.
Shape hold-out agrees (6: 0.779, +0.6 / +0.8; compact7 0.817, +0.4).
Reading: fast gaze features alone buy ~0.1 s and no accuracy; heading
rate buys accuracy and fewer missed entries, not timing; the 0.3 s entry
gain of compact7 comes from the speed trend. No configuration is ahead
of the label in the median except trees + 0.3 s lead unfiltered (-0.1 s,
47% of entries early, 4.1 extra switches/min vs 1.55). Versus force
(t50 +0.21 s entering, -0.18 s leaving): deployed is after force both
ways; the best candidate is about level on entry, after it on exit
(rough: median detection time vs half-change of a mean curve).

### 2026-11-13 [finding] — Label inconsistency is real but does not block early detection
User's guess: one labeler's inconsistent timing keeps the features from
detecting earlier than the labels. Test: scratchpad early_signals/
label_consistency_check.py (out/label_vs_geometry_events.csv,
label_consistency_check.csv, label_jitter_check.csv); s10-18, 98 trials,
subject hold-out, all-window rule, project switch-delay scoring.
(A) Hand labels vs the geometric fine area (fine_mask_fun x rule), window
ends: agreement ellipse 0.91, fine_gross 0.80 (66% vs 50% Fine), pear
0.90 (27% vs 36%). Geometric crossing minus label change (+ = label
first): enter median -0.10 s, IQR -0.40..+0.10, SD 0.33, 42% within
0.2 s (849/973 matched); leave +0.30 s, IQR +0.10..+0.60, SD 0.50, 33%
within 0.2 s (762/941). Per shape enter/leave: ellipse -0.1/+0.2,
fine_gross -0.1/+0.1 (only 183/267 and 74/242 matched; the x rule is
crude there), pear -0.4/+0.6 (labeled Fine zone narrower than the
geometric one). The scatter is an upper bound on labeler jitter (it also
holds deliberate judgment and per-shape offsets).
(B) Same features trained AND scored on the geometric labels (no labeler
jitter), unfiltered, acc / enter / leave / entries before reference:
deployed3 0.80 / +0.8 / +0.2 / 3% (hand: 0.78 / +0.7 / +0.3 / 5%);
3 + fast gaze + heading rate 0.83 / +0.7 / 0.0 / 6% (hand 0.81 / +0.6 /
0.0 / 8%); compact7 0.83 / +0.6 / -0.1 / 7% (hand 0.83 / +0.4 / -0.2 /
14%). Enter-delay IQR width 0.5 s under both references. Models trained
on either target are interchangeable when scored on the other (deployed3
geometry-trained vs hand labels: 0.780, +0.7, +0.3).
(C) Extra N(0, SD) jitter on every label change in training only, scored
vs the original labels: SD 0.2 / 0.4 / 0.8 s -> accuracy unchanged
(compact7 0.829 / 0.829 / 0.828), enter +0.4 / +0.5 / +0.5 (from +0.4),
entries early 13.3 / 11.8 / 10.0% (from 13.8%); deployed3 +0.7 / +0.7 /
+0.8.
Reading: jitter-free labels are no earlier and added jitter costs
<= 0.1 s, so label timing noise is not the bottleneck; the lag comes
from the features and the behavior. Also: the hand labels are largely
geometric (tool shows only the TCP path; main.tex line 313), so manual
labeling did not by itself keep geometry out; position-free features and
the held-out-shape test do that (Claude's interpretation). By-product:
vs geometry the deployed3 timing on training sessions (+0.8 / +0.2)
matches the hand-label timing, which supports geometry as the proxy
reference for unlabeled Gated trials on ellipse and pear (fine_gross
less so).

### 2026-11-13 [finding] — Gaze ahead of the TCP: small lead, and the visible cue is positional
User: in replay the gaze is often ahead of the TCP, so why does no
feature predict earlier? Scratchpad early_signals/gaze_ahead_check.py
(out/gaze_ahead_windows.pkl, gaze_ahead_check.csv); s10-18, window ends,
subject hold-out, all-window rule, hand labels unless noted.
(1) Gaze ahead along the motion direction (moving, > 1 cm/s): 62% of
Fine and 56% of Gross windows; median look-ahead 0.29 / 0.22 cm (robot
frame), gaze-TCP distance 1.05 / 1.34 cm, TCP speed 3.0 / 5.1 cm/s, time
headway (look-ahead / speed) median 0.09 / 0.05 s, IQR -0.10..+0.31 /
-0.13..+0.26. Look-ahead is nearly the same in both regimes.
(2) Gaze inside the geometric fine area (fine_mask_fun rule on gaze x,
majority of last 0.3 s, which itself adds ~0.15 s): enters a median
0.10 s before the TCP does (IQR -0.30..+0.10, gaze first in 54%), leaves
0.20 s after it (gaze first 22%). Vs the hand label: enters 0.30 s
before (69%), leaves 0.50 s after. Agreement with the hand label 0.844,
with TCP-in-area 0.946.
(3) As a feature (gaze_in_fine_0p3s, POSITIONAL, not admissible under
the project rule; shown as an explanation only), unfiltered: alone acc
0.844, enter -0.3 s (58% of entries before the label), leave +0.5, extra
switches 0.52/min; deployed3 + it: 0.850, enter -0.1 (48%), leave +0.5,
0.52/min (EMA 0.4: 0.846, 0.0, 37%); 3 + fast gaze + heading rate + it:
0.856, 0.0 (39%), leave +0.4. Reference deployed3/all: 0.779, +0.7 (5%),
+0.3, 1.55/min.
Reading (Claude): the cue seen in replay is "the gaze has reached the
narrow part", which needs the geometry; position-free features cannot
express it, and gaze being ahead is equally common in Gross. The lead
itself is a few tenths of a second and one-sided (the gaze leaves late).
Open (user): whether a geometry-aware gaze feature is acceptable; with a
task map a reviewer may ask why damping is not scheduled from the map.

### 2026-11-13 [finding] — Label lead helps only as far as the features carry advance notice
User: does shifting labels on windows ahead help? Scratchpad
early_signals/lead_sweep.py (out/lead_sweep.csv): train on the hand label
0 / 0.2 / 0.3 / 0.5 / 0.8 / 1.0 s after the window end (rows whose target
is within 0.2 s of a change dropped), score vs the actual labels, s10-18,
subject hold-out. In the current bank the shift changes 5.3% of labels at
0.2 s and 26% at 1.0 s (pure-window rows 6.7% / 28.7%), so it is not the
old 1win_ahead no-op.
Logistic regression, unfiltered, lead 0 -> 0.3 -> 0.5 -> 1.0 s
(enter delay / extra switches per min / accuracy):
- today's 3: +0.7 / 1.6 / 0.779 -> +0.7 / 1.6 / 0.778 -> +0.8 / 1.6 /
  0.774 -> +0.8 / 2.9 / 0.739; entries before the label stay 5-6%.
- 3 + fast gaze + heading rate: +0.6 / 1.6 / 0.814 -> +0.6 / 2.9 / 0.809
  -> +0.5 / 3.6 / 0.804 -> +0.4 / 8.8 / 0.756.
- 7 with speed drop: +0.4 / 1.6 / 0.829 -> +0.2 / 4.7 / 0.824 -> +0.1 /
  7.8 / 0.814 -> -0.2 / 19.7 / 0.753. With EMA 0.4: +0.5 / 1.6 / 0.832
  -> +0.3 / 2.1 / 0.839 -> +0.2 / 4.1 / 0.836 -> -0.1 / 13.5 / 0.785.
  Boosted trees, EMA 0.4: +0.3 / 1.8 / 0.851 -> +0.1 / 2.6 / 0.857 ->
  -0.1 / 3.8 / 0.847 -> -0.2 / 9.3 / 0.792.
- 3 + gaze_in_fine_0p3s (positional, explanation only): -0.1 / 0.5 /
  0.850 -> -0.2 / 0.5 / 0.848 -> -0.3 / 0.5 / 0.845 -> -0.3 / 1.0 /
  0.838.
Reading: the shift adds no information; it moves the switch earlier only
where a feature carries advance notice (speed trend, gaze in fine area)
and otherwise costs accuracy and false switches. A lead is a dial on top
of a feature set, not a substitute for one.

### 2026-11-13 [action] — Explainer page published
doc/html/what_the_classifier_sees.html ->
https://claude.ai/artifact/RXeCEBN3HQo3fjGVxWw6rh (controller vs
classifier inputs, moving-marker sketch, fine_mask_fun map strips,
measured gaze headway and crossing times, gaze-in-fine-area test,
label-lead sweep with model / filter selectors, the three options).
Numbers from gaze_ahead_check.py, label_consistency_check.py and
lead_sweep.py. Rendered once locally (desktop light, phone dark) before
publishing.

### 2026-11-13 [decision] — User wants to try the speed-drop option on the robot
User (2026-11-13): "lets try this" (allow the speed drop), and does not
recall excluding speed. Checked: correct. POSITIONAL/FORCE lists hold no
speed feature; classifier_feature_bank.py marks only force and
command-tracking features DAMPING-CONFOUNDED; speed was dropped by Claude
in the 2026-11-08 search as a near-duplicate (r 0.99) of banned position
dispersion, and the question was left open. Physics still couples speed
to damping (admittance: speed ~ force / damping).

### 2026-11-13 [finding] — Robot-test prep: in-window speed drop works; feedback gain ~0.7
Scratchpad early_signals/robot_test_prep.py (out/robot_test_prep.csv,
robot_test_prep_windows.pkl). (A) speed_drop_in_window = ln(mean TCP
speed last 0.3 s + 1e-3) - ln(mean speed of the first 0.7 s of the 1 s
window + 1e-3): r 0.964 with the 1.3 s scratch version, so the bank's
1 s window and the controller buffer can stay as they are. Subject
hold-out, LR, all-window rule, unfiltered / EMA 0.4:
deployed3 + speed_drop_in_window + heading_rate_0p3s (5 features): acc
0.822 / 0.825, enter +0.5 / +0.6, leave -0.1 / 0.0, missed entries 0.7 /
1.0%, extra switches 1.58 / 1.55 per min. 7 in-window: 0.823 / 0.826,
+0.5 / +0.6. With a 0.3 s label lead, EMA 0.4: 5 features 0.832, +0.4,
-0.1, 2.3 switches/min. (Reference deployed3/pure: 0.778, +0.8, +0.3,
9.9%, 1.55; the 1.3 s version is ~0.1 s earlier than in-window.)
(B) All-subject 5-feature model, standardized weights (+ = Fine):
std_curvature +1.85, heading_rate +1.40, speed_drop -0.95 (SD 0.27,
-3.5 per unit), path_eff -0.64, p90 distance -0.24, intercept +0.66.
(C) Feedback estimate, Claude's inference, constant force and steady
state (speed = force / damping), controller's direct map with bounds
gross [10, 100] / fine [80, 200], force range 1-11 N, recorded forces
(median 5.0 N, q10 3.0, q90 6.9): loop gain at P = 0.5 median 0.71 (q10
0.64, q90 0.82), never above 1; a full Gross -> Fine switch of the bounds
shifts the logit by +3.0 through the speed drop alone, for up to ~1 s
(the window). Not modelled: the person's force adaptation, the guided
part of the Chen law, virtual mass 5 kg, damping slew limit 300 N s/m/s.
Plan given to the user: add the 2 in-window features to the bank
(controller resolves features by name, no controller code change),
retrain with all windows, pilot with EMA 0.4 in three arms (Chen, today's
model, new model) plus two Gross-area probes, check P(Fine) pulse
length, false switches and delay vs the geometric fine area from the
existing log columns; fallback knobs: alpha, probability limits,
force-trend version. No project code changed yet.

### 2026-11-13 [action] — Speed drop and heading rate added to the feature bank (Python + MATLAB)
User asked to add the two features to the bank for both languages.
scripts/classifier_feature_bank.py, appended to the robot bank (96 ->
98, total 251; assert and docstrings updated; existing columns and order
unchanged):
- 097 speed_drop_last_0p3s = ln(mean TCP speed of the rest of the window
  + 0.001) - ln(mean speed of the last 0.3 s + 0.001); positive = slowing
  (sign flipped vs the scratch speed_drop_in_window; LR weight now +0.94).
- 098 mean_heading_rate_last_0p3s [rad/s] = mean |turn| between 0.02 s
  bin-mean velocities counted back from the last sample (16 bins, 15
  turns over the last 0.3 s), a turn counted if its later bin moves at
  >= 0.01 m/s, divided by 0.02 s.
matlab/functions/classifier_feature_bank_fun.m: same two fields appended
to robot_bank, two local functions (no new files).
Why bins: per-sample turn angles at 500 Hz are noise-dominated (median
4.3 vs 1.25 rad/s, r 0.73 with the validated version; |curvature| x
speed r 0.86) and cost accuracy (0.808 / 0.812 vs 0.825, EMA 0.4);
scratch early_signals/bank_feature_candidates.py.
Verification, scratch verify_bank_features.py (no project file written):
py_compile ok; banks 102 / 98 / 51; synthetic: straight line 0 / 0,
circle at 2 rad/s -> 2.013 rad/s (exact-grid bin edge), 6 -> 2 cm/s step
-> +1.0664 (exact), full stop -> +3.93 with heading NaN, empty -> NaN,
shuffled samples unchanged; stage-1 build_windows on all 98 trials
(112,523 windows) equals the validated candidates (max diff 0 / 1.5e-14,
same NaN pattern); NaN share 0 / 0.48% (hand < 1 cm/s for 0.3 s);
controller-style window [end - 1.0, end] looked up by name: max diff
2.4e-3 (speed drop, one extra sample) / 0, both in 0.24 ms (median);
subject hold-out, LR, all-window rule, deployed3 + 2: acc 0.823 / 0.825
(EMA 0.4), enter +0.5 / +0.6, leave -0.1 / 0.0, missed entries 0.9 /
1.0%, extra switches 1.83 / 1.55, same as validated. MATLAB not run (no
permission); checked by reading. Expected MATLAB values given to the
user: circle (t = (0:499)' * 0.002, v = 0.05 (cos 2t, sin 2t)) -> 0 and
2.013333; 6 -> 2 cm/s step -> 1.066351 and 0.
Notes: the controller resolves both by name (no controller change); a
NaN heading rate (pause) makes it skip the update ("nan_feature"), so
P(Fine) holds and falls to 0.5 after max_probability_age_s = 2 s; the
trainer drops NaN rows. Stage 1's features_to_compute must list both new
columns (its default lists 6 others). Old processed_data/feature_cache
folders exist and the cache key omits the bank's feature list (matters
only with use_trial_cache = True and features_to_compute = ()).
doc/classifier_feature_bank_full_reference.pdf is now out of date (249).

### 2026-11-13 [action] — Full bank rebuilt with the 2 new features; 5-feature model trained on s10-18
User confirmed: parallel full-bank stage 1, archive then overwrite; train
on s10-18 only (one model, no hold-out); test-session features for the
model only. Stage 1: scratchpad stage1_parallel/run_stage1_full_bank_
parallel.py (features_to_compute = () in memory, 18 workers, 20 CPUs),
17.7 min; processed_data/features_{robot,gaze,joint,all}_{train,test}_
W_1s_step_0p1s_lead_0s_hostclock.csv rewritten (all: 267 columns, was
265), manifest json/build_modality_feature_datasets_20261113_154844.json.
The previous 8 files are in processed_data/archive_20261113/ (moved, not
deleted). Check (scratchpad train_5feat/train_s10_s18.py): same rows and
order, 265 old columns exactly equal, new columns equal the verified
values (max diff 1.8e-15, same NaN pattern).
Training set (build_holdout_feature_dataset.py's rule copied, since it
refuses an empty hold-out): all s10-18, not near a change, balanced 46,155
per class -> processed_data/features_all_train_s10_s18_new_W_1s_step_0p1s_
lead_0s_hostclock.csv. train_logistic_regression.py run unchanged
(settings in memory), 5 features -> data/models/logistic_regression_s10_
s18_new_5feat_speed_heading_W_1s_step_0p1s_lead_0s_hostclock.joblib (+
_coefficients.csv, _predictions_test_subjects_{chen,gated}.csv in
processed_data; run twice, one per test arm, identical model). Weights
(+ = Fine): std_curvature +1.93, heading rate +1.38, speed drop +0.97,
path_eff -0.63, p90 distance -0.22. 511 of 92,310 train rows NaN-dropped.
Test-session features (scratchpad train_5feat/build_test_session_
features.py, stage-1 code in memory, label = fine_mask_fun x rule on the
robot CSV): processed_data/features_test_subjects_{chen,gated}_W_1s_step_
0p1s_lead_0s_hostclock.csv; s19-23 only (s11/s14-18 have two training-day
calibrations per bandwidth/shape and no test-day one, so the gaze mapping
for their test sessions is ambiguous); 28 Chen trials (s19 narrow ellipse
and narrow fine_gross missing) and 30 Gated trials.

### 2026-11-13 [finding] — s19-23 test sessions vs the geometric fine area: earlier entry, same accuracy, pear flicker
Scratchpad train_5feat/score_test_sessions.py (out/score_test_sessions.
csv). Reference: today's recipe (3 features, pure windows) fit on the same
s10-18 data in scratch. Unfiltered / EMA 0.4; Chen arm (28 trials, 97
entries): today's 3 acc 0.733 / 0.724, enter +0.9 / +1.0 s, missed
entries 14 / 16%, leave +0.1 / +0.3, extra switches 5.5 / 5.5 per min;
new 5: 0.727 / 0.729, enter +0.5 / +0.7, missed 2 / 2%, leave -0.1 /
+0.1, extra switches 10.9 / 8.2. Gated arm (30 trials): today's 3 0.732 /
0.726, +1.0 / +1.1, missed 10 / 14%, extra 5.4 / 4.8; new 5 0.724 /
0.727, +0.6 / +0.7, missed 1 / 1%, extra 9.2 / 9.4. AUC lag 0: 0.88 vs
0.84-0.86. Extra switches by shape (EMA 0.4, Chen / Gated): ellipse 2.2 ->
2.4 / 1.6 -> 3.4, fine_gross 7.5 -> 9.7 / 6.8 -> 9.4, pear 5.9 -> 13.5 /
5.5 -> 11.5; accuracy ellipse 0.715 -> 0.759, fine_gross 0.796 -> 0.776,
pear 0.669 -> 0.661. Reading: the entry gain (0.3-0.4 s) and the drop in
missed entries replicate on new subjects; the accuracy gain seen against
hand labels (0.78 -> 0.83) does not show against geometry, and the flicker
excess is mostly pear, as offline. Caveat: geometry inflates short-window
models' extra switches on the training subjects too (2026-11-13 label
consistency check: vs geometry 11.2 vs 3.6 per min where vs hand labels
1.6 vs 1.55), so this reference cannot settle flicker; a robot pilot or
hand labels on test sessions can.

### 2026-11-13 [action] — Three 5-feature models with s11 held out, for testing s11 on the robot
User asked: exclude s11 from training, one model per held-out shape.
Scratchpad train_5feat/train_held_out_s11.py runs build_holdout_feature_
dataset.py and train_logistic_regression.py unchanged (settings in
memory): input features_all_{train,test}_W_1s_step_0p1s_lead_0s_hostclock
.csv; held_out_criteria {"shape": [<shape>], "subject": [11]}, train_rows
"new", balanced, seed 42; 5 features. Outputs per shape:
processed_data/features_all_{train_..._new,test}_held_out_<shape>_shape_
and_s11_W_1s_step_0p1s_lead_0s_hostclock.csv, data/models/logistic_
regression_held_out_<shape>_shape_and_s11_new_5feat_speed_heading_W_1s_
step_0p1s_lead_0s_hostclock.joblib (+ _coefficients, _predictions).
Training: s10, s12-18 on the other two shapes (54,946 / 51,418 / 42,064
rows for ellipse / pear / fine_gross held out).
Scores vs hand labels, EMA 0.4 (out/train_held_out_s11_scores.csv), new 5
vs today's 3 (pure rule, same hold-out), held-out shape without s11:
ellipse acc 0.82 vs 0.75, enter +0.6 vs +0.8 s, leave +0.3 vs +0.5,
extra switches 0.8 vs 0.8/min; fine_gross 0.84 vs 0.76, +0.4 vs +0.9,
-0.1 vs +0.4, 0.5 vs 1.0; pear 0.78 vs 0.78, +0.7 vs +1.4 (today's misses
55% of pear entries vs 0.5%), -0.2 vs -0.4, 15.0 vs 2.2/min. s11's own
trials of each held-out shape: ellipse 0.84 vs 0.76, +0.7 vs +0.9, 0.5 vs
0.5/min; fine_gross 0.81 vs 0.72, +0.3 vs +1.0, 1.3 vs 0.8; pear 0.82 vs
0.74, +0.7 vs +1.6 (today's misses 86% of entries), 8.8 vs 2.6/min.
Reading: better on every count for ellipse and fine_gross; on an unseen
pear it detects entries today's model mostly misses but flickers ~4x
more, so the pear session is the one to watch (probability limits or a
lower alpha are the knobs).

### 2026-11-13 [finding] — s11 on the robot with the 5-feature models: earlier switching, more flicker, no controller gain
User recorded s11 on 2026-11-13 17:06-17:22: 6 Gated trials (data/raw_data/
ur5e_gaze_assisted_chen_vac_2d_held_out_<shape>_and_s11_5feat_on_<bw>_
<shape>_shape.csv) and 6 Chen trials (ur5e_chen_vac_2d_<bw>_<shape>_shape_
s11_5feat.csv), calibrations ..._counter_clockwise_s11_5feat.json, 60 s
each. Scratchpad s11_5feat_eval/ (build_s11_session_features.py,
evaluate_s11_session.py; out/s11_controller_metrics.csv, s11_classifier_
scores.csv, s11_events.csv). Comparison: s11's earlier session in
raw_data/test_subjects (Chen vs Gated with the old 4-feature model).
Reference = geometric fine area (no hand labels). One participant, 6
conditions per arm, sessions on different days: descriptive only.
Checks: logged P(Fine) equals the right held-out model applied to the
logged features in all 6 trials (1e-16, last row of each update), so the
right model ran and P was UNFILTERED (fine_probability_lpf_alpha = 1.0,
not the recommended 0.4). Python port of mean_force_fun / sparc_fun
reproduces the paper's Table (4.77 +/- 1.14 vs 4.13 +/- 1.01 N; -2.80 +/-
0.17 vs -3.02 +/- 0.21).
Classifier online, old -> new: accuracy 0.78 -> 0.81; enter +0.90 ->
+0.65 s (IQR 0.8-1.2 -> 0.3-0.8; entries before the boundary 0 -> 10%);
leave +0.30 -> -0.20 s (before the boundary 12 -> 65%); no missed events;
extra switches median 3.6 -> 12.1/min (ellipse 2.5 -> 1.0, pear 2.5 ->
14.6, fine_gross 20.7 -> 18.8, where the x rule is crude); P > 0.5
pulses wholly in the gross area 27 -> 50 (9 -> 16 per gross-min), median
0.7 -> 0.4 s, max 1.1 -> 1.6 s, one longer than 1.5 s: no locking.
Replays on today's recordings (same hold-out; 3-feature pure-rule recipe
vs new model): Chen trials enter +0.80 vs +0.80 (the recipe misses 41% of
entries, the new model none), leave +0.20 vs -0.20, extra 1.1 vs 7.6;
Gated trials enter +0.90 vs +0.50 (misses 36% vs 0), extra 0.5 vs 11.3.
Post-hoc EMA on today's logged P: alpha 0.4 -> enter +0.80, leave -0.10,
extra 10.1 (pear 12.1); alpha 0.25 -> +0.90, 0.0, 8.0 (pear 8.1): a
filter removes the entry gain before it removes the pear flicker.
Damping (mean over steady crossings, N s/m; Chen / old Gated / new
Gated): at entry 92 / 67 / 72; +0.25 s 108 / 72 / 87; +0.5 s 120 / 80 /
105; +0.75 s 122 / 103 / 117; +1.0 s 124 / 130 / 131. At exit 88 / 111 /
89; +0.25 s 90 / 92 / 70; +0.5 s 85 / 78 / 61. Half-change of P: enter
+0.81 -> +0.51, leave +0.36 -> +0.01; of damping: +0.76 -> +0.42, +0.13
-> -0.18 (Chen +0.13 / -0.3). Both Gated versions still enter the fine
area with LESS damping than Chen for ~0.9 s; the new one halves the gap.
Controller, Gated - Chen over the 6 conditions (old | new session): mean
force -0.59 N (5/6) | -0.41 N (4/6); SPARC -0.24 | -0.29 (6/6 less smooth
both); SPARC in the fine area -0.11 | +0.02; mean speed +1.3 | +2.0 mm/s;
traveled path +0.08 | +0.13 m; damping fine +6.8 | +4.2, gross -18.2 |
-17.8. Force gain is in the gross area (-0.89 | -0.76 N), none in the
fine area. Pace (centerline progress) and accuracy (violations per m)
not computed: they need the MATLAB shape-geometry functions.
Reading: the new model is a faster classifier for s11 (about 0.25 s in,
0.5 s out, as predicted offline) but flickers on pear as predicted, and
the controller outcomes show no improvement over the old Gated model.
Figures: data/images/figures/plot_s11_5feat_session/s11_5feat_session_
event_aligned_p_fine_damping_speed_force_chen_vs_gated_old_vs_new.png and
..._example_trials_p_fine_old_vs_new_gated_wide_fine_gross_and_narrow_
pear.png (both checked by eye).

### 2026-11-14 [finding] — Where the Gated controller's SPARC loss comes from (11 participants)
User asked how smoothness can be improved. Scratchpad s11_5feat_eval/
smoothness_diagnostic.py (out/smoothness_diagnostic.csv) plus an inline
check; paper data (trial_manifest.csv, 64 paired conditions), Python port
of sparc_fun (reproduces the paper's table). Mean of participant means,
Chen -> Gated: whole-trial SPARC -2.80 -> -3.02 (10/11 lower); SPARC per
fine-area pass -3.25 -> -3.39 (-0.14, 11/11 lower); per gross-area pass
-2.32 -> -2.35 (-0.03, 7/11). Speed CV 0.385 -> 0.432 and gross/fine
speed contrast up for 11/11; damping travel (sum |dB| per s) 243 -> 195
N s/m/s, LOWER with the gate for 11/11 (damping SD 21 -> 34: larger slow
swings, less fast movement); RMS acceleration 53 -> 56 mm/s2. Fine passes
>= 2.5 s: first 1.5 s alone +0.06 (3/11 lower), middle (after 1 s, before
the last 0.5 s) -0.06 (8/11), whole pass -0.14; speed in the 1 s before
entering 50 -> 57 mm/s (9/11 higher), 1-2 s after entering 28.8 -> 26.7
(9/11 lower), so the speed step at entry is bigger for 10/11. Across
pairs the SPARC change correlates weakly with the changes (speed CV
-0.35, damping SD -0.20, entry step vs fine-pass SPARC -0.31; R2 0.14).
Reading (Claude): the loss is in the fine area and mostly reflects a
bigger speed swing across each pass (faster in, slower once inside), the
flip side of the low gross damping that gives the effort gain; a small
part (-0.06) is in the settled fine motion; it is not caused by more
damping movement. No single cause is pinned down (weak correlations).
Levers proposed, all untested on the robot: raise the gross upper damping
bound so the force law can brake before the classifier switches; limit
the damping rise rate; filter / hysteresis on P for flicker; report a
per-pass or jerk-based smoothness next to whole-trial SPARC.

### 2026-11-15 [decision] — s14 gross-bound test: use the paper's 4-feature model (Claude's recommendation)
User plans to test raising the gross upper damping bound on s14 and asked
which model to use. Recommended: the 4-feature model s14 ran in the
paper session, so only the bound changes. Verified: s14's 2026-09-17
Gated trials reproduce logged P(Fine) to 1e-16 with
data/models/logistic_regression_held_out_<shape>_shape_and_s14_1win_
ahead_W_1s.joblib (4 features: gaze_gaze_path_efficiency, gaze_p90_gaze_
ee_distance, robot_direction_concentration, robot_std_curvature); the
bundles load and resolve in today's bank. No s14-held-out 5-feature model
exists. Suggested gross_damping_bounds_n_s_m = [10, 150] (from [10, 100]),
everything else as in the paper (alpha 1.0, fine [80, 200], slew 300);
reachable maximum stays 200, so the stability check is unchanged.
Estimate (controller law at fixed force, P(Fine) ~0.1, ignores force
adaptation): damping at the boundary at the typical entry force 5.7 N
66 -> 78 (125) -> 90 (150) N s/m, Chen ~92 observed; in the gross area at
6 N 64 -> 75 -> 86, Chen 105, so part of the effort gain is expected to
go. Design: one session, 3 arms x 6 conditions (Chen, Gated [10, 100],
Gated [10, 150]), same model in both Gated arms, order varied; s14's
earlier Gated sessions (09-17, 11-09) are on other days and s11's Chen
SPARC moved by 0.11 between days, so a same-day default arm is needed.

### 2026-11-15 [finding] — s14 with the gross upper bound at 150: smoother fine passes, less effort gain
User recorded s14 on 2026-11-15 21:31-21:51: 6 Gated trials (data/raw_data/
ur5e_gaze_assisted_chen_vac_2d_modified_held_out_<shape>_and_s14_on_<bw>_
<shape>_shape.csv) and 6 Chen trials (ur5e_chen_vac_2d_<bw>_<shape>_
shape_s14.csv); no same-day bound-100 Gated arm. Compared, each against its
own same-day Chen arm, with s14's 2026-09-17 session (same 4-feature model,
bound 100; paper) and 2026-11-09 session (3-feature model, bound 100).
Scratchpad s14_gross150_eval/ (paper_metrics.py, evaluate_s14_session.py;
out/s14_trial_metrics.csv, s14_condition_differences.csv, s14_classifier_
timing.csv). One participant, 6 conditions per arm, sessions on different
days: descriptive.
Metric port: paper_metrics.py reproduces the paper's per-trial table
(performance_features_all_trials.csv) for all 130 trials to 1e-13 (force,
progress, travelled path, SPARC, fine SPARC) and exactly for violations,
which the paper counts with d_1018_add_band_violations_to_features.m
(inpolygon on the band edges), not with d_0929's centerline method (87 of
130 trials differ).
Checks: bounds fitted from the logged bd_min/bd_max vs P: Nov 15 gross
[10, 150], fine [80, 200] in all 6; Sep 17 and Nov 9 [10, 100]. Logged
P(Fine) reproduced exactly by the matching 1win_ahead model in all 6 (same
model as Sep 17). Calibration not redone since 2026-11-09 (*_s14_new.json);
gaze - TCP median distance 13.4-14.4 mm vs 13.2-13.7 on Nov 9, mean offset
y -1.8/-0.9 -> +5.3/+4.2 mm. Registration fine (median distance to the
centerline 2.0-2.5 mm in all sessions). Naming: the wide pear Gated
trial's gaze was saved as tobii_gaze_assisted_chen_vac_2d_modified_held_
out_pear_and_s11_on_wide_pear_shape.csv (host clock 388465.3-388525.6 s
lies inside that robot file); not renamed (raw_data is read-only for Claude).
Results, mean over 6 conditions (Chen | Gated per session Sep 17 / Nov 9 /
Nov 15; Gated - Chen; conditions):
- force [N]: Chen 5.79 / 5.87 / 5.70, Gated 4.94 / 4.71 / 5.33; diff
  -0.85 / -1.16 / -0.37 (6/6 lower each); gap change vs Sep 17 +0.48 (6/6).
- SPARC per fine pass: Chen -3.25 / -3.20 / -3.22, Gated -3.51 / -3.42 /
  -3.27; diff -0.26 (6/6) / -0.23 (5/6) / -0.05 (3/6); change +0.21 (5/6).
- SPARC whole trial: Chen -3.11 / -3.14 / -3.28, Gated -3.24 / -3.17 /
  -3.07; diff -0.13 / -0.03 / +0.21; change +0.34 (4/6), half from Chen
  being rougher on Nov 15.
- SPARC per gross pass: diff +0.03 / +0.06 / +0.02 (unchanged).
- progress [m]: Chen 3.15 / 3.26 / 3.12, Gated 3.18 / 3.18 / 2.98; diff
  +0.03 / -0.08 / -0.14 (5/6 lower on Nov 15).
- violations per m: Chen 3.40 / 2.63 / 2.44, Gated 2.61 / 2.85 / 3.40;
  diff -0.79 / +0.22 / +0.97 (0/6 lower on Nov 15); counts Chen 60 / 48 /
  39 (falling across sessions), Gated 45 / 50 / 52, Nov 15 Gated excess in
  the fine area (37 vs 28) and on narrow ellipse (19 vs 9; that condition
  ranges 9-25 for one controller across sessions): inconclusive.
Mechanism (mean over steady entries): damping 1 s before entering Gated
66 / 68 / 84 vs Chen 95-98; at the boundary 68 / 73 / 91 vs ~105 (the
2026-11-15 estimate for bound 150 was ~90); approach speed Gated 81.9 /
78.5 / 73.4 vs Chen 67.8 / 72.8 / 73.8 mm/s; speed step into the fine
area x2.49 / 2.29 / 2.14 vs Chen x1.86 / 1.77 / 1.94; force before entering
Gated 5.15 / 5.03 / 5.82 vs Chen 6.4-6.5 N; damping in the fine area Gated
124 / 112 / 134 vs Chen 125 / 123 / 127; gross 77 / 74 / 92 vs ~97.
Classifier (online vs geometry): accuracy 0.77 / 0.72 / 0.77, enter +0.9 /
+1.05 / +1.1 s, extra switches 5.1 / 1.5 / 5.0 per min.
Reading: the raised bound did what it was meant to: Gated no longer
approaches the fine area faster than Chen, and the fine-pass smoothness
loss (the part of the paper's SPARC loss located 2026-11-14) mostly went
away, with Chen's fine-pass SPARC stable across days. Cost: the effort
reduction shrank from 0.85 to 0.37 N and pace dropped slightly; accuracy
was worse for Gated tonight but not separable from day-to-day noise.
Figures: data/images/figures/plot_s14_gross150_session/s14_gross150_
session_gated_minus_chen_per_condition_force_pace_violations_sparc_3_
sessions.png and ..._event_aligned_p_fine_damping_speed_force_3_sessions
.png (both checked by eye).

### 2026-11-16 [finding] — s14 Nov 15 controller performance incl. DSJ (whole, fine, gross)
User asked for figures for Nov 15 only: mean force, DSJ (fine, gross,
whole), violations per m, centerline progress. DSJ ported into scratchpad
s14_gross150_eval/paper_metrics.py (jerk_series_fun.m, window_to_odd_
sample_count.m, compute_dsj.m, dsj_fine_fun.m); matches the paper's
per-trial dsj and dsj_fine for all 130 trials to relative 1e-10. DSJ per
gross-area pass = dsj_fine_fun's rule on the complement mask (Claude's
addition, not in the paper code). Script plot_s14_nov15_performance.py ->
out/s14_nov15_controller_metrics.csv and data/images/figures/plot_s14_
gross150_session/s14_nov15_controller_performance_chen_vs_gated_force_
dsj_violations_progress.png (checked by eye). Nov 15, Chen vs Gated (bound
150), 6 conditions: force 5.70 vs 5.33 N (Gated lower in 6); progress 3.12
vs 2.98 m (lower in 5); violations per m 2.44 vs 3.40 (higher in 4, equal
in 2, both 0); DSJ whole x0.96 (geometric mean of Gated/Chen; lower in
3/6), fine-area passes x1.01 (lower in 2/6), gross-area passes x1.30
(lower in 1/6). DSJ does not confirm the whole-trial SPARC advantage
(+0.21): by DSJ smoothness is about equal overall and in the fine area,
worse in gross passes; both measures agree the fine-area smoothness loss
is gone.

### 2026-11-16 [action] — Same performance figure for s14's Sep 17 session
User asked for the Nov 15 figure for previous damping ranges with the same
features: only 2026-09-17 qualifies (same 4-feature model, gross [10, 100];
Nov 9 ran the 3-feature model). Scratchpad s14_gross150_eval/plot_s14_
session_performance.py draws both sessions with shared y-axes:
data/images/figures/plot_s14_gross150_session/s14_sep17_controller_
performance_chen_vs_gated_force_dsj_violations_progress.png and the Nov
15 file (redrawn). Sep 17, Gated vs Chen: force -0.85 N (6/6 lower),
progress +0.03 m, violations per m -0.79 (4/6 lower), DSJ whole x0.97,
fine passes x1.12, gross passes x0.83 (Nov 15: x0.96, x1.01, x1.30).

### 2026-11-16 [action] — SPARC versions of the s14 Sep 17 / Nov 15 performance figures
plot_s14_session_performance.py now draws each session twice (DSJ and
SPARC panels, shared y-axes): data/images/figures/plot_s14_gross150_
session/s14_{sep17,nov15}_controller_performance_chen_vs_gated_force_
sparc_violations_progress.png. SPARC, Gated - Chen (Sep 17 | Nov 15):
whole -0.13 | +0.21, fine passes -0.26 | -0.05, gross passes +0.03 | +0.02.

### 2026-11-16 [finding] — SPARC cutoff settings do not change the conclusions
Scratchpad s14_gross150_eval/sparc_cutoff_sensitivity.py (out/sparc_
cutoff_sensitivity.csv). Paper/d_0929 settings: max cutoff 10 Hz,
amplitude threshold 0.05, padlevel 4 (authors' reference defaults).
Grid fc 5/10/20 Hz x threshold 0.02/0.05/0.10: fc has no effect on
whole-trial SPARC (the adaptive cutoff ends below 5 Hz); the threshold
does. Gated - Chen, whole trial (threshold 0.02 / 0.05 / 0.10, fc 10):
paper 11 participants -0.33 / -0.22 / -0.30 (10/11 lower in all); s14 Sep
17 -0.33 / -0.13 / -0.23; s14 Nov 15 +0.12 / +0.21 / +0.11. Fine passes:
paper -0.19 / -0.14 / -0.09 (11/11 lower); Sep 17 -0.34 / -0.26 / -0.13;
Nov 15 -0.07 / -0.05 / +0.06. Signs and conclusions hold; sizes move.

### 2026-11-16 [finding] — Feature-set changes on the robot, compared with the paper sessions
User asked for comparison figures for the feature ablation of the last
days. Taken as the robot sessions with a changed feature set, each vs the
participant's paper session (4 features, 2026-09-17), Gated - Chen per
condition, gross [10, 100] in all (checked from the logs; logged P
reproduced by the matching model, 1e-15): s14 Nov 9 (3 features, no
direction concentration), s11 Nov 13 (5 features, + speed drop, heading
rate). Scratchpad feature_ablation_eval/feature_ablation_figures.py
(out/feature_ablation_trial_metrics.csv, feature_ablation_classifier_
timing.csv); figures data/images/figures/plot_feature_ablation_sessions/
feature_ablation_sessions_gated_minus_chen_per_condition_force_pace_
violations_sparc_s14_s11.png and ..._classifier_timing_vs_geometric_
fine_area_s14_s11.png. Gated - Chen (4 -> changed): s14 force -0.85 ->
-1.16 N, progress +0.03 -> -0.08 m, violations/m -0.79 -> +0.22, SPARC
-0.13 -> -0.03, fine -0.26 -> -0.23, gross +0.03 -> +0.06; s11 force
-0.59 -> -0.41, progress +0.09 -> +0.10, violations/m +0.06 -> +0.65,
SPARC -0.24 -> -0.29, fine -0.11 -> +0.02, gross +0.02 -> +0.00. Online
P vs geometry: s14 enter +0.90 -> +1.05 s, leave +0.2 -> +0.1, false
switches 5.1 -> 1.5/min, P > 0.5 in the fine area 63 -> 42% (missed
entries 12 -> 42%); s11 enter +0.90 -> +0.65, leave +0.3 -> -0.2, false
switches 3.6 -> 12.1, P > 0.5 in fine 71 -> 74%. Reading: dropping
direction concentration made the gate quieter but blind to much of the
fine area (lower damping overall, larger force reduction); adding speed
drop / heading rate made it earlier but jumpier; neither changed the
whole-trial smoothness loss.

### 2026-11-16 [finding] — Label shift (X_i, y_{i+k}), k = 0..10, for the three robot feature sets
User asked to see how training on the label k windows ahead affects the
classifier (earlier runs: 2026-11-08, 2026-11-13; those skipped k = 1 and
the 4- / 5-feature sets). Scratchpad label_lead_eval/label_shift_sweep.py
(out/label_shift_sweep.csv; figure data/images/figures/
plot_label_shift_sweep/label_shift_sweep_logistic_regression_s10_s18_
subject_folds_unfiltered.png). Logistic regression, s10-18, 5 subject
folds, rows within 0.2 s of a shifted change dropped, unfiltered, scored
vs the current label. Shift changes 2.7% of training labels at k = 1,
8% at k = 3, 26% at k = 10.
k = 0 -> 3 -> 10 (accuracy / enter delay / leave delay / false switches):
- 4 (paper, new-rule training, not the deployed model): 0.827 / +0.8 /
  +0.3 / 1.0 -> 0.822 / +0.8 / +0.2 / 1.0 -> 0.767 / +0.8 / +0.2 / 2.1.
- 3: 0.779 / +0.7 / +0.3 / 1.6 -> 0.778 / +0.7 / +0.3 / 1.6 -> 0.739 /
  +0.8 / +0.2 / 2.9.
- 5: 0.823 / +0.5 / -0.1 / 1.8 -> 0.816 / +0.3 / -0.2 / 5.2 -> 0.764 /
  -0.1 / -0.5 / 18.9; entries before the label 11% -> 21% -> 45%.
Reading: same as 2026-11-13. The shift gives the 3- and 4-feature sets
no earlier switch, only lower accuracy; with the 5-feature set it trades
about 0.1 s of entry per 0.1 s shift for more false switches.

### 2026-11-16 [finding] — Correction: label shifts of 1 and 2 windows change no training label
The 0.2 s target margin (target_margin_s, stage 1) is read at the shifted
target, so the windows whose label a shift of k changes (the k windows
ending just before a change) have targets < 0.1k s after it; for k <= 2
all are dropped from training. Kept training rows with a new label:
k = 1: 0, k = 2: 0, k = 3: 2,978 (3.0%), k = 5: 8,888 (8.9%), k = 10:
22,823 (22.9%); 2,995 label changes in s10-18, so k - 2 rows per change
from k = 3 on, and the kept labels reach 0.1k - 0.2 s ahead (as 2026-11-08
noted for leads). The 2.7% / 5.3% / 26% quoted on 2026-11-13 and in
today's earlier entry count all rows, before the drop; the 2026-11-13 line
"so it is not the old 1win_ahead no-op" is wrong for k = 1 and 2 (they
only move which rows are dropped). label_shift_sweep.py now writes
labels_changed_all and labels_changed_used; sweep metrics unchanged.

### 2026-11-16 [action] — Interactive page on label shifts
doc/html/one_window_ahead.html -> https://claude.ai/artifact/Vr9mvppVjWRPJjkSPsXbPv
(user asked for an interactive explainer of y_{i+k} with 0.1 s steps vs one
full window). One shift dial drives: overlapping-window sketch (0.1 s table
vs 1 s step table), label strips around one real entry and exit (s14 wide
pear cw) with dropped / kept rows, share of changed rows per k, P(Fine) on
s14 wide pear cw 18.2-48.2 s per feature set and k (out-of-fold, fold
{14, 15}), and the s10-18 sweep curves. Data from
label_lead_eval/export_label_shift_page_data.py (injects JSON into the page).

### 2026-11-16 [finding] — k = 1, 2 change no label but still move the 5-feature results
label_shift_sweep.csv: with no kept training label changed at k = 1 and 2,
the 5-feature set's false switches go 1.8 -> 2.9 -> 3.6 /min and its
entering delay +0.5 -> +0.4 -> +0.3 s; the 3- and 4-feature sets stay within
0.004 accuracy and 0.002 false switches/min. Only the training rows differ:
the dropped band (read at the shifted target) slides 0.1k s earlier, so k
rows ending just after each change join training and k rows ending 0.2 to
0.2 + 0.1k s before it leave. Not isolated which part moves the 5-feature
model (rows added, rows removed, or the balanced subsample).
one_window_ahead.html said the margin "cancels" k = 1, 2; reworded to
"change no label" plus this effect (lede, s2 heading, s2 text).

### 2026-11-16 [finding] — Label shift out to 3 s (k = 0..30)
Same sweep, project scoring unchanged (look_back_s = 1 s; user chose this
over widening it). k = 0..10 identical to the 1 s run. Accuracy vs the
current label first falls below 0.5 at k = 18 (4 features), 19 (3), 21 (5)
and is 0.38-0.42 from k = 25, so the models then mostly predict the regime
opposite to the current one (49% of kept labels flipped at k = 30;
segments median 3.5 s). From k = 20, 52-79% of stable changes are
"already on the new side" 1 s before; the -0.5 to -0.7 s delays there come
from that, not from anticipation. 3/4 features: entering stays +0.7/0.8 s up
to k = 13; false switches 1.0-1.6 /min at k = 0, 4.1-4.2 at k = 12, 6.7-7.8
at k = 13.
5 features: entering reaches 0 s at k = 8 with 13.5 false switches/min,
peaking at 27 /min at k = 15. No k gives earlier switching without a large
cost in false switches. Figure: data/images/figures/plot_label_shift_sweep/
label_shift_sweep_logistic_regression_s10_s18_subject_folds_unfiltered_horizon_3s.png;
CSV: scratchpad label_lead_eval/out/label_shift_sweep_horizon_3s.csv.

### 2026-11-16 [finding] — Accuracy against the shifted label y_{i+k}
Same 3 s sweep, all windows that have a y_{i+k}, mean over trials. The
classifier also loses accuracy against its own training target: 4 features
0.827 -> 0.626 (k = 10) -> 0.533 (k = 30); 3 features 0.779 -> 0.622 ->
0.535; 5 features 0.823 -> 0.688 -> 0.533. Reference: the true current label
y_i used as a guess of y_{i+k} scores 1.0 -> 0.741 -> 0.506. Up to about
k = 18 (5 features) / 21-22 (3, 4 features) the shift-trained classifier
predicts y_{i+k} worse than y_i itself would; beyond that both are near
0.5-0.55. So the past 1 s of
features carries little information about the label more than ~1 s ahead
beyond the current regime. Figure: data/images/figures/plot_label_shift_
sweep/label_shift_sweep_accuracy_vs_shifted_label_logistic_regression_
s10_s18_subject_folds_horizon_3s.png.

### 2026-11-16 [finding] — Ablation of the 3-feature set, all 7 subsets
User asked for f1 = gaze path efficiency, f2 = p90 gaze-TCP distance, f3 =
std curvature in every subset, and which feature dominates. Protocol as the
label-shift sweep at k = 0 (s10-18, 98 trials, 5 subject folds, rule "all",
P unfiltered); full set reproduces the sweep row. accuracy / AUC per trial /
entering delay / missed entries / leaving delay / false switches per min:
f1 0.697/0.791/+0.5/3%/+0.3/10.6; f2 0.601/0.692/+0.6/6%/+0.4/7.0;
f3 0.775/0.877/+0.8/15%/+0.3/1.0; f1+f2 0.712/0.809/+0.6/3%/+0.4/8.7;
f1+f3 0.780/0.871/+0.7/9%/+0.3/1.6; f2+f3 0.774/0.868/+0.8/14%/+0.3/1.0;
all 0.779/0.871/+0.7/7%/+0.3/1.6.
Dominance: f3 in every accuracy sense (alone; drop when removed -0.067 acc,
-0.061 AUC vs f1 -0.005/-0.003, f2 ~0; Shapley AUC f3 0.19, f1 0.12, f2
0.07; standardized coef in the full model f3 +2.29, f1 -0.57, f2 -0.21).
f1 dominates timing: alone it enters at +0.5 s (18% before the label) but
with 10.6 false switches/min; added to f3 it cuts missed entries 15% -> 9%
and entering +0.8 -> +0.7 s for 1.0 -> 1.6 false switches/min. f2 changes
almost nothing once f3 is in (missed entries 9% -> 7% on top of f1+f3).
Spearman: f1-f3 -0.62, f2-f3 -0.51, f1-f2 0.25. Differences among f3,
f1+f3, f2+f3, all (0.774-0.780) are small against the subject spread; no
paired test run. Scratchpad feature_ablation_eval/
feature_ablation_3feat_subsets.py; figure data/images/figures/
plot_feature_ablation_3feat_subsets/feature_ablation_3feat_subsets_
logistic_regression_s10_s18_subject_folds_unfiltered.png.

### 2026-11-17 [finding] — Unsupervised clustering vs hand labels, s10-18
User asked to cluster the hand-labeled data and compare with the hand
labels (context: doubt about the geometric reference for Gated trials).
2 clusters on the 3 deployed features (f2, f3 log-transformed), fit on all
112,523 windows without labels; cluster with the higher std curvature named
Fine (matched the majority hand label in every variant). Accuracy vs hand
labels (mean over 98 trials) / kappa / entering delay / missed entries /
false switches per min: GMM per-trial z 0.788/0.57/+0.7/2.5%/1.6;
logistic regression (supervised, subject folds) 0.779/0.55/+0.7/6.6%/1.6;
k-means per-trial z 0.772/0.54/+0.6/1.1%/3.1; GMM global z 0.752;
k-means global z 0.744; geometric fine area 0.870/0.74 (fine_gross 0.80).
Window agreement: GMM per-trial vs geometry 0.831, vs logistic regression
0.868. Example (median) trial s12 wide clockwise fine_gross: hand labels
mark short Fine bits (~1-1.5 s) inside the geometric gross stretch that
neither clusters nor geometry show. Reading (Claude's interpretation): the
features hold a natural 2-group structure that matches the hand labels as
well as the supervised model, so the labels add little beyond the
features' own structure. Clusters are NOT an independent ground truth for
scoring the classifier: they come from its own inputs (0.868 agreement), and
under Gated f3 depends on the damping the classifier sets. Per-trial
scaling uses whole-trial mean/SD (offline only). Scratchpad cluster_eval/
cluster_vs_hand_labels.py; figure data/images/figures/
plot_cluster_vs_hand_labels/cluster_vs_hand_labels_gmm_kmeans_3feat_s10_
s18.png.

### 2026-11-17 [finding] — fine_gross on the shape: hand labels vs GMM
TCP path (coppeliasim x, y at window ends) of s12 wide clockwise
fine_gross, colored by hand label vs GMM (per-trial scaling). The GMM marks
the zigzag Fine and the straight sides and left corners Gross (Fine 57%);
the hand labels also mark both left corners and parts of the left side and
top Fine on several laps (Fine 76%). All 33 fine_gross trials: in the
geometric gross area (x <= 0.06 m, 50% of windows) hand Fine 36% vs GMM
13%; in the geometric fine area hand 96% vs GMM 90%. So most fine_gross
disagreement is hand-labeled Fine outside the zigzag. Scratchpad
cluster_eval/plot_fine_gross_labels_on_shape.py; figure data/images/
figures/plot_cluster_vs_hand_labels/fine_gross_shape_hand_labels_vs_gmm_
clusters_s12_wide_clockwise.png.

### 2026-11-17 [finding] — Down-weighting f3 to 0.5 in the clustering
User asked to scale f3's importance to 50% (curvature biases Fine toward
high curvature). A full-covariance GMM is scale-invariant: f3 x 0.5 left
99.3% of windows in the same cluster. Used scale-sensitive spherical GMM
and k-means (per-trial z, f3 column x w). Spherical GMM w = 1 -> 0.5:
accuracy vs hand 0.785 -> 0.738, kappa 0.57 -> 0.48, false switches
3.1 -> 6.8/min; fine_gross geometric gross area Fine 13% -> 22% (hand
36%), fine area 86% -> 84% (hand 96%). k-means: 0.772 -> 0.728, false
switches 3.1 -> 7.8. s12 wide clockwise fine_gross: agreement 0.78 -> 0.80;
corners stay Gross, a few Fine bits appear on the straight sides.
Reading (Claude's): halving f3 does not recover the hand-labeled corners;
it adds scattered Fine and flicker, so f1/f2 do not carry the "corner =
Fine" judgment either. Scratchpad cluster_eval/cluster_f3_weight.py;
figure .../plot_cluster_vs_hand_labels/fine_gross_shape_hand_labels_vs_
gmm_spherical_f3_weight_0p5_s12_wide_clockwise.png.

### 2026-11-17 [finding] — GMM on PCA of the full feature bank vs hand labels
User asked for the fine_gross figure with the 200+ bank and PCA before
clustering. Bank: 253 features (246 non-constant). Two sets: all 246, and
the 113 admissible (anticipation_scan.categorize: minus position/force
lists, force-derived, location/axis, logging artifacts, |r| > 0.95
proxies). Median impute, rank-normal (all windows), z within each trial,
PCA, GMM full, Fine = higher std curvature (matched majority). PC count
fixed beforehand: fewest for 90% variance (all 55, admissible 30).
Accuracy vs hand / fine_gross / false switches per min: all 0.745 / 0.744
/ 3.1; admissible 0.724 / 0.760 / 8.0 (3-feature GMM 0.788 / 0.791 / 1.6).
Sensitivity (table only, chosen after seeing labels): 5 PCs 0.806 (all),
0.808 (admissible); 2 PCs 0.77 / 0.76; 10 PCs 0.80 / 0.75; 20 PCs 0.72 /
0.61. Drivers of the main posterior (r with within-trial z): all = x-axis
spread of gaze and TCP (position list, |r| 0.63-0.72); admissible = gaze
speed / acceleration / jerk variability (|r| 0.64-0.70; steadier gaze =
Fine). fine_gross gross area (hand Fine 36%): all 38% Fine but only 49% of
hand-Fine windows there are cluster Fine (38% if independent); admissible
30% / 43%; 3-feature 13% / 24%. No clustering recovers the hand-labeled
corners. s12 wide cw: same label as hand 81% (all), 76% (admissible).
Scratchpad cluster_eval/cluster_pca_bank.py; plot_fine_gross_labels_on_
shape.py now takes a list of panels; figure .../plot_cluster_vs_hand_
labels/fine_gross_shape_hand_labels_vs_gmm_pca_bank_s12_wide_clockwise.png.

### 2026-11-17 [finding] — fine_gross Fine-share maps, all 33 trials (PCA clusterings)
User thought only one subject was used; the clusterings were always fit on
all 98 trials, only the path figure showed one trial. New figure pools all
33 fine_gross trials (s10-18, both bandwidths and directions): share of
windows labeled Fine per ~4 mm hexagon of TCP position. Hand: zigzag and
all four corners Fine (left corners strongest, ~2-3 cm along the sides),
straights Gross. All features (55 PCs): zigzag Fine, the WHOLE left side
Fine (fits its x-spread drivers: moving along y = small x spread), corners
weak. Admissible (30 PCs): zigzag Fine, corners next to the zigzag Fine,
left corners ~0.5, left side Gross-leaning; closest layout to the hand
labels but corners much weaker. fine_gross accuracy per subject: all
0.68-0.78, admissible 0.68-0.82 (s13 lowest in both). Scratchpad
cluster_eval/plot_fine_gross_share_map_all_trials.py; figure .../plot_
cluster_vs_hand_labels/fine_gross_shape_fine_share_map_hand_vs_gmm_pca_
bank_all_trials.png.
Split by bandwidth (user, 2 x 3; script setting row_split = "bandwidth"):
same pattern in both rows. Narrow (18 trials) / wide (15): hand Fine 65 /
67%; all features accuracy 0.743 / 0.745 (subjects 0.64-0.79 / 0.68-0.81),
left side Fine in both; admissible 0.761 / 0.759 (0.66-0.84 / 0.70-0.80),
Fine 61 / 55%, left side more clearly Gross in wide; corners weaker than
hand in both. Figure ..._by_bandwidth.png (same folder).

### 2026-11-17 [finding] — Fine-share maps by bandwidth for ellipse and pear
Same 2 x 3 maps (user). Hand Fine / all-features Fine, accuracy /
admissible Fine, accuracy (narrow; wide): ellipse 43% / 39%, 0.797 / 53%,
0.685 (16 trials); 48% / 43%, 0.792 / 47%, 0.750 (17). Pear 27% / 55%,
0.676 / 52%, 0.658 (16); 26% / 48%, 0.715 / 43%, 0.725 (16). Ellipse: hand
Fine = both zigzag ends; all features follows them closely (best of the 3
shapes), admissible adds Fine on the arcs in narrow. Pear: hand Fine =
small loop only, stopping short of the geometric line; all features also
marks the neck and the left side of the big circle Fine; admissible
scatters Fine over the big circle in narrow. Reading (Claude's): all
features marks path parts that run along y as Fine on every shape (left
sides of fine_gross / pear, ellipse ends); on the ellipse these coincide
with the Fine areas, likely why it scores best there. Admissible over-calls
Fine in narrow trials (hand Fine shares are similar across bandwidths).
plot_fine_gross_share_map_all_trials.py now loops over shapes (settings
shapes, geometric_rule, hex_size_m); figures {ellipse,pear}_shape_fine_
share_map_hand_vs_gmm_pca_bank_by_bandwidth.png (same folder).

### 2026-11-17 [finding] — Ablation of the 5-feature set, all 31 subsets
User asked to add f4 = speed drop (robot_speed_drop_last_0p3s) and f5 =
heading rate (robot_mean_heading_rate_last_0p3s) to the 3-feature
ablation. Same protocol (s10-18, 98 trials, 5 subject folds, rule "all",
P unfiltered; heading rate NaN in 0.48% of windows, median-imputed).
Checks: f1+f2+f3 reproduces the 3-feature ablation, all five the
label-shift sweep at k = 0. accuracy / AUC / entering delay / missed
entries / leaving delay / false switches per min: f4 alone 0.611/0.627/
-0.6/0%/-0.7/39.1 (early only because it flips about every 1.5 s); f5
alone 0.753/0.873/+0.6/3%/-0.2/13.3; f3+f4 0.805/0.902/+0.4/4%/-0.1/4.1;
f3+f5 0.806/0.891/+0.7/3%/0.0/1.6; f3+f4+f5 0.817/0.910/+0.5/2%/-0.1/2.1;
f1+f2+f3 0.779/0.871/+0.7/7%/+0.3/1.6; all five 0.823/0.914/+0.5/1%/
-0.1/1.8.
Dominance (drop when removed from all five, accuracy / AUC; Shapley,
accuracy / AUC; standardized coefficient): f3 0.023/0.019, 0.108/0.125,
+1.85; f5 0.014/0.011, 0.094/0.118, +1.42; f4 0.010/0.021, 0.034/0.044,
+0.94; f1 0.005/0.002, 0.062/0.080, -0.64; f2 0.000/0.004, 0.025/0.046,
-0.24. Spearman f3-f5 0.64; f4 with the others <= 0.23.
Reading: f3 still leads, but f5 overlaps it (f3's accuracy drop 0.067 in
the 3-feature set, 0.023 here); f4 is weak alone but complementary
(largest AUC drop; earlier entry and exit); the gaze features add little
once f3-f5 are in (robot-only 0.817 vs 0.823, false switches 2.1 vs 1.8).
Top sets differ by 0.005-0.01, small against the subject spread; no
paired test. Chen data only: under Gated, f4 and f5 depend on the damping
the classifier sets (2026-11-13), not captured here. Scratchpad
feature_ablation_eval/feature_ablation_5feat_subsets.py (out/feature_
ablation_5feat_{subsets,subsets_per_subject,dominance}.csv); figure
data/images/figures/plot_feature_ablation_5feat_subsets/feature_ablation_
5feat_subsets_logistic_regression_s10_s18_subject_folds_unfiltered.png.

### 2026-11-17 [action] — 5-feature ablation figure split in two and redrawn for clarity
User: one image per panel row; the combined figure "is not clear". Taken
as hard to read (Claude's assumption). Redrawn from the saved CSVs, numbers
unchanged: subset codes replaced by a feature grid (named columns, dots =
features used), subject dots by a min-max subject range bar, caption key by
a visual legend, "higher / lower = better" hints under panel titles, the
3-feature set and all-5 rows shaded, larger text, false-switch axis capped
at 25/min (f4 alone, 39.1, drawn as an edge arrow). Figures (same folder):
feature_ablation_5feat_subsets_accuracy_auc_false_switches_logistic_
regression_s10_s18.png and feature_ablation_5feat_subsets_switch_timing_
logistic_regression_s10_s18.png; the combined PNG is superseded (kept, not
deleted). feature_ablation_5feat_subsets.py: settings write_png_quality,
write_png_timing, x_limits; display names "speed drop", "heading rate".

### 2026-11-17 [action] — s14 Gated P(Fine) and fine-area label saved per trial (scratchpad)
User asked to save the probability and labels of each trial to a separate
file, like pf (d_1029 line 198). Claude first added a writetable to
d_1029_plot_damping_vs_position_chen_vs_gated.m; user: "no dont change the
code, just do it on scracthpad for all the trials for s14". Edit reverted
(git diff shows only the user's own pf and shape edits), done in Python in
the scratchpad instead. Gated test trials have no hand labels and Chen
trials log no P(Fine) (raw CSV headers), so label = geometric fine area
(fine_mask_fun) and only the 6 Gated trials are saved. Rows = the samples
of pf (complete laps; robot y != -0.65, none equal) in time order; pf lists
each lap's y < -0.65 samples before its y > -0.65 ones. Lap code ported
from lap_times_by_start_crossing_fun.m + discretize. Check vs the user's
MATLAB pf (matlab/pf_wideEl.csv, s14 wide ellipse): same 28818 samples,
same order, max |diff| 5e-6 (the file's 5-digit rounding). 3-8 complete
laps and 24.4k-28.8k samples per trial. 0-1.4% of in-lap samples have
classifier_status other than ok (few_gaze_samples, warmup, nan_feature);
kept, as in pf. Scratchpad gated_p_fine_labels/save_gated_p_fine_and_fine_
area.py (check: check_against_matlab_pf.py); out/gated_p_fine_and_fine_
area_s14_no_dir_conc_<bandwidth>_<shape>.csv (time_s, lap,
fine_probability, is_fine_area).

### 2026-11-19 [finding] — Delay-accuracy feature selection: Pareto front over the 6 robot-ready features
User asked for an ablation that balances delay and accuracy. User's choices
(asked): pool = 6 bank features (f1 gaze path efficiency, f2 p90 gaze-TCP
distance, f3 std curvature, f4 speed drop, f5 heading rate, f6 direction
concentration), all 63 subsets; criterion = Pareto front on accuracy,
entering delay and leaving delay among sets with <= 2 false switches/min
(median over trials) and <= 7% missed entries; ties: accuracy 0.001, delay
0.01 s. Claude added: front stability with one subject fold left out, and
fronts without f4 / without f4 and f5. Protocol as the 5-feature ablation
(LR, s10-18, 98 trials, 5 subject folds, all-window rule, P unfiltered);
the 31 f1-f5 subsets reproduce it exactly.
Result: 18 of 63 within the limits; front = all 6 (acc 0.855, enter +0.5,
leave 0.0, 1.56 false switches/min, 1.0% missed; front in 4/5 folds) and
f1-f5 (0.823, +0.5, -0.1, 1.82, 0.9%; 2/5). All 6 vs f1-f5 per subject:
accuracy higher 9/9 (+0.018..+0.048), entering same (3 earlier, 4 same, 2
later), leaving later 8/9 (+0.1..+0.3 s), false switches lower 6/9. All 6
vs paper 4 (f1+f2+f3+f6, 0.827 / +0.8 / +0.3 / 1.04): accuracy, entering
(-0.3..-0.5 s) and leaving better 9/9, false switches higher 6/9.
Sensitivity: false switches per trial are near-integer counts (1.04 / 1.56
/ 2.07 per min = median 1 / 1.5 / 2 per ~58 s trial); at a 2.1/min limit
the front adds f1+f3+f4+f5+f6 (0.852, +0.4, 0.0, 2.07; 0/5 folds) and
f1+f2+f3+f4+f6 (0.856, +0.4, +0.1, 2.07; 2/5). Without f4: f1+f3+f5 /
f1+f2+f3+f5 (0.812, +0.6, +0.1), f2+f3+f5 (0.807, +0.7, 0.0),
f1+f2+f3+f5+f6 (0.828, +0.7, +0.2). Without f4, f5: f1+f2+f3 (0.779, +0.7,
+0.3), f1+f3+f6 (0.827, +0.8, +0.25), f3+f6 (0.823, +0.8, +0.2).
Reading (Claude): f4/f5 give the entering gain, f6 the accuracy. Caveats:
every front set has f4 (damping-coupled; s11 Nov 13 online with f1-f5: 12.1
false switches/min vs geometry, offline 1.8), so the offline front cannot
show closed-loop jumpiness; f6 carried a top/bottom P gap on fine_gross
(2026-11-09); delays are medians on a 0.1 s grid; Chen data, one labeler.
Scratchpad feature_ablation_eval/feature_ablation_6feat_pareto.py (out/
feature_ablation_6feat_pareto_{subsets,per_subject,per_fold}.csv, _log.txt);
figures data/images/figures/plot_feature_ablation_6feat_pareto/feature_
ablation_6feat_pareto_{accuracy_vs_delay,front_sets}_logistic_regression_
s10_s18.png.

### 2026-11-19 [finding] — Time-weighted window features: a linear ramp acts like a shorter window
User asked to test weighting samples closer to the present ("linear maybe, whatever you
recommend"), then check delay and accuracy. Claude's design: the four 1 s window features (f1
gaze path efficiency, f2 p90 gaze-TCP distance, f3 std curvature, f6 direction concentration)
recomputed per window from the stage-1 streams with weights by sample age: linear 1 s (1 at the
end -> 0 at 1 s ago, mean age 0.33 s), exponential exp(-age/0.465 s) inside 1 s (mean age 0.33
s), and the control = plain uniform 0.67 s window (same mean age); f4/f5 unchanged (already last
0.3 s). Weighted forms: |sum w*step| / sum w*|step|; percentile on plotting positions (S_k -
w_k)/(S_n - w_n); reliability-weighted std; weighted resultant length. Check: equal weights
reproduce the bank columns to <= 4.5e-13, no NaN mismatch; baseline rows reproduce the
ablations. Same windows/labels, LR retrained per row, s10-18, 5 subject folds, P unfiltered.
Paired change = mean delay difference over the same label changes (both measured).
acc / enter median (paired) / leave median (paired) / false switches per min:
- deployed 3: uniform 1 s 0.779 / +0.7 / +0.3 / 1.55; linear 0.791 / +0.6 (-0.09) / +0.2
  (-0.15) / 1.56; exponential 0.790 / +0.7 (-0.08) / +0.2 (-0.13) / 1.30; uniform 0.67 s
  0.792 / +0.6 (-0.13) / +0.1 (-0.20) / 1.56. Delays earlier in 9/9 subjects for all three.
- paper 4: 0.827 / +0.8 / +0.3 / 1.04; linear 0.841 / +0.7 (-0.10) / +0.1 (-0.12) / 1.04;
  exponential 0.840 / +0.7 (-0.08) / +0.2 (-0.07) / 1.04; 0.67 s 0.841 / +0.7 (-0.14) / 0.0
  (-0.21) / 1.55.
- robot test 5: 0.823 / +0.5 / -0.1 / 1.82; all variants within 0.001 acc, entering -0.02,
  leaving -0.04..-0.06, switches 1.82-2.07.
- all 6: 0.855 / +0.5 / 0.0 / 1.56; linear 0.858 / +0.5 (+0.01) / -0.1 (-0.07; 8/9) / 1.57;
  exponential 0.859 / +0.5 (+0.01) / 0.0 (-0.04) / 1.56; 0.67 s 0.848 / +0.5 / -0.1 (-0.12) /
  2.07 (over the 2/min limit).
Reading (Claude): for window-only sets the ramp gains ~0.1 s entering, ~0.12-0.15 s leaving and
+0.01 accuracy, but a plain 0.67 s window of the same mean age gains as much or more; the ramp's
edge is keeping false switches flat (paper 4: 1.04 vs 1.55). With speed drop / heading rate in the
set the fast information is already there, so weighting adds ~nothing on entering. Under the
2026-11-19 Pareto criterion, all 6 + linear (0.858, +0.5, -0.1) would dominate both earlier front
sets, by small margins and after one more selection round. Entering stays at +0.5 s at best.
Deploying needs new bank functions (Python + MATLAB) and the controller to weight its buffer; not
done. Scratchpad feature_weighting_eval/time_weighted_features.py (out/time_weighted_features
{.pkl,_results.csv,_per_subject.csv,_log.txt}); figure data/images/figures/plot_time_weighted_
features/time_weighted_features_accuracy_delay_logistic_regression_s10_s18.png.

### 2026-11-19 [finding] — Delay budget on the Gated robot logs: the 1 s window features are the delay; hold, slew and update rate are small
User asked whether the delay comes from the 0.3 s hold or elsewhere, then "do 1 and 2": (1) a
delay budget on the Gated logs, (2) a hold re-score. Correction to Claude's earlier answer: the
gaze-clock offset is not a source (2026-11-10: fixing it changed the 3- and 4-feature models'
delays by 0.00 s).
(1) Scratchpad delay_budget_eval/delay_budget_gated_logs.py, all 84 Gated robot trials: paper
sessions (s11, s14-23, 4 features, 66 trials), s14 Nov 9 (3 features), s11 Nov 13 (5
features), s14 Nov 15 (4 features, gross [10, 150]). Checks: logged bounds = P*[80, 200] +
(1-P)*gross to 3e-12; damping law (7) with force [1, 11] N to 1e-13; slew 300 N s/m per s at
dt 2 ms to 1e-13. Classifier updates every 0.110 s (median; the thread waits 0.1 s after each
update), compute 1.5 ms median, mean P age 0.057 s (p95 0.106). Events: geometric fine-area
crossings (fine_mask_fun) steady 1.5 s before / 2 s after; half-way = 50% of each signal's
change between its mean level 1.5-0.5 s before and 1-2 s after, held 0.2 s. Replays rerun the
logged force through the damping law (open loop).
Entering, paper sessions (308 crossings), half-way after the boundary [s]: TCP speed +0.27
(starts falling ~0.5 s before); features f2 +0.69, f1 +0.84, f6 +0.89, f3 +1.03; P(Fine)
10/50/90% +0.62 / +0.86 / +1.25; desired damping +0.75; applied +0.83; replays: slew 600 +0.79,
perfect classifier (P = geometric fine area) +0.14. Raw means: applied damping 89 vs 172 N s/m
(perfect) at +0.5 s, 125 vs 171 at +1.0 s. Force eases from ~1 s before (5.1 N at -1 s, 4.1 at
0, minimum 3.3 at +0.5 s, 4.8 at +2.5 s), so desired damping leads P; force dips rather than
steps, so its half-way time is not a delay. Other sessions entering: P half-way +0.94 (s14 Nov
9), +0.73 (s11 Nov 13; f4 speed drop half-way -0.08), +1.01 (s14 Nov 15); applied minus
perfect +0.51 to +0.69; slew lag +0.01 to +0.08; slew 600 saves 0.00-0.04. Leaving: P half-way
+0.18 (paper), applied damping -0.01, earlier than the perfect replay (+0.10) because speed and
force rise before the boundary.
(2) Scratchpad delay_budget_eval/hold_rescore.py: same scoring at holds 0 / 0.1 / 0.2 / 0.3 /
0.5 s. Offline (s10-18, subject folds, vs hand labels), hold 0 vs 0.3: paired delay change
entering -0.02 (paper 4) to -0.11 (all 6), leaving -0.04 to -0.09; medians move <= 0.1 s;
false switches per min (median) 1.0 -> 1.6 (paper 4), 1.6 -> 6.2 (deployed 3), 1.8 -> 10.6
(robot test 5), 1.6 -> 6.0 (all 6). Online vs geometry: entering -0.03 (paper sessions) to
-0.19 (s11 Nov 13); false switches 7.6 -> 12.6 (paper sessions), 12.1 -> 21.9 (s11). Hold
0.5: +0.01 to +0.09 s later, fewer false switches. Hold 0.1 ~ hold 0 (one 0.1 s step).
Reading (Claude, inference): at entry the operator's speed is half-way +0.27 s after the
boundary and the 1 s window features reach half-way 0.4-0.75 s later; that window lag, not the
hold, slew or update rate, is most of the ~0.7 s between actual and perfect-classifier damping.
P age ~0.06 s, slew ~0.08 s; the hold exists only in offline scoring and accounts for at most
~0.1 s of measured delay (brief early flips stop counting). Caveats: open-loop replays (other
damping would change force and speed); geometry is a proxy for Fine; single-participant
sessions descriptive.
Files: scratchpad delay_budget_eval/ (delay_budget_gated_logs.py, hold_rescore.py, *_log.txt;
out/delay_budget_{checks,timing}.csv, delay_budget_trials.pkl, hold_rescore.csv); figure
data/images/figures/plot_delay_budget_gated_logs/delay_budget_gated_logs_half_change_times_vs_
geometric_fine_area_crossing.png.

### 2026-11-19 [open] — Full-bank ablation: Claude's recommendation (not confirmed)
User asked whether to run a full-bank ablation excluding position and force features.
Recommended: a delay-aware rerun, not a repeat of 2026-11-08 (same pool, MAE score; no
admissible set detected earlier without losing reliability). Pool: bank minus the position/
force lists and their |r| > 0.95 near-duplicates, plus f4/f5 (~87). Criterion: the 2026-11-19
Pareto front + limits, 5 subject folds. Search: screen; greedy at three delay/accuracy
weightings for a ~14-feature shortlist plus the current 6; exhaustive subsets up to 6; front
sets confirmed once on the s19-23 Chen trials vs geometry. Expected (inference from the delay
budget): accuracy gains, entering at best ~0.1 s earlier than all 6. Decisions asked, with
Claude's defaults: speed (damping-coupled by the user's force reason) - allow relative speed-
trend features like f4, exclude absolute speed levels (near-duplicates of banned dispersion);
gaze net displacement and path-occupancy entropies (unruled since 2026-11-08) - include
(location-free); s19-23 confirmation - yes. Controller alternative noted: gross upper bound
between 100 and 150 (s14 Nov 15 at 150: fine-pass smoothness loss mostly gone, force gain 0.85
-> 0.37 N).

### 2026-11-19 [finding] — Full-bank delay-aware search: small gain over all 6; entering floor stays ~0.3 s
User approved Claude's plan ("Yes go ahead") with its defaults: absolute TCP kinematic levels out,
relative trends (f4) in; gaze net displacement and path-occupancy entropies in; s19-23 check.
Pool: 255 bank features -> 64 (out: location/axis 98, duplicates 34, TCP kinematic level 21,
position/force list 15, logging artifact 8 (adds window sample counts), sparse/constant 7,
damping-confounded 7, near-duplicate of an excluded feature 1; the [open] entry's ~87 was before
the last three rules and the absolute mean gaze direction rule). Damping-confounded = power,
tracking error, commanded-actual speed correlation, joint gaze-vs-tracking-error correlations:
marked DAMPING-CONFOUNDED in classifier_feature_bank.py but missing from the project's force
list, so the 2026-11-08 pool had them.
Protocol: LR, s10-18 hand labels, 98 trials, 5 subject folds, all-window rule, P unfiltered, hold
0.3 s; limits <= 2 false switches/min (median), <= 7% missed entries; front on accuracy,
entering, leaving (ties 0.001 / 0.01 s); stability = front with each subject fold left out of
the scoring. Search: screen (best single: robot_path_efficiency 0.813); greedy, 8 steps at three
weightings (accuracy only / 0.05 / 0.2 accuracy per s of mean delay); 16-feature shortlist
(current 6 + 10 greedy picks); every subset up to 7 (26,332) + the three 8-feature greedy
endpoints = 26,335 sets, 1 h 51 min on 15 workers. Deviation from the plan: shortlist 16
including the current 6 (not 14 + 6), subsets up to 7 (not 6).
Result (CV): 12,277 sets within the limits. all 6: 0.855, AUC 0.924, enter +0.5 (mean 0.446),
leave 0.0 (0.005), 1.56/min, 1.0% missed; not on the front. Front: 5 sets (relaxed 2.1/min: +10).
Best accuracy 0.862; no set within the limits enters earlier than a +0.3 s median. 132 sets
reach >= 0.855: entering medians +0.3 (3), +0.4 (115), +0.5 (14). Only two sets are on the front
in >= 3 of 5 fold-left-out selections, both greedy endpoints: #15 (5/5) = robot_path_efficiency
+ f4 + f5 + gaze_gaze_net_displacement + robot_power_law_exponent + robot_transitional_shannon_
entropy + robot_speed_lag1_autocorrelation + joint_fraction_gaze_ahead: 0.861, AUC 0.929, enter
+0.3 (mean 0.330), leave 0.0 (0.027), 1.55/min, 0.9%; #14 (3/5; stationary entropy instead of
fraction gaze ahead): 0.862, +0.4, 0.0, 1.85/min. Neither contains f1, f2, f3 or f6.
s19-23 check (28 Chen trials, geometric fine area, models trained on all s10-18): all 6 0.773,
AUC 0.874, enter median +0.60, leave -0.10; #15 0.790, AUC 0.903, enter +0.45, paired vs all 6
entering -0.07 s, leaving +0.04 s; accuracy higher than all 6 in 5/5 test subjects (+0.002 to
+0.030; s21 is 0.50-0.67 for every set). #14 0.785, entering +0.06 s. The earliest-entering
front sets (#6, #8*, #10*) enter 0.18-0.20 s earlier than all 6 but are 0.002-0.011 less
accurate. 13 of 15 front sets enter earlier than all 6 (paired). paper 4: 0.775, entering +0.52 s
vs all 6.
Proxy check (Pearson |r| on s10-18 windows, front_feature_correlations.py), largest with an
excluded feature. #15: gaze net displacement 0.85 (gaze dispersion RMS, position list), 0.79
(robot net displacement, TCP level), 0.77 (robot mean power); power-law exponent 0.77 (std force
magnitude), 0.69 (std speed); transitional entropy 0.75 (x mean-crossing count, position list);
path efficiency 0.71 (std force x). all 6: f6 0.87 (std force x), f2 0.86 (joint gaze-TCP
distance at high force), f3 0.69 (low-speed fraction), f1 0.67 (net displacement). #15 without
gaze net displacement: 0.853, +0.3, 2.07/min (over the limit); best set without it: 0.858, +0.4.
f5 (heading rate, scales with TCP speed; tagged) is in 11 of 15 front sets.
Reading (Claude, inference): choosing features from the 1 s bank gains <= 0.007 CV accuracy and
~0.1 s mean entering over all 6; the entering floor matches the delay budget (the window features
are the lag). all 6 is near the front. #15 deploys as a new model bundle only (the controller
looks bank features up by name: ur5e_gaze_assisted_chen_vac_2d.py resolve_feature_functions);
online compute time for its 8 features not measured.
Caveats: 26k sets scored on the same out-of-fold predictions (selection bias); stability reuses
them; 8-feature sets come from greedy only; s19-23 is the one independent check (5 subjects,
geometry as the Fine proxy); medians on a 0.1 s grid overstate gaps (+0.5 -> +0.3 median =
0.446 -> 0.330 mean); #15 keeps f4 and f5, so the online false-switch concern (s11 Nov 13)
carries over.
Recommendation (Claude, not confirmed): under the approved rules, #15 for the next model bundle;
all 6 if gaze net displacement is ruled out.
Files: scratchpad full_bank_eval/ (build_test_session_full_bank.py, full_bank_pareto_search.py,
confirm_test_sessions.py, front_feature_correlations.py, plot_full_bank_pareto.py,
full_bank_pareto_search_log.txt; out/full_bank_{window_table.pkl, pool.csv, evaluations.pkl,
screen.csv, greedy_paths.csv, pareto_subsets.csv, pareto_per_fold.csv, confirm_s19_s23_chen.csv,
confirm_s19_s23_chen_per_subject.csv, shortlist_correlation_with_excluded.csv},
features_test_subjects_chen_full_bank_W_1s_step_0p1s_lead_0s_hostclock.csv); figures
data/images/figures/plot_full_bank_pareto/full_bank_pareto_{accuracy_vs_delay_logistic_
regression_s10_s18, front_sets_logistic_regression_s10_s18_confirmed_s19_s23}.png.

### 2026-11-23 [finding] — f1+f3+f5 (user's pick): earliest entering without f4, but dominated by all 6
User proposed f1 + f3 + f5 as a good accuracy / false-switch / delay trade-off from the 6-feature
ablation, to experiment with offline, and asked to be corrected. CV (6-feature ablation table,
s10-18, same protocol): 0.812, AUC 0.894, enter +0.6, leave +0.1, 1.55 false switches/min, 1.7%
missed; within the limits; not on the front (strict or relaxed); front in 1/5 fold-left-out
selections; dominated by all 6 (0.855, +0.5, 0.0, 1.56, 1.0%) and f1-f5 (0.823, +0.5, -0.1,
1.83). On the front of the 31 sets without f4 (with f2+f3+f5, f1+f2+f3+f5, f1+f2+f3+f5+f6),
earliest entering there; f1+f2+f3+f5 ties it with more false switches (1.82). Of the 8
3-feature sets within the limits: 6th by accuracy, earliest entering. s19-23 (28 Chen trials vs
geometry, trained on all s10-18; confirm_test_sessions.py run with references patched): 0.740,
AUC 0.840, entering paired vs all 6 -0.003 s, leaving +0.095 s, 9.2 false switches/min; accuracy
below all 6 (0.773) and paper 4 (0.775) in 5/5 subjects. f1+f3+f5+f6: CV 0.827, +0.7, +0.2,
1.04/min; s19-23 0.770, entering +0.17 s vs all 6. Coefficients (+ = Fine): f1 -0.58, f3 +1.39,
f5 +1.71.
Note (Claude, inference): f5 = mean |turn angle| per 0.02 s bin over the last 0.3 s
(classifier_feature_bank.py _mean_heading_rate_last_0p3s), i.e. curvature x speed; under Gated
control Fine damping slows the robot, lowers f5 and pushes P toward Gross. Chen data cannot
show it (max |r| with TCP speed levels 0.36). Proposed offline checks (not run): f5 in the fine
area, Gated vs Chen, same subjects; f1+f3+f5 on the Gated logs vs geometry with a damping replay.
Files: scratchpad full_bank_eval/out/f1f3f5_confirm_s19_s23_chen.csv and
f1f3f5_confirm_s19_s23_chen_per_subject.csv.

### 2026-11-23 [finding] — f6 exclusion: the logged effect is a top/bottom (location) gap, not direction; fronts without f6
User: f6 (direction concentration) should be excluded "because of the biasness of the model to
direction". Record: 2026-11-09 entries found no travel-direction bias (f6 = |mean e^(i theta)| is
identical for opposite directions; cw vs ccw |dP| <= 0.025); f6 does cause a top/bottom-half P
gap (fine_gross gross area, removed in same-data replays without f6), read as location
(half-specific geometry/movement) because all Gated trials are clockwise (direction and location
confounded). Cost of removing f6 on the robot (s14 Nov 9, 2026-11-16): P > 0.5 in the fine area
63 -> 42%, missed entries 12 -> 42%. No exclusion decision was logged before. Claude withdrew its
"add f6" suggestion.
Fronts from the 6-feature ablation table (same limits and ties): without f6 (31 sets) = f1-f5
only (0.823, +0.5, -0.1, 1.83/min), which dominates f1+f3+f5; without f4 and f6 (15 sets) =
f1+f3+f5 (0.812, +0.6, +0.1, 1.55), f2+f3+f5 (0.807, +0.7, 0.0, 1.56), f1+f2+f3+f5 (tie, 1.82).
s19-23: f1-f5 0.742 vs f1+f3+f5 0.740; f1-f5 enters 0.16 s and leaves 0.19 s earlier (both
paired vs all 6); f1-f5 online (s11 Nov 13): 12.1 false switches/min vs geometry.

### 2026-11-23 [finding] — f1+f3+f5 on the robot logs: earlier than paper 4, no fine-area blindness, jumpier; f5 coupling small
User asked to run checks 2 and 3. Scratchpad f1f3f5_eval/gated_replay_f1f3f5.py and
plot_f1f3f5_gated_replay.py. 84 Gated trials (paper sessions 66; s14 Nov 9 no-f6, s11 Nov 13
5 features, s14 Nov 15 gross 150: 6 each) and 76 same-session Chen trials.
Method: replay at every logged classifier update, detected where P's age resets (the update
counter is logged one row before P, features and age change in 4-14% of updates in the trials
checked); logged f1, f2, f3; f5 and f6 recomputed with the bank on the controller's own window
(end = update time - P age; samples >= end - 1 s): 100% of updates match where logged (max rel.
error 1.5e-11). Stale-P fallback (P older than 2 s -> 0.5) replayed; held logged P reproduces the
logged P exactly; damping law + slew replay reproduces the logged applied damping to 2.4e-12.
Models: kit.fit_predict's training per subject fold (own fold left out; s19-23 use all s10-18),
identical to kit.fit_predict (max |dP| 0); paper 4 replayed the same way as the matched baseline;
"as run" = logged online P. Open loop.
Check 2 (settled = >= 1.5 s after entering the geometric area; per-trial medians; Gated - Chen of
the same session and condition; paper sessions, 64 pairs): fine area damping 144 -> 153 N s/m
(+8.5%), TCP speed 0.0273 -> 0.0258 m/s (-5.9%, lower in 44/64), f5 2.27 -> 2.15 rad/s (-5.9%,
lower in 45/64), turning per meter 89.5 -> 96.5 1/m (not lower), so f5 follows speed; implied
f1+f3+f5 logit -0.16 (f5 -0.16, f3 +0.04), per participant -0.49 to +0.19 (8/11 negative). Gross
area: damping -29%, speed +4.4%, f5 +1.8%, logit -0.004. Fine-area logit: s14 Nov 9 -0.33, s11
Nov 13 -0.09.
Check 3 (vs the geometric fine area; switch = 0.5 + 0.3 s hold; paired = vs as run on the same
crossings). Paper sessions, accuracy / entering median (paired) / missed / leaving (paired) /
false switches per min / P > 0.5 in settled fine, settled gross: as run 0.758 / +1.00 / 10.0% /
+0.1 / 7.6 / 84%, 14%; paper 4 replay 0.773 / +0.95 (-0.05) / 7.5% / +0.1 (+0.05) / 5.1 / 91%,
14%; f1+f3+f5 replay 0.764 / +0.80 (-0.21) / 4.7% / -0.1 (-0.14) / 8.5 / 89%, 20%. Half-way after
the crossing, entering: P +0.86 / +0.87 / +0.71; applied damping +0.83 / +0.77 / +0.60 (perfect
classifier +0.14); leaving, damping -0.01 / -0.07 / -0.21 (perfect +0.10). s14 Nov 9 (online
f1+f2+f3): as run 0.714, missed 41.9%, P > 0.5 in 59% of settled fine; f1+f3+f5 0.806, missed
6.5%, 79%, entering -0.36 s, false switches 1.0 -> 5.6/min (paper 4 replay 1.5). s11 Nov 13
(online f1-f5): as run 0.808, 12.1/min, entering +0.65; f1+f3+f5 0.807, 6.1/min, entering 0.34 s
later; paper 4 replay 0.775, 1.0/min, 0.50 s later. s14 Nov 15: f1+f3+f5 0.815 vs paper 4 replay
0.796, entering -0.23 vs -0.05 s, 4.5 vs 5.0/min.
Reading (Claude, inference): the f5 coupling is real and goes the predicted way (Fine damping
slows the hand ~6% and f5 follows speed) but is small at the damping these sessions produced
(about -0.02 in P at the settled level); the replay already contains it (motion recorded under
Gated damping) and keeps P > 0.5 in 79-89% of settled fine time, so the s14 no-f6 blindness does
not recur. Versus paper 4 trained the same way, f1+f3+f5 raises damping ~0.17 s earlier and drops
it ~0.14 s earlier, misses fewer entries, but switches 1.7x as often against geometry (more Fine
calls in the gross area). Caveats: open loop; geometry as the Fine proxy inflates false switches;
the online paper models were trained differently (shape hold-outs, older windows), so "as run"
vs the replays mixes protocols; one session each for the s14/s11 groups.
Files: scratchpad f1f3f5_eval/ (gated_replay_f1f3f5.py, plot_f1f3f5_gated_replay.py,
gated_replay_f1f3f5_log.txt; out/f1f3f5_replay_checks.csv, f1f3f5_check2_area_medians_per_trial
.csv, f1f3f5_check2_gated_minus_chen.csv, f1f3f5_check3_scores_vs_geometry.csv,
f1f3f5_check3_halfway_times.csv, f1f3f5_check3_event_curves.pkl); figures data/images/figures/
plot_f1f3f5_gated_replay/f1f3f5_gated_replay_p_fine_and_damping_vs_geometric_crossing_paper_
sessions.png and f1f3f5_gated_minus_chen_settled_areas_damping_speed_heading_rate_logit.png.

### 2026-11-23 [finding] — What gaze features buy: <= 0.006 accuracy at the best trade-off; earlier, surer Fine entries
User asked for the effect of gaze features ("what if there is no gaze data") and approved
Claude's design: robot-only rerun of the full-bank delay-aware search, both fronts compared,
best sets checked on s19-23 and the Gated logs, plus a removal table. Gaze features = gaze_ and
joint_ (45 of the 64-feature pool; f1, f2); robot-only pool = the full pool's 19 robot features
(none had been dropped as a duplicate of a gaze feature). Same protocol, limits and windows (all
windows already require enough gaze samples). Robot-only search: greedy shortlist 14 (the three
paths picked 10 new features beyond f3-f6; full run 16), every subset up to 7: 9,910 sets, 4,672
within the limits, 37 min (full run's evaluations reused).
CV (s10-18, hand labels): no robot-only set is on the combined front. Best within the limits:
0.862 with gaze vs 0.856 robot only. Best accuracy at a median entering delay <= 0.3 s: only gaze
sets (0.861; no robot-only set within the limits enters that early); <= 0.4 s: 0.862 vs 0.856;
<= 0.6 s and later: 0.862 vs 0.856. Leaving <= -0.2 s: gaze only (0.824); <= -0.1: 0.849 vs 0.844.
Robot-only front (5 sets): f3+f4+f5+path efficiency+curvature sign reversal rate (+max absolute
curvature: 0.845, +0.5, -0.05, 1.56/min; 3/5 folds), f3+f4+f5+speed lag-1 autocorrelation+mean
absolute direction change (0.829, +0.4, -0.1), an 8-feature greedy endpoint (0.856, +0.4, 0.0).
Removal (same set minus its gaze features; CV / s19-23 accuracy; paired delays CV / s19-23):
deployed 3 -> f3 0.779 -> 0.775 / 0.719 -> 0.725, entering +0.11 / +0.23 s, missed 6.6 -> 14.7%;
paper 4 -> f3+f6 0.827 -> 0.823 / 0.775 -> 0.784, entering +0.05 / +0.08; f1+f3+f5 -> f3+f5
0.812 -> 0.806 / 0.740 -> 0.746, entering +0.01 / +0.14; all 6 -> f3-f6 0.855 -> 0.846 / 0.773
-> 0.779, entering +0.01 / +0.08, false switches 1.56 -> 2.07/min, s19-23 missed 3.1 -> 8.2%;
full front 1 (5/5 folds) -> robot part 0.861 -> 0.853 / 0.790 -> 0.781, entering +0.05 / +0.14,
s19-23 missed 1.0 -> 5.2%; full front 2 0.862 -> 0.853 / 0.785 -> 0.785. Leaving 0.02-0.20 s
earlier without gaze in every pair. Robot front 1 on s19-23: 0.758.
Gated logs (scratchpad gaze_ablation_eval/gated_replay_sets.py; sets with logged gaze features
only, so the full-front gaze sets cannot be replayed; robot features recomputed, 100% match where
logged, <= 6.4e-13 vs stage 1): paper sessions, removal changes accuracy by -0.003 to +0.001
(deployed 3 missed entries 9 -> 19%; all 6 false switches 13.3 -> 11.1/min); robot-only best:
full front 1 without gaze 0.792, damping half-way entering +0.39 s, 11.2/min; robot front 1
0.785, +0.46 s, 9.1/min (as run 0.758, +0.83 s). Single-participant sessions: all 6 without gaze
-0.010 to -0.012 accuracy, false switches x1.2-2.6. Gaze dropouts (status not ok after the first
update) cover 0.9% of paper-session time (max 20% in one trial); updating robot-only models
through them adds +0.002 accuracy.
Reading (Claude, inference): beyond robot motion, gaze features add little class information
here (<= 0.006-0.009 CV accuracy, about 0 on new subjects and the robot logs); their consistent
contribution is entry timing and reliability (the earliest entering is reachable only with gaze;
without gaze entering is later and more entries are missed), while leaving gets slightly
earlier without them. Caveats: hand labels (if drawn watching gaze, they favor gaze features;
the s19-23 geometric check does not depend on them); robot-only shortlist 14 vs 16; open-loop
replay, geometry as the Fine proxy; single-participant sessions.
Files: scratchpad full_bank_eval/robot_only_pareto_search.py (+_log.txt; out/robot_only_*),
gaze_ablation_eval/ (compare_gaze_vs_robot_only.py, gated_replay_sets.py, *_log.txt;
out/gaze_vs_robot_only_{scored_sets,best_accuracy_per_delay,chosen_sets_cv_and_s19_s23,
chosen_sets_s19_s23_per_subject}.csv, gated_replay_sets_{checks,scores_vs_geometry,
halfway_times}.csv); figure data/images/figures/plot_gaze_vs_robot_only/gaze_vs_robot_only_
pareto_fronts_logistic_regression_s10_s18.png.

### 2026-11-23 [open] — Statistical test of the gaze effect: data facts and Claude's plan (not confirmed)
User: eyeballing the removal table proves nothing; wants significance tests of the gaze effect and
performance by shape, direction and bandwidth.
Facts (checked): s10-18 = 9 participants, 98 trials, one trial per participant x shape (3) x
bandwidth (2) x direction (2) cell; 10 of 108 cells missing, only s14, s16, s18 complete (a
classic repeated-measures ANOVA would keep 3 participants). s19-23 = 28 Chen trials, 5
participants, direction confounded with participant (s19, s21 CW only; s20 5 CW + 1 CCW; s22, s23
CCW only). Exact two-sided Wilcoxon signed-rank cannot go below p = 0.0625 at n = 5 (0.0039 at
n = 9). Paired t-test, 80% power at alpha 0.05: d_z ~ 1.06 (n = 9), 1.68 (n = 5), 0.81 (n = 14)
(simulation). Windows overlap 90% (1 s window, 0.1 s step). The search cache keeps only
summaries, so per-trial/per-event tables need a re-run of kit.fit_predict + kit.score per set.
Existing templates: matlab/d_1018_significance_test_gated_vs_chen.m (per-participant means,
paired t + Wilcoxon, Holm), matlab/d_1018_equivalence_test_gated_vs_chen.m (TOST with margin
still NaN, JZS BF, LMM metric ~ controller*shape*width + (1 + controller | subject)).
Plan (Claude, not confirmed): unit = participant; pre-specify one pair (a set chosen before this
question and its gaze-free version), a primary metric and equivalence margins; long tables per
trial x model and per event x model; per-participant paired test + TOST/CI for the gaze effect;
LMM metric ~ model*(shape + bandwidth + direction) + (1 + model | subject) + (1 | trial) for
conditions; delays only on events detected by both models, missed entries tested separately;
Holm across metrics. Selection bias: front sets were chosen on s10-18, so best-vs-best tests there
favor the larger (gaze) pool; s19-23 is the untouched check but small. No test run yet, on
purpose, so the pair and margins are fixed before results are seen.

### 2026-11-24 [finding] — 4-objective front without f6 (false switches as an objective): f1-f5, f1+f3+f5, f2+f3+f5
User asked for the 6-feature ablation front with false switches/min as a fourth objective,
without f6. Same CV table, limits (<= 2/min median, <= 7% missed entries) and ties (accuracy
0.001, delays 0.01 s, false switches 0.01/min). 31 sets without f6, 6 within the limits.
Front: f1-f5 (0.823, +0.5, -0.1, 1.83/min; 2/5 folds), f1+f3+f5 (0.812, +0.6, +0.1, 1.55;
4/5 folds, most stable), f2+f3+f5 (0.807, +0.7, 0.0, 1.56; 2/5). Unchanged with false-switch
ties at 0.1/min and with the relaxed 2.1/min limit (the f3+f4+f5 family at 2.07/min is dominated
by f1-f5). Off the front: f1+f2+f3+f5 (same as f1+f3+f5 but 1.82/min), f3+f5 (0.806, +0.7, 0.0,
1.61; beaten by f2+f3+f5 by 0.001 accuracy and 0.05/min), f1+f2+f3 (0.779, +0.7, +0.3, 1.55).
Reading (Claude): the three front sets differ by <= 0.016 accuracy, 0.2 s entering, 0.27/min;
f3+f5 (robot only) sits within noise-level margins of f1+f3+f5 and f2+f3+f5. Offline false
switches understate the robot (f1-f5 online s11: 12.1/min vs geometry).
Files: scratchpad feature_ablation_eval/pareto_four_objectives_no_f6.py (+_log.txt),
out/pareto_four_objectives_no_f6.csv.

### 2026-11-24 [action] — Trial-level dataset for the gaze-effect statistics (f1-f5 vs f3-f5, s10-18)
User plans trial-level statistics on s10-18 (IVs subject, shape, direction, bandwidth; DVs
accuracy, balanced accuracy, precision/recall (Fine), FPR, ROC-AUC, entry/exit delay, missed entry
rate, false switches/min) and asked for the CSV first. Built (scratchpad gaze_stats/
build_gaze_trial_dataset.py): out-of-fold logistic regression (5 subject folds, same protocol and
window table as the 6-feature ablation) for f1-f5 and f3-f5 (gaze features f1, f2 removed); one
row per trial x model (196 rows) and one per steady label change x model (3828 rows).
Window metrics at P(Fine) > 0.5 over all windows of a trial; delays = per-trial median over
measured events, plus a paired version over events measured by both models; missed rate =
missed / steady entries; false switches = unmatched debounced switches (count and per min).
Checks: reproduces the 6-feature table to <= 9e-16 (f1-f5 / f3-f5: accuracy 0.823 / 0.817,
false switches median 1.82 / 2.08, entering +0.5, leaving -0.1, missed entries 0.9% / 2.1%);
per-trial accuracy, balanced accuracy, precision, recall, FPR and AUC match sklearn to 1e-16.
Data facts: missed entries 9 vs 20 of 973 (90 and 86 of 98 trials have none); entries already
switched 1 s before the label change 85 vs 113 (exits 134 vs 163), excluded from delays and the
missed rate; false switches/min skewed (median 1.8, q75 9.0, max 25.9); Fine share by shape
0.27 (pear), 0.43-0.48 (ellipse), 0.65-0.67 (fine_gross); trials ~1.93 min; 5 trials (all pear)
have no entry measured by both models.
Files: scratchpad gaze_stats/out/gaze_trial_metrics_f1_f5_vs_f3_f5_s10_s18.csv,
gaze_label_change_events_f1_f5_vs_f3_f5_s10_s18.csv; build_gaze_trial_dataset_log.txt.

### 2026-11-24 [action] — Gaze-effect dataset copied to data/processed_data
User asked to copy both CSVs from scratchpad gaze_stats/out/ (byte-identical, checked with cmp):
data/processed_data/gaze_trial_metrics_f1_f5_vs_f3_f5_s10_s18.csv (196 rows) and
data/processed_data/gaze_label_change_events_f1_f5_vs_f3_f5_s10_s18.csv (3828 rows). The build
script (scratchpad gaze_stats/build_gaze_trial_dataset.py) still writes to the scratchpad, so a
rebuild needs a fresh copy. data/* is git-ignored.

### 2026-11-24 [action] — Gaze-effect CSVs in data/processed_data now numeric-coded; encoding key
User asked to encode the text columns as numbers. Scratchpad gaze_stats/encode_gaze_dataset.py
reads the text versions (scratchpad gaze_stats/out/) and overwrote both data/processed_data copies
(same names, same columns). Key (shape/bandwidth/direction = project code lists in
matlab/d_0929_performance_feature_extraction_all_trials.m): shape fine_gross 1, pear 2, ellipse 3;
bandwidth wide 1, narrow 2; direction clockwise 1, counter_clockwise 2; model f1-f5 1, f3-f5 2;
gaze_features with 1, without 0; kind (events) entry 1, exit 2; status (events) measured 1,
missed 2, already_switched 3; measured_by_all_models true 1, false 0; trial_id = subject*1000 +
shape*100 + bandwidth*10 + direction (e.g. 10322 = s10 ellipse narrow counter_clockwise); cv_fold
unchanged (0 = s10+s11, 1 = s12+s13, 2 = s14+s15, 3 = s16+s17, 4 = s18). Check: decoding gives
back the text versions exactly; all other columns identical; no text columns left.

### 2026-11-24 [finding] — Accuracy with vs without gaze (f1-f5 vs f3-f5), per-subject paired test: not significant
User asked for a very simple MATLAB script (wrote it at the user's explicit request, waiving the
draft-first rule this time): matlab/d_1124_accuracy_with_vs_without_gaze_by_subject.m, mean
accuracy per subject per model from data/processed_data/gaze_trial_metrics_f1_f5_vs_f3_f5_s10_s18.csv,
signrank + paired ttest, one figure. Same computation in Python (scipy, exact Wilcoxon) as a check
before the user runs it: higher with gaze in 5 of 9 subjects; mean difference +0.0061 (median
+0.0092), 95% CI [-0.0029, +0.0152]; Wilcoxon p = 0.2031; paired t-test p = 0.1582. Per subject
(with - without): s10 +0.012, s11 +0.015, s12 +0.009, s13 -0.002, s14 -0.008, s15 -0.001,
s16 +0.017, s17 -0.010, s18 +0.023.
Reading (Claude): no detectable accuracy effect of the gaze features at the subject level; the CI
allows up to about +0.015 accuracy and excludes large effects in either direction; n = 9.

### 2026-11-24 [finding] — False switches with vs without gaze (f1-f5 vs f3-f5), per-subject paired test: not significant
New script matlab/d_1124_metric_with_vs_without_gaze_by_subject.m (same as the accuracy script
with a metric_name setting; any column of the gaze trial CSV). Python check (scipy exact
Wilcoxon), mean false_switches_per_min per subject: lower with gaze in 6 of 9 subjects; mean
difference -0.555/min (median -0.518), 95% CI [-1.233, +0.122]; Wilcoxon p = 0.1289; paired t
p = 0.0955. Per subject (with - without): s10 -0.518, s11 -1.460, s12 -2.193, s13 +0.132,
s14 +0.086, s15 +0.746, s16 -0.648, s17 -0.321, s18 -0.820. Totals 1067 vs 1174 false switches
(-9%); trial level lower with gaze in 44, higher in 27, equal in 27 of 98.
Reading (Claude): a consistent-looking reduction that n = 9 cannot separate from noise; the CI
allows anything from about -1.2/min to +0.1/min. Not Holm-corrected (2 metrics tested so far).

### 2026-11-24 [finding] — Non-overlapping windows not adopted: the result depends on which tenth of the windows is kept
User asked to switch the gaze dataset to zero-overlap windows (after asking why duration x 60 is not
the window count: windows start every 0.1 s, so n_windows = duration_min x 600). Checked first
(no CSV changed): keeping every 10th window (10 possible offsets) gives subject-level accuracy
tests (f1-f5 vs f3-f5) with Wilcoxon p 0.039-0.910 when scored on non-overlapping windows from
the current models, and 0.039-0.652 when also trained on them (8k vs 80k training windows per
fold); higher with gaze in 3-7 of 9 subjects; mean +0.002 to +0.011. All windows (current):
p 0.203, mean +0.0061. Reading (Claude): overlap does not bias the subject-level test (the 9
subject means are the samples, not windows); dropping 90% of windows makes the result hinge on an
arbitrary offset. Delays/false switches also need the 0.1 s step (1 s resolution, 0.3 s debounce,
evaluate_trial requires consecutive window indices), and the robot updates P every 0.1 s.

### 2026-11-24 [action] — Gaze-effect dataset on non-overlapping 1 s windows (user's decision)
User chose non-overlapping 1 s windows for the statistics after the offset-sensitivity check.
Scratchpad gaze_stats/build_gaze_trial_dataset_step_1s.py: every 10th window of each trial from
its first (rule fixed before results), window_index renumbered, window_end_s = seconds since the
trial's first kept window (exact grid; change_time_s in the event file uses it), scorer
window_step_s = 1.0, hold_s 0.3 unchanged (so a single 1 s window on the new side counts as a
switch), look-back/ahead 1/2 s (delays in whole seconds, -1 to +2). Models trained and scored on
the kept windows (11275 of 112523). Outputs (numeric codes, same columns and key):
data/processed_data/gaze_trial_metrics_f1_f5_vs_f3_f5_s10_s18_step_1s.csv (196 rows) and
gaze_label_change_events_f1_f5_vs_f3_f5_s10_s18_step_1s.csv (3194 rows); 0.1 s files kept.
build_gaze_trial_dataset.py now fills event counts of trials without events with 0 (0.1 s
outputs byte-identical). Checks: duration_min x 60 = n_windows in every row; window metrics match
sklearn (1e-16); encoded copies decode to the text versions. s14_ellipse_wide_clockwise has no
steady label change at 1 s; s14_pear_wide_counter_clockwise has no entry.
Expected subject-level results (Python, exact Wilcoxon): accuracy higher with gaze in 5 of 9,
mean +0.0044, CI [-0.0074, +0.0163], Wilcoxon p 0.4961, t p 0.4127; false switches/min higher in
5 of 9, mean +0.120, CI [-0.506, +0.745], Wilcoxon p 0.7344, t p 0.6705 (no debounce at 1 s, so
not comparable with the 0.1 s rates). matlab/d_1124_metric_with_vs_without_gaze_by_subject.m
read_csv now points to the step_1s file.

### 2026-11-24 [finding] — All 10 metrics, with vs without gaze, 1 s windows, per-subject Wilcoxon: none survive Holm
matlab/d_1124_metric_with_vs_without_gaze_by_subject.m rewritten at the user's request: one
2-line block per metric (no metric loop), per-subject means via groupsummary "mean" (skips NaN,
MathWorks doc), signrank on the differences, one printed line per metric, figure removed.
Python check (pandas means, scipy exact Wilcoxon), with - without, step_1s file: accuracy +0.0044
p 0.496; balanced accuracy +0.0118 p 0.074; precision +0.0040 p 0.570; recall +0.0334 p 0.027;
FPR +0.0098 p 0.250; ROC-AUC +0.0096 p 0.020; entry delay (paired) -0.068 s p 0.359; exit delay
(paired) +0.055 s p 0.156 (3 zero differences); missed entry rate -0.017 p 0.250 (6 zeros); false
switches/min +0.120 p 0.734. Holm over the 10: smallest adjusted p = 0.20 (ROC-AUC), so none
significant; unadjusted, recall and AUC are higher with gaze in nearly all subjects.

### 2026-11-24 [finding] — All 130 Gated/Chen test trials turn clockwise; the s19-23 feature table mislabels 13 Chen trials as counter-clockwise
Checked (read-only) for the Gated vs Chen statistics: data/trial_manifest.csv lists all 130
trials (s11, s14-23; 6 Chen + 6 Gated per subject, s19 4 Chen; one per shape x bandwidth) as
clockwise, and the signed area of every raw TCP path (coppeliasim x/y) has the same sign, so all
130 turn the same way. The test feature table (full_bank_eval/out/features_test_subjects_chen_
full_bank_..._hostclock.csv, same 28 s19-23 Chen trials) labels s22 (6), s23 (6) and one s20
trial counter_clockwise, which the trajectories contradict (they turn like their own Gated
trials). Correction to the 2026-11-23 [open] statistics entry: s19-23 direction is NOT
confounded with participant; those labels are wrong. Direction is only a trial key in the
scoring, so no computed metric changes. Source of the wrong labels not traced.
Consequence: Gated vs Chen has no direction factor (all clockwise) and no direction confound.

### 2026-11-24 [open] — Adding the test sessions to the gaze-effect dataset: three blockers flagged
User asked to add raw_data/test_subjects (s11, s14-23, Chen + Gated) to the s10-18 gaze-effect
trial dataset and recompute. Flagged before building: (1) no test trial has hand labels
(2026-11-05, 2026-11-17 entries), so every DV would need the geometric fine area as reference,
which inflates false switches (11.2 vs 3.6/min vs geometry where hand labels give 1.6 vs 1.55,
2026-11-13); (2) s11 and s14-18 have no test-day calibration, only training-day clockwise and
counter-clockwise ones (2026-11-12 entry; calibrations folder checked), so their gaze features
f1/f2 are ambiguous; (3) Gated trials ran a classifier-driven damping, so their robot features
depend on the old model (closed loop). Also: repeat subjects add trials, not subjects (n goes
9 -> 14 only through s19-23); they must stay in their s10-18 CV fold; s19-23 alone (n = 5)
cannot reach p < 0.05 with the exact Wilcoxon test (minimum 0.0625). Awaiting user's choice.

### 2026-11-24 [action] — Gaze-effect dataset with the Chen test sessions, geometry reference, 1 s steps
User's choices: geometry reference for every trial, s11/s14-18 test sessions included with their
clockwise training-day calibration, Chen arm only. Scratchpad gaze_stats/build_gaze_trial_dataset_
with_test_sessions_step_1s.py -> processed_data/gaze_{trial_metrics,label_change_events}_f1_f5_vs_
f3_f5_s10_s23_chen_geometry_step_1s.csv (numeric codes; new column session: training 1, testing 2;
trial_id = session*100000 + subject*1000 + shape*100 + bandwidth*10 + direction). 161 trials
(98 training + 63 test) x 2 models, 14 subjects. Skipped: s15 narrow pear (no calibration at all),
s19 narrow ellipse/fine_gross (no recording). s11 wide ellipse has no clockwise calibration, so it
used the counter-clockwise one. Test-trial direction set to clockwise (trajectories); the old
s19-23 table took direction from the calibration file name, which is the source of the 13 wrong
labels in the 2026-11-24 [finding]. Models train on s10-18 hand labels only (test rows never
train); s19-23 predicted by a model on all s10-18 (cv_fold 5). Checks: s19-23 features equal the
earlier build (15,418 windows); training-session predictions equal the s10-18 step_1s dataset
(accuracy diff <= 1e-16); hand vs geometry agreement 0.872 on training windows; rerun byte-identical.

### 2026-11-24 [finding] — With the test sessions (n = 14, geometry reference) only Fine recall differs
Python preview of the per-subject Wilcoxon test (means over both sessions; p for rows with zero
differences is the normal approximation, MATLAB's exact test may differ). With - without gaze:
recall +0.027, 12/14 higher, p 0.0017, Holm 0.017 (the only one under 0.05 after Holm); missed
entry rate -0.015, 0 higher / 6 zero, p 0.012, Holm 0.11; accuracy +0.004 p 0.54; balanced accuracy
+0.007 p 0.30; precision -0.001 p 1.0; FPR +0.013 p 0.12; ROC-AUC +0.006 p 0.17; entry delay -0.000 s
p 0.93; exit delay +0.025 s p 0.33; false switches +0.07/min p 0.81. Test sessions alone (n = 11):
recall 11/11 higher, Holm 0.010. Interpretation: recall and FPR both rise while AUC does not
change significantly, which fits a shift toward calling Fine more often more than better
separation; not tested. Reference matters: s10-18 against geometry gives ROC-AUC p 0.055 where
hand labels gave 0.020.

### 2026-11-24 [action] — Window-level f1-f5 feature dataset (IVs + label, DVs = the 5 features)
User asked for a window-level dataset: IVs as before + label, DVs = f1-f5. Assumed (stated to
user): same 161 trials and non-overlapping 1 s windows as the s10-23 Chen gaze-effect dataset;
both label definitions as columns (label_hand for the s10-18 training sessions, empty for test
sessions; label_geometry for all), each with its window-purity flag (stage-1 window_is_pure).
Scratchpad gaze_stats/build_feature_window_dataset_step_1s.py -> processed_data/feature_windows_
f1_f5_s10_s23_chen_step_1s.csv (14,760 windows: 11,275 training-session, 3,485 test-session;
codes as the gaze datasets, label Fine 1 / Gross 2, pure 1/0). The s10-18 geometric labels come
from rebuilding the 98 trials through stage 1 with the label patched to fine_mask_fun (out/window_
table_training_sessions_geometry.pkl). Checks: rebuilt features equal the hand-label table in all
112,523 windows; windows, features and both labels equal the classifier dataset's step_1s table;
coded file decodes back. NaN: std_curvature 16, heading rate 121. Skew: p90 distance 3.3, std
curvature 2.9, heading rate 1.8. Median within-trial lag-1 autocorrelation at 1 s: 0.17-0.48 for
f1, f2, f3, f5, ~0 for f4, 0.68 for the label, so windows are not independent observations;
advised subject-level aggregation or mixed models with subject and trial random effects.

### 2026-11-24 [finding] — Feature selection from the user's 72-feature list: nested forward selection picks 8; the 7 new features add nothing
User asked which method to use to pick the best features from a 72-feature list (19 gaze, 29 robot, 24 joint;
7 "New", 9 with a dagger) and to run it. Dagger = RESTORED_9 in the user's classifier_feature_bank_additions.py
(55 retained + 9 restored + 7 new + robot_DSJ = 72). Method (Claude's choice): greedy forward selection with
the project LR (kit.fit_predict: all-window rule, balanced, median impute, standardize, 5 subject folds);
criterion = out-of-fold mean |P(Fine) - hand label| over all windows (= mean damping-bound error / Fine-Gross
gap, bounds blend linearly in P); size = smallest step within one paired SE (across subjects) of the path
minimum; nested in the 5 subject folds (outer = honest estimate); final run on all s10-18; one look at s19-23
Chen vs geometry. Pool: 2026-11-19 rules + f6 (2026-11-23 ruling); the two new RMS tangential/normal TCP
accelerations counted as TCP kinematic levels; 72 -> 37 (TCP level 9, position/force 8, sparse or > 5% missing
6, damping-confounded 5, duplicates 3, logging artifacts 2, f6 1, near-duplicate of excluded 1).
New features: the user's unit tests pass 7/7 against the project bank; computed in memory on the same stage-1
windows (all 112,523 s10-18 and 15,418 s19-23 windows matched). Fixation duration missing 86%, saccade
amplitude 31% (out by the 5% rule); fixation time fraction 0 in 82% of windows, while the bank's low-speed
fraction at the same 0.05 m/s threshold has median 0.47 (additions use raw sample-to-sample speed and >= 0.1 s
runs; Claude's inference: noise splits runs). Single-feature CV MAE 0.50 / 0.495 / 0.50 (fixation fraction /
lateral offset / speed lag) = chance; added after the chosen 8: 0.2013-0.2015 vs 0.2014.
Result (identical with and without the new features): robot_path_efficiency, f4, robot_speed_lag1_
autocorrelation, f1, f5, joint_fraction_gaze_ahead, f2, robot_power_law_exponent (CV MAE 0.286 -> 0.201; f3
not picked; 6 of 8 in the 2026-11-19 front set #15). Outer picks 7-11 features; 5/5: path efficiency, f4,
speed lag-1, f5; 4/5: power-law exponent, f1, fraction gaze ahead; 3/5: f2. Nested CV: MAE 0.208 (0.206
without new), accuracy 0.856, AUC 0.925, enter +0.4, leave 0.0, missed 1.1%, false switches 2.07/min; f1-f5
CV 0.247 / 0.823 / 0.914 / +0.5 / -0.1 / 0.9% / 1.83; MAE lower in 9/9 subjects. s19-23 vs geometry, 8 vs
f1-f5: MAE 0.275 vs 0.314, accuracy 0.773 vs 0.742, AUC 0.897 vs 0.843, enter +0.6 vs +0.5, leave -0.05 vs
-0.15, false switches 10.5 vs 11.1/min.
Caveats: f1-f5 CV is not nested (also chosen on s10-18, so the comparison favors f1-f5); 2.07/min median
false switches is just over the 2/min limit; f4/f5 kept (online false switches, s11 Nov 13); robot_path_
efficiency |r| 0.87 with the excluded f6 (check the top/bottom P gap); medians on a 0.1 s grid.
Files: scratchpad feature_selection_72/ (select_features_nested_forward.py, compute_new_features.py,
user_list_72.txt, additions/ = copies of the user's two files, *_log.txt; out/feature_selection_72_{pool,
paths,results}.csv = run without the new features, out/feature_selection_72_with_new_{pool,paths,candidates,
results}.csv, new_features_s10_s18.pkl, new_features_s19_s23_chen.pkl).

### 2026-11-24 [finding] — Four-objective NSGA-II over the full 72-feature bank: the front is built on rule-excluded features
User asked for an optimization on the full 72-feature bank for accuracy vs false switches vs fine-enter and
fine-exit delay, and to save the figure. Claude's stated defaults: no exclusion rules (front sets using
rule-excluded features marked), 4 angular-speed features dropped as constant (68 candidates; 28 of them
excluded under the project rules); NSGA-II (Deb et al. 2002) over sets of <= 10 features, population 100, 60
generations, seed 42; each set scored as every earlier result (kit.fit_predict all-window rule, 5 subject folds,
kit.score, lag 0); objectives accuracy, mean false switches/min, mean enter delay, mean exit delay (means: the
median delays tie on the 0.1 s grid); limits as before (median false switches <= 2/min, missed entries <= 7%);
front over every scored set, ties accuracy 0.001 / switches 0.01 / delays 0.01 s; stability = front with each
subject fold left out; s19-23 check for the highlighted sets. Smoke test reproduced all 6, f1-f5, paper 4,
f1+f3+f5 (CV and s19-23) exactly.
Result: 6,070 sets (4,486 within the limits); front 266, of which 3 keep the rules (front of the rule-compliant
sets alone: 30); 125 front sets are on the front in >= 3 of 5 fold-left-out scorings. Not converged: front
229 -> 246 -> 266 over the last 10 generations; 125 of 266 front sets sit at the 10-feature cap. Most frequent
on the front: robot_position_bcea_68 212, robot_mean_speed 163, robot_mean_power 158, f6 155,
robot_mean_force_magnitude 154, robot_path_efficiency 154, gaze_gaze_dispersion_rms 131. Best per objective,
whole front vs rule-compliant front: accuracy 0.865 vs 0.849; mean false switches 1.30 vs 1.53/min; mean enter
0.310 vs 0.442 s; mean exit -0.088 vs -0.081 s. Highlighted (CV acc / switches mean (median) / enter / exit /
folds; s19-23 acc / switches): best accuracy = earliest enter (8: dispersion RMS, position BCEA, path efficiency,
f6, speed lag-1, f4, f5, fraction gaze ahead) 0.865 / 4.86 (1.57) / 0.31 / 0.02 / 3; 0.782 / 13.7. Fewest false
switches (7: low-speed fraction, BCEA, f6, force, power, new RMS tangential acceleration, gaze/TCP speed ratio)
0.818 / 1.30 (0.54) / 0.85 / 0.20 / 2; 0.759 / 4.7. Earliest exit (f1-f5 + joint gaze-TCP distance at high
force) 0.823 / 5.79 / 0.45 / -0.09 / 0; 0.741. Compromise (min distance to the ideal point, objectives scaled
over the front; 10: dispersion RMS, f1, BCEA, mean speed, std speed, f6, high-speed events, force, power, f5)
0.859 / 2.62 (1.04) / 0.49 / 0.09 / 5; 0.769 / 9.0. Compromise within rules (9: mean gaze speed, f2, path
efficiency, f3, f4, f5, velocity cosine similarity, gaze-TCP distance x curvature correlation, fraction gaze
ahead) 0.848 / 4.34 (1.56) / 0.44 / -0.03 / 1; 0.768 / 9.5. References: f1-f5 on the front (exit corner;
s19-23 0.742 / 11.0); chosen 8 outside the limits (median 2.07/min); all 6 beaten by 23, paper 4 by 9,
f1+f3+f5 by 82 front sets.
Reading (Claude, inference): dropping the rules buys ~+0.016 accuracy, ~0.13 s earlier mean entering and the
most stable compromise, through position-dispersion and force/power/speed-level features, i.e. the shape/
location and damping-coupled signals the rules exist for; Gated closed-loop transfer is doubtful. Caveats:
selection bias (6,070 sets on the same folds), not converged, 2-D projections of a 4-D front.
Files: scratchpad feature_selection_72/ (pareto_search_72.py, plot_pareto_72.py, pareto_search_72_log.txt;
out/pareto_72_{window_table.pkl, scored_sets.csv, scored_sets_per_fold.csv, confirm_s19_s23_chen.csv});
figures data/images/figures/plot_pareto_72/pareto_72_{accuracy_vs_enter_delay,false_switches_vs_exit_delay}_
logistic_regression_s10_s18.png.

### 2026-11-25 [finding] — f1 and the rule-compliant compromise: never removed, never tried; adding it changes nothing measurable
User asked why f1 was removed from the 9-feature rule-compliant compromise. Nothing removed it: NSGA-II only
picks among the sets it scored, and it never scored that set with f1 or any one-for-one swap with f1. Only 108
of the 6,070 scored sets were rule-compliant (40 rule-compliant candidates); f1 is in 9 of the 30
rule-compliant front sets (the best of them is 4th by distance to the ideal point).
Check (CV, same protocol, 11 sets scored now, printed only): 9 + f1 (= f1-f5 + mean gaze speed, robot path
efficiency, velocity cosine similarity, gaze-TCP distance x curvature correlation, fraction gaze ahead) acc
0.849 vs 0.848, false switches 4.25 vs 4.34/min (median 1.55 both), enter 0.433 vs 0.442 s, exit -0.021 vs
-0.031 s; on the rule-compliant front. f1 in place of one member: within 0.002 acc / 0.3 per min / 0.04 s for
6 of 9 members; in place of robot path efficiency or f5 the median false switches exceed the limit (2.07/min);
in place of f4 acc 0.828, enter 0.62 s, exit +0.15 s. With the 11 added, the rule-compliant front grows
30 -> 34, the compromise pick moves to "f1 in place of fraction gaze ahead" (acc 0.850, 4.08/min, enter
0.48 s, exit -0.03 s) and the original 9 drops off that front (beaten on the rounded objectives).
Spearman rho of f1 with set members: robot path efficiency +0.57, f3 -0.62, velocity cosine similarity +0.58,
f5 -0.38, the rest |rho| <= 0.25.
Reading (Claude, inference): f1 is neither harmful nor needed once path efficiency, f3 and velocity cosine
similarity are in; the differences look like ties (not tested). The rule-compliant space was barely sampled, so
the "compromise within rules" is one of many near-equivalent sets, not an established best; claiming a best
rule-compliant set needs a search restricted to the 40 rule-compliant features.
Files: none (ad-hoc run of pareto_search_72.evaluate on scratchpad out/pareto_72_window_table.pkl).

### 2026-11-25 [finding] — Best compromise from the user's family-screened bank, and removing its gaze features
User gave a definition-based family screen (feature_bank_family_retained.csv: 56 features; its
classifier_feature_bank_family_screened.py = scripts/classifier_feature_bank.py plus a name filter, nothing else)
and asked for the best-compromise set, then a statistical test of removing the gaze features. Claude's stated
assumptions: project exclusion rules on top (31 of 56 pass: 10 gaze, 9 robot incl. DSJ, 12 joint; the 25
excluded are force, power, TCP speed level, position BCEA, recording quality, tracking error, 4 constant
angular-speed); "without gaze" = drop gaze_ and joint_ columns. Flagged: the screen drops robot_path_efficiency
(Spearman -0.64 with f5, not a duplicate; the most frequent feature on the earlier rule-compliant front) and keeps
two measured duplicates (gaze_mean_relative_speed r 1.00 with mean gaze speed; robot_std_curvature_dot 0.97 with f3).
Search (pareto_search_family.py): NSGA-II as pareto_search_72.py (<= 10 features, population 100, 60 generations,
seed 42, same objectives, limits, ties), then all 511 robot-only sets and one-step neighbors of the compromise
(moved in rounds 1-2, stayed in round 3). 7,175 sets, 3,106 within the limits, front 199 (1 robot-only, 80 at the
cap; 183 -> 212 over generations 40-60, not converged). Closest to the ideal point: 9 features (f1, gaze low-speed
events, f2, f3, std curvature dot, power-law exponent, f5, mean lookahead distance, lookahead distance/speed) acc
0.824, false switches 3.98/min (median 1.57), enter 0.53 s, exit +0.13 s, but on the front in 0 of 5 fold-left-out
scorings. Picked instead (post-hoc rule, stated to user): closest to the ideal among the 4 front sets stable in
5/5: f1, gaze speed lag-1 autocorrelation, f2, robot speed lag-1 autocorrelation, f3, power-law R2, f5, velocity
cosine similarity, mean lookahead distance: acc 0.829, 4.06/min (1.56), enter 0.495 s, exit +0.189 s, missed 1.2%.
f1-f5 0.823 / 5.73 (1.83) / 0.456 / -0.079, not on the front. The pick without its gaze features (4 robot):
0.813 / 4.81 (1.55) / 0.612 / +0.115. Robot-only by the same rule = the same 4 with std curvature dot for f3:
0.815 / 4.70 (1.55) / 0.584 / +0.123.
Gaze test: gaze_stats/build_gaze_trial_dataset_family_step_1s.py, protocol of the 2026-11-24 gaze-effect dataset
(1 s steps, geometry reference, s10-23 Chen, 161 trials x 2 models); it reproduces the f1-f5 vs f3-f5 dataset
exactly (plain and coded). Python preview of d_1124 (per-subject means, Wilcoxon, Holm over the 10 metrics), with
- without gaze. Test sessions (n 11, never used in the selection): accuracy +0.011 (9/11 higher) p 0.12, balanced
accuracy +0.015 p 0.12, ROC-AUC +0.012 p 0.10, recall +0.037 p 0.083, entry delay -0.15 s p 0.25, exit delay
+0.13 s p 0.13, missed entries -0.030 p 0.22, false switches +0.48/min p 0.21; every Holm p >= 0.83. Training
sessions (n 9, used in the selection): balanced accuracy +0.021 (9/9) p 0.004, Holm 0.039, the only one under 0.05.
Both (n 14): raw p < 0.05 for accuracy, balanced accuracy, ROC-AUC and false switches (+0.62/min with gaze); none
after Holm (smallest 0.20). Against the robot-only set: same picture (test exit +0.19 s, p 0.016, Holm 0.16).
Fact: at 0.1 s steps (selection CV) gaze had fewer false switches (4.06 vs 4.81/min), at 1 s steps more;
evaluate_switch_delay.py's 0.3 s debounce checks samples in [t, t + 0.3 s), so at 1 s steps every single-window
crossing counts (read in code). Why gaze adds crossings at 1 s steps: not tested.
Files: scratchpad feature_selection_72/ (family_screen/ = the user's 3 files unchanged; pareto_search_family.py,
smoke_pareto_search_family.py, compute_family_test_session_features.py + logs; out/pareto_family_{window_table.pkl,
scored_sets.csv, scored_sets_per_fold.csv}, out/family_features_test_sessions_chen.pkl); gaze_stats/
(build_gaze_trial_dataset_family_step_1s.py, smoke_build_gaze_trial_dataset_family.py,
preview_gaze_effect_wilcoxon.py + logs; out/ and out/coded/ gaze_{trial_metrics,label_change_events}_family_
compromise_vs_{without_gaze,robot_only}_s10_s23_chen_geometry_step_1s.csv). Nothing written to the project.

### 2026-11-25 [finding] — The family-screen 9-feature pick was chosen at lead 0; at a 1 s lead it fails the false-switch limit
User asked whether the 9 features were picked at zero lead and whether 1 s ahead would differ. Fact: the search
trained on the hand label at the window end (label_lead_s 0, target_near_change at lead 0) and scored against the
current label. Check (printed only): same 9 retrained on y_{i+k} (kit.add_lead_target, rule "lead", 5 subject
folds, scored vs y_i), k = 0 / 5 / 10 (0 / 0.5 / 1 s; training labels changed 0 / 8.9 / 22.9%). Accuracy, false
switches mean (median)/min, enter / exit mean [s]:
- pick (9): 0.829, 4.06 (1.56), 0.50 / +0.19 -> 0.816, 5.64 (2.59), 0.43 / +0.09 -> 0.758, 8.61 (5.45), 0.29 / +0.02.
- its 4 robot features: 0.813, 4.81 (1.55), 0.61 / +0.12 -> 0.806, 5.68 (2.07), 0.62 / +0.04 -> 0.800, 5.44 (2.07),
  0.65 / +0.02.
- f1-f5: 0.823, 5.73 (1.83), 0.46 / -0.08 -> 0.808, 11.74 (8.59), 0.14 / -0.26 -> 0.764, 19.92 (18.90), -0.10 / -0.44
  (matches the 2026-11-16 k = 10 row).
Reading (Claude): with a lead, the gaze features buy earlier entering (pick 0.29 s vs its robot part 0.65 s at 1 s;
the robot part does not get earlier) at the cost of accuracy and false switches; at 0.5 and 1 s the pick breaks the
2/min median limit, so a search at a 1 s lead would choose a different set (which one: not run). Kept labels reach
lead - 0.2 s ahead (0.2 s drop read at the shifted target, 2026-11-16).

### 2026-11-25 [action] — Window datasets of the 9-feature pick, s10-18, hand and geometry labels, 1 s steps
User confirmed: the family-screen 9 features, s10-18 training trials, non-overlapping 1 s windows, data/processed_data;
two files, one per label. Assumptions stated and not objected to: label at the window end (lead 0), the 98 complete
Chen trials, the same windows in both files (geometry rebuild's 1 extra window dropped), every window kept with
near_change (label change within 0.2 s of the window end) and pure (one label, no sample within 0.5 s after a change)
flags from that file's label, raw features (no imputation/scaling), codes as the gaze datasets (label Fine 1 / Gross 2;
flags 1/0; trial_id = subject*1000 + shape*100 + bandwidth*10 + direction, no session term).
Scratchpad gaze_stats/build_feature_window_dataset_family9_step_1s.py -> data/processed_data/
feature_windows_family9_s10_s18_chen_{hand,geometry}_step_1s.csv (coded; text copies in gaze_stats/out/). Features from
features_all_{train,test}_W_1s_step_0p1s_lead_0s_hostclock.csv; geometric labels from out/window_table_training_
sessions_geometry.pkl (2026-11-24 rebuild). 11,275 windows, 98 trials, 9 subjects each; hand Fine 0.463 / near change
0.102 / pure 0.620; geometry 0.452 / 0.076 / 0.721. Missing: robot speed lag-1 6, f3 11, power-law R2 12, f5 59,
velocity cosine 7, lookahead distance 12. Check vs feature_windows_f1_f5_s10_s23_chen_step_1s.csv training rows: same
windows, window_end_s, both labels and purity flags, f1, f2, f3, f5 equal in 100%.

### 2026-11-25 [finding] — 0.1 s vs 1 s window steps for statistics on the 9-feature windows
User asked whether 0.1 s steps instead of non-overlapping windows change the planned statistics. Median within-trial
lag-1 autocorrelation, 0.1 s vs 1 s step (s10-18, hand labels): the 9 features 0.78-0.98 vs 0.03-0.47 (f3 0.97 vs
0.47, lookahead distance 0.98 vs 0.42, power-law R2 0.91 vs 0.03), label 0.95 vs 0.46. Per-subject Fine - Gross mean
differences (in SD units) agree between the two steps: r 0.999 over 9 subjects x 9 features, median gap 0.017 SD
(max 0.087), same sign in 80 of 81 pairs. Advice given: window-level tests that treat windows as independent are
invalid at 0.1 s and still optimistic at 1 s; subject- (or trial-) level aggregation gives the same result at either
step; mixed models need the 1 s windows plus an autocorrelation term or trial aggregation; 0.1 s is needed only for
classifier switching metrics (the 0.3 s debounce acts only at 0.1 s steps).

### 2026-11-25 [action] — Figure of the geometric Fine/Gross rule on the three shapes
User asked to verify the geometric labeling. Scratchpad geometry_labels/plot_geometry_fine_gross_labels.py ->
data/images/figures/plot_geometry_fine_gross_labels/geometry_fine_gross_rule_tcp_paths_s10_s18_chen.png: TCP paths of
the 98 s10-18 Chen trials (every 50th robot sample, CoppeliaSim x-y), colored by fine_area (the function that made
the geometric labels, = fine_mask_fun.m), threshold lines. Seen: ellipse Fine = both wavy ends (x > 0.08 or
< -0.11; thresholds symmetric about the ellipse center near x = -0.015), 49% of samples; pear Fine = the small loop
and the neck (x > 0.06), 35%, and the line also catches the rightmost edge of the big circle next to the neck;
fine_gross Fine = the wavy right side (x > 0.06), 49%. One off-track spike at the ellipse top middle (labeled Gross).

### 2026-11-25 [decision] — fine_gross geometric fine area now includes the upper-left and lower-left corners (3 cm)
User asked to count the fine_gross shape's upper-left and lower-left corners as Fine and to change fine_mask_fun.
Evidence shown before the change: the hand labels call these corners Fine in 93 / 87 / 77% of samples within
2 / 3 / 4 cm, versus 15-22% on the rest of the left/top/bottom path. User chose 3 cm and "update all + regenerate".
Rule (CoppeliaSim frame; track centerlines left x -0.093, top y -0.562, bottom y -0.745 m): fine_gross Fine if
x > 0.06 or (x < -0.063 and (y > -0.592 or y < -0.715)); pear (x > 0.06) and ellipse (x > 0.08 or < -0.11) unchanged.
Code: matlab/functions/fine_mask_fun.m -> fine_mask_fun(x_m, y_m, shape_index); callers updated:
d_0929_performance_feature_extraction_all_trials.m (2 calls), d_0929_test_performance_feature_functions.m (new
corner tests), d_1019_feature_timing_at_regime_change.m, d_1019_plot_one_trial_features.m,
d_1029_plot_damping_vs_position_chen_vs_gated.m (its call line only; the file has the user's other uncommitted
edits). MATLAB not run. Python copies now fine_area(x_m, y_m, shape): scratchpad train_5feat/
build_test_session_features.py, early_signals/label_consistency_check.py (add_geometry reads coppeliasim_y_m),
full_bank_eval/build_test_session_full_bank.py. Older scratchpad scripts with their own copies (cluster_eval,
delay_budget_eval, gated_p_fine_labels, s11/s14 evals, direction_bias, feature_ablation_eval) keep the x-only rule.
Regenerated (old versions kept in scratchpad geometry_labels/old_rule_backup/): processed_data
feature_windows_family9_s10_s18_chen_{hand,geometry}_step_1s.csv (hand byte-identical; geometry: 519 windows Gross ->
Fine, all fine_gross; Fine 0.452 -> 0.498, near change 0.076 -> 0.104, pure 0.721 -> 0.628),
feature_windows_f1_f5_s10_s23_chen_step_1s.csv (652 geometry labels Gross -> Fine, 519 training + 133 test, all
fine_gross; all else identical), gaze_{trial_metrics,label_change_events}_f1_f5_vs_f3_f5_s10_s23_chen_geometry_
step_1s.csv (the 108 fine_gross trial rows of 322 changed; events 4,208 -> 4,266); the scratchpad family-compromise
gaze datasets; figure data/images/figures/plot_geometry_fine_gross_labels_verification/ (the user renamed that
folder; the script now writes there). Hand vs geometry agreement (family9 windows): fine_gross 0.803 -> 0.910, all
0.872 -> 0.908; ellipse 0.913 and pear 0.902 unchanged.
Effect on the gaze tests (Python preview of d_1124, Holm over 10 metrics): f1-f5 vs f3-f5, both sessions (n 14):
recall +0.030 (12/14 higher), Holm 0.006 (was 0.017), still the only one under 0.05; test sessions (n 11): recall
11/11, Holm 0.010 (unchanged). Family compromise vs without gaze, test sessions: accuracy +0.019 (was +0.011)
p 0.057, balanced accuracy +0.022 p 0.032, nothing after Holm (smallest 0.32); training sessions: none under 0.05
after Holm (balanced accuracy was 0.039).

### 2026-11-25 [action] — d_1030: moving average before the diff figure
User asked: in matlab/d_1030_plot_metric_vs_time_chen_vs_gated.m, low-pass (moving average) before diff in the
second figure. Added setting moving_average_window_s = 0.1 (window = round(0.1 / dt_common_s) = 50 samples at
500 Hz); figure 2 now plots diff(movmean(...)) against t_common_s(2:end) (was against the sample index under a
time label), y label "Delta <metric> per step", the window in the title, one legend per subplot (the old legend
gave the Gated line the "Chen" entry; figure 1 still has that legend). MATLAB not run.

### 2026-11-25 [finding] — Damping chatter: the applied damping sits at the 300 N s/m/s slew limit most of the time
User asked for controller changes that improve smoothness vs Chen. Check on the paper test trials (data/raw_data/
test_subjects, 64 Chen / 66 Gated, mean of subject means): share of 500 Hz samples where bd_applied moves at >= 95%
of the slew limit: Chen 0.67, Gated 0.41; damping travel 243 vs 195 N s/m per s (as 2026-11-14). P(Fine) changes at
8.9 updates/s, median step 0.012, 6.4% of steps > 0.2 (~0.6 per s). Reading (Claude): the force->damping law (slope
19 N s/m per N over 1-11 N) chases force fluctuations that the force filter (force_lpf_alpha 0.2 at 500 Hz, ~18 Hz
cutoff) passes, so damping ramps at the limit; jerk from a damping change ~ v * dB/dt / M. Suggested (untested):
gate-only (hysteresis + smooth ramp on P, speed-scheduled gate rate, gross upper bound 125-150, look-ahead features)
and shared-law changes for both arms (slow |F| filter for eq. 7, second-order filter instead of the slew limit,
heavier virtual mass); screen offline by replaying logged force through the admittance model.

### 2026-11-25 [action] — Smoothness pilot switches added to the Gated controller (s14 pilot)
User chose: gate-only changes (Chen untouched), plus the second-order damping filter, as switches on the current
branch, off by default. scripts/ur5e_gaze_assisted_chen_vac_2d.py (user's uncommitted s14 edits kept): new User
Settings gate_dead_band (play operator on P(Fine), rescaled to [0, 1]; pilot 0.2), gate_jerk_budget_m_s3 (gate moves
at most budget * M / (|v| * gap) per s, gap = larger Fine-Gross bound difference = 70 N s/m; pilot 3.0),
gate_speed_floor_m_s 0.01, damping_second_order_filter (critically damped filter on bd, rate capped at the 300 N s/m/s
slew limit, clamped to the reachable range, no windup) with damping_filter_frequency_hz 2.0; setting checks; startup
print; logged fine_probability stays the raw P (bd_min / bd_max show the processed gate); no CSV column change.
Offline function tests (AST-extracted, controller not imported or run): switches off = identity; P wobble +-0.08 at
0.5 ignored with band 0.2, full swing still reaches 0 and 1; gate jerk capped at 3.0 m/s3 at 20-120 mm/s (full move
0.09-0.56 s); filter: no overshoot, peak rate <= 300, max |d2B/dt2| 7,500-28,500 vs 150,000 for the slew limit, but 90%
of a 50 N s/m step in 0.31 s vs 0.15 s. Not run on the robot. Suggested arms: Chen, Gated (off), Gated + gate
(band 0.2, budget 3.0), optional Gated + gate + filter (filter gain would also apply to Chen, so not the gate's).

### 2026-11-25 [action] — Three 9-feature models with s14 held out, for the s14 pilot
User asked: train on the 9 family features for held-out shapes and s14.
Scratchpad train_family9/train_held_out_s14_family9.py runs
build_holdout_feature_dataset.py and train_logistic_regression.py unchanged
(settings in memory), recipe of the 2026-11-13 s11 models: input
features_all_{train,test}_W_1s_step_0p1s_lead_0s_hostclock.csv (hand labels),
held_out_criteria {"shape": [<shape>], "subject": [14]}, train_rows "new",
lead 0, balanced, seed 42. Outputs per shape:
- processed_data/features_all_train_held_out_<shape>_shape_and_s14_new_W_1s_step_0p1s_lead_0s_hostclock.csv
- processed_data/features_all_test_held_out_<shape>_shape_and_s14_full_bank_W_1s_step_0p1s_lead_0s_hostclock.csv
  (_full_bank so the old 20-column test split keeps its name)
- models/logistic_regression_held_out_<shape>_shape_and_s14_new_family9_W_1s_step_0p1s_lead_0s_hostclock.joblib
  (+ _coefficients, _predictions in processed_data)
Training rows 55,389 / 50,250 / 41,558 (ellipse / pear / fine_gross out).
Scores (hand labels, NaN window holds the last P, alpha 1), new 9 vs
deployed *_and_s14_1win_ahead_W_1s, s14 trials of the held-out shape:
ellipse acc 0.795 vs 0.752, AUC 0.89 vs 0.80, enter 0.5 vs 0.8 s, extra
switches 0.0 vs 0.26/min; fine_gross 0.794 vs 0.746, 0.87 vs 0.80, 0.3 vs
0.45 s, 0.26 vs 0.0; pear 0.823 vs 0.851, 0.88 vs 0.81, 0.5 vs 1.2 s, 8.6 vs
0.5/min (other subjects 16.3 vs 4.0). Pear (diagnose_pear_flicker.py): new
P in 0.3-0.7 in 38% of windows (deployed 4-13%); false Fine on Gross
16-27% vs 2-3%; false Gross on Fine 20-22% vs 46-52%; EMA 0.4 + dead band
0.2 gives gate travel 13.9/min on s14 pear = deployed raw 13.7. Pear model
weights: heading rate +2.32, speed autocorr +1.17, power_law_r2 -0.04.
Online check (check_online_features.py): 9/9 resolve in
classifier_feature_bank, 1.8 ms per update. Caveats: the 9 were selected
with s14 and all shapes in the CV (small selection leak); new gated CSVs
log 9 feature columns (header follows the bundle).

### 2026-11-25 [finding] — 0.9 s window overlap does not change the s14 family-9 models
User asked whether the 0.1 s step (0.9 s overlap) hurts the model. Scratchpad
train_family9/check_overlap_effect.py refits each s14 hold-out model on the 10
non-overlapping subsets (window_index % 10 == k) of its training windows.
Mean s14 held-out-shape scores equal the all-windows fit (ellipse / pear /
fine_gross AUC 0.892 / 0.876 / 0.868 both ways; single-subset AUC within
+-0.004; accuracy, entry delay, extra switches unchanged); single-subset
standardized coefficients differ by up to 0.20 / 0.31 / 0.16. Overlap matters
only for train/test leakage (none: split by subject and shape) and for
window-level statistics (non-overlapping windows / per-subject means used).

### 2026-11-25 [finding] — Nov 15 s14 raw files overwritten by today's runs
Today's Chen runs wrote data/raw_data/{ur5e,tobii}_chen_vac_2d_<bw>_<shape>_shape_s14.csv
(17:25-17:45), the same names the 2026-11-15 session used (evaluate_s14_session.py
SESSIONS["nov15"]), so the 6 Nov 15 Chen trials are gone; a 25 s Gated test run at
17:12 (9-feature model, robot on) rewrote ur5e_gaze_assisted_chen_vac_2d_modified_
held_out_pear_and_s14_on_wide_pear_shape.csv (Nov 15 wide pear Gated). data/ is git-
ignored; no other copy found in the project. Nov 15 metrics survive in scratchpad
s14_gross150_eval/out/ (computed 2026-11-15). Neither controller refuses to overwrite.

### 2026-11-25 [finding] — s14 9-feature session: Gated ~ Chen; classifier catches Fine, flickers
Scratchpad s14_9feat_eval/evaluate_s14_9feat_session.py (log + out/s14_9feat_{trial_
metrics,classifier_timing}.csv; figures data/images/figures/plot_s14_9feat_session/).
Session: 6 Chen + 6 Gated (_9feat_ names), 60 s each. Checks: each Gated trial ran its
held-out-shape family9 model (replay diff 0, next best >= 0.25); bounds from the log
gross [10, 150], fine [80, 200], residual 0 (no dead band / jerk budget; no EMA);
status ok 98-99%, nan_feature <= 1.1%, 9.1 updates/s, compute median 6.1 ms (max 15);
gaze-TCP median 10-16 mm with the *_s14_9feat calibrations. Gated - Chen, mean of 6
conditions (sep17 / nov09 / nov15 / nov25): force -0.85 / -1.16 / -0.37 / +0.13 N;
progress +0.03 / -0.08 / -0.14 / +0.04 m; violations -0.79 / +0.22 / +0.97 / +0.02 per
m; SPARC -0.13 / -0.02 / +0.21 / +0.13. Today SPARC fine passes -0.22 (5/6 worse),
gross -0.01; damping gross 89 vs 93, fine 133 vs 124; at the 300 slew limit 45% vs 64%
of samples. Chen means stable across sessions (force 5.70-5.87 N). Online P(Fine) vs
geometry (current rule; nov15 5 trials): missed entries 12/42/18% -> 0%; entry delay
0.90/1.05/1.05 -> 0.80 s; P > 0.5 in fine 0.59/0.39/0.60 -> 0.75, in gross
0.15/0.06/0.14 -> 0.23; extra switches/min 1.0/1.0/0.0 -> 5.0 (pear 16.5, fine_gross
4.0, ellipse 1.5); P in 0.3-0.7 7/17/8% -> 27%. Event-aligned: gate adds ~+11 N s/m
1 s into fine and -5 to -10 in gross after leaving; P crosses 0.5 ~0.4-0.45 s after the
crossing. Interpretation: force gain lost to the 150 bound (pure-Gross damping at 6 N
80 vs 55; Chen 105) plus P(Fine) high in gross. Scratchpad paper_metrics.py,
evaluate_s11_session.py, sparc_cutoff_sensitivity.py: fine_area now the corner rule.

### 2026-11-25 [finding] — Options to lower Gated force (counterfactual damping, s14 Nov 25)
User asked how to reduce Gated's mean force without hurting the other measures.
Scratchpad s14_9feat_eval/counterfactual_force_options.py replays the logged force
through the damping law (reconstruction exact: max |desired - logged bd_desired| = 0)
with alternative gates, human force and path held fixed. Mean over the 6 Gated trials,
damping in gross / fine / 1 s after leaving fine [N s/m]: as run 87.6 / 133.1 / 87.5;
Chen map on the same force 88.8 / 122.3 / 77.2; gross upper 100: -15.1 / -9.4 vs as run;
gross upper 120: -9.0 / -5.6; fine lower 40: -8.1 / -11.4; logit shift -1: -8.1 / -7.4
(gate > 0.5 in fine 0.75 -> 0.60, in gross 0.22 -> 0.07, gate entry 0.67 -> 0.85 s);
dead zone 0.3-0.7: -3.1 / +1.9; slow rise 0.3 s + fast fall: -2.0 / -6.1. Cross-session
(24 condition pairs, Gated - Chen): force = -0.32 + 0.0195 d_damping_gross + 0.0257
d_damping_fine (R^2 0.62); r with d_damping_gross / d_damping_fine: force +0.69/+0.75,
violations +0.07/-0.06, progress -0.32/-0.11, SPARC whole +0.45/+0.09, SPARC fine
+0.24/-0.04, SPARC gross -0.39/-0.54. Estimated force change vs as run (slopes):
fine lower 40 -0.45 N, gross 120 -0.32, logit -1 -0.35, gross 100 -0.54, dead zone ~0.
EMA / dead band leave mean P, so mean damping, about unchanged.

### 2026-11-25 [action] — matlab/d_1125_replay_feature_on_shape.m (new)
User asked for a MATLAB replay of a selected feature's temporal profile with the
spatial view on the shape. Script: Gated 9feat trial chosen by subject/shape/
bandwidth tags; top = shape band (read_shape_band_obj + manifest offset) with the TCP
trail colored by the logged feature, bottom = feature vs time with fine-area patches
(fine_mask_fun, corner rule), whole-trial gray, replayed blue, red time line.
Default feature robot_mean_heading_rate_last_0p3s (largest pear-model weight). Not run
here (MATLAB needs permission); lines <= 80 chars, default inputs exist.

### 2026-11-25 [action] — d_1125_replay_feature_on_shape.m: moving mean of the feature
User asked for a moving mean of the feature signal. Settings moving_average_window_s
(0.5 s default, 0 = off) and moving_average_past_only (true = trailing window
[n-1, 0], as an online filter could; false = centered, uses future samples); movmean
'omitnan' so the NaN samples before the first update are skipped. Trail colors and
the replayed line use the smoothed signal; the logged signal is drawn light blue;
window and type in the colorbar label and the bottom title.

### 2026-11-25 [finding] — robot_mean_heading_rate_last_0p3s rises after fine entry, not before
User read the replay plot (s14 fine_gross) as the feature predicting fine entry. Scratchpad
s14_9feat_eval/heading_rate_entry_timing.py (Nov 25 Gated trials, geometric entries after
>= 1 s outside). Half-rise after entry, logged feature / 0.5 s past-only moving mean:
ellipse right side +0.56 / +0.88 s (13 entries), left end +0.50 / +0.74 (12), pear right
side +1.10 / +1.26 (12), fine_gross corner +0.44 / +0.72 (15), fine_gross right side
+0.46 / +0.64 (8). Logged value at entry 0.30-1.12 rad/s (baseline) vs peaks 2.4-4.2.
Unwindowed turning rate (20 ms bins of filtered velocity) half-rise +0.24 / +0.26 s at
fine_gross corner / right side: the turn starts after the boundary. Speed falls before
entry (mean mm/s at -1 / 0 / +0.5 s): ellipse right 102/65/30, fine_gross right 83/72/31,
corner 87/76/53, pear 84/70/57. Logged feature > 1.5 rad/s: fine 0.57-0.84 / gross
0.00-0.16 of time for ellipse and fine_gross, pear 0.47-0.64 / 0.22-0.24 (curvy gross).

### 2026-11-25 [finding] — joint_mean_lookahead_distance peaks at fine entry, driven by speed
User asked whether the look-ahead feature predicts fine entry (s14 fine_gross replay).
Scratchpad s14_9feat_eval/lookahead_entry_timing.py (Nov 25 Gated, *_s14_9feat
calibrations; unwindowed = (gaze - TCP) on the TCP heading per gaze sample, 0.1 s
centered smoothing). Peak time vs entry, unwindowed / logged (1 s window mean) / 0.5 s
past-only mean / speed: fine_gross right side (8) -0.42 / +0.02 / +0.24 / -0.70 s,
logged half-fall +0.64 s; fine_gross corner (15) look-ahead flat 10-14 mm, logged peak
+0.02; ellipse right (13) -0.08 / +0.68 / +0.84 / -0.88; ellipse left (12) -0.22 / 0.00 /
+0.40 / -0.86; pear right (12) -0.98 / -0.74 / -0.32 / -0.80. fine_gross right side:
look-ahead 20/25/13/12 mm at -1/-0.5/0/+0.5 s, headway 0.26/0.22/0.20/0.41 s (gaze about
0.2 s ahead, so distance ~ speed x 0.2 s). Gaze already in the fine area at -0.5 / -0.2 /
0 s: fine_gross right 0.30/1.00/1.00, corner 0.07/0.53/0.80, ellipse right 0.08/0.54/0.88,
left 0.00/0.75/1.00, pear 0.17/0.46/0.81.

### 2026-11-25 [finding] — Derivative of the look-ahead is not an earlier entry cue; braking is
User asked whether the derivative of joint_mean_lookahead_distance is an earlier signal.
Scratchpad s14_9feat_eval/derivative_entry_timing.py (Nov 25 Gated; causal derivatives over
0.2 s; look-ahead after its 0.5 s past-only mean, speed after a 0.1 s past mean). Event-mean
curves, zero crossing (+ to -) / half-minimum vs entry: d_lookahead fine_gross right +0.36 /
+0.50 s, corner +0.20 / +0.38, ellipse right +0.92 / +0.96, left +0.50 / +0.92, pear +0.16 /
+0.34; d_speed fine_gross right -0.52 / -0.04, corner -0.40 / -0.26, ellipse right -0.68 /
-0.34, left -0.68 / -0.10, pear -0.68 / +0.34. Drop onsets (50% of mean minimum: -2.2 mm/s,
-39 mm/s^2) as detector, precision vs chance (gross time within 1.5 s before an entry):
d_lookahead ellipse 0.70 vs 0.58 (17/25 entries caught), pear 0.21 vs 0.25 (8/12),
fine_gross 0.78 vs 0.71 (12/23); d_speed 0.89 (16/25), 0.31 (9/12), 0.82 (23/23).
Per-event first-crossing medians were noise-dominated (not used).

### 2026-11-25 [action] — s14 session data copied to data/raw_data_archive/ (originals untouched)
User asked to archive the previous s14 Chen and Gated data before re-running the pilot with
the same Chen names. CLAUDE.md forbids Claude moving anything in data/raw_data, so files were
COPIED (cp -p, sha256 verified, 0 mismatches), not moved:
- data/raw_data_archive/s14_2026-11-25/: 26 CSVs (6 Chen + 6 Gated 9feat pairs, plus the
  17:12 25 s test run under the _modified_ wide-pear name) + calibrations/*_s14_9feat.json (6)
- data/raw_data_archive/s14_2026-11-15/: 11 CSVs (5 surviving _modified_ Gated pairs + the
  s14 wide-pear gaze saved under an s11 name) + calibrations/*_s14_new.json (6)
Not copied: Nov 9 *_no_dir_conc* and Sep 3 chen_var_adm files (distinct names). The next Chen
run will overwrite data/raw_data/{ur5e,tobii}_chen_vac_2d_<bw>_<shape>_shape_s14.csv; the
Nov 25 evaluation scripts must then read the archive copies.

### 2026-11-25 [finding] — s14 second session (fine lower 40): damping as intended, s14 took speed
Session 19:31-19:51, same file names (first session archived). Scratchpad s14_9feat_eval/
evaluate_s14_fine40_session.py (generated by make_fine40_eval.py; out/s14_fine40_*; figures
data/images/figures/plot_s14_fine40_session/). Checks: right models, fine [40, 200], gross
[10, 150] from the log, gate = P, ok 96-99%. Gated - Chen (6 conditions): force -0.02 N (3/6;
first session +0.13), progress +0.29 m (4/6), violations +0.26/m (4/6), SPARC +0.05, SPARC
fine -0.12 (first -0.22), gross speed +10.4 mm/s (5/6), damping fine 122 vs 122, gross 84 vs
94 (all 6 lower). By bandwidth: narrow force -0.28 N, progress +0.01, violations +0.23;
wide force +0.25, progress +0.58, violations +0.30. Force x time per m of progress vs Chen
-6.2% (5/6 lower; first session +1.4%, 2/6). Classifier: entry 0.70 s, missed 0%, extra
switches 2.0/min (pear 13.1). Counterfactual had predicted -0.45 N at fixed behavior; s14
spent the lower damping on speed in wide corridors.

### 2026-11-25 [finding] — Extra violations with fine 40 are in fine areas; flicker control barely moves damping
Scratchpad s14_9feat_eval/violations_and_flicker_check.py (+ .log). (1) Band-violation onsets
(paper rule, >= 0.05 s), 6 trials per arm: session a (fine 80) Chen fine 27 (3.55/m) gross 14
(0.99/m), Gated fine 24 (3.06/m) gross 17 (1.18/m); session b (fine 40) Chen fine 28 (3.67/m)
gross 17 (1.19/m), Gated fine 32 (3.83/m) gross 20 (1.28/m). Gated fine-area onsets: force
3.80 -> 4.52 N, speed 25 -> 30 mm/s, damping 156 -> 140 (Chen b: 4.46 N, 32 mm/s, 134). Gross
rise common to both arms; fine rise Gated-only (+8, Poisson noise ~+-5). (2) Replay on logged
P(Fine), session b: as run extra switches 2.0/min (pear 10.6), gate travel 42.6/min, entry
0.70 s, leave 0.30 s, acc 0.76; EMA 0.4: 1.0 (5.6), 28.1, 0.85, 0.50, 0.73; dead band 0.2: 1.0
(10.1), 29.6, 0.80, 0.40, 0.75; EMA 0.4 + band: 1.0 (4.5), 21.1, 0.90, 0.65, 0.69; EMA 0.3 +
band: 1.0 (2.5), 18.6, 1.00, 0.75, 0.66. Damping travel (logged force through the map) 225.9 ->
222.6-224.1 /s (-1%); gross damping +1.9 to +4.3 N s/m with EMA. Session a similar.

### 2026-11-25 [finding] — Headroom check: noise floor, existing 11-subject result, perfect-classifier bound
User (frustrated with parameter tuning) asked about a neural net / another model / another rule.
Scratchpad s14_9feat_eval/headroom_check.py. (A) performance_features_all_trials.csv (Sep test
sessions, paper model, gross [10, 100]), per participant, n = 11 (s11, s14-s23), Gated - Chen:
force -0.688 N (lower 11/11, Wilcoxon p 0.001), progress +0.048 m (9/11 higher, p 0.206),
violations +0.107/m (8/11 higher, p 0.320), SPARC -0.226 (worse 11/11, p 0.001), SPARC fine
-0.138 (worse 11/11, p 0.001). (B) Perfect lag-free gate (= geometric fine area), today's
logged force held fixed, damping fine / gross / 1 s after exit [N s/m]: session a (fine 80)
Chen map 122/91/77, as run 133/89/88, perfect 148/73/66; session b (fine 40) Chen 122/94/80,
as run 122/84/79, perfect 133/73/64. (C) Chen 19:31 - Chen 17:23 per condition (same day):
force mean +0.12 SD 0.29 N, progress +0.04 SD 0.35 m, violations +0.12 SD 0.53/m, SPARC +0.07
SD 0.29. Reading (Claude): single s14 sessions cannot resolve the tuning effects; the original
design already wins on force across 11 participants; the open problem is smoothness.

### 2026-11-25 [finding] — Effort metrics: Sep 11-subject sessions win on all three; s14 Nov 25 b only per meter
User asked to compute the discussed effort metrics. Scratchpad s14_9feat_eval/effort_metrics.py
(out/effort_metrics_trials.csv; paper_metrics.trial_metrics + integral of |F| dt). Paired
conditions only (s19 lacks 2 Chen trials). Sep test sessions, per participant, n = 11, Gated -
Chen: mean force -0.642 N (-13.3%, 11/11, Wilcoxon p 0.001); narrow only -0.725 (-16.5%, 11/11,
0.001); wide only -0.526 (-10.1%, 10/11, 0.003); force x time per m of progress -23.8 N s/m
(-16.9%, 11/11, 0.001), narrow -30.1 (-18.7%, 11/11), wide -21.2 (-15.5%, 11/11). s14, mean over
conditions (Gated lower): Nov 9 force -1.16 N (-19.6%, 6/6), per m -17.3% (6/6); Nov 25 a force
+0.13 (+2.0%, 2/6), per m +1.1% (2/6); Nov 25 b force -0.02 (-0.6%, 3/6), narrow -0.28 (-5.1%,
3/3), per m -6.6% (6/6), narrow -4.1% (3/3).

### 2026-11-25 [finding] — Effort by fine / gross area: savings mostly in gross; Sep also in fine
Scratchpad s14_9feat_eval/effort_metrics_by_area.py (out/effort_metrics_by_area_trials.csv).
Area = fine_mask_fun with corners per sample; per-area progress = centerline arc-length advance
in that area (fine + gross = 1.05 x paper total progress, median; 0.91-1.12). Sep test sessions,
n = 11, Gated - Chen: mean force fine -0.37 N (-8.6%, 11/11, p 0.001), gross -0.87 (-16.0%,
11/11, 0.001); force x time per m fine -15.7 N s/m (-8.6%, 11/11), gross -28.3 (-23.9%, 11/11).
s14: Nov 9 fine -0.97 N (-18.6%, 6/6), gross -1.32 (-20.0%, 6/6), per m fine -13.2%, gross
-22.1% (6/6); Nov 25 a fine +0.12 (+2.3%), gross +0.17 (+2.5%), per m fine +5.0% (1/6 lower),
gross -3.3% (3/6); Nov 25 b fine -0.03 (-0.8%), gross +0.09 (+1.0%), per m fine -0.8%, gross
-10.8% (6/6). Reading (Claude): Sep fine-area saving likely partly from the gate lag (s14 Sep
17: P > 0.5 in 59% of fine time, entry 0.9 s), i.e. early fine passes run on the soft gross map.

### 2026-11-28 [finding] — SPARC and DSJ barely agree in the September test data
User asked if SPARC and DSJ are correlated. performance_features_all_trials.csv (130 trials),
Spearman SPARC vs log10 DSJ: whole trial rho -0.12 across trials, -0.03 on Gated - Chen pair
differences (n 64); fine passes +0.04 across trials, -0.39 on differences. Gated: SPARC lower
in 51/64 pairs, DSJ higher in only 35/64 (fine: 45/64 vs 31/64).

### 2026-11-28 [action] — FFT amplitude spectrum added to d_1030
User asked for the FFT of damping in matlab/d_1030_plot_metric_vs_time_chen_vs_gated.m. Added a 4th
figure: single-sided amplitude spectrum of metric_column on the common grid (mean removed, log y,
x-limit setting max_frequency_hz = 5) plus a printed 90%-power frequency per controller. Preview
for s20 wide fine_gross bd_applied (Python): 90% of power below 1.0 Hz (Chen) / 0.7 Hz (Gated);
top peaks 0.02-0.27 Hz (trial-scale and lap-scale); no visible 10 Hz gate line in Gated.
2026-11-28 follow-up: FFT moved into the damping-vs-time figure as a 2x2 grid (left time, right FFT);
the separate FFT figure was removed.

### 2026-11-28 [action] — d_1030: explicit literal filenames, generic plot names
User asked for explicit file names (no subject/shape/bandwidth tag variables) and simple generic
figure names, titles and labels they edit themselves, for all coding from now on. d_1030 rewritten
that way (s20 narrow fine_gross); the tag-block memory was replaced by this rule.

### 2026-11-28 [finding] — Damping FFT is driven by the task rhythm; plotted pair was two different shapes
User asked to interpret the d_1030 time+FFT figure. Its settings paired Chen wide ELLIPSE s14 with Gated
wide FINE_GROSS s14 (Nov 25 b), so the shapes differ. Chen ellipse: lap 7.8 s, peak 0.28 Hz = fine-entry
rate (17 entries/60 s, damping spike per entry), harmonic 0.58. Gated fine_gross: lap 10.5 s, peak
0.10-0.115 Hz = lap (block-shaped fine/gross switch, bd 119/76), extra 0.32 Hz (~ fine-entry rate 0.31)
and 0.54. Matching Chen wide fine_gross: lap 11.8 s, peak 0.10 Hz, 0.465 Hz; 90% power < 1.01 Hz vs
Gated 0.54 Hz. Little above 1 Hz in either.

### 2026-11-28 [finding] — s14 wide fine_gross (Nov 25 b): damping, speed, force spectra share the lap rhythm
Python FFT on the d_1030 common grid (mean removed). All three signals peak at the same frequencies:
lap 0.10 Hz, then 0.465/0.282 Hz (Chen) vs 0.531/0.315 Hz (Gated), shifted up ~13% because Gated laps
were faster (10.5 vs 11.8 s). Chen damping = force spectrum x 19 N s/m per N (the map slope), corr -0.99.
Gated damping less tied to force (corr -0.88); its power moves below 0.2 Hz (66% vs 53%), 90% < 0.55 vs
1.01 Hz. Force spectra alike (90% < 1.05 Hz both). Gated speed modulated more (lap amp 27 vs 23 mm/s,
0.53 Hz 16 vs 10; gross 104 vs 89 mm/s, fine 48 vs 44). corr(damping, speed) -0.96 both. One trial pair.

### 2026-11-28 [action] — d_1030 FFT: start trim + Hann window
Settings trim_start_s = 2 and use_hann_window = true; FFT uses samples after the trim, Hann weights,
amplitude normalized by sum(weights). Time plots still show the full trial.

### 2026-11-29 [finding] — Effort vs smoothness: SPARC loss is also inside fine passes
User asked how to change the gating to keep the force saving without losing SPARC. Sep data per participant
(n 11): force -0.69 N, SPARC whole -0.23, SPARC fine passes -0.14, all 11/11 (p 0.001). So the loss is not only
the fine/gross speed contrast. Suggested: test the built-in gate jerk budget and 2nd-order damping filter (never
run on a participant), a relative (log-domain) slew limit on b, and anticipation so ramps can be slow without
more lag. Advised against clamping robot velocity/acceleration directly (acts like hidden mass, raises force).

### 2026-11-29 [action] — Smoothness pilot config + archive of Nov 25 b
Copied the Nov 25 b s14 session (12 Chen + 12 Gated 9feat CSVs, 6 *_s14_9feat.json) to
data/raw_data_archive/s14_2026-11-25b/ (sha256 verified, 30 files). Gated controller: gate_jerk_budget_m_s3
= 1.0 (offline replay of Nov 25 b gates: +82 ms median lag at 0.5 crossings, 265 vs 292 crossings; 1.5 gave
+50 ms, 3.0 almost no effect), damping_second_order_filter = True (2 Hz). Bounds unchanged (fine [40,200],
gross [10,150]). Option 3 (relative slew limit) not added: would also change the force map vs Chen.

### 2026-11-29 [finding] — Smoothness pilot (jerk budget 1.0 + 2nd-order filter): jerk down, SPARC not helped
s14, 2026-11-29 13:57-14:16, 6 conditions x 2 arms, vs Nov 25 b (same bounds, no smoothing). Smoothing verified
active: damping accel p99 6.5e3 vs 3.0e5 N s/m/s^2, damping rate p99 149 vs 300, gate differs from P by 0.05.
Gated - Chen (Nov 29 | Nov 25 b): force -0.10 (4/6) | -0.02; force x time per m -2.8% (4/6) | -6.6% (6/6);
progress +0.01 | +0.29 m; violations +0.64 | +0.26 /m; SPARC -0.13 (1/6) | +0.05; SPARC fine -0.21 (1/6) | -0.12;
log10 DSJ -0.11 (5/6) | -0.02; gross speed gap +1.2 | +10.4 mm/s. Gated own SPARC unchanged vs Nov 25 b (-0.02);
Chen improved (+0.16 SPARC, +0.27 m). All within the Chen-to-Chen session noise (SD SPARC 0.23, force 0.25 N).
Script: scratchpad s14_9feat_eval/evaluate_s14_smooth_session.py.

2026-11-29 [finding] — Power-law beta in the controllers (s14 Nov 29, Chen and Gated)
- beta is not optimized: least-squares fit of log v vs log kappa over a 0.4 s window at 125 Hz, LPF alpha 0.05, clamped [0, 2/3]. The per-tick (500 Hz) search of paper (10) is over the tangential acceleration only (21-point grid, cost |a - a_prev_measured|^2); beta only sets |a_n| = v^2 kappa_target.
- Online beta_hat: median 0.03 (Chen 0.029, Gated 0.027), p90 ~0.1, below 0.05 inversion floor >50% of moving time; fit R^2 median 0.12 (< 0.2 guidance ramp), guidance_weight mean 0.10. B = (1-w) bd I + w B_guided with ~5-9% anisotropy at 0.15 m/s, so the power-law branch barely changes damping in either arm.
- Offline whole-trial fit (same rules): beta Chen 0.154, Gated 0.177 (Gated higher 5/6), R^2 0.43/0.46; gross beta ~0.05 with R^2 ~0.1 (ill-defined on straight segments).
- Interpretation: online beta is likely attenuated toward 0 by noise in log kappa over a narrow window (errors-in-variables), untested. Gated's higher offline beta is expected by construction (damping rises where curvature is high), so beta is not a clean naturalness/smoothness metric here. Script: scratchpad s14_9feat_eval/evaluate_s14_beta_profile.py.

2026-11-29 [assessment] — Review of two proposed tests (fine bounds [10,200]; filter isolation via enable_classifier_gating=False)
- Verified: with fine [10,200], gross [10,150], the linear force map gives bd <= Chen for every force and P (equal at P=1 or F>=11). gating off -> bounds = damping_min/max (10/200), all shared scalar settings identical to ur5e_chen_vac_2d.py; the 2nd-order filter branch is independent of gating.
- Local script already has fine [10,200] (mtime 23:16, after the Nov 29 pilot; pilot data bd_min max = 40).
- Today's force: 0% of moving samples above 11 N or below 1 N; gross median 6.9 N, fine 5.0 N.
- Change 1 vs current Gated (open loop on today's P and force): fine damping -9 N s/m (119 -> ~110); at fine speed 46 mm/s ~ -0.4 N in fine, ~ -0.2 N mean force if speed held (about the Chen-to-Chen SD 0.25 N). Nov 25 b precedent: relief went into speed. Gross damping today only -3.8 vs Chen though bounds allow ~ -20 at 7 N, so gate reach in gross is the bigger effort lever.
- Advice: one session, arms A Chen / B gating off + filter / C gating on fine [10,200] + filter; counterbalanced order, >=2 reps, primary metrics fixed beforehand; new literal filenames for arm B; archive Nov 29 data first.

2026-11-29 [plan] — Next s14 session protocol (proposed, not yet approved)
- Arms: A ur5e_chen_vac_2d.py unchanged; B gaze script enable_classifier_gating=False (filter on); C gaze script gating on, fine [10,200], gross [10,150], jerk budget 1.0, 2nd-order filter 2 Hz.
- Order per condition A B C C B A (2 reps, mirrored so linear learning cancels); 6 conditions = 36 trials of 60 s (max_runtime_s auto-stop), two sittings of 3 conditions. Fallback: 18 trials, one rep, 6 permutations of ABC across the 6 conditions.
- Filenames: new literals with _rep1/_rep2 (C also _fine10, B _gating_off_filter); scripts have no overwrite guard. Archive Nov 29 session incl. calibrations first.

2026-11-29 [action] — Archived the Nov 29 s14 smoothness pilot (12 ur5e + 12 tobii, 6 calibration JSONs) to data/raw_data_archive/s14_2026-11-29/, sha256 verified.

2026-11-29 [output] — doc/s14_counterbalance_run_sheet.xlsx: 36-trial tickable run sheet (6 conditions x A B C C B A, _rep1/_rep2 literal filenames, C = _fine10). Built by scratchpad make_s14_run_sheet.py with stdlib (openpyxl not installed in any env).

2026-11-29 [action] — Started running the 36-trial run sheet (doc/s14_counterbalance_run_sheet.xlsx); Claude edits script settings per trial on request. Trial 1 (narrow fine_gross, A Chen, rep1): Chen script output already set by user; calibration script -> narrow_fine_gross json.
2026-11-29 [action] — Trials 1-2 recorded. Trial 3 (narrow fine_gross, C Gated fine10 rep1) set via scratchpad set_s14_trial.py (toggles active filename/model/calibration lines + gating flag).
2026-11-29 [action] — Run sheet trials 1-18 recorded (first sitting done). Trial 19 set (wide fine_gross, A, calibrate).
2026-11-29 [action] — All 36 run-sheet trials recorded (72 files present in data/raw_data, _rep1/_rep2 names). Not yet analyzed or archived.
2026-11-29 [action] — Archived the 36-trial session (72 CSVs + 6 calibration JSONs) to data/raw_data_archive/s14_2026-11-29b/, sha256 verified.

2026-11-29 [finding] — 36-trial s14 session (A Chen / B Chen+filter / C Gated fine [10,200] + filter), 6 conditions x 2 reps, paired over conditions (mean +-SE, n better/6)
- Setup verified: B flag 0, bounds 10/200 fixed; C flag 1, bd_min 10, bd_max 150-200, correct model 12/12; damping accel p99 A 300k, B 2.7k, C 4.8k.
- Filter (B-A): log10 DSJ -0.10 +-0.014 (6/6), DSJ fine -0.08 (6/6); SPARC -0.06 +-0.06, force +0.02, progress +0.03: no effort/SPARC effect.
- Gating (C-B): mean force -0.31 N +-0.04 (-5.4%, 6/6), force*time/m -8.0% (6/6), progress +0.15 m (5/6), gross speed +4.5 mm/s, damping gross -11.3, fine -5.8; violations +0.19 +-0.20 (ns); SPARC fine -0.11 +-0.04 (2/6); DSJ ~0.
- Total (C-A): force -5.1% 6/6, force*time/m -8.2% 6/6, progress +5.7% 6/6, DSJ -0.09 6/6, violations -0.10 ns, SPARC -0.13 +-0.08, SPARC fine -0.09 +-0.04 (1/6).
- Within-session rep noise (rep2-rep1 SD): force 0.16 N, SPARC 0.23, SPARC fine 0.12. Fine floor 10 vs 40 (cross-session, Gated-Chen): force -0.29 vs -0.10, force*time -9.3 vs -3.7, progress +0.18 vs +0.01, violations -0.10 vs +0.64, SPARC fine -0.09 vs -0.21.
- Script: scratchpad s14_9feat_eval/evaluate_s14_three_arm_session.py; one participant (s14, in training data).
2026-11-29 [finding] — Significance, s14 three-arm session (paired t over 6 conditions, Holm over 9 metrics per contrast): significant = filter DSJ (p_holm 0.008); gating mean force -0.31 N (0.004), force*time/m (0.025); total force (0.006), force*time (0.013), DSJ (0.002). Not significant: violations, SPARC (fine-pass cost of gating raw p 0.049, Holm 0.34), progress (raw 0.04-0.06, Holm >0.25). One participant: within-subject only. Script: scratchpad s14_9feat_eval/test_s14_three_arm_significance.py.

2026-11-30 [output] — Supervisor report page doc/html/s14_smoothing_report.html (+ s14_smoothing_report/fig1-6 PNGs from scratchpad make_s14_report_figures.py), published https://claude.ai/artifact/2EPg9uD7dbjkCAapeGp3Mp (private). Story: Sep SPARC problem -> damping FFT (no HF jitter) -> fine-entry speed swing -> smoothing pilot (jerk down, SPARC same) -> three-arm session (gating force -5.4% p 0.004, filter DSJ p 0.008, SPARC unchanged).

### 2026-11-30 Analysis-ready datasets, s14 36-trial session (2026-11-29 b)
- Action: wrote data/processed_data/s14_2026-11-29b_trial_level_dataset.csv (36 x 44), s14_2026-11-29b_pass_level_dataset.csv (829 rows: 406 fine, 423 gross passes; 716 >= 1 s) and s14_2026-11-29b_dataset_codebook.csv, via scratchpad s14_9feat_eval/make_s14_three_arm_datasets.py.
- Decision: within-trial unit = fine/gross area pass, not fixed 1 s windows (SPARC/DSJ are defined per pass; trial sparc_fine/dsj_fine are pass means).
- Check: pass means reproduce trial sparc_fine/gross and log10 dsj_fine/gross to 1e-15; violations sum equal 36/36; pass progress sums 0.004-0.125 m below trial totals (5 mm station rounding, ~2.7 mm per pass); direction clockwise in all 36 (signed area < 0, same sign as s14 manifest clockwise trial).
- Note: damping_filter and classifier_gating not crossed (no gating without filter); pass rows nested in trials, one participant.

### 2026-11-30 s14 2026-11-29b datasets: numbers only
- Action: removed session column; replaced string columns by codes (controller_index 1 Chen, 2 Chen + filter, 3 Gated + filter; area_index 1 fine, 2 gross; shape/bandwidth/direction kept as paper index columns). Trial CSV 36 x 39, pass CSV 829 x 29, no non-numeric columns. Codebook updated.

### 2026-11-30 [correction] s14 was NOT in the classifier training data
- Earlier claim (report, 2026-11-29 entries) that s14 was in training was wrong: features_all_train_held_out_pear_shape_and_s14_new_*.csv has subjects 10-13, 15-18 and shapes ellipse, fine_gross only (held_out_criteria shape + subject 14).
- Remaining caveats: 9 features selected with s14 and all shapes in the CV (small selection leak); s14 practiced from earlier sessions.
- Action: report doc/html/s14_smoothing_report.html v4, 3 wording edits (subtitle, limits, next step).

### 2026-11-30 [action] Explainer page: damping smoothing (2 Hz filter + gate jerk budget)
- Confirmed in scripts/ur5e_gaze_assisted_chen_vac_2d.py: gate_jerk_budget_m_s3 1.0 (l.446), gate_speed_floor_m_s 0.01 (449), damping_second_order_filter True (453), damping_filter_frequency_hz 2.0 (456), slew cap 300 (505); limit_gate_rate l.1985 called at 2051 (skipped when gating off); filter_damping_second_order l.2106 called at 2156.
- Output: doc/html/damping_smoothing_explained.html, published https://claude.ai/artifact/UsVSM2zzE8ePzLiNGm3AuY (private). Live JS step-response sim (150 to 50 N s/m, same equations, 500 Hz): peak b accel 150,000 slew vs 15,791 filter at 2 Hz; 90% time 0.30 vs 0.37 s; no overshoot.

### 2026-11-30 [action] MATLAB plot: damping and P(Fine) before/after smoothing
- Checked: Gated CSVs log bd_desired_Ns_m (force-map output, before filter) and bd_applied_Ns_m (after 2 Hz filter); fine_probability = classifier P before dead band / jerk budget; the gate itself is not a column but is exact from bd_max: gate = (bd_max - 150)/50 (bd_min not usable, both lower bounds 10). Nov 29 b wide fine_gross rep1: gate 0.006-0.999, mean |gate - P| 0.066.
- Output: matlab/d_1130_plot_damping_and_gate_smoothing.m (2 figures, nothing written). Not run (MATLAB needs permission).

### 2026-11-30 [action] Report v5: Fine-floor motivation table
- Added user table (damping by force: Chen / Gaze fully Gross / Gaze fully Fine, pilot bounds Fine [40,200], Gross [10,150]) to Step 5 of doc/html/s14_smoothing_report.html, with a lead sentence and a note that Fine [10,200] equals Chen in every row. Values checked against the force map bd = U - (U - L)(F - 1)/10.

### 2026-11-30 [action] Report v6: single-trial vs average labels
- Each of the 6 figure captions in doc/html/s14_smoothing_report.html now starts with a bold label: fig1 FFT and fig3 filter = one trial; fig2 entry speed = average over steady fine entries of 6 trials per arm (25 Nov a/b); fig4-6 = average of all 36 trials.

### 2026-11-30 [action] d_1030 FFT: band power between f1 and f2
- matlab/d_1030_plot_metric_vs_time_chen_vs_gated.m: new setting power_band_hz = [0.5, 2]; prints band power per controller = sum of the one-sided window-corrected PSD (2 dt |X|^2 / sum(w^2)) over the band x bin width, its share of the total and its RMS. Formula checked in Python on a synthetic 10 sin(1 Hz) + 3 sin(4 Hz): 50.0 and 4.5 recovered, total = variance. Not run in MATLAB.

### 2026-11-30 [action] d_1030: HSO instability index on the metric (default bd_applied)
- User chose HSO (Ryu et al., via Kim & Yang 2021): per sliding window, sum |DFT| for f > 2 Hz / sum |DFT| all f. Added settings hso_window_s 1.0, hso_step_s 0.1, unstable_frequency_hz 2; window mean removed, DC excluded, Hann per use_hann_window (my choices, not confirmed from Ryu). Prints mean/median per controller, new figure HSO vs time.
- Python cross-check, wide pear rep2, damping: A Chen 0.79, B Chen+filter 0.27, C Gated 0.23 (mean). On damping the index mostly reflects the 2 Hz filter; force is the signal HSO was made for. Exact Dimeas/Ryu formula not verified (paper not read).

### 2026-11-30 [action] Force spectral power per arm, Memar & Esfahani 2018 Fig. 5 recipe
- Paper (doc/literature_papers/EEG_correlates_..._frequency_domain_analysis.pdf, Haptics Symp. 2018): interaction force FFT, down-sampled 128 Hz, 2 s epochs, Hamming, 50% overlap, averaged periodograms; Fig. 5a unscaled dB, 5b scaled by DC ratio; I_R eq. 3 = sum P(wc..wm)/sum P(w0..wm), wm 10 Hz, wc individualized 0.5-4 Hz, mean 2.27 Hz. Signal assumed |F| (paper says interaction forces; DC scaling implies magnitude).
- Finding (Python check, scratchpad s14_9feat_eval/check_memar_force_spectrum.py, 12 trials per arm, 29 Nov b): spectra of A/B/C overlap within 1 SD; B and C about 1-2 dB above A at 1-4 Hz; bump near 8 Hz in all arms. I_R needs per-epoch mean removal: DC kept gives 0.005 (Hamming leakage of mean force into 0.5-1 Hz), mean removed gives A 0.149, B 0.144, C 0.143 (paper range 0.1-0.25).
- Output: matlab/d_1130_plot_force_spectral_power_chen_vs_gated.m (2 figures + printed I_R; PSD with DC kept for plots, I_R from mean-removed epochs). Not run in MATLAB.

### 2026-11-30 [action] d_1130 damping script: windowed I_R, Gated vs Chen, one trial pair
- matlab/d_1130_plot_damping_and_gate_smoothing.m: new read_chen_csv (Chen wide fine_gross rep1), settings index_window_s 2, index_overlap_fraction 0.5, cross_frequency_hz 2.27, max_index_frequency_hz 10, sample_rate_hz 128, trim_start_s 2; I_R of |F| per window (mean removed, Hamming) on the common grid (functions/common_time_interp_fun.m); third figure with both curves + dashed means. Python check of the same pair: 57 windows, Chen mean 0.241, Gated 0.202 (range 0.01-0.85). Not run in MATLAB.

### 2026-11-30 [action] Windowed I_R moved to d_1030 (user redirect)
- Reverted my I_R addition in matlab/d_1130_plot_damping_and_gate_smoothing.m to its prior content. Added to matlab/d_1030_plot_metric_vs_time_chen_vs_gated.m: settings index_window_s 2, index_overlap_fraction 0.5, cross_frequency_hz 2.27, max_index_frequency_hz 10, index_on_force true (|F|, else metric_column); I_R per window on the 500 Hz common grid after trim_start_s (mean removed, Hamming); figure with both curves + dashed means. Python check, current pair (B vs C wide pear rep2, |F|): 28 windows, 0.5 s step... see reply.

### 2026-11-30 [action] d_1030: high-frequency and total band power (I_R numerator/denominator)
- Per window: high = power omega_c..omega_m, total = power first nonzero bin..omega_m, in signal units^2 (2|X|^2/(N sum w^2)); I_R = high/total; printed means and a new 2-panel figure with dashed means. Not run in MATLAB.

### 2026-11-30 [action] d_1030: HSO commented out (user: focus on interaction force)
- HSO computation + print and HSO figure wrapped in %{ %} block comments (settings kept); I_R and band-power figures of |F| unchanged.

### 2026-11-30 [action] d_1030: whole-trial band power (power_band_hz) commented out
- Setting line and the PSD band-power block + print wrapped in comments; windowed high/total power of |F| (I_R parts) kept.

### 2026-11-30 [action] d_1030: User Settings regrouped
- Groups: 1 trials, 2 I_R of force (figs 4-5), 3 metric for figs 1-3, 4 shared (dt, trim); unused settings (max_frequency_hz, power_band_hz, HSO) moved to an "off for now" comment block. No logic change.

### 2026-11-30 [action] d_1030: HFDR (high-frequency damping power ratio)
- User named the I_R formula applied to damping "HFDR". New setting hfdr_column = bd_applied_Ns_m (bd_desired = before filter); same windows/bands as I_R; printed means + figure 6 with dashed means. Python check wide pear rep2 (own time grids) in reply. Not run in MATLAB.

### 2026-11-30 [action] d_1030: HFDR has its own settings
- New group 4: hfdr_column, hfdr_cross_frequency_hz 5, hfdr_window_s 2, hfdr_overlap_fraction 0.5, hfdr_max_frequency_hz 10; HFDR windows/bands/time axis computed from these (hfdr_*), I_R (group 3) unchanged; shared group renumbered 5.

### 2026-11-30 [action] d_1030 figure 1 -> 2x3 with damping spectral power
- Third column: Welch PSD of hfdr_column damping (HFDR windows, Hamming, window mean removed), dB re 1 (N s/m)^2/Hz vs log frequency, dashed xline at hfdr_cross_frequency_hz; Chen top, Gated bottom, linked axes (like Fig. 6 top row of Memar & Esfahani 2018). Not run in MATLAB.

### 2026-11-30 [action] d_1030 HFDR figure: fine-area shading
- New setting shape_code (both trials). Fine mask per trial from coppeliasim x/y on the common grid via functions/fine_mask_fun.m; HFDR figure split into Chen (top) / Gated (bottom) panels, each shaded light gray over its own fine intervals (one patch), linked axes, dashed means. Reason for split: the two trials are in the fine area at different times. Not run in MATLAB.

### 2026-11-30 [action] d_1030 figure 7: force |F| version of figure 1
- 2x3: |F| vs time, whole-trial FFT amplitude (trim, mean removed, use_hann_window), Welch PSD dB re 1 N^2/Hz vs log f with the I_R windows (index_*) and xline at cross_frequency_hz; Chen top, Gated bottom, linked axes. Added last so existing figure numbers stay. Not run in MATLAB.

### 2026-11-30 [action] d_1030: force figure moved to figure 4; I_R figure shaded
- Order now: 1 metric time/FFT/PSD, 2 diff, 3 metric vs force, 4 force time/FFT/PSD, 5 I_R (Chen/Gated panels, fine-area shading like HFDR), 6 I_R band powers, 7 HFDR (shaded). Fine masks computed once before the figures. Comments/settings renumbered. Not run in MATLAB.

### 2026-11-30 [finding] I_R of |F| for all 36 trials (d_1030 fig. 5 settings: wc 2.0 Hz, 2 s, 50%, wm 10 Hz)
- Script: scratchpad s14_9feat_eval/ir_fine_gross_all_trials.py -> out/s14_ir_windows.csv. Trial mean I_R: A 0.269, B 0.277, C 0.256. Paired over 6 conditions: C-B -0.021 (6/6 lower), C-A -0.013 (5/6), B-A +0.009; C has higher total (slow) power (+0.03/+0.10 N2) and similar or higher high power, so lower ratio comes from the denominator. Condition dominates (wide ellipse ~0.14, narrow pear ~0.35). Windows: within-trial SD ~0.19, range 0.01-0.98. Fine vs gross: pooled fine > gross is a shape-composition effect (fine_gross has ~no gross windows, wide ellipse few fine); within trials with both areas fine - gross ~0 (A +0.0005 5/10, B -0.002 4/10, C +0.018 3/8); absolute high and total power 8-13x larger in fine windows in all arms.

### 2026-12-01 [action] New simple force-only frequency script
- matlab/d_1201_plot_force_frequency_chen_vs_gated.m: Chen (arm A) vs Gated, wide pear rep2; |F| on common grid (functions/common_time_interp_fun.m), 2 s trim; one 2x3 figure: time, whole-trial FFT amplitude (Hann, mean removed), Welch PSD dB (2 s Hamming, 50%, per-window mean removed) on log f with omega_c line. Flat style, no toggles; base for on-demand additions. Not run in MATLAB.

### 2026-12-01 [action+finding] Individualized omega_c (Memar & Esfahani 2018, Sec. III-B) in d_1201
- matlab/d_1201_plot_force_frequency_chen_vs_gated.m: per-window power kept; for omega_c in 0.5:0.25:4 Hz, window I_R (omega_m 10 Hz), one-way ANOVA F (manual, Chen vs Gated windows), omega_c = argmax F; printed; figure 2 F vs omega_c; individual omega_c line added to the PSD panels. Flagged: using Chen vs Gated to pick omega_c and then comparing them is circular; method needs a known difficulty contrast.
- Python check, 12 Chen-Gated pairs (A vs C), 57 windows each: omega_c 0.75 (1), 1.25 (2), 2.25 (1), 3.75 (8, upper edge, F still rising); peak F 0.07-6.7, only 2/12 above F(1,112) 0.05 critical 3.9 (and windows overlap). Default pair wide pear rep2: 3.75 Hz, F 2.9. 0.5 Hz candidate degenerate (I_R = 1); 0.25 steps tie in pairs with 0.5 Hz bins. Conclusion: no stable individual omega_c from Chen vs Gated for s14.
