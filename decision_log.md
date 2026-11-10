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
- pear fine area: +0.08/+0.37 -> +0.03/+0.13, but mean P and the
  fine-gross P contrast shrank too (0.23/0.46 -> 0.11/0.15); rank AUC
  0.57/0.72 -> 0.60/0.65; same-data replay 4f -> 3f AUC 0.58/0.72 ->
  0.61/0.71: mostly a floor effect, not removed asymmetry.
- ellipse: small before and after.
Interpretation: dir_conc (R = |mean e^{i theta}|) is identical for opposite
travel directions, so the change is in location (half-specific geometry/
movement) effects, not direction sensitivity; all s14 trials are cw, so
direction and location are confounded. One subject, 6 trials.
