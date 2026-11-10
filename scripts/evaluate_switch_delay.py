"""evaluate_switch_delay.py -- Offline switch delay of P(Fine) vs the hand
label on held-out test trials, for one or more trained models (e.g.
baseline vs new training rule).

Inputs (exact filenames in User Settings, read_*):
- one predictions CSV per model (train_logistic_regression.py output)

Outputs (exact filenames in User Settings, write_*):
- write_events_csv: one row per hand-label change per model (delay_s,
  status)
- write_trials_csv: one row per test trial per model (best lag, AUC,
  switches per minute)
- printed summary tables

Depends on:
- train_logistic_regression.py (writes the predictions CSVs)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIRECTORY.parent
PROCESSED_DATA_DIRECTORY = PROJECT_ROOT / "data" / "processed_data"

# -------------------- Start User Settings --------------------
# TODO explicit input files (data/processed_data/): model name -> its
# predictions CSV, all on the same held-out trials. The first is the
# reference for the paired comparison.
read_predictions_csvs = {
    "1s_base": "logistic_regression_held_out_ellipse_shape_baseline_W_1s_step_0p1s_lead_0s_predictions.csv",
    "1s_new": "logistic_regression_held_out_ellipse_shape_new_W_1s_step_0p1s_lead_0s_predictions.csv",
    "0.5s_new": "logistic_regression_held_out_ellipse_shape_new_W_0p5s_step_0p1s_lead_0s_predictions.csv",
}

# TODO explicit output files (data/processed_data/).
write_events_csv = "switch_delay_events_held_out_ellipse_shape_W_1s_vs_0p5s_step_0p1s_lead_0s.csv"
write_trials_csv = "switch_delay_trials_held_out_ellipse_shape_W_1s_vs_0p5s_step_0p1s_lead_0s.csv"

probability_threshold = 0.5  # TODO P(Fine) above this = Fine, (0, 1)
hold_s = 0.3  # TODO a switch counts once P holds the new side this long [s]
# TODO label must stay constant this long before / after a change for
# its delay to be measured; the switch is searched in the same span [s].
look_back_s = 1.0
look_ahead_s = 2.0
lag_range_s = 1.0  # TODO lag scan from -this to +this [s]
window_step_s = 0.1  # TODO must equal the stage-1 window_step_s [s]
# -------------------- End User Settings --------------------

trial_columns = ["subject", "bandwidth", "direction", "shape"]


def debounce(t_s, side_fine):
    """Predicted side after a hold_s debounce, and the switch indices
    (switch time = first sample of the held new side)."""
    state_fine = np.empty_like(side_fine)
    state = side_fine[0]
    switch_index = []
    for i in range(side_fine.size):
        if side_fine[i] != state:
            hold = (t_s >= t_s[i]) & (t_s < t_s[i] + hold_s)
            if np.all(side_fine[hold] == side_fine[i]):
                state = side_fine[i]
                switch_index.append(i)
        state_fine[i] = state
    return state_fine, np.array(switch_index, dtype=int)


def evaluate_trial(trial):
    """Delay per stable label change, plus one summary row."""
    t_s = trial["window_end_s"].to_numpy()
    index = trial["window_index"].to_numpy()
    label_fine = (trial["trial_class_label"] == "Fine").to_numpy()
    p_fine = trial["probability_Fine"].to_numpy()
    state_fine, switch_index = debounce(t_s, p_fine > probability_threshold)
    switch_t_s = t_s[switch_index]

    # Label changes; delay measured only where the label is stable around.
    change_index = np.flatnonzero(label_fine[1:] != label_fine[:-1]) + 1
    events = []
    for i in change_index:
        tau_s, new_fine = t_s[i], label_fine[i]
        before = (t_s >= tau_s - look_back_s) & (t_s < tau_s)
        after = (t_s >= tau_s) & (t_s <= tau_s + look_ahead_s)
        if index[i] - index[i - 1] != 1 or t_s[0] > tau_s - look_back_s or \
                t_s[-1] < tau_s + look_ahead_s or \
                np.any(label_fine[before] == new_fine) or \
                np.any(label_fine[after] != new_fine):
            continue
        # Rounded so events pair across builds (e.g. 1 s vs 0.5 s window).
        event = dict(change_time_s=round(float(tau_s), 3),
                     kind="enter Fine" if new_fine else "leave Fine",
                     status="missed", delay_s=np.nan)
        search_start = np.flatnonzero(before)[0]
        found = switch_t_s[(switch_t_s >= tau_s - look_back_s) &
                           (switch_t_s <= tau_s + look_ahead_s)]
        if state_fine[max(search_start - 1, 0)] == new_fine:
            event["status"] = "already_new"
        elif found.size:
            event.update(status="measured", delay_s=found[0] - tau_s)
        events.append(event)

    # Switches with no same-direction label change nearby.
    change_t_s, change_fine = t_s[change_index], label_fine[change_index]
    unmatched_count = sum(
        not np.any((change_fine == state_fine[j]) &
                   (t_s[j] >= change_t_s - look_back_s) &
                   (t_s[j] <= change_t_s + look_ahead_s))
        for j in switch_index)

    # Lag scan: AUC of P(t + lag) vs label(t); + best lag = P is late.
    p_by_index = pd.Series(p_fine, index=index)
    lag_count = int(round(lag_range_s / window_step_s))
    lags = np.arange(-lag_count, lag_count + 1)
    auc = np.full(lags.size, np.nan)
    for n, k in enumerate(lags):
        shifted = p_by_index.reindex(index + k).to_numpy()
        ok = np.isfinite(shifted)
        if np.unique(label_fine[ok]).size == 2:
            auc[n] = roc_auc_score(label_fine[ok], shifted[ok])
    best = np.nanargmax(auc) if np.isfinite(auc).any() else None

    duration_min = t_s.size * window_step_s / 60.0
    summary = dict(
        duration_min=duration_min,
        label_changes_per_min=change_index.size / duration_min,
        p_switches_per_min=switch_index.size / duration_min,
        unmatched_switches_per_min=unmatched_count / duration_min,
        auc_lag0=auc[lags == 0][0],
        best_lag_s=np.nan if best is None else lags[best] * window_step_s,
        auc_best=np.nan if best is None else auc[best])
    return events, summary


def median_text(values):
    values = values.dropna()
    return (f"{values.median():+.2f} s (IQR {values.quantile(.25):+.2f} "
            f"to {values.quantile(.75):+.2f}), n={values.size}")


def print_summary(events, trials):
    print("\nSwitch delay after a hand-label change (+ late, - early):")
    for (model, kind), g in events.groupby(["model", "kind"], sort=False):
        counts = g["status"].value_counts()
        print(f"  {model:<9} {kind:<10}: {median_text(g.delay_s)} | "
              f"missed {counts.get('missed', 0)}, already switched "
              f"{counts.get('already_new', 0)}, of {len(g)}")

    reference = events["model"].iloc[0]
    keys = trial_columns + ["change_time_s", "kind"]
    for model in events["model"].unique()[1:]:
        paired = events[events.model == model].merge(
            events[events.model == reference], on=keys, suffixes=("", "_ref"))
        for kind, g in paired.groupby("kind"):
            print(f"  paired {model} - {reference}, {kind}: "
                  f"{median_text(g.delay_s - g.delay_s_ref)}")

    print("\nMedian delay [s] by bandwidth and direction:")
    print(events.pivot_table(
        index=["model", "kind"], columns=["bandwidth", "direction"],
        values="delay_s", aggfunc="median").round(2).to_string())

    print("\nPer trial, median over trials:")
    print(trials.groupby("model", sort=False)[[
        "best_lag_s", "auc_lag0", "auc_best", "p_switches_per_min",
        "unmatched_switches_per_min", "label_changes_per_min",
    ]].median().round(2).to_string())


def main() -> None:
    start_time_s = time.perf_counter()
    read_paths = {model: PROCESSED_DATA_DIRECTORY / name
                  for model, name in read_predictions_csvs.items()}
    events_path = PROCESSED_DATA_DIRECTORY / write_events_csv
    trials_path = PROCESSED_DATA_DIRECTORY / write_trials_csv
    for path in read_paths.values():
        print(f"Input:  {path}")
    print(f"Output: {events_path}")
    print(f"Output: {trials_path}")

    event_rows, trial_rows = [], []
    for model, path in read_paths.items():
        predictions = pd.read_csv(path)
        for keys, trial in predictions.groupby(trial_columns):
            info = {"model": model, **dict(zip(trial_columns, keys))}
            events, summary = evaluate_trial(trial.sort_values("window_index"))
            event_rows += [{**info, **event} for event in events]
            trial_rows.append({**info, **summary})
    events = pd.DataFrame(event_rows)
    trials = pd.DataFrame(trial_rows)

    print(f"\n{trials.groupby('model').size().iloc[0]} test trials per model")
    print_summary(events, trials)

    events.to_csv(events_path, index=False)
    trials.to_csv(trials_path, index=False)
    print(f"\nTotal time: {time.perf_counter() - start_time_s:.1f} s")


if __name__ == "__main__":
    main()
