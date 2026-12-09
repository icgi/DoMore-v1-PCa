"""Analyze paired 10x/40x prognosis with Kaplan-Meier plots and survival statistics."""

import argparse
import csv
import math
import os
from pathlib import Path

from scripts.summarize_prognosis import COLUMNS, combine_patient_reports
from scripts.statistical_analysis.survival_statistics import save_survival_statistics


GROUPS = {
    "Good": ("Good prognosis", "green"),
    "Uncertain": ("Uncertain", "blue"),
    "Poor": ("Poor prognosis", "red"),
}
OUTCOME_COLUMNS = ("patient_id", "time_to_event", "event")
EVENT_VALUES = {"0": 0, "false": 0, "1": 1, "true": 1}


def load_survival_cohort(prognosis, outcomes_csv):
    with prognosis.open(encoding="utf-8", newline="") as handle:
        predictions = {row["UnitKey"]: row for row in csv.DictReader(handle)}

    unknown_count = sum(row[COLUMNS[-1]] not in GROUPS for row in predictions.values())
    if unknown_count:
        raise ValueError(f"Invalid combined prognosis class for {unknown_count} patient(s).")

    cohort = []
    matched = set()
    with outcomes_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if any((reader.fieldnames or []).count(column) != 1 for column in OUTCOME_COLUMNS):
            raise ValueError("Outcomes CSV must include one patient_id, time_to_event, and event column each.")
        for row in reader:
            patient_id = row["patient_id"]
            if not patient_id or not patient_id.strip():
                raise ValueError(f"Blank patient_id at outcomes CSV line {reader.line_num}.")
            if patient_id not in predictions:
                continue
            if patient_id in matched:
                raise ValueError(f"Duplicate patient_id for the prognosis cohort at outcomes CSV line {reader.line_num}.")
            try:
                duration = float(row["time_to_event"])
            except (TypeError, ValueError):
                duration = math.nan
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(f"Expected finite, nonnegative time_to_event at outcomes CSV line {reader.line_num}.")
            event = EVENT_VALUES.get((row["event"] or "").strip().lower())
            if event is None:
                raise ValueError(f"Expected event 0/1 or False/True at outcomes CSV line {reader.line_num}.")
            cohort.append({**predictions[patient_id], "time_to_event": duration, "event": event})
            matched.add(patient_id)

    missing_count = len(predictions) - len(matched)
    if missing_count:
        raise ValueError(f"Missing outcomes for {missing_count} of {len(predictions)} prognosis patient(s).")
    return cohort


def group_survival(cohort):
    groups = {name: [] for name in GROUPS}
    for row in cohort:
        groups[row[COLUMNS[-1]]].append((row["time_to_event"], row["event"]))
    return groups


def fit_kaplan_meier(groups):
    from lifelines import KaplanMeierFitter

    fitters = {}
    for group, (label, _) in GROUPS.items():
        if groups[group]:
            durations, events = zip(*groups[group])
            fitters[group] = KaplanMeierFitter().fit(durations, event_observed=events, label=label)
    return fitters


def kaplan_meier_combined(groups, *, fitters=None):
    from lifelines.plotting import add_at_risk_counts
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    figure = Figure(figsize=(7.5, 5))
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    if fitters is None:
        fitters = fit_kaplan_meier(groups)
    for group, fitter in fitters.items():
        fitter.plot_survival_function(ax=ax, ci_show=False, color=GROUPS[group][1])

    last_follow_up = max(duration for rows in groups.values() for duration, _ in rows)
    last_tick = max(16, 2 * math.ceil(last_follow_up / 2))
    ticks = range(0, last_tick + 1, 2)
    ax.set_xticks(ticks)
    ax.set_xlim(-0.2, last_tick + 0.1)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=""))
    ax.set_xlabel("Years after surgery")
    ax.set_ylabel("Biochemical recurrence-free survival (%)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    add_at_risk_counts(*fitters.values(), ax=ax, xticks=ticks, rows_to_show=["At risk"],
                       at_risk_count_from_start_of_period=False)
    figure.tight_layout()
    return figure


def save_plots(figure, output_dir):
    figure.savefig(output_dir / "kaplan_meier_combined.png", bbox_inches="tight", dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prognosis-root", type=Path, required=True, help="Batch directory with per-patient reports")
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory outside the batch")
    parser.add_argument("--outcomes-csv", type=Path, help="Optional patient_id, time_to_event (years), and event CSV")
    args = parser.parse_args()

    os.umask(0o077)
    try:
        prognosis_root = args.prognosis_root.resolve()
        output_dir = args.output_dir.resolve()
        if not prognosis_root.is_dir():
            raise ValueError(f"Prognosis root is not a directory: {prognosis_root}")
        if output_dir == prognosis_root or prognosis_root in output_dir.parents:
            raise ValueError("Choose an output directory outside the source batch.")
        patients = sorted(path.parent.name for path in prognosis_root.glob("*/prognosis.csv") if path.is_file())
        if not patients:
            raise ValueError(f"No per-patient prognosis.csv files found under {prognosis_root}.")
        output_dir.mkdir(parents=True, exist_ok=False)
        prognosis = combine_patient_reports(prognosis_root, patients, output=output_dir / "prognosis.csv")
        print(f"Wrote {len(patients)} patient rows to {prognosis}", flush=True)

        if args.outcomes_csv is None:
            print("No --outcomes-csv supplied; skipped Kaplan-Meier plot and survival statistics.")
            return

        cohort = load_survival_cohort(prognosis, args.outcomes_csv)
        groups = group_survival(cohort)
        try:
            fitters = fit_kaplan_meier(groups)
            save_plots(kaplan_meier_combined(groups, fitters=fitters), output_dir)
            save_survival_statistics(cohort, groups, fitters, output_dir)
        except ImportError as error:
            raise ValueError("Survival analysis requires the packages in requirements-statistics.txt.") from error
        counts = ", ".join(f"{group}: {len(rows)}" for group, rows in groups.items())
        print(f"Wrote combined Kaplan-Meier PNG and four statistics CSVs to {output_dir} ({counts}).")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Kaplan-Meier export error: {error}\n")


if __name__ == "__main__":
    main()