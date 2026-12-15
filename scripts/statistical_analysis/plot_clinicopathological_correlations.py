#!/usr/bin/env python3
"""Plot Spearman correlations of DoMore-v1-PCa scores with clinical features."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import spearmanr


SCORE_COLUMNS = (
    ("DoMore-v1-PCa_10x_score", "probability_label_1_10x"),
    ("DoMore-v1-PCa_40x_score", "probability_label_1_40x"),
)
FEATURES = (
    (("age_10", "age"), "Age", None),
    (("psa", "psa_preop_log2"), "Preoperative PSA", None),
    (("gleason_grade_group",), "Gleason grade group", (1, 2, 3, 4, 5)),
    (("epe",), "Extraprostatic extension", (0, 1)),
    (("svi",), "Seminal vesicle invasion", (0, 1)),
    (("surgical_margins",), "Positive surgical margins", (0, 1)),
    (("lni",), "Lymph node involvement", (0, 1)),
)
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42


def numeric_value(value, column, levels):
    raw = value.strip().lower()
    if raw in ("", "na", "nan", "n/a"):
        return np.nan
    if levels == (0, 1):
        raw = {"false": "0", "true": "1"}.get(raw, raw)
    try:
        number = float(raw)
    except ValueError:
        number = np.nan
    if not np.isfinite(number):
        raise ValueError(f"{column} contains invalid values; use the template encoding or leave them blank.")
    if levels is not None and number not in levels:
        raise ValueError(f"{column} must use values from {levels}.")
    return number


def read_cohort(input_csv, features=FEATURES):
    with input_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = [column.lower() for column in (reader.fieldnames or [])]
        available = set(columns)
        if len(available) != len(columns):
            raise ValueError("The input CSV has duplicate column names.")

        def find_column(names):
            return next((name for name in names if name.lower() in available), names[0])

        score_columns = tuple(find_column(names) for names in SCORE_COLUMNS)
        selected = [(find_column(names), levels) for names, _, levels in features]
        required = {"patient_id", *(column.lower() for column in score_columns),
                    *(column for column, _ in selected)}
        missing = required - available
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}.")
        reader.fieldnames = columns
        cohort = list(reader)
    if not cohort:
        raise ValueError("The input CSV has headers but no patient rows.")
    if any(None in row or any(row[column] is None for column in required) for row in cohort):
        raise ValueError("Each patient row must contain all required CSV fields, including blank values.")
    patient_ids = [row["patient_id"].strip() for row in cohort]
    if "" in patient_ids or len(set(patient_ids)) != len(patient_ids):
        raise ValueError("Expected one row per patient with a nonempty, unique patient_id.")

    def numeric_column(column, levels=None):
        return np.array([numeric_value(row[column.lower()], column, levels) for row in cohort])

    score_10x, score_40x = (numeric_column(column) for column in score_columns)
    for column, scores in zip(score_columns, (score_10x, score_40x)):
        if np.any((scores < 0) | (scores > 1)):
            raise ValueError(f"{column} must contain probabilities in [0, 1].")
    score = (score_10x + score_40x) / 2
    variables = {column: numeric_column(column, levels) for column, levels in selected}
    return score, variables


def correlate(score, feature, bootstrap_resamples=BOOTSTRAP_RESAMPLES):
    complete = np.isfinite(score) & np.isfinite(feature)
    paired_score = score[complete]
    paired_feature = feature[complete]
    count = len(paired_score)
    result = dict(n=count, rho=None, ci_lower=None, ci_upper=None, p_value=None,
                  n_bootstrap_valid=0, status="ok")
    if count < 3:
        return dict(result, status="fewer than three complete pairs")
    if np.ptp(paired_score) == 0 or np.ptp(paired_feature) == 0:
        return dict(result, status="constant score or feature")

    estimate = spearmanr(paired_score, paired_feature)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_rhos = []
    for _ in range(bootstrap_resamples):
        indices = rng.integers(0, count, size=count)
        sampled_score = paired_score[indices]
        sampled_feature = paired_feature[indices]
        if np.ptp(sampled_score) != 0 and np.ptp(sampled_feature) != 0:
            bootstrap_rhos.append(spearmanr(sampled_score, sampled_feature).statistic)

    result.update(rho=estimate.statistic, p_value=estimate.pvalue, n_bootstrap_valid=len(bootstrap_rhos))
    if bootstrap_rhos:
        result["ci_lower"], result["ci_upper"] = np.percentile(bootstrap_rhos, [2.5, 97.5])
    else:
        result["status"] = "no valid bootstrap resamples"
    return result


def save_forest_plot(results, output_path):
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    axes.axvline(0, color="0.5", linestyle="--", linewidth=1)
    labels = []
    for position, row in enumerate(results):
        labels.append(f"{row['label']} (n={row['n']})")
        if row["rho"] is None:
            axes.text(0.52, position, "Not estimable", transform=axes.get_yaxis_transform(),
                      va="center", color="0.4")
            continue
        if row["ci_lower"] is not None:
            axes.hlines(position, row["ci_lower"], row["ci_upper"], color="#176b68", linewidth=2)
        axes.plot(row["rho"], position, "o", color="#176b68", markersize=6)

    axes.set_yticks(range(len(labels)), labels)
    axes.set_ylim(len(labels) - 0.5, -0.5)
    axes.set_xticks(np.linspace(-1, 1, 5))
    axes.set_xlim(-1.04, 1.04)
    axes.set_xlabel(r"Spearman's rank correlation ($\rho$) with 95% bootstrap CI")
    axes.set_title("DoMore-v1-PCa and clinicopathological features", loc="left")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.savefig(output_path, dpi=300)


def main(argv=None):
    feature_specs = {name: (label, levels) for names, label, levels in FEATURES for name in names}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True, help="Clinical CSV with one row per patient")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the results and plot")
    parser.add_argument("--features", nargs="+", choices=feature_specs,
                        help="Clinical columns to analyze in the order given (default: all seven features)")
    args = parser.parse_args(argv)
    features = FEATURES
    if args.features is not None:
        if len(set(args.features)) != len(args.features):
            parser.error("--features must not contain duplicate columns.")
        features = [((name,), *feature_specs[name]) for name in args.features]

    try:
        score, variables = read_cohort(args.input_csv, features)
        results = [
            dict(feature=column, label=feature_specs[column][0], **correlate(score, values))
            for column, values in variables.items()
        ]
        args.output_dir.mkdir(parents=True, exist_ok=False)
        save_forest_plot(results, args.output_dir / "clinicopathological_correlations.png")
        with (args.output_dir / "clinicopathological_correlations.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    except (csv.Error, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote Spearman correlations and forest plot to {args.output_dir}.")


if __name__ == "__main__":
    main()