"""Aggregate statistics for the matched 10x/40x survival cohort."""

import csv
from decimal import Decimal, InvalidOperation
import warnings

from scripts.summarize_prognosis import COLUMNS


GROUP_RISK = {"Good": 0, "Uncertain": 1, "Poor": 2}
COX_TERMS = {"Poor": "agree_poor", "Uncertain": "uncertain"}
COX_COLUMNS = ("coef", "se(coef)", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "z", "p")


def write_rows(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def concordance_row(label, frame, risk):
    from lifelines.utils import concordance_index

    try:
        value = concordance_index(frame["time_to_event"], [-value for value in risk], frame["event"])
    except ZeroDivisionError:
        return label, None, "not estimable: no comparable pairs"
    return label, value, "ok"


def score_ranks(scores):
    values = [Decimal(score) for score in scores]
    if any(not score.is_finite() or not 0 <= score <= 1 for score in values):
        raise ValueError("scores must be finite and in [0, 1]")
    ranks = {score: rank for rank, score in enumerate(sorted(set(values)))}
    return [ranks[score] for score in values]


def concordance_rows(frame, model, cox_frame, cox_status):
    for resolution, score_column, class_column in zip(("10x", "40x"), COLUMNS[1:3], COLUMNS[3:5]):
        label = f"{resolution} continuous"
        try:
            ranks = score_ranks(frame[score_column])
        except (InvalidOperation, ValueError):
            yield label, None, "not estimable: invalid saved score"
        else:
            yield concordance_row(label, frame, ranks)
        label = f"{resolution} binary class"
        risk = frame[class_column].map({"Good": 0, "Poor": 1})
        if risk.isna().any():
            yield label, None, "not estimable: invalid saved resolution class"
        else:
            yield concordance_row(label, frame, risk)
    yield concordance_row("combined ordered class", frame, frame["group"].map(GROUP_RISK))
    label = "combined fitted Cox model (apparent)"
    if model is None:
        yield label, None, cox_status
    else:
        yield concordance_row(label, frame, model.predict_log_partial_hazard(cox_frame))


def comparison_status(frame):
    events = frame[frame["event"] == 1]
    if events.empty:
        return "not estimable: no observed events"
    follow_up = frame.groupby("group")["time_to_event"].max()
    if len(follow_up) < 2:
        return "not estimable: fewer than two prognosis groups"
    first_event = events["time_to_event"].min()
    if ((follow_up < first_event).any() or
            (frame["time_to_event"] >= first_event).sum() == (events["time_to_event"] == first_event).sum()):
        return "not estimable: no informative risk set spanning all groups"
    return "ok"


def fit_cox(frame, comparison, present):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning
    import numpy as np

    if comparison != "ok":
        return None, None, comparison
    if "Good" not in present:
        return None, None, "not estimable: Good reference group absent"
    if (frame.groupby("group")["event"].sum() == 0).any():
        return None, None, "not estimable: a represented group has no events"

    cox_frame = frame[["time_to_event", "event"]].assign(
        **{term: frame["group"].eq(group) for group, term in COX_TERMS.items() if group in present}
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = CoxPHFitter().fit(cox_frame, duration_col="time_to_event", event_col="event")
    except (ConvergenceError, ConvergenceWarning):
        return None, None, "not estimable: Cox fit did not converge reliably"
    numbers = model.summary[list(COX_COLUMNS)].to_numpy()
    if not np.isfinite(numbers).all() or (numbers[:, 2:5] <= 0).any():
        return None, None, "not estimable: non-finite or degenerate Cox estimates"
    return model, cox_frame, "ok"


def cox_rows(model, cox_status, present):
    for group in ("Uncertain", "Poor"):
        label = f"{group} vs Good"
        if group not in present:
            yield label, *([None] * len(COX_COLUMNS)), f"not estimable: {group} group absent"
        elif model is None:
            yield label, *([None] * len(COX_COLUMNS)), cox_status
        else:
            yield label, *model.summary.loc[COX_TERMS[group], list(COX_COLUMNS)], "ok"


def overall_rows(frame, comparison, model, cox_status):
    from lifelines.statistics import multivariate_logrank_test
    import numpy as np
    from scipy.stats import chi2

    if model is None:
        yield "cox_joint_wald", None, None, None, cox_status
        yield "cox_likelihood_ratio", None, None, None, cox_status
    else:
        coefficients = model.params_.to_numpy()
        degrees = len(coefficients)
        try:
            statistic = float(coefficients @ np.linalg.solve(model.variance_matrix_.to_numpy(), coefficients))
        except np.linalg.LinAlgError:
            statistic = float("nan")
        if np.isfinite(statistic) and statistic >= 0:
            yield "cox_joint_wald", statistic, degrees, chi2.sf(statistic, degrees), "ok"
        else:
            yield "cox_joint_wald", None, degrees, None, "not estimable: invalid Cox covariance"
        result = model.log_likelihood_ratio_test()
        yield "cox_likelihood_ratio", result.test_statistic, result.degrees_freedom, result.p_value, "ok"

    if comparison == "ok":
        result = multivariate_logrank_test(frame["time_to_event"], frame["group"], frame["event"])
        yield "log_rank", result.test_statistic, result.degrees_of_freedom, result.p_value, "ok"
    else:
        yield "log_rank", None, None, None, comparison


def km_rows(groups, fitters):
    for group, rows in groups.items():
        count = len(rows)
        events = sum(event for _, event in rows)
        fitter = fitters.get(group)
        last_follow_up = max((duration for duration, _ in rows), default=None)
        for year in (5, 10):
            at_risk = sum(duration > year for duration, _ in rows)
            survival = lower = upper = None
            if fitter is None:
                status = "not estimable: group absent"
            elif year > last_follow_up:
                status = "not estimable: beyond last follow-up"
            else:
                survival = float(fitter.predict(year))
                lower, upper = fitter.confidence_interval_.asof(year)
                status = "ok"
            yield group, count, events, count - events, year, at_risk, survival, lower, upper, status


def save_survival_statistics(cohort, groups, fitters, output_dir):
    import pandas as pd

    frame = pd.DataFrame(cohort).rename(columns={COLUMNS[-1]: "group"})
    present = {group for group, rows in groups.items() if rows}
    comparison = comparison_status(frame)
    model, cox_frame, cox_status = fit_cox(frame, comparison, present)
    write_rows(output_dir / "concordance.csv", ("predictor", "harrell_c_index", "status"),
               concordance_rows(frame, model, cox_frame, cox_status))
    write_rows(output_dir / "cox_summary.csv", ("contrast", *COX_COLUMNS, "status"),
               cox_rows(model, cox_status, present))
    write_rows(output_dir / "overall_tests.csv", ("test", "chi_square", "df", "p_value", "status"),
               overall_rows(frame, comparison, model, cox_status))
    write_rows(output_dir / "km_summary.csv", ("group", "n", "events", "censored", "year", "at_risk_after_year",
                                             "survival", "lower_95", "upper_95", "status"), km_rows(groups, fitters))