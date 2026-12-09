"""Combine patient-level DoMore-v1-PCa inference scores."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CUTOFF_10X = Decimal("0.474")
CUTOFF_40X = Decimal("0.419")
COLUMNS = (
    "UnitKey",
    "DoMore-v1-PCa_10x_score",
    "DoMore-v1-PCa_40x_score",
    "DoMore-v1-PCa_10x_class",
    "DoMore-v1-PCa_40x_class",
    "DoMore-v1-PCa_combined_class",
)


def load_scores(run_dir, resolution):
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("resolution") != resolution:
        raise ValueError(f"Expected a {resolution} inference run: {run_dir}")
    config = json.loads((CONFIG_DIR / f"inference_{resolution.lower()}.json").read_text(encoding="utf-8"))
    if metadata.get("model_sha256") != config["sha256"]:
        raise ValueError(f"Model SHA-256 does not match the pinned {resolution} ensemble: {run_dir}")

    path = run_dir / "inference_results.csv"
    scores = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not {"UnitKey", "ensemble"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected UnitKey and ensemble columns: {path}")
        for row in reader:
            key = row["UnitKey"]
            if not key or not key.strip() or key in scores:
                raise ValueError(f"Empty or duplicate UnitKey in {path}, row {reader.line_num}")
            try:
                score = Decimal(row["ensemble"])
            except (InvalidOperation, TypeError) as error:
                raise ValueError(f"Invalid ensemble score in {path}, row {reader.line_num}") from error
            if not score.is_finite() or not 0 <= score <= 1:
                raise ValueError(f"Ensemble score must be in [0, 1] in {path}, row {reader.line_num}")
            scores[key] = score
    if not scores:
        raise ValueError(f"No patient scores in {path}")
    return scores


def pair_scores(lowres_dir, highres_dir):
    lowres = load_scores(lowres_dir, "LOWRES")
    highres = load_scores(highres_dir, "HIGHRES")
    if lowres.keys() != highres.keys():
        raise ValueError(f"Patient keys do not match ({len(lowres.keys() - highres.keys())} 10x only, "
                         f"{len(highres.keys() - lowres.keys())} 40x only).")
    return [(key, lowres[key], highres[key]) for key in sorted(lowres)]


def prognosis_classes(score_10x, score_40x):
    label_10x = "Poor" if score_10x > CUTOFF_10X else "Good"
    label_40x = "Poor" if score_40x > CUTOFF_40X else "Good"
    combined = label_10x if label_10x == label_40x else "Uncertain"
    return label_10x, label_40x, combined


def combine_patient_reports(output_root, unit_keys, *, output=None):
    if output is None:
        output = output_root / "prognosis.csv"
    with TemporaryDirectory(prefix=".prognosis-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        with staged.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            for unit_key in unit_keys:
                source = output_root / unit_key / "prognosis.csv"
                with source.open(encoding="utf-8", newline="") as patient_report:
                    reader = csv.reader(patient_report, strict=True)
                    if tuple(next(reader, ())) != COLUMNS:
                        raise ValueError(f"Unexpected prognosis columns: {source}")
                    row = next(reader, ())
                    if (len(row) != len(COLUMNS) or row[0] != unit_key or
                            not all(field.strip() for field in row) or next(reader, None) is not None):
                        raise ValueError(f"Expected one complete prognosis row for {unit_key}: {source}")
                writer.writerow(row)
        os.link(staged, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lowres", type=Path, required=True, help="Completed 10x inference run directory")
    parser.add_argument("--highres", type=Path, required=True, help="Completed 40x inference run directory")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New output CSV path")
    args = parser.parse_args()

    try:
        pairs = pair_scores(args.lowres, args.highres)
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            for key, score_10x, score_40x in pairs:
                writer.writerow((key, score_10x, score_40x, *prognosis_classes(score_10x, score_40x)))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Prognosis summary error: {error}\n")
    print(f"Wrote {len(pairs)} patient rows to {args.output}")


if __name__ == "__main__":
    main()