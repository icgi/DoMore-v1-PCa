import csv
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/summarize_prognosis.py"
SPEC = importlib.util.spec_from_file_location("summarize_prognosis", SCRIPT)
prognosis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prognosis)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_dir(self, resolution, rows, model_sha256=None):
        folder = self.root / resolution
        folder.mkdir(exist_ok=True)
        config = prognosis.CONFIG_DIR / f"inference_{resolution.lower()}.json"
        metadata = {"resolution": resolution, "model_sha256": model_sha256 or json.loads(config.read_text())["sha256"]}
        (folder / "run_metadata.json").write_text(json.dumps(metadata))
        with (folder / "inference_results.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["UnitKey", "ensemble"])
            writer.writerows(rows)
        return folder

    def test_pairs_by_key_not_row_order(self):
        lowres = self.run_dir("LOWRES", [("patient_b", "0.47400000000000001"), ("patient_a", "0.1")])
        highres = self.run_dir("HIGHRES", [("patient_a", "0.2"), ("patient_b", "0.419")])
        self.assertEqual(prognosis.pair_scores(lowres, highres), [
            ("patient_a", Decimal("0.1"), Decimal("0.2")),
            ("patient_b", Decimal("0.47400000000000001"), Decimal("0.419")),
        ])

    def test_rejects_unpaired_or_swapped_runs(self):
        lowres = self.run_dir("LOWRES", [("patient_a", "0.1")])
        highres = self.run_dir("HIGHRES", [("patient_b", "0.2")])
        with self.assertRaisesRegex(ValueError, "Patient keys do not match"):
            prognosis.pair_scores(lowres, highres)
        with self.assertRaisesRegex(ValueError, "Expected a LOWRES inference run"):
            prognosis.pair_scores(highres, lowres)

    def test_rejects_duplicates_and_invalid_scores(self):
        folder = self.run_dir("LOWRES", [("patient_a", "0.1"), ("patient_a", "0.2")])
        with self.assertRaisesRegex(ValueError, "duplicate UnitKey"):
            prognosis.load_scores(folder, "LOWRES")
        for score in ("", "NaN", "inf", "-0.1", "1.1"):
            with self.subTest(score=score), self.assertRaises(ValueError):
                prognosis.load_scores(self.run_dir("LOWRES", [("patient_a", score)]), "LOWRES")

    def test_rejects_wrong_model(self):
        folder = self.run_dir("LOWRES", [("patient_a", "0.1")], model_sha256="unexpected")
        with self.assertRaisesRegex(ValueError, "Model SHA-256 does not match"):
            prognosis.load_scores(folder, "LOWRES")

    def test_classifies_unrounded_scores_at_and_above_cutoffs(self):
        cases = (
            ("0.474", "0.419", ("Good", "Good", "Good")),
            ("0.47400000000000001", "0.41900000000000001", ("Poor", "Poor", "Poor")),
            ("0.475", "0.418", ("Poor", "Good", "Uncertain")),
            ("0.473", "0.420", ("Good", "Poor", "Uncertain")),
        )
        for score_10x, score_40x, expected in cases:
            with self.subTest(score_10x=score_10x, score_40x=score_40x):
                self.assertEqual(prognosis.prognosis_classes(Decimal(score_10x), Decimal(score_40x)), expected)

    def test_cli_writes_named_scores_without_overwriting(self):
        lowres = self.run_dir("LOWRES", [("patient_a", "0.47400000000000001")])
        highres = self.run_dir("HIGHRES", [("patient_a", "0.419")])
        output = self.root / "prognosis.csv"
        command = [sys.executable, "-B", str(SCRIPT), "--lowres", str(lowres), "--highres", str(highres),
                   "--output", str(output)]
        subprocess.run(command, check=True, capture_output=True)
        with output.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows, [{
            "UnitKey": "patient_a",
            "DoMore-v1-PCa_10x_score": "0.47400000000000001",
            "DoMore-v1-PCa_40x_score": "0.419",
            "DoMore-v1-PCa_10x_class": "Poor",
            "DoMore-v1-PCa_40x_class": "Good",
            "DoMore-v1-PCa_combined_class": "Uncertain",
        }])
        original = output.read_bytes()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(output.read_bytes(), original)

    def write_patient_report(self, unit_key, rows, header=prognosis.COLUMNS):
        folder = self.root / unit_key
        folder.mkdir(exist_ok=True)
        with (folder / "prognosis.csv").open("w", newline="") as handle:
            csv.writer(handle).writerows([header, *rows])

    def test_combines_selected_reports_in_order_without_changing_values(self):
        earlier = ["patient_b", "0.47400000000000001", "0.419", "Poor", "Good", "Uncertain"]
        later = ["0007", "0.1", "0.20", "Good", "Good", "Good"]
        self.write_patient_report("patient_b", [earlier])
        self.write_patient_report("0007", [later])
        self.write_patient_report("unrelated", [], header=["not selected"])

        output = prognosis.combine_patient_reports(self.root, ("patient_b", "0007"))
        with output.open(newline="") as handle:
            self.assertEqual(list(csv.reader(handle)), [list(prognosis.COLUMNS), earlier, later])
        original = output.read_bytes()
        with self.assertRaises(FileExistsError):
            prognosis.combine_patient_reports(self.root, ("0007",))
        self.assertEqual(output.read_bytes(), original)

    def test_invalid_patient_report_does_not_publish_a_partial_csv(self):
        first = ["patient_a", "0.1", "0.2", "Good", "Good", "Good"]
        second = ["patient_b", "0.3", "0.4", "Good", "Good", "Good"]
        self.write_patient_report("patient_a", [first])
        for header, rows in ((["UnitKey"], [second]), (prognosis.COLUMNS, [first]),
                             (prognosis.COLUMNS, [second, second]), (prognosis.COLUMNS, [second[:-1]])):
            with self.subTest(header=header, rows=rows):
                self.write_patient_report("patient_b", rows, header=header)
                with self.assertRaises(ValueError):
                    prognosis.combine_patient_reports(self.root, ("patient_a", "patient_b"))
                self.assertFalse((self.root / "prognosis.csv").exists())
                self.assertFalse(list(self.root.glob(".prognosis-*")))