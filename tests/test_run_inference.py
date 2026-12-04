import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_inference.py"
SPEC = importlib.util.spec_from_file_location("run_inference", SCRIPT)
inference = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inference)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.manifest = self.root / "patients.json"

    def slide(self, name, resolution="LOWRES", filenames=("tile.png",)):
        path = self.root / name / resolution
        path.mkdir(parents=True)
        for filename in filenames:
            (path / filename).touch()
        return path

    def load(self, entries):
        self.manifest.write_text(json.dumps(entries))
        return inference.load_patients(self.manifest, "LOWRES")

    def test_explicit_multislide_grouping_deduplicates_paths(self):
        first = self.slide("slide_a", filenames=("tile_2.png", "tile_1.png"))
        second = self.slide("slide_b")
        other = self.slide("slide_c")
        patients = self.load([
            {"UnitKey": "patient_b", "ScanPaths": [str(other)]},
            {"UnitKey": "patient_a", "ScanPaths": ["slide_a/LOWRES", str(second)]},
            {"UnitKey": "patient_a", "ScanPaths": [str(first)]},
        ])
        self.assertEqual(list(patients), ["patient_a", "patient_b"])
        self.assertEqual(patients["patient_a"], [first / "tile_1.png", first / "tile_2.png", second / "tile.png"])

    def test_rejects_empty_and_wrong_resolution_directories(self):
        empty = self.slide("slide_a", filenames=())
        highres = self.slide("slide_b", resolution="HIGHRES")
        for path, error in ((empty, "no PNG tiles"), (highres, "expected a LOWRES")):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, error):
                self.load([{"UnitKey": "patient_a", "ScanPaths": [str(path)]}])

    def test_rejects_slide_in_two_groups(self):
        folder = self.slide("slide_a")
        with self.assertRaisesRegex(ValueError, "more than one patient"):
            self.load([
                {"UnitKey": "patient_a", "ScanPaths": [str(folder)]},
                {"UnitKey": "patient_b", "ScanPaths": [str(folder)]},
            ])

    def test_rejects_unsafe_key_and_empty_manifest(self):
        with self.assertRaisesRegex(ValueError, "filename-safe"):
            self.load([{"UnitKey": "../patient_a", "ScanPaths": ["slide_a/LOWRES"]}])
        with self.assertRaisesRegex(ValueError, "nonempty JSON list"):
            self.load([])

    def test_rejects_unpinned_model(self):
        path = self.root / "ensemble.pb"
        path.write_bytes(b"not the pinned 10x ensemble")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inference.load_model(path)

    def test_pinned_model_selects_matching_resolution(self):
        slides = {resolution: self.slide("slide_a", resolution) for resolution in ("LOWRES", "HIGHRES")}
        configs = []
        for config in inference.MODEL_CONFIGS:
            info = json.loads(config.read_text())
            info["sha256"] = hashlib.sha256(info["resolution"].encode()).hexdigest()
            test_config = self.root / config.name
            test_config.write_text(json.dumps(info))
            configs.append(test_config)

        model = self.root / "ensemble.pb"
        with patch.object(inference, "MODEL_CONFIGS", configs):
            for resolution, other in (("LOWRES", "HIGHRES"), ("HIGHRES", "LOWRES")):
                with self.subTest(resolution=resolution):
                    model.write_bytes(resolution.encode())
                    info, graph = inference.load_model(model)
                    self.assertEqual(graph, resolution.encode())
                    self.assertEqual(info["resolution"], resolution)
                    self.manifest.write_text(json.dumps([{"UnitKey": "patient_a", "ScanPaths": [str(slides[resolution])]}]))
                    self.assertEqual(inference.load_patients(self.manifest, info["resolution"]),
                                     {"patient_a": [slides[resolution] / "tile.png"]})
                    with self.assertRaisesRegex(ValueError, f"expected a {other}"):
                        inference.load_patients(self.manifest, other)


class PredictionTests(unittest.TestCase):
    def test_pools_all_tile_features_before_classification(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required for the prediction check.")

        features = (np.array([0, 1, 4], dtype=np.float32)[:, None, None]
                    + np.arange(5, dtype=np.float32)[None, :, None])

        def classify(session, batch):
            probability = 1.0 / (1.0 + np.exp(-batch[..., 0]))
            return np.stack((1.0 - probability, probability), axis=-1)

        model = Mock()
        model.classify.side_effect = classify
        for batch_size in (1, 2, 3):
            with self.subTest(batch_size=batch_size):
                model.batches.return_value = (features[start:start + batch_size]
                                              for start in range(0, len(features), batch_size))
                tile_scores, patient_scores = inference.predict_patient(model, None, [None] * 3)
                np.testing.assert_array_equal(tile_scores, classify(None, features))
                expected = classify(None, features.mean(axis=0, keepdims=True))[0, :, 1]
                np.testing.assert_array_equal(patient_scores, expected)
                self.assertFalse(np.allclose(patient_scores, tile_scores[..., 1].mean(axis=0)))