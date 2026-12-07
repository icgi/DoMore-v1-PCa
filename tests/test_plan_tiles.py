import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import yaml

from scripts.plan_tiles import CONFIG, main, plan_case, write_segmentation_overlay
from scripts.run_pipeline import archive_segmentation_artifacts
from scripts.tiling_core import extract_tiles


class PlanCaseTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.case = Path(directory.name) / "slide-01"
        downsampled = self.case / "downsampled_scan"
        downsampled.mkdir(parents=True)
        (self.case / "run_metadata.json").write_text(json.dumps({"scan": "slide.01.svs"}))
        (downsampled / "slide-01.json").write_text(json.dumps({
            "target_height": 300, "target_width": 300,
            "lvl0_height": 6000, "lvl0_width": 6000,
            "lvl0_mpp-x": 0.25, "lvl0_mpp-y": 0.25,
            "lvl0_start_col": 17, "lvl0_start_row": 23,
        }))
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.mask = np.zeros((300, 300), dtype=np.uint8)
        self.mask[10:220, 10:220] = 255
        self.mask_path = self.case / "result_segmentation.png"
        self.assertTrue(cv2.imwrite(str(self.mask_path), self.mask))
        self.reference_path = downsampled / "slide-01.png"

    def test_plans_lowres_using_saved_geometry(self):
        plan = plan_case(self.case, self.cfg)

        self.assertEqual(plan["locations"], [[2946, 2946]])
        self.assertEqual(plan["tile_sizes"], {"LOWRES": 1964})
        self.assertEqual(plan["bounds"], {"x": 17, "y": 23, "width": 6000, "height": 6000})

    def test_archived_details_allow_identical_plans_and_overlay(self):
        reference = np.full((300, 300, 3), (64, 96, 128), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.reference_path), reference))
        resolutions = ("LOWRES", "HIGHRES")
        plans = [plan_case(self.case, self.cfg, resolution) for resolution in resolutions]
        original_overlay = write_segmentation_overlay(self.case).read_bytes()
        (self.case / "segmentation_overlay.png").unlink()

        archive_segmentation_artifacts(self.case.parent, [self.case.name])

        self.assertEqual([plan_case(self.case, self.cfg, resolution) for resolution in resolutions], plans)
        self.assertEqual(write_segmentation_overlay(self.case).read_bytes(), original_overlay)

    def test_highres_cli_writes_a_separate_plan_at_study_spacing(self):
        output = self.case / "plans"
        output.mkdir()
        lowres = output / f"{self.case.name}.json"
        lowres.write_text("existing low-resolution plan")
        argv = ["plan_tiles.py", "--input", str(self.case), "--output", str(output),
                "--resolution", "HIGHRES"]
        with patch.object(sys, "argv", argv):
            main()

        plan = json.loads((output / f"{self.case.name}_HIGHRES.json").read_text())
        self.assertEqual(len(plan["locations"]), 49)
        self.assertEqual(plan["tile_sizes"], {"HIGHRES": 492})
        self.assertEqual(plan["target_mpp"], 0.2398)
        self.assertEqual(lowres.read_text(), "existing low-resolution plan")

    def test_rejects_mask_on_a_different_grid(self):
        self.assertTrue(cv2.imwrite(str(self.mask_path), self.mask[:100]))
        with self.assertRaisesRegex(ValueError, "Mask dimensions"):
            plan_case(self.case, self.cfg)

    def test_extracts_both_resolutions_and_writes_one_overlay(self):
        output = self.case / "out"
        slide = self.case / "slide.01.svs"
        slide.touch()
        reference = np.full((300, 300, 3), (64, 96, 128), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(self.reference_path), reference))
        original = [path.read_bytes() for path in (self.reference_path, self.mask_path)]
        argv = ["plan_tiles.py", "--input", str(self.case), "--slides", str(slide),
                "--output", str(output), "--resolution", "BOTH", "--segmentation-overlay"]
        with patch.object(sys, "argv", argv), patch("scripts.plan_tiles.tiling_core.extract_tiles") as extract:
            main()

        self.assertEqual(extract.call_count, 2)
        for call, resolution, size in zip(extract.call_args_list, ("LOWRES", "HIGHRES"), (1964, 492)):
            path, plan, directory = call.args
            self.assertEqual(path, slide)
            self.assertEqual(plan["tile_sizes"], {resolution: size})
            self.assertEqual(directory, output / self.case.name / resolution)

        overlay = cv2.imread(str(self.case / "segmentation_overlay.png"))
        self.assertEqual(overlay.shape, reference.shape)
        np.testing.assert_array_equal(overlay[10, 100], [255, 255, 0])
        np.testing.assert_array_equal(overlay[100, 100], reference[100, 100])
        np.testing.assert_array_equal(overlay[250, 250], reference[250, 250])
        self.assertEqual([path.read_bytes() for path in (self.reference_path, self.mask_path)], original)

    def test_rejects_overlay_when_reference_is_on_a_different_grid(self):
        self.assertTrue(cv2.imwrite(str(self.reference_path), self.mask[:100]))
        with self.assertRaisesRegex(ValueError, "does not match the mask dimensions"):
            write_segmentation_overlay(self.case)
        self.assertFalse((self.case / "segmentation_overlay.png").exists())

    def test_extraction_uses_level_zero_origin_and_preserves_rgb(self):
        plan = plan_case(self.case, self.cfg, "HIGHRES")
        plan["locations"] = [[738, 738]]
        output = self.case / "tiles"
        with patch("openslide.OpenSlide") as reader:
            slide = reader.return_value.__enter__.return_value
            slide.dimensions = (6017, 6023)
            slide.read_region.return_value = Image.new("RGB", (492, 492), (20, 40, 60))
            extract_tiles(self.case / "slide.01.svs", plan, output)

        slide.read_region.assert_called_once_with((509, 515), 0, (492, 492))
        with Image.open(output / "tile_000000_x738_y738.png") as tile:
            self.assertEqual(tile.size, (512, 512))
            self.assertEqual(tile.getpixel((0, 0)), (20, 40, 60))