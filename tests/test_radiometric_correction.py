"""Linear radiometric corrections for the map (Step 6): the corrected bands written beside the originals,
the recipe that says what was done, and the images already up to date that are not written again."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "irdrone_wizard"))

import radiometric_correction as RC  # noqa: E402
import spectral_balance as SB  # noqa: E402
from image_io import imread, imwrite  # noqa: E402


def make_mission(root: Path, numbers=(45, 46)) -> dict:
    folder = root / SB.SOURCE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    quartets = []
    for n in numbers:
        files = {}
        for k, band in enumerate(SB.BANDS, start=1):
            path = folder / f"IRD_{n:04d}_{k}.tif"
            imwrite(path, np.full((20, 30), 1000 * k, np.uint16), [cv2.IMWRITE_TIFF_COMPRESSION, 1])
            files[band] = str(path)
        (folder / f"IRD_{n:04d}_1.exif").write_text("{}", encoding="utf-8")
        quartets.append({"files": files})
    return {"image_quartets": quartets}


def fake_exif(mission, number, band):
    """Image 45 shot at 1/400 s, the others at 1/200 s (twice the exposure factor), every camera."""
    return {"ExposureTime": "1/400" if number == 45 else "1/200", "ISO": 100, "FNumber": 2.8}


class RadiometricCorrectionTest(unittest.TestCase):
    def setUp(self):
        self.mission = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.mission, True)
        patches = [mock.patch.object(SB, "get_exif_for_band", fake_exif),
                   mock.patch.object(SB, "_copy_metadata", lambda pairs: None)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def run_once(self, manifest):
        return RC.apply_to_manifest(self.mission, manifest, log=lambda _: None)

    def test_the_corrected_bands_are_written_and_the_map_points_to_them(self):
        manifest = make_mission(self.mission)
        summary = self.run_once(manifest)
        self.assertEqual((summary["written"], summary["up_to_date"], summary["images"]), (2, 0, 2))
        for quartet in manifest["image_quartets"]:
            for band, path in quartet["files"].items():
                self.assertIn("img_Radiometric_Multispectral", path)
        band = imread(RC.corrected_paths(self.mission, 45)[0], cv2.IMREAD_UNCHANGED)
        self.assertEqual(int(band[0, 0]), 1500)                       # 1000 x (median factor / factor)
        shorter = imread(RC.corrected_paths(self.mission, 46)[1], cv2.IMREAD_UNCHANGED)
        self.assertEqual(int(shorter[0, 0]), 1500)                    # 2000 x 0.75
        original = imread(SB.source_paths(self.mission, 45)[0], cv2.IMREAD_UNCHANGED)
        self.assertEqual(int(original[0, 0]), 1000)                   # the originals are not touched
        self.assertTrue((RC.folder(self.mission) / "IRD_0045_1.exif").is_file())
        self.assertFalse(list(RC.folder(self.mission).glob("*.tmp.tif")))

    def test_an_image_up_to_date_is_not_written_again(self):
        self.run_once(make_mission(self.mission))
        summary = self.run_once(make_mission(self.mission))           # same sources (same content, new files)
        self.assertEqual(summary["written"] + summary["up_to_date"], 2)
        manifest = {"image_quartets": make_mission(self.mission)["image_quartets"]}
        self.run_once(manifest)                                       # sources unchanged since the last run
        summary = self.run_once(manifest)
        self.assertEqual((summary["written"], summary["up_to_date"]), (0, 2))

    def test_a_changed_source_is_written_again(self):
        manifest = make_mission(self.mission)
        self.run_once(manifest)
        imwrite(SB.source_paths(self.mission, 46)[3], np.full((20, 30), 7, np.uint16), [cv2.IMWRITE_TIFF_COMPRESSION, 1])
        summary = self.run_once(manifest)
        self.assertEqual((summary["written"], summary["up_to_date"]), (1, 1))

    def test_another_recipe_writes_everything_again(self):
        manifest = make_mission(self.mission)
        self.run_once(manifest)
        recipe = RC.load_recipe(self.mission)
        recipe["conventions"]["exposure"] = "an_older_convention"
        RC._write_recipe(self.mission, recipe)
        summary = self.run_once(manifest)
        self.assertEqual((summary["written"], summary["up_to_date"]), (2, 0))
        self.assertEqual(RC.load_recipe(self.mission)["conventions"], RC.CONVENTIONS)

    def test_only_the_images_of_the_selection_are_written(self):
        manifest = make_mission(self.mission, numbers=(45, 46, 47))
        manifest["image_quartets"] = manifest["image_quartets"][:1]
        summary = self.run_once(manifest)
        self.assertEqual(summary["images"], 1)
        self.assertEqual(sorted(p.name for p in RC.folder(self.mission).glob("IRD_*_1.tif")), ["IRD_0045_1.tif"])
        self.assertEqual(list(RC.load_recipe(self.mission)["images"]), ["IRD_0045"])

    def test_an_image_without_exif_data_is_kept_and_counted(self):
        manifest = make_mission(self.mission)
        with mock.patch.object(SB, "get_exif_for_band", lambda m, n, b: None):
            summary = self.run_once(manifest)
        self.assertEqual(summary["not_corrected"], 2)
        band = imread(RC.corrected_paths(self.mission, 45)[0], cv2.IMREAD_UNCHANGED)
        self.assertEqual(int(band[0, 0]), 1000)

    def test_a_new_selection_gives_new_references_and_writes_everything_again(self):
        manifest = make_mission(self.mission)
        self.run_once(manifest)
        references = RC.load_recipe(self.mission)["exposure_references"]
        self.assertAlmostEqual(references["VIS"], references["NIR"])
        manifest["image_quartets"] = manifest["image_quartets"][:1]
        summary = self.run_once(manifest)
        self.assertEqual((summary["written"], summary["up_to_date"]), (1, 0))
        band = imread(RC.corrected_paths(self.mission, 45)[0], cv2.IMREAD_UNCHANGED)
        self.assertEqual(int(band[0, 0]), 1000)                       # its own factor is now the reference

    def test_the_balance_has_its_own_folder(self):
        self.assertEqual(SB.get_balance_folder(self.mission), self.mission / "ImgIRdrone" / "img_Bal_Multispectral")
        self.assertNotEqual(SB.get_balance_folder(self.mission), RC.folder(self.mission))


if __name__ == "__main__":
    unittest.main()
