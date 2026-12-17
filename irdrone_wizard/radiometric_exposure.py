
"""
Read and calculate VIS/NIR exposure factors from the original EXIF files.

The VIS/NIR correspondence is taken from AerialPhotography/shoot_points.json.
For each shoot point, the NIR image with rank 1 is selected.
"""

import json
import logging

from fractions import Fraction
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np


EXIF_KEYS = (
    "ExposureTime",
    "FNumber",
    "ISO",
    "ExposureCompensation",
)


def _compute_exposure_factor(exif: Dict[str, Any]) -> Optional[float]:
    """Calculate t * ISO / (100 * FNumber²)."""

    try:
        exposure_time = float(Fraction(str(exif["ExposureTime"])))
        f_number = float(exif["FNumber"])
        iso = float(exif["ISO"])

        if exposure_time <= 0 or f_number <= 0 or iso <= 0:
            return None

        return exposure_time * iso / (100.0 * f_number ** 2)

    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _read_exif_record(
    exif_path: Path,
    dng_filename: str
) -> Dict[str, Any]:
    """Read one EXIF file and return its original values and exposure factor."""

    record = {
        "FileName": dng_filename,
        "ExposureTime": None,
        "FNumber": None,
        "ISO": None,
        "ExposureCompensation": None,
        "ExposureFactor": None,
    }

    try:
        with open(exif_path, "r", encoding="utf-8") as f:
            exif = json.load(f)

        for key in EXIF_KEYS:
            record[key] = exif.get(key)

        record["ExposureFactor"] = _compute_exposure_factor(exif)

        if record["ExposureFactor"] is None:
            logging.warning(
                f"{dng_filename}: exposure factor unavailable"
            )

    except Exception as e:
        logging.warning(
            f"{dng_filename}: cannot read EXIF file {exif_path}: {e}"
        )

    return record


def load_exposure_data(mission_path: Path) -> Dict[str, Dict]:
    """
    Load VIS and NIR exposure data for all shoot points.

    Returns a dictionary indexed by the VIS shoot point number.
    """

    mission_path = Path(mission_path)

    aerial_dir = mission_path / "AerialPhotography"
    shoot_points_path = aerial_dir / "shoot_points.json"

    vis_dir = aerial_dir / "VIS"
    nir_dir = aerial_dir / "NIR"

    if not shoot_points_path.exists():
        raise FileNotFoundError(
            f"Shoot points file not found: {shoot_points_path}"
        )

    with open(shoot_points_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    shoot_points = data.get("shoot_points", [])

    exposure_results = {}

    for shoot_point in shoot_points:

        vis_data = shoot_point.get("VIS", {})
        vis_filename = vis_data.get("FileName", "")

        if not vis_filename.startswith("VIS_"):
            continue

        number = Path(vis_filename).stem[4:]

        # Select the NIR image with rank 1.
        nir_images = shoot_point.get("NIR", [])

        nir_data = next(
            (
                image for image in nir_images
                if image.get("rank") == 1
            ),
            None
        )

        if nir_data is None:
            logging.warning(
                f"VIS_{number}: no NIR image with rank 1"
            )

        vis_exif_path = vis_dir / Path(vis_filename).with_suffix(".exif").name

        vis_record = _read_exif_record(
            vis_exif_path,
            vis_filename
        )

        nir_record = None

        if nir_data is not None:
            nir_filename = nir_data.get("FileName", "")

            if nir_filename:
                nir_exif_path = (
                    nir_dir
                    / Path(nir_filename).with_suffix(".exif").name
                )

                nir_record = _read_exif_record(
                    nir_exif_path,
                    nir_filename
                )

        exposure_results[number] = {
            "VIS": vis_record,
            "NIR": nir_record,
        }

    return exposure_results

def compute_exposure_references(
    exposure_data: Dict[str, Dict]
    ) -> Dict[str, Optional[float]]:
    """Calculate median VIS and NIR exposure factors over all shoot points."""

    factors = {"VIS": [], "NIR": []}

    for shoot_point in exposure_data.values():
        for camera in ("VIS", "NIR"):
            record = shoot_point.get(camera)
            if not record:
                continue

            factor = record.get("ExposureFactor")
            if factor is not None and factor > 0:
                factors[camera].append(float(factor))

    return {
        camera: float(np.median(values)) if values else None
        for camera, values in factors.items()
    }
