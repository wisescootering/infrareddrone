"""
CORRECT Phase 3.3 ArUco Detection Implementation

Based on IRD_Interactive_ArUco.py proven working code.
Key differences from failed implementation:
1. Use Aruco_Detection.pp3 profile (not linear)
2. Generate JPEG (not TIF)
3. Use DICT_4X4_50 (not DICT_6X6_250)
4. Search for ID 0 (mobile) + fixed [5,22,16,13]
"""

import subprocess
from pathlib import Path
import numpy as np
import cv2
import os.path as osp
import logging
from config import require_tool, rawtherapee_environment
import image_io

def load_dng_for_aruco_detection(dng_path: str, threads=None):
    """
    Load DNG using RawTherapee + Aruco_Detection.pp3 profile.
    Returns JPEG optimized for ArUco detection.

    Copied from IRD_Interactive_ArUco.load_dng_for_aruco()
    """
    dng_path = Path(dng_path)

    # Output JPEG path (cached)
    out_file = dng_path.parent / (dng_path.stem + "_aruco.jpg")

    # Check if needs regeneration
    if out_file.exists() and osp.getmtime(str(out_file)) >= osp.getmtime(str(dng_path)):
        logging.debug(f"Using cached ArUco JPEG: {out_file.name}")
    else:
        # Generate with RawTherapee
        profile = Path(__file__).parent / ".." / "thirdparty" / "rawtherapee" / "Aruco_Detection.pp3"

        cmd = [
            require_tool("RAWTHERAPEEPATH"),
            "-t",  # Thumbnail mode
            "-o", str(out_file),
            "-j95",  # JPEG quality 95
            "-p", str(profile),
            "-c", str(dng_path)
        ]

        logging.debug(f"Running: {' '.join(cmd)}")
        code = subprocess.call(cmd, env=rawtherapee_environment(threads))

        if not out_file.exists():
            raise RuntimeError(f"RawTherapee failed (code {code}): {dng_path.name}")

        logging.debug(f"Generated ArUco JPEG: {out_file.name}")

    # Load as OpenCV image
    img = image_io.imread(str(out_file), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot load: {out_file}")

    return img


def detect_aruco_correct(image_cv):
    """
    Detect ArUco markers using DICT_4X4_50.

    Copied from IRD_Interactive_ArUco.detect_aruco_marker()
    """
    # Use DICT_4X4_50 (not DICT_6X6_250!)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    corners_list, ids, _ = detector.detectMarkers(image_cv)

    if corners_list is None or len(corners_list) == 0:
        return []

    ids = ids.flatten()
    markers = []

    for corners, marker_id in zip(corners_list, ids):
        corners_array = corners.reshape((4, 2))
        cx = int(np.mean(corners_array[:, 0]))
        cy = int(np.mean(corners_array[:, 1]))

        markers.append({
            "id": int(marker_id),
            "center": (cx, cy),
            "corners": corners_array
        })

        logging.debug(f"Found ArUco ID {marker_id} at ({cx}, {cy})")

    return markers


def detect_aruco_id0_correct(mission_path: Path):
    """
    Correct Phase 3.3 ArUco detection using proven approach.

    Returns dict mapping image name -> detection results
    """
    mission_path = Path(mission_path)
    aerial_photo = mission_path / "AerialPhotography" / "VIS"

    results = {}

    # Get VIS images in synchro range
    synchro_range = (5, 15)  # Based on flight_timeline.json
    vis_files = []
    for i in range(synchro_range[0], synchro_range[1] + 1):
        vis_file = aerial_photo / f"VIS_{i:04d}.dng"
        if vis_file.exists():
            vis_files.append(vis_file)

    logging.info(f"Detecting ArUco in {len(vis_files)} VIS images")

    for vis_file in vis_files:
        try:
            # Load with RawTherapee + Aruco_Detection.pp3
            img = load_dng_for_aruco_detection(str(vis_file))

            # Detect markers
            markers = detect_aruco_correct(img)

            # Find ID 0
            id0 = next((m for m in markers if m["id"] == 0), None)

            results[vis_file.name] = {
                "detected": id0 is not None,
                "id0": id0,
                "all_markers": markers
            }

            if id0:
                logging.info(f"✓ {vis_file.name}: ID0 detected at {id0['center']}")
            else:
                logging.warning(f"✗ {vis_file.name}: No ID0 found (found: {[m['id'] for m in markers]})")

        except Exception as e:
            logging.error(f"Error processing {vis_file.name}: {e}")
            results[vis_file.name] = {"error": str(e)}

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    mission_path = Path(r"C:\Air-Mission\FLY-20250919-1418-Labout_Radiometric_02")
    results = detect_aruco_id0_correct(mission_path)

    for img_name, result in results.items():
        if "error" in result:
            print(f"❌ {img_name}: {result['error']}")
        elif result["detected"]:
            print(f"✓ {img_name}: ID0 at {result['id0']['center']}")
        else:
            print(f"✗ {img_name}: No ID0")
