# -*- coding: utf-8 -*-
"""
Phase 3.3: ArUco calibration for radiometric normalization.

Creates TIF quadruplets from shoot_points pairing for ArUco detection.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np


def load_zhang_calibration(camera_name: str) -> Optional[Dict]:
    """Load Zhang calibration parameters for camera.

    Parameters:
      camera_name: 'DJI', 'DJI_RAW', 'M20', 'M20_RAW', or 'sjcam'

    Returns:
      Calibration dict with 'mtx' (camera matrix) and 'dist' (distortion coeff)
    """
    # Map to calibration folder
    camera_map = {
        'DJI': 'DJI',
        'DJI_RAW': 'DJI_RAW',
        'M20': 'M20',
        'M20_RAW': 'M20_RAW',
        'sjcam': 'sjcam',
        'SJCam': 'sjcam',
        'SJCAM': 'sjcam',
    }

    folder_name = camera_map.get(camera_name)
    if not folder_name:
        logging.warning(f"Unknown camera: {camera_name}")
        return None

    try:
        cal_file = Path(__file__).parent.parent / "calibration" / folder_name / "calibration.json"
        if not cal_file.exists():
            logging.warning(f"Calibration file not found: {cal_file}")
            return None

        with open(cal_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Error loading calibration: {e}")
        return None


def undistort_image(image: np.ndarray, zhang_calib: Dict) -> np.ndarray:
    """Apply Zhang undistortion to image.

    Parameters:
      image: Input image (H x W or H x W x C)
      zhang_calib: Zhang calibration dict with 'mtx' and 'dist'

    Returns:
      Undistorted image (same shape as input)
    """
    try:
        mtx = np.array(zhang_calib['mtx'], dtype=np.float32)
        dist = np.array(zhang_calib['dist'][0] if isinstance(zhang_calib['dist'][0], list)
                       else zhang_calib['dist'], dtype=np.float64)

        return cv2.undistort(image, mtx, dist)
    except Exception as e:
        logging.error(f"Error undistorting image: {e}")
        return image


def detect_aruco_id0_in_quadruplets(mission_path: Path) -> Dict[str, Dict]:
    """
    Detect ArUco ID0 in all TIF bands from quadruplets.

    For each quadruplet TIF (4-band), detect ArUco ID0 and report
    detection results per band for quality assessment.

    Parameters:
      mission_path: Path to mission

    Returns:
      Dict mapping TIF filename → detection results per band
    """
    mission_path = Path(mission_path)

    try:
        from image_io import imread

        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        if not aruco_folder.exists():
            logging.warning(f"ArUco folder not found: {aruco_folder}")
            return {}

        # ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        detector = cv2.aruco.ArucoDetector(aruco_dict)

        results = {}
        tif_files = sorted(aruco_folder.glob("aruco_*.tif"))

        logging.info(f"Detecting ArUco ID0 in {len(tif_files)} quadruplets")

        for tif_path in tif_files:
            try:
                # Load 4-band TIF
                quadruplet = imread(str(tif_path), cv2.IMREAD_UNCHANGED)
                if quadruplet is None:
                    logging.warning(f"Cannot read: {tif_path.name}")
                    continue

                band_results = {}

                # Detect ID0 in each band
                for band_idx in range(quadruplet.shape[2]):
                    band = quadruplet[:, :, band_idx]

                    corners, ids, rejected = detector.detectMarkers(band)

                    if ids is not None:
                        # Find ID0
                        id0_idx = np.where(ids == 0)[0]
                        if len(id0_idx) > 0:
                            id0_corners = corners[id0_idx[0]]
                            # Compute center
                            center = id0_corners[0].mean(axis=0)
                            band_results[f"band_{band_idx}"] = {
                                "detected": True,
                                "center": center.tolist(),
                                "corners": id0_corners[0].tolist()
                            }
                        else:
                            band_results[f"band_{band_idx}"] = {"detected": False}
                    else:
                        band_results[f"band_{band_idx}"] = {"detected": False}

                results[tif_path.name] = band_results

                # Log summary
                detected_bands = sum(1 for r in band_results.values() if r.get("detected"))
                logging.info(f"{tif_path.name}: ID0 detected in {detected_bands}/4 bands")

            except Exception as e:
                logging.warning(f"Error processing {tif_path.name}: {e}")
                continue

        logging.info(f"ArUco detection complete: {len(results)} quadruplets analyzed")
        return results

    except Exception as e:
        logging.error(f"Error detecting ArUco: {e}")
        return {}


def create_aruco_quadruplets(mission_path: Path) -> Optional[int]:
    """
    Create TIF quadruplets from VIS/NIR pairing for ArUco calibration.

    After Step 3 image pairing, creates 4-band TIF files from shoot_points
    for ArUco ID0 detection (undistorted, linear data).

    Parameters:
      mission_path: Path to mission

    Returns:
      Number of quadruplets created, or None if error
    """
    mission_path = Path(mission_path)

    try:
        from image_io import imread, imwrite

        # Read shoot_points.json
        shoot_points_file = mission_path / "AerialPhotography" / "shoot_points.json"
        if not shoot_points_file.exists():
            logging.warning(f"shoot_points.json not found at {shoot_points_file}")
            return None

        with open(shoot_points_file, encoding='utf-8') as f:
            shoot_data = json.load(f)

        shoot_points = shoot_data.get("shoot_points", [])
        if not shoot_points:
            logging.warning("No shoot points found in shoot_points.json")
            return None

        # Load calibrations
        cal_dji = load_zhang_calibration('DJI')
        cal_sjcam = load_zhang_calibration('sjcam')

        if not cal_dji or not cal_sjcam:
            logging.warning("Cannot load Zhang calibrations - skipping TIF creation")
            return 0

        # Create output folder
        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        aruco_folder.mkdir(parents=True, exist_ok=True)

        logging.info(f"Creating ArUco quadruplets in {aruco_folder}")
        logging.info(f"Total shoot points: {len(shoot_points)}")

        created_count = 0
        aerial_photo = mission_path / "AerialPhotography"

        for idx, shoot_point in enumerate(shoot_points):
            vis_info = shoot_point.get("VIS")
            nir_list = shoot_point.get("NIR", [])

            if not vis_info or not nir_list:
                logging.warning(f"Shoot point {idx}: missing VIS or NIR data")
                continue

            try:
                # Load VIS (Red channel only from DNG)
                vis_path = aerial_photo / "VIS" / vis_info["FileName"]
                vis_raw = imread(str(vis_path), cv2.IMREAD_UNCHANGED)
                if vis_raw is None:
                    logging.warning(f"Cannot read VIS: {vis_path}")
                    continue

                # Load NIR nearest (rank 1)
                nir_info = next((n for n in nir_list if n.get("rank") == 1), nir_list[0])
                nir_path = aerial_photo / "NIR" / nir_info["FileName"]
                nir_raw = imread(str(nir_path), cv2.IMREAD_UNCHANGED)
                if nir_raw is None:
                    logging.warning(f"Cannot read NIR: {nir_path}")
                    continue

                # Undistort both
                vis_undist = undistort_image(vis_raw, cal_dji)
                nir_undist = undistort_image(nir_raw, cal_sjcam)

                # Ensure same size
                h, w = vis_undist.shape[:2]
                nir_undist = nir_undist[:h, :w]

                # Create 4-band TIF (R, G, B from VIS red, NIR, NIR, NIR)
                # For single-band sensors, duplicate the band
                quadruplet = np.stack([
                    vis_undist,  # Red
                    vis_undist,  # Green (duplicate)
                    vis_undist,  # Blue (duplicate)
                    nir_undist   # NIR
                ], axis=-1).astype(np.uint16)

                # Save TIF
                output_name = f"aruco_{vis_info['FileName'].split('_')[1].split('.')[0]}.tif"
                output_path = aruco_folder / output_name

                if imwrite(str(output_path), quadruplet):
                    logging.info(f"Created: {output_name}")
                    created_count += 1
                else:
                    logging.warning(f"Failed to write: {output_path}")

            except Exception as e:
                logging.warning(f"Shoot point {idx}: {e}")
                continue

        logging.info(f"ArUco quadruplets creation complete: {created_count} pairs")
        return created_count

    except Exception as e:
        logging.error(f"Error creating ArUco quadruplets: {e}")
        return None

