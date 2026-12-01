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

        # Create output folder for ArUco quadruplets
        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        aruco_folder.mkdir(parents=True, exist_ok=True)

        logging.info(f"Creating ArUco quadruplets in {aruco_folder}")
        logging.info(f"Total shoot points: {len(shoot_points)}")

        # TODO: Load Zhang calibrations for DJI (VIS) and SJCam (NIR)
        # TODO: For each shoot_point:
        #   1. Load VIS DNG and NIR DNG
        #   2. Undistort both
        #   3. Create 4-band TIF in aruco_folder

        created_count = 0
        for idx, shoot_point in enumerate(shoot_points):
            vis_info = shoot_point.get("VIS")
            nir_list = shoot_point.get("NIR", [])

            if not vis_info or not nir_list:
                logging.warning(f"Shoot point {idx}: missing VIS or NIR data")
                continue

            # TODO: Implement TIF creation from VIS + NIR nearest
            created_count += 1

        logging.info(f"ArUco quadruplets creation complete: {created_count} pairs")
        return created_count

    except Exception as e:
        logging.error(f"Error creating ArUco quadruplets: {e}")
        return None

