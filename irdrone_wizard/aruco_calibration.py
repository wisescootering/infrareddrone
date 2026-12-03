# -*- coding: utf-8 -*-
"""
Phase 3.3: ArUco calibration for radiometric normalization.

Radiometric lines of the four bands (R, G, B, NIR) from the ArUco target of the synchronisation images.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np
import threading


def load_zhang_calibration(camera_name: str) -> Optional[Dict]:
    """Load Zhang calibration parameters for camera.

    Parameters:
      camera_name: 'DJI', 'DJI_RAW', 'M20', 'M20_RAW', or 'sjcam'

    Returns:
      Calibration dict with 'mtx' (camera matrix) and 'dist' (distortion coeff)
    """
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


def get_vis_nir_ranges(mission_path: Path) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    Extract VIS and NIR image ranges from flight_timeline.json.

    Parameters:
      mission_path: Path to mission

    Returns:
      Tuple of ((vis_start, vis_end), (nir_start, nir_end)) as integers,
      or (None, None) if cannot read file
    """
    try:
        timeline_file = mission_path / "FlightAnalytics" / "flight_timeline.json"
        if not timeline_file.exists():
            logging.warning(f"flight_timeline.json not found: {timeline_file}")
            return None, None

        with open(timeline_file, 'r', encoding='utf-8') as f:
            timeline = json.load(f)

        confirmed = timeline.get("confirmed", {})
        vis_range = confirmed.get("VIS sync", [])
        nir_range = confirmed.get("NIR sync", [])

        # Extract start and end numbers
        # Example: ["VIS_0005.dng", "VIS_0015.dng"] -> (5, 15)
        def extract_range(filenames):
            if len(filenames) < 2:
                return None, None
            start_str = filenames[0].replace("VIS_", "").replace("NIR_", "").replace(".dng", "").replace(".DNG", "")
            end_str = filenames[1].replace("VIS_", "").replace("NIR_", "").replace(".dng", "").replace(".DNG", "")
            try:
                return int(start_str), int(end_str)
            except:
                return None, None

        vis_start, vis_end = extract_range(vis_range)
        nir_start, nir_end = extract_range(nir_range)

        if vis_start is None or nir_start is None:
            logging.warning("Cannot parse VIS/NIR ranges from flight_timeline.json")
            return None, None

        logging.info(f"VIS range: {vis_start:04d}-{vis_end:04d}, NIR range: {nir_start:04d}-{nir_end:04d}")
        return (vis_start, vis_end), (nir_start, nir_end)

    except Exception as e:
        logging.error(f"Error reading flight_timeline.json: {e}")
        return None, None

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


def locate_aruco_checkerboard_squares(corners: np.ndarray) -> np.ndarray:
    """
    Locate centers of 16 central squares in a 6x6 ArUco 4x4_50 checkerboard.

    An ArUco 4x4_50 marker has a 6x6 grid of squares:
    - 1 pixel border all around (all black)
    - 4x4 data squares in the center

    Given 4 corner points of the ArUco marker, divides the rectangular region
    into a 6x6 grid and returns the center points of the 16 central squares.

    Parameters:
      corners: 4x2 array of corner points [[x0,y0], [x1,y1], [x2,y2], [x3,y3]]
               in order: top-left, top-right, bottom-right, bottom-left (CV2 order)

    Returns:
      16x2 array of central square center points in grid order (top-left to bottom-right)
    """
    if corners.shape != (4, 2):
        logging.error(f"Expected 4x2 corners array, got {corners.shape}")
        return None

    corners = corners.reshape((4, 2)).astype(np.float32)

    top_left = corners[0]
    top_right = corners[1]
    bottom_right = corners[2]
    bottom_left = corners[3]

    # Create 6x6 grid (1 border + 4x4 data + 1 border)
    # We need 7 points for 6 intervals
    u_points = np.linspace(0, 1, 7)
    v_points = np.linspace(0, 1, 7)

    squares_centers = []

    # Extract only the central 4x4 squares (skip the border row/col at start and end)
    for i in range(1, 5):  # rows 1-4 of the 6x6 grid
        for j in range(1, 5):  # cols 1-4 of the 6x6 grid
            u0, u1 = u_points[j], u_points[j + 1]
            v0, v1 = v_points[i], v_points[i + 1]

            # Bilinear interpolation for the 4 corners of the square
            top_left_interp = (
                (1 - u0) * (1 - v0) * top_left +
                u0 * (1 - v0) * top_right +
                u0 * v0 * bottom_right +
                (1 - u0) * v0 * bottom_left
            )
            top_right_interp = (
                (1 - u1) * (1 - v0) * top_left +
                u1 * (1 - v0) * top_right +
                u1 * v0 * bottom_right +
                (1 - u1) * v0 * bottom_left
            )
            bottom_right_interp = (
                (1 - u1) * (1 - v1) * top_left +
                u1 * (1 - v1) * top_right +
                u1 * v1 * bottom_right +
                (1 - u1) * v1 * bottom_left
            )
            bottom_left_interp = (
                (1 - u0) * (1 - v1) * top_left +
                u0 * (1 - v1) * top_right +
                u0 * v1 * bottom_right +
                (1 - u0) * v1 * bottom_left
            )

            # Center of this square
            center = (top_left_interp + top_right_interp + bottom_right_interp + bottom_left_interp) / 4.0
            squares_centers.append(center)

    return np.array(squares_centers, dtype=np.float32)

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


def load_raw_dng(path: str) -> Optional[np.ndarray]:
    """
    Load DNG file as linear uint16 using RawTherapee (for NIR) or rawpy (for VIS).

    For NIR files: Use RawTherapee only (rawpy compresses SJCam data to ~2% of range)
    For VIS files: Try rawpy first, then RawTherapee, then cv2 fallback

    Parameters:
      path: Path to DNG file

    Returns:
      Raw data as uint16 (H x W single-band), or None if error
    """
    import subprocess
    import tempfile
    import shutil

    path_obj = Path(path)
    is_nir = "NIR" in str(path) or "nir" in str(path)

    logging.debug(f"Loading DNG: {path_obj.name} ({'NIR→RawTherapee' if is_nir else 'VIS→rawpy first'})")

    # For NIR: Skip rawpy (it compresses SJCam data to ~2% of uint16 range), use RawTherapee
    if not is_nir:
        try:
            import rawpy
            logging.debug(f"  Attempting rawpy...")
            with rawpy.imread(path) as raw:
                data = raw.raw_image_visible.copy().astype(np.uint16)
                if data is not None and data.size > 0 and data.max() > 0:
                    logging.debug(f"  ✓ rawpy OK: shape={data.shape}, min={data.min()}, max={data.max()}, mean={data.mean():.1f}")
                    return data
        except Exception as e:
            logging.debug(f"  rawpy failed: {type(e).__name__}")

    # Use RawTherapee for NIR, or as fallback for VIS
    try:
        logging.debug(f"  Attempting RawTherapee...")
        rt_path = shutil.which("rawtherapee")
        if not rt_path:
            logging.debug(f"  RawTherapee not found")
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / ("SJCAM_linear.pp3" if is_nir else "DJI_neutral_linear.pp3")

            rt_cmd = [rt_path, "-c", str(path_obj), "-o", str(tmpdir_path)]
            if profile.exists():
                rt_cmd.extend(["-p", str(profile)])

            logging.debug(f"  Running: {' '.join(rt_cmd)}")
            result = subprocess.run(rt_cmd, capture_output=True, timeout=60, text=True)

            if result.returncode == 0:
                tif_files = list(tmpdir_path.glob("*.tif"))
                if tif_files:
                    from image_io import imread
                    data = imread(str(tif_files[0]), cv2.IMREAD_UNCHANGED)
                    if data is not None and data.size > 0:
                        logging.debug(f"  ✓ RawTherapee OK: shape={data.shape}, min={data.min()}, max={data.max()}, mean={data.mean():.1f}")
                        return data
    except Exception as e:
        logging.debug(f"  RawTherapee failed: {type(e).__name__}")

    # Last resort: cv2 fallback
    try:
        logging.debug(f"  Attempting cv2.imread fallback...")
        from image_io import imread
        data = imread(path, cv2.IMREAD_UNCHANGED)
        if data is not None and data.size > 0:
            return data.astype(np.uint16) if data.dtype != np.uint16 else data
    except Exception as e:
        logging.debug(f"  cv2 failed: {type(e).__name__}")

    logging.error(f"❌ FAILED to load {path_obj.name}")
    return None


def diagnose_dng_reading(mission_path: Path) -> Dict[str, Dict]:
    """
    Diagnose DNG reading with rawpy for both VIS and NIR.

    Tests rawpy on first image pair to verify data is loaded correctly.

    Parameters:
      mission_path: Path to mission

    Returns:
      Diagnostic results
    """
    results = {}

    try:
        # Get first VIS/NIR pair
        synchro_pairs = identify_synchro_images(mission_path)
        if not synchro_pairs:
            logging.warning("No synchro pairs found")
            return results

        aerial_photo = mission_path / "AerialPhotography"

        for vis_filename, nir_filename in list(synchro_pairs.items())[:1]:
            logging.info(f"\nDiagnosing: {vis_filename} <-> {nir_filename}")

            # Test VIS
            vis_path = aerial_photo / "VIS" / vis_filename
            logging.info(f"Testing VIS: {vis_path}")
            vis_raw = load_raw_dng(str(vis_path))
            if vis_raw is not None:
                results["VIS"] = {
                    "shape": vis_raw.shape,
                    "dtype": str(vis_raw.dtype),
                    "min": int(vis_raw.min()),
                    "max": int(vis_raw.max()),
                    "mean": float(vis_raw.mean()),
                    "file_exists": True
                }
                logging.info(f"VIS OK: shape={vis_raw.shape}, dtype={vis_raw.dtype}, "
                            f"min={vis_raw.min()}, max={vis_raw.max()}")
            else:
                results["VIS"] = {"error": "rawpy returned None"}
                logging.warning("VIS: rawpy returned None")

            # Test NIR
            nir_path = aerial_photo / "NIR" / nir_filename
            logging.info(f"Testing NIR: {nir_path}")
            nir_raw = load_raw_dng(str(nir_path))
            if nir_raw is not None:
                results["NIR"] = {
                    "shape": nir_raw.shape,
                    "dtype": str(nir_raw.dtype),
                    "min": int(nir_raw.min()),
                    "max": int(nir_raw.max()),
                    "mean": float(nir_raw.mean()),
                    "file_exists": True
                }
                logging.info(f"NIR OK: shape={nir_raw.shape}, dtype={nir_raw.dtype}, "
                            f"min={nir_raw.min()}, max={nir_raw.max()}")
            else:
                results["NIR"] = {"error": "rawpy returned None"}
                logging.warning("NIR: rawpy returned None")

        return results

    except Exception as e:
        logging.error(f"Diagnosis error: {e}")
        return results
    """
    Load DNG file as linear uint16 using rawpy.

    Parameters:
      path: Path to DNG file

    Returns:
      Raw data as uint16 (H x W single-band), or None if error
    """
    try:
        import rawpy

        with rawpy.imread(path) as raw:
            # Get raw Bayer data as uint16
            return raw.raw_image_visible.copy().astype(np.uint16)
    except ImportError:
        logging.error("rawpy not installed - cannot read DNG files")
        return None
    except Exception as e:
        logging.warning(f"Cannot load DNG {path}: {e}")
        return None


def identify_synchro_images(mission_path: Path) -> Dict[str, str]:
    """
    Identify VIS/NIR files selected for synchronization.

    Reads flight_timeline.json "confirmed" section to find selected ranges.
    Returns dict mapping VIS filename -> nearest NIR filename.

    Parameters:
      mission_path: Path to mission

    Returns:
      Dict of {VIS_XXXX.dng: NIR_YYYY.dng} pairs
    """
    pairs = {}

    try:
        # Read flight_timeline.json for confirmed selections
        flight_timeline_file = mission_path / "FlightAnalytics" / "flight_timeline.json"
        if not flight_timeline_file.exists():
            logging.warning(f"flight_timeline.json not found, trying fallback method")
            return _fallback_identify_synchro_images(mission_path)

        with open(flight_timeline_file, encoding='utf-8') as f:
            timeline = json.load(f)

        confirmed = timeline.get("confirmed", {})
        vis_range = confirmed.get("VIS sync", [])
        nir_range = confirmed.get("NIR sync", [])

        if not vis_range or not nir_range:
            logging.warning("No VIS/NIR sync ranges in flight_timeline.json")
            return pairs

        # Extract start and end numbers
        # Example: ["VIS_0005.dng", "VIS_0015.dng"] -> range 5-15
        def extract_range(filenames):
            if len(filenames) < 2:
                return None, None
            start_match = filenames[0].replace("VIS_", "").replace("NIR_", "").replace(".dng", "").replace(".DNG", "")
            end_match = filenames[1].replace("VIS_", "").replace("NIR_", "").replace(".dng", "").replace(".DNG", "")
            try:
                return int(start_match), int(end_match)
            except:
                return None, None

        vis_start, vis_end = extract_range(vis_range)
        nir_start, nir_end = extract_range(nir_range)

        if vis_start is None or nir_start is None:
            logging.warning("Cannot parse VIS/NIR ranges from flight_timeline.json")
            return pairs

        # Read shoot_points.json to map VIS indices to NIR
        shoot_points_file = mission_path / "AerialPhotography" / "shoot_points.json"
        if not shoot_points_file.exists():
            logging.warning("shoot_points.json not found")
            return pairs

        with open(shoot_points_file, encoding='utf-8') as f:
            shoot_data = json.load(f)

        shoot_points = shoot_data.get("shoot_points", [])

        # Build pairs for VIS range
        for sp in shoot_points:
            vis_info = sp.get("VIS", {})
            nir_list = sp.get("NIR", [])

            vis_filename = vis_info.get("FileName", "")  # VIS_0005.dng
            if not vis_filename:
                continue

            # Extract number
            try:
                vis_num = int(vis_filename.replace("VIS_", "").replace(".dng", "").replace(".DNG", ""))
            except:
                continue

            # Check if in range
            if vis_start <= vis_num <= vis_end:
                # Find rank 1 NIR (closest in time)
                nir_info = next((n for n in nir_list if n.get("rank") == 1), nir_list[0] if nir_list else None)
                if nir_info:
                    nir_filename = nir_info.get("FileName", "")
                    if nir_filename:
                        pairs[vis_filename] = nir_filename
                        logging.debug(f"Paired: {vis_filename} <-> {nir_filename}")

        logging.info(f"Identified {len(pairs)} synchro image pairs from flight_timeline.json")
        return pairs

    except Exception as e:
        logging.error(f"Error identifying synchro images: {e}")
        return pairs


def _fallback_identify_synchro_images(mission_path: Path) -> Dict[str, str]:
    """Fallback method using Synchro folder if flight_timeline.json not available."""
    pairs = {}
    try:
        synchro_folder = mission_path / "Synchro"
        vis_folder = synchro_folder / "VIS"

        if not vis_folder.exists():
            return pairs

        # Extract VIS file numbers from processed images
        vis_files = set()
        for jpg_path in vis_folder.glob("VIS_*_RawTherapee.jpg"):
            match = jpg_path.stem.replace("_RawTherapee", "")
            vis_files.add(match)

        # Read shoot_points.json
        shoot_points_file = mission_path / "AerialPhotography" / "shoot_points.json"
        if shoot_points_file.exists():
            with open(shoot_points_file, encoding='utf-8') as f:
                shoot_data = json.load(f)

            shoot_points = shoot_data.get("shoot_points", [])

            # For each selected VIS, find its paired NIR
            for sp in shoot_points:
                vis_info = sp.get("VIS", {})
                nir_list = sp.get("NIR", [])

                vis_filename = vis_info.get("FileName", "")
                if vis_filename:
                    vis_base = vis_filename.replace(".dng", "").replace(".DNG", "")
                    if vis_base in vis_files:
                        nir_info = next((n for n in nir_list if n.get("rank") == 1), nir_list[0] if nir_list else None)
                        if nir_info:
                            nir_filename = nir_info.get("FileName", "")
                            if nir_filename:
                                pairs[vis_filename] = nir_filename

        logging.info(f"Identified {len(pairs)} synchro pairs (fallback method)")
        return pairs

    except Exception as e:
        logging.error(f"Fallback identification failed: {e}")
        return pairs


# =====================================================================================================
#  Phase 3.3 - radiometric lines from the ArUco target
# =====================================================================================================
#
#  Detection and measurement are two different jobs, done on two different developments of the same DNG:
#
#   * DETECTION (geometry only): the DNG is developed by RawTherapee with Aruco_Detection.pp3 (strong
#     contrast, not linear), turned into gray (VIS: standard luminance; NIR: mean of the 3 channels, the
#     same gray as the NIR band of Step 4) and undistorted. The marker is found in that undistorted image.
#
#   * MEASUREMENT (radiometry): the pixel values are read in the LINEAR data of the same DNG, built exactly
#     as Step 4 builds its bands (irdrone.process.Image.lineardata: RawTherapee *_linear.pp3, black point and
#     shading correction of the SJCam, clip), then undistorted with the same calibration and the same
#     function as Step 4. The detection image and the linear image therefore have the same geometry
#     (one pixel of one is the same pixel of the other) and one detection serves all the bands.
#
#  Undistortion: the same as Step 4 (automatic_registration.align_raw): the calibration given by
#  irdrone.utils.cameracalibration(config.VIS_CAMERA / config.NIR_CAMERA), i.e. "DJI_RAW" and "M20_RAW", and
#  registration.warp_flow.warp(image, calibration, np.eye(3)): undistortion alone, same image size, no crop.
#
#  The detection does not use any result of the synchronisation (Step 3 angles): the target and its dictionary
#  are given by config.ARUCO_RADIOMETRIC_MARKER_ID and config.ARUCO_RADIOMETRIC_DICTIONARY.
#
#  Exposure: each measured value is normalised by the EXIF exposure factor (t * ISO / 100 / N^2, read in the
#  .exif file next to each DNG, see spectral_balance.exif_exposure_factor) to the median factor of the images
#  of the same camera. The lines are therefore valid for the bands normalised by the exposure (Step 6, "exif").
#  The reference factor is saved in radiometric_line.json.

_SAMPLE_HALF = 2          # the value of a square is the mean of a 5 x 5 pixel neighbourhood of its center
_FULL_SCALE = 65535.0     # X = 65535 * linear value, as in the 16-bit TIF bands written by Step 4
_SATURATION = 0.99        # a white square above this fraction of the full scale is reported as saturated
_calibration_cache: Dict[str, Dict] = {}
_MAX_WORKERS = 4         # images processed at once (about 1 GB of memory each)


def _marker_cell_pattern(dictionary_name: str, marker_id: int) -> np.ndarray:
    """
    Colors of the 16 data cells of an ArUco marker, in the order of locate_aruco_checkerboard_squares()
    (row by row, from the first corner returned by OpenCV): True = white cell, False = black cell.

    Taken from the dictionary, not from the measured intensities: the number of white cells depends on
    the marker (8 of 16 for ID 0, which is not true for every ID).
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6)
    else:
        marker = cv2.aruco.drawMarker(aruco_dict, marker_id, 6)
    return (marker[1:5, 1:5] > 127).reshape(-1)


def _detect_marker(gray: np.ndarray, dictionary_name: str, marker_id: int) -> Optional[np.ndarray]:
    """4 x 2 corners (float32) of the marker `marker_id` in a gray uint8 image, or None."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners_list, ids, _ = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    else:
        corners_list, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=cv2.aruco.DetectorParameters_create())
    if ids is None:
        return None
    for corners, found_id in zip(corners_list, ids.flatten()):
        if int(found_id) == int(marker_id):
            return corners.reshape((4, 2)).astype(np.float32)
    return None


def _develop_detection_jpeg(dng_path: Path, out_dir: Path, rt_threads: Optional[int] = None) -> Optional[Path]:
    """
    Contrasted JPEG of a DNG for the detection (RawTherapee, Aruco_Detection.pp3).

    It is the image of the synchronisation detection (Step 3.1): Synchro/<VIS or NIR>/<name>_RawTherapee.jpg,
    developed with the same profile and the same command. It is reused when it exists and is newer than the DNG
    and than the profile, and written there otherwise (Step 3.1 then reuses it). Only the developed image is
    shared, never a detection result.
    """
    import subprocess
    from config import require_tool, rawtherapee_environment

    out_file = out_dir / f"{dng_path.stem}_RawTherapee.jpg"
    profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / "Aruco_Detection.pp3"
    if not profile.exists():
        logging.error(f"RawTherapee profile not found: {profile}")
        return None
    newest_input = max(dng_path.stat().st_mtime, profile.stat().st_mtime)
    if out_file.exists() and out_file.stat().st_mtime >= newest_input:
        return out_file
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()
    cmd = [require_tool("RAWTHERAPEEPATH"), "-t", "-o", str(out_file), "-j95", "-p", str(profile), "-c", str(dng_path)]
    subprocess.call(cmd, env=rawtherapee_environment(rt_threads), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_file if out_file.exists() else None


def _detection_gray(bgr: np.ndarray, band: str) -> np.ndarray:
    """Gray uint8 image of the detection JPEG: luminance for the VIS, mean of the 3 channels for the NIR."""
    if band == "NIR":
        return np.ascontiguousarray(np.rint(bgr.astype(np.float32).mean(axis=2)).astype(np.uint8))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _undistort(image: np.ndarray, camera_name: str, crop: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
    """
    Undistortion of Step 4 (see the header of this section): same calibration, same warp function.

    crop = (x, y, width, height): only that part of the undistorted image is computed and returned, with
    the same values as cropping the whole undistorted image (warp() does it).
    """
    import irdrone.utils as ut
    from registration.warp_flow import warp

    if camera_name not in _calibration_cache:
        _calibration_cache[camera_name] = ut.cameracalibration(camera=camera_name)
    calibration = _calibration_cache[camera_name]
    declared = calibration.get("size")
    if declared and [int(declared[0]), int(declared[1])] != [image.shape[1], image.shape[0]]:
        logging.warning(f"{camera_name}: calibration made for {declared}, image is {image.shape[1]}x{image.shape[0]}")
    return warp(np.ascontiguousarray(image), calibration, np.eye(3), crop=crop)


_timers = threading.local()     # seconds spent in load_dng / load_tif by the current thread (see _install_timers)


def _install_timers(pr):
    """
    Measure, per thread, the time of the two loaders of irdrone.process that Image.lineardata calls
    (load_dng: RawTherapee conversion and reading; load_tif: reading of its TIFF), to split the time of
    the linear development in the log and in phase_3_3_results.json. Nothing else changes: the wrappers
    return what the loaders return. Returns the function that puts the originals back.
    """
    import time
    original_dng, original_tif = pr.load_dng, pr.load_tif

    def timed(original, attribute):
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                setattr(_timers, attribute, getattr(_timers, attribute, 0.0) + time.perf_counter() - started)
        return wrapper

    pr.load_dng, pr.load_tif = timed(original_dng, "dng"), timed(original_tif, "tif")

    def uninstall():
        pr.load_dng, pr.load_tif = original_dng, original_tif
    return uninstall


def _load_linear_bands(dng_path: Path, band: str, detail: Optional[Dict[str, float]] = None) -> Optional[np.ndarray]:
    """
    Linear bands of a DNG, as Step 4 gets them (irdrone.process.Image.lineardata), float32 in [0, 1]:
    H x W x 3 (R, G, B) for the VIS, H x W for the NIR (mean of the 3 channels, as the NIR band of Step 4).

    The RawTherapee proxies that this call creates next to the DNG are removed afterwards (the ones that
    already existed are kept). Image.clean_proxy() is not used: for a NIR .dng it would delete the DNG itself.

    detail, when given, receives the seconds of: meta (Image(), the DNG metadata), rawtherapee (conversion),
    read_tif (reading its TIFF), chain (the rest of lineardata: shading, black point, display image), post.
    """
    import time
    import irdrone.process as pr

    proxy = Path(pr.cached_tif(str(dng_path)))
    proxies = [proxy, Path(str(proxy).replace("_RawTherapee.tif", "_RawTherapee_linear.tif"))]
    already_there = [p for p in proxies if p.exists()]
    _timers.dng = _timers.tif = 0.0
    t_start = time.perf_counter()
    try:
        image = pr.Image(str(dng_path))
        t_meta = time.perf_counter()
        linear = image.lineardata
        t_get = time.perf_counter()
    finally:
        for p in proxies:
            if p not in already_there and p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
    if linear is None:
        return None
    linear = np.asarray(linear, dtype=np.float32)
    if band == "NIR":
        linear = linear.mean(axis=2)
    linear = np.ascontiguousarray(linear)
    if detail is not None:
        t_end = time.perf_counter()
        detail.update({
            "meta": round(t_meta - t_start, 2),
            "rawtherapee": round(_timers.dng - _timers.tif, 2),
            "read_tif": round(_timers.tif, 2),
            "chain": round((t_get - t_meta) - _timers.dng, 2),
            "post": round(t_end - t_get, 2),
        })
    return linear


def _exposure_factor(dng_path: Path) -> Optional[float]:
    """EXIF exposure factor (t * ISO / 100 / N^2) of a DNG, from the .exif file next to it; None if unreadable."""
    try:
        from spectral_balance import exif_exposure_factor
        with open(dng_path.with_suffix(".exif"), "r", encoding="utf-8") as f:
            exif = json.load(f)
        return float(exif_exposure_factor(exif))
    except Exception as e:
        logging.warning(f"{dng_path.name}: exposure factor unavailable ({e}), image not normalised")
        return None


def _sample_cells(plane: np.ndarray, centers: np.ndarray) -> Optional[np.ndarray]:
    """Mean of the (2*_SAMPLE_HALF+1)^2 neighbourhood of each center, on the full scale (0-65535)."""
    values = []
    for cx, cy in centers:
        x, y = int(round(float(cx))), int(round(float(cy)))
        patch = plane[max(0, y - _SAMPLE_HALF):y + _SAMPLE_HALF + 1, max(0, x - _SAMPLE_HALF):x + _SAMPLE_HALF + 1]
        if patch.size == 0:
            return None
        values.append(float(patch.mean()) * _FULL_SCALE)
    return np.array(values)


def _measure_image(dng_path: Path, band: str, work_dir: Path, camera: str,
                   dictionary_name: str, marker_id: int, pattern: np.ndarray, rt_threads: Optional[int] = None):
    """
    Detect the marker in one image and measure its black and white squares in every band.

    Returns (entry, gray, centers): entry is the record saved in phase_3_3_results.json (with "detected",
    and "bands" when the measure was done, or "error", and "seconds": the time of each stage), gray the
    undistorted detection image and centers the 16 centers (None if the marker was not found), both for the
    check image.
    """
    import time

    entry: Dict = {"file": dng_path.name, "detected": False}
    seconds: Dict[str, float] = {}
    entry["seconds"] = seconds
    t = time.perf_counter()

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        seconds[name] = round(now - t, 2)
        t = now

    jpeg = _develop_detection_jpeg(dng_path, work_dir, rt_threads)
    lap("jpeg")
    if jpeg is None:
        entry["error"] = "detection JPEG could not be developed"
        return entry, None, None
    from image_io import imread
    bgr = imread(str(jpeg), cv2.IMREAD_COLOR)
    lap("jpeg_read")
    if bgr is None:
        entry["error"] = "detection JPEG could not be read"
        return entry, None, None
    gray = _undistort(_detection_gray(bgr, band), camera)
    lap("gray_undistort")
    corners = _detect_marker(gray, dictionary_name, marker_id)
    lap("aruco")
    if corners is None:
        entry["error"] = f"marker {marker_id} not detected"
        return entry, gray, None
    centers = locate_aruco_checkerboard_squares(corners)
    entry.update({"detected": True, "center": corners.mean(axis=0).tolist(), "corners": corners.tolist()})

    detail: Dict[str, float] = {}
    linear = _load_linear_bands(dng_path, band, detail)
    lap("linear")
    seconds.update({f"linear_{name}": value for name, value in detail.items()})
    if linear is None:
        entry["error"] = "linear bands could not be developed"
        return entry, gray, centers
    if linear.shape[:2] != gray.shape[:2]:
        # The bijection between the detection image and the linear image is lost: no measure
        entry["error"] = f"geometry differs: detection {gray.shape[:2]}, linear {linear.shape[:2]}"
        return entry, gray, centers

    # Whole image undistorted, as the detection image: the squares are located in that geometry (and the squares
    # of the future calibration device will be found from the marker, away from it, by its local frame)
    linear = _undistort(linear, camera)
    lap("linear_undistort")
    planes = {0: linear[:, :, 0], 1: linear[:, :, 1], 2: linear[:, :, 2]} if band == "VIS" else {3: linear}

    entry["exposure_factor"] = _exposure_factor(dng_path)
    entry["bands"] = {}
    for band_idx, plane in planes.items():
        values = _sample_cells(plane, centers)
        if values is None:
            entry["error"] = "square outside the image"
            entry.pop("bands")
            return entry, gray, centers
        white, black = values[pattern], values[~pattern]
        entry["bands"][f"band_{band_idx}"] = {
            "white_mean": float(white.mean()), "white_std": float(white.std()), "white_max": float(white.max()),
            "black_mean": float(black.mean()), "black_std": float(black.std()),
        }
    lap("sample")
    return entry, gray, centers


def _process_job(job, synchro_dir: Path, check_dir: Path, dictionary_name: str, marker_id: int,
                 pattern: np.ndarray, rt_threads: Optional[int]) -> Dict:
    """One image of the pipeline (run in a thread): measure it and save its check image."""
    band, number, dng_path, camera = job
    try:
        entry, gray, centers = _measure_image(dng_path, band, synchro_dir / band, camera,
                                              dictionary_name, marker_id, pattern, rt_threads)
    except Exception as e:
        logging.error(f"{band} {number}: {e}", exc_info=True)
        entry, gray, centers = {"file": dng_path.name, "detected": False, "error": str(e)}, None, None
    if gray is not None:
        _save_check_image(check_dir, band, number, gray, entry.get("corners"), centers)
    return entry


def _save_check_image(check_dir: Path, band: str, number: str, gray: np.ndarray,
                      corners: Optional[list], centers: Optional[np.ndarray]) -> bool:
    """
    One check image per image, drawn on the undistorted gray image used for the detection: red frame and
    red target on the marker, light-blue crosses on the 16 measured squares ("NO DETECTION" otherwise).
    """
    from image_io import imwrite
    picture = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if corners is not None and centers is not None:
        cx, cy = int(np.mean([c[0] for c in corners])), int(np.mean([c[1] for c in corners]))
        cv2.polylines(picture, [np.array(corners, dtype=np.int32)], True, (0, 0, 255), 3)
        cv2.circle(picture, (cx, cy), 10, (0, 0, 255), 3)
        cv2.line(picture, (cx - 20, cy), (cx + 20, cy), (0, 0, 255), 2)
        cv2.line(picture, (cx, cy - 20), (cx, cy + 20), (0, 0, 255), 2)
        for sx, sy in centers:
            sx, sy = int(round(float(sx))), int(round(float(sy)))
            cv2.line(picture, (sx - 5, sy), (sx + 5, sy), (255, 255, 0), 1)
            cv2.line(picture, (sx, sy - 5), (sx, sy + 5), (255, 255, 0), 1)
            cv2.circle(picture, (sx, sy), 3, (255, 255, 0), 1)
    else:
        cv2.putText(picture, "NO DETECTION", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return bool(imwrite(str(check_dir / f"{band}_{number}_radiometric.jpg"), picture))


def compute_radiometric_lines(entries: Dict[str, Dict]) -> Tuple[Dict, Dict]:
    """
    Radiometric line Y = a * X + b of each band (band_0, 1, 2 = R, G, B; band_3 = NIR) from the measures of
    _measure_image(): X is the pixel value on the full scale (0-65535) of the linear band normalised by the
    exposure, Y the reflectance.

    Per band, each image gives the mean value of its black squares and of its white squares, normalised by
    the exposure factor to the median factor of the images of the same camera. The line is the least-squares
    fit of the pixel values on the reflectances of the squares (the reflectance is exact, the pixel value is
    the noisy one), then inverted. Having only two reflectances (black, white), it goes through the mean black
    and the mean white; a third reflectance would make it a real compromise.

    "disperstion" (spelling kept: it is the key of radiometric_line.json) is the standard deviation, in
    reflectance, of the black and white values from one image to the next: a * sqrt((s_black^2 + s_white^2) / 2).

    Returns (lines, reference): the lines per band and the reference exposure factor per camera.
    """
    import config

    cameras = {
        "VIS": ((0, 1, 2), config.ARUCO_BLACK_REFLECTANCE_VIS, config.ARUCO_WHITE_REFLECTANCE_VIS),
        "NIR": ((3,), config.ARUCO_BLACK_REFLECTANCE_NIR, config.ARUCO_WHITE_REFLECTANCE_NIR),
    }
    lines: Dict[str, Dict] = {}
    reference: Dict[str, Optional[float]] = {}
    for camera, (band_indexes, ref_black, ref_white) in cameras.items():
        usable = [e for key, e in entries.items() if key.startswith(camera + "_") and e.get("bands")]
        factors = [e["exposure_factor"] for e in usable if e.get("exposure_factor")]
        reference[camera] = float(np.median(factors)) if factors else None
        for band_idx in band_indexes:
            name = f"band_{band_idx}"
            blacks, whites, saturated = [], [], 0
            for e in usable:
                measure = e["bands"].get(name)
                if not measure:
                    continue
                factor = e.get("exposure_factor")
                gain = reference[camera] / factor if (reference[camera] and factor) else 1.0
                blacks.append(measure["black_mean"] * gain)
                whites.append(measure["white_mean"] * gain)
                saturated += int(measure["white_max"] >= _SATURATION * _FULL_SCALE)
            if not blacks:
                logging.warning(f"{name}: no valid measurement")
                lines[name] = {"error": "No data"}
                continue
            x_black, x_white = float(np.mean(blacks)), float(np.mean(whites))
            if x_white - x_black < 1.0:
                logging.error(f"{name}: white and black too close, cannot compute the line")
                lines[name] = {"error": "White/black too close"}
                continue
            reflectances = np.tile([ref_black, ref_white], len(blacks))
            pixels = np.column_stack([blacks, whites]).ravel()
            slope, offset = np.polyfit(reflectances, pixels, 1)          # pixel = slope * reflectance + offset
            a, b = 1.0 / slope, -offset / slope                          # reflectance = a * pixel + b
            dispersion = a * np.sqrt((np.std(blacks) ** 2 + np.std(whites) ** 2) / 2)
            lines[name] = {
                "success": True,
                "a": float(a), "b": float(b), "disperstion": float(dispersion),
                "x_black": x_black, "x_white": x_white,
                "ref_black": float(ref_black), "ref_white": float(ref_white),
                "num_samples": len(blacks),
                "saturated_white_images": saturated,
            }
            logging.info(f"{name}: Y = {a:.8f}*X + {b:.4f}, disperstion={dispersion:.4f} "
                         f"({len(blacks)} images, {saturated} with saturated white)")
    return lines, reference


def save_radiometric_results(mission_path: Path, entries: Dict[str, Dict], lines: Dict, reference: Dict,
                             settings: Dict) -> bool:
    """
    Save the Phase 3.3 results in Synchro/aruco_calibration_results:
      radiometric_line.json   the lines (the useful result)
      phase_3_3_results.json  the detail: the measure of every image
    """
    try:
        import datetime
        output_dir = mission_path / "Synchro" / "aruco_calibration_results"
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().isoformat()

        lines_doc = {
            "mission": str(mission_path), "timestamp": stamp, "phase": "3.3",
            "scale": "X = 65535 * linear band normalised by the exposure factor; Y = reflectance",
            "exposure_reference_factor": reference,
            "radiometric_lines": lines,
        }
        with open(output_dir / "radiometric_line.json", "w", encoding="utf-8") as f:
            json.dump(lines_doc, f, indent=2, default=str)

        detail_doc = {
            "mission": str(mission_path), "timestamp": stamp, "phase": "3.3",
            "settings": settings, "images": entries,
        }
        with open(output_dir / "phase_3_3_results.json", "w", encoding="utf-8") as f:
            json.dump(detail_doc, f, indent=2, default=str)
        logging.info(f"Saved radiometric results in {output_dir}")
        return True
    except Exception as e:
        logging.error(f"Error saving radiometric results: {e}")
        return False


def run_phase_3_3_pipeline(mission_path: Path, progress_callback=None) -> Optional[Dict]:
    """
    Phase 3.3: radiometric lines of the four bands from the ArUco target of the synchronisation images
    (see the header of this section for the principle).

    For each VIS and NIR image of the synchronisation window (flight_timeline.json, "confirmed"), several
    images at once: detection of the marker in the undistorted gray image (the development of Step 3.1 is
    reused), check image in Synchro/radiometric_check, measure of its 16 squares in the linear bands; then the
    lines are computed over all the images.

    Parameters:
      mission_path: Path to mission
      progress_callback: Optional function(message, percent) for progress updates

    Returns:
      Dict with "images" (the measure of every image), "radiometric_lines" and "exposure_reference_factor",
      or None if no image could be measured.
    """
    import multiprocessing
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    mission_path = Path(mission_path)

    def progress(msg, pct=None):
        if progress_callback:
            progress_callback(msg, pct)
        logging.info(msg)

    previous_threads = None
    threads_set = False
    uninstall_timers = None
    pr = None
    try:
        import config
        import irdrone.process as pr

        started = time.perf_counter()
        progress("=" * 60)
        progress("Phase 3.3 Radiometric lines (ArUco target)")
        progress(f"Mission: {mission_path.name}")
        progress("=" * 60)

        vis_range, nir_range = get_vis_nir_ranges(mission_path)
        if vis_range is None or nir_range is None:
            progress("❌ Cannot read the VIS/NIR synchronisation ranges from flight_timeline.json")
            return None

        marker_id = int(config.ARUCO_RADIOMETRIC_MARKER_ID)
        dictionary_name = str(config.ARUCO_RADIOMETRIC_DICTIONARY)
        pattern = _marker_cell_pattern(dictionary_name, marker_id)
        progress(f"Target: ArUco {dictionary_name} ID {marker_id} ({int(pattern.sum())} white and "
                 f"{int((~pattern).sum())} black squares)")

        synchro_dir = mission_path / "Synchro"
        check_dir = synchro_dir / "radiometric_check"
        check_dir.mkdir(parents=True, exist_ok=True)

        aerial = mission_path / "AerialPhotography"
        jobs = []
        for band, (first, last), camera in (("VIS", vis_range, config.VIS_CAMERA), ("NIR", nir_range, config.NIR_CAMERA)):
            for number in range(first, last + 1):
                dng_path = aerial / band / f"{band}_{number:04d}.dng"
                if dng_path.exists():
                    jobs.append((band, f"{number:04d}", dng_path, camera))
        if not jobs:
            progress("❌ No synchronisation image found in AerialPhotography")
            return None

        # Several images at once: a RawTherapee conversion is a separate process, the rest releases the GIL.
        # The conversions share the physical cores; each image takes about 1 GB of memory (hence the cap).
        cpu = max(1, multiprocessing.cpu_count())
        workers = max(1, min(len(jobs), _MAX_WORKERS, cpu // 2))
        rt_threads = max(1, (cpu // 2) // workers)
        progress(f"{len(jobs)} images, {workers} at a time, {rt_threads} RawTherapee thread(s) each")
        previous_threads = pr.rawtherapee_threads       # used by the linear development of Step 4's loader
        pr.rawtherapee_threads = rt_threads
        threads_set = True
        uninstall_timers = _install_timers(pr)

        entries: Dict[str, Dict] = {}
        results: Dict[int, Dict] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # The longest images (NIR) first: those that start last leave the other cores idle at the end
            order = sorted(range(len(jobs)), key=lambda i: jobs[i][0] != "NIR")
            futures = {pool.submit(_process_job, jobs[index], synchro_dir, check_dir, dictionary_name, marker_id,
                                   pattern, rt_threads): index for index in order}
            for done, future in enumerate(as_completed(futures), start=1):
                index = futures[future]
                band, number = jobs[index][0], jobs[index][1]
                results[index] = future.result()
                progress(f"Radiometric detection: {band} {number} ({done}/{len(jobs)})", int(5 + 85 * done / len(jobs)))
                if results[index].get("error"):
                    progress(f"⚠ {band} {number}: {results[index]['error']}")
        for index, (band, number, _dng, _camera) in enumerate(jobs):       # in the order of the images
            entries[f"{band}_{number}"] = results[index]

        measured = sum(1 for e in entries.values() if e.get("bands"))
        if measured == 0:
            progress("❌ The target could not be measured on any image")
            return None
        progress(f"✓ Target measured on {measured} of {len(jobs)} images", 92)
        mean_seconds = {}
        for band in ("VIS", "NIR"):
            stages = {}
            for key, e in entries.items():
                if key.startswith(band + "_"):
                    for name, value in e.get("seconds", {}).items():
                        stages.setdefault(name, []).append(value)
            mean = {name: round(float(np.mean(v)), 1) for name, v in stages.items() if np.mean(v) >= 0.05}
            if mean:
                mean_seconds[band] = mean
                progress(f"Mean seconds per {band} image: " + ", ".join(f"{k} {v}" for k, v in mean.items()))

        lines, reference = compute_radiometric_lines(entries)
        for name, line in lines.items():
            if line.get("saturated_white_images"):
                progress(f"⚠ {name}: white squares saturated on {line['saturated_white_images']} image(s)")
        settings = {
            "marker_dictionary": dictionary_name, "marker_id": marker_id,
            "vis_camera": config.VIS_CAMERA, "nir_camera": config.NIR_CAMERA,
            "vis_range": list(vis_range), "nir_range": list(nir_range),
            "square_sample": f"{2 * _SAMPLE_HALF + 1}x{2 * _SAMPLE_HALF + 1} pixels",
            "workers": workers, "rawtherapee_threads": rt_threads,
            "seconds": round(time.perf_counter() - started, 1),
            "mean_seconds": mean_seconds,
        }
        save_radiometric_results(mission_path, entries, lines, reference, settings)

        progress("=" * 60)
        progress(f"✓ Phase 3.3 Pipeline Complete ({settings['seconds']} s)")
        progress("=" * 60, 100)
        return {"images": entries, "radiometric_lines": lines, "exposure_reference_factor": reference}

    except Exception as e:
        progress(f"❌ Pipeline error: {e}")
        logging.error("Pipeline error details:", exc_info=True)
        return None
    finally:
        if uninstall_timers:
            uninstall_timers()
        if threads_set:
            pr.rawtherapee_threads = previous_threads
