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


def create_aruco_quadruplets(mission_path: Path) -> Optional[Tuple[int, int]]:
    """
    Create JPEG images from VIS and NIR DNGs using RawTherapee for ArUco detection.

    For now: Creates JPEG 8-bit only (for geometric detection validation).
    TODO: Add TIF 16-bit linear radiometric data once RawTherapee issue resolved.

    Uses flight_timeline.json "confirmed" ranges, processes VIS and NIR independently.

    Parameters:
      mission_path: Path to mission

    Returns:
      Tuple of (vis_count, nir_count) created, or None if error
    """
    mission_path = Path(mission_path)

    try:
        from config import require_tool, rawtherapee_environment
        import subprocess

        # Get VIS and NIR ranges from flight_timeline.json
        vis_range, nir_range = get_vis_nir_ranges(mission_path)
        if vis_range is None or nir_range is None:
            logging.error("❌ Cannot read VIS/NIR ranges from flight_timeline.json")
            return None

        logging.info("✓ Ranges loaded from flight_timeline.json")

        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        aruco_folder.mkdir(parents=True, exist_ok=True)

        aerial_photo = mission_path / "AerialPhotography"
        vis_folder = aerial_photo / "VIS"
        nir_folder = aerial_photo / "NIR"

        created_vis = 0
        created_nir = 0

        rt_path = require_tool("RAWTHERAPEEPATH")
        aruco_profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / "Aruco_Detection.pp3"

        if not aruco_profile.exists():
            logging.warning(f"⚠ Aruco_Detection.pp3 not found, will use default")

        # ========== Process VIS images ==========
        logging.info(f"\n📊 Processing VIS images: {vis_range[0]:04d}-{vis_range[1]:04d}")
        vis_start, vis_end = vis_range

        for vis_num in range(vis_start, vis_end + 1):
            try:
                vis_filename = f"VIS_{vis_num:04d}.dng"
                vis_path = vis_folder / vis_filename

                if not vis_path.exists():
                    logging.debug(f"  ⊘ {vis_filename} not found")
                    continue

                logging.info(f"  {vis_filename}...")

                # Create JPEG for ArUco detection with high contrast profile
                temp_jpeg_path = aruco_folder / f".tmp_VIS_{vis_num:04d}_detect.jpg"

                cmd_jpeg = [rt_path, "-t", "-j95", "-o", str(temp_jpeg_path)]
                if aruco_profile.exists():
                    cmd_jpeg.extend(["-p", str(aruco_profile)])
                cmd_jpeg.extend(["-c", str(vis_path)])

                logging.debug(f"    Creating stub image...")
                result = subprocess.call(cmd_jpeg, env=rawtherapee_environment(None),
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                if temp_jpeg_path.exists():
                    # Convert to per-band TIF stubs (R, G, B for radiometric calibration)
                    from image_io import imread, imwrite
                    jpeg_data = imread(str(temp_jpeg_path), cv2.IMREAD_COLOR)
                    if jpeg_data is not None:
                        # Convert 8-bit to 16-bit for compatibility with radiometric calibration
                        tif_data_16 = (jpeg_data.astype(np.uint16) * 257)

                        # Save as stub TIFs for each band (VIS creates R, G, B)
                        for band_idx, band_name in enumerate(["R", "G", "B"]):
                            if band_idx < tif_data_16.shape[2]:
                                band_data = tif_data_16[:, :, band_idx]
                                band_tif_name = f"aruco_{vis_num:04d}_{band_name}.tif"
                                band_tif_path = aruco_folder / band_tif_name
                                if imwrite(str(band_tif_path), band_data):
                                    logging.debug(f"      stub: {band_tif_name}")

                        created_vis += 1

                        # Clean up temp JPEG
                        temp_jpeg_path.unlink(missing_ok=True)
                else:
                    logging.error(f"    ❌ Failed to create stub (exit code {result})")

            except Exception as e:
                logging.error(f"    ❌ Error: {e}")
                continue

        # ========== Process NIR images ==========
        logging.info(f"\n📊 Processing NIR images: {nir_range[0]:04d}-{nir_range[1]:04d}")
        nir_start, nir_end = nir_range

        for nir_num in range(nir_start, nir_end + 1):
            try:
                nir_filename = f"NIR_{nir_num:04d}.dng"
                nir_path = nir_folder / nir_filename

                if not nir_path.exists():
                    logging.debug(f"  ⊘ {nir_filename} not found")
                    continue

                logging.info(f"  {nir_filename}...")

                # Create JPEG for ArUco detection
                temp_jpeg_path = nir_path.parent / f".tmp_NIR_{nir_num:04d}_detect.jpg"

                cmd_jpeg = [rt_path, "-t", "-j95", "-o", str(temp_jpeg_path)]
                if aruco_profile.exists():
                    cmd_jpeg.extend(["-p", str(aruco_profile)])
                cmd_jpeg.extend(["-c", str(nir_path)])

                logging.debug(f"    Creating stub image...")
                result = subprocess.call(cmd_jpeg, env=rawtherapee_environment(None),
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                if temp_jpeg_path.exists():
                    # Convert to per-band TIF stub (NIR uses blue channel)
                    from image_io import imread, imwrite
                    jpeg_data = imread(str(temp_jpeg_path), cv2.IMREAD_COLOR)
                    if jpeg_data is not None:
                        # Convert 8-bit to 16-bit for compatibility with radiometric calibration
                        tif_data_16 = (jpeg_data.astype(np.uint16) * 257)

                        # Save as stub TIF for NIR (blue channel only)
                        blue_channel_16 = tif_data_16[:, :, 0]  # B is at index 0 in BGR
                        nir_tif_name = f"aruco_{nir_num:04d}_NIR.tif"
                        nir_tif_path = aruco_folder / nir_tif_name
                        if imwrite(str(nir_tif_path), blue_channel_16):
                            logging.debug(f"      stub: {nir_tif_name}")

                        created_nir += 1

                        # Clean up temp JPEG
                        temp_jpeg_path.unlink(missing_ok=True)
                else:
                    logging.error(f"    ❌ Failed to create stub (exit code {result})")

            except Exception as e:
                logging.error(f"    ❌ Error: {e}")
                continue

        logging.info(f"\n✓ Created {created_vis} VIS + {created_nir} NIR grayscale stub images")
        logging.info(f"   Stubs stored in: {aruco_folder}")
        logging.info(f"   Diagnostic images in: {mission_path / 'Synchro' / 'radiometric_check'}")

        return created_vis, created_nir

    except Exception as e:
        logging.error(f"❌ Error creating JPEGs: {e}", exc_info=True)
        return None





def save_aruco_diagnostic_images(mission_path: Path, aruco_detections: Dict) -> int:
    """
    Save diagnostic images with ArUco and checkerboard squares drawn.

    For VIS: One diagnostic per image (use band 0 / R since geometry is identical for R/G/B).
    For NIR: One diagnostic per image.

    TIF files are stored per-band (R, G, B for VIS; NIR for NIR) but detection
    is shared (same geometry for all bands of same spectral type).
    """
    try:
        from image_io import imread, imwrite

        check_folder = mission_path / "Synchro" / "radiometric_check"
        check_folder.mkdir(parents=True, exist_ok=True)

        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        saved_count = 0

        logging.info(f"Creating diagnostic images in {check_folder}")

        for key, detections in aruco_detections.items():
            try:
                # Parse key: aruco_VIS_NNNN or aruco_NIR_ZZZZ
                if key.startswith("aruco_VIS_"):
                    is_vis = True
                    num_str = key.replace("aruco_VIS_", "")
                    # For VIS: load R (band 0) for visualization - geometry identical to G and B
                    band_tif_name = f"aruco_{num_str}_R.tif"
                    band_name = "R"
                    band_idx = 0
                elif key.startswith("aruco_NIR_"):
                    is_vis = False
                    num_str = key.replace("aruco_NIR_", "")
                    band_tif_name = f"aruco_{num_str}_NIR.tif"
                    band_name = "NIR"
                    band_idx = 3
                else:
                    logging.warning(f"Unknown key format: {key}")
                    continue

                band_path = aruco_folder / band_tif_name

                if not band_path.exists():
                    logging.debug(f"Cannot find {band_tif_name}")
                    continue

                band = imread(str(band_path), cv2.IMREAD_UNCHANGED)
                if band is None:
                    logging.warning(f"Cannot read {band_tif_name}")
                    continue

                # Normalize to uint8 for display
                if band.dtype == np.uint16:
                    band_disp = (band.astype(np.float32) / 256).astype(np.uint8)
                else:
                    band_disp = band.astype(np.uint8)

                # Convert to BGR for drawing
                band_color = cv2.cvtColor(band_disp, cv2.COLOR_GRAY2BGR)

                # Draw ArUco and checkerboard if detected
                band_key = f"band_{band_idx}"
                if band_key in detections and detections[band_key].get("detected"):
                    center = detections[band_key].get("center")
                    corners = detections[band_key].get("corners")

                    if center and corners:
                        # Draw ArUco corners and center
                        cx, cy = int(center[0]), int(center[1])
                        cv2.circle(band_color, (cx, cy), 10, (0, 0, 255), 3)

                        corners_arr = np.array(corners, dtype=np.int32)
                        cv2.polylines(band_color, [corners_arr], True, (0, 0, 255), 3)

                        # Draw small cross at ArUco center
                        cv2.line(band_color, (cx - 20, cy), (cx + 20, cy), (0, 0, 255), 2)
                        cv2.line(band_color, (cx, cy - 20), (cx, cy + 20), (0, 0, 255), 2)

                        # Locate and draw checkerboard squares
                        square_centers = locate_aruco_checkerboard_squares(corners_arr.astype(np.float32))
                        if square_centers is not None and len(square_centers) == 16:
                            for sq_idx, (sq_x, sq_y) in enumerate(square_centers):
                                sq_x, sq_y = int(sq_x), int(sq_y)
                                cv2.line(band_color, (sq_x - 5, sq_y), (sq_x + 5, sq_y), (255, 255, 0), 1)
                                cv2.line(band_color, (sq_x, sq_y - 5), (sq_x, sq_y + 5), (255, 255, 0), 1)
                                cv2.circle(band_color, (sq_x, sq_y), 3, (255, 255, 0), 1)
                        else:
                            logging.warning(f"Could not locate checkerboard squares for {key}")
                else:
                    cv2.putText(band_color, "NO DETECTION", (50, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Save ONE diagnostic image per image (not per-band)
                modality = "VIS" if is_vis else "NIR"
                output_name = f"{modality}_{num_str}_radiometric.jpg"
                output_path = check_folder / output_name

                if imwrite(str(output_path), band_color):
                    logging.debug(f"Saved: {output_name}")
                    saved_count += 1
                else:
                    logging.warning(f"Failed to save: {output_path}")

            except Exception as e:
                logging.warning(f"Error creating diagnostic for {key}: {e}")
                continue

        logging.info(f"✓ Diagnostic images saved: {saved_count} in {check_folder}")
        return saved_count

    except Exception as e:
        logging.error(f"Error creating diagnostic images: {e}", exc_info=True)
        return 0


def detect_aruco_id0_in_quadruplets(mission_path: Path) -> Dict[str, Dict]:
    """
    Detect ArUco ID0 in both VIS and NIR images using ranges from flight_timeline.json.

    Uses Aruco_Detection.pp3 JPEG for detection (not TIF).
    Returns detection results with VIS_/NIR_ prefixes to avoid collisions.
    """
    import subprocess
    from config import require_tool, rawtherapee_environment

    mission_path = Path(mission_path)

    try:
        from image_io import imread

        # Get VIS and NIR ranges from flight_timeline.json
        vis_range, nir_range = get_vis_nir_ranges(mission_path)
        if vis_range is None or nir_range is None:
            logging.error("❌ Cannot read VIS/NIR ranges")
            return {}

        # ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

        results = {}
        profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / "Aruco_Detection.pp3"
        rt_path = require_tool("RAWTHERAPEEPATH")

        # ========== Process VIS images ==========
        logging.info(f"🔍 Detecting ArUco ID0 in VIS: {vis_range[0]:04d}-{vis_range[1]:04d}")
        aerial_photo_vis = mission_path / "AerialPhotography" / "VIS"

        for vis_num in range(vis_range[0], vis_range[1] + 1):
            try:
                vis_file = aerial_photo_vis / f"VIS_{vis_num:04d}.dng"
                if not vis_file.exists():
                    continue

                # Create JPEG for detection
                jpeg_path = vis_file.parent / f"VIS_{vis_num:04d}_aruco.jpg"
                if not jpeg_path.exists():
                    cmd = [rt_path, "-t", "-j95", "-o", str(jpeg_path), "-p", str(profile), "-c", str(vis_file)]
                    subprocess.call(cmd, env=rawtherapee_environment(None),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                # Load and detect
                img = imread(str(jpeg_path), cv2.IMREAD_COLOR)
                if img is None:
                    logging.debug(f"  Cannot read {vis_file.name}")
                    continue

                corners, ids, _ = detector.detectMarkers(img)

                # Key with VIS prefix to avoid collisions
                key = f"aruco_VIS_{vis_num:04d}"

                if ids is None:
                    results[key] = {f"band_{b}": {"detected": False} for b in range(4)}
                    continue

                # Find ID0
                id0_found = False
                for corner, mid in zip(corners, ids.flatten()):
                    if mid == 0:
                        corners_arr = corner.reshape((4, 2))
                        center = np.mean(corners_arr, axis=0)
                        detection = {"detected": True, "center": center.tolist(), "corners": corners_arr.tolist()}
                        results[key] = {f"band_{b}": detection for b in range(4)}
                        logging.debug(f"  ✓ VIS_{vis_num:04d} ID0 at ({center[0]:.0f}, {center[1]:.0f})")
                        id0_found = True
                        break

                if not id0_found:
                    results[key] = {f"band_{b}": {"detected": False} for b in range(4)}

            except Exception as e:
                logging.debug(f"  Error VIS_{vis_num:04d}: {e}")
                continue

        # ========== Process NIR images ==========
        logging.info(f"🔍 Detecting ArUco ID0 in NIR: {nir_range[0]:04d}-{nir_range[1]:04d}")
        aerial_photo_nir = mission_path / "AerialPhotography" / "NIR"

        for nir_num in range(nir_range[0], nir_range[1] + 1):
            try:
                nir_file = aerial_photo_nir / f"NIR_{nir_num:04d}.dng"
                if not nir_file.exists():
                    continue

                # Create JPEG for detection
                jpeg_path = nir_file.parent / f"NIR_{nir_num:04d}_aruco.jpg"
                if not jpeg_path.exists():
                    cmd = [rt_path, "-t", "-j95", "-o", str(jpeg_path), "-p", str(profile), "-c", str(nir_file)]
                    subprocess.call(cmd, env=rawtherapee_environment(None),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                # Load and detect
                img = imread(str(jpeg_path), cv2.IMREAD_COLOR)
                if img is None:
                    logging.debug(f"  Cannot read {nir_file.name}")
                    continue

                corners, ids, _ = detector.detectMarkers(img)

                # Key with NIR prefix to avoid collisions
                key = f"aruco_NIR_{nir_num:04d}"

                if ids is None:
                    results[key] = {f"band_{b}": {"detected": False} for b in range(4)}
                    continue

                # Find ID0
                id0_found = False
                for corner, mid in zip(corners, ids.flatten()):
                    if mid == 0:
                        corners_arr = corner.reshape((4, 2))
                        center = np.mean(corners_arr, axis=0)
                        detection = {"detected": True, "center": center.tolist(), "corners": corners_arr.tolist()}
                        results[key] = {f"band_{b}": detection for b in range(4)}
                        logging.debug(f"  ✓ NIR_{nir_num:04d} ID0 at ({center[0]:.0f}, {center[1]:.0f})")
                        id0_found = True
                        break

                if not id0_found:
                    results[key] = {f"band_{b}": {"detected": False} for b in range(4)}

            except Exception as e:
                logging.debug(f"  Error NIR_{nir_num:04d}: {e}")
                continue

        logging.info(f"✓ Detection complete: {len(results)} images processed (VIS + NIR)")
        return results

    except Exception as e:
        logging.error(f"❌ Error detecting ArUco: {e}", exc_info=True)
        return {}



def extract_aruco_square_values(band: np.ndarray, square_centers: np.ndarray) -> Optional[Dict]:
    """
    Extract pixel values from ArUco checkerboard squares.

    For each of 16 squares in the ArUco marker, samples pixels around the center
    and classifies them as black or white based on intensity.

    Parameters:
      band: Single-band image (H x W) - uint16 or uint8
      square_centers: 16x2 array of square center points

    Returns:
      Dict with extraction results (black/white statistics), or None if error
    """
    try:
        if square_centers.shape[0] != 16:
            logging.warning(f"Expected 16 square centers, got {square_centers.shape[0]}")
            return None

        # Extract pixel values at each square center
        square_values = []
        for cx, cy in square_centers:
            x, y = int(cx), int(cy)
            # Sample 5x5 neighborhood around center
            x_start = max(0, x - 2)
            x_end = min(band.shape[1], x + 3)
            y_start = max(0, y - 2)
            y_end = min(band.shape[0], y + 3)

            sample = band[y_start:y_end, x_start:x_end]
            if sample.size > 0:
                mean_val = sample.mean()
                square_values.append(float(mean_val))
            else:
                logging.warning(f"Empty sample at ({cx:.1f}, {cy:.1f})")
                return None

        if len(square_values) < 16:
            logging.warning(f"Could not sample all 16 squares: got {len(square_values)}")
            return None

        # Classify into black and white by intensity
        # For a checkerboard, half should be dark (black) and half bright (white)
        square_values_sorted = sorted(enumerate(square_values), key=lambda x: x[1])

        # Indices 0-7 are darkest (black), 8-15 are brightest (white)
        black_indices = [idx for idx, _ in square_values_sorted[:8]]
        white_indices = [idx for idx, _ in square_values_sorted[8:]]

        black_vals = [square_values[i] for i in black_indices]
        white_vals = [square_values[i] for i in white_indices]

        result = {
            "success": True,
            "square_count": 16,
            "square_values": square_values,
            "black_indices": black_indices,
            "white_indices": white_indices,
            "black_mean": float(np.mean(black_vals)),
            "white_mean": float(np.mean(white_vals)),
            "black_std": float(np.std(black_vals)),
            "white_std": float(np.std(white_vals)),
        }

        logging.info(f"ArUco squares: black={np.mean(black_vals):.1f}±{np.std(black_vals):.1f}, "
                    f"white={np.mean(white_vals):.1f}±{np.std(white_vals):.1f}")

        return result

    except Exception as e:
        logging.error(f"Error extracting ArUco square values: {e}")
        return None

    """
    Locate centers of 4x4 black/white squares in bib calibration pattern.

    Uses adaptive thresholding and contour detection to find the 16 squares
    of a 4x4_50 checkerboard pattern within the ROI.

    Parameters:
      band: Single-band image (H x W)
      bib_roi: (x, y, w, h) region of interest

    Returns:
      Nx2 array of square centers (x, y), or None if detection fails
    """
    try:
        x, y, w, h = bib_roi

        # Extract ROI
        roi = band[y:y+h, x:x+w]

        # Normalize to 0-255 for processing
        if roi.dtype == np.uint16:
            gray = (roi.astype(np.float32) / 256).astype(np.uint8)
        else:
            gray = roi.astype(np.uint8)

        adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                 cv2.THRESH_BINARY, 51, 2)

        # Find contours
        contours, _ = cv2.findContours(adaptive_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) < 16:
            logging.warning(f"Found {len(contours)} contours, expected ~16 for 4x4 bib")
            return None

        # Get centers of largest contours (the actual squares)
        centers = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 50:  # Minimum size for valid square
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"]) + x
                    cy = int(M["m01"] / M["m00"]) + y
                    centers.append([cx, cy])

        # Sort centers in grid order (top-left to bottom-right)
        if len(centers) >= 16:
            centers = sorted(centers, key=lambda p: (p[1], p[0]))[:16]
            return np.array(centers, dtype=np.float32)

        return None

    except Exception as e:
        logging.warning(f"Error finding bib squares: {e}")
        return None


def extract_bib_pixel_values(band: np.ndarray, bib_roi: Tuple[int, int, int, int],
                            aruco_center: Tuple[float, float]) -> Optional[Dict]:
    """
    Extract pixel values from bib calibration pattern in a single band.

    Locate 4x4 bib pattern and extract mean pixel values from black and white squares.

    Parameters:
      band: Single-band image (H x W) - uint16 or uint8
      bib_roi: (x, y, w, h) region of interest
      aruco_center: (cx, cy) center of ArUco ID0 for reference

    Returns:
      Dict with extraction results for the band, or None if error
    """
    try:
        # Find bib square centers in this band
        centers = find_bib_square_centers(band, bib_roi)
        if centers is None:
            logging.warning(f"Could not locate bib squares in ROI {bib_roi}")
            return None

        # Extract pixel values at each square center
        square_values = []
        for cx, cy in centers:
            # Sample 3x3 neighborhood around center
            x, y = int(cx), int(cy)
            sample = band[max(0, y-1):min(band.shape[0], y+2),
                         max(0, x-1):min(band.shape[1], x+2)]
            if sample.size > 0:
                mean_val = sample.mean()
                square_values.append(float(mean_val))

        if len(square_values) < 16:
            logging.warning(f"Found only {len(square_values)} square values, expected 16")
            return None

        # Compute black/white statistics
        square_values.sort()
        black_squares = square_values[:8]  # Darker 8
        white_squares = square_values[8:]  # Lighter 8

        result = {
            "success": True,
            "centers": centers.tolist(),
            "black_mean": float(np.mean(black_squares)),
            "white_mean": float(np.mean(white_squares)),
            "black_std": float(np.std(black_squares)),
            "white_std": float(np.std(white_squares)),
        }

        logging.info(f"Bib extraction: black={np.mean(black_squares):.1f}, "
                    f"white={np.mean(white_squares):.1f}")

        return result

    except Exception as e:
        logging.error(f"Error extracting bib values: {e}")
        return None


def locate_bib_in_quadruplets(mission_path: Path, aruco_detections: Dict) -> Dict[str, Dict]:
    """
    Extract radiometric calibration from ArUco checkerboard squares.

    For each detected ArUco ID0, locates the 16 squares of the 4x4 checkerboard
    and extracts black/white pixel values from each band.
    Handles both VIS (aruco_VIS_NNNN) and NIR (aruco_NIR_ZZZZ) keys.

    Parameters:
      mission_path: Path to mission
      aruco_detections: Results from detect_aruco_id0_in_quadruplets()
                       Must include "corners" for each detection

    Returns:
      Dict mapping key → extraction results per band
    """
    mission_path = Path(mission_path)

    try:
        from image_io import imread

        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        results = {}

        logging.info(f"Extracting ArUco checkerboard values from {len(aruco_detections)} images")

        for key, detections in aruco_detections.items():
            try:
                # Parse key: aruco_VIS_NNNN or aruco_NIR_ZZZZ
                if key.startswith("aruco_VIS_"):
                    is_vis = True
                    num_str = key.replace("aruco_VIS_", "")
                elif key.startswith("aruco_NIR_"):
                    is_vis = False
                    num_str = key.replace("aruco_NIR_", "")
                else:
                    logging.warning(f"Unknown key format: {key}")
                    continue

                # Find ArUco corners and center from detection
                aruco_corners = None
                aruco_center = None

                for band_key, band_result in detections.items():
                    if band_result.get("detected"):
                        corners = band_result.get("corners")
                        center = band_result.get("center")
                        if corners and center:
                            aruco_corners = np.array(corners, dtype=np.float32)
                            aruco_center = tuple(center)
                            break

                if aruco_corners is None or aruco_center is None:
                    logging.warning(f"{key}: No ArUco detected, skipping extraction")
                    results[key] = {"error": "No ArUco reference"}
                    continue

                # Locate the 16 checkerboard squares from ArUco corners
                square_centers = locate_aruco_checkerboard_squares(aruco_corners)
                if square_centers is None or len(square_centers) != 16:
                    logging.error(f"{key}: Failed to locate 16 checkerboard squares")
                    results[key] = {"error": "Failed to locate checkerboard"}
                    continue

                logging.debug(f"{key}: Located 16 checkerboard squares")

                # Load per-band TIF and extract values for each band
                band_results = {}

                if is_vis:
                    # VIS: Extract from R, G, B bands
                    for band_idx, band_name in enumerate(["R", "G", "B"]):
                        band_tif_name = f"aruco_{num_str}_{band_name}.tif"
                        band_path = aruco_folder / band_tif_name

                        if not band_path.exists():
                            logging.warning(f"Cannot find {band_tif_name}")
                            continue

                        band = imread(str(band_path), cv2.IMREAD_UNCHANGED)
                        if band is None:
                            logging.warning(f"Cannot read {band_tif_name}")
                            continue

                        # Extract ArUco square values from this band
                        square_values = extract_aruco_square_values(band, square_centers)
                        if square_values:
                            band_results[f"band_{band_idx}"] = square_values
                        else:
                            logging.warning(f"{key} {band_name}: Extraction failed")
                else:
                    # NIR: Extract from NIR band only
                    band_tif_name = f"aruco_{num_str}_NIR.tif"
                    band_path = aruco_folder / band_tif_name

                    if not band_path.exists():
                        logging.warning(f"Cannot find {band_tif_name}")
                        results[key] = {"error": f"File not found: {band_tif_name}"}
                        continue

                    band = imread(str(band_path), cv2.IMREAD_UNCHANGED)
                    if band is None:
                        logging.warning(f"Cannot read {band_tif_name}")
                        results[key] = {"error": "Cannot read NIR TIF"}
                        continue

                    # Extract ArUco square values from NIR band
                    square_values = extract_aruco_square_values(band, square_centers)
                    if square_values:
                        band_results["band_3"] = square_values
                    else:
                        logging.warning(f"{key}: Extraction failed")

                if band_results:
                    results[key] = band_results
                else:
                    results[key] = {"error": "No band data extracted"}

            except Exception as e:
                logging.warning(f"{key}: {e}")
                results[key] = {"error": str(e)}
                continue

        logging.info(f"Checkerboard extraction complete: {len(results)} images processed")
        return results

    except Exception as e:
        logging.error(f"Error extracting checkerboard values: {e}")
        return {}


def compute_radiometric_calibration(mission_path: Path, bib_extractions: Dict) -> Optional[Dict]:
    """
    Compute radiometric calibration factors from averaged bib measurements.

    Averages black/white square values across all synchro images to establish
    radiometric reference calibration factors per band.

    Parameters:
      mission_path: Path to mission
      bib_extractions: Results from locate_bib_in_quadruplets()

    Returns:
      Dict with per-band calibration factors (reference black/white values),
      or None if error
    """
    try:
        results = {}
        band_data = {f"band_{i}": [] for i in range(4)}

        # Collect all measurements
        for tif_name, extraction in bib_extractions.items():
            if extraction.get("error"):
                logging.debug(f"Skipping {tif_name}: {extraction['error']}")
                continue

            for band_name in band_data.keys():
                if band_name in extraction:
                    band_info = extraction[band_name]
                    if band_info.get("success"):
                        band_data[band_name].append({
                            "black": band_info.get("black_mean", 0),
                            "white": band_info.get("white_mean", 0),
                            "black_std": band_info.get("black_std", 0),
                            "white_std": band_info.get("white_std", 0),
                        })

        # Compute calibration per band
        for band_name, measurements in band_data.items():
            if len(measurements) == 0:
                logging.warning(f"{band_name}: No valid measurements")
                results[band_name] = {"error": "No data"}
                continue

            black_vals = [m["black"] for m in measurements]
            white_vals = [m["white"] for m in measurements]

            cal = {
                "num_samples": len(measurements),
                "black_mean": float(np.mean(black_vals)),
                "black_std": float(np.std(black_vals)),
                "white_mean": float(np.mean(white_vals)),
                "white_std": float(np.std(white_vals)),
                "white_black_ratio": float(np.mean(white_vals) / (np.mean(black_vals) + 1e-6))
            }

            results[band_name] = cal

            logging.info(f"{band_name}: {cal['num_samples']} samples, "
                        f"black={cal['black_mean']:.1f}±{cal['black_std']:.1f}, "
                        f"white={cal['white_mean']:.1f}±{cal['white_std']:.1f}, "
                        f"ratio={cal['white_black_ratio']:.2f}")

        return results

    except Exception as e:
        logging.error(f"Error computing calibration: {e}")
        return None


def save_aruco_calibration_results(mission_path: Path,
                                   aruco_detections: Dict,
                                   bib_extractions: Dict,
                                   calibration: Dict) -> bool:
    """
    Save Phase 3.3 ArUco calibration results to mission folder.

    Parameters:
      mission_path: Path to mission
      aruco_detections: Results from detect_aruco_id0_in_quadruplets()
      bib_extractions: Results from locate_bib_in_quadruplets()
      calibration: Results from compute_radiometric_calibration()

    Returns:
      True if saved successfully
    """
    try:
        output_dir = mission_path / "Synchro" / "aruco_calibration_results"
        output_dir.mkdir(parents=True, exist_ok=True)

        results_summary = {
            "mission": str(mission_path),
            "timestamp": __import__("datetime").datetime.now().isoformat(),
            "phase": "3.3",
            "aruco_detections": aruco_detections,
            "bib_extractions": bib_extractions,
            "radiometric_calibration": calibration
        }

        output_file = output_dir / "phase_3_3_results.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results_summary, f, indent=2, default=str)

        logging.info(f"Saved calibration results to {output_file}")
        return True

    except Exception as e:
        logging.error(f"Error saving results: {e}")
        return False


def run_phase_3_3_pipeline(mission_path: Path, progress_callback=None) -> Optional[Dict]:
    """
    Execute complete Phase 3.3 ArUco calibration pipeline.

    Orchestrates all Étapes 2-5:
    2. Create TIF quadruplets
    3. Detect ArUco ID0
    4. Extract bib square values
    5. Compute radiometric calibration

    Parameters:
      mission_path: Path to mission
      progress_callback: Optional function(message, percent) for progress updates

    Returns:
      Combined results dict, or None if error
    """
    mission_path = Path(mission_path)

    def progress(msg, pct=None):
        if progress_callback:
            progress_callback(msg, pct)
        logging.info(msg)

    try:
        progress("=" * 60)
        progress("Phase 3.3 ArUco Calibration Pipeline")
        progress(f"Mission: {mission_path.name}")
        progress("=" * 60)

        # Étape 2: Create TIF files from VIS and NIR
        progress("\n📊 Étape 2: Creating TIF files (VIS + NIR)...")
        result = create_aruco_quadruplets(mission_path)
        if result is None:
            progress("❌ Error creating TIF files - cannot continue")
            return None

        created_vis, created_nir = result
        if created_vis == 0 and created_nir == 0:
            progress("❌ No TIF files created - cannot continue")
            return None

        progress(f"✓ Étape 2 complete: {created_vis} VIS + {created_nir} NIR TIF files created", 25)

        # Étape 3: Detect ArUco
        progress("\n🔍 Étape 3: Detecting ArUco ID0...")
        aruco_detections = detect_aruco_id0_in_quadruplets(mission_path)
        if not aruco_detections:
            progress("❌ No ArUco detections found")
            return None

        progress(f"✓ Étape 3 complete: {len(aruco_detections)} quadruplets analyzed", 50)

        # Save diagnostic images
        progress("\n📸 Saving diagnostic images...")
        save_aruco_diagnostic_images(mission_path, aruco_detections)
        progress("✓ Diagnostic images saved to Check_ARUCO/", 60)

        # Étape 4: Extract bib
        progress("\n📐 Étape 4: Extracting bib square values...")
        bib_extractions = locate_bib_in_quadruplets(mission_path, aruco_detections)
        if not bib_extractions:
            progress("❌ No bib extractions found")
            return None

        progress(f"✓ Étape 4 complete: {len(bib_extractions)} quadruplets processed", 75)

        # Étape 5: Compute calibration
        progress("\n📈 Étape 5: Computing radiometric calibration...")
        calibration = compute_radiometric_calibration(mission_path, bib_extractions)
        if not calibration:
            progress("❌ Calibration computation failed")
            return None

        progress("✓ Étape 5 complete: Calibration computed", 85)

        # Save results
        progress("\n💾 Saving results...")
        save_aruco_calibration_results(mission_path, aruco_detections, bib_extractions, calibration)

        progress("\n" + "=" * 60)
        progress("✓ Phase 3.3 Pipeline Complete")
        progress("=" * 60, 100)

        return {
            "created_vis": created_vis,
            "created_nir": created_nir,
            "aruco_detections": aruco_detections,
            "bib_extractions": bib_extractions,
            "radiometric_calibration": calibration
        }

    except Exception as e:
        progress(f"❌ Pipeline error: {e}")
        logging.error(f"Pipeline error details:", exc_info=True)
        return None
