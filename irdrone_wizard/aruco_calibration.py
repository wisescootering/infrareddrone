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


def load_raw_dng(path: str) -> Optional[np.ndarray]:
    """
    Load DNG file as linear uint16 using multiple strategies.

    1. Try rawpy first (fastest if it works)
    2. Try RawTherapee CLI conversion (most reliable for non-Adobe DNG)
    3. Try cv2 fallback as last resort

    Parameters:
      path: Path to DNG file

    Returns:
      Raw data as uint16 (H x W single-band), or None if error
    """
    path_obj = Path(path)
    logging.debug(f"Loading DNG: {path_obj.name}")

    # Strategy 1: Try rawpy
    try:
        import rawpy

        logging.debug(f"  Attempting rawpy...")
        with rawpy.imread(path) as raw:
            data = raw.raw_image_visible.copy().astype(np.uint16)

            if data is not None and data.size > 0 and data.max() > 0:
                logging.debug(f"  ✓ rawpy OK: shape={data.shape}, min={data.min()}, max={data.max()}, mean={data.mean():.1f}")
                return data
            else:
                logging.debug(f"  rawpy returned invalid data: size={data.size if data is not None else 'None'}, max={data.max() if data is not None else 'N/A'}")

    except Exception as e:
        logging.debug(f"  rawpy failed: {type(e).__name__}: {e}")

    # Strategy 2: Try RawTherapee CLI
    try:
        import subprocess
        import tempfile
        import shutil

        logging.debug(f"  Attempting RawTherapee CLI...")

        # Check if rawtherapee exists
        rt_path = shutil.which("rawtherapee")
        if not rt_path:
            logging.debug(f"  RawTherapee not found in PATH")
        else:
            logging.debug(f"  Found RawTherapee at: {rt_path}")

            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)

                # Determine profile based on image type
                if "NIR" in str(path) or "nir" in str(path):
                    profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / "SJCAM_linear.pp3"
                else:
                    profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / "DJI_neutral_linear.pp3"

                logging.debug(f"  Using profile: {profile.name} (exists={profile.exists()})")

                rt_cmd = [
                    rt_path,
                    "-c", str(path_obj),
                    "-o", str(tmpdir_path),
                    "-p", str(profile) if profile.exists() else ""
                ]

                # Remove empty strings from command
                rt_cmd = [x for x in rt_cmd if x]

                logging.debug(f"  Running: {' '.join(rt_cmd)}")

                result = subprocess.run(rt_cmd, capture_output=True, timeout=60, text=True)

                logging.debug(f"  RawTherapee return code: {result.returncode}")
                if result.stdout:
                    logging.debug(f"  RawTherapee stdout: {result.stdout[:200]}")
                if result.stderr:
                    logging.debug(f"  RawTherapee stderr: {result.stderr[:200]}")

                if result.returncode == 0:
                    # Find the generated TIF
                    tif_files = list(tmpdir_path.glob("*.tif"))
                    logging.debug(f"  Generated files: {[f.name for f in tmpdir_path.iterdir()]}")
                    logging.debug(f"  TIF files found: {len(tif_files)}")

                    if tif_files:
                        tif_path = tif_files[0]
                        logging.debug(f"  Loading TIF: {tif_path.name}")

                        from image_io import imread
                        data = imread(str(tif_path), cv2.IMREAD_UNCHANGED)

                        if data is not None and data.size > 0:
                            logging.debug(f"  ✓ RawTherapee OK: shape={data.shape}, dtype={data.dtype}, min={data.min()}, max={data.max()}, mean={data.mean():.1f}")
                            return data
                        else:
                            logging.debug(f"  TIF read failed: data={'None' if data is None else f'size={data.size}, max={data.max()}'}")
                    else:
                        logging.debug(f"  No TIF files generated by RawTherapee")
                else:
                    logging.debug(f"  RawTherapee failed with return code {result.returncode}")

    except Exception as e:
        logging.debug(f"  RawTherapee failed: {type(e).__name__}: {e}")

    # Strategy 3: Try cv2.imread fallback
    try:
        logging.debug(f"  Attempting cv2.imread fallback...")
        from image_io import imread

        data = imread(path, cv2.IMREAD_UNCHANGED)

        if data is not None and data.size > 0:
            if data.dtype == np.uint16:
                logging.debug(f"  ✓ cv2 OK (uint16): shape={data.shape}, min={data.min()}, max={data.max()}, mean={data.mean():.1f}")
                return data
            elif data.dtype == np.uint8:
                logging.debug(f"  cv2 loaded uint8, upscaling to uint16")
                scaled = (data.astype(np.uint16) * 256)
                logging.debug(f"  ✓ cv2 OK (uint8→uint16): shape={scaled.shape}, min={scaled.min()}, max={scaled.max()}")
                return scaled
            else:
                logging.debug(f"  cv2 loaded unknown dtype: {data.dtype}, converting to uint16")
                return data.astype(np.uint16)
        else:
            logging.debug(f"  cv2 returned invalid data: data={'None' if data is None else f'size={data.size}'}")

    except Exception as e:
        logging.debug(f"  cv2.imread failed: {type(e).__name__}: {e}")

    logging.error(f"❌ FAILED to load {path_obj.name} with ANY method")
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
        from image_io import imwrite

        logging.info("Identifying synchro images...")
        # Identify synchro images only
        synchro_pairs = identify_synchro_images(mission_path)
        if not synchro_pairs:
            logging.error("❌ No synchro image pairs identified - cannot continue")
            return None

        logging.info(f"✓ Found {len(synchro_pairs)} synchro pairs")

        logging.info("Loading Zhang calibrations...")
        # Load calibrations
        cal_dji = load_zhang_calibration('DJI')
        cal_sjcam = load_zhang_calibration('sjcam')

        if not cal_dji or not cal_sjcam:
            logging.error("❌ Cannot load Zhang calibrations")
            return 0

        logging.info("✓ Calibrations loaded")

        # Create output folder
        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        aruco_folder.mkdir(parents=True, exist_ok=True)

        logging.info(f"Creating TIF quadruplets in {aruco_folder}")

        created_count = 0
        aerial_photo = mission_path / "AerialPhotography"

        for idx, (vis_filename, nir_filename) in enumerate(synchro_pairs.items()):
            try:
                logging.info(f"[{idx+1}/{len(synchro_pairs)}] Processing {vis_filename}...")

                # Load VIS DNG as linear uint16
                vis_path = aerial_photo / "VIS" / vis_filename
                logging.debug(f"  Loading VIS: {vis_path.name}")
                vis_raw = load_raw_dng(str(vis_path))
                if vis_raw is None:
                    logging.error(f"  ❌ Cannot read VIS: {vis_path.name}")
                    continue

                logging.debug(f"  VIS loaded: shape={vis_raw.shape}, dtype={vis_raw.dtype}, "
                            f"min={vis_raw.min()}, max={vis_raw.max()}")

                # Load NIR DNG as linear uint16
                nir_path = aerial_photo / "NIR" / nir_filename
                logging.debug(f"  Loading NIR: {nir_path.name}")
                nir_raw = load_raw_dng(str(nir_path))
                if nir_raw is None:
                    logging.error(f"  ❌ Cannot read NIR: {nir_path.name}")
                    continue

                logging.debug(f"  NIR loaded: shape={nir_raw.shape}, dtype={nir_raw.dtype}, "
                            f"min={nir_raw.min()}, max={nir_raw.max()}")

                # Undistort both
                logging.debug("  Undistorting...")
                vis_undist = undistort_image(vis_raw, cal_dji)
                nir_undist = undistort_image(nir_raw, cal_sjcam)

                logging.debug(f"  After undistort: VIS shape={vis_undist.shape}, "
                            f"NIR shape={nir_undist.shape}")

                # Ensure same size
                h, w = vis_undist.shape[:2]
                nir_undist = nir_undist[:h, :w]

                # Create 4-band TIF (R, G, B from VIS red, NIR, NIR, NIR)
                # For single-band sensors, duplicate the band
                logging.debug("  Stacking bands...")
                quadruplet = np.stack([
                    vis_undist,  # Red
                    vis_undist,  # Green (duplicate)
                    vis_undist,  # Blue (duplicate)
                    nir_undist   # NIR
                ], axis=-1).astype(np.uint16)

                logging.debug(f"  Quadruplet created: shape={quadruplet.shape}, dtype={quadruplet.dtype}")

                # Save TIF
                output_name = f"aruco_{vis_filename.split('_')[1].split('.')[0]}.tif"
                output_path = aruco_folder / output_name

                logging.debug(f"  Writing TIF: {output_path.name}")
                if imwrite(str(output_path), quadruplet):
                    logging.info(f"  ✓ Created: {output_name}")
                    created_count += 1
                else:
                    logging.error(f"  ❌ Failed to write: {output_path}")

            except Exception as e:
                logging.error(f"  ❌ Error processing {vis_filename}: {e}", exc_info=True)
                continue

        logging.info(f"✓ ArUco quadruplets creation complete: {created_count} pairs created")
        return created_count

    except Exception as e:
        logging.error(f"❌ Error creating ArUco quadruplets: {e}", exc_info=True)
        return None


def save_aruco_diagnostic_images(mission_path: Path, aruco_detections: Dict) -> int:
    """
    Save diagnostic images with detected ArUcos drawn.

    For each quadruplet, creates control images showing ArUco ID0 detection
    per band, similar to Check_ARUCO folder. Draws red borders around detected regions.

    Parameters:
      mission_path: Path to mission
      aruco_detections: Results from detect_aruco_id0_in_quadruplets()

    Returns:
      Number of diagnostic images saved
    """
    try:
        from image_io import imread, imwrite

        check_aruco_folder = mission_path / "Synchro" / "Check_ARUCO"
        check_aruco_folder.mkdir(parents=True, exist_ok=True)

        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        saved_count = 0

        logging.info(f"Creating diagnostic images in {check_aruco_folder}")

        for tif_name, detections in aruco_detections.items():
            try:
                # Load quadruplet
                tif_path = aruco_folder / tif_name
                quadruplet = imread(str(tif_path), cv2.IMREAD_UNCHANGED)
                if quadruplet is None:
                    logging.warning(f"Cannot read {tif_name} for diagnostics")
                    continue

                # Extract base name
                base_name = tif_name.replace("aruco_", "").replace(".tif", "")

                # Save per-band diagnostic images
                for band_idx in range(quadruplet.shape[2]):
                    band = quadruplet[:, :, band_idx]

                    # Normalize to uint8 for display
                    if band.dtype == np.uint16:
                        band_disp = (band.astype(np.float32) / 256).astype(np.uint8)
                    else:
                        band_disp = band.astype(np.uint8)

                    # Convert to BGR for drawing
                    band_color = cv2.cvtColor(band_disp, cv2.COLOR_GRAY2BGR)

                    # Draw ArUco if detected
                    band_name = f"band_{band_idx}"
                    if band_name in detections and detections[band_name].get("detected"):
                        center = detections[band_name].get("center")
                        corners = detections[band_name].get("corners")

                        if center and corners:
                            # Draw center with red circle
                            cx, cy = int(center[0]), int(center[1])
                            cv2.circle(band_color, (cx, cy), 10, (0, 0, 255), 3)

                            # Draw corners with red polygon
                            corners_arr = np.array(corners, dtype=np.int32)
                            cv2.polylines(band_color, [corners_arr], True, (0, 0, 255), 3)

                            # Draw small cross at center
                            cv2.line(band_color, (cx - 20, cy), (cx + 20, cy), (0, 0, 255), 2)
                            cv2.line(band_color, (cx, cy - 20), (cx, cy + 20), (0, 0, 255), 2)
                    else:
                        # If not detected, draw text
                        cv2.putText(band_color, "NO DETECTION", (50, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    # Save diagnostic image
                    if band_idx < 3:
                        band_name_str = ["R", "G", "B"][band_idx]
                    else:
                        band_name_str = "NIR"

                    output_name = f"VIS_{base_name}_{band_name_str}_aruco.jpg"
                    output_path = check_aruco_folder / output_name

                    if imwrite(str(output_path), band_color):
                        logging.debug(f"Saved: {output_name}")
                        saved_count += 1
                    else:
                        logging.warning(f"Failed to save: {output_path}")

            except Exception as e:
                logging.warning(f"Error creating diagnostic for {tif_name}: {e}")
                continue

        logging.info(f"✓ Diagnostic images saved: {saved_count}")
        return saved_count

    except Exception as e:
        logging.error(f"Error creating diagnostic images: {e}", exc_info=True)
        return 0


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
            logging.error(f"❌ ArUco folder not found: {aruco_folder}")
            return {}

        # ArUco detector
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        detector = cv2.aruco.ArucoDetector(aruco_dict)

        results = {}
        tif_files = sorted(aruco_folder.glob("aruco_*.tif"))

        logging.info(f"🔍 Detecting ArUco ID0 in {len(tif_files)} quadruplets")

        for idx, tif_path in enumerate(tif_files):
            try:
                logging.info(f"[{idx+1}/{len(tif_files)}] Reading {tif_path.name}...")

                # Load 4-band TIF
                quadruplet = imread(str(tif_path), cv2.IMREAD_UNCHANGED)
                if quadruplet is None:
                    logging.error(f"  ❌ Cannot read: {tif_path.name}")
                    continue

                logging.debug(f"  TIF loaded: shape={quadruplet.shape}, dtype={quadruplet.dtype}")

                band_results = {}
                detected_count = 0

                # Detect ID0 in each band
                for band_idx in range(quadruplet.shape[2]):
                    band = quadruplet[:, :, band_idx]

                    logging.debug(f"  Band {band_idx}: min={band.min()}, max={band.max()}, "
                                f"mean={band.mean():.1f}")

                    # Normalize to uint8 for ArUco detection
                    if band.dtype == np.uint16:
                        band_uint8 = (band.astype(np.float32) / 256).astype(np.uint8)
                    elif band.dtype == np.float32 or band.dtype == np.float64:
                        band_uint8 = (np.clip(band, 0, 1) * 255).astype(np.uint8)
                    else:
                        band_uint8 = band.astype(np.uint8)

                    logging.debug(f"  Band {band_idx} normalized: dtype={band_uint8.dtype}, "
                                f"min={band_uint8.min()}, max={band_uint8.max()}")

                    corners, ids, rejected = detector.detectMarkers(band_uint8)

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
                            detected_count += 1
                            logging.info(f"  ✓ Band {band_idx}: ArUco ID0 detected at {center}")
                        else:
                            band_results[f"band_{band_idx}"] = {"detected": False}
                            logging.debug(f"  Band {band_idx}: Detected {len(ids)} markers but no ID0")
                    else:
                        band_results[f"band_{band_idx}"] = {"detected": False}
                        logging.debug(f"  Band {band_idx}: No markers detected")

                results[tif_path.name] = band_results
                logging.info(f"  Result: {detected_count}/4 bands detected ArUco ID0")

            except Exception as e:
                logging.error(f"  ❌ Error processing {tif_path.name}: {e}", exc_info=True)
                continue

        logging.info(f"✓ ArUco detection complete: {len(results)} quadruplets analyzed")
        return results

    except Exception as e:
        logging.error(f"❌ Error detecting ArUco: {e}", exc_info=True)
        return {}


def find_bib_square_centers(band: np.ndarray, bib_roi: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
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


def extract_bib_pixel_values(quadruplet: np.ndarray, bib_roi: Tuple[int, int, int, int],
                            aruco_center: Tuple[float, float]) -> Optional[Dict]:
    """
    Extract pixel values from bib calibration pattern.

    For each of 4 bands, locate 4x4 bib pattern and extract mean pixel values
    from black and white squares.

    Parameters:
      quadruplet: 4-band image (H x W x 4)
      bib_roi: (x, y, w, h) region of interest
      aruco_center: (cx, cy) center of ArUco ID0 for reference

    Returns:
      Dict with per-band extraction results, or None if error
    """
    try:
        results = {}

        for band_idx in range(4):
            band = quadruplet[:, :, band_idx]

            # Find bib square centers in this band
            centers = find_bib_square_centers(band, bib_roi)
            if centers is None:
                logging.warning(f"Band {band_idx}: Could not locate bib squares")
                results[f"band_{band_idx}"] = {"success": False}
                continue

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

            # Compute black/white statistics
            square_values.sort()
            black_squares = square_values[:8]  # Darker 8
            white_squares = square_values[8:]  # Lighter 8

            results[f"band_{band_idx}"] = {
                "success": True,
                "centers": centers.tolist(),
                "black_mean": float(np.mean(black_squares)),
                "white_mean": float(np.mean(white_squares)),
                "black_std": float(np.std(black_squares)),
                "white_std": float(np.std(white_squares)),
            }

            logging.info(f"Band {band_idx}: black={np.mean(black_squares):.1f}, "
                        f"white={np.mean(white_squares):.1f}")

        return results

    except Exception as e:
        logging.error(f"Error extracting bib values: {e}")
        return None


def locate_bib_in_quadruplets(mission_path: Path, aruco_detections: Dict) -> Dict[str, Dict]:
    """
    Locate and extract bib calibration pattern from quadruplets.

    For each detected ArUco ID0, estimate bib ROI and extract pixel values
    from black/white squares.

    Parameters:
      mission_path: Path to mission
      aruco_detections: Results from detect_aruco_id0_in_quadruplets()

    Returns:
      Dict mapping TIF filename → extraction results per band
    """
    mission_path = Path(mission_path)

    try:
        from image_io import imread

        aruco_folder = mission_path / "Synchro" / "aruco_quadruplets"
        results = {}

        logging.info(f"Extracting bib values from {len(aruco_detections)} quadruplets")

        for tif_name, detections in aruco_detections.items():
            try:
                # Find a band with successful ArUco detection to estimate bib ROI
                aruco_center = None
                for band_name, band_result in detections.items():
                    if band_result.get("detected"):
                        center = band_result.get("center")
                        if center:
                            aruco_center = tuple(center)
                            break

                if not aruco_center:
                    logging.warning(f"{tif_name}: No ArUco detected, skipping bib extraction")
                    results[tif_name] = {"error": "No ArUco reference"}
                    continue

                # Estimate bib ROI relative to ArUco center
                # Bib is typically 50-100 pixels below ArUco
                bib_x = max(0, int(aruco_center[0] - 100))
                bib_y = max(0, int(aruco_center[1] + 50))
                bib_roi = (bib_x, bib_y, 200, 200)

                # Load quadruplet
                tif_path = aruco_folder / tif_name
                quadruplet = imread(str(tif_path), cv2.IMREAD_UNCHANGED)
                if quadruplet is None:
                    logging.warning(f"Cannot read: {tif_name}")
                    results[tif_name] = {"error": "Cannot read TIF"}
                    continue

                # Extract bib values
                bib_results = extract_bib_pixel_values(quadruplet, bib_roi, aruco_center)
                results[tif_name] = bib_results or {"error": "Extraction failed"}

            except Exception as e:
                logging.warning(f"{tif_name}: {e}")
                results[tif_name] = {"error": str(e)}
                continue

        logging.info(f"Bib extraction complete: {len(results)} quadruplets processed")
        return results

    except Exception as e:
        logging.error(f"Error locating bib: {e}")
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

        # Étape 2: Create quadruplets
        progress("\n📊 Étape 2: Creating TIF quadruplets...")
        created = create_aruco_quadruplets(mission_path)
        if created is None or created == 0:
            progress("❌ No quadruplets created - cannot continue")
            return None

        progress(f"✓ Étape 2 complete: {created} quadruplets created", 25)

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
            "created_quadruplets": created,
            "aruco_detections": aruco_detections,
            "bib_extractions": bib_extractions,
            "radiometric_calibration": calibration
        }

    except Exception as e:
        progress(f"❌ Pipeline error: {e}")
        logging.error(f"Pipeline error details:", exc_info=True)
        return None
