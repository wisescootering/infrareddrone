"""
FIX for load_raw_dng() - Use RawTherapee for NIR files

Replace load_raw_dng() in irdrone_wizard/aruco_calibration.py with this version:
It prioritizes RawTherapee for NIR files (rawpy doesn't work correctly for SJCam)
"""

import subprocess
import tempfile
import shutil
from pathlib import Path
import logging
from typing import Optional
import numpy as np
import cv2

def load_raw_dng_FIXED(path: str) -> Optional[np.ndarray]:
    """
    Load DNG file as linear uint16 using multiple strategies.

    For NIR files: Prioritize RawTherapee (rawpy doesn't read SJCam correctly)
    For VIS files: Try rawpy first, then fallback

    Parameters:
      path: Path to DNG file

    Returns:
      Raw data as uint16 (H x W single-band), or None if error
    """
    path_obj = Path(path)
    is_nir = "NIR" in str(path) or "nir" in str(path)

    logging.debug(f"Loading DNG: {path_obj.name} ({'NIR' if is_nir else 'VIS'})")

    # For NIR files, skip rawpy and go straight to RawTherapee
    # (rawpy compresses SJCam NIR data, using only ~2% of uint16 range)
    if is_nir:
        logging.debug(f"  File is NIR - skipping rawpy, trying RawTherapee first")
    else:
        # Strategy 1: Try rawpy for VIS files
        try:
            import rawpy

            logging.debug(f"  Attempting rawpy...")
            with rawpy.imread(path) as raw:
                data = raw.raw_image_visible.copy().astype(np.uint16)

                if data is not None and data.size > 0 and data.max() > 0:
                    logging.debug(f"  ✓ rawpy OK: shape={data.shape}, min={data.min()}, max={data.max()}, mean={data.mean():.1f}")
                    return data
                else:
                    logging.debug(f"  rawpy returned invalid data")

        except Exception as e:
            logging.debug(f"  rawpy failed: {type(e).__name__}: {e}")

    # Strategy 2: Try RawTherapee CLI (reliable for SJCam)
    try:
        logging.debug(f"  Attempting RawTherapee CLI...")

        rt_path = shutil.which("rawtherapee")
        if not rt_path:
            logging.debug(f"  RawTherapee not found in PATH")
        else:
            logging.debug(f"  Found RawTherapee at: {rt_path}")

            with tempfile.TemporaryDirectory() as tmpdir:
                tmpdir_path = Path(tmpdir)
                profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / ("SJCAM_linear.pp3" if is_nir else "DJI_neutral_linear.pp3")

                logging.debug(f"  Using profile: {profile.name} (exists={profile.exists()})")

                rt_cmd = [rt_path, "-c", str(path_obj), "-o", str(tmpdir_path)]
                if profile.exists():
                    rt_cmd.extend(["-p", str(profile)])

                logging.debug(f"  Running: {' '.join(rt_cmd)}")
                result = subprocess.run(rt_cmd, capture_output=True, timeout=60, text=True)

                logging.debug(f"  Return code: {result.returncode}")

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

    # Strategy 3: Try cv2 fallback
    try:
        logging.debug(f"  Attempting cv2.imread fallback...")
        from image_io import imread

        data = imread(path, cv2.IMREAD_UNCHANGED)
        if data is not None and data.size > 0:
            if data.dtype == np.uint16:
                return data
            else:
                return data.astype(np.uint16)
    except Exception as e:
        logging.debug(f"  cv2 failed: {type(e).__name__}")

    logging.error(f"❌ FAILED to load {path_obj.name}")
    return None
