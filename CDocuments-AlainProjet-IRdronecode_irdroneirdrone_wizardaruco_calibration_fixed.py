# Quick fix: Use Aruco_Detection.pp3 JPEG for detection
# Same geometry as TIF for coordinate mapping

import subprocess
from pathlib import Path
import numpy as np
import cv2
import logging
from config import require_tool, rawtherapee_environment
import image_io

def detect_aruco_from_jpeg_aruco_detection(dng_path: str):
    """
    Load DNG with Aruco_Detection.pp3, detect markers, return coordinates.
    JPEG and TIF will have same geometry (same undistort).
    """
    dng_path = Path(dng_path)
    jpeg_path = dng_path.parent / (dng_path.stem + "_aruco.jpg")
    
    # Generate JPEG if needed
    if not jpeg_path.exists():
        profile = Path(__file__).parent.parent / "thirdparty" / "rawtherapee" / "Aruco_Detection.pp3"
        cmd = [
            require_tool("RAWTHERAPEEPATH"),
            "-t", "-o", str(jpeg_path), "-j95",
            "-p", str(profile),
            "-c", str(dng_path)
        ]
        logging.debug(f"Generating ArUco JPEG: {dng_path.name}")
        subprocess.call(cmd, env=rawtherapee_environment(None))
    
    # Load and detect
    img = image_io.imread(str(jpeg_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(img)
    
    if ids is None:
        return None
    
    # Find ID0
    for corner, mid in zip(corners, ids.flatten()):
        if mid == 0:
            corners_arr = corner.reshape((4, 2))
            center = np.mean(corners_arr, axis=0)
            return {
                "id": 0,
                "center": center,
                "corners": corners_arr
            }
    
    return None

# Test
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_dng = Path(r"C:\Air-Mission\FLY-20250919-1418-Labout_Radiometric_02\AerialPhotography\VIS\VIS_0005.dng")
    result = detect_aruco_from_jpeg_aruco_detection(str(test_dng))
    if result:
        print(f"✓ ID0 at {result['center']}")
    else:
        print("✗ No ID0 found")
