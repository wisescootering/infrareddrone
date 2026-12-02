#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Test DNG loading with detailed debug output."""

import logging
import sys
from pathlib import Path

# ENABLE DETAILED DEBUG LOGGING
logging.basicConfig(
    level=logging.DEBUG,
    format='%(levelname)-8s: %(message)s',
    stream=sys.stdout
)

# Add irdrone_wizard to path
sys.path.insert(0, str(Path(__file__).parent / "irdrone_wizard"))

from aruco_calibration import load_raw_dng, identify_synchro_images

mission_path = Path(r"C:\Air-Mission\FLY-20250919-1418-Labout_Radiometric_02")
aerial_photo = mission_path / "AerialPhotography"

print("\n" + "=" * 70)
print("TESTING DNG LOADING WITH DEBUG OUTPUT")
print("=" * 70 + "\n")

# Get synchro pairs
print("Identifying synchro image pairs...")
synchro_pairs = identify_synchro_images(mission_path)
print(f"Found {len(synchro_pairs)} pairs\n")

if not synchro_pairs:
    print("ERROR: No synchro pairs found!")
    sys.exit(1)

# Test first pair
vis_filename, nir_filename = list(synchro_pairs.items())[0]

print(f"\nTesting FIRST VIS: {vis_filename}")
print("-" * 70)
vis_path = aerial_photo / "VIS" / vis_filename
vis_data = load_raw_dng(str(vis_path))

print(f"\nTesting FIRST NIR: {nir_filename}")
print("-" * 70)
nir_path = aerial_photo / "NIR" / nir_filename
nir_data = load_raw_dng(str(nir_path))

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"VIS loaded: {vis_data is not None and vis_data.size > 0}")
if vis_data is not None and vis_data.size > 0:
    print(f"  Shape: {vis_data.shape}, dtype: {vis_data.dtype}")
    print(f"  Min: {vis_data.min()}, Max: {vis_data.max()}, Mean: {vis_data.mean():.1f}")
    print(f"  Data range usage: {100*vis_data.max()/65535:.1f}% of uint16")

print(f"\nNIR loaded: {nir_data is not None and nir_data.size > 0}")
if nir_data is not None and nir_data.size > 0:
    print(f"  Shape: {nir_data.shape}, dtype: {nir_data.dtype}")
    print(f"  Min: {nir_data.min()}, Max: {nir_data.max()}, Mean: {nir_data.mean():.1f}")
    print(f"  Data range usage: {100*nir_data.max()/65535:.1f}% of uint16")

    if nir_data.max() < 10000:
        print(f"\n  ⚠️  WARNING: NIR data is COMPRESSED/LIMITED!")
        print(f"  Max value {nir_data.max()} is only {100*nir_data.max()/65535:.1f}% of uint16 range")
        print(f"  This is why the image appears BLACK - data is using 0-{nir_data.max()}")
        print(f"  instead of the full 0-65535 range.")
        print(f"\n  SOLUTION: rawpy may not be reading SJCam format correctly.")
        print(f"  Try using RawTherapee instead (it handles non-Adobe DNG).")
else:
    print("  ❌ NIR DATA IS EMPTY OR INVALID - THIS IS THE PROBLEM!")

print("\n" + "=" * 70)

