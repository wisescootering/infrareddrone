#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnostic script for rawpy DNG reading."""

import logging
from pathlib import Path
import sys

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# Add irdrone_wizard to path
sys.path.insert(0, str(Path(__file__).parent / "irdrone_wizard"))

from aruco_calibration import diagnose_dng_reading

mission_path = Path(r"C:\Air-Mission\FLY-20250919-1418-Labout_Radiometric_02")

logging.info("=" * 60)
logging.info("Phase 3.3 DNG Reading Diagnostic")
logging.info(f"Mission: {mission_path.name}")
logging.info("=" * 60)

results = diagnose_dng_reading(mission_path)

logging.info("\nDiagnostic Results:")
import json
print(json.dumps(results, indent=2))
