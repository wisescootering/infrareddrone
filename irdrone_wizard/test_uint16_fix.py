# -*- coding: utf-8 -*-
"""
Test uint16 handling in normalize_by_exif (Phase 3.2 bug fix)
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from irdrone_wizard.spectral_balance import exif_exposure_factor, normalize_by_exif
import numpy as np


def test_normalize_by_exif_uint16():
    """Test que normalize_by_exif() gère correctement uint16"""
    print("\nTEST: normalize_by_exif avec uint16")
    print("="*70)

    # Créer bandes uint16 simulées (comme read_bands() retourne)
    h, w = 100, 100
    bands_uint16 = np.random.randint(1000, 30000, (h, w, 4), dtype=np.uint16)
    print(f"Input: uint16 shape={bands_uint16.shape}, dtype={bands_uint16.dtype}")
    print(f"  Values: min={bands_uint16.min()}, max={bands_uint16.max()}")

    # EXIF données
    exif = {'ExposureTime': '1/240', 'ISO': 100, 'FNumber': 2.8}
    reference_factor = exif_exposure_factor(exif)

    # EXIF expose 2x more
    exif_dark = {'ExposureTime': '1/480', 'ISO': 100, 'FNumber': 2.8}
    factor_dark = exif_exposure_factor(exif_dark)

    print(f"\nREF factor: {reference_factor:.6f}")
    print(f"DARK factor: {factor_dark:.6f}")
    print(f"Ratio dark/ref: {reference_factor/factor_dark:.4f} (should be 2.0)")

    # Normalize with reference
    try:
        normalized = normalize_by_exif(bands_uint16, exif_dark, reference_factor)
        print(f"\nOutput: dtype={normalized.dtype}")
        print(f"  Values: min={normalized.min()}, max={normalized.max()}")
        print(f"  Ratio brighten: {np.mean(normalized) / np.mean(bands_uint16):.4f}")

        # Vérifier résultats
        assert normalized.dtype == np.uint16, "Output should be uint16"
        assert np.all(normalized >= 0) and np.all(normalized <= 65535), "Should be in uint16 range"

        # Vérifier multiplication approximative (2x)
        ratio_actual = np.mean(normalized) / np.mean(bands_uint16)
        assert abs(ratio_actual - 2.0) < 0.1, f"Should be ~2x brighter, got {ratio_actual:.2f}x"

        print("\n[SUCCESS] uint16 handling correct!")
        return True

    except Exception as e:
        print(f"\n[FAILED] {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_normalize_by_exif_uint16()
    sys.exit(0 if success else 1)
