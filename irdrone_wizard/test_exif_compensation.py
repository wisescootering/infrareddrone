# -*- coding: utf-8 -*-
"""
Test des fonctions EXIF compensation (Phase 3.2)
Valide les calculs de facteurs d'exposition et normalization
"""
import sys
import json
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from irdrone_wizard.spectral_balance import (
    exif_exposure_factor, normalize_by_exif,
    get_exif_for_band, normalize_by_exif_per_band
)
import numpy as np


def test_exif_factor_calculation():
    """Test le calcul du facteur d'exposition"""
    print("\n" + "="*70)
    print("TEST 1 : Calcul facteurs EXIF")
    print("="*70)

    # Test 1a : DJI Mavic Air 2 (exposition constante)
    exif_dji = {
        'ExposureTime': '1/240',  # Format string (du JSON sidecar)
        'ISO': 100,
        'FNumber': 2.8
    }
    factor_dji = exif_exposure_factor(exif_dji)
    expected_dji = (1/240 * 100 / 100) / (2.8 ** 2)

    print("\n[OK] DJI Mavic Air 2:")
    print(f"  ExposureTime: 1/240s, ISO: 100, f: 2.8")
    print(f"  Factor calculé: {factor_dji:.6f}")
    print(f"  Factor attendu: {expected_dji:.6f}")
    assert abs(factor_dji - expected_dji) < 1e-6, "Factor DJI incorrecte"
    print("[OK]")

    # Test 1b : SJCam M20 NIR (exposition variable)
    exif_sjcam_dark = {
        'ExposureTime': '1/2000',  # Image sombre
        'ISO': 100,
        'FNumber': 1.7
    }
    exif_sjcam_bright = {
        'ExposureTime': '1/1000',  # Image claire (moitié temps pose)
        'ISO': 100,
        'FNumber': 1.7
    }

    factor_dark = exif_exposure_factor(exif_sjcam_dark)
    factor_bright = exif_exposure_factor(exif_sjcam_bright)
    ratio_dark_to_bright = factor_dark / factor_bright

    print("\n[OK] SJCam M20 (auto AE):")
    print(f"  Image sombre (1/2000s): factor = {factor_dark:.6f}")
    print(f"  Image claire (1/1000s): factor = {factor_bright:.6f}")
    print(f"  Ratio sombre/claire: {ratio_dark_to_bright:.4f} (devrait être ~0.5)")
    assert abs(ratio_dark_to_bright - 0.5) < 0.01, "Ratio incorrect"
    print("[OK]")

    # Test 1c : Format float au lieu de string
    exif_float = {
        'ExposureTime': 1/240,  # Format float
        'ISO': 100,
        'FNumber': 2.8
    }
    factor_float = exif_exposure_factor(exif_float)
    assert abs(factor_float - factor_dji) < 1e-6, "Format float pas supporté"
    print("\n[OK] Format ExposureTime float: OK")

    print("\n[SUCCESS] TEST 1 PASSED: Facteurs EXIF corrects")
    return True


def test_normalize_by_exif():
    """Test la normalisation des bandes par EXIF"""
    print("\n" + "="*70)
    print("TEST 2 : Normalisation bandes par EXIF")
    print("="*70)

    # Créer bandes de test
    h, w = 100, 100
    bands_original = np.random.rand(h, w, 4).astype(np.float32)
    bands_original[:, :, 3] *= 0.5  # NIR souvent plus sombre

    print(f"\nBandes originales: shape={bands_original.shape}")
    print(f"  Moyenne VIS (R+G+B): {np.mean(bands_original[..., :3]):.4f}")
    print(f"  Moyenne NIR: {np.mean(bands_original[..., 3]):.4f}")

    # Test 2a : Normalisation sans référence (ratio = 1.0, pas de change)
    exif = {'ExposureTime': '1/240', 'ISO': 100, 'FNumber': 2.8}
    bands_norm = normalize_by_exif(bands_original, exif, reference_factor=None)

    assert np.allclose(bands_norm, bands_original), "Pas de ref : devrait être identique"
    print("[OK] Sans reference_factor: identique à l'original")

    # Test 2b : Normalisation avec référence (ratio != 1.0)
    reference_factor = exif_exposure_factor(exif)  # 1.0 pour DJI
    exif_dark = {'ExposureTime': '1/480', 'ISO': 100, 'FNumber': 2.8}  # 2× plus foncé

    bands_dark = bands_original * 0.5  # Simuler image 2× plus foncée
    bands_norm = normalize_by_exif(bands_dark, exif_dark, reference_factor=reference_factor)

    # Après normalisation, devrait être close de l'original (2× plus clair compensé)
    expected = bands_dark * 2.0  # Ratio = 1.0 / 0.5
    assert np.allclose(bands_norm, expected), "Normalisation incorrecte"
    print("[OK] Avec reference_factor: normalization correcte")
    print(f"  Moyenne avant: {np.mean(bands_dark):.4f}")
    print(f"  Moyenne après: {np.mean(bands_norm):.4f} (expected ~{np.mean(expected):.4f})")

    # Test 2c : Clipping à [0, 1]
    bands_extreme = np.ones((h, w, 4), dtype=np.float32) * 0.1
    exif_bright = {'ExposureTime': '1/100', 'ISO': 100, 'FNumber': 2.8}  # Très clair

    bands_norm = normalize_by_exif(bands_extreme, exif_bright, reference_factor=reference_factor)
    assert np.all(bands_norm >= 0) and np.all(bands_norm <= 1), "Clipping échoué"
    print("[OK] Clipping [0,1]: OK")

    print("\n[SUCCESS] TEST 2 PASSED: Normalisation correcte")
    return True


def test_exif_compensation_workflow():
    """Test le workflow complet : lire EXIF et normaliser mission"""
    print("\n" + "="*70)
    print("TEST 3 : Workflow complet EXIF compensation")
    print("="*70)

    # Simuler données EXIF d'une mission (Blassac 2022)
    mission_exif_data = {
        0: {'ExposureTime': '1/240', 'ISO': 100, 'FNumber': 2.8, 'camera': 'DJI'},
        1: {'ExposureTime': '1/240', 'ISO': 100, 'FNumber': 2.8, 'camera': 'DJI'},
        2: {'ExposureTime': '1/1500', 'ISO': 100, 'FNumber': 1.7, 'camera': 'SJCam'},
        3: {'ExposureTime': '1/1200', 'ISO': 100, 'FNumber': 1.7, 'camera': 'SJCam'},
        4: {'ExposureTime': '1/2000', 'ISO': 100, 'FNumber': 1.7, 'camera': 'SJCam'},
    }

    # Calculer factors
    factors = {}
    for img_id, exif in mission_exif_data.items():
        factors[img_id] = exif_exposure_factor(exif)

    print("\nFacteurs d'exposition par image:")
    for img_id in sorted(factors.keys()):
        camera = mission_exif_data[img_id]['camera']
        factor = factors[img_id]
        print(f"  Image {img_id:02d} ({camera}): factor = {factor:.6f}")

    # Trouver référence (moyenne DJI)
    dji_factors = [factors[i] for i in [0, 1]]  # Images DJI
    sjcam_factors = [factors[i] for i in [2, 3, 4]]  # Images SJCam

    reference_factor = np.mean(dji_factors)

    print(f"\nRéférence: moyenne DJI = {reference_factor:.6f}")
    print(f"Ratios de compensation (ref / factor):")

    for img_id in sorted(factors.keys()):
        ratio = reference_factor / factors[img_id]
        camera = mission_exif_data[img_id]['camera']
        print(f"  Image {img_id:02d} ({camera}): ratio = {ratio:.4f} ({ratio*100-100:+.1f}%)")

    # Vérifier que SJCam varie (ratios différents = expositions différentes)
    sjcam_ratios = [reference_factor / factors[i] for i in [2, 3, 4]]
    assert max(sjcam_ratios) - min(sjcam_ratios) > 0.5, "SJCam devrait varier"
    print(f"\n[OK] SJCam compensation range: {min(sjcam_ratios):.4f} to {max(sjcam_ratios):.4f}")
    print(f"[OK] Variation: {(max(sjcam_ratios)/min(sjcam_ratios)-1)*100:.1f}%")

    print("\n[SUCCESS] TEST 3 PASSED: Workflow complet OK")
    return True


def test_exif_per_band():
    """Test la nouvelle logique per-band EXIF compensation (bug fix)"""
    print("\n" + "="*70)
    print("TEST 4 : Per-band EXIF compensation (bug fix)")
    print("="*70)

    # Créer une mission temporaire avec structure AerialPhotography/VIS et /NIR
    with tempfile.TemporaryDirectory() as tmpdir:
        mission = Path(tmpdir)
        aerial = mission / "AerialPhotography"
        vis_dir = aerial / "VIS"
        nir_dir = aerial / "NIR"
        vis_dir.mkdir(parents=True, exist_ok=True)
        nir_dir.mkdir(parents=True, exist_ok=True)

        # Créer des fichiers EXIF de test
        # DJI RGB : exposition constante
        exif_vis = {
            'ExposureTime': '1/240',
            'ISO': 100,
            'FNumber': 2.8
        }
        with open(vis_dir / "VIS_0152.exif", 'w') as f:
            json.dump(exif_vis, f)

        # SJCam NIR : exposition différente
        exif_nir = {
            'ExposureTime': '1/1500',  # 6.25× plus rapide → plus sombre
            'ISO': 100,
            'FNumber': 1.7
        }
        with open(nir_dir / "NIR_0152.exif", 'w') as f:
            json.dump(exif_nir, f)

        print("\nStructure de test créée:")
        print(f"  Mission: {mission}")
        print(f"  VIS EXIF: ExposureTime=1/240, ISO=100, FNumber=2.8")
        print(f"  NIR EXIF: ExposureTime=1/1500, ISO=100, FNumber=1.7")

        # Test 1 : get_exif_for_band
        print("\n[Test] get_exif_for_band():")
        for band_idx in range(4):
            exif = get_exif_for_band(mission, 152, band_idx)
            if band_idx < 3:
                print(f"  Band {band_idx} (R/G/B): {exif is not None} (from VIS)")
                assert exif is not None, f"Band {band_idx} should read VIS EXIF"
                assert exif.get('ExposureTime') == '1/240'
            else:
                print(f"  Band {band_idx} (NIR): {exif is not None} (from NIR)")
                assert exif is not None, f"Band 3 should read NIR EXIF"
                assert exif.get('ExposureTime') == '1/1500'
        print("[OK] get_exif_for_band() works correctly")

        # Test 2 : normalize_by_exif_per_band
        print("\n[Test] normalize_by_exif_per_band():")
        h, w = 100, 100
        bands = np.ones((h, w, 4), dtype=np.uint16) * 10000  # Uniform test data

        normalized, summary = normalize_by_exif_per_band(mission, 152, bands)

        print(f"  Normalization applied: {summary['enabled']}")
        print(f"  Reference factor: {summary['reference_factor']:.6f}")
        print(f"  Reference band: {summary['reference_band']}")

        # Les bandes 0,1,2 (VIS) ne devraient pas changer (même EXIF que référence)
        ratio_rgb = np.mean(normalized[..., 0]) / np.mean(bands[..., 0])
        print(f"  Ratio RGB (should be ~1.0): {ratio_rgb:.4f}")
        assert abs(ratio_rgb - 1.0) < 0.01, "RGB should not change"

        # La bande 3 (NIR) devrait être normalisée (exposition différente)
        ratio_nir = np.mean(normalized[..., 3]) / np.mean(bands[..., 3])
        print(f"  Ratio NIR: {ratio_nir:.4f}")

        # NIR a 1/1500 vs 1/240 (6.25× plus rapide) et f1.7 vs f2.8
        # Facteur attendu: (1/1500 × 100 / 100) / 1.7² vs (1/240 × 100 / 100) / 2.8²
        factor_rgb = exif_exposure_factor(exif_vis)
        factor_nir = exif_exposure_factor(exif_nir)
        expected_ratio_nir = factor_rgb / factor_nir
        print(f"  Expected ratio NIR: {expected_ratio_nir:.4f}")
        assert abs(ratio_nir - expected_ratio_nir) < 0.01, f"NIR ratio mismatch"

        print("[OK] normalize_by_exif_per_band() applies correct per-band normalization")

    print("\n[SUCCESS] TEST 4 PASSED: Per-band EXIF compensation works correctly")
    return True


def main():
    print("\n" + "="*70)
    print("TESTS EXIF COMPENSATION (Phase 3.2)")
    print("="*70)

    all_passed = True

    try:
        all_passed &= test_exif_factor_calculation()
    except AssertionError as e:
        print(f"\n[FAILED] TEST 1 FAILED: {e}")
        all_passed = False

    try:
        all_passed &= test_normalize_by_exif()
    except AssertionError as e:
        print(f"\n[FAILED] TEST 2 FAILED: {e}")
        all_passed = False

    try:
        all_passed &= test_exif_compensation_workflow()
    except AssertionError as e:
        print(f"\n[FAILED] TEST 3 FAILED: {e}")
        all_passed = False

    try:
        all_passed &= test_exif_per_band()
    except AssertionError as e:
        print(f"\n[FAILED] TEST 4 FAILED: {e}")
        all_passed = False

    print("\n" + "="*70)
    if all_passed:
        print("[SUCCESS] TOUS LES TESTS PASSED")
    else:
        print("[FAILED] CERTAINS TESTS FAILED")
    print("="*70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
