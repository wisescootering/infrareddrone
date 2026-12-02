# -*- coding: utf-8 -*-
"""
Test de validation linéarité : -1 IL doit donner exactement 2.0×
Utilisé pour vérifier que les données _lineardata sont vraiment linéaires
"""
import numpy as np
import sys
import os.path as osp
from pathlib import Path

sys.path.append(osp.join(osp.dirname(__file__), ".."))

from irdrone.process import Image


def test_exposure_linearity(dng_path_exposure0, dng_path_exposure_minus1, test_roi=(100, 100, 500, 500)):
    """
    Teste la linéarité en comparant deux expositions du même sujet.

    Paramètres:
    - dng_path_exposure0 : chemin vers image à exposure 0
    - dng_path_exposure_minus1 : chemin vers image à exposure -1 IL (moitié du temps de pose)
    - test_roi : région d'intérêt (y1, x1, y2, x2) pour le test

    Résultat attendu:
    - Ratio = 2.0 exactement → données linéaires
    - Ratio < 2.0 (ex: 1.4) → données gamma-encodées (gamma artifact)
    """
    print("\n" + "="*70)
    print("TEST LINÉARITÉ EXPOSITION -1 IL")
    print("="*70)

    # Charger les deux versions
    img0 = Image(dng_path_exposure0, shading_correction=False)
    img_minus1 = Image(dng_path_exposure_minus1, shading_correction=False)

    # Accès aux données linéaires
    linear0 = img0.lineardata
    linear_minus1 = img_minus1.lineardata

    print(f"\n✓ Image exposure 0: {linear0.shape} {linear0.dtype}")
    print(f"✓ Image exposure -1: {linear_minus1.shape} {linear_minus1.dtype}")

    # Extraire région d'intérêt
    y1, x1, y2, x2 = test_roi
    roi0 = linear0[y1:y2, x1:x2, :]
    roi_minus1 = linear_minus1[y1:y2, x1:x2, :]

    # Calculer moyennes (en évitant zéros)
    mask0 = roi0 > 0.01
    mask_minus1 = roi_minus1 > 0.01

    mean0 = np.mean(roi0[mask0])
    mean_minus1 = np.mean(roi_minus1[mask_minus1])

    # Calculer ratio : exposure0 / exposure-1 (devrait être 2.0)
    ratio = mean0 / mean_minus1

    print(f"\n📊 RÉSULTATS:")
    print(f"   Moyenne ROI exposure 0:   {mean0:.4f}")
    print(f"   Moyenne ROI exposure -1:  {mean_minus1:.4f}")
    print(f"   Ratio (devrait être 2.0): {ratio:.4f}")

    # Estimation du gamma appliqué
    # Si y = x^(1/gamma), alors ratio_observed = 2^(1/gamma)
    # gamma = log(2) / log(ratio)
    if ratio > 1.0:
        gamma_estimated = np.log(2.0) / np.log(ratio)
        print(f"\n🔍 Gamma estimé (si gamma appliqué): {gamma_estimated:.2f}")

    # Diagnostic
    print(f"\n{'='*70}")
    print("DIAGNOSTIC:")
    print(f"{'='*70}")

    tolerance = 0.05  # 5% de tolérance
    if abs(ratio - 2.0) < tolerance:
        print(f"✅ SUCCÈS : Ratio {ratio:.4f} ≈ 2.0 (linéaire)")
        print(f"   Les données sont linéaires ! Pas d'artifact gamma.")
        return True
    elif ratio < 2.0:
        print(f"❌ PROBLÈME : Ratio {ratio:.4f} < 2.0 (gamma-encodé)")
        print(f"   Gamma artifact détecté ! Gamma ≈ {gamma_estimated:.2f}")
        print(f"   → Les données ne sont PAS linéaires")
        return False
    else:
        print(f"⚠️  ANOMALIE : Ratio {ratio:.4f} > 2.0 (unexpected)")
        return False


if __name__ == "__main__":
    # TODO: Remplacer par chemins vers images de test réelles
    # En attendant, montrer comment utiliser le test

    print("Test de linéarité exposition")
    print("\nUsage:")
    print("  python test_linear_validation.py <dng_0EV> <dng_minus1EV> [roi]")
    print("\nExemple:")
    print("  python test_linear_validation.py flight/IMG_0001.DNG flight/IMG_0002.DNG 100 100 500 500")

    if len(sys.argv) >= 3:
        dng_0 = sys.argv[1]
        dng_m1 = sys.argv[2]
        roi = None
        if len(sys.argv) >= 7:
            roi = tuple(int(sys.argv[i]) for i in range(3, 7))

        success = test_exposure_linearity(dng_0, dng_m1, test_roi=roi or (100, 100, 500, 500))
        sys.exit(0 if success else 1)
    else:
        print("\n⚠️  Pas d'images de test fournies.")
        print("    Prêt à tester une fois que vous avez des images -1EV et 0EV du même sujet.")
