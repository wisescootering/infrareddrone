#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script de test intégration : valide l'ensemble du flow radiométrique
Utilise images réelles pour tester process.py → imgMultispectral → spectral_balance
"""
import sys
import os.path as osp
import logging
from pathlib import Path
import json

sys.path.append(str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format='%(levelname)-8s %(message)s')
logger = logging.getLogger(__name__)


def test_integration_flow(mission_path, dng_vis_path, dng_nir_path, output_summary=None):
    """
    Teste le flow complet:
    1. Charger DNG (VIS + NIR)
    2. Vérifier _lineardata
    3. Sauvegarder imgMultispectral (linéaire)
    4. Charger avec spectral_balance.py
    5. Générer diagnostic
    """
    mission_path = Path(mission_path)
    dng_vis_path = Path(dng_vis_path)
    dng_nir_path = Path(dng_nir_path)

    if not mission_path.exists():
        mission_path.mkdir(parents=True, exist_ok=True)

    if output_summary is None:
        output_summary = mission_path / "FlightAnalytics" / "integration_test.json"

    summary = {
        "test": "integration_flow",
        "mission": str(mission_path),
        "results": {},
        "errors": []
    }

    try:
        # --- ÉTAPE 1 : Charger images VIS et NIR ---
        logger.info("=" * 70)
        logger.info("ÉTAPE 1 : Chargement DNG (VIS + NIR)")
        logger.info("=" * 70)

        from irdrone.process import Image

        logger.info(f"Chargement VIS : {dng_vis_path.name}")
        img_vis = Image(str(dng_vis_path), shading_correction=False)
        data_vis = img_vis.data
        linear_vis = img_vis.lineardata

        logger.info(f"  _data shape: {data_vis.shape}, dtype: {data_vis.dtype}")
        logger.info(f"  _lineardata shape: {linear_vis.shape}, dtype: {linear_vis.dtype}")
        logger.info(f"  _lineardata: min={linear_vis.min():.4f}, max={linear_vis.max():.4f}, mean={linear_vis.mean():.4f}")

        summary["results"]["vis_loaded"] = {
            "shape": list(data_vis.shape),
            "lineardata_min": float(linear_vis.min()),
            "lineardata_max": float(linear_vis.max()),
            "lineardata_mean": float(linear_vis.mean())
        }

        logger.info(f"\nChargement NIR : {dng_nir_path.name}")
        img_nir = Image(str(dng_nir_path), shading_correction=False)
        data_nir = img_nir.data
        linear_nir = img_nir.lineardata

        logger.info(f"  _data shape: {data_nir.shape}, dtype: {data_nir.dtype}")
        logger.info(f"  _lineardata shape: {linear_nir.shape}, dtype: {linear_nir.dtype}")
        logger.info(f"  _lineardata: min={linear_nir.min():.4f}, max={linear_nir.max():.4f}, mean={linear_nir.mean():.4f}")

        summary["results"]["nir_loaded"] = {
            "shape": list(data_nir.shape),
            "lineardata_min": float(linear_nir.min()),
            "lineardata_max": float(linear_nir.max()),
            "lineardata_mean": float(linear_nir.mean())
        }

        # --- ÉTAPE 2 : Vérifier linéarité ---
        logger.info("\n" + "=" * 70)
        logger.info("ÉTAPE 2 : Validation linéarité (vérification _lineardata)")
        logger.info("=" * 70)

        import numpy as np

        # Vérification simple : données linéaires ont distribution homogène
        # Données gamma-encodées sont plus concentrées vers les basses valeurs
        p50_vis = np.percentile(linear_vis, 50)
        p95_vis = np.percentile(linear_vis, 95)
        distribution_ratio_vis = p95_vis / np.max(linear_vis)

        logger.info(f"VIS - p50: {p50_vis:.4f}, p95: {p95_vis:.4f}")
        logger.info(f"VIS - Ratio p95/max: {distribution_ratio_vis:.4f}")
        logger.info(f"  → {'✓ Distribution linéaire' if distribution_ratio_vis > 0.8 else '⚠ Distribution gamma-like'}")

        summary["results"]["linearity_check_vis"] = {
            "p50": float(p50_vis),
            "p95": float(p95_vis),
            "distribution_ratio": float(distribution_ratio_vis),
            "is_linear": bool(distribution_ratio_vis > 0.8)
        }

        # --- ÉTAPE 3 : Sauvegarder imgMultispectral ---
        logger.info("\n" + "=" * 70)
        logger.info("ÉTAPE 3 : Sauvegarde imgMultispectral (linéaire)")
        logger.info("=" * 70)

        # Créer image 4-bandes
        img_4band = np.stack([linear_vis[..., 0], linear_vis[..., 1], linear_vis[..., 2], linear_nir[..., 0]], axis=-1)
        logger.info(f"Image 4-bandes: {img_4band.shape}, {img_4band.dtype}")

        multispectral_folder = mission_path / "ImgIRdrone" / "imgMultispectral"
        multispectral_folder.mkdir(parents=True, exist_ok=True)

        # Sauvegarder chaque bande
        from irdrone.process import to_16bit
        import cv2
        import image_io

        TIFF_UNCOMPRESSED = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
        for i, band_name in enumerate(['red', 'green', 'blue', 'nir']):
            band_path = multispectral_folder / f"IRD_0001_{i+1}.tif"
            band_uint16 = to_16bit(img_4band[..., i])
            image_io.imwrite(str(band_path), band_uint16, TIFF_UNCOMPRESSED)
            logger.info(f"  ✓ Sauvegardé {band_name}: {band_path.name}")

        summary["results"]["imgMultispectral"] = {
            "folder": str(multispectral_folder),
            "bands_written": 4
        }

        # --- ÉTAPE 4 : Charger avec spectral_balance.py ---
        logger.info("\n" + "=" * 70)
        logger.info("ÉTAPE 4 : Chargement spectral_balance.py")
        logger.info("=" * 70)

        from irdrone_wizard import spectral_balance

        quartet_numbers = spectral_balance.quartet_numbers(mission_path)
        logger.info(f"Quartets trouvés: {quartet_numbers}")

        if quartet_numbers:
            settings = spectral_balance.load_settings(mission_path)
            logger.info(f"Settings mission balance chargés: {not settings.is_identity()}")
            summary["results"]["spectral_balance"] = {
                "quartets_found": len(quartet_numbers),
                "mission_has_balance": not settings.is_identity()
            }

        # --- ÉTAPE 5 : Diagnostic radiométrique ---
        logger.info("\n" + "=" * 70)
        logger.info("ÉTAPE 5 : Générer diagnostic radiométrique")
        logger.info("=" * 70)

        from irdrone.radiometry_diagnostic import create_radiometry_diagnostic
        diagnostic = create_radiometry_diagnostic(mission_path, output_summary)
        summary["results"]["diagnostic"] = diagnostic

    except Exception as e:
        logger.exception(f"Erreur lors du test: {e}")
        summary["errors"].append(str(e))

    # Sauvegarder résumé
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(output_summary, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("\n" + "=" * 70)
    logger.info(f"Résumé test sauvegardé: {output_summary}")
    logger.info("=" * 70)

    return summary


if __name__ == "__main__":
    if len(sys.argv) >= 4:
        mission_path = sys.argv[1]
        dng_vis_path = sys.argv[2]
        dng_nir_path = sys.argv[3]

        logger.info("🧪 Test d'intégration flux radiométrique")
        logger.info(f"   Mission: {mission_path}")
        logger.info(f"   VIS: {dng_vis_path}")
        logger.info(f"   NIR: {dng_nir_path}\n")

        summary = test_integration_flow(mission_path, dng_vis_path, dng_nir_path)
        logger.info("\n✅ Test complété")

    else:
        print("Usage: python integration_test.py <mission_path> <dng_vis> <dng_nir>")
        print("\nExemple:")
        print("  python integration_test.py ./test_mission /data/IMG_0001.DNG /data/NIR_0001.DNG")
        print("\nCe script teste:")
        print("  1. Chargement DNG (VIS + NIR)")
        print("  2. Vérification _lineardata")
        print("  3. Sauvegarde imgMultispectral (linéaire)")
        print("  4. Chargement spectral_balance.py")
        print("  5. Diagnostic radiométrique")
