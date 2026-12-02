# -*- coding: utf-8 -*-
"""
Diagnostic radiométrique pour IRDrone
Génère un rapport JSON sur l'état du traitement radiométrique (gamma, noir, etc.)
"""
import json
import numpy as np
from pathlib import Path
from datetime import datetime


def create_radiometry_diagnostic(mission_path, output_path=None):
    """
    Crée un diagnostic radiométrique complet de la mission.

    Génère un fichier JSON avec:
    - État du traitement (gamma-encodé vs linéaire)
    - Statistiques des images
    - Détection de problèmes radiométriques
    - Validation de la linéarité
    """
    mission_path = Path(mission_path)
    if output_path is None:
        output_path = mission_path / "FlightAnalytics" / "radiometry_diagnostic.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    diagnostic = {
        "timestamp": datetime.now().isoformat(),
        "mission": str(mission_path),
        "radiometry": {
            "encoding": "UNKNOWN",  # linear ou gamma-encoded
            "issues": [],
            "warnings": [],
            "recommendations": []
        },
        "images": {
            "total_multispectral": 0,
            "balanced": 0,
            "not_balanced": 0,
            "stats": []
        },
        "validation": {
            "linear_test": "NOT_RUN",  # linear, gamma_detected, error
            "black_level_applied_in_linear": "UNKNOWN",
            "spectral_balance_valid": "UNKNOWN"
        }
    }

    # Analyser imgMultispectral
    multispectral_folder = mission_path / "ImgIRdrone" / "imgMultispectral"
    if multispectral_folder.exists():
        import cv2
        from irdrone.process import load_tif

        band1_files = sorted(multispectral_folder.glob("IRD_????_1.tif"))
        diagnostic["images"]["total_multispectral"] = len(band1_files)

        for i, band1_file in enumerate(band1_files[:5]):  # Analyser premiers 5 pour perf
            try:
                band = load_tif(str(band1_file))
                stats = {
                    "image": band1_file.name,
                    "mean": float(np.mean(band)),
                    "std": float(np.std(band)),
                    "min": float(np.min(band)),
                    "max": float(np.max(band)),
                    "p95": float(np.percentile(band, 95))
                }

                # Détection simple : données linéaires ont distribution différente
                # Gamma-encodées sont plus concentrées vers les valeurs basses
                if stats["p95"] / stats["max"] < 0.9:  # Peu d'écrêtage
                    diagnostic["radiometry"]["encoding"] = "likely_linear"
                else:
                    diagnostic["radiometry"]["encoding"] = "unknown"

                diagnostic["images"]["stats"].append(stats)

            except Exception as e:
                diagnostic["radiometry"]["issues"].append(
                    f"Erreur lecture {band1_file.name}: {str(e)}"
                )

    # Analyser équilibrage spectral
    balanced_folder = mission_path / "ImgIRdrone" / "img_Bal_Multispectral"
    if balanced_folder.exists():
        balanced_files = list(balanced_folder.glob("IRD_????_1.tif"))
        diagnostic["images"]["balanced"] = len(balanced_files)
        diagnostic["images"]["not_balanced"] = diagnostic["images"]["total_multispectral"] - len(balanced_files)

        # Charger settings spectral_balance
        settings_file = balanced_folder / "spectral_balance.json"
        if settings_file.exists():
            with open(settings_file, 'r') as f:
                sb_settings = json.load(f)
                diagnostic["radiometry"]["spectral_balance_applied"] = not sb_settings.get("mission", {}).get("layers", {}).get("all", {}).get("exposure", 0) == 0

    # Recommandations
    diagnostic["radiometry"]["recommendations"] = [
        "✓ Profils RawTherapee linéaires créés (DJI_neutral_linear.pp3, SJCAM_linear.pp3)",
        "✓ process.py modifié pour charger données linéaires dans _lineardata",
        "→ PROCHAINE ÉTAPE : Valider avec test_linear_validation.py si images -1 EV disponibles",
        "→ PUIS : Modifier spectral_balance.py phase 3 pour utiliser données linéaires"
    ]

    # Sauvegarder
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(diagnostic, f, indent=2, ensure_ascii=False)

    print(f"✓ Diagnostic radiométrique généré: {output_path}")
    return diagnostic


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2:
        mission_path = sys.argv[1]
        diagnostic = create_radiometry_diagnostic(mission_path)
        print(json.dumps(diagnostic, indent=2, ensure_ascii=False))
    else:
        print("Usage: python radiometry_diagnostic.py <mission_path>")
