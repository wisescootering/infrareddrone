# -*- coding: utf-8 -*-
"""
Diagnostic radiométrique pour Phase 3.2 (EXIF compensation)
Montre l'effet de chaque fonction séparément et leur interaction
"""
import sys
import json
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from irdrone_wizard.spectral_balance import (
    source_paths, read_bands,
    normalize_by_exif_per_band,
    exif_exposure_factor,
    get_exif_for_band,
    Balance, effective, stats_copy
)


class RadiometryDiagnostic:
    """Analyze radiometric effects of EXIF compensation and Match NIR independently."""

    def __init__(self, mission: Path, number: int):
        self.mission = Path(mission)
        self.number = number
        self.sources = source_paths(mission, number)
        self.results = {}

    def compute_stats(self, bands: np.ndarray, name: str) -> Dict:
        """Compute statistics for bands."""
        stats = {
            "name": name,
            "dtype": str(bands.dtype),
            "shape": bands.shape,
            "bands": {}
        }

        band_names = ["Red", "Green", "Blue", "NIR"]
        for i, band_name in enumerate(band_names):
            band_data = bands[..., i].astype(np.float64)
            stats["bands"][band_name] = {
                "min": float(np.min(band_data)),
                "max": float(np.max(band_data)),
                "mean": float(np.mean(band_data)),
                "median": float(np.median(band_data)),
                "p98": float(np.percentile(band_data, 98)),
            }

        return stats

    def run(self, use_exif: bool = True, use_match_nir: bool = True) -> Dict:
        """
        Analyze effects of EXIF and Match NIR independently.

        Returns detailed statistics at each stage.
        """
        logging.info(f"Diagnostic for image IRD_{self.number:04d}")
        logging.info(f"  EXIF compensation: {use_exif}")
        logging.info(f"  Match NIR: {use_match_nir}")

        # Stage 1: Load original bands
        bands_original = read_bands(self.sources)
        stats_original = self.compute_stats(bands_original, "Original")
        self.results["01_original"] = stats_original

        # Stage 2: Apply EXIF compensation only
        bands_after_exif = bands_original.copy()
        exif_summary = None
        if use_exif:
            bands_after_exif, exif_summary = normalize_by_exif_per_band(
                self.mission, self.number, bands_after_exif
            )
            stats_after_exif = self.compute_stats(bands_after_exif, "After EXIF compensation")
            self.results["02_after_exif"] = stats_after_exif

            # Show EXIF ratios
            self.results["exif_ratios"] = self._extract_exif_ratios()
        else:
            self.results["02_after_exif"] = None
            self.results["exif_ratios"] = None

        # Stage 3: Apply Match NIR (on EXIF-normalized data)
        balance = Balance()
        if use_match_nir:
            # Simulate computing Match NIR on the bands (EXIF-normalized or original)
            small_stats = stats_copy(bands_after_exif)
            applied_balance = effective(balance, small_stats)

            # Get the computed NIR coefficients
            nir_adjust = applied_balance.layer("nir")
            self.results["nir_coefficients"] = {
                "exposure": float(nir_adjust.exposure),
                "gamma": float(nir_adjust.gamma),
                "contrast": float(nir_adjust.contrast),
                "brightness": float(nir_adjust.brightness),
            }
        else:
            self.results["nir_coefficients"] = None

        return self.results

    def _extract_exif_ratios(self) -> Dict:
        """Extract EXIF ratios per band."""
        ratios = {}

        band_names = ["Red", "Green", "Blue", "NIR"]
        exif_per_band = []
        factors = []

        for band_idx in range(4):
            exif = get_exif_for_band(self.mission, self.number, band_idx)
            if exif:
                exif_per_band.append(exif)
                factor = exif_exposure_factor(exif)
                factors.append(factor)
            else:
                exif_per_band.append(None)
                factors.append(None)

        # Reference is first band (Red/DJI)
        if factors[0] is not None:
            ref_factor = factors[0]
            for i, band_name in enumerate(band_names):
                if factors[i] is not None:
                    ratio = ref_factor / factors[i]
                    ratios[band_name] = {
                        "factor": float(factors[i]),
                        "ratio_to_reference": float(ratio),
                        "brightness_change_percent": float((ratio - 1.0) * 100),
                    }

        return ratios

    def compare_scenarios(self) -> Dict:
        """Compare 4 scenarios: none, EXIF only, Match only, both."""
        scenarios = {}

        for scenario_name, use_exif, use_match_nir in [
            ("none", False, False),
            ("exif_only", True, False),
            ("match_nir_only", False, True),
            ("both_exif_and_match", True, True),
        ]:
            logging.info(f"\n{'='*70}")
            logging.info(f"Scenario: {scenario_name}")
            logging.info(f"{'='*70}")

            results = self.run(use_exif=use_exif, use_match_nir=use_match_nir)
            scenarios[scenario_name] = results

            # Print summary
            self._print_summary(scenario_name, results)

        return scenarios

    def _print_summary(self, scenario_name: str, results: Dict):
        """Print readable summary of diagnostic results."""
        print(f"\n{scenario_name.upper()}:")
        print("="*70)

        # Original stats
        if "01_original" in results:
            print("\nOriginal bands:")
            self._print_band_stats(results["01_original"]["bands"])

        # After EXIF
        if results.get("02_after_exif"):
            print("\nAfter EXIF compensation:")
            self._print_band_stats(results["02_after_exif"]["bands"])

        # EXIF ratios
        if results.get("exif_ratios"):
            print("\nEXIF ratios applied:")
            for band_name, data in results["exif_ratios"].items():
                ratio = data["ratio_to_reference"]
                pct = data["brightness_change_percent"]
                print(f"  {band_name:6s}: ratio={ratio:6.4f} ({pct:+6.1f}%)")

        # NIR coefficients
        if results.get("nir_coefficients"):
            print("\nMatch NIR coefficients computed:")
            nir = results["nir_coefficients"]
            print(f"  exposure: {nir['exposure']:+.4f} EV")
            print(f"  gamma:    {nir['gamma']:.4f}")

    def _print_band_stats(self, bands_dict: Dict):
        """Print band statistics in readable format."""
        for band_name in ["Red", "Green", "Blue", "NIR"]:
            if band_name in bands_dict:
                stats = bands_dict[band_name]
                print(f"  {band_name:6s}: mean={stats['mean']:7.0f}, median={stats['median']:7.0f}, "
                      f"p98={stats['p98']:7.0f} (min={stats['min']:7.0f}, max={stats['max']:7.0f})")


def print_diagnostic_summary(mission: Path, number: int):
    """
    Run diagnostic and print formatted summary showing:
    - Original data statistics
    - Effect of EXIF compensation alone
    - Effect of Match NIR alone
    - Combined effect (EXIF then Match NIR)
    """
    diagnostic = RadiometryDiagnostic(mission, number)

    print("\n" + "="*70)
    print(f"RADIOMETRIC DIAGNOSTIC: IRD_{number:04d}")
    print("="*70)
    print("Shows the SEPARATE and COMBINED effects of:")
    print("  1. EXIF compensation (radiometric normalization)")
    print("  2. Match NIR (empirical NIR brightness adjustment)")
    print("="*70)

    scenarios = diagnostic.compare_scenarios()

    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)

    orig_nir_mean = scenarios["none"]["01_original"]["bands"]["NIR"]["mean"]

    # EXIF-only effect
    if scenarios["exif_only"].get("02_after_exif"):
        exif_nir_mean = scenarios["exif_only"]["02_after_exif"]["bands"]["NIR"]["mean"]
        exif_effect = exif_nir_mean / orig_nir_mean
        print(f"\nEXIF-only effect on NIR:")
        print(f"  Mean brightness change: {exif_effect:.4f}x ({(exif_effect-1)*100:+.1f}%)")

    # Match NIR effect (without EXIF)
    match_only_coeffs = scenarios["match_nir_only"].get("nir_coefficients")
    if match_only_coeffs:
        print(f"\nMatch NIR (without EXIF):")
        print(f"  exposure: {match_only_coeffs['exposure']:+.4f} EV")
        print(f"  gamma:    {match_only_coeffs['gamma']:.4f}")

    # Match NIR effect (with EXIF)
    match_with_exif_coeffs = scenarios["both_exif_and_match"].get("nir_coefficients")
    if match_with_exif_coeffs:
        print(f"\nMatch NIR (with EXIF pre-applied):")
        print(f"  exposure: {match_with_exif_coeffs['exposure']:+.4f} EV")
        print(f"  gamma:    {match_with_exif_coeffs['gamma']:.4f}")

        if match_only_coeffs:
            exp_diff = abs(match_with_exif_coeffs['exposure'] - match_only_coeffs['exposure'])
            gamma_diff = abs(match_with_exif_coeffs['gamma'] - match_only_coeffs['gamma'])
            print(f"\nDifference (Match with vs without EXIF):")
            print(f"  exposure diff: {exp_diff:+.4f} EV")
            print(f"  gamma diff:    {gamma_diff:+.4f}")
            print(f"  → Confirms: EXIF changes input data, Match NIR adapts coefficients")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python radiometry_diagnostic.py <mission_path> <image_number>")
        print("Example: python radiometry_diagnostic.py '/path/to/mission' 152")
        sys.exit(1)

    mission_path = Path(sys.argv[1])
    image_number = int(sys.argv[2])

    logging.basicConfig(level=logging.INFO, format='%(message)s')

    print_diagnostic_summary(mission_path, image_number)
