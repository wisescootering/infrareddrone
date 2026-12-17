# -*- coding: utf-8 -*-
"""
Linear radiometric corrections of the multispectral bands, for the map (Step 6, "Build the map").

The bands of Step 4 (``ImgIRdrone/imgMultispectral/IRD_XXXX_1..4.tif``: red, green, blue, NIR) are never
modified. With the choice "Corrected" in the map window, the images of the selection are written, corrected,
in ``ImgIRdrone/img_Radiometric_Multispectral`` (same names) and the map uses them. Only corrections that keep
the linearity of the values go through here (for now the exposure of the EXIF data; the black level and the
radiometric line will follow). What is done to the visual look (spectral balance: gamma, contrast, curves,
colors) goes to ``img_Bal_Multispectral`` and is the business of ``spectral_balance``.

``radiometric_correction.json`` in the folder says what was done: the steps, the convention of each step
(changing one rewrites every image), the signature of the sources of each image. An image already corrected
with the same recipe from the same sources is not written again.

Convention of the exposure step (version 2): each camera has one reference, the median of the exposure factors
((t * ISO / 100) / N^2, read in the EXIF data, see ``spectral_balance.exif_exposure_factor``) of the images of
the selection; every band is multiplied by the reference of its camera divided by its own factor. The visible
bands follow the exposure of the visible camera, the NIR band the one of the infrared camera. The two references
are kept in the recipe (a new selection gives new references: every image is written again).
"""
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

import spectral_balance as SB
import radiometric_exposure

FOLDER = Path("ImgIRdrone") / "img_Radiometric_Multispectral"
RECIPE_NAME = "radiometric_correction.json"
VERSION = 1
STEPS = ("exposure",)
CONVENTIONS = {"exposure": "median_exif_factor_per_camera_over_the_selection_v2"}


def folder(mission: Path) -> Path:
    return Path(mission) / FOLDER


def recipe_path(mission: Path) -> Path:
    return folder(mission) / RECIPE_NAME


def corrected_paths(mission: Path, number: int) -> List[Path]:
    return [folder(mission) / f"IRD_{number:04d}_{k}.tif" for k in range(1, 5)]


def _recipe_header(steps: Tuple[str, ...], context: dict) -> dict:
    header = {"version": VERSION, "steps": list(steps), "conventions": {s: CONVENTIONS[s] for s in steps}}
    if "exposure" in steps:
        header["exposure_references"] = context["exposure_references"]
    return header


def load_recipe(mission: Path) -> Optional[dict]:
    """The recipe file of the folder, None when there is none or it cannot be read."""
    try:
        with open(recipe_path(mission), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_recipe(mission: Path, recipe: dict) -> None:
    path = recipe_path(mission)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)
    os.replace(tmp, path)


def describe(mission: Path) -> Optional[str]:
    """What the folder holds, in words (None: no corrected images yet)."""
    recipe = load_recipe(mission)
    if not recipe:
        return None
    steps = ", ".join(recipe.get("steps") or []) or "none"
    return f"{len(recipe.get('images') or {})} image(s), corrections: {steps}, written {str(recipe.get('written', ''))[:10]}"


# ---------------------------------------------------------------------------
#  The corrections: each takes the bands (H x W x 4 uint16) and returns them corrected and a record
# ---------------------------------------------------------------------------
def exposure_references(mission: Path, numbers: List[int]) -> Dict[str, Optional[float]]:
    """Reference exposure factor of each camera: the median over the images of the selection (None: no EXIF data)."""
    found: Dict[str, List[float]] = {"VIS": [], "NIR": []}
    for number in numbers:
        for camera, band in (("VIS", 0), ("NIR", 3)):
            exif = SB.get_exif_for_band(mission, number, band)
            if exif:
                found[camera].append(float(SB.exif_exposure_factor(exif)))
    return {camera: (float(np.median(values)) if values else None) for camera, values in found.items()}


def _exposure_old(mission: Path, number: int, bands: np.ndarray, context: dict) -> Tuple[np.ndarray, dict]:
    """Exposure: every band times the reference of its camera over its own factor. A band without usable EXIF
    data is left as it is (the image is then counted as not corrected)."""
    references = context.get("exposure_references") or {}

    radiometric_lines = context.get("radiometric_lines") or {}

    for band, line in radiometric_lines.items():
        print(
            f"[RADIOMETRIC LINE] {band}: "
            f"a={line.get('a')}, b={line.get('b')}"
        )
    out = bands.copy()
    ratios: List[Optional[float]] = []

    NIR_TEST_GAIN = 2.42


    for band in range(4):
        reference = references.get("NIR" if band == 3 else "VIS")
        exif = SB.get_exif_for_band(mission, number, band)
        factor = SB.exif_exposure_factor(exif) if exif else None
        if not reference or not factor or abs(factor) < 1e-6:
            logging.warning(f"Exposure correction impossible for band {band + 1} of image {number}: no EXIF data")
            ratios.append(None)
            continue
        ratio = reference / factor
        # Temporary diagnostic: compare constant gain with radiometric line.              
        if band == 3 and number == 201:
            line = radiometric_lines.get("band_3")

            if line and line.get("success"):
                a = float(line["a"])
                b = float(line["b"])

                print("\n[NIR PIXEL COMPARISON] IRD_0201")
                print(
                    "DN       X         Reflectance   "
                    "K=2.42       Radiometric   Line gain   Diff. %"
                )

                height, width = bands.shape[:2]

                # Sample 25 pixels on a regular 5x5 grid.
                for row in range(5):
                    for col in range(5):
                        y = int((row + 0.5) * height / 5)
                        x = int((col + 0.5) * width / 5)

                        dn = float(bands[y, x, 3])
                        X = dn * ratio * (0.00016298669865552276 / reference)
                        reflectance = a * X + b

                        current = dn * ratio * NIR_TEST_GAIN
                        radiometric = 65535.0 * reflectance

                        line_gain = radiometric / X if X > 0 else 0.0
                        difference = (
                            (line_gain / NIR_TEST_GAIN - 1.0) * 100.0
                        )

                        print(
                            f"{dn:7.0f} {X:9.1f} "
                            f"{reflectance:12.4f} "
                            f"{current:11.1f} "
                            f"{radiometric:13.1f} "
                            f"{line_gain:10.3f} "
                            f"{difference:+8.1f}"
                        )        
        # out[..., band] = np.clip(bands[..., band].astype(np.float32) * np.float32(ratio), 0, 65535).astype(np.uint16)
        gain = NIR_TEST_GAIN if band == 3 else 1.0
        out[..., band] = np.clip(
            bands[..., band].astype(np.float32) * np.float32(ratio * gain),
            0, 65535
        ).astype(np.uint16)

        print(
            f"[EXPOSURE DEBUG] IRD_{number:04d} "
            f"band={band + 1} "
            f"reference={reference:.8f} "
            f"factor={factor:.8f} "
            f"ratio={ratio:.4f}"
            f"ratio*gain={ratio*gain:.4f}"
        )

        # ratios.append(round(float(ratio), 6))
        ratios.append(round(float(ratio * gain), 6))
    return out, {"applied": all(r is not None for r in ratios), "ratios": ratios}



def _exposure(mission: Path, number: int, bands: np.ndarray, context: dict) -> Tuple[np.ndarray, dict]:
    """Apply exposure normalization and radiometric calibration to each band.
    A band without usable EXIF data or a valid radiometric line is left unchanged.
    """
    references = context.get("exposure_references") or {}
    radiometric_lines = context.get("radiometric_lines") or {}

    out = bands.copy()
    ratios: List[Optional[float]] = []

    for band in range(4):
        camera = "NIR" if band == 3 else "VIS"
        reference = references.get(camera)

        exif = SB.get_exif_for_band(mission, number, band)
        factor = SB.exif_exposure_factor(exif) if exif else None

        line = radiometric_lines.get(f"band_{band}")

        if (
            not reference
            or not factor
            or factor <= 0
            or not line
            or not line.get("success")
        ):
            logging.warning(
                f"Radiometric correction impossible for band {band + 1} "
                f"of image {number}: missing exposure data or radiometric line"
            )
            ratios.append(None)
            continue

        ratio = reference / factor
        a = float(line["a"])
        b = float(line["b"])

        # Normalize exposure, then apply the radiometric line.
        X = bands[..., band].astype(np.float32) * np.float32(ratio)
        reflectance = np.float32(a) * X + np.float32(b)

        out[..., band] = np.clip(
            65535.0 * reflectance,
            0, 65535
        ).astype(np.uint16)

        print(
            f"[EXPOSURE DEBUG] IRD_{number:04d} "
            f"band={band + 1} "
            f"reference={reference:.8f} "
            f"factor={factor:.8f} "
            f"ratio={ratio:.4f} "
            f"a={a:.8f} "
            f"b={b:.6f}"
        )

        ratios.append(round(float(ratio), 6))

    return out, {
        "applied": all(r is not None for r in ratios),
        "ratios": ratios
    }





CORRECTIONS: Dict[str, Callable] = {"exposure": _exposure}


def correct_bands(mission: Path, number: int, bands: np.ndarray, steps: Tuple[str, ...] = STEPS,
                  context: Optional[dict] = None) -> Tuple[np.ndarray, Dict[str, dict]]:
    """The linear corrections, in order, on the bands of an image: (corrected bands, record of each step).
    context: what the steps share over the selection (the exposure references)."""
    records: Dict[str, dict] = {}
    for step in steps:
        bands, records[step] = CORRECTIONS[step](mission, number, bands, context or {})
    return bands, records


# ---------------------------------------------------------------------------
#  Writing and following up the images of the folder
# ---------------------------------------------------------------------------
def _signatures(mission: Path, number: int) -> Optional[List[list]]:
    try:
        return [SB._signature(p) for p in SB.source_paths(mission, number)]
    except OSError:
        return None


def is_up_to_date(mission: Path, number: int, recipe: dict) -> bool:
    """The four corrected bands exist, made by this recipe from the sources as they are now."""
    entry = (recipe.get("images") or {}).get(f"IRD_{number:04d}")
    if not entry or not all(p.is_file() for p in corrected_paths(mission, number)):
        return False
    return entry.get("sources") == _signatures(mission, number)


def write_point(mission: Path, number: int, steps: Tuple[str, ...] = STEPS, context: Optional[dict] = None) -> dict:
    """Write the corrected bands of an image (same names as the originals) and return its record.

    Each band is written to a temporary file, the metadata of the original (EXIF, GPS, the XMP band names
    OpenDroneMap reads) is copied to it, then it replaces the band: a folder never holds a half written band."""
    import cv2
    from image_io import imwrite

    mission = Path(mission)
    sources = SB.source_paths(mission, number)
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} is missing (Step 4 writes it)")
    signatures = _signatures(mission, number)
    bands = SB.read_bands(sources)
    out, records = correct_bands(mission, number, bands, steps, context)
    del bands

    targets = corrected_paths(mission, number)
    targets[0].parent.mkdir(parents=True, exist_ok=True)
    tmps = [t.with_name(t.stem + ".tmp.tif") for t in targets]
    try:
        for i, tmp in enumerate(tmps):
            if not imwrite(tmp, np.ascontiguousarray(out[..., i]), [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
                raise OSError(f"Cannot write {tmp}")
        SB._copy_metadata(list(zip(sources, tmps)))
        for tmp, target in zip(tmps, targets):
            os.replace(tmp, target)
    finally:
        for tmp in tmps:
            tmp.unlink(missing_ok=True)
    
    for sidecar in sources[0].parent.glob(f"IRD_{number:04d}_*.exif"):
        shutil.copy2(sidecar, targets[0].parent / sidecar.name)

    # Generate the radiometric histogram.
    try:
        import IRD_Interactive_histogram_analysis as histogram_analysis

        histogram_analysis.plot_quadruplet_histogram(
            {i + 1: path for i, path in enumerate(targets)},
            f"{number:04d}",
            "Radiometric",
            targets[0].parent
        )

    except Exception:
        logging.exception(
            f"Cannot generate radiometric histogram for IRD_{number:04d}"
        )

    return {"sources": signatures, "steps": records}



def apply_to_manifest(mission: Path, manifest: dict, log: Callable[[str], None] = print,
                      should_stop: Optional[Callable[[], bool]] = None,
                      steps: Tuple[str, ...] = STEPS) -> dict:
    """Give the map the corrected bands: those of the images of the selection (``manifest["image_quartets"]``)
    that are missing or out of date are written, then the files of each image point to them.

    Returns a summary {"written", "up_to_date", "images", "not_corrected", "folder", "steps"}."""

    def load_radiometric_lines(mission: Path) -> Optional[dict]:
        """Load the radiometric calibration lines from Phase 3.4."""
        path = (Path(mission) / "Radiometric_Calibration" /
                "aruco_calibration_results" / "radiometric_line.json")
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None

        lines = data.get("radiometric_lines")
        if not isinstance(lines, dict):
            return None

        return lines

    mission = Path(mission)
    quartets = manifest.get("image_quartets") or []
    numbers = []
    for quartet in quartets:
        files = quartet.get("files") or {}
        if list(files) == list(SB.BANDS) and SB.number_of(files["red"]) is not None:
            numbers.append(SB.number_of(files["red"]))
    context = {
            "exposure_references": radiometric_exposure.compute_exposure_references(
            radiometric_exposure.load_exposure_data(mission)),
            "radiometric_lines": load_radiometric_lines(mission)
    }
    # Temporary diagnostic: compare the NIR radiometric line with constant gain K.
    lines = context.get("radiometric_lines") or {}
    nir_line = lines.get("band_3")

    if nir_line and nir_line.get("success"):
        a = float(nir_line["a"])
        b = float(nir_line["b"])
        constant_gain = 2.42

        print("\n[NIR RADIOMETRIC DIAGNOSTIC]")
        print("X       Reflectance   Line gain   K gain   Difference")

        for x in (5000, 10000, 15000, 20000):
            reflectance = a * x + b
            line_gain = 65535.0 * reflectance / x
            difference = (line_gain / constant_gain - 1.0) * 100.0

            print(
                f"{x:5d}    {reflectance:10.4f}   "
                f"{line_gain:8.3f}   {constant_gain:6.2f}   "
                f"{difference:+8.1f}%"
            )

    header = _recipe_header(steps, context)
    recipe = load_recipe(mission)
    if not recipe or any(recipe.get(key) != value for key, value in header.items()):
        recipe = dict(header, images={})           # another recipe (or none): every image is written again
    recipe.setdefault("images", {})
    written = up_to_date = not_corrected = 0
    try:
        for k, quartet in enumerate(quartets):
            files = quartet.get("files") or {}
            if list(files) != list(SB.BANDS):
                continue            # not four bands (visible only mission): left as is
            number = SB.number_of(files["red"])
            if number is None:
                continue
            name = f"IRD_{number:04d}"
            if is_up_to_date(mission, number, recipe):
                up_to_date += 1
            else:
                if should_stop is not None and should_stop():
                    raise InterruptedError("Radiometric correction stopped")
                log(f"Radiometric correction: {name} ({k + 1}/{len(quartets)})")
                recipe["images"][name] = write_point(mission, number, steps, context)
                written += 1
            if any(not (record or {}).get("applied", True)
                   for record in recipe["images"][name]["steps"].values()):
                not_corrected += 1
            quartet["files"] = {band: str(path.resolve())
                                for band, path in zip(SB.BANDS, corrected_paths(mission, number))}
    finally:
        recipe["written"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if recipe["images"]:
            _write_recipe(mission, recipe)
    return {"written": written, "up_to_date": up_to_date, "images": written + up_to_date,
            "not_corrected": not_corrected, "folder": str(folder(mission)), "steps": list(steps),
            "references": context["exposure_references"]}

