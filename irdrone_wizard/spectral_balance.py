# -*- coding: utf-8 -*-
"""
Spectral balance of the multispectral images (Step 6). No Qt here.

Why
---
The red, green and blue bands come from the drone camera, whose automatic
white balance keeps them well balanced. The near infrared comes from another
camera, with its own exposure: in the four band images
(ImgIRdrone/imgMultispectral/IRD_XXXX_1..4.tif, red, green, blue, NIR) the NIR
is often much darker or brighter than the visible bands, and a false colour
composite (NIR, red, green) is dominated by one of them. The spectral balance
adjusts the tones of the layers so that they match.

What the user adjusts
---------------------
Six layers: "rgb" (the three visible bands together), "red", "green", "blue"
(each visible band after "rgb"), "nir", and "all" (the four bands, last: a
common look, e.g. the same S curve everywhere). Each layer has an exposure (EV), a
gamma, a contrast, a brightness and a tone curve (a monotone spline through
handles, the identity by default), applied in this order:

    x -> x * 2^exposure -> x^(1/gamma) -> (x - 0.5) * 3^contrast + 0.5
      -> + brightness / 2 -> curve(x)              (clipped to 0..1 at each step)

The 16 bit images are transformed through look-up tables (65536 entries per
band): a band of 11 Mpixels in a few tenths of a second.

"Match the NIR to the visible" (``nir_auto``) sets the exposure and the gamma of
the NIR on each image from its statistics: the median and the 98th percentile
of the NIR become those of the visible (the mean of the three bands, after
their own adjustments). The camera exposures differ from image to image: one
fixed setting cannot balance them all, this does.

Mission balance and images of their own
---------------------------------------
One balance for the whole mission (the map is built from many images: they
must be treated alike, or the mosaic shows seams). An image may get a balance
of its own (``points``), copied from the mission balance and then adjusted.

Files (ImgIRdrone/img_Bal_Multispectral)
---------------------------------------
    spectral_balance.json     the settings: the mission balance, the images
                              with a balance of their own
    IRD_XXXX_1..4.tif         the balanced bands (same format and metadata as
                              the originals: OpenDroneMap reads them)
    IRD_XXXX_1.exif           copy of the flight metadata sidecar
    IRD_XXXX_bal.json         what was applied to the image (the balance, the
                              values computed for it, the original files)

An image is "balanced" when its bands are written with its current balance and
its originals have not changed since (Step 4 realigned it: they did). The map
(Step 6, Build the map) uses the balanced bands when a balance is set, and
writes those missing or out of date first (``apply_to_manifest``).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

SOURCE_FOLDER = Path("ImgIRdrone") / "imgMultispectral"
BALANCE_FOLDER = Path("ImgIRdrone") / "img_Bal_Multispectral"   # the balanced (visual) bands;
# img_Radiometric_Multispectral is the folder of the linear corrections (radiometric_correction.py)
SETTINGS_NAME = "spectral_balance.json"
VERSION = 1


def get_balance_folder(mission: Optional[Path] = None) -> Path:
    """Folder of the balanced bands, its settings and its records: ImgIRdrone/img_Bal_Multispectral."""
    return Path(mission) / BALANCE_FOLDER if mission is not None else BALANCE_FOLDER

BANDS = ("red", "green", "blue", "nir")            # IRD_XXXX_1..4.tif
LAYERS = ("all", "rgb", "red", "green", "blue", "nir")     # what the user adjusts
VISIBLE_LAYERS = ("red", "green", "blue")

# Ranges of the settings (the window uses them for its sliders)
EXPOSURE_RANGE = (-4.0, 4.0)       # EV
GAMMA_RANGE = (0.25, 4.0)
CONTRAST_RANGE = (-1.0, 1.0)       # shown -100..100
BRIGHTNESS_RANGE = (-1.0, 1.0)     # shown -100..100
IDENTITY_CURVE = ((0.0, 0.0), (1.0, 1.0))

# Automatic NIR: percentiles matched, on a copy about this wide
AUTO_PERCENTILES = (50.0, 98.0)
STATS_WIDTH = 500

STATE_NONE = "none"          # no balanced bands
STATE_DONE = "done"          # balanced bands written with the current balance
STATE_STALE = "stale"        # written, but the balance or the originals changed since

_IRD = re.compile(r"^IRD_(\d+)_1\.tif$", re.IGNORECASE)


# ---------------------------------------------------------------------------
#  Settings
# ---------------------------------------------------------------------------
@dataclass
class Adjust:
    """Tone adjustment of one layer."""
    exposure: float = 0.0
    gamma: float = 1.0
    contrast: float = 0.0
    brightness: float = 0.0
    curve: Tuple[Tuple[float, float], ...] = IDENTITY_CURVE

    def is_identity(self) -> bool:
        return (abs(self.exposure) < 1e-6 and abs(self.gamma - 1.0) < 1e-6 and abs(self.contrast) < 1e-6
                and abs(self.brightness) < 1e-6 and curve_is_identity(self.curve))

    def to_json(self) -> dict:
        return {"exposure": round(self.exposure, 4), "gamma": round(self.gamma, 4),
                "contrast": round(self.contrast, 4), "brightness": round(self.brightness, 4),
                "curve": [[round(x, 4), round(y, 4)] for x, y in self.curve]}

    @classmethod
    def from_json(cls, data) -> "Adjust":
        if not isinstance(data, dict):
            return cls()

        def number(key, default, lo, hi):
            value = data.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return default
            return float(min(max(value, lo), hi))
        return cls(exposure=number("exposure", 0.0, *EXPOSURE_RANGE),
                   gamma=number("gamma", 1.0, *GAMMA_RANGE),
                   contrast=number("contrast", 0.0, *CONTRAST_RANGE),
                   brightness=number("brightness", 0.0, *BRIGHTNESS_RANGE),
                   curve=clean_curve(data.get("curve")))


@dataclass
class Balance:
    """Adjustments of the five layers, and the automatic NIR."""
    layers: Dict[str, Adjust] = field(default_factory=lambda: {k: Adjust() for k in LAYERS})
    nir_auto: bool = False

    def layer(self, name: str) -> Adjust:
        return self.layers.setdefault(name, Adjust())

    def is_identity(self) -> bool:
        return not self.nir_auto and all(self.layer(k).is_identity() for k in LAYERS)

    def copy(self) -> "Balance":
        return Balance.from_json(self.to_json())

    def to_json(self) -> dict:
        return {"nir_auto": self.nir_auto, "layers": {k: self.layer(k).to_json() for k in LAYERS}}

    @classmethod
    def from_json(cls, data) -> "Balance":
        if not isinstance(data, dict):
            return cls()
        layers = data.get("layers") if isinstance(data.get("layers"), dict) else {}
        return cls(layers={k: Adjust.from_json(layers.get(k)) for k in LAYERS},
                   nir_auto=data.get("nir_auto") is True)


@dataclass
class Settings:
    """The mission balance, and the images with a balance of their own."""
    mission: Balance = field(default_factory=Balance)
    points: Dict[int, Balance] = field(default_factory=dict)

    def balance_for(self, number: int) -> Balance:
        return self.points.get(number, self.mission)

    def has_own(self, number: int) -> bool:
        return number in self.points

    def is_identity(self) -> bool:
        return self.mission.is_identity() and all(b.is_identity() for b in self.points.values())

    def to_json(self) -> dict:
        return {"version": VERSION, "mission": self.mission.to_json(),
                "points": {f"{n:04d}": b.to_json() for n, b in sorted(self.points.items())}}

    @classmethod
    def from_json(cls, data) -> "Settings":
        if not isinstance(data, dict):
            return cls()
        points = {}
        for key, value in (data.get("points") or {}).items() if isinstance(data.get("points"), dict) else []:
            if str(key).isdigit():
                points[int(key)] = Balance.from_json(value)
        return cls(mission=Balance.from_json(data.get("mission")), points=points)


def settings_path(mission: Path) -> Path:
    return get_balance_folder(mission) / SETTINGS_NAME


def load_settings(mission: Path) -> Settings:
    """The saved settings (no balance when there are none or they cannot be read)."""
    try:
        with open(settings_path(mission), encoding="utf-8") as f:
            return Settings.from_json(json.load(f))
    except (OSError, ValueError):
        return Settings()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def save_settings(mission: Path, settings: Settings) -> Path:
    path = settings_path(mission)
    _write_json(path, settings.to_json())
    return path


def is_active(mission: Path) -> bool:
    """A balance is set: the map uses the balanced bands."""
    return settings_path(mission).is_file() and not load_settings(mission).is_identity()


# ---------------------------------------------------------------------------
#  Tone curve and transfer
# ---------------------------------------------------------------------------
def clean_curve(points) -> Tuple[Tuple[float, float], ...]:
    """Handles sorted by x, in 0..1, x strictly increasing, the two ends kept
    (identity when unreadable)."""
    out = []
    try:
        for x, y in points or ():
            x, y = float(x), float(y)
            if math.isfinite(x) and math.isfinite(y):
                out.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    except (TypeError, ValueError):
        return IDENTITY_CURVE
    out.sort()
    kept = []
    for x, y in out:
        if kept and x - kept[-1][0] < 1e-3:
            continue
        kept.append((x, y))
    return tuple(kept) if len(kept) >= 2 else IDENTITY_CURVE


def curve_is_identity(curve) -> bool:
    return all(abs(x - y) < 1e-6 for x, y in curve) and curve[0][0] < 1e-6 and curve[-1][0] > 1 - 1e-6


def curve_eval(curve, x: np.ndarray) -> np.ndarray:
    """Monotone cubic spline (Fritsch-Carlson) through the handles: no
    overshoot between them; flat before the first and after the last."""
    xs = np.array([p[0] for p in curve], dtype=np.float64)
    ys = np.array([p[1] for p in curve], dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(xs)
    if n == 2:
        return np.interp(x, xs, ys)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.empty(n)
    m[0], m[-1] = d[0], d[-1]
    for k in range(1, n - 1):
        if d[k - 1] * d[k] <= 0:
            m[k] = 0.0
        else:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    xc = np.clip(x, xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, xc, side="right") - 1, 0, n - 2)
    t = (xc - xs[i]) / h[i]
    t2, t3 = t * t, t * t * t
    y = ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h[i] * m[i]
         + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h[i] * m[i + 1])
    return np.clip(y, 0.0, 1.0)


def transfer(adjust: Adjust, x: np.ndarray) -> np.ndarray:
    """The adjustment applied to values in 0..1 (see the module docstring)."""
    x = np.clip(np.asarray(x, dtype=np.float64) * 2.0 ** adjust.exposure, 0.0, 1.0)
    if abs(adjust.gamma - 1.0) > 1e-9:
        x = x ** (1.0 / adjust.gamma)
    x = (x - 0.5) * 3.0 ** adjust.contrast + 0.5 + adjust.brightness / 2.0
    x = np.clip(x, 0.0, 1.0)
    if not curve_is_identity(adjust.curve):
        x = curve_eval(adjust.curve, x)
    return x


_X16 = np.arange(65536, dtype=np.float64) / 65535.0


def own_transfer(balance: Balance, band: str, x: np.ndarray) -> np.ndarray:
    """A band through its own layers: "rgb" then its layer (visible), "nir"."""
    if band == "nir":
        return transfer(balance.layer("nir"), x)
    return transfer(balance.layer(band), transfer(balance.layer("rgb"), x))


def band_transfer(balance: Balance, band: str, x: np.ndarray) -> np.ndarray:
    """What a band goes through: its own layers, then "all" (the same for the
    four bands, last: the NIR matched to the visible stays matched)."""
    return transfer(balance.layer("all"), own_transfer(balance, band, x))


def lut16(balance: Balance, band: str) -> np.ndarray:
    """uint16 -> uint16 look-up table of a band."""
    return np.round(band_transfer(balance, band, _X16) * 65535.0).astype(np.uint16)


def lut8(balance: Balance, band: str) -> np.ndarray:
    """uint16 -> uint8 look-up table (display)."""
    return np.round(band_transfer(balance, band, _X16) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
#  EXIF Exposure Compensation (Phase 3.4)
# ---------------------------------------------------------------------------
def exif_exposure_factor(exif_dict: dict) -> float:
    """
    Calcule le facteur d'exposition : (t × S/100) / f_N²

    Élimine l'effet du temps de pose, ISO et ouverture pour normaliser
    les images à une exposition de référence.


    Paramètres EXIF attendus :
      ExposureTime (float ou str): temps pose en secondes (ex: "1/240" ou 0.00416...)
      ISO (int): sensibilité ISO
      FNumber (float): ouverture (ex: 2.8)

    Valeurs par défaut (DJI Mavic Air 2 typique):
      t=1/240s, ISO=100, f=2.8

    Returns:
      float: facteur d'exposition normalisé
    """
    # ExposureTime peut être string "1/240" ou float
    t = exif_dict.get('ExposureTime', 1/240)
    if isinstance(t, str):
        try:
            if '/' in t:
                num, den = t.split('/')
                t = float(num) / float(den)
            else:
                t = float(t)
        except (ValueError, ZeroDivisionError):
            t = 1/240  # Fallback

    s = float(exif_dict.get('ISO', 100))
    f_n = float(exif_dict.get('FNumber', 2.8))

    if f_n <= 0 or s <= 0:
        return 1.0  # Fallback : pas de normalization

    factor = (t * s / 100.0) / (f_n ** 2)
    return factor

def get_exif_for_band(mission: Path, number: int, band_index: int) -> Optional[dict]:
    """Get EXIF data for a specific band using original VIS/NIR filenames.

    Maps the shoot point through its original VIS filename, then retrieves
    the corresponding VIS or rank-1 NIR EXIF data.
    """
    mission = Path(mission)
    try:
        shoot_points_file = mission / "AerialPhotography" / "shoot_points.json"
        if not shoot_points_file.exists():
            logging.debug(f"shoot_points.json not found for shoot point {number}")
            return None

        with open(shoot_points_file, encoding='utf-8') as f:
            shoot_data = json.load(f)

        shoot_points = shoot_data.get("shoot_points", [])

        # Find the shoot point using the original VIS filename
        vis_filename = f"VIS_{number:04d}.dng"

        shoot_point = next(
            (sp for sp in shoot_points
             if sp.get("VIS", {}).get("FileName", "").lower() == vis_filename.lower()),
            None
        )

        if shoot_point is None:
            logging.debug(f"VIS image {vis_filename} not found in shoot_points.json")
            return None

        vis_info = shoot_point.get("VIS", {})

        if band_index < 3:
            filename = vis_info.get("FileName")
            exif_folder = "VIS"
        else:
            nir_list = shoot_point.get("NIR", [])
            nir_info = next((n for n in nir_list if n.get("rank") == 1), None)
            if not nir_info:
                logging.debug(f"NIR rank 1 not found for shoot point {number}")
                return None
            filename = nir_info.get("FileName")
            exif_folder = "NIR"

        if not filename:
            return None

        exif_filename = filename.replace(".dng", ".exif")
        exif_path = mission / "AerialPhotography" / exif_folder / exif_filename

        if exif_path.exists():
            with open(exif_path, encoding='utf-8') as f:
                return json.load(f)

        logging.debug(f"EXIF file not found: {exif_path}")

    except Exception as e:
        logging.debug(f"Cannot read EXIF for band {band_index} of shoot point {number}: {e}")

    return None

    """Get EXIF data for a specific band (Phase 3.2 bug fix).

    Maps shoot_point number to original VIS/NIR filenames via shoot_points.json,
    then retrieves EXIF from AerialPhotography folders.

    Maps:
      band_index 0,1,2 (R,G,B) → AerialPhotography/VIS/VIS_*.exif (from shoot_points.json)
      band_index 3 (NIR)      → AerialPhotography/NIR/NIR_*.exif (from shoot_points.json)

    Returns:
      dict: EXIF data, or None if file not found/readable
    """
    mission = Path(mission)
    try:
        # Read shoot_points.json to map shoot_point number to original filenames
        shoot_points_file = mission / "AerialPhotography" / "shoot_points.json"
        if not shoot_points_file.exists():
            logging.debug(f"shoot_points.json not found, cannot map shoot point {number}")
            return None

        with open(shoot_points_file, encoding='utf-8') as f:
            shoot_data = json.load(f)

     
        # Find the shoot point with this index (0-based)
        shoot_points = shoot_data.get("shoot_points", [])
        if number < 0 or number >= len(shoot_points):
            logging.debug(f"Shoot point {number} out of range")
            return None
        # Debug: print the requested shoot point number
        print(f"\n[EXIF DEBUG] Shoot point demandé : IRD_{number:04d}")
        # Find the shoot point using the original VIS filename
        vis_filename = f"VIS_{number:04d}.dng"
        shoot_point = next(
            (sp for sp in shoot_points
            if sp.get("VIS", {}).get("FileName", "").lower() == vis_filename.lower()),
            None
        )
        if shoot_point is None:
            print(f"[EXIF DEBUG] VIS not found: {vis_filename}")
            return None
        print(f"[EXIF DEBUG] VIS found: {shoot_point['VIS']['FileName']}")
        # end Debug: print the requested shoot point number

        nir_list = shoot_point.get("NIR", [])
        nir_info = next((n for n in nir_list if n.get("rank") == 1), None)

        if nir_info:
            print(f"[EXIF DEBUG] NIR rank 1: {nir_info.get('FileName')}")
        else:
            print("[EXIF DEBUG] No NIR rank 1 found")



        shoot_point = shoot_points[number]

        if band_index < 3:  # R, G, B from DJI
            vis_info = shoot_point.get("VIS")
            if not vis_info:
                return None
            filename = vis_info.get("FileName", f"VIS_{number:04d}.dng")
            exif_filename = filename.replace(".dng", ".exif")
            exif_path = mission / "AerialPhotography" / "VIS" / exif_filename
            print(f"[EXIF DEBUG] VIS file: {exif_filename}")
        else:  # NIR from SJCam (use rank 1 - closest in time)
            nir_list = shoot_point.get("NIR", [])
            if not nir_list:
                return None
            # rank 1 is the closest NIR image
            nir_info = next((n for n in nir_list if n.get("rank") == 1), nir_list[0])
            filename = nir_info.get("FileName", f"NIR_{number:04d}.dng")
            exif_filename = filename.replace(".dng", ".exif")
            exif_path = mission / "AerialPhotography" / "NIR" / exif_filename

        if exif_path.exists():
            with open(exif_path, encoding='utf-8') as f:
                exif = json.load(f)

            print(f"[EXIF DEBUG] {exif_path.name}: "
                f"ExposureTime={exif.get('ExposureTime')}, "
                f"ISO={exif.get('ISO')}, "
                f"FNumber={exif.get('FNumber')}")

            return exif
    except Exception as e:
        logging.debug(f"Cannot read EXIF for band {band_index} of shoot point {number}: {e}")
    return None

def normalize_by_exif_per_band(mission: Path, number: int, bands: np.ndarray,
                               reference_exif: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
    """Apply the mission radiometric calibration to the four image bands.

    Exposure references and radiometric lines are shared with Step 6.
    The optional reference_exif argument is retained for compatibility.
    """
    import json

    mission = Path(mission)
    calibration_path = (
        mission / "Radiometric_Calibration" /
        "aruco_calibration_results" / "radiometric_line.json"
    )

    if not calibration_path.is_file():
        raise FileNotFoundError(
            f"Radiometric calibration file is missing: {calibration_path}"
        )

    with calibration_path.open("r", encoding="utf-8") as f:
        calibration = json.load(f)

    references = calibration.get("exposure_reference_factor", {})
    lines = calibration.get("radiometric_lines", {})

    exif_data_dict = {}
    factors = []
    band_parameters = []

    # Validate all four bands before modifying any data.
    for band_idx in range(4):
        camera = "NIR" if band_idx == 3 else "VIS"
        reference = references.get(camera)

        if reference is None or float(reference) <= 0:
            raise ValueError(
                f"Invalid {camera} exposure reference in {calibration_path}"
            )

        exif = get_exif_for_band(mission, number, band_idx)
        if not exif:
            raise ValueError(
                f"Missing EXIF for band {band_idx} of image {number}"
            )

        factor = exif_exposure_factor(exif)
        if factor is None or factor <= 0:
            raise ValueError(
                f"Invalid exposure factor for band {band_idx} of image {number}"
            )

        line = lines.get(f"band_{band_idx}")
        if not line or not line.get("success"):
            raise ValueError(
                f"Missing or invalid radiometric line for band {band_idx}"
            )

        a = float(line["a"])
        b = float(line["b"])

        exif_data_dict[f"band_{band_idx}"] = exif
        factors.append(float(factor))
        band_parameters.append((float(reference), a, b))

    normalized = bands.copy()

    for band_idx, (reference, a, b) in enumerate(band_parameters):
        ratio = reference / factors[band_idx]

        X = bands[:, :, band_idx].astype(np.float32) * np.float32(ratio)
        reflectance = np.float32(a) * X + np.float32(b)

        normalized[:, :, band_idx] = np.clip(
            65535.0 * reflectance, 0, 65535
        ).astype(np.uint16)

        logging.debug(
            f"Band {band_idx}: reference={reference:.8f}, "
            f"factor={factors[band_idx]:.8f}, ratio={ratio:.4f}, "
            f"a={a:.8f}, b={b:.6f}"
        )

    summary = {
        "enabled": True,
        "exposure_reference_factor": references,
        "exposure_factors": factors,
        "radiometric_lines": lines,
        "exif_data": exif_data_dict
    }

    return normalized, summary

def normalize_by_exif(bands: np.ndarray, exif_dict: dict,
                      reference_factor: Optional[float] = None) -> np.ndarray:
    """
    Normalise les bandes par factor d'exposition EXIF.

    Élimine les variations d'exposition entre images (causées par temps pose,
    ISO, ouverture). Permet de rendre les images comparables radiométriquement.

    Paramètres:
      bands: H x W x 4, soit uint16 (0-65535) ou float32 [0, 1]
      exif_dict: dict avec ExposureTime, ISO, FNumber
      reference_factor: factor de référence pour normalisation
                        Si None, utilise le factor de cette image (pas de change)

    Résultat: Bandes normalisées, même dtype que l'entrée
    """
    factor = exif_exposure_factor(exif_dict)

    if reference_factor is None:
        reference_factor = factor

    if abs(factor) < 1e-6:
        return bands  # Fallback : facteur invalide

    ratio = reference_factor / factor

    # Gérer both uint16 (0-65535) et float (0-1)
    if bands.dtype == np.uint16:
        # Multiplier en uint16, puis clipper
        normalized = (bands.astype(np.float32) * ratio).astype(np.uint16)
        return np.clip(normalized, 0, 65535).astype(np.uint16)
    else:
        # Float [0, 1]
        normalized = bands * ratio
        return np.clip(normalized, 0, 1)


# ---------------------------------------------------------------------------
#  Automatic NIR
# ---------------------------------------------------------------------------
def stats_copy(bands: np.ndarray) -> np.ndarray:
    """A small copy (H x W x 4, uint16) of the bands, by taking one pixel in k:
    the same input always gives the same copy (the preview and the written
    image compute the same automatic NIR)."""
    k = max(1, int(round(bands.shape[1] / STATS_WIDTH)))
    return np.ascontiguousarray(bands[::k, ::k])


def auto_nir(balance: Balance, small: np.ndarray) -> Tuple[float, float]:
    """(exposure, gamma) of the NIR that give it the median and the 98th
    percentile of the visible (mean of the bands after their adjustments).

    Solved exactly on the two percentiles:  (g n50)^(1/gamma) = t50  and
    (g n98)^(1/gamma) = t98."""
    vis = np.mean([own_transfer(balance, b, small[..., i].astype(np.float64) / 65535.0)
                   for i, b in enumerate(VISIBLE_LAYERS)], axis=0)
    nir = small[..., 3].astype(np.float64) / 65535.0
    t50, t98 = np.percentile(vis, AUTO_PERCENTILES)
    n50, n98 = np.percentile(nir, AUTO_PERCENTILES)
    eps = 1e-4
    t50, t98 = min(max(t50, eps), 1 - eps), min(max(t98, eps), 1.0)
    n50, n98 = max(n50, eps), max(n98, eps)
    gamma = 1.0
    if n98 > n50 * 1.01 and t98 > t50 * 1.01:
        gamma = (math.log(n98) - math.log(n50)) / (math.log(t98) - math.log(t50))
    gamma = min(max(gamma, GAMMA_RANGE[0]), GAMMA_RANGE[1])
    exposure = (gamma * math.log(t50) - math.log(n50)) / math.log(2.0)
    exposure = min(max(exposure, EXPOSURE_RANGE[0]), EXPOSURE_RANGE[1])
    return round(exposure, 4), round(gamma, 4)


def effective(balance: Balance, small: Optional[np.ndarray]) -> Balance:
    """The balance applied to an image: with the automatic NIR, its exposure
    and gamma computed on the image (``small``: ``stats_copy`` of its bands)."""
    if not balance.nir_auto or small is None:
        return balance
    out = balance.copy()
    nir = out.layer("nir")
    nir.exposure, nir.gamma = auto_nir(balance, small)
    out.nir_auto = False
    return out


# ---------------------------------------------------------------------------
#  Images of the mission
# ---------------------------------------------------------------------------
def source_paths(mission: Path, number: int) -> List[Path]:
    folder = Path(mission) / SOURCE_FOLDER
    return [folder / f"IRD_{number:04d}_{k}.tif" for k in range(1, 5)]


def balanced_paths(mission: Path, number: int) -> List[Path]:
    folder = get_balance_folder(mission)
    return [folder / f"IRD_{number:04d}_{k}.tif" for k in range(1, 5)]


def record_path(mission: Path, number: int) -> Path:
    return get_balance_folder(mission) / f"IRD_{number:04d}_bal.json"


def quartet_numbers(mission: Path) -> List[int]:
    """Numbers of the images whose four bands are in imgMultispectral."""
    folder = Path(mission) / SOURCE_FOLDER
    out = []
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    for name in names:
        m = _IRD.match(name)
        if m and all(p.is_file() for p in source_paths(mission, int(m.group(1)))):
            out.append(int(m.group(1)))
    return sorted(out)


def _signature(path: Path) -> List[int]:
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def _read_record(mission: Path, number: int) -> Optional[dict]:
    try:
        with open(record_path(mission, number), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def point_state(mission: Path, number: int, settings: Settings) -> str:
    """STATE_NONE, STATE_DONE or STATE_STALE (see the module docstring)."""
    record = _read_record(mission, number)
    if record is None or not all(p.is_file() for p in balanced_paths(mission, number)):
        return STATE_NONE
    if record.get("balance") != settings.balance_for(number).to_json():
        return STATE_STALE
    try:
        sources = [_signature(p) for p in source_paths(mission, number)]
    except OSError:
        return STATE_STALE
    return STATE_DONE if record.get("sources") == sources else STATE_STALE


def read_bands(paths: Sequence[Path]) -> np.ndarray:
    """The four bands, H x W x 4 uint16."""
    import cv2
    from image_io import imread
    bands = []
    for path in paths:
        band = imread(path, cv2.IMREAD_UNCHANGED)
        if band is None:
            raise OSError(f"Cannot read {path}")
        if band.ndim != 2:
            raise ValueError(f"{path.name} is not a single band image")
        if band.dtype != np.uint16:
            band = (band.astype(np.float64) * (65535.0 / (np.iinfo(band.dtype).max
                                                        if band.dtype.kind in "ui" else 1.0)))
            band = np.clip(band, 0, 65535).astype(np.uint16)
        bands.append(band)
    if len({b.shape for b in bands}) != 1:
        raise ValueError("The four bands do not have the same size")
    return np.stack(bands, axis=-1)


def apply(balance: Balance, bands: np.ndarray) -> np.ndarray:
    """The bands (H x W x 4 uint16) balanced (``balance`` already effective)."""
    out = np.empty_like(bands)
    for i, band in enumerate(BANDS):
        out[..., i] = lut16(balance, band)[bands[..., i]]
    return out


def _copy_metadata(pairs: Sequence[Tuple[Path, Path]]) -> None:
    """Every tag of each original copied to its balanced band (EXIF, GPS,
    the XMP band names OpenDroneMap reads): one ExifTool process."""
    import config as cf
    xmp_conf = Path(__file__).resolve().parent.parent / "thirdparty" / "exiftool" / "xmp.config"
    cmd = [cf.EXIFTOOLPATH]
    if xmp_conf.is_file():
        cmd += ["-config", str(xmp_conf)]
    for k, (src, dst) in enumerate(pairs):
        if k:
            cmd.append("-execute")
        cmd += ["-TagsFromFile", str(src), "-all:all", "-m", "-overwrite_original", str(dst)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    except OSError as error:
        raise OSError(f"ExifTool cannot be started ({error}): the metadata of the balanced "
                      "images cannot be written") from error
    if result.returncode != 0:
        raise OSError(f"ExifTool failed on the balanced images: {result.stderr.strip()[:300]}")


def write_point(mission: Path, number: int, settings: Settings, metadata: bool = True,
                use_exif_compensation: bool = False) -> dict:
    """Write the balanced bands of an image and its IRD_XXXX_bal.json.

    Parameters:
      mission: Path to mission
      number: Image number (IRD_XXXX)
      settings: Spectral balance settings
      metadata: Copy metadata to balanced images
      use_exif_compensation: Normalize by  Phase 3.4
        If True, computes reference factor and normalizes
        all images relative to it before spectral balance.

    Returns the record written.
    """
    import cv2
    import shutil
    from image_io import imwrite
    mission = Path(mission)
    sources = source_paths(mission, number)
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} is missing (Step 4 writes it)")

    signatures = [_signature(p) for p in sources]
    bands = read_bands(sources)

    # Radiometric calibration (shared with Step 6)
    exif_compensation_record = None
    if use_exif_compensation:
        bands, exif_summary = normalize_by_exif_per_band(
            mission, number, bands
        )
        exif_compensation_record = exif_summary
        logging.info(
            f"Radiometric calibration applied to image {number}: "
            f"references={exif_summary['exposure_reference_factor']}"
        )

    balance = settings.balance_for(number)
    applied = effective(balance, stats_copy(bands))
    out = apply(applied, bands)
    del bands

    targets = balanced_paths(mission, number)
    targets[0].parent.mkdir(parents=True, exist_ok=True)
    record_path(mission, number).unlink(missing_ok=True)       # incomplete until the record is written
    tmps = [t.with_name(t.stem + ".tmp.tif") for t in targets]
    for i, tmp in enumerate(tmps):
        if not imwrite(tmp, np.ascontiguousarray(out[..., i]), [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
            raise OSError(f"Cannot write {tmp}")
    if metadata:
        _copy_metadata(list(zip(sources, tmps)))
    for tmp, target in zip(tmps, targets):
        os.replace(tmp, target)
    for sidecar in sources[0].parent.glob(f"IRD_{number:04d}_*.exif"):
        shutil.copy2(sidecar, targets[0].parent / sidecar.name)

    record = {
        "version": VERSION,
        "image": f"IRD_{number:04d}",
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "own_balance": settings.has_own(number),
        "balance": balance.to_json(),
        "applied": applied.to_json(),
        "sources": signatures,
        "source_files": [str(p.relative_to(mission)) for p in sources],
        "exif_compensation": exif_compensation_record if use_exif_compensation else None
    }
    
    _write_json(record_path(mission, number), record)

    # Generate the balanced histogram.
    try:
        import IRD_Interactive_histogram_analysis as histogram_analysis

        histogram_analysis.plot_quadruplet_histogram(
            {i + 1: path for i, path in enumerate(targets)},
            f"{number:04d}",
            "Balanced",
            targets[0].parent
        )

    except Exception:
        logging.exception(
            f"Cannot generate balanced histogram for IRD_{number:04d}"
        )

    return record


def remove_point(mission: Path, number: int) -> None:
    """Delete the balanced bands of an image (back to the originals)."""
    record_path(mission, number).unlink(missing_ok=True)
    for path in balanced_paths(mission, number):
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
#  The map (Step 6, Build the map)
# ---------------------------------------------------------------------------
def number_of(path) -> Optional[int]:
    m = _IRD.match(Path(path).name)
    return int(m.group(1)) if m else None


def apply_to_manifest(mission: Path, manifest: dict, log: Callable[[str], None] = print,
                      should_stop: Optional[Callable[[], bool]] = None,
                      use_exif_compensation: bool = False) -> Optional[dict]:
    """With a balance set, give the map the balanced bands: those missing or
    out of date are written first, then the files of each image of the
    selection (``manifest["image_quartets"]``) point to them.

    Parameters:
      mission: Path to mission
      manifest: Manifest dict with image_quartets
      log: Logging function (e.g., print)
      should_stop: Optional callable to check for stop signal
      use_exif_compensation: Apply EXIF exposure compensation (Phase 3.2)

    Returns a summary {"written", "up_to_date", "images"} (None: no balance,
    the map uses the original bands)."""
    mission = Path(mission)
    if not is_active(mission):
        return None
    settings = load_settings(mission)
    quartets = manifest.get("image_quartets") or []
    written = up_to_date = 0
    for k, quartet in enumerate(quartets):
        files = quartet.get("files") or {}
        if list(files) != list(BANDS):
            continue            # not four bands (visible only mission): left as is
        number = number_of(files["red"])
        if number is None:
            continue
        if point_state(mission, number, settings) == STATE_DONE:
            up_to_date += 1
        else:
            if should_stop is not None and should_stop():
                raise InterruptedError("Spectral balance stopped")
            log(f"Spectral balance: IRD_{number:04d} ({k + 1}/{len(quartets)})")
            write_point(mission, number, settings, use_exif_compensation=use_exif_compensation)
            written += 1
        quartet["files"] = {band: str(path.resolve())
                            for band, path in zip(BANDS, balanced_paths(mission, number))}
    return {"written": written, "up_to_date": up_to_date, "images": written + up_to_date,
            "settings": str(settings_path(mission))}


def states(mission: Path, numbers: Iterable[int], settings: Optional[Settings] = None) -> Dict[int, str]:
    settings = settings or load_settings(mission)
    return {n: point_state(mission, n, settings) for n in numbers}
