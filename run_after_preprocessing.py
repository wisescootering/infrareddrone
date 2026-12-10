import argparse
import logging
import math
from pathlib import Path
import numpy as np
import re
import json
import sys
import time
from types import SimpleNamespace
from utils.utils_IRdrone_Class import ShootPoint
import automatic_registration
from utils.utils_odm import create_odm_folder
from config import CROP, EXIFTOOLPATH, CNIRCVIS_0
from exiftool_reader import read_exiftool_json
from alignment_workers import worker_count_report

sys.path.append(str(Path(__file__).resolve().parent / "irdrone_wizard"))
import best_mapping  # noqa: E402
import mission_type  # noqa: E402


GEOREF_METADATA_KEYS = (
    "DroneLatitude",
    "DroneLongitude",
    "GroundAltitude",
    "DroneAltitudeSeaLevel",
    "DroneAltitudeGround",
    "UTM_x",
    "UTM_y",
    "UTM_zone",
    "FlightYawDegree",
    "FlightPitchDegree",
    "FlightRollDegree",
    "GimbalYawDegree",
    "GimbalPitchDegree",
    "GimbalRollDegree",
)
VIS_FILENAME_PATTERN = re.compile(r"^VIS_(\d+)\.dng$", re.IGNORECASE)


def _vis_number(vis_data: dict) -> int:
    """Number of a VIS image as in its name (VIS_0161.dng -> 161); its place in
    the VIS folder counted from 1 when the name has no number."""
    match = VIS_FILENAME_PATTERN.fullmatch(Path(str(vis_data.get("FileName", ""))).name)
    return int(match.group(1)) if match else int(vis_data.get("idx", -1)) + 1


def build_output_traces(include_nir: bool = False, include_ndvi: bool = False) -> list[str]:
    """Return the requested output traces, with VIS and VIR as the defaults."""
    traces = ["vis", "vir"]
    if include_nir:
        traces.append("nir")
    if include_ndvi:
        traces.append("ndvi")
    return traces


def filter_shoot_points_by_image_number(
    shoot_points: list[dict],
    start_image_number: int = None,
    end_image_number: int = None,
) -> list[dict]:
    """Keep shoot points whose VIS filename number is inside the inclusive range."""
    if start_image_number is not None and start_image_number < 1:
        raise ValueError("The first VIS image number must be at least 1.")
    if end_image_number is not None and end_image_number < 1:
        raise ValueError("The last VIS image number must be at least 1.")
    if (
        start_image_number is not None
        and end_image_number is not None
        and start_image_number > end_image_number
    ):
        raise ValueError("The last VIS image number must not precede the first.")

    filtered_points = []
    for point in shoot_points:
        vis_data = point.get("VIS")
        filename = vis_data.get("FileName") if isinstance(vis_data, dict) else None
        match = (
            VIS_FILENAME_PATTERN.fullmatch(Path(filename).name)
            if isinstance(filename, str)
            else None
        )
        if match is None:
            raise ValueError(f"Unexpected visible image filename: {filename!r}")
        image_number = int(match.group(1))
        if start_image_number is not None and image_number < start_image_number:
            continue
        if end_image_number is not None and image_number > end_image_number:
            continue
        filtered_points.append(point)
    return filtered_points


def filter_shoot_points_by_time_difference(
    shoot_points: list[dict], max_time_difference_s: float
) -> list[dict]:
    """Keep shoot points whose rank-one VIS/NIR time difference is below the limit."""
    if (
        not math.isfinite(max_time_difference_s)
        or not 0.1 <= max_time_difference_s <= 6.0
    ):
        raise ValueError("Maximum time difference must be between 0.1 and 6.0 seconds.")

    filtered_points = []
    for point in shoot_points:
        nir_matches = point.get("NIR", [])
        nir_data = next(
            (
                nir
                for nir in nir_matches
                if isinstance(nir, dict) and nir.get("rank") == 1
            ),
            None,
        )
        if nir_data is None:
            continue

        vis_filename = point.get("VIS", {}).get("FileName", "<unknown>")
        try:
            raw_time_difference = nir_data["dt"]
            if isinstance(raw_time_difference, bool):
                raise TypeError("Boolean time difference is invalid.")
            time_difference = float(raw_time_difference)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid rank-1 time difference for {vis_filename}."
            ) from error
        if not math.isfinite(time_difference):
            raise ValueError(
                f"Invalid rank-1 time difference for {vis_filename}: "
                f"{time_difference}."
            )
        if abs(time_difference) < max_time_difference_s:
            filtered_points.append(point)

    return filtered_points


def select_calibration_shoot_points(
    shoot_points: list[dict],
    min_points: int = 2,
    max_points: int = 5,
    initial_threshold_s: float = 0.5,
    max_threshold_s: float = 6.0,
) -> tuple:
    """
    Select synchronization shoot points for radiometric calibration.

    First use the initial time threshold. If too few points are retained,
    progressively extend the selection up to the maximum time threshold.
    Keep the best points when their number exceeds the requested maximum.

    A single available point is accepted.
    """

    candidates = []

    for point in shoot_points:
        nir_matches = point.get("NIR", [])
        nir_data = next(
            (
                nir for nir in nir_matches
                if isinstance(nir, dict) and nir.get("rank") == 1
            ),
            None,
        )
        if nir_data is None:
            continue

        try:
            dt = float(nir_data["dt"])
        except (KeyError, TypeError, ValueError) as error:
            filename = point.get("VIS", {}).get("FileName", "<unknown>")
            raise ValueError(
                f"Invalid rank-1 time difference for {filename}."
            ) from error

        if not math.isfinite(dt):
            raise ValueError("Non-finite rank-1 time difference.")

        if abs(dt) < max_threshold_s:
            candidates.append((point, abs(dt)))

    # Best temporal matches first.
    candidates.sort(key=lambda item: item[1])

    # Start with the normal synchronization threshold.
    selected = [
        item for item in candidates
        if item[1] < initial_threshold_s
    ]

    # If too few points are available, extend the selection.
    if len(selected) < min_points:
        selected = candidates[:min(min_points, len(candidates))]

    # Limit the number of calibration points.
    selected = selected[:max_points]

    # Recover the selected points in their original flight order.
    selected_ids = {id(item[0]) for item in selected}
    selected_points = [
        point for point in shoot_points
        if id(point) in selected_ids
    ]

    if selected:
        effective_threshold = max(item[1] for item in selected)
    else:
        effective_threshold = None

    return selected_points, effective_threshold




def filter_shoot_points_best_mapping(
    flight_points: list[dict],
    synchronized_points: list[dict],
    overlap: float,
    fov: tuple[float, float] = None,
) -> list[dict]:
    """Best mapping: among the synchronized points, keep the ones the map needs.

    ``flight_points`` are all the points of the image range, in shooting order
    (they give the motion of the drone); only ``synchronized_points`` may be kept.
    ``overlap``: footprint overlap between successive kept images (0.5 to 0.95)."""
    synchronized = {id(point) for point in synchronized_points}
    return best_mapping.select_shoot_points(
        flight_points,
        best_mapping.clamp_overlap(overlap),
        fov,
        eligible=[id(point) in synchronized for point in flight_points],
    )


def compute_theoretical_ir2vi_angles(
    vis_data: dict, nir_data: dict, offset=(0.0, 0.0, 0.0)
):
    """Return theoretical (yaw, pitch, roll) in degrees superimposing NIR on VIS.

    Same geometry as utils_IRdrone.theoreticalIrToVi, using the drone position and
    attitude already interpolated at the NIR shooting time (nir_data["Interpolated"]).
    """
    interpolated = nir_data.get("Interpolated")
    if not isinstance(interpolated, dict):
        return None

    def value(data, key):
        return float(str(data[key]).replace("+", ""))

    try:
        yaw_vis = math.radians(value(vis_data, "FlightYawDegree"))
        # Algebraic travel of the drone between the VIS and NIR shooting times,
        # projected on the drone axes (e_1 lateral, e_2 forward).
        east = value(interpolated, "UTM_x") - value(vis_data, "UTM_x")
        north = value(interpolated, "UTM_y") - value(vis_data, "UTM_y")
        lateral = -east * math.cos(yaw_vis) + north * math.sin(yaw_vis)
        forward = east * math.sin(yaw_vis) + north * math.cos(yaw_vis)

        height = max(
            value(vis_data, "DroneAltitudeSeaLevel")
            - value(vis_data, "GroundAltitude"),
            0.1,
        )
        yaw = math.degrees(
            math.atan(
                -lateral / height
                + math.tan(math.radians(value(vis_data, "GimbalRollDegree")))
            )
        ) - value(interpolated, "FlightRollDegree")
        pitch = math.degrees(
            math.atan(
                (-forward + CNIRCVIS_0) / height
                + math.tan(
                    math.radians(value(vis_data, "GimbalPitchDegree") + 90.0)
                )
            )
        ) - value(interpolated, "FlightPitchDegree")
        # The yaw of the drone is the roll of the NIR camera.
        roll = value(vis_data, "FlightYawDegree") - value(
            interpolated, "FlightYawDegree"
        )
        roll = (roll + 180.0) % 360.0 - 180.0
    except (KeyError, TypeError, ValueError):
        return None
    return yaw + offset[0], pitch + offset[1], roll + offset[2]


def write_multispectral_exif(image_path: Path, vis_data: dict) -> Path:
    """Write the Phase 6 companion metadata beside a multispectral band TIFF."""
    metadata = read_exiftool_json(EXIFTOOLPATH, image_path)
    for key in GEOREF_METADATA_KEYS:
        if key in vis_data:
            metadata[key] = vis_data[key]

    required_keys = {
        "FOV",
        "DroneLatitude",
        "DroneLongitude",
        "GroundAltitude",
        "DroneAltitudeSeaLevel",
        "DroneAltitudeGround",
        "UTM_x",
        "UTM_y",
        "UTM_zone",
        "FlightYawDegree",
        "FlightPitchDegree",
        "FlightRollDegree",
    }
    missing_keys = required_keys.difference(metadata)
    if missing_keys:
        raise ValueError(
            f"Cannot create georeferencing metadata for {image_path}; "
            f"missing fields: {', '.join(sorted(missing_keys))}"
        )

    exif_path = image_path.with_suffix(".exif")
    exif_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return exif_path


def build_available_shoot_points(
    pairing_data: dict,
    multispectral_folder: Path,
    previous_inventory: dict = None,
) -> dict:
    """Keep paired points with a complete multispectral output quartet."""
    previous_points = {}
    if previous_inventory is not None:
        existing_points = previous_inventory.get("shoot_points")
        if not isinstance(existing_points, list):
            raise ValueError("Existing ImgIRdrone/shoot_points.json has no shoot_points list.")
        for point in existing_points:
            if not isinstance(point, dict):
                continue
            filename = point.get("FileName")
            if isinstance(filename, str):
                previous_points[Path(filename).name.casefold()] = point

    available_points = []
    for point in pairing_data.get("shoot_points", []):
        if not isinstance(point, dict):
            continue
        vis_data = point.get("VIS")
        nir_data = point.get("NIR")
        if not isinstance(vis_data, dict) or not isinstance(nir_data, list):
            continue
        vis_filename = vis_data.get("FileName")
        if not isinstance(vis_filename, str):
            continue
        match = VIS_FILENAME_PATTERN.fullmatch(Path(vis_filename).name)
        if match is None:
            continue

        image_number = match.group(1)
        required_files = [
            multispectral_folder / f"IRD_{image_number}_1.exif",
            *(
                multispectral_folder / f"IRD_{image_number}_{band}.tif"
                for band in range(1, 5)
            ),
        ]
        if not all(path.is_file() for path in required_files):
            continue

        rank_one_nir = next(
            (
                nir
                for nir in nir_data
                if isinstance(nir, dict) and nir.get("rank") == 1
            ),
            None,
        )
        if rank_one_nir is None:
            raise ValueError(
                f"Shoot point {vis_filename} has no rank-1 NIR match."
            )
        try:
            dt = float(rank_one_nir["dt"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Shoot point {vis_filename} has an invalid rank-1 NIR time difference."
            ) from error
        if not math.isfinite(dt):
            raise ValueError(
                f"Shoot point {vis_filename} has a non-finite rank-1 NIR time difference."
            )

        previous_point = previous_points.get(Path(vis_filename).name.casefold(), {})
        failed = previous_point.get("failed", False)
        if not (
            isinstance(failed, bool)
            or isinstance(failed, int) and failed in (0, 1)
        ):
            raise ValueError(
                f"Existing failed status for {vis_filename} must be a boolean or 0/1."
            )
        available_point = dict(previous_point)
        available_point.update(
            {"FileName": vis_filename, "dt": dt, "failed": failed}
        )
        available_points.append(available_point)

    summary = {
        key: value
        for key, value in pairing_data.items()
        if key != "shoot_points"
    }
    summary["shoot_points"] = available_points
    return summary


def write_available_shoot_points(
    pairing_data: dict, multispectral_folder: Path, output_path: Path
) -> Path:
    """Write the Step 4 output inventory used by Step 6."""
    output_path = Path(output_path)
    previous_inventory = None
    if output_path.is_file():
        try:
            previous_inventory = json.loads(output_path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Existing shoot-point inventory is invalid JSON: {output_path}"
            ) from error
        if not isinstance(previous_inventory, dict):
            raise ValueError(
                f"Existing shoot-point inventory must be a JSON object: {output_path}"
            )
    summary = build_available_shoot_points(
        pairing_data,
        multispectral_folder,
        previous_inventory=previous_inventory,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    print(
        f"Wrote {len(summary['shoot_points'])} available shoot points "
        f"to {output_path}."
    )
    return output_path


def save_angle_analysis_plots(
    all_points: list[dict], mission_folder: Path, results_folder: Path
) -> list[Path]:
    """Save the angle analysis figures (whole mission) in FlightAnalytics.

    Theoretical angles come from every shoot point of the mission; coarse angles come
    from the motion models already computed in ImgIRdrone (any earlier run included).
    """
    from utils.angles_plots import ANGLES, save_angle_analysis

    times, heights, kept = [], [], []
    theoretical = {name: [] for name in ANGLES}
    coarse_times = []
    coarse = {name: [] for name in ANGLES}
    for index, point in enumerate(all_points):
        nir_data = next((n for n in point["NIR"] if n.get("rank") == 1), None)
        angles = (
            compute_theoretical_ir2vi_angles(point["VIS"], nir_data)
            if nir_data is not None
            else None
        )
        if angles is None:
            continue
        vis = point["VIS"]
        time = float(vis["RelativeTimeLine"])
        times.append(time)
        kept.append(index)
        heights.append(
            float(vis["DroneAltitudeSeaLevel"]) - float(vis["GroundAltitude"])
        )
        for name, value in zip(ANGLES, angles):
            theoretical[name].append(value)
        model_path = Path(results_folder) / (
            f"VIS_{Path(vis['FileName']).stem.removeprefix('VIS_')}_motion_model.npy"
        )
        if model_path.is_file():
            model = np.load(model_path, allow_pickle=True).item()
            coarse_times.append(time)
            for name in ANGLES:
                coarse[name].append(float(model[name]))
    if len(times) < 2:
        raise ValueError("Not enough shoot points with interpolated NIR data.")
    analysis_mask, mask_label = _fly_phase_mask(all_points, mission_folder, kept, heights)
    return save_angle_analysis(
        times,
        theoretical,
        analysis_mask,
        coarse_times,
        coarse,
        float(np.median(np.diff(times))),
        f"Mission {Path(mission_folder).name} - {len(times)} shoot points, "
        f"{len(coarse_times)} aligned",
        Path(mission_folder) / "FlightAnalytics",
        mask_label,
    )


def _fly_phase_mask(all_points, mission_folder, kept, heights):
    """Flag the kept shoot points belonging to the Step 2 FLY phase.

    Falls back to a height threshold when the Step 2 selection is unavailable.
    """
    transfer_file = (
        Path(mission_folder) / "AerialPhotography" / "VIS" / "transfer_info_VIS_dng.json"
    )
    try:
        with transfer_file.open("r", encoding="utf-8") as file:
            fly_files = {
                Path(name).name.casefold()
                for name in json.load(file)["fly"]["listCopiedImages"]
            }
        mask = [
            Path(all_points[index]["VIS"]["FileName"]).name.casefold() in fly_files
            for index in kept
        ]
        if sum(mask) >= 16:
            return mask, "fly phase"
    except (OSError, KeyError, TypeError, ValueError):
        pass
    mask = [height >= 10.0 for height in heights]
    return (mask if sum(mask) >= 16 else [True] * len(mask)), "height >= 10 m"


def report_angle_analysis(all_points, mission_folder, results_folder) -> None:
    try:
        for path in save_angle_analysis_plots(all_points, mission_folder, results_folder):
            print(f"Saved angle analysis plot: {path}")
    except Exception as error:
        print(f"Could not save the angle analysis plots: {error}")

def image_path(entry: dict, mission: Path, band: str) -> Path:
    """Image of a shoot point entry: its recorded Directory, or the mission's
    AerialPhotography/<band> folder when that one does not exist (mission folder
    renamed or moved since Step 3, or a path ExifTool wrote with '?' for the
    accented letters)."""
    recorded = Path(entry["Directory"]) / entry["FileName"]
    if recorded.exists():
        return recorded
    local = Path(mission) / "AerialPhotography" / band / entry["FileName"]
    return local if local.exists() else recorded


def run_postprocessing(
    preprocessed_folder: Path,
    start_image_number: int = None,
    end_image_number: int = None,
    include_ndvi: bool = False,
    include_nir: bool = False,
    alignment_modes: tuple[str, ...] = ("local",),
    max_time_difference_s: float = 0.5,
    progress_callback=None,
    max_workers: int = None,
     best_mapping_overlap: float = None,
    image_numbers=None,
    output_folder: str = "ImgIRdrone",
    analyze_angles: bool = True,
    calibration_selection: bool = False,
    ):
    """``max_workers``: alignment worker processes; ``None`` picks it from cores and RAM.
    ``image_numbers``: align only these VIS image numbers (the review aligns a point
    Step 4 left out); the shoot points already aligned stay in the inventory.
    ``best_mapping_overlap``: align only the images the map needs (footprint overlap
    0.5 to 0.95 between successive ones); ``None`` or 0: every synchronized image."""
    if max_workers is None:
        max_workers = automatic_registration.available_alignment_workers()
    json_file = preprocessed_folder / "AerialPhotography" / "shoot_points.json"
    assert json_file.exists(), f"JSON file does not exist: {json_file}"
    with open(json_file, "r") as f:
        shoot_points = json.load(f)
    paired_points = shoot_points["shoot_points"]
    paired_points = filter_shoot_points_by_image_number(
        paired_points, start_image_number, end_image_number
    )
    if image_numbers:
        wanted = {int(n) for n in image_numbers}
        paired_points = [
            point for point in paired_points
            if int(VIS_FILENAME_PATTERN.fullmatch(Path(point["VIS"]["FileName"]).name).group(1)) in wanted
        ]
    selected_point_count = len(paired_points)
    flight_points = paired_points

    if calibration_selection:
        paired_points, effective_threshold = (
            select_calibration_shoot_points(
                paired_points,
                min_points=2,
                max_points=5,
                initial_threshold_s=0.5,
                max_threshold_s=6.0,
            )
        )

        threshold_text = (
            f"{effective_threshold:.3f} s"
            if effective_threshold is not None
            else "none"
        )

        print(
            f"Radiometric calibration selection: retained "
            f"{len(paired_points)} of {selected_point_count} "
            f"shoot points (effective |dt| threshold: "
            f"{threshold_text})."
        )

    else:
        paired_points = filter_shoot_points_by_time_difference(
            paired_points, max_time_difference_s
        )
        print(
            f"Temporal filter: retained {len(paired_points)} of "
            f"{selected_point_count} shoot points (|VIS/NIR rank-1 "
            f"time difference| < {max_time_difference_s:.1f} s)."
        )

    if best_mapping_overlap:
        synchronized_count = len(paired_points)
        overlap = best_mapping.clamp_overlap(best_mapping_overlap)
        paired_points = filter_shoot_points_best_mapping(
            flight_points,
            paired_points,
            overlap,
            best_mapping.mission_fov(preprocessed_folder),
        )
        print(
            f"Best mapping: retained {len(paired_points)} of {synchronized_count} "
            f"shoot points ({overlap:.0%} overlap between successive images)."
        )
    if not paired_points:
        raise ValueError(
            "No shoot points satisfy the selected maximum VIS/NIR time difference."
        )
    if progress_callback is not None:
        progress_callback(0, len(paired_points), "")
    shoot_point_list = []

    for point in paired_points:
        vis_data = point["VIS"]
        nir_data = next((nir for nir in point["NIR"] if nir["rank"] == 1), None)

        # Enhanced initialization of ShootPoint to include more metadata
        if nir_data:
            shoot_point = ShootPoint(
                # the point is named by its VIS image number (VIS_0161.dng -> 161), the
                # number the user sees everywhere, not its 0-based place in the VIS folder
                numero=_vis_number(vis_data),
                nameVis=vis_data["FileName"],
                nameNir=nir_data["FileName"],
                visDate=vis_data["DateTimeOriginal"],
                nirDate=nir_data["DateTimeOriginal"],
                timeLine=vis_data["RelativeTimeLine"],
                timeDeviation=nir_data["dt"],
            )

            # Populate additional attributes
            shoot_point.gpsLat = vis_data.get("DroneLatitude", 0.0)
            shoot_point.gpsLon = vis_data.get("DroneLongitude", 0.0)
            shoot_point.altGround = vis_data.get("GroundAltitude", 0.0)
            shoot_point.altGeo = vis_data.get("DroneAltitudeSeaLevel", 0.0)
            shoot_point.altTakeOff = vis_data.get("DroneAltitudeGround", 0.0)
            shoot_point.yawDrone = float(
                str(vis_data.get("FlightYawDegree", 0.0)).replace("+", "")
            )
            shoot_point.pitchDrone = vis_data.get("FlightPitchDegree", 0.0)
            shoot_point.rollDrone = float(
                str(vis_data.get("FlightRollDegree", "0")).replace("+", "")
            )

            theoretical_angles = compute_theoretical_ir2vi_angles(vis_data, nir_data)
            if theoretical_angles is not None:
                (
                    shoot_point.yawIR2VI,
                    shoot_point.pitchIR2VI,
                    shoot_point.rollIR2VI,
                ) = theoretical_angles

            # Correctly set VisDirectory and NirDirectory for ShootPoint
            shoot_point.VisDirectory = vis_data["Directory"]
            shoot_point.NirDirectory = nir_data["Directory"]

            # Update keys in ShootPoint to match the expected structure
            shoot_point.gpsUTM_X = vis_data.get("UTM_x", 0.0)
            shoot_point.gpsUTM_Y = vis_data.get("UTM_y", 0.0)
            shoot_point.gpsUTM_Zone = vis_data.get("UTM_zone", 0)
            shoot_point.bestSynchro = nir_data.get("BestSynchro", 0)
            shoot_point.bestMapping = nir_data.get("BestMapping", 0)

            shoot_point_list.append(shoot_point)

    print(f"Generated {len(shoot_point_list)} ShootPoint objects.")

    if analyze_angles:
        report_angle_analysis(
            shoot_points["shoot_points"],
            preprocessed_folder,
            preprocessed_folder / "ImgIRdrone",
        )

    # Dynamically derive paths from paired_points
    matched_paths = [
        (
            image_path(point["VIS"], preprocessed_folder, "VIS"),
            image_path(nir, preprocessed_folder, "NIR"),
        )
        for point in paired_points
        for nir in point["NIR"]
        if nir["rank"] == 1
    ]
    redo_nir_candidates = [
        [
            (
                image_path(nir, preprocessed_folder, "NIR"),
                nir["rank"],
            )
            for nir in sorted(
                (
                    candidate
                    for candidate in point["NIR"]
                    if isinstance(candidate, dict)
                    and isinstance(candidate.get("rank"), (int, float))
                    and not isinstance(candidate.get("rank"), bool)
                    and isinstance(candidate.get("FileName"), str)
                    and isinstance(candidate.get("Directory"), str)
                ),
                key=lambda candidate: candidate["rank"],
            )
        ]
        for point in paired_points
    ]
    # Define required variables
    out_dir = preprocessed_folder / output_folder
    traces = build_output_traces(include_nir, include_ndvi)
    skip = False
    # Call automatic_registration.process_raw_pairs
    create_odm_folder(
        preprocessed_folder,
        multispectral_modality="MULTI",
        extra_options=["--skip-band-alignment"],
        create_images_directory=False,
    )
    multispectral_folder = out_dir / "imgMultispectral"
    multispectral_folder.mkdir(parents=True, exist_ok=True)
    paired_points_by_filename = {
        point["VIS"]["FileName"]: point for point in paired_points
    }

    def on_image_processed(current: int, total: int, vis_filename: str) -> None:
        try:
            point = paired_points_by_filename[vis_filename]
        except KeyError as error:
            raise ValueError(
                f"Progress callback returned an unknown VIS image: {vis_filename}"
            ) from error
        vis_data = point["VIS"]
        image_number = Path(vis_filename).stem.removeprefix("VIS_")
        band_one = multispectral_folder / f"IRD_{image_number}_1.tif"
        if not band_one.is_file():
            raise FileNotFoundError(
                f"Expected multispectral band TIFF was not created: {band_one}"
            )
        sidecar = write_multispectral_exif(band_one, vis_data)
        print(f"Wrote georeferencing metadata: {sidecar}")
        if progress_callback is not None:
            progress_callback(current, total, vis_filename)

    automatic_registration.process_raw_pairs(
        matched_paths,
        out_dir=out_dir,
        crop=CROP,
        listPts=shoot_point_list,
        option_alti="sealevel",  # Example altitude option
        clean_proxy=False,  # Example clean_proxy value
        multispectral_folder=multispectral_folder,
        traces=traces,
        alignment_modes=alignment_modes,
        redo_nir_candidates=redo_nir_candidates,
        skip=skip,
        progress_callback=on_image_processed,
        max_workers=max_workers,
        # debug=True
    )

    if analyze_angles:
        report_angle_analysis(
            shoot_points["shoot_points"],
            preprocessed_folder,
            out_dir,
        )

    write_available_shoot_points(
        shoot_points,
        multispectral_folder,
        out_dir / "shoot_points.json",
    )


# ------------------------------------------------------------------------------------------------
#  Visible only missions (mission_type.VISIBLE): the visible images are developed, not aligned
# ------------------------------------------------------------------------------------------------
def build_developed_shoot_points(
    shoot_points_data: dict,
    multispectral_folder: Path,
    previous_inventory: dict = None,
) -> dict:
    """Step 4 inventory of a visible only mission: the shoot points whose three
    bands (IRD_XXXX_{1,2,3}.tif) and side car are written. Same entries as the
    multispectral inventory ({"FileName", "dt", "failed"}), dt 0: nothing to synchronise."""
    bands = len(mission_type.BAND_NAMES[mission_type.VISIBLE])
    previous_points = {}
    for point in (previous_inventory or {}).get("shoot_points") or []:
        if isinstance(point, dict) and isinstance(point.get("FileName"), str):
            previous_points[Path(point["FileName"]).name.casefold()] = point
    developed = []
    for point in shoot_points_data.get("shoot_points", []):
        vis_data = point.get("VIS") if isinstance(point, dict) else None
        filename = vis_data.get("FileName") if isinstance(vis_data, dict) else None
        match = VIS_FILENAME_PATTERN.fullmatch(Path(filename).name) if isinstance(filename, str) else None
        if match is None:
            continue
        number = match.group(1)
        required = [multispectral_folder / f"IRD_{number}_1.exif",
                    *(multispectral_folder / f"IRD_{number}_{band}.tif" for band in range(1, bands + 1))]
        if not all(path.is_file() for path in required):
            continue
        entry = dict(previous_points.get(Path(filename).name.casefold(), {}))
        entry.update({"FileName": filename, "dt": 0.0, "failed": bool(entry.get("failed", False))})
        developed.append(entry)
    summary = {key: value for key, value in shoot_points_data.items() if key != "shoot_points"}
    summary["shoot_points"] = developed
    return summary


def run_visible_postprocessing(
    mission_folder: Path,
    start_image_number: int = None,
    end_image_number: int = None,
    progress_callback=None,
    max_workers: int = 1,
    best_mapping_overlap: float = None,
    image_numbers=None,
):
    """Step 4 of a visible only mission: develop the visible images of the range
    (or the best mapping selection, or ``image_numbers``) for the review and the
    map, then write ImgIRdrone/shoot_points.json."""
    mission_folder = Path(mission_folder)
    json_file = mission_folder / "AerialPhotography" / "shoot_points.json"
    if not json_file.is_file():
        raise FileNotFoundError(f"Visible shoot points not found (Step 2): {json_file}")
    shoot_points = json.loads(json_file.read_text(encoding="utf-8"))
    points = filter_shoot_points_by_image_number(
        shoot_points["shoot_points"], start_image_number, end_image_number)
    if image_numbers:
        wanted = {int(n) for n in image_numbers}
        points = [point for point in points if _vis_number(point["VIS"]) in wanted]
    if best_mapping_overlap:
        count = len(points)
        overlap = best_mapping.clamp_overlap(best_mapping_overlap)
        points = best_mapping.select_shoot_points(points, overlap, best_mapping.mission_fov(mission_folder))
        print(f"Best mapping: retained {len(points)} of {count} shoot points "
              f"({overlap:.0%} overlap between successive images).")
    if not points:
        raise ValueError("No visible image to develop in the selected range.")
    out_dir = mission_folder / "ImgIRdrone"
    multispectral_folder = out_dir / "imgMultispectral"
    multispectral_folder.mkdir(parents=True, exist_ok=True)
    create_odm_folder(mission_folder, multispectral_modality="MULTI",
                      extra_options=["--skip-band-alignment"], create_images_directory=False)
    if progress_callback is not None:
        progress_callback(0, len(points), "")
    by_name = {point["VIS"]["FileName"]: point for point in points}

    def on_image_developed(current: int, total: int, vis_filename: str) -> None:
        vis_data = by_name[vis_filename]["VIS"]
        band_one = multispectral_folder / f"IRD_{Path(vis_filename).stem.removeprefix('VIS_')}_1.tif"
        if not band_one.is_file():
            raise FileNotFoundError(f"Expected band TIFF was not created: {band_one}")
        print(f"Wrote georeferencing metadata: {write_multispectral_exif(band_one, vis_data)}")
        if progress_callback is not None:
            progress_callback(current, total, vis_filename)

    altitudes = [SimpleNamespace(altGeo=point["VIS"].get("DroneAltitudeSeaLevel", 0.0),
                                 altGround=point["VIS"].get("GroundAltitude", 0.0),
                                 altTakeOff=point["VIS"].get("DroneAltitudeGround", 0.0))
                 for point in points]
    automatic_registration.develop_visible_images(
        [image_path(point["VIS"], mission_folder, "VIS") for point in points],
        out_dir, multispectral_folder, crop=CROP, listPts=altitudes, option_alti="sealevel",
        progress_callback=on_image_developed, max_workers=max_workers)
    inventory_path = out_dir / "shoot_points.json"
    previous = None
    if inventory_path.is_file():
        previous = json.loads(inventory_path.read_text(encoding="utf-8-sig"))
    summary = build_developed_shoot_points(shoot_points, multispectral_folder, previous)
    temporary = inventory_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(inventory_path)
    print(f"Wrote {len(summary['shoot_points'])} developed shoot points to {inventory_path}.")
    return inventory_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run post-processing after preprocessing."
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="preprocessed_folder",
        required=True,
        help="Path to the folder containing preprocessed data.",
    )
    parser.add_argument(
        "--start-image-number",
        dest="start_image_number",
        type=int,
        default=None,
        help="First VIS image number to process (inclusive).",
    )
    parser.add_argument(
        "--end-image-number",
        dest="end_image_number",
        type=int,
        default=None,
        help="Last VIS image number to process (inclusive).",
    )
    parser.add_argument(
        "--ndvi",
        action="store_true",
        help="Generate NDVI images in addition to the default image traces.",
    )
    parser.add_argument(
        "--nir",
        action="store_true",
        help="Generate NIR JPEG images in addition to the default VIS and VIR traces.",
    )
    parser.add_argument(
        "--alignment-modes",
        nargs="+",
        choices=("local", "global"),
        default=("local",),
        help="Alignment modes for generated NIR, VIR, and NDVI images.",
    )
    parser.add_argument(
        "--max-time-difference",
        dest="max_time_difference_s",
        type=float,
        default=0.5,
        help="Maximum absolute VIS/NIR rank-1 time difference in seconds (0.1 to 6.0).",
    )
    parser.add_argument(
        "--best-mapping-overlap",
        dest="best_mapping_overlap",
        type=float,
        default=0.0,
        help=(
            "Align only the images the map needs: footprint overlap between successive "
            "images, 50 to 95 (percent) or 0.5 to 0.95. 0 (default): every image."
        ),
    )
    parser.add_argument(
        "--image-numbers",
        dest="image_numbers",
        type=int,
        nargs="+",
        default=None,
        help="Align only these VIS image numbers (others already aligned are kept).",
    )
    parser.add_argument(
        "--output-folder",
        dest="output_folder",
        type=str,
        default="ImgIRdrone",
        help="Output folder relative to the mission folder.",
    )
    parser.add_argument(
        "--calibration-selection",
        action="store_true",
        help="Select synchronization images for radiometric calibration.",
    )
    parser.add_argument(
        "--workers",
        dest="workers",
        type=int,
        default=0,
        help=(
            "Number of alignment worker processes. 0 (default) picks it from the "
            "physical cores and the available RAM; 1 is the safe sequential mode."
        ),
    )
    parser.add_argument(
        "--log-level",
        dest="log_level",
        choices=("warning", "info", "debug"),
        default="warning",
        help="Console detail: warning (problems only), info (steps), debug (timings).",
    )
    parser.add_argument(
        "--visible-only",
        dest="visible_only",
        action="store_true",
        help="Visible only mission: develop the visible images (no infrared, no alignment). "
             "Implied when the mission is a visible only mission.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Emit machine-readable progress updates for the interactive UI.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
    if args.workers < 0:
        parser.error("--workers must be 0 (automatic) or a positive integer.")
    worker_count_setting = (
        args.workers or automatic_registration.available_alignment_workers()
    )
    for line in worker_count_report(worker_count_setting):
        print(line, flush=True)

    progress_started_at = time.monotonic()

    def report_progress(current: int, total: int, vis_filename: str) -> None:
        elapsed = time.monotonic() - progress_started_at
        worker_count = min(worker_count_setting, total)
        eta = -1.0
        if current == total:
            eta = 0.0
        elif current > 0 and current % worker_count == 0:
            eta = elapsed * (total - current) / current
        print(
            f"STEP4_PROGRESS {current} {total} {vis_filename or '-'} "
            f"{elapsed:.1f} {eta:.1f}".rstrip(),
            flush=True,
        )

    preprocessed_folder = Path(args.preprocessed_folder)
    assert (
        preprocessed_folder.exists()
    ), f"Mission folder does not exist: {preprocessed_folder}"

    if args.visible_only or mission_type.is_visible(preprocessed_folder):
        run_visible_postprocessing(
            preprocessed_folder,
            start_image_number=args.start_image_number,
            end_image_number=args.end_image_number,
            progress_callback=report_progress if args.progress else None,
            max_workers=worker_count_setting,
            best_mapping_overlap=args.best_mapping_overlap or None,
            image_numbers=args.image_numbers,
        )
        sys.exit(0)
    run_postprocessing(
        preprocessed_folder,
        start_image_number=args.start_image_number,
        end_image_number=args.end_image_number,
        include_ndvi=args.ndvi,
        include_nir=args.nir,
        alignment_modes=tuple(args.alignment_modes),
        max_time_difference_s=args.max_time_difference_s,
        progress_callback=report_progress if args.progress else None,
        max_workers=worker_count_setting,
        best_mapping_overlap=args.best_mapping_overlap or None,
        image_numbers=args.image_numbers,
        output_folder=args.output_folder,
        calibration_selection=args.calibration_selection,
    )

