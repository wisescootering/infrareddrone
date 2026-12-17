import irdrone.utils as ut
import irdrone.process as pr
from registration.warp_flow import warp
import numpy as np
import logging
import os.path as osp
import registration.rigid as rigid
from irdrone.semi_auto_registration import manual_warp, ManualAlignment, Transparency, Absgrad
import contextlib
import io
import os
import sys
import time
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import interactive.imagepipe as ipipe
import cv2
import argparse
import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from copy import deepcopy
import config
from config import CROP
from alignment_workers import (  # noqa: F401 (re-exported)
    available_alignment_workers, clamp_workers, rawtherapee_threads_per_worker, threads_per_worker,
)
from manual_redo_archives import (  # noqa: F401 (re-exported)
    _manual_redo_result_names,
    finalize_manual_redo_archives,
    prepare_manual_redo_archives,
    restore_manual_redo_originals,
)
from registration.pyramid_wrapper import pyramid_reduce
try:
    conda_env_name = os.environ['CONDA_DEFAULT_ENV']
except:
    conda_env_name = None  # not running in conda (e.g. uv/venv): no activate line in the generated .bat
exif_dict_minimal = np.load(osp.join(osp.dirname(__file__), "utils", "minimum_exif_dji.npy"), allow_pickle=True).item()
TRACES = ["vis", "nir", "vir", "ndvi"]
VIS, NIR, VIR, NDVI = TRACES

def colorMapNDVI():
    #  définition de la palette des couleurs pour l'indice NDVI à partir de couleurs prédéfinies
    #  voir les couleurs par exemple ici   http://xymaths.free.fr/Informatique-Programmation/Couleurs/Liste.php
    colors = ["black",
              "dimgray",
              "lightgray",
              "burlywood",
              "lawngreen",
              "lightseagreen",
              "forestgreen",
              "lightgray"
              ]
    #   répartition des plages de couleurs  (entre 0 et 1)
    nodes = [0.0,
             35. / 100,
             45. / 100,
             51. / 100,
             60. / 100,
             65. / 100,
             75. / 100,
             1.0
             ]
    myColorMap = LinearSegmentedColormap.from_list("mapNDVI", list(zip(nodes, colors)))

    # Autre possibilité: egale répartition entre les couleurs
    # myColorMap = LinearSegmentedColormap.from_list("mapNDVI", colors)  #

    return myColorMap


def vegetation_index(vis, nir, alpha):
    """NDVI image in [-1, 1] from the visible (its red channel) and the aligned
    infrared, both brought to the same mean; ``alpha`` weights the infrared."""
    red = vis[:, :, 0]
    nir_mono = np.mean(nir, axis=-1)
    nir_mono *= 0.5/np.mean(nir_mono)  # @TODO: correctly expose the NIR channel
    nir_mono = (1+alpha)*nir_mono*0.5/np.average(nir_mono)
    red = red*0.5/np.average(red)
    ndvi = ((nir_mono - red)/(nir_mono + red)) # @TODO: enhance final constrast here
    return ndvi


class VegetationIndex(ipipe.ProcessBlock):
    """
    """
    def apply(self, vis, nir, alpha, **kwargs):
        return vegetation_index(vis, nir, alpha)


NDVI_ALPHA = -0.1


def ndvi(vis_img, nir_img, out_path=None, exif=None, gps=None, image_in=None):
    if out_path is not None:
        # Written directly: the same index and the same colours as the image
        # pipe below (kept for the window), without its float64 copies of the
        # full resolution images.
        plt.imsave(out_path, vegetation_index(vis_img, nir_img, NDVI_ALPHA),
                   vmin=-1., vmax=1., cmap=colorMapNDVI())
        if image_in is not None:
            pr.copy_metadata(image_in, out_path)
        return
    ndvi = VegetationIndex("NDVI", vrange=[(-1., 1., 0)], inputs=[1, 2], outputs=[0,], )
    ipi = ipipe.ImagePipe(
        [vis_img, nir_img],
        sliders=[ndvi],
        floatpipe=True
    )
    ipi.floatColorBar(maxColorBar=1., minColorBar=-1, colorBar=colorMapNDVI())
    ipi.gui()


def vir(vis_img, nir_img, out_path=None, exif=None, gps=None, image_in=None):
    vir = vis_img.copy()
    vir[:, :, 0] = np.mean(nir_img, axis=-1)
    vir[:, :, 0] *= 0.5/np.mean(vir[:, :, 0]) # @TODO: correctly expose the NIR channel
    vir[:, :, 1] = vis_img[:, :, 0]
    vir[:, :, 2] = vis_img[:, :, 1]
    if out_path is None:
        pr.Image(vir).show()
    else:
        if out_path.lower().endswith("tif"):
            pr.Image(vir).save(out_path, exif=exif, gps=gps)
        else:
            recontrasted_image = ut.contrast_stretching_8bit(vir.clip(0., 1.))[0]
            im = pr.Image(recontrasted_image)
            im.path = image_in
            im.save(out_path, exif=exif, gps=gps)
            # pr.Image((vir*255).clip(0, 255).astype(np.uint8)).save(out_path)


def user_assisted_manual_alignment(ref, mov, cals, yaw=0, pitch=0, roll=0):
    ROTATE = "Rotate"
    rotate3d = ManualAlignment(
        ROTATE,
        slidersName=["YAW [Horizontal]", "PITCH [Vertical]", "ROLL"],
        inputs=[1, 2],
        outputs=[0],
        vrange=[
            (-30., 30, yaw), (-30., 30, pitch), (-5., 5, roll)
        ]
    )
    rotate3d.set_movingcalib(cals["movingcalib"])
    rotate3d.set_refcalib(cals["refcalib"])
    alpha = Transparency("Alpha", inputs=[0, 1], vrange=(-1., 1., -0.75))
    alpha.rectangle_opacity = 0.65  # NIR rectangle slightly transparent over the VIS image
    absgrad_viz = Absgrad("Absgrad visualize", inputs=[0, 1], outputs=[0, 1], vrange=(0, 1, 0.3))
    ipi = ipipe.ImagePipe(
        [ref, mov],
        rescale=None,
        sliders=[
            rotate3d,
            absgrad_viz,
            alpha
        ]
    )
    # The five sliders only need the lowest ~20% of the window: leave the rest to the image
    ipi.bottom_margin = 0.2
    ipi.top_margin = 0.99
    ipi.gui()
    return rotate3d.alignment_parameters


def coarse_alignment(ref_full, mov_full, cals, yaw_main, pitch_main, roll_main, extension=1.4,
                     debug_dir=None, debug=False):
    ts_start_coarse_search = time.perf_counter()
    ds = 32
    # -------------------------------------------------------------- Full res : Undistort NIR fisheye with a larger FOV
    mov_w_full = manual_warp(
        ref_full, mov_full,
        yaw_main, pitch_main, roll_main,
        refcalib=cals["refcalib"], movingcalib=cals["movingcalib"],
        refinement_homography=None,
        bigger_size_factor=extension,
    )
    # ------------------------------------------------------------------------------------ Multi-spectral representation
    # @TODO : REFACTOR! This is exactly the same kind of data preparation for pyramidal search
    msr_mode = rigid.LAPLACIAN_ENERGIES
    # @TODO : Fix Gaussian
    msr_ref_full = rigid.multispectral_representation(ref_full, mode=msr_mode, sigma_gaussian=3.).astype(np.float32)
    # @TODO: re-use MSR of full res!
    msr_mov_full = rigid.multispectral_representation(mov_w_full, mode=msr_mode, sigma_gaussian=1.).astype(np.float32)
    msr_ref = pyramid_reduce(msr_ref_full, downscale=ds)
    msr_mov = pyramid_reduce(msr_mov_full, downscale=ds)
    pad_y = (msr_mov.shape[0]-msr_ref.shape[0])//2
    pad_x = (msr_mov.shape[1]-msr_ref.shape[1])//2
    align_config = rigid.AlignmentConfig(num_patches=1, search_size=pad_x, mode=msr_mode)
    padded_ref = np.zeros_like(msr_mov)
    padded_ref[pad_y:pad_y+msr_ref.shape[0], pad_x:pad_x+msr_ref.shape[1], :] = msr_ref
    # pr.Image(rigid.viz_msr(mov_w, None)).save(osp.join(debug_dir, "_LOWRES_MOV_INIT.jpg"))
    if debug_dir is not None:
        pr.Image(rigid.viz_msr(msr_mov, align_config.mode)).save(osp.join(debug_dir, "_PADDED_LOWRES_MOV_MSR.jpg"))
        pr.Image(rigid.viz_msr(padded_ref, align_config.mode)).save(osp.join(debug_dir, "_PADDED_LOWRES_MSR_REF.jpg"))
    cost_dict = rigid.compute_cost_surfaces_with_traces(
        msr_mov, padded_ref,
        debug=debug, debug_dir=debug_dir,
        prefix="Full Search", suffix="",
        align_config=align_config,
        forced_debug_dir=debug_dir,
    )
    focal = cals["refcalib"]["mtx"][0, 0].copy()
    try:
        translation = -ds*rigid.minimum_cost_max_hessian(cost_dict["costs"][0,0, :, :, :], debug=debug)
    except:
        logging.warning("Max of Hessian failed!")  # @ TODO: handle the case of argmax close to the edge!
        trans, _, _ = rigid.minimum_cost(cost_dict["costs"][0, 0, :, :, :])
        translation = -ds*trans
    yaw_refine = np.rad2deg(np.arctan(translation[0]/focal))
    pitch_refine = np.rad2deg(np.arctan(translation[1]/focal))
    print("2D translation {}".format(translation, ))
    ts_end_coarse_search = time.perf_counter()
    logging.info("{:.2f}s elapsed in coarse search".format(ts_end_coarse_search - ts_start_coarse_search))
    ts_start_warp = time.perf_counter()
    if debug_dir is not None and debug:
        mov_wr = manual_warp(
            msr_ref, cv2.resize(mov_full, (mov_full.shape[1]//ds, mov_full.shape[0]//ds)),
            yaw_main + yaw_refine, pitch_main + pitch_refine, roll_main,
            refcalib=cals["refcalib"], movingcalib=cals["movingcalib"],
            geometric_scale=1/ds, refinement_homography=None,
            )
        pr.Image(rigid.viz_msr(mov_wr, None)).save(osp.join(debug_dir, "_LOWRES_REGISTERED.jpg"))
        pr.Image(rigid.viz_msr(cv2.resize(ref_full, (ref_full.shape[1]//ds, ref_full.shape[0]//ds)), None)).save(
            osp.join(debug_dir, "_LOWRES_REF.jpg"))
    mov_wr_fullres = manual_warp(
        ref_full, mov_full,
        yaw_main + yaw_refine, pitch_main + pitch_refine, roll_main,
        refcalib=cals["refcalib"], movingcalib=cals["movingcalib"],
        geometric_scale=None, refinement_homography=None,
    )
    ts_end_warp = time.perf_counter()
    logging.info("{:.2f}s elapsed in warping from coarse search".format(ts_end_warp - ts_start_warp))
    if debug_dir is not None:
        pr.Image(ref_full).save(osp.join(debug_dir, "FULLRES_REF.jpg"))
        pr.Image(mov_wr_fullres).save(osp.join(debug_dir, "FULLRES_REGISTERED_COARSE.jpg"))
    return mov_wr_fullres, dict(yaw=yaw_main + yaw_refine, pitch=pitch_main + pitch_refine, roll=roll_main)


def report_stage(name):
    """Stage of a manual redo for the wizard (it shows the progress): load,
    manual (the slider window is open), compute, write."""
    print(f"IRDRONE_STAGE {name}", flush=True)


def align_raw(vis_path, nir_path, cals_dict, debug_dir=None, debug=False, extension=1.4, manual=True, init_angles=[0., 0., 0.], motion_model_file = None,
              manual_window=True, alignment_modes=("local", "global")):
    """
    :param vis_path: Path to visible DJI DNG image
    :param nir_path: Path to NIR SJCAM M20 RAW image
    :param cals_dict: Geometric calibration dictionary.
    :param debug_dir: traces folder
    :param extension: extend the FOV of the NIR camera compared to the DJI camera 1.4 by default, 1.75 is ~maximum
    :param manual_window: manual mode only. False: the manual alignment was done beforehand
        (the wizard's alignment window), ``init_angles`` are its result: no slider window.
    :param alignment_modes: aligned infrared images to compute ("local", "global");
        the one not asked for is returned as None (each is a full resolution warp).
    :return:
    """
    cals = deepcopy(cals_dict)
    if debug_dir is not None and not osp.isdir(debug_dir):
        os.mkdir(debug_dir)
    if debug_dir is not None:
        motion_model_file = osp.join(debug_dir, "motion_model")
    ts_start = time.perf_counter()
    if manual:
        report_stage("load")
    vis = pr.Image(vis_path)
    nir = pr.Image(nir_path)
    vis_undist = warp(vis.data, cals["refcalib"], np.eye(3))
    vis_undist = pr.Image(vis_undist)
    vis_undist_lin = warp(vis.lineardata, cals["refcalib"], np.eye(3))
    # distorsion has been compensated on the reference.
    cals_ref = cals["refcalib"]
    cals_ref["dist"] *= 0.
    cals["refcalib"] = cals_ref
    ref_full = vis_undist.data
    mov_full = nir.data
    ts_end_load = time.perf_counter()
    logging.info("{:.2f}s elapsed in loading full resolution RAW".format(ts_end_load - ts_start))
    if motion_model_file is None or not osp.isfile(motion_model_file+".npy"):
        if manual and manual_window:
            report_stage("manual")
            alignment_params = user_assisted_manual_alignment(ref_full, mov_full, cals, init_angles[0], init_angles[1], init_angles[2])
            report_stage("compute")
            yaw_main, pitch_main, roll_main = alignment_params["yaw"], alignment_params["pitch"], alignment_params["roll"]
        else:
            if manual:
                report_stage("compute")
            yaw_main, pitch_main, roll_main = init_angles
        mov_wr_fullres, coarse_rotation_estimation = coarse_alignment(
            ref_full, mov_full, cals,
            yaw_main, pitch_main, roll_main,
            extension=extension,  # FOV extension
            debug_dir=debug_dir, debug=debug
        )
        motion_model = rigid.pyramidal_search(
            ref_full, mov_wr_fullres,
            iterative_scheme=[(16, 2, 4, 8), (16, 2, 5), (4, 3, 5)],
            mode=rigid.LAPLACIAN_ENERGIES, dist=rigid.NTG,
            debug=debug, debug_dir=debug_dir,
            affinity=False,
            sigma_ref=5.,
            sigma_mov=3.
        )
        homog = motion_model.rescale(downscale=1.)
        full_motion_model = coarse_rotation_estimation.copy()
        full_motion_model["homography"] = homog
        full_motion_model["vector_field"] = motion_model.vector_field
        full_motion_model["previous_homography"] = motion_model.previous_model
        if motion_model_file is not None:
            np.save(motion_model_file, full_motion_model, allow_pickle=True)
    else:
        logging.info("Loading motion model!")
        full_motion_model = np.load(motion_model_file+".npy", allow_pickle=True).item()

    if debug_dir is not None:
        mov_w_final_yowo_full = manual_warp(
            ref_full, mov_full,
            full_motion_model["yaw"], full_motion_model["pitch"], full_motion_model["roll"],
            refcalib=cals["refcalib"], movingcalib=cals["movingcalib"],
            geometric_scale=None, refinement_homography=full_motion_model["previous_homography"],
            vector_field=full_motion_model["vector_field"]
        )  # you only warp once!
        pr.Image(mov_w_final_yowo_full).save(osp.join(debug_dir, "FULLRES_REGISTERED_REFINED_WARPED_ONCE_ONLY.jpg"))
    ts_start_yowo = time.perf_counter()
    mov_w_linear_local = mov_w_linear_global = None
    if "local" in alignment_modes:
        mov_w_linear_local = manual_warp(
            ref_full, nir.lineardata,
            full_motion_model["yaw"], full_motion_model["pitch"], full_motion_model["roll"],
            refcalib=cals["refcalib"], movingcalib=cals["movingcalib"],
            geometric_scale=None,
            refinement_homography=full_motion_model["previous_homography"],
            vector_field=full_motion_model["vector_field"]
        )  # you only warp once!

    if "global" in alignment_modes:
        mov_w_linear_global = manual_warp(
            ref_full, nir.lineardata,
            full_motion_model["yaw"], full_motion_model["pitch"], full_motion_model["roll"],
            refcalib=cals["refcalib"], movingcalib=cals["movingcalib"],
            geometric_scale=None,
            refinement_homography=full_motion_model["homography"],
        )  # global warp!
    ts_end = time.perf_counter()
    logging.info("{:.2f}s elapsed in global and local unique warp".format(ts_end - ts_start_yowo))
    logging.info("{:.2f}s elapsed in total alignment".format(ts_end - ts_start))
    full_motion_model["initialization_angles"] = init_angles
    full_motion_model["initialization"] = {"yaw": init_angles[0], "pitch": init_angles[1], "roll": init_angles[2]}
    return vis_undist_lin, mov_w_linear_local, mov_w_linear_global, full_motion_model
    # return ref_full, mov_w_final_yowo_full



def save_readable_motion_model(motion_model, path):
    """Write the human-readable part of a motion model as JSON (angles in degrees)."""
    def to_list(value):
        return np.asarray(value, dtype=float).tolist()

    readable = {
        key: float(motion_model[key]) for key in ("yaw", "pitch", "roll") if key in motion_model
    }
    if "initialization" in motion_model:
        readable["initialization"] = {
            key: float(value) for key, value in motion_model["initialization"].items()
        }
        readable["correction_vs_initialization"] = {
            key: readable[key] - readable["initialization"][key]
            for key in ("yaw", "pitch", "roll")
            if key in readable and key in readable["initialization"]
        }
    for key in ("homography", "previous_homography"):
        if motion_model.get(key) is not None:
            readable[key] = to_list(motion_model[key])
    vector_field = motion_model.get("vector_field")
    if vector_field is not None:
        field = np.asarray(vector_field, dtype=float)
        readable["vector_field_summary"] = {
            "shape": list(field.shape),
            "mean_abs": float(np.abs(field).mean()),
            "max_abs": float(np.abs(field).max()),
        }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(readable, file, indent=2)


# Recovery script written next to each aligned pair, read back by the GUI "Redo".
# Windows: batch file (conda activate + python). Elsewhere: shell script calling
# the current interpreter directly (works with conda, venv or uv alike).
REDO_SCRIPT_SUFFIX = "_REDO.bat" if os.name == "nt" else "_REDO.sh"


def write_manual_bat_redo(
    vis_pth, nir_candidates, debug_bat_pth, out_dir, multispectral_folder=None, angles=None
):
    vis_pth = os.fspath(vis_pth)
    out_dir = os.fspath(out_dir)
    batch = not os.fspath(debug_bat_pth).lower().endswith(".sh")
    comment = "REM " if batch else "# "
    python = "python" if batch else "\"" + sys.executable + "\""
    with open(debug_bat_pth, "w") as fi:
        if not batch:
            fi.write("#!/bin/sh\n")
        fi.write(comment + "Full recovery run: detailed diagnostics and all image traces.\n")
        fi.write(comment + "Keep one command active; uncomment an alternative NIR rank if needed.\n")
        if batch and conda_env_name is not None:
            fi.write("call activate {}\n".format(conda_env_name))
        for id_candidate, (nir_pth, nir_rank) in enumerate(nir_candidates):
            nir_pth = os.fspath(nir_pth)
            cmd = comment if id_candidate > 0 else ""
            cmd += comment + "NIR rank {}: {}\n".format(nir_rank, nir_pth)
            cmd += comment if id_candidate > 0 else ""
            cmd += "{} {} --images {} {} --manual --outdir {} --debug".format(
                python,
                "\""+osp.abspath(__file__)+"\"",
                "\""+vis_pth+"\"", "\""+nir_pth+"\"",
                "\""+out_dir+"\"",
            )
            if multispectral_folder is not None:
                cmd+= " --multispectral-folder "+ "\""+osp.abspath(multispectral_folder)+"\""
            if angles is not None:
                cmd += f" --angles {angles[0]:.3f} {angles[1]:.3f} {angles[2]:.3f}"
            cmd += " --traces {}".format(" ".join(TRACES))
            cmd += " --alignment-modes local global"
            cmd += " --redo"
            cmd+="\n"
            fi.write(cmd)
        if batch:
            fi.write("call deactivate\n")
    if not batch:
        os.chmod(debug_bat_pth, 0o755)

def precompute_review(out_dir, vis_number) -> None:
    """Thumbnail and residual misalignment of a point just written, for the
    review (Step 5): it then opens with every score known instead of measuring
    hundreds of images. Never fails the alignment."""
    try:
        wizard = str(Path(__file__).resolve().parent / "irdrone_wizard")
        if wizard not in sys.path:
            sys.path.append(wizard)
        import shoot_review
        shoot_review.precompute_point(Path(out_dir), int(vis_number))
    except Exception as exc:
        logging.warning(f"Review cache not written for VIS_{vis_number}: {exc}")


def display_encoded(linear_image):
    """The image as the JPEG traces show it: the bands are linear (config.LINEAR_BANDS), the traces keep the
    sRGB encoding they always had (the ArUco detection of Phase 3.4 and ODM read the VIS JPEG)."""
    return pr.linear_to_srgb(linear_image) if config.LINEAR_BANDS else linear_image


def write_neutral_histogram(multispectral_folder, vis_number) -> None:
    """Histogram of the four original bands IRD_XXXX_[1-4].tif just written,
    saved next to them as IRD_XXXX_Neutral.png (same graph as the Radiometric
    and Balanced quadruplets of Step 6). Never fails the alignment."""
    try:
        wizard = str(Path(__file__).resolve().parent / "irdrone_wizard")
        if wizard not in sys.path:
            sys.path.append(wizard)
        import IRD_Interactive_histogram_analysis as histogram_analysis
        folder = Path(multispectral_folder)
        bands = {band: str(folder / f"IRD_{vis_number}_{band}.tif") for band in (1, 2, 3, 4)}
        # the module prints a diagnostic per band: kept out of the Step 4 log
        with contextlib.redirect_stdout(io.StringIO()):
            histogram_analysis.plot_quadruplet_histogram(bands, vis_number, "Neutral", str(folder))
    except Exception as exc:
        logging.warning(f"Neutral histogram not written for IRD_{vis_number}: {exc}")


def shoot_point_gps(vis_pth, point=None, option_alti="takeoff"):
    """GPS of the visible image written in the output images, its altitude
    taken from the shoot point (``option_alti``: geo, ground, sealevel, takeoff).
    point None (e.g. a bare pair): the EXIF altitude is kept."""
    gps_vis = pr.Image(vis_pth).gps
    try:
        if point is None:
            # No point metadata (e.g. a bare pair): keep the EXIF altitude, nothing to substitute
            logging.info(f"No point metadata: keep the EXIF altitude {gps_vis['altitude']} m")
        elif option_alti == 'geo':
            # Substitutes of drone altitude to the takeoff by altitude of ground to sea level
            gps_vis['altitude'] = point.altGeo
            logging.info(f"Use altitude of ground to sea level : {gps_vis['altitude']} m")
        elif option_alti == 'ground':
            #Substitutes of drone altitude to the takeoff by drone altitude to ground.
            gps_vis['altitude'] = point.altGround
            logging.info(f"Use altitude of drone to ground  : {gps_vis['altitude']} m")
        elif option_alti == 'sealevel':
            #Substitutes of drone altitude to the takeoff by drone altitude to ground.
            gps_vis['altitude'] = point.altGeo + point.altGround
            logging.info(f"Use altitude of drone to sea level  : {gps_vis['altitude']} m")
        elif option_alti == 'takeoff':
            # altitude of droe to the takeoff.
            logging.info(f"Use altitude of drone to takeoff  : {gps_vis['altitude']} m")
            gps_vis['altitude'] = point.altTakeOff
    except Exception as exc:
        logging.warning(f"{exc} use altitude drone to takeoff instead: {gps_vis['altitude']} m")
    return gps_vis


def _process_raw_pairs_serial(
        sync_pairs,
        cals=dict(refcalib=ut.cameracalibration(camera="DJI_RAW"), movingcalib=ut.cameracalibration(camera="M20_RAW")),
        extension=1.4,
        debug_folder=None, out_dir=None, manual=False, debug=False,
        crop=None, listPts=None, option_alti='takeoff',
        clean_proxy=False,
        multispectral_folder=None,
        traces=[VIS, NIR, VIR, NDVI],
        angles=None,
        skip=False,
        alignment_modes=("local", "global"),
        redo_nir_candidates=None,
        progress_callback=None,
        manual_window=True,
    ):
    """
    listPts [optional]: contains all metadata & theoretical angles
    manual_window: see align_raw
    """
    # if debug_folder is None:
    #     debug_folder = osp.dirname(sync_pairs[0][0])
    if out_dir is None:
        out_dir = osp.join(osp.dirname(sync_pairs[0][0]), "_RESULTS")
    if not osp.exists(out_dir):
        os.mkdir(out_dir)
    motion_model_list = []
    for index_pair, (vis_pth, nir_pth) in enumerate(sync_pairs):
        vis_pth, nir_pth = str(vis_pth), str(nir_pth)
        if angles is None:
            yaw_init, pitch_init, roll_init = 0., 0., 0.
        else:
            assert len(angles) == 3
            yaw_init, pitch_init, roll_init = angles
        if listPts is not None:
            yaw_init = listPts[index_pair].yawIR2VI
            pitch_init = listPts[index_pair].pitchIR2VI
            roll_init = listPts[index_pair].rollIR2VI
            logging.info(f"INIT ANGLES FROM EXIF: yaw {yaw_init}, pitch {pitch_init}, roll {roll_init}")
        angles = [yaw_init, pitch_init, roll_init]
        # RELOAD PREVIOUSLY COMPUTED MOTION FILE
        motion_model_file = osp.join(out_dir, osp.basename(str(vis_pth)[:-4]) + "_motion_model")
        if not osp.exists(motion_model_file + ".npy"):
            motion_model_file = None
        else:
            logging.info(f"Using cached motion file {motion_model_file}")
            if skip:
                if listPts is not None:
                    motion_model = np.load(motion_model_file+".npy", allow_pickle=True).item()
                    listPts[index_pair].yawCoarseAlign = motion_model["yaw"]
                    listPts[index_pair].pitchCoarseAlign = motion_model["pitch"]
                    listPts[index_pair].rollCoarseAlign = motion_model["roll"]
                    listPts[index_pair].motion_model = motion_model
                logging.info(f"SKIP IMAGE PROCESSING - loaded motion from {motion_model_file}")
                if progress_callback is not None:
                    progress_callback(
                        index_pair + 1,
                        len(sync_pairs),
                        osp.basename(vis_pth),
                    )
                continue
        logging.info("processing {} {}".format(osp.basename(vis_pth), osp.basename(nir_pth)))
        
        # DEBUG FOLDER
        if debug_folder is not None:
            debug_dir = osp.join(debug_folder, osp.basename(vis_pth)[:-4]+"_align_traces" + ("_manual" if manual else ""))
        else:
            debug_dir = None

        # Generate one complete recovery script with rank-1 active by default.
        nir_candidates = (
            redo_nir_candidates[index_pair]
            if redo_nir_candidates is not None
            else [(nir_pth, 1)]
        )
        if not nir_candidates or os.fspath(nir_candidates[0][0]) != nir_pth:
            nir_candidates = [(nir_pth, 1)] + [
                candidate
                for candidate in nir_candidates
                if os.fspath(candidate[0]) != nir_pth
            ]
        write_manual_bat_redo(
            vis_pth,
            nir_candidates,
            osp.join(out_dir, osp.basename(vis_pth[:-4])+REDO_SCRIPT_SUFFIX),
            out_dir,
            multispectral_folder=multispectral_folder,
            angles=angles,
        )


        gps_vis = shoot_point_gps(vis_pth, listPts[index_pair] if listPts is not None else None, option_alti)

        ref_full, aligned_full, align_full_global, motion_model = align_raw(
            vis_pth, nir_pth, cals,
            debug_dir=debug_dir, debug=debug,
            manual=manual,
            extension=extension,
            init_angles=[yaw_init, pitch_init, roll_init],
            motion_model_file=motion_model_file,
            manual_window=manual_window,
            # the multispectral export uses the locally aligned infrared
            alignment_modes=tuple(alignment_modes) + (("local",) if multispectral_folder is not None else ()),
        )
        
        # AGGREGATED RESULTS!
        if manual:
            report_stage("write")
        if crop is not None:
            if aligned_full is not None:
                aligned_full = aligned_full[crop:-crop, crop:-crop, :]
            if align_full_global is not None:
                align_full_global = align_full_global[crop:-crop, crop:-crop, :]
            ref_full = ref_full[crop:-crop, crop:-crop, :]
        # Systematically write motion model!
        if motion_model is not None:
            if motion_model_file is None:
                motion_model_file = osp.join(out_dir, osp.basename(vis_pth[:-4])+"_motion_model")
            np.save(motion_model_file, motion_model, allow_pickle=True)
            save_readable_motion_model(motion_model, str(motion_model_file) + ".json")
        if listPts is not None:
            listPts[index_pair].yawCoarseAlign = motion_model["yaw"]
            listPts[index_pair].pitchCoarseAlign = motion_model["pitch"]
            listPts[index_pair].rollCoarseAlign = motion_model["roll"]
            listPts[index_pair].motion_model = motion_model
        vis_number = Path(vis_pth).stem.removeprefix("VIS_")
        # One ExifTool process writes the metadata of all the images of the point
        with pr.metadata_batch():
            if multispectral_folder is not None:
                #----------------------------------------------------------------------------------------------- MULTISPECTRAL EXPORT
                img = pr.Image(vis_pth)
                ms_img = np.empty((ref_full.shape[0], ref_full.shape[1], 4), dtype=np.float32)
                ms_img[:, :, :3] = ref_full
                ms_img[:, :, 3] = np.average(aligned_full, axis=-1)
                img._data = ms_img
                out_name = f"IRD_{vis_number}"
                img.save_multispectral(Path(multispectral_folder)/out_name)
                #--------------------------------------------------------------------------------------------------------------------
            ref_display = display_encoded(ref_full) if {VIS, NDVI, VIR} & set(traces) else None
            if VIS in traces:
                vis_img = pr.Image(ut.contrast_stretching_8bit(ref_display)[0])
                vis_img.path = vis_pth
                vis_img.save(
                    osp.join(out_dir, f"VIS_{vis_number}.jpg"), gps=gps_vis, exif=exif_dict_minimal)
        
            aligned_images = {
                "local": aligned_full,
                "global": align_full_global,
            }
            for mode in alignment_modes:
                if not {NDVI, VIR, NIR} & set(traces):
                    break
                ali = display_encoded(aligned_images[mode])
                if NDVI in traces:
                    ndvi(ref_display, ali, out_path=osp.join(out_dir, f"NDVI_{vis_number}_{mode}.jpg"),
                        gps=gps_vis, exif=exif_dict_minimal, image_in=vis_pth)
                if VIR in traces:
                    vir(
                        ref_display,
                        ali,
                        out_path=osp.join(out_dir, f"VIR_{vis_number}_{mode}.jpg"),
                        gps=gps_vis,
                        exif=exif_dict_minimal,
                        image_in=vis_pth,
                    )
                if NIR in traces:
                    nir_out = pr.Image(ut.contrast_stretching_8bit(ali)[0])
                    nir_out.path = vis_pth
                    nir_out.save(
                        osp.join(out_dir, f"NIR_{vis_number}_{mode}.jpg"),
                        exif=exif_dict_minimal,
                        gps=gps_vis
                    )
        if multispectral_folder is not None:
            # after the metadata block: ExifTool no longer rewrites the bands
            write_neutral_histogram(multispectral_folder, vis_number)
        if VIR in traces and VIS in traces:
            precompute_review(out_dir, vis_number)
        motion_model_list.append(motion_model)
        if clean_proxy:
            pr.Image(vis_pth).clean_proxy()
            pr.Image(nir_pth).clean_proxy()
        if progress_callback is not None:
            progress_callback(
                index_pair + 1,
                len(sync_pairs),
                osp.basename(vis_pth),
            )
    return motion_model_list


def _initialize_alignment_worker(log_level: int = logging.WARNING, threads: int = 1,
                                 rawtherapee_threads: int = None) -> None:
    # The workers share the cores: 1 thread each when there is a worker per core,
    # more when the memory allows fewer workers than cores.
    cv2.setNumThreads(threads)
    pr.rawtherapee_threads = rawtherapee_threads if rawtherapee_threads is not None else threads
    # Spawned workers (Windows) do not inherit the parent logging configuration.
    logging.basicConfig(level=log_level)
    logging.getLogger().setLevel(log_level)


def _nir_source(task):
    return os.path.normcase(os.path.abspath(task["pair"][1]))


def _run_alignment_tasks(executor, function, tasks, worker_count):
    """Submit the tasks as workers become free and yield ``(task, future)``
    as they complete.

    Two tasks sharing a NIR source (its RawTherapee proxy is written on first
    use) never run together: such a task waits for the other one to finish.
    Unlike fixed batches of ``worker_count`` tasks, a free worker never waits
    for the slowest task of its batch.
    """
    pending = list(tasks)
    running = {}
    while pending or running:
        busy_nir_sources = {_nir_source(task) for task in running.values()}
        for task in list(pending):
            if len(running) >= worker_count:
                break
            nir_source = _nir_source(task)
            if nir_source not in busy_nir_sources:
                running[executor.submit(function, task)] = task
                busy_nir_sources.add(nir_source)
                pending.remove(task)
        done, _ = wait(running, return_when=FIRST_COMPLETED)
        for future in done:
            yield running.pop(future), future


def _process_single_pair_task(task):
    point = task["point"]
    point_list = [point] if point is not None else None
    motion_models = _process_raw_pairs_serial(
        [task["pair"]],
        cals=task["cals"],
        extension=task["extension"],
        debug_folder=task["debug_folder"],
        out_dir=task["out_dir"],
        manual=task["manual"],
        debug=task["debug"],
        crop=task["crop"],
        listPts=point_list,
        option_alti=task["option_alti"],
        clean_proxy=task["clean_proxy"],
        multispectral_folder=task["multispectral_folder"],
        traces=task["traces"],
        angles=task["angles"],
        skip=task["skip"],
        alignment_modes=task["alignment_modes"],
        redo_nir_candidates=[task["redo_nir_candidates"]],
        manual_window=task.get("manual_window", True),
    )
    updated_point = point_list[0] if point_list is not None else None
    return task["index"], task["pair"][0], motion_models, updated_point


def process_raw_pairs(
    sync_pairs,
    cals=dict(refcalib=ut.cameracalibration(camera="DJI_RAW"), movingcalib=ut.cameracalibration(camera="M20_RAW")),
    extension=1.4,
    debug_folder=None,
    out_dir=None,
    manual=False,
    debug=False,
    crop=None,
    listPts=None,
    option_alti="takeoff",
    clean_proxy=False,
    multispectral_folder=None,
    traces=(VIS, NIR, VIR, NDVI),
    angles=None,
    skip=False,
    alignment_modes=("local", "global"),
    redo_nir_candidates=None,
    progress_callback=None,
    max_workers=1,
    manual_window=True,
):
    """Orchestrate independent shoot-point alignment in worker processes.

    manual_window: see align_raw."""
    if not sync_pairs:
        return []
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer.")
    worker_count = min(clamp_workers(max_workers), len(sync_pairs))
    if worker_count == 1:
        print(f"Aligning {len(sync_pairs)} shoot points sequentially (1 worker).")
        return _process_raw_pairs_serial(
            sync_pairs,
            cals=cals,
            extension=extension,
            debug_folder=debug_folder,
            out_dir=out_dir,
            manual=manual,
            debug=debug,
            crop=crop,
            listPts=listPts,
            option_alti=option_alti,
            clean_proxy=clean_proxy,
            multispectral_folder=multispectral_folder,
            traces=traces,
            angles=angles,
            skip=skip,
            alignment_modes=alignment_modes,
            redo_nir_candidates=redo_nir_candidates,
            progress_callback=progress_callback,
            manual_window=manual_window,
        )

    if out_dir is None:
        out_dir = osp.join(osp.dirname(str(sync_pairs[0][0])), "_RESULTS")
    os.makedirs(out_dir, exist_ok=True)
    if debug_folder is not None:
        os.makedirs(debug_folder, exist_ok=True)
    if multispectral_folder is not None:
        os.makedirs(multispectral_folder, exist_ok=True)

    print(
        f"Aligning {len(sync_pairs)} shoot points with "
        f"{worker_count} worker processes."
    )
    tasks = []
    for index, pair in enumerate(sync_pairs):
        nir_candidates = (
            redo_nir_candidates[index]
            if redo_nir_candidates is not None
            else [(pair[1], 1)]
        )
        tasks.append(
            {
                "index": index,
                "pair": (str(pair[0]), str(pair[1])),
                "point": listPts[index] if listPts is not None else None,
                "cals": cals,
                "extension": extension,
                "debug_folder": debug_folder,
                "out_dir": out_dir,
                "manual": manual,
                "manual_window": manual_window,
                "debug": debug,
                "crop": crop,
                "option_alti": option_alti,
                "clean_proxy": clean_proxy,
                "multispectral_folder": multispectral_folder,
                "traces": tuple(traces),
                "angles": angles,
                "skip": skip,
                "alignment_modes": tuple(alignment_modes),
                "redo_nir_candidates": nir_candidates,
            }
        )

    results = [None] * len(tasks)
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_alignment_worker,
        initargs=(logging.getLogger().getEffectiveLevel(), threads_per_worker(worker_count),
                  rawtherapee_threads_per_worker(worker_count)),
    ) as executor:
        completed = 0
        for task, future in _run_alignment_tasks(
            executor, _process_single_pair_task, tasks, worker_count
        ):
            try:
                result = future.result()
            except Exception as exc:
                raise RuntimeError(
                    f"Alignment failed for {osp.basename(task['pair'][0])}."
                ) from exc
            results[result[0]] = result
            completed += 1
            if progress_callback is not None:
                progress_callback(
                    completed,
                    len(tasks),
                    osp.basename(result[1]),
                )

    motion_model_list = []
    for index, (_, _, motion_models, point) in enumerate(results):
        if listPts is not None and point is not None:
            listPts[index] = point
        motion_model_list.extend(motion_models)
    return motion_model_list


# ------------------------------------------------------------------------------------------------
#  Visible only missions: the visible images are developed, not aligned
# ------------------------------------------------------------------------------------------------
VISIBLE_BANDS = (1, 2, 3)     # red, green, blue (save_multispectral band indexes)


def develop_visible(vis_pth, out_dir, multispectral_folder, crop=CROP, point=None, option_alti="sealevel",
                    cals=None):
    """One image of a visible only mission: the DNG developed, its lens distortion
    corrected and cropped exactly as the reference of the multispectral alignment
    (same image size and camera model for OpenDroneMap), written as

        out_dir/VIS_XXXX.jpg                               the review image
        multispectral_folder/IRD_XXXX_{1,2,3}.tif          red, green, blue bands for the map

    with the metadata of the multispectral bands (copied from the DNG)."""
    vis_pth = str(vis_pth)
    if cals is None:
        cals = ut.cameracalibration(camera="DJI_RAW")
    vis = pr.Image(vis_pth)
    ref_full = warp(vis.lineardata, cals, np.eye(3))      # linear (config.LINEAR_BANDS), as align_raw returns the reference
    if crop:
        ref_full = ref_full[crop:-crop, crop:-crop, :]
    gps_vis = shoot_point_gps(vis_pth, point, option_alti)
    vis_number = Path(vis_pth).stem.removeprefix("VIS_")
    with pr.metadata_batch():
        img = pr.Image(vis_pth)
        img._data = np.ascontiguousarray(ref_full[:, :, :3], dtype=np.float32)
        img.save_multispectral(Path(multispectral_folder) / f"IRD_{vis_number}", bands=list(VISIBLE_BANDS))
        vis_img = pr.Image(ut.contrast_stretching_8bit(display_encoded(ref_full))[0])
        vis_img.path = vis_pth
        vis_img.save(osp.join(out_dir, f"VIS_{vis_number}.jpg"), gps=gps_vis, exif=exif_dict_minimal)
    return vis_number


def _develop_visible_task(task):
    develop_visible(task["vis"], task["out_dir"], task["multispectral_folder"], task["crop"], task["point"],
                    task["option_alti"])
    return task["index"], osp.basename(task["vis"])


def develop_visible_images(vis_paths, out_dir, multispectral_folder, crop=CROP, listPts=None,
                           option_alti="sealevel", progress_callback=None, max_workers=1):
    """develop_visible for every image, in max_workers processes;
    progress_callback(done, total, VIS file name) after each one."""
    vis_paths = [str(p) for p in vis_paths]
    if not vis_paths:
        return
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer.")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(multispectral_folder, exist_ok=True)
    tasks = [{"index": i, "vis": p, "out_dir": str(out_dir), "multispectral_folder": str(multispectral_folder),
              "crop": crop, "point": listPts[i] if listPts is not None else None, "option_alti": option_alti}
             for i, p in enumerate(vis_paths)]
    worker_count = min(clamp_workers(max_workers), len(tasks))
    if worker_count == 1:
        print(f"Developing {len(tasks)} visible images sequentially (1 worker).")
        for done, task in enumerate(tasks, start=1):
            _develop_visible_task(task)
            if progress_callback is not None:
                progress_callback(done, len(tasks), osp.basename(task["vis"]))
        return
    print(f"Developing {len(tasks)} visible images with {worker_count} worker processes.")
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_alignment_worker,
        initargs=(logging.getLogger().getEffectiveLevel(), threads_per_worker(worker_count),
                  rawtherapee_threads_per_worker(worker_count)),
    ) as executor:
        futures = {executor.submit(_develop_visible_task, task): task for task in tasks}
        done = 0
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                task = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(f"Development failed for {osp.basename(task['vis'])}.") from exc
                done += 1
                if progress_callback is not None:
                    progress_callback(done, len(tasks), osp.basename(task["vis"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Align images')
    parser.add_argument('--images', nargs='+', help='list of images')
    parser.add_argument('--manual', action="store_true", help='manual alignement')
    parser.add_argument('--outdir', help='output directory')
    parser.add_argument('--debug', action="store_true", help='full debug traces')
    parser.add_argument(
        '--redo',
        action="store_true",
        help='archive existing outputs and save regenerated results with manual traces',
    )
    parser.add_argument(
        '--no-diagnostics',
        action="store_true",
        help='write no diagnostic image (alignment traces folder): only the results. '
             'With --redo the previous results are still archived.',
    )
    parser.add_argument('--delay', help='synchronization (in seconds)', default=0.)
    parser.add_argument('--multispectral-folder', help='multispectral TIF folder for ODM', default=None)
    parser.add_argument(
        '--traces',
        nargs='+',
        choices=TRACES,
        default=TRACES,
        help='Image traces to generate.',
    )
    parser.add_argument(
        '--alignment-modes',
        nargs='+',
        choices=('local', 'global'),
        default=('local', 'global'),
        help='Alignment modes for generated NIR, VIR, and NDVI images.',
    )
    parser.add_argument("--angles", nargs='+', type=float, help="yaw,pitch,roll")
    parser.add_argument(
        "--manual-angles", nargs=3, type=float, metavar=("YAW", "PITCH", "ROLL"),
        help="manual alignment already done (the wizard's alignment window): "
             "start from these angles, no slider window (implies --manual)",
    )
    args = parser.parse_args()
    if args.manual_angles is not None:
        args.manual = True
        args.angles = args.manual_angles
    extension = 1.6
    if args.images is None:
        import utils.utils_IRdrone as IRd
        im_pair = []
        im_pair.append(IRd.loadFileGUI(mute=False, title="Open DRONE VISIBLE file (.dng)"))
        im_pair.append(IRd.loadFileGUI(mute=False, title="Open INFRARED NIR file (.raw)"))
        if args.outdir is None:
            args.outdir = IRd.loadFolderGUI(mute=False, title="Where do you want to save the images?")
    else:
        im_pair = args.images
    if im_pair[0].lower().endswith(".raw"):
        im_pair = im_pair[::-1]
    assert im_pair[0].lower().endswith(".tif") or im_pair[0].lower().endswith(".dng"), "Drone image first, SJcam image second"
    im_pairs = [im_pair]
    if args.outdir is not None:
        out_dir = args.outdir
    else:
        out_dir = osp.dirname(im_pairs[0][0])
    if args.redo:
        redo_started = time.time()
        debug_dir, original_dir, archived_exif = prepare_manual_redo_archives(
            im_pairs[0][0],
            out_dir,
            multispectral_folder=args.multispectral_folder,
        )
    try:
        process_raw_pairs(
            im_pairs,
            debug_folder=None if args.no_diagnostics else out_dir,
            out_dir=out_dir,
            manual=args.manual,
            debug=args.debug and not args.no_diagnostics,
            extension=extension,
            crop=CROP,
            multispectral_folder=args.multispectral_folder,
            angles=args.angles,
            traces=args.traces,
            alignment_modes=tuple(args.alignment_modes),
            manual_window=args.manual_angles is None,
        )
        if args.redo:
            finalize_manual_redo_archives(
                im_pairs[0][0],
                out_dir,
                args.multispectral_folder,
                debug_dir,
                archived_exif,
                traces=args.traces,
                alignment_modes=args.alignment_modes,
            )
    except BaseException:
        if args.redo:
            for path in restore_manual_redo_originals(
                im_pairs[0][0], out_dir, args.multispectral_folder, original_dir,
                since=redo_started,
            ):
                print(f"Redo failed: previous {path.name} put back")
        raise
