# -*- coding: utf-8 -*-
"""
Interactive histogram analysis for IRDrone multispectral images.

This module provides an autonomous tool to analyze and compare
the four spectral bands of multispectral TIFF images.
"""

import os
import re
import json

import numpy as np
import matplotlib.pyplot as plt
import tifffile


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(
    SCRIPT_DIR, "histogram_config.json"
)

with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
    CONFIG = json.load(config_file)

print("Configuration file:", CONFIG_PATH)

mission_path = CONFIG["mission_path"]

SHOOT_POINTS = CONFIG["shoot_points"]

INPUT_FOLDERS = {
    folder_name: os.path.join(mission_path, relative_path)
    for folder_name, relative_path
    in CONFIG["input_folders"].items()
}

OUTPUT_FOLDER = os.path.join(
    mission_path, CONFIG["output_folder"]
)

# Histogram parameters
HISTOGRAM_BINS = CONFIG["histogram_bins"]
PIXEL_MIN = CONFIG["pixel_min"]
PIXEL_MAX = CONFIG["pixel_max"]

# Histogram display limits (fixed values)
HISTOGRAM_Y_MIN = CONFIG["histogram_y_min"]
HISTOGRAM_Y_MAX = CONFIG["histogram_y_max"]

LOGARITHMIC = CONFIG["logarithmic"]




# ---------------------------------------------------------------------
# Spectral bands
# ---------------------------------------------------------------------

BANDS = {
    1: ("R", "red"),
    2: ("G", "green"),
    3: ("B", "blue"),
    4: ("NIR", "magenta"),
}



# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Spectral band names and display colors
BANDS = {
    1: ("R", "red"),
    2: ("G", "green"),
    3: ("B", "blue"),
    4: ("NIR", "magenta"),
}

def find_tiff_quadruplets(input_folder):
    """
    Find complete multispectral TIFF quadruplets in a folder.

    Expected filenames:
        IRD_XXXX_1.tif
        IRD_XXXX_2.tif
        IRD_XXXX_3.tif
        IRD_XXXX_4.tif

    Returns:
        dict: Shoot point numbers associated with their four TIFF paths.
    """

    pattern = re.compile(r"^IRD_(\d{4})_([1-4])\.tif$", re.IGNORECASE)

    candidates = {}

    for filename in os.listdir(input_folder):
        match = pattern.match(filename)

        if match:
            shoot_point = match.group(1)
            band_number = int(match.group(2))

            if shoot_point not in candidates:
                candidates[shoot_point] = {}

            candidates[shoot_point][band_number] = os.path.join(
                input_folder, filename
            )

    quadruplets = {
        shoot_point: files
        for shoot_point, files in candidates.items()
        if len(files) == 4
    }

    return dict(sorted(quadruplets.items()))

def read_tiff_band(tiff_path):
    """
    Read and validate a single 16-bit multispectral TIFF band.

    Returns:
        numpy.ndarray: 2D image with original uint16 pixel values.
    """

    image = tifffile.imread(tiff_path)

    if image.dtype != np.uint16:
        raise ValueError(
            "Expected uint16 TIFF: {} (dtype={})".format(
                tiff_path, image.dtype
            )
        )

    if image.ndim != 2:
        raise ValueError(
            "Expected a 2D TIFF image: {} (shape={})".format(
                tiff_path, image.shape
            )
        )

    return image

def compute_histogram(image):
    """
    Compute the histogram of a 16-bit image.

    Returns:
        tuple:
            counts: Number of pixels for each histogram bin.
            bin_edges: Histogram bin boundaries.
    """

    counts, bin_edges = np.histogram(
        image,
        bins=HISTOGRAM_BINS,
        range=(PIXEL_MIN, PIXEL_MAX + 1)
    )

    return counts, bin_edges

def plot_band_histogram(ax, counts, band_name, color,
                        logarithmic=False):
    """
    Plot one spectral band histogram.

    Args:
        ax: Matplotlib axes.
        counts: Histogram pixel counts.
        band_name: Spectral band name.
        color: Histogram display color.
        logarithmic: Use logarithmic Y axis if True.
    """

    x = np.arange(HISTOGRAM_BINS, dtype=np.float32)

    ax.plot(x, counts, color=color, linewidth=0.7)

    ax.set_xlim(PIXEL_MIN, PIXEL_MAX)
    ax.set_ylim(HISTOGRAM_Y_MIN, HISTOGRAM_Y_MAX)
    ax.set_title(band_name)
    ax.set_xlabel("Pixel value (0-65535)")
    ax.set_ylabel("Pixel count")
    ax.grid(True, alpha=0.25)

    if logarithmic:
        ax.set_yscale("log")



def plot_shoot_point_histogram(quadruplet, shoot_point,
                              output_folder, logarithmic=False):
    """
    Generate and save the four-band histogram of one shoot point.
    """

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for band_number, (band_name, color) in BANDS.items():

        image = read_tiff_band(quadruplet[band_number])
        counts, _ = compute_histogram(image)

        row = (band_number - 1) // 2
        col = (band_number - 1) % 2

        plot_band_histogram(
            axes[row, col],
            counts,
            band_name,
            color,
            logarithmic
        )

        del image

    fig.suptitle(
        "IRDrone - Shoot point {}".format(shoot_point),
        fontsize=14
    )

    fig.tight_layout()

    output_path = os.path.join(
        output_folder,
        "IRD_{}_hist.png".format(shoot_point)
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def diagnose_histogram(quadruplet, shoot_point):
    """
    Display numerical diagnostics for the four band histograms.
    """

    print("\nHistogram diagnostic - Shoot point {}".format(shoot_point))

    for band_number, (band_name, color) in BANDS.items():

        image = read_tiff_band(quadruplet[band_number])
        counts, _ = compute_histogram(image)

        print("\nBand {} ({})".format(band_number, band_name))
        print("Maximum bin count:", counts.max())
        print("Total pixels:", counts.sum())
        print("Non-empty bins:", np.count_nonzero(counts))
        print("Bins above 1000 pixels:", np.count_nonzero(counts > 1000))
        print("Bins above 10000 pixels:", np.count_nonzero(counts > 10000))

        top_bins = np.argsort(counts)[-10:][::-1]

        print("Top 10 histogram bins (pixel value, count):")

        for bin_index in top_bins:
            print("  {:5d} : {:8d}".format(
                bin_index, counts[bin_index]
            ))

        del image

def compare_folder_availability(input_folders, shoot_point):
    """
    Check the availability of a shoot point in all input folders.
    """

    print("\nFolder comparison - Shoot point {}".format(shoot_point))

    for folder_name, folder_path in input_folders.items():

        print("\n{}".format(folder_name))

        quadruplets = find_tiff_quadruplets(folder_path)

        if shoot_point not in quadruplets:
            print("  Shoot point not found or incomplete.")
            continue

        for band_number, (band_name, color) in BANDS.items():
            print("  {}: {}".format(
                band_name,
                quadruplets[shoot_point][band_number]
            ))

def plot_quadruplet_histogram(quadruplet, shoot_point,
                             folder_name, output_folder):
    """
    Generate one combined histogram for the four spectral bands
    of a single shoot point and one processing type.
    """

    os.makedirs(output_folder, exist_ok=True)

    display_bin_width = CONFIG["display_bin_width"]

    print("[DEBUG]     Display bin width:", display_bin_width)

    # Display colors
    band_colors = {
        1: "red",
        2: "green",
        3: "blue",
        4: "#4B0082"  # Dark purple
    }

    histograms = {}
    display_x = None
    display_counts = {}

    # -------------------------------------------------------------
    # Read the four bands and compute their histograms
    # -------------------------------------------------------------

    for band_number, (band_name, _) in BANDS.items():

        image = read_tiff_band(quadruplet[band_number])
        counts, _ = compute_histogram(image)

        histograms[band_number] = counts

        print(
            "{} - {}: maximum pixel value = {}".format(
                folder_name, band_name, image.max()
            )
        )

        del image

    # -------------------------------------------------------------
    # Group histogram bins for display
    # -------------------------------------------------------------

    for band_number, counts in histograms.items():

        groups = np.array_split(
            np.arange(HISTOGRAM_BINS),
            int(np.ceil(HISTOGRAM_BINS / display_bin_width))
        )

        display_x = np.array([
            group.mean() for group in groups
        ])

        display_counts[band_number] = np.array([
            counts[group].mean() for group in groups
        ])


    # -------------------------------------------------------------
    # Compute one common vertical reference
    # Exclude the first and last display groups
    # -------------------------------------------------------------

    reference_maxima = []

    for band_number, counts in histograms.items():

        grouped_reference = np.array([
            counts[group].mean()
            for group in groups[1:-1]
        ])

        reference_maxima.append(
            np.sqrt(grouped_reference).max()
        )


    top = max(reference_maxima) or 1.0

    print("\nHistogram normalization diagnostic -", folder_name)

    for band_number, (band_name, _) in BANDS.items():

        values = np.sqrt(display_counts[band_number])

        max_index = np.argmax(values)
        max_value = values[max_index]

        normalized_max = max_value / top

        print(
            "  {}: max sqrt(counts)={:.2f}, "
            "bin={:.1f}, normalized max={:.4f}".format(
                band_name,
                max_value,
                display_x[max_index],
                normalized_max
            )
        )

    print("  Common reference top = {:.2f}".format(top))

    print(
        "Common histogram reference (sqrt counts): {:.2f}".format(top)
    )

    # -------------------------------------------------------------
    # Plot the four normalized histograms on one graph
    # -------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(14, 7))

    for band_number, (band_name, _) in BANDS.items():

        ys = np.minimum(
            np.sqrt(display_counts[band_number]) / top,
            1.0
        )

        ax.plot(
            display_x,
            ys,
            color=band_colors[band_number],
            linewidth=0.9,
            alpha=0.9,
            label=band_name
        )

    ax.set_xlim(PIXEL_MIN, PIXEL_MAX)
    ax.set_ylim(0, 1)

    ax.set_title(
        "IRDrone - Shoot point {} - {}".format(
            shoot_point, folder_name
        )
    )

    ax.set_xlabel("Pixel value (0-65535)")
    ax.set_ylabel("Normalized histogram (0-1)")

    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()

    safe_folder_name = re.sub(
        r"[^A-Za-z0-9_-]", "_", folder_name
    )

    output_path = os.path.join(
        output_folder,
        "IRD_{}_{}.png".format(shoot_point, safe_folder_name)
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Histogram saved:", output_path)

    return output_path




# ---------------------------------------------------------------------
# Main  for test
# ---------------------------------------------------------------------

def main():
    """
    Run histogram analysis for the configured shoot points
    and processing folders.
    """

    print("\nIRDrone - Interactive Histogram Analysis")
    print("Mission:", mission_path)
    print("Shoot points:", SHOOT_POINTS)


    print("\nIRDrone - Interactive Histogram Analysis")
    print("Mission:", mission_path)
    print("Shoot points:", SHOOT_POINTS)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    for shoot_point in SHOOT_POINTS:

        print("\n" + "=" * 60)
        print("Processing shoot point:", shoot_point)
        print("=" * 60)

        for folder_name, folder_path in INPUT_FOLDERS.items():

            print("\nProcessing:", folder_name)

            quadruplets = find_tiff_quadruplets(folder_path)

            if shoot_point not in quadruplets:
                print(
                    "Shoot point {} not found or incomplete in {}.".format(
                        shoot_point, folder_name
                    )
                )
                continue

            plot_quadruplet_histogram(
                quadruplets[shoot_point],
                shoot_point,
                folder_name,
                OUTPUT_FOLDER
            )

    print("\nHistogram analysis completed.")
    print("Output folder:", OUTPUT_FOLDER)

    print("\nHistogram analysis completed.")
    print("Output folder:", OUTPUT_FOLDER)


if __name__ == "__main__":
    main()


