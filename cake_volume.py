#!/usr/bin/env python3
"""
Estimate the volume of a round cake from a front-view studio photograph.

The cake is treated as a solid of revolution.  A cake cut through its centre
exposes the meridian profile r(z) on the cut face; an uncut cake shows the same
profile as its silhouette.  Volume is obtained by disc integration,

    V = sum_rows  pi * r(z)^2 * dz ,

where the millimetre-per-pixel scale comes from the known bottom radius of the
cake (tin bottom radius) measured against the width of the base row in pixels.

Pipeline (each stage can be saved as an image with output.save_stages):
    1. load image (EXIF rotation applied, optional downscale)
    2. segment cake vs. white background (HSV saturation, Otsu, morphology)
    3. split two touching halves at the notch between them
    4. deskew each piece so the base is horizontal (Theil-Sen line fit)
    5. per-row width profile, base row detection, scale, disc integration
    6. overlay / CSV / JSON outputs

All tunables are read from a YAML parameter file (see params.yaml, or run
``python cake_volume.py --dump-default-config``).

Usage:
    python cake_volume.py [IMG ...] [--config params.yaml] [--bottom-radius R] [--out-dir DIR]
    (without images: every image.input_pattern file in image.input_dir)
"""
from __future__ import annotations

import argparse
import copy
import csv
import fnmatch
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.stats import theilslopes

# --------------------------------------------------------------------------- #
# Default configuration (identical to params.yaml; --dump-default-config prints it)
# --------------------------------------------------------------------------- #
DEFAULT_CONFIG_YAML = """\
# ---------------------------------------------------------------------------
# cake_volume.py parameter file
#
# Every tunable of the pipeline lives here.  Any key you omit falls back to the
# built-in default (which is exactly this file); an unknown key is an error, so
# typos are caught.  Regenerate this file with:
#     python cake_volume.py --dump-default-config > params.yaml
#
# Pipeline:  load -> segment (cake vs. white background) -> split touching
# halves -> deskew each piece so its base is horizontal -> per-row width
# profile r(z) -> scale from the known bottom radius -> V = sum(pi r^2 dz).
# ---------------------------------------------------------------------------

geometry:
  bottom_radius: 30.0        # Radius of the cake base (= tin bottom radius). Sets the mm/px scale:
                             #   mm_per_px = 2 * bottom_radius / (base width in pixels)
  units: mm                  # Unit of bottom_radius: "mm" or "cm". Volume is always reported in cm^3 (= mL).

image:
  input_dir: pictures        # Folder searched when no image paths are given on the command line.
  input_pattern: "*-CRUMB.*" # Glob (case-insensitive) selecting the images in input_dir: the cut-face photos.
                             # Uncut ("CRUST") photos are not used for the volume analysis.
  downscale: 1.0             # Resize factor applied before processing. 0.5 is ~4x faster with almost
                             # the same result; pixel-size parameters below are scaled automatically.
  apply_exif_rotation: true  # Honour the EXIF orientation tag so the cake base is at the bottom of the frame.
                             # Set to false if your images are already upright and the tag is wrong.

segmentation:
  channel: saturation        # Image channel thresholded to separate cake from background:
                             #   "saturation"     - HSV saturation; yellow/brown cake vs. white/grey studio bg (default)
                             #   "inverted_value" - 255 - HSV value; use for a dark cake on a bright background
  threshold: auto            # "auto" = Otsu's method, or an integer 0-255 to force a fixed threshold.
                             # Raise it if background/shadow leaks into the mask, lower it if pale crumb is lost.
  morph_kernel_px: 15        # Size (pixels, at full resolution) of the closing/opening kernel that fills
                             # holes and removes speckle. ~0.4 % of image width works well.
  min_area_fraction: 0.01    # Connected components smaller than this fraction of the image area are
                             # discarded (crumbs, dust, shadow specks).

split:
  enabled: true              # Split two halves that touch each other into separate pieces.
  smooth_window_px: 15       # Moving-average window applied to the column-height profile of the blob
                             # before searching for the notch between the halves.
  search_band: [0.25, 0.75]  # Look for the notch only inside this horizontal fraction of the blob,
                             # so the sloping outer edges are never mistaken for a notch.
  min_notch_ratio: 0.4       # Split only if the smallest column height in the band is below
                             # min_notch_ratio * (largest column height). 1.0 = always split at the minimum.

deskew:
  enabled: true              # Rotate each piece so that its base (contact line with the table) is horizontal.
  column_band: [0.2, 0.8]    # Fraction of the piece's columns (central part) whose lowest pixels are used to
                             # fit the base line. Excludes the rounded corners.
  max_angle_deg: 10          # If the fitted tilt exceeds this the fit is considered unreliable and no
                             # rotation is applied (a warning is printed).

profile:
  base_width_ratio: 0.6      # The base row is the lowest row whose width is at least this fraction of the
                             # maximum width. Rows below it (crumbs, shadow tails) are dropped.
  base_rows_fraction: 0.02   # Fraction of the piece height, just above the base row, whose widths are
                             # combined (median) into the base width used for scaling.
  top_rows_fraction: 0.02    # Fraction of the piece height at the top used to report the top radius.
  smooth_window_px: 0        # Moving-median window (pixels) applied to the width profile before integration.
                             # 0 = off. Useful if the cut face is very ragged.
  aggregate: mean            # How the per-piece volumes are combined into the reported value: "mean", "min"
                             # or "max". A half that is turned so its side crust is visible next to the cut
                             # face only ever looks *bigger*, so "min" is the safer choice for cut cakes.
  base_model: auto           # How the base of a piece is located:
                             #   "line"    - straight base line (cut face standing on the table, seen head-on)
                             #   "ellipse" - the base is the front arc of an ellipse (uncut cake seen from a camera
                             #               above cake level); base row = ellipse centre, camera tilt from b/a
                             #   "auto"    - fit the ellipse and use it only if b/a >= ellipse_min_ratio (default)
  base_band_fraction: 0.15   # Columns whose lowest pixel lies within this fraction of the piece height above the
                             # lowest row are used for the ellipse fit.
  ellipse_min_ratio: 0.08    # "auto": minimum fitted b/a (= sin of the camera tilt) to accept the ellipse model.
                             # Cut faces give <= 0.04, uncut cakes shot from slightly above give >= 0.2.

porosity:                    # --- cake_porosity.py: crumb-grain analysis of the cut faces ---
  roi_fill_holes: true       # true: the crumb region follows the outer border of the piece (minus the margins
                             # below) only. false: holes of the colour segmentation (dark cavities the
                             # saturation threshold missed) are also cut out of the region - not recommended.
  crust_margin_mm: 3.0       # Band along the outline of the cut face that is excluded (dark crust, cut edge).
  base_margin_mm: 5.0        # Additional band above the base that is excluded (thick dark bottom crust).
  flatten_sigma_mm: 5.0      # Gaussian scale of the illumination model divided out before thresholding.
                             # Must be larger than the biggest cell you want to detect.
  pre_smooth_mm: 0.1         # Gaussian smoothing of the flattened image before thresholding (suppresses
                             # single-pixel crumb texture). 0 = off.
  method: otsu               # Pore segmentation on the flattened image inside the crumb region:
                             #   "otsu"     - global Otsu threshold (default, robust; finds the large cavities)
                             #   "adaptive" - Gaussian adaptive threshold (adaptive_block_mm, adaptive_offset);
                             #                finds fine cells but misses cavities larger than the block
                             #   "combined" - union of otsu and adaptive
                             #   "kmeans"   - 2-cluster k-means on intensity (similar to otsu)
  adaptive_block_mm: 4.0     # adaptive only: size of the neighbourhood used for the local threshold.
  adaptive_offset: 5         # adaptive only: a pixel is a pore if darker than (local mean - offset), 0-255 scale.
  pore_open_px: 3            # Opening kernel (pixels, full resolution) removing speckle from the pore mask. 0 = off.
  min_pore_area_mm2: 0.05    # Pores smaller than this are discarded.
  split_touching: true       # Separate touching cells with a distance-transform watershed (recommended:
                             # without it neighbouring cells merge into a few huge "pores").
  watershed_min_distance_mm: 0.6  # Minimum distance between two cell centres for the watershed split; larger
                             # values merge more, smaller values over-split elongated cells.
  large_pore_mm: 3.0         # Equivalent diameter above which a pore is reported as "large" (tunnels/holes).
  z_bin_mm: 5.0              # Height bin for the porosity-vs-height profile.
  texture: true              # Also compute grey-level co-occurrence texture features (contrast, homogeneity,
                             # energy) of the flattened crumb image, at texture_offset_mm pixel offset.
  texture_offset_mm: 0.5
  analyse_uncut: false       # Also analyse pieces whose base was fitted as an ellipse (uncut cake surfaces).
                             # Normally false: only cut faces show the crumb.
  mass_g: null               # Cake mass in g for the gravimetric void fraction  eps = 1 - (m/V)/solid_density.
                             # A number (applies to every image) or a mapping {CF001: 61.2, CF002: 58.9, ...}
                             # keyed by the image stem or by the stem before its first "-".  null = skip.
  solid_density_g_cm3: 1.35  # Density of the pore-free crumb material (measure by pycnometry or adjust).

crust:                       # --- cake_crust.py: crust colour (uncut photos) and crust thickness (cut faces) ---
  surface_pattern: "*-CRUST.*"  # Photos of the uncut cake (surface colour, part A) in image.input_dir.
  face_pattern: "*-CRUMB.*"     # Photos of the cut faces (crust thickness, part B). A surface photo is paired with
                                # the face photo that shares the stem before the first "-" (CF001-CRUST <-> CF001-CRUMB)
                                # so that its colour can be expressed as dE against that cake's crumb.
  white_balance: background     # "background": scale the RGB channels so that the bright studio background becomes
                                # neutral grey (removes the phone's auto white balance); "none": trust the camera.
  background_target_L: 90       # With white_balance "background", also scale the exposure so that the background
                                # reaches this L* (white paper ~ 90-95). Makes L*, BI and dE comparable between shots
                                # with different exposure. null = keep the camera exposure (only neutralise the colour).
  background_percentile: 90     # Brightness percentile of the background pixels used as the white reference.
  surface_margin_mm: 2.0        # Band along the silhouette excluded from the surface colour statistics (edge blur).
  surface_base_margin_mm: 5.0   # Rows just above the base excluded from the surface statistics (table shadow).
  z_bin_mm: 5.0                 # Height bands for the browning-index profile of the surface.
  dark_L_threshold: 45          # Surface pixels with L* below this count as "dark crust" (fraction reported).
  thickness_max_mm: 8.0         # Deepest distance from the cut-face outline examined for the crust/crumb transition;
                                # pixels deeper than this define the crumb reference colour.
  thickness_step_mm: 0.1        # Depth resolution of the colour-vs-depth profile.
  thickness_rule: midpoint      # How the crust/crumb boundary is read from the dE-vs-depth profile:
                                #   "midpoint"  - depth at which dE (to crumb) falls below half of its outer-crust value
                                #   "threshold" - deepest contiguous depth with L* < crust_L_max and dE > crust_dE_min
                                #                 (bread values of Jusoh et al. 2009; recalibrate for cake)
  crust_L_max: 62.3
  crust_dE_min: 9.2
  outer_band_mm: 1.5            # Depth range whose maximum dE defines the "outer crust" level for the midpoint rule.
  top_normal_deg: 50            # Outline points whose outward normal is within this angle of "up" belong to the top
                                # region; points within bottom_band_mm of the base to the bottom; the rest to the sides.
  bottom_band_mm: 1.0

output:
  out_dir: results           # Directory for all outputs (created if missing). CLI --out-dir overrides.
  save_overlay: true         # <image>_overlay.png: contours, base lines, scale bar and result text on the photo.
  save_stages: true          # <image>_stage*.png: every intermediate result of the pipeline (for debugging/tuning).
  save_profile_csv: true     # <image>_piece<i>_profile.csv: z_mm, r_mm per row.
  save_json: true            # <image>_result.json with all numbers.
  image_downscale: 0.25      # Resize factor for the saved overlay/stage images (keeps files small).
"""

DEFAULT_CONFIG = yaml.safe_load(DEFAULT_CONFIG_YAML)

PIECE_COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]  # BGR
ORANGE, BLACK, GREY, MAGENTA = (0, 165, 255), (0, 0, 0), (128, 128, 128), (255, 0, 255)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _deep_merge(default: dict, user: dict, path: str = "") -> dict:
    """Overlay `user` onto `default` in place; unknown keys raise a clear error."""
    for key, value in user.items():
        full = f"{path}{key}"
        if key not in default:
            raise KeyError(f"Unknown parameter '{full}'. Valid keys under '{path or 'root'}': "
                           f"{', '.join(default.keys())}")
        if isinstance(default[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"Parameter '{full}' must be a mapping.")
            _deep_merge(default[key], value, full + ".")
        else:
            default[key] = value
    return default


def load_config(path: str | None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is None:
        return cfg
    with open(path, "r", encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    if not isinstance(user, dict):
        raise TypeError(f"Config file {path} must contain a mapping at top level.")
    return _deep_merge(cfg, user)


def apply_cli_overrides(cfg: dict, bottom_radius: float | None, out_dir: str | None) -> dict:
    if bottom_radius is not None:
        cfg["geometry"]["bottom_radius"] = bottom_radius
    if out_dir is not None:
        cfg["output"]["out_dir"] = out_dir
    return cfg


def bottom_radius_mm(cfg: dict) -> float:
    r = float(cfg["geometry"]["bottom_radius"])
    units = str(cfg["geometry"]["units"]).lower()
    if units == "mm":
        return r
    if units == "cm":
        return r * 10.0
    raise ValueError(f"geometry.units must be 'mm' or 'cm', got '{units}'")


def resolve_images(cli_images: list[str], cfg: dict, pattern: str | None = None) -> list[Path]:
    """Images from the command line, or else every `pattern` (default image.input_pattern) file in image.input_dir."""
    if cli_images:
        return [Path(p) for p in cli_images]
    folder = Path(cfg["image"]["input_dir"])
    pattern = str(pattern or cfg["image"]["input_pattern"]).lower()
    found = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                   and fnmatch.fnmatch(p.name.lower(), pattern))
    if not found:
        raise SystemExit(f"No images matching '{pattern}' in {folder}/ (and none given on the command line).")
    return found


# --------------------------------------------------------------------------- #
# Small mask helpers (shared with cake_porosity.py)
# --------------------------------------------------------------------------- #
def odd_kernel(n: float) -> int:
    """Nearest odd integer >= 3 (OpenCV kernel / block sizes)."""
    n = max(3, int(round(n)))
    return n if n % 2 == 1 else n + 1


def keep_large_components(mask: np.ndarray, min_area_px: float) -> np.ndarray:
    """Drop 8-connected components of a binary mask smaller than min_area_px."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area_px)
    return np.where(np.isin(labels, big[big != 0]), 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill every enclosed hole of a binary mask (outer contours only)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)
    return filled


def lowest_pixel_per_column(mask: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Row index of the lowest foreground pixel in each of `cols` (columns must be non-empty)."""
    sub = mask[:, cols] > 0
    return mask.shape[0] - 1 - np.argmax(sub[::-1], axis=0)


def row_extents(mask: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leftmost and rightmost foreground column of each of `rows` (rows must be non-empty)."""
    sub = mask[rows] > 0
    left = np.argmax(sub, axis=1)
    right = mask.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)
    return left, right


def shrink(img: np.ndarray, f: float) -> np.ndarray:
    return img if f == 1.0 else cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def font_scale(img: np.ndarray) -> float:
    """cv2 font scale giving text about 2.5 % of the image height (independent of later shrinking)."""
    return img.shape[0] / 900.0


def put_text(img, text, org, scale, color=BLACK):
    thickness = max(1, int(scale * 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #
def load_image(path: Path, cfg: dict) -> np.ndarray:
    flags = cv2.IMREAD_COLOR
    if not cfg["image"]["apply_exif_rotation"]:
        flags |= cv2.IMREAD_IGNORE_ORIENTATION
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(f"Could not read image {path}")
    s = float(cfg["image"]["downscale"])
    return shrink(img, s) if s != 1.0 else img


def segment_cake(img: np.ndarray, cfg: dict, stages: dict) -> tuple[np.ndarray, float]:
    """Binary mask of the cake (255) vs. background (0); also returns the threshold used."""
    seg = cfg["segmentation"]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if seg["channel"] == "saturation":
        chan = hsv[:, :, 1]
    elif seg["channel"] == "inverted_value":
        chan = 255 - hsv[:, :, 2]
    else:
        raise ValueError(f"segmentation.channel must be 'saturation' or 'inverted_value', got {seg['channel']}")
    stages["1_channel"] = chan

    if str(seg["threshold"]).lower() == "auto":
        thr, raw = cv2.threshold(chan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        thr = float(seg["threshold"])
        _, raw = cv2.threshold(chan, thr, 255, cv2.THRESH_BINARY)
    stages["2_threshold"] = raw

    k = odd_kernel(seg["morph_kernel_px"] * cfg["image"]["downscale"])
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = keep_large_components(mask, seg["min_area_fraction"] * mask.size)
    if not mask.any():
        raise RuntimeError("Segmentation produced an empty mask; adjust segmentation.threshold / min_area_fraction.")
    stages["3_mask"] = mask
    return mask, float(thr)


def _split_column(comp: np.ndarray, sp: dict, downscale: float) -> int | None:
    """Column at which a blob of two touching halves should be cut, or None if there is no notch."""
    heights = (comp > 0).sum(axis=0)
    x0, x1 = np.flatnonzero(heights)[[0, -1]]
    heights = heights[x0:x1 + 1].astype(float)
    w = odd_kernel(sp["smooth_window_px"] * downscale)
    smooth = np.convolve(heights, np.ones(w) / w, mode="same")
    lo, hi = (int(f * len(smooth)) for f in sp["search_band"])
    if hi - lo < 2:
        return None
    j = lo + int(np.argmin(smooth[lo:hi]))
    if smooth[j] >= sp["min_notch_ratio"] * smooth.max():
        return None
    return int(x0 + j)


def split_pieces(mask: np.ndarray, cfg: dict, stages: dict) -> tuple[list[np.ndarray], list[int]]:
    """One mask per cake piece, ordered left to right, and the split columns used."""
    sp = cfg["split"]
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    pieces, split_cols = [], []
    for i in range(1, n):
        comp = np.where(labels == i, 255, 0).astype(np.uint8)
        xs = _split_column(comp, sp, cfg["image"]["downscale"]) if sp["enabled"] else None
        if xs is None:
            pieces.append(comp)
            continue
        left, right = comp.copy(), comp.copy()
        left[:, xs:] = 0
        right[:, :xs] = 0
        pieces += [left, right]
        split_cols.append(xs)
    pieces = [p for p in pieces if p.any()]
    pieces.sort(key=lambda p: int(np.argmax(p.any(axis=0))))
    stages["4_pieces"] = draw_pieces_stage(mask, pieces, split_cols)
    return pieces, split_cols


def fit_base_line(piece: np.ndarray, cfg: dict) -> tuple[float, float]:
    """Theil-Sen fit y = slope*x + intercept to the lowest pixel of the central columns."""
    band = cfg["deskew"]["column_band"]
    cols = np.flatnonzero(piece.any(axis=0))
    lo, hi = np.percentile(cols, [band[0] * 100, band[1] * 100])
    cols = cols[(cols >= lo) & (cols <= hi)]
    slope, intercept, _, _ = theilslopes(lowest_pixel_per_column(piece, cols), cols)
    return float(slope), float(intercept)


def deskew(piece: np.ndarray, img: np.ndarray, cfg: dict
           ) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float] | None, np.ndarray | None]:
    """Rotate mask and photo so the base line is horizontal.

    Returns (rotated mask, rotated image, rotation angle in degrees, fitted base line
    (slope, intercept) in the original image or None if deskewing is disabled, and the
    2x3 rotation matrix or None if nothing was rotated).
    """
    if not cfg["deskew"]["enabled"]:
        return piece, img, 0.0, None, None
    line = fit_base_line(piece, cfg)
    angle = float(np.degrees(np.arctan(line[0])))  # image coordinates, y down
    if abs(angle) > cfg["deskew"]["max_angle_deg"]:
        print(f"  warning: base tilt {angle:.1f} deg exceeds deskew.max_angle_deg; not rotating", file=sys.stderr)
        return piece, img, 0.0, line, None
    ys, xs = np.nonzero(piece)
    # a positive angle rotates the content counter-clockwise on screen, which levels a
    # base line sloping down to the right (slope > 0 with y pointing down)
    M = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), angle, 1.0)
    return rotate_like(piece, M, True), rotate_like(img, M, False), angle, line, M


def rotate_like(arr: np.ndarray, M: np.ndarray | None, is_mask: bool) -> np.ndarray:
    """Apply a deskew rotation matrix to another mask/image of the same frame."""
    if M is None:
        return arr
    h, w = arr.shape[:2]
    if is_mask:
        return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def fit_base_ellipse(piece: np.ndarray, cfg: dict) -> dict:
    """Fit the lower arc of an ellipse y = yc + b*sqrt(1-((x-xc)/a)^2) to the base of a piece.

    Used for an uncut cake seen from a camera above cake level: the visible bottom of the
    silhouette is the front half of the (elliptical) projection of the circular base.
    """
    band = cfg["profile"]["base_band_fraction"]
    cols = np.flatnonzero(piece.any(axis=0))
    yb = lowest_pixel_per_column(piece, cols)
    rows = np.flatnonzero(piece.any(axis=1))
    height = float(rows[-1] - rows[0])
    sel = yb >= yb.max() - band * height
    x, y = cols[sel].astype(float), yb[sel].astype(float)
    if len(x) < 20:
        raise RuntimeError("too few base points for an ellipse fit")
    xc0, a0 = (x.min() + x.max()) / 2.0, (x.max() - x.min()) / 2.0

    def resid(p):
        xc, yc, a, b = p
        u = np.clip((x - xc) / a, -1.0, 1.0)
        return yc + b * np.sqrt(1.0 - u * u) - y

    p0 = [xc0, y.min(), a0, max(1.0, y.max() - y.min())]
    lb = [x.min(), 0.0, 0.5 * a0, 0.0]
    ub = [x.max(), float(piece.shape[0]), 2.0 * a0 + 50.0, max(2.0, height)]
    fit = least_squares(resid, p0, loss="soft_l1", f_scale=3.0, bounds=(lb, ub))
    xc, yc, a, b = fit.x
    return dict(xc=float(xc), yc=float(yc), a=float(a), b=float(b), ratio=float(b / a),
                rms_px=float(np.sqrt(np.mean(fit.fun ** 2))), n_points=int(len(x)))


def radial_profile(piece: np.ndarray, cfg: dict) -> dict:
    """Per-row width of the piece, trimmed at the detected base row.

    The base is either a straight line (cut face seen head-on) or the centre row of the
    fitted base ellipse (uncut cake seen from above), see profile.base_model.
    """
    pr = cfg["profile"]
    model = str(pr["base_model"]).lower()
    if model not in ("auto", "line", "ellipse"):
        raise ValueError(f"profile.base_model must be auto, line or ellipse, got '{model}'")

    rows = np.flatnonzero(piece.any(axis=1))
    left, right = row_extents(piece, rows)
    width = (right - left + 1).astype(float)

    # --- base row -----------------------------------------------------------
    ellipse, used, tilt_deg, keep = None, "line", 0.0, None
    if model != "line":
        try:
            ellipse = fit_base_ellipse(piece, cfg)
        except Exception as exc:  # noqa: BLE001 - fall back to the line model
            print(f"  warning: base ellipse fit failed ({exc}); using line model", file=sys.stderr)
        if ellipse is not None and (model == "ellipse" or ellipse["ratio"] >= pr["ellipse_min_ratio"]):
            keep = rows <= int(round(ellipse["yc"]))
            if keep.sum() >= 10:
                used = "ellipse"
                tilt_deg = float(np.degrees(np.arcsin(min(1.0, ellipse["ratio"]))))
            else:
                print("  warning: ellipse centre too high; using line model", file=sys.stderr)
    if used == "line":
        base_idx = np.flatnonzero(width >= pr["base_width_ratio"] * width.max())[-1]
        keep = np.arange(len(rows)) <= base_idx
    rows, left, right, width = rows[keep], left[keep], right[keep], width[keep]

    # --- profile ------------------------------------------------------------
    sw = int(round(pr["smooth_window_px"] * cfg["image"]["downscale"]))
    if sw >= 3:
        width = median_filter(width, size=odd_kernel(sw), mode="nearest")
    nb = max(3, int(round(pr["base_rows_fraction"] * len(rows))))
    nt = max(3, int(round(pr["top_rows_fraction"] * len(rows))))
    return dict(
        rows=rows, left=left, right=right, width_px=width,
        base_row=int(rows[-1]), top_row=int(rows[0]),
        base_width_px=float(np.median(width[-nb:])),
        top_width_px=float(np.median(width[:nt])),
        n_base_rows=nb,
        base_model=used, tilt_deg=tilt_deg, ellipse=ellipse,
    )


def volume_from_profile(prof: dict, r_bottom_mm: float) -> dict:
    mm_per_px = 2.0 * r_bottom_mm / prof["base_width_px"]
    r_mm = prof["width_px"] * mm_per_px / 2.0
    # vertical distances are foreshortened by cos(tilt) when the camera looks down on the cake
    dz = mm_per_px / np.cos(np.radians(prof["tilt_deg"]))
    return dict(
        mm_per_px=mm_per_px,
        z_mm=(prof["base_row"] - prof["rows"]) * dz,  # height above the base
        r_mm=r_mm,
        volume_cm3=float(np.sum(np.pi * r_mm ** 2) * dz) / 1000.0,
        height_mm=float(len(r_mm) * dz),
        max_radius_mm=float(r_mm.max()),
        top_radius_mm=float(prof["top_width_px"] * mm_per_px / 2.0),
        base_radius_mm=r_bottom_mm,
        base_width_px=prof["base_width_px"],
        base_model=prof["base_model"],
        camera_tilt_deg=prof["tilt_deg"],
    )


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
def draw_pieces_stage(mask: np.ndarray, pieces: list[np.ndarray], split_cols: list[int]) -> np.ndarray:
    """Coloured pieces, the column-height profile (black curve) and the split columns."""
    h, w = mask.shape
    vis = np.full((h, w, 3), 255, np.uint8)
    for idx, p in enumerate(pieces):
        vis[p > 0] = PIECE_COLORS[idx % len(PIECE_COLORS)]
    heights = (mask > 0).sum(axis=0)
    xs = np.arange(0, w, 4)
    pts = np.stack([xs, h - 1 - heights[xs] // 2], axis=1).astype(np.int32)
    cv2.polylines(vis, [pts], False, BLACK, max(2, h // 800))
    for x in split_cols:
        cv2.line(vis, (x, 0), (x, h - 1), BLACK, max(2, h // 600))
    return vis


def draw_deskew_stage(rot_img: np.ndarray, rot_mask: np.ndarray, prof: dict, res: dict, idx: int) -> np.ndarray:
    """Deskewed piece: profile edges, base band, top row, fitted ellipse and the scale bar."""
    ys, xs = np.nonzero(rot_mask)
    h = ys.max() - ys.min()
    pad = int(0.08 * h)
    y0, y1 = max(0, ys.min() - pad), min(rot_mask.shape[0], ys.max() + int(0.2 * h))
    x0, x1 = max(0, xs.min() - pad), min(rot_mask.shape[1], xs.max() + pad)
    vis = rot_img[y0:y1, x0:x1].copy()
    color = PIECE_COLORS[idx % len(PIECE_COLORS)]
    t = max(2, vis.shape[0] // 400)
    rows = prof["rows"] - y0
    for edge in (prof["left"], prof["right"]):
        cv2.polylines(vis, [np.stack([edge - x0, rows], 1).astype(np.int32)], False, color, t)
    by, ty = prof["base_row"] - y0, prof["top_row"] - y0
    cv2.rectangle(vis, (0, by - prof["n_base_rows"]), (vis.shape[1] - 1, by), ORANGE, t)
    cv2.line(vis, (0, by), (vis.shape[1] - 1, by), BLACK, t)
    cv2.line(vis, (0, ty), (vis.shape[1] - 1, ty), GREY, t)
    if prof["base_model"] == "ellipse":
        e = prof["ellipse"]
        cv2.ellipse(vis, (int(e["xc"] - x0), int(e["yc"] - y0)), (int(e["a"]), int(e["b"])), 0, 0, 360, ORANGE, t)
    # scale bar = 2 * bottom radius, just below the base
    bar = int(round(res["base_width_px"]))
    cx = int((prof["left"][-1] + prof["right"][-1]) / 2 - x0)
    yb = min(vis.shape[0] - 5, by + 4 * t + 10)
    cv2.line(vis, (cx - bar // 2, yb), (cx + bar // 2, yb), MAGENTA, t * 2)
    fs = font_scale(vis)
    put_text(vis, f"2R = {2 * res['base_radius_mm']:.1f} mm = {bar} px", (cx - bar // 2, yb + int(40 * fs)), fs, MAGENTA)
    put_text(vis, f"{res['mm_per_px']:.4f} mm/px", (cx - bar // 2, yb + int(80 * fs)), fs, MAGENTA)
    put_text(vis, f"piece {idx}: V={res['volume_cm3']:.1f} cm3", (10, int(35 * fs)), fs)
    put_text(vis, f"H={res['height_mm']:.1f} mm  Rmax={res['max_radius_mm']:.1f} mm", (10, int(75 * fs)), fs)
    put_text(vis, f"base: {prof['base_model']}  tilt={res['camera_tilt_deg']:.1f} deg  skew={res['skew_deg']:.1f} deg",
             (10, int(115 * fs)), fs)
    return vis


def draw_profile_plot(results: list[dict], size: tuple[int, int] = (1200, 900)) -> np.ndarray:
    """r(z) of every piece drawn with OpenCV (no matplotlib dependency)."""
    W, H = size
    m = 90
    vis = np.full((H, W, 3), 255, np.uint8)
    r_max = max(r["max_radius_mm"] for r in results) * 1.1
    z_max = max(r["height_mm"] for r in results) * 1.05

    def to_px(r, z):
        return int(m + r / r_max * (W - 2 * m)), int(H - m - z / z_max * (H - 2 * m))

    cv2.rectangle(vis, (m, m), (W - m, H - m), BLACK, 1)
    for r in range(0, int(r_max) + 1, 10):
        x, _ = to_px(r, 0)
        cv2.line(vis, (x, H - m), (x, H - m + 8), BLACK, 1)
        put_text(vis, str(r), (x - 10, H - m + 30), 0.5)
    for z in range(0, int(z_max) + 1, 10):
        _, y = to_px(0, z)
        cv2.line(vis, (m - 8, y), (m, y), BLACK, 1)
        put_text(vis, str(z), (m - 45, y + 5), 0.5)
    put_text(vis, "r [mm]", (W // 2 - 30, H - 20), 0.7)
    put_text(vis, "z [mm]", (10, 40), 0.7)
    for idx, res in enumerate(results):
        color = PIECE_COLORS[idx % len(PIECE_COLORS)]
        pts = np.array([to_px(r, z) for r, z in zip(res["r_mm"], res["z_mm"])], np.int32)
        cv2.polylines(vis, [pts], False, color, 2)
        put_text(vis, f"piece {idx}: {res['volume_cm3']:.1f} cm3", (W - m - 330, m + 30 + 30 * idx), 0.7, color)
    return vis


def draw_overlay(img: np.ndarray, pieces: list[np.ndarray], split_cols: list[int],
                 base_lines: list[tuple[float, float] | None], results: list[dict], summary: dict) -> np.ndarray:
    """Piece contours, fitted base lines, split columns and the result text on the photo."""
    vis = img.copy()
    t = max(2, img.shape[0] // 600)
    for idx, (p, line) in enumerate(zip(pieces, base_lines)):
        cnts, _ = cv2.findContours(p, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, PIECE_COLORS[idx % len(PIECE_COLORS)], t)
        if line is not None:
            slope, intercept = line
            xa, xb = np.flatnonzero(p.any(axis=0))[[0, -1]]
            cv2.line(vis, (int(xa), int(slope * xa + intercept)), (int(xb), int(slope * xb + intercept)), ORANGE, t)
    for x in split_cols:
        cv2.line(vis, (x, 0), (x, img.shape[0] - 1), BLACK, t)
    fs = font_scale(img)
    per_piece = ", ".join(f"{r['volume_cm3']:.1f}" for r in results)
    put_text(vis, f"V = {summary['volume_cm3']:.1f} cm3 ({summary['aggregate']} of pieces: {per_piece}; "
                  f"spread {summary['spread_percent']:.1f} %)", (10, int(45 * fs)), fs)
    put_text(vis, f"H = {summary['height_mm']:.1f} mm   Rbase = {summary['base_radius_mm']:.1f} mm   "
                  f"Rmax = {summary['max_radius_mm']:.1f} mm", (10, int(90 * fs)), fs)
    return vis


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _json_default(o):
    """Make numpy scalars JSON-serialisable."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def analyse_pieces(img: np.ndarray, pieces: list[np.ndarray], cfg: dict) -> list[dict]:
    """Deskew, profile and volume of every piece; each result also carries the working arrays."""
    r_bottom = bottom_radius_mm(cfg)
    results = []
    for idx, piece in enumerate(pieces):
        rot_mask, rot_img, angle, line, M = deskew(piece, img, cfg)
        prof = radial_profile(rot_mask, cfg)
        res = volume_from_profile(prof, r_bottom)
        res.update(piece=idx, skew_deg=angle,
                   _prof=prof, _rot_mask=rot_mask, _rot_img=rot_img, _base_line=line, _rot_matrix=M)
        results.append(res)
    return results


def public_fields(res: dict) -> dict:
    """Result dict without working arrays (for JSON / console)."""
    return {k: v for k, v in res.items() if not k.startswith("_") and k not in ("z_mm", "r_mm")}


def process_image(path: Path, cfg: dict) -> dict:
    out = cfg["output"]
    out_dir = Path(out["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    f = float(out["image_downscale"])
    aggregate = str(cfg["profile"]["aggregate"]).lower()
    if aggregate not in ("mean", "min", "max"):
        raise ValueError(f"profile.aggregate must be mean, min or max, got '{aggregate}'")
    agg = {"mean": np.mean, "min": np.min, "max": np.max}[aggregate]

    stages: dict = {}
    img = load_image(path, cfg)
    stages["0_input"] = img
    mask, thr = segment_cake(img, cfg, stages)
    pieces, split_cols = split_pieces(mask, cfg, stages)
    results = analyse_pieces(img, pieces, cfg)

    vols = np.array([r["volume_cm3"] for r in results])
    summary = dict(
        image=str(path),
        n_pieces=len(results),
        aggregate=aggregate,
        volume_cm3=float(agg(vols)),
        spread_percent=float((vols.max() - vols.min()) / vols.mean() * 100) if len(vols) > 1 else 0.0,
        height_mm=float(agg([r["height_mm"] for r in results])),
        max_radius_mm=float(agg([r["max_radius_mm"] for r in results])),
        top_radius_mm=float(agg([r["top_radius_mm"] for r in results])),
        base_radius_mm=bottom_radius_mm(cfg),
        threshold_used=thr,
        pieces=[public_fields(r) for r in results],
    )

    # ---- outputs -------------------------------------------------------------
    images: dict[str, np.ndarray] = {}
    if out["save_stages"]:
        for r in results:
            stages[f"5_deskew_piece{r['piece']}"] = draw_deskew_stage(r["_rot_img"], r["_rot_mask"], r["_prof"],
                                                                      r, r["piece"])
        stages["6_profile"] = draw_profile_plot(results)
        images.update({f"stage{k}": v for k, v in stages.items()})
    if out["save_overlay"]:
        images["overlay"] = draw_overlay(img, pieces, split_cols, [r["_base_line"] for r in results], results, summary)
    for name, im in images.items():
        cv2.imwrite(str(out_dir / f"{stem}_{name}.png"), im if name == "stage6_profile" else shrink(im, f))
    if out["save_profile_csv"]:
        for r in results:
            with open(out_dir / f"{stem}_piece{r['piece']}_profile.csv", "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["z_mm", "r_mm"])
                wr.writerows((f"{z:.3f}", f"{rad:.3f}") for z, rad in zip(r["z_mm"][::-1], r["r_mm"][::-1]))
    if out["save_json"]:
        with open(out_dir / f"{stem}_result.json", "w") as fh:
            json.dump(summary, fh, indent=2, default=_json_default)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="input photographs (default: image.input_pattern in image.input_dir)")
    ap.add_argument("--config", "-c", default=None, help="YAML parameter file (default: built-in defaults)")
    ap.add_argument("--bottom-radius", type=float, default=None, help="override geometry.bottom_radius")
    ap.add_argument("--out-dir", default=None, help="override output.out_dir")
    ap.add_argument("--dump-default-config", action="store_true", help="print the default parameter file and exit")
    args = ap.parse_args(argv)

    if args.dump_default_config:
        sys.stdout.write(DEFAULT_CONFIG_YAML)
        return 0
    cfg = apply_cli_overrides(load_config(args.config), args.bottom_radius, args.out_dir)

    print(f"{'image':<22} {'pieces':>6} {'V [cm3]':>9} {'spread %':>9} {'H [mm]':>8} {'Rmax [mm]':>10} {'Rtop [mm]':>10}")
    for p in resolve_images(args.images, cfg):
        s = process_image(p, cfg)
        print(f"{p.name:<22} {s['n_pieces']:>6} {s['volume_cm3']:>9.1f} {s['spread_percent']:>9.1f} "
              f"{s['height_mm']:>8.1f} {s['max_radius_mm']:>10.1f} {s['top_radius_mm']:>10.1f}")
        for r in s["pieces"]:
            print(f"    piece {r['piece']}: V={r['volume_cm3']:.1f} cm3  H={r['height_mm']:.1f} mm  "
                  f"base={r['base_width_px']:.0f} px ({r['base_model']}, tilt {r['camera_tilt_deg']:.1f} deg)  "
                  f"scale={r['mm_per_px']:.4f} mm/px  skew={r['skew_deg']:.2f} deg")
    print(f"outputs written to {cfg['output']['out_dir']}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
