#!/usr/bin/env python3
"""
Crust analysis: colour / browning of the uncut cake surface and crust thickness on the cut faces.

Part A - surface photos (crust.surface_pattern, e.g. *-CRUST.jpg):
    white balance on the studio background -> CIELAB -> mean L*, a*, b*, browning index (BI),
    colour uniformity, dark-crust fraction, BI per height band, and dE against the crumb colour
    of the same cake when its cut-face photo is available.

Part B - cut-face photos (crust.face_pattern, e.g. *-CRUMB.jpg):
    colour-vs-depth profile from the outline inwards (distance transform), separately for the
    top, side and bottom crust; crust thickness where the profile crosses the crust/crumb
    midpoint (or the literature L*/dE thresholds); crust area fraction of the section.

Browning index (Buera et al. 1986):  BI = 100 (x - 0.31) / 0.172,
    x = (a* + 1.75 L*) / (5.645 L* + a* - 3.012 b*).
Colour difference:                  dE = sqrt(dL*^2 + da*^2 + db*^2).

Usage:
    python cake_crust.py [IMG ...] [--config params.yaml] [--out-dir DIR]
    (without images: every surface_pattern and face_pattern file in image.input_dir)
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import cake_volume as cvol
from cake_porosity import draw_bars

REGIONS = ("top", "side", "bottom")
REGION_CODE = {"top": 0, "side": 1, "bottom": 2, "cut": 3}
REGION_COLORS = {"top": (0, 0, 255), "side": (0, 200, 0), "bottom": (255, 0, 0), "cut": (128, 128, 128)}


# --------------------------------------------------------------------------- #
# Colour helpers
# --------------------------------------------------------------------------- #
def srgb_value_for_L(L_star: float) -> float:
    """8-bit sRGB grey value whose CIE lightness is L_star."""
    Y = ((L_star + 16.0) / 116.0) ** 3 if L_star > 8 else L_star / 903.3
    v = 1.055 * Y ** (1 / 2.4) - 0.055 if Y > 0.0031308 else 12.92 * Y
    return 255.0 * v


def white_balance(img: np.ndarray, cake_mask: np.ndarray, cr: dict) -> tuple[np.ndarray, np.ndarray]:
    """Scale the channels so the bright studio background is neutral grey (and, with
    background_target_L, has that lightness); returns (image, per-channel gains)."""
    if str(cr["white_balance"]).lower() == "none":
        return img, np.ones(3)
    bg = img[cake_mask == 0].astype(np.float32)
    brightness = bg.sum(axis=1)
    lo, hi = np.percentile(brightness, [cr["background_percentile"], min(100, cr["background_percentile"] + 5)])
    ref = bg[(brightness >= lo) & (brightness <= hi)].mean(axis=0)
    target = ref.mean() if cr["background_target_L"] is None else srgb_value_for_L(float(cr["background_target_L"]))
    gains = target / np.maximum(ref, 1.0)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8), gains


def to_lab(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BGR uint8 -> CIE L* (0-100), a*, b* as float32 arrays (sRGB / D65 as assumed by OpenCV)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[..., 0] * (100.0 / 255.0), lab[..., 1] - 128.0, lab[..., 2] - 128.0


def browning_index(L, a, b):
    """Browning index of Buera et al. (1986); NaN where the formula is undefined (very dark, saturated pixels)."""
    denom = np.asarray(5.645 * L + a - 3.012 * b, dtype=np.float32)
    ok = denom > 1.0
    x = np.where(ok, (a + 1.75 * L) / np.where(ok, denom, 1.0), np.nan)
    bi = 100.0 * (x - 0.31) / 0.172
    return np.where((bi >= 0) & (bi <= 400), bi, np.nan)


def delta_e(L, a, b, ref) -> np.ndarray:
    return np.sqrt((L - ref[0]) ** 2 + (a - ref[1]) ** 2 + (b - ref[2]) ** 2)


def mean_lab(L, a, b, sel) -> tuple[float, float, float]:
    return float(L[sel].mean()), float(a[sel].mean()), float(b[sel].mean())


# --------------------------------------------------------------------------- #
# Part A - surface colour of the uncut cake
# --------------------------------------------------------------------------- #
def analyse_surface(path: Path, cfg: dict, crumb_ref: tuple | None, stages: dict) -> dict:
    cr = cfg["crust"]
    img = cvol.load_image(path, cfg)
    mask, _ = cvol.segment_cake(img, cfg, {})
    img_wb, gains = white_balance(img, mask, cr)
    pieces, _ = cvol.split_pieces(mask, cfg, {})
    res = max(cvol.analyse_pieces(img_wb, pieces, cfg), key=lambda r: (r["_rot_mask"] > 0).sum())
    mm, prof = res["mm_per_px"], res["_prof"]
    rot_mask, rot_img = res["_rot_mask"], res["_rot_img"]

    # region: silhouette (holes filled) minus edge and base bands
    roi = cvol.fill_holes(rot_mask)
    roi[prof["base_row"] + 1 - int(round(cr["surface_base_margin_mm"] / mm)):, :] = 0
    k = cvol.odd_kernel(2 * cr["surface_margin_mm"] / mm + 1)
    roi = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    sel = roi > 0

    L, a, b = to_lab(rot_img)
    BI = browning_index(L, a, b)
    lab_mean = mean_lab(L, a, b, sel)
    dE_px = delta_e(L, a, b, crumb_ref) if crumb_ref is not None else None
    metrics = dict(
        L_mean=lab_mean[0], a_mean=lab_mean[1], b_mean=lab_mean[2],
        L_std=float(L[sel].std()),
        BI_mean=float(np.nanmean(BI[sel])), BI_std=float(np.nanstd(BI[sel])),
        BI_of_mean_colour=float(browning_index(*lab_mean)),
        dark_fraction=float(np.mean(L[sel] < cr["dark_L_threshold"])),
        BI_valid_fraction=float(np.isfinite(BI[sel]).mean()),
        dE_to_crumb=float(dE_px[sel].mean()) if dE_px is not None else None,
        dE_of_mean_colour=float(delta_e(*lab_mean, crumb_ref)) if crumb_ref is not None else None,
        surface_area_cm2=float(sel.sum()) * mm * mm / 100.0,
        white_balance_gains=[float(g) for g in gains],
        mm_per_px=mm, base_model=res["base_model"], camera_tilt_deg=res["camera_tilt_deg"],
    )
    # browning index per height band, from the base upwards
    dz = mm / np.cos(np.radians(res["camera_tilt_deg"]))
    bin_px = max(1, int(round(cr["z_bin_mm"] / dz)))
    bands = []
    y_hi = prof["base_row"] + 1
    while y_hi > prof["top_row"]:
        y_lo = max(prof["top_row"], y_hi - bin_px)
        band_sel = sel[y_lo:y_hi]
        if band_sel.sum() > 0:
            bands.append(dict(z_lo_mm=(prof["base_row"] + 1 - y_hi) * dz, z_hi_mm=(prof["base_row"] + 1 - y_lo) * dz,
                              BI_mean=float(np.nanmean(BI[y_lo:y_hi][band_sel])),
                              L_mean=float(L[y_lo:y_hi][band_sel].mean())))
        y_hi = y_lo

    if cfg["output"]["save_stages"]:
        ys, xs = np.nonzero(rot_mask)
        pad = int(0.05 * (ys.max() - ys.min()))
        y0, y1, x0, x1 = max(0, ys.min() - pad), ys.max() + pad, max(0, xs.min() - pad), xs.max() + pad
        vis = rot_img[y0:y1, x0:x1].copy()
        cnts, _ = cv2.findContours(roi[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 200, 0), max(2, vis.shape[0] // 400))
        fs = cvol.font_scale(vis)
        cvol.put_text(vis, f"L*={metrics['L_mean']:.1f} a*={metrics['a_mean']:.1f} b*={metrics['b_mean']:.1f}  "
                           f"BI={metrics['BI_mean']:.0f}", (10, int(35 * fs)), fs)
        stages["cstage1_surface_wb"] = vis
        heat = np.clip(np.nan_to_num(BI[y0:y1, x0:x1]), 0, 150) / 150.0 * 255.0
        heat = cv2.applyColorMap(heat.astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~sel[y0:y1, x0:x1] | ~np.isfinite(BI[y0:y1, x0:x1])] = (255, 255, 255)
        cvol.put_text(heat, "browning index: black = 0 (pale) .. yellow = 150+ (brown); white = undefined/outside",
                      (10, int(35 * fs)), fs)
        stages["cstage2_surface_bi"] = heat
        stages["cstage3_surface_L_bands"] = draw_bars([bd["L_mean"] for bd in bands],
                                                       [f"{bd['z_lo_mm']:.0f}" for bd in bands],
                                                       f"{path.stem}: surface lightness L* vs height above base [mm]"
                                                       "  (lower = browner)", "L*", color=(0, 165, 255))
    return dict(image=str(path), kind="surface", **metrics, bands=bands)


# --------------------------------------------------------------------------- #
# Part B - crust thickness on the cut faces
# --------------------------------------------------------------------------- #
def outline_regions(face: np.ndarray, base_row: int, cut_mask: np.ndarray, mm: float, cr: dict) -> np.ndarray:
    """Region code (top/side/bottom/cut, -1 elsewhere) of the background ring around the face."""
    ring = (cv2.dilate(face, np.ones((3, 3), np.uint8)) > 0) & (face == 0)
    blurred = cv2.GaussianBlur(face.astype(np.float32), (0, 0), 2.0 / mm)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=5)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=5)
    up = gy / np.maximum(np.sqrt(gx ** 2 + gy ** 2), 1e-6)  # outward normal = -grad; its "up" component = +gy/|g|
    region = np.full(face.shape, -1, np.int8)
    region[ring] = REGION_CODE["side"]
    region[ring & (up >= np.cos(np.radians(cr["top_normal_deg"])))] = REGION_CODE["top"]
    rows = np.arange(face.shape[0])[:, None]
    region[ring & (rows >= base_row + 1 - int(round(cr["bottom_band_mm"] / mm)))] = REGION_CODE["bottom"]
    region[ring & (cv2.dilate(cut_mask, np.ones((7, 7), np.uint8)) > 0)] = REGION_CODE["cut"]
    return region


def depth_profile(depth, region_map, L, a, b, code: int, crumb_ref, cr: dict) -> list[dict]:
    """Mean colour per depth bin (from the outline inwards) for one outline region."""
    step, dmax = cr["thickness_step_mm"], cr["thickness_max_mm"]
    sel = (region_map == code) & (depth <= dmax)
    if sel.sum() == 0:
        return []
    bins = np.floor(depth[sel] / step).astype(int)
    n = int(np.ceil(dmax / step))
    counts = np.bincount(bins, minlength=n)[:n]
    sums = [np.bincount(bins, weights=c[sel], minlength=n)[:n] for c in (L, a, b)]
    out = []
    for i in range(n):
        if counts[i] < 5:
            continue
        Lm, am, bm = (s[i] / counts[i] for s in sums)
        out.append(dict(depth_mm=(i + 0.5) * step, L=float(Lm), a=float(am), b=float(bm),
                        dE=float(delta_e(Lm, am, bm, crumb_ref)), n_px=int(counts[i])))
    return out


def crust_thickness(profile: list[dict], cr: dict) -> tuple[float, bool]:
    """Depth of the crust/crumb boundary from a colour-vs-depth profile; (thickness, reached_max)."""
    if not profile:
        return float("nan"), False
    d = np.array([p["depth_mm"] for p in profile])
    dE = np.array([p["dE"] for p in profile])
    L = np.array([p["L"] for p in profile])
    rule = str(cr["thickness_rule"]).lower()
    if rule == "midpoint":
        outer = np.flatnonzero(d <= cr["outer_band_mm"])
        i0 = outer[np.argmax(dE[outer])] if len(outer) else 0
        below = np.flatnonzero((dE < 0.5 * dE[i0]) & (np.arange(len(d)) > i0))
        return (float(d[below[0]]), False) if len(below) else (float(d[-1]), True)
    if rule == "threshold":
        is_crust = (L < cr["crust_L_max"]) & (dE > cr["crust_dE_min"])
        if not is_crust[0]:
            return 0.0, False
        first_crumb = np.flatnonzero(~is_crust)
        return (float(d[first_crumb[0]]), False) if len(first_crumb) else (float(d[-1]), True)
    raise ValueError(f"crust.thickness_rule must be midpoint or threshold, got '{rule}'")


def analyse_face(res: dict, cut_mask: np.ndarray, cfg: dict, stages: dict) -> tuple[dict, list[dict]]:
    """Crust thickness and colour of one deskewed cut face; returns (metrics, depth profiles)."""
    cr = cfg["crust"]
    idx, prof, mm = res["piece"], res["_prof"], res["mm_per_px"]
    ys, xs = np.nonzero(res["_rot_mask"])
    pad = 20
    y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
    y1, x1 = ys.max() + pad, xs.max() + pad
    mask, img = res["_rot_mask"][y0:y1, x0:x1], res["_rot_img"][y0:y1, x0:x1]
    cut = cvol.rotate_like(cut_mask, res["_rot_matrix"], True)[y0:y1, x0:x1]
    base_row = prof["base_row"] - y0

    face = cvol.fill_holes(mask)
    face[base_row + 1:, :] = 0
    region_ring = outline_regions(face, base_row, cut, mm, cr)
    dist, labels = cv2.distanceTransformWithLabels(face, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    region_of_label = np.full(int(labels.max()) + 1, -1, np.int8)
    ring = region_ring >= 0
    region_of_label[labels[ring]] = region_ring[ring]
    region_map = np.where(face > 0, region_of_label[labels], -1)
    depth = dist * mm

    L, a, b = to_lab(img)
    inside = face > 0
    crumb_sel = inside & (depth > cr["thickness_max_mm"])
    if crumb_sel.sum() < 100:
        raise RuntimeError("piece too small for the crust analysis: lower crust.thickness_max_mm")
    crumb_ref = mean_lab(L, a, b, crumb_sel)

    profiles, thickness, reached = {}, {}, {}
    for name in REGIONS:
        profiles[name] = depth_profile(depth, region_map, L, a, b, REGION_CODE[name], crumb_ref, cr)
        thickness[name], reached[name] = crust_thickness(profiles[name], cr)
    crust_px = np.zeros_like(inside)
    for name in REGIONS:
        if np.isfinite(thickness[name]):
            crust_px |= (region_map == REGION_CODE[name]) & (depth <= thickness[name])
    valid = [t for t in thickness.values() if np.isfinite(t)]
    crust_ref = mean_lab(L, a, b, crust_px) if crust_px.any() else (float("nan"),) * 3
    metrics = dict(
        piece=idx, mm_per_px=mm,
        thickness_top_mm=thickness["top"], thickness_side_mm=thickness["side"], thickness_bottom_mm=thickness["bottom"],
        thickness_mean_mm=float(np.mean(valid)) if valid else float("nan"),
        reached_max_depth={k: bool(v) for k, v in reached.items()},
        crust_area_fraction=float(crust_px.sum() / inside.sum()),
        face_area_cm2=float(inside.sum()) * mm * mm / 100.0,
        crumb_L=crumb_ref[0], crumb_a=crumb_ref[1], crumb_b=crumb_ref[2],
        crumb_BI=float(browning_index(*crumb_ref)),
        crust_L=crust_ref[0], crust_a=crust_ref[1], crust_b=crust_ref[2],
        crust_BI=float(browning_index(*crust_ref)),
        crust_dE_to_crumb=float(delta_e(*crust_ref, crumb_ref)),
    )
    if cfg["output"]["save_stages"]:
        vis = img.copy()
        t = max(2, vis.shape[0] // 400)
        for name, code in REGION_CODE.items():
            band = cv2.dilate((region_ring == code).astype(np.uint8), np.ones((2 * t + 1, 2 * t + 1), np.uint8))
            vis[band > 0] = REGION_COLORS[name]
        cnts, _ = cv2.findContours((inside & ~crust_px).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 255), t)
        fs = cvol.font_scale(vis)
        cvol.put_text(vis, f"piece {idx}: crust top {thickness['top']:.1f}  side {thickness['side']:.1f}  "
                           f"bottom {thickness['bottom']:.1f} mm", (10, int(35 * fs)), fs)
        cvol.put_text(vis, "red=top  green=side  blue=bottom  grey=cut edge  yellow=crust/crumb boundary",
                      (10, int(75 * fs)), fs)
        stages[f"cstage4_face_regions_piece{idx}"] = vis
        stages[f"cstage5_face_depth_profile_piece{idx}"] = draw_depth_profiles(profiles, thickness, cr, idx)
    return metrics, [dict(piece=idx, region=name, **p) for name in REGIONS for p in profiles[name]]


def draw_depth_profiles(profiles: dict, thickness: dict, cr: dict, idx: int, size=(1200, 700)) -> np.ndarray:
    """dE-to-crumb (solid) and L* (dashed) versus depth for the three outline regions."""
    W, H = size
    m = 90
    vis = np.full((H, W, 3), 255, np.uint8)
    x_max = cr["thickness_max_mm"]
    y_max = max(max((p["dE"] for pr in profiles.values() for p in pr), default=1.0), 1.0) * 1.1

    def to_px(x, y):
        return int(m + x / x_max * (W - 2 * m)), int(H - m - y / y_max * (H - 2 * m))

    cv2.rectangle(vis, (m, m), (W - m, H - m), cvol.BLACK, 1)
    for x in np.arange(0, x_max + 1e-6, 1.0):
        px, _ = to_px(x, 0)
        cv2.line(vis, (px, H - m), (px, H - m + 8), cvol.BLACK, 1)
        cvol.put_text(vis, f"{x:.0f}", (px - 8, H - m + 30), 0.5)
    for y in np.linspace(0, y_max, 6):
        _, py = to_px(0, y)
        cv2.line(vis, (m - 8, py), (m, py), cvol.BLACK, 1)
        cvol.put_text(vis, f"{y:.0f}", (m - 45, py + 5), 0.5)
    cvol.put_text(vis, "depth from outline [mm]", (W // 2 - 100, H - 20), 0.7)
    cvol.put_text(vis, "dE to crumb", (10, 40), 0.7)
    for k, name in enumerate(REGIONS):
        pr = profiles[name]
        if not pr:
            continue
        color = REGION_COLORS[name]
        pts = np.array([to_px(p["depth_mm"], p["dE"]) for p in pr], np.int32)
        cv2.polylines(vis, [pts], False, color, 2)
        if np.isfinite(thickness[name]):
            px, _ = to_px(thickness[name], 0)
            cv2.line(vis, (px, m), (px, H - m), color, 1)
        cvol.put_text(vis, f"{name}: {thickness[name]:.1f} mm", (W - m - 260, m + 30 + 30 * k), 0.7, color)
    cvol.put_text(vis, f"piece {idx}", (m + 10, m + 30), 0.7)
    return vis


def analyse_face_image(path: Path, cfg: dict, stages: dict) -> dict:
    cr = cfg["crust"]
    img = cvol.load_image(path, cfg)
    mask, _ = cvol.segment_cake(img, cfg, {})
    img_wb, gains = white_balance(img, mask, cr)
    pieces, split_cols = cvol.split_pieces(mask, cfg, {})
    results = cvol.analyse_pieces(img_wb, pieces, cfg)
    per_piece, profiles = [], []
    for res, piece in zip(results, pieces):
        cut = np.zeros_like(piece)
        for x in split_cols:
            cut[:, max(0, x - 2):x + 3] = piece[:, max(0, x - 2):x + 3]
        m, pr = analyse_face(res, cut, cfg, stages)
        per_piece.append(m)
        profiles.extend(pr)
    summary = dict(image=str(path), kind="face", n_faces=len(per_piece), white_balance_gains=[float(g) for g in gains])
    for key in ("thickness_top_mm", "thickness_side_mm", "thickness_bottom_mm", "thickness_mean_mm",
                "crust_area_fraction", "crust_L", "crust_a", "crust_b", "crust_BI", "crust_dE_to_crumb",
                "crumb_L", "crumb_a", "crumb_b", "crumb_BI"):
        summary[key] = float(np.nanmean([m[key] for m in per_piece]))
    summary["pieces"] = per_piece
    summary["_profiles"] = profiles
    return summary


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def write_outputs(summary: dict, stages: dict, cfg: dict, stem: str) -> None:
    out = cfg["output"]
    out_dir = Path(out["out_dir"])
    if out["save_stages"]:
        f = float(out["image_downscale"])
        for name, im in stages.items():
            is_plot = name.startswith(("cstage3", "cstage5"))
            cv2.imwrite(str(out_dir / f"{stem}_{name}.png"), im if is_plot else cvol.shrink(im, f))
    if out["save_profile_csv"]:
        if summary["kind"] == "face":
            with open(out_dir / f"{stem}_crust_profile.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=["piece", "region", "depth_mm", "L", "a", "b", "dE", "n_px"])
                wr.writeheader()
                wr.writerows({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in p.items()}
                             for p in summary["_profiles"])
        else:
            with open(out_dir / f"{stem}_crust_bands.csv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=["z_lo_mm", "z_hi_mm", "BI_mean", "L_mean"])
                wr.writeheader()
                wr.writerows({k: f"{v:.3f}" for k, v in bd.items()} for bd in summary["bands"])
    if out["save_json"]:
        with open(out_dir / f"{stem}_crust.json", "w") as fh:
            json.dump({k: v for k, v in summary.items() if not k.startswith("_")}, fh, indent=2,
                      default=cvol._json_default)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="surface and/or cut-face photographs (default: both patterns in "
                                              "image.input_dir); each file is classified by crust.face_pattern")
    ap.add_argument("--config", "-c", default=None, help="YAML parameter file (default: built-in defaults)")
    ap.add_argument("--bottom-radius", type=float, default=None, help="override geometry.bottom_radius")
    ap.add_argument("--out-dir", default=None, help="override output.out_dir")
    args = ap.parse_args(argv)
    cfg = cvol.apply_cli_overrides(cvol.load_config(args.config), args.bottom_radius, args.out_dir)
    cr = cfg["crust"]
    Path(cfg["output"]["out_dir"]).mkdir(parents=True, exist_ok=True)

    if args.images:
        images = [Path(p) for p in args.images]
    else:
        images = (cvol.resolve_images([], cfg, cr["face_pattern"]) + cvol.resolve_images([], cfg, cr["surface_pattern"]))
    faces = [p for p in images if fnmatch.fnmatch(p.name.lower(), str(cr["face_pattern"]).lower())]
    surfaces = [p for p in images if p not in faces]

    crumb_refs: dict[str, tuple] = {}
    if faces:
        print("cut faces: crust thickness [mm] and colour")
        print(f"{'image':<22} {'top':>6} {'side':>6} {'bottom':>7} {'mean':>6} {'area %':>7} {'crust L*':>9} "
              f"{'crust BI':>9} {'crumb L*':>9} {'dE':>6}")
    for p in faces:
        stages: dict = {}
        s = analyse_face_image(p, cfg, stages)
        write_outputs(s, stages, cfg, p.stem)
        crumb_refs[p.stem.split("-")[0]] = (s["crumb_L"], s["crumb_a"], s["crumb_b"])
        print(f"{p.name:<22} {s['thickness_top_mm']:>6.2f} {s['thickness_side_mm']:>6.2f} {s['thickness_bottom_mm']:>7.2f} "
              f"{s['thickness_mean_mm']:>6.2f} {100 * s['crust_area_fraction']:>7.1f} {s['crust_L']:>9.1f} "
              f"{s['crust_BI']:>9.0f} {s['crumb_L']:>9.1f} {s['crust_dE_to_crumb']:>6.1f}")
    if surfaces:
        print("\nsurfaces: crust colour (white-balanced CIELAB) and browning index")
        print(f"{'image':<22} {'L*':>6} {'a*':>6} {'b*':>6} {'BI':>6} {'BI std':>7} {'dark %':>7} {'dE crumb':>9}")
    for p in surfaces:
        stages = {}
        ref = crumb_refs.get(p.stem.split("-")[0])
        s = analyse_surface(p, cfg, ref, stages)
        write_outputs(s, stages, cfg, p.stem)
        de = f"{s['dE_to_crumb']:>9.1f}" if s["dE_to_crumb"] is not None else f"{'-':>9}"
        print(f"{p.name:<22} {s['L_mean']:>6.1f} {s['a_mean']:>6.1f} {s['b_mean']:>6.1f} {s['BI_mean']:>6.0f} "
              f"{s['BI_std']:>7.1f} {100 * s['dark_fraction']:>7.1f} {de}")
    print(f"outputs written to {cfg['output']['out_dir']}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
