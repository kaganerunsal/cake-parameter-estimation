#!/usr/bin/env python3
"""
Crumb-grain (porosity) analysis of cake cut faces.

Re-uses the segmentation / splitting / deskewing / scaling stages of cake_volume.py
and then analyses the crumb texture of every cut face:

    1. crumb region  = piece outline minus crust and base margins
    2. flattened image = grey level / local illumination (Gaussian, normalised inside the cake)
    3. pore mask     = dark (shadowed) cavities by Otsu / adaptive / combined / k-means threshold,
                       touching cells separated by a distance-transform watershed
    4. per-pore measurements (area, equivalent diameter, aspect ratio, position)
    5. metrics: 2-D porosity (area fraction), cell density, cell-size distribution,
       large-pore share, mean wall / cell intercept length, uniformity, texture (GLCM),
       porosity vs. height, and, if the cake mass is known, the gravimetric void fraction
       eps = 1 - (m / V) / rho_solid   with V from the volume pipeline.

Optical porosity counts only the cells that the knife opened and that show as shadow,
so absolute values are biased low and depend on lighting.  Use them to *compare* cakes
photographed in the same setup; the gravimetric value is the physically complete one.

Usage:
    python cake_porosity.py [IMG ...] [--config params.yaml] [--mass-g M] [--out-dir DIR]
    (without images: every image.input_pattern file in image.input_dir)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import cake_volume as cvol

PORE_SMALL = (255, 80, 0)   # BGR: blue
PORE_LARGE = (0, 0, 255)    # red
ROI_COLOR = (0, 200, 0)     # green
PORE_CSV_KEYS = ["piece", "id", "area_mm2", "eq_diameter_mm", "perimeter_mm", "circularity", "aspect_ratio",
                 "orientation_deg", "x_mm", "z_mm"]


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def crumb_roi(rot_mask: np.ndarray, base_row: int, mm_per_px: float, po: dict) -> np.ndarray:
    """Cut-face region: outline (holes filled) minus the crust margin, the base margin and rows below the base."""
    roi = cvol.fill_holes(rot_mask) if po["roi_fill_holes"] else rot_mask.copy()
    base_rows = int(round(po["base_margin_mm"] / mm_per_px))
    roi[max(0, base_row + 1 - base_rows):, :] = 0
    k = cvol.odd_kernel(2 * po["crust_margin_mm"] / mm_per_px + 1)
    return cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def flatten_illumination(gray: np.ndarray, piece_mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """Divide by a Gaussian illumination model estimated from cake pixels only (normalised convolution)."""
    m = (piece_mask > 0).astype(np.float32)
    g = gray.astype(np.float32) * m
    bg = cv2.GaussianBlur(g, (0, 0), sigma_px) / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma_px), 1e-3)
    level = float(bg[piece_mask > 0].mean())
    flat = g / np.maximum(bg, 1.0) * level
    flat[piece_mask == 0] = level
    return np.clip(flat, 0, 255).astype(np.uint8)


def threshold_pores(flat: np.ndarray, inside: np.ndarray, mm_per_px: float, po: dict) -> tuple[np.ndarray, float]:
    """Boolean pore mask by the configured rule; also the global threshold (nan for adaptive)."""
    method = str(po["method"]).lower()
    if method not in ("otsu", "adaptive", "combined", "kmeans"):
        raise ValueError(f"porosity.method must be otsu, adaptive, combined or kmeans, got '{method}'")
    thr = float("nan")
    pores = np.zeros_like(inside)
    if method in ("otsu", "combined"):
        thr, _ = cv2.threshold(flat[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        pores = (flat < thr) & inside
    if method in ("adaptive", "combined"):
        block = cvol.odd_kernel(po["adaptive_block_mm"] / mm_per_px)
        th = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                   block, float(po["adaptive_offset"]))
        pores |= (th > 0) & inside
    if method == "kmeans":
        data = flat[inside].astype(np.float32).reshape(-1, 1)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, labels, centers = cv2.kmeans(data, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        pores[inside] = labels.ravel() == int(np.argmin(centers.ravel()))
        thr = float(centers.ravel().mean())
    return pores, thr


def split_touching_pores(pores: np.ndarray, min_dist_px: float) -> np.ndarray:
    """Marker-controlled watershed on the distance transform: separates cells that touch in the mask."""
    dist = cv2.distanceTransform(pores, cv2.DIST_L2, 5)
    k = cvol.odd_kernel(2 * min_dist_px + 1)
    local_max = dist == cv2.dilate(dist, np.ones((k, k), np.uint8))
    seeds = local_max & (dist >= 0.4 * min_dist_px) & (pores > 0)
    # every component keeps at least one seed (its distance maximum)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pores, connectivity=8)
    has_seed = np.zeros(n, bool)
    has_seed[np.unique(lab[seeds])] = True
    for i in np.flatnonzero(~has_seed[1:]) + 1:
        x, y, w, h, _ = stats[i]
        sub = np.where(lab[y:y + h, x:x + w] == i, dist[y:y + h, x:x + w], -1.0)
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        seeds[y + iy, x + ix] = True
    _, markers = cv2.connectedComponents(seeds.astype(np.uint8), connectivity=8)
    markers = markers.astype(np.int32) + 1      # seeds -> 2.., background -> 1
    markers[(pores > 0) & ~seeds] = 0           # unknown: pore pixels to be flooded
    inverted = (255.0 - cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)  # ridges low
    surface = cv2.cvtColor(inverted, cv2.COLOR_GRAY2BGR)
    boundary = (cv2.watershed(surface, markers) == -1).astype(np.uint8)
    boundary = cv2.dilate(boundary, np.ones((3, 3), np.uint8))
    out = pores.copy()
    out[boundary > 0] = 0
    return out


def segment_pores(flat: np.ndarray, roi: np.ndarray, mm_per_px: float, cfg: dict) -> tuple[np.ndarray, float]:
    """Binary pore mask (255) inside the ROI and the global threshold used."""
    po = cfg["porosity"]
    sig = po["pre_smooth_mm"] / mm_per_px
    if sig >= 0.5:
        flat = cv2.GaussianBlur(flat, (0, 0), sig)
    pores, thr = threshold_pores(flat, roi > 0, mm_per_px, po)
    pores = pores.astype(np.uint8) * 255

    k = po["pore_open_px"] * cfg["image"]["downscale"]
    if k >= 2:
        k = cvol.odd_kernel(k)
        pores = cv2.morphologyEx(pores, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    min_area_px = po["min_pore_area_mm2"] / mm_per_px ** 2
    pores = cvol.fill_holes(cvol.keep_large_components(pores, min_area_px))  # islands of wall inside a pore
    pores[roi == 0] = 0
    if po["split_touching"]:
        pores = split_touching_pores(pores, po["watershed_min_distance_mm"] / mm_per_px)
        pores = cvol.keep_large_components(pores, min_area_px)  # fragments left by the split
    return pores, thr


def measure_pores(pores: np.ndarray, base_row: int, axis_x: float, mm_per_px: float, dz: float
                  ) -> tuple[list[dict], np.ndarray]:
    """One record per pore (mm units, z above the base, x from the axis) and the label image."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(pores, connectivity=8)
    records = []
    for i in range(1, n):
        x, y, w, h, area_px = stats[i]
        sub = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        perim = cv2.arcLength(cnt, True) * mm_per_px
        aspect, angle = 1.0, 0.0
        if len(cnt) >= 5:
            _, (d1, d2), angle = cv2.fitEllipse(cnt)
            if min(d1, d2) > 0:
                aspect = max(d1, d2) / min(d1, d2)
        area = float(area_px) * mm_per_px ** 2
        records.append(dict(
            id=i,
            area_mm2=area,
            eq_diameter_mm=2.0 * np.sqrt(area / np.pi),
            perimeter_mm=perim,
            circularity=4 * np.pi * area / perim ** 2 if perim > 0 else 0.0,
            aspect_ratio=float(aspect),
            orientation_deg=float(angle),
            x_mm=(cents[i][0] - axis_x) * mm_per_px,
            z_mm=(base_row - cents[i][1]) * dz,
        ))
    return records, labels


def glcm_features(flat: np.ndarray, roi: np.ndarray, offset_px: int, levels: int = 32) -> dict:
    """Grey-level co-occurrence contrast / homogeneity / energy, averaged over 0 and 90 degrees."""
    q = (flat.astype(np.int32) * levels) // 256
    inside = roi > 0
    d = max(1, int(offset_px))
    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    feats = []
    for a, b, valid in (
        (q[:, :-d], q[:, d:], inside[:, :-d] & inside[:, d:]),
        (q[:-d, :], q[d:, :], inside[:-d, :] & inside[d:, :]),
    ):
        hist, _, _ = np.histogram2d(a[valid], b[valid], bins=levels, range=[[0, levels], [0, levels]])
        P = hist / max(hist.sum(), 1.0)
        feats.append(dict(contrast=np.sum((i - j) ** 2 * P),
                          homogeneity=np.sum(P / (1.0 + np.abs(i - j))),
                          energy=np.sum(P ** 2)))
    return {k: float(np.mean([f[k] for f in feats])) for k in feats[0]}


def porosity_vs_height(pores: np.ndarray, roi: np.ndarray, base_row: int, top_row: int,
                       mm_per_px: float, dz: float, z_bin_mm: float) -> list[dict]:
    """Pore area fraction in horizontal bands of z_bin_mm, from the base upwards."""
    bin_px = max(1, int(round(z_bin_mm / dz)))
    bands = []
    y_hi = base_row + 1
    while y_hi > top_row:
        y_lo = max(top_row, y_hi - bin_px)
        roi_px = float((roi[y_lo:y_hi] > 0).sum())
        if roi_px > 0:
            bands.append(dict(z_lo_mm=(base_row + 1 - y_hi) * dz, z_hi_mm=(base_row + 1 - y_lo) * dz,
                              porosity_percent=100.0 * (pores[y_lo:y_hi] > 0).sum() / roi_px,
                              roi_area_mm2=roi_px * mm_per_px ** 2))
        y_hi = y_lo
    return bands


def pore_metrics(records: list[dict], perimeter_mm: float, roi_area_mm2: float, large_pore_mm: float) -> dict:
    """Summary metrics of a set of pores inside a region of roi_area_mm2."""
    areas = np.array([r["area_mm2"] for r in records])
    diam = np.array([r["eq_diameter_mm"] for r in records])
    pore_area = float(areas.sum())
    wall_area = roi_area_mm2 - pore_area
    large = diam > large_pore_mm
    nan = float("nan")
    pct = (lambda q: float(np.percentile(diam, q))) if len(diam) else (lambda q: nan)
    return dict(
        roi_area_cm2=roi_area_mm2 / 100.0,
        porosity_2d_percent=100.0 * pore_area / roi_area_mm2 if roi_area_mm2 > 0 else nan,
        n_cells=len(records),
        cell_density_per_cm2=100.0 * len(records) / roi_area_mm2 if roi_area_mm2 > 0 else nan,
        mean_cell_area_mm2=float(areas.mean()) if len(areas) else nan,
        cell_area_cv=float(areas.std() / areas.mean()) if len(areas) > 1 and areas.mean() > 0 else nan,
        d10_mm=pct(10), d50_mm=pct(50), d90_mm=pct(90),
        large_pore_count=int(large.sum()),
        large_pore_area_fraction=float(areas[large].sum() / pore_area) if pore_area > 0 else 0.0,
        # stereological mean intercept (chord) lengths, L = pi * A / P  (isotropic 2-D structure)
        mean_cell_intercept_mm=np.pi * pore_area / perimeter_mm if perimeter_mm > 0 else nan,
        mean_wall_thickness_mm=np.pi * wall_area / perimeter_mm if perimeter_mm > 0 else nan,
        pore_perimeter_mm=perimeter_mm,
        pore_area_mm2=pore_area,
    )


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
def draw_pore_overlay(img: np.ndarray, roi: np.ndarray, pores: np.ndarray, large: np.ndarray,
                      m: dict, idx: int) -> np.ndarray:
    """Pores blended onto the cut face (blue = cells, red = large pores), ROI outline and key numbers."""
    ys, xs = np.nonzero(roi)
    pad = int(0.06 * (ys.max() - ys.min()))
    y0, y1 = max(0, ys.min() - pad), min(roi.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(roi.shape[1], xs.max() + pad)
    vis = img[y0:y1, x0:x1].copy()
    color = np.zeros_like(vis)
    color[pores[y0:y1, x0:x1] > 0] = PORE_SMALL
    color[large[y0:y1, x0:x1]] = PORE_LARGE
    blend = cv2.addWeighted(vis, 0.45, color, 0.55, 0)
    sel = pores[y0:y1, x0:x1] > 0
    vis[sel] = blend[sel]
    cnts, _ = cv2.findContours(roi[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, ROI_COLOR, max(2, vis.shape[0] // 400))
    fs = cvol.font_scale(vis)
    cvol.put_text(vis, f"piece {idx}: porosity {m['porosity_2d_percent']:.1f} %  cells {m['cell_density_per_cm2']:.0f}/cm2",
                  (10, int(35 * fs)), fs)
    cvol.put_text(vis, f"d50 {m['d50_mm']:.2f} mm  large-pore share {100 * m['large_pore_area_fraction']:.0f} %  "
                       f"wall {m['mean_wall_thickness_mm']:.2f} mm", (10, int(75 * fs)), fs)
    return vis


def draw_bars(values, labels, title, ylabel, size=(1200, 700), color=(0, 0, 255)) -> np.ndarray:
    """Simple bar chart drawn with OpenCV."""
    W, H = size
    m = 90
    vis = np.full((H, W, 3), 255, np.uint8)
    vmax = max(max(values, default=1.0), 1e-9) * 1.1
    n = max(len(values), 1)
    bw = (W - 2 * m) / n
    cv2.rectangle(vis, (m, m), (W - m, H - m), cvol.BLACK, 1)
    for k, (v, lab) in enumerate(zip(values, labels)):
        xa, xb = int(m + (k + 0.1) * bw), int(m + (k + 0.9) * bw)
        ya = int(H - m - v / vmax * (H - 2 * m))
        cv2.rectangle(vis, (xa, ya), (xb, H - m), color, cv2.FILLED)
        if n <= 30 or k % max(1, n // 15) == 0:
            cvol.put_text(vis, str(lab), (xa, H - m + 25), 0.45)
    for f in np.linspace(0, 1, 6):
        y = int(H - m - f * (H - 2 * m))
        cv2.line(vis, (m - 6, y), (m, y), cvol.BLACK, 1)
        cvol.put_text(vis, f"{f * vmax:.3g}", (m - 70, y + 5), 0.45)
    cvol.put_text(vis, title, (m, 45), 0.8)
    cvol.put_text(vis, ylabel, (10, m - 20), 0.55)
    return vis


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def mass_for(stem: str, po: dict, cli_mass: float | None) -> float | None:
    """Cake mass from the CLI, a global number, or a mapping keyed by stem / stem prefix."""
    if cli_mass is not None:
        return cli_mass
    mg = po["mass_g"]
    if mg is None:
        return None
    if isinstance(mg, (int, float)):
        return float(mg)
    if isinstance(mg, dict):
        for key in (stem, stem.split("-")[0]):
            if key in mg:
                return float(mg[key])
        return None
    raise TypeError("porosity.mass_g must be null, a number or a mapping")


def analyse_face(res: dict, cfg: dict, stages: dict) -> tuple[dict, list[dict], list[dict]]:
    """Porosity analysis of one deskewed piece (a `cake_volume.analyse_pieces` result).

    Returns (metrics, pore records, porosity-vs-height bands).
    """
    po = cfg["porosity"]
    idx, prof, mm = res["piece"], res["_prof"], res["mm_per_px"]
    dz = mm / np.cos(np.radians(res["camera_tilt_deg"]))
    # work on the bounding box of the piece to keep the filters fast
    ys, xs = np.nonzero(res["_rot_mask"])
    pad = 20
    y0, x0 = max(0, ys.min() - pad), max(0, xs.min() - pad)
    y1, x1 = ys.max() + pad, xs.max() + pad
    mask, img = res["_rot_mask"][y0:y1, x0:x1], res["_rot_img"][y0:y1, x0:x1]
    base_row, top_row = prof["base_row"] - y0, prof["top_row"] - y0
    axis_x = float(np.mean((prof["left"] + prof["right"]) / 2.0)) - x0

    roi = crumb_roi(mask, base_row, mm, po)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    flat = flatten_illumination(gray, mask, po["flatten_sigma_mm"] / mm)
    pores, thr = segment_pores(flat, roi, mm, cfg)
    records, labels = measure_pores(pores, base_row, axis_x, mm, dz)
    for r in records:
        r["piece"] = idx
    roi_area_mm2 = float((roi > 0).sum()) * mm ** 2
    metrics = pore_metrics(records, sum(r["perimeter_mm"] for r in records), roi_area_mm2, po["large_pore_mm"])
    metrics.update(piece=idx, threshold=thr, mm_per_px=mm, volume_cm3=res["volume_cm3"])
    if po["texture"]:
        glcm = glcm_features(flat, roi, int(round(po["texture_offset_mm"] / mm)))
        metrics.update({f"glcm_{k}": v for k, v in glcm.items()})
    bands = porosity_vs_height(pores, roi, base_row, top_row, mm, dz, po["z_bin_mm"])

    if cfg["output"]["save_stages"]:
        roi_vis = img.copy()
        cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi_vis, cnts, -1, ROI_COLOR, max(2, roi_vis.shape[0] // 400))
        large = np.isin(labels, [r["id"] for r in records if r["eq_diameter_mm"] > po["large_pore_mm"]])
        stages[f"pstage1_roi_piece{idx}"] = roi_vis
        stages[f"pstage2_flat_piece{idx}"] = flat
        stages[f"pstage3_pores_piece{idx}"] = pores
        stages[f"pstage4_overlay_piece{idx}"] = draw_pore_overlay(img, roi, pores, large, metrics, idx)
    return metrics, records, bands


def pool_bands(per_piece: list[list[dict]]) -> list[dict]:
    """Area-weighted porosity per height band over the pieces (as many bands as the shortest piece)."""
    pooled = []
    for bands in zip(*per_piece):
        w = np.array([b["roi_area_mm2"] for b in bands])
        pooled.append(dict(z_lo_mm=float(np.mean([b["z_lo_mm"] for b in bands])),
                           z_hi_mm=float(np.mean([b["z_hi_mm"] for b in bands])),
                           porosity_percent=float(np.dot([b["porosity_percent"] for b in bands], w) / w.sum())))
    return pooled


def process_image(path: Path, cfg: dict, cli_mass: float | None) -> dict | None:
    out, po = cfg["output"], cfg["porosity"]
    out_dir = Path(out["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem

    img = cvol.load_image(path, cfg)
    mask, _ = cvol.segment_cake(img, cfg, {})
    pieces, _ = cvol.split_pieces(mask, cfg, {})
    results = cvol.analyse_pieces(img, pieces, cfg)

    stages: dict = {}
    per_piece, records, bands = [], [], []
    for res in results:
        if res["base_model"] == "ellipse" and not po["analyse_uncut"]:
            print(f"  piece {res['piece']}: base fitted as ellipse (uncut cake surface) -> skipped "
                  f"(set porosity.analyse_uncut to force)")
            continue
        m, rec, b = analyse_face(res, cfg, stages)
        per_piece.append(m)
        records.extend(rec)
        bands.append(b)
    if not per_piece:
        print(f"  {path.name}: no cut face analysed")
        return None

    # ---- pooled summary over the faces ------------------------------------------
    summary = dict(image=str(path), n_faces=len(per_piece), method=po["method"])
    summary.update(pore_metrics(records, sum(m["pore_perimeter_mm"] for m in per_piece),
                                sum(m["roi_area_cm2"] for m in per_piece) * 100.0, po["large_pore_mm"]))
    for k in ("glcm_contrast", "glcm_homogeneity", "glcm_energy"):
        if k in per_piece[0]:
            summary[k] = float(np.mean([m[k] for m in per_piece]))
    vals = [m["porosity_2d_percent"] for m in per_piece]
    summary["porosity_spread_percent"] = float((max(vals) - min(vals)) / np.mean(vals) * 100) if len(vals) > 1 else 0.0
    summary["volume_cm3"] = float(np.mean([r["volume_cm3"] for r in results]))
    mass = mass_for(stem, po, cli_mass)
    if mass is not None:
        rho_bulk = mass / summary["volume_cm3"]
        summary.update(mass_g=mass, bulk_density_g_cm3=rho_bulk,
                       gravimetric_porosity_percent=100.0 * (1.0 - rho_bulk / po["solid_density_g_cm3"]))
    pooled_bands = pool_bands(bands)
    summary["pieces"] = per_piece
    summary["porosity_vs_height"] = pooled_bands

    # ---- outputs -----------------------------------------------------------------
    if out["save_stages"]:
        diam = np.array([r["eq_diameter_mm"] for r in records])
        if len(diam):
            edges = np.arange(0, diam.max() + 0.25, 0.25)
            hist, _ = np.histogram(diam, bins=edges)
            stages["pstage5_cell_size_hist"] = draw_bars(
                hist.tolist(), [f"{e:.2g}" for e in edges[:-1]], f"{stem}: cell equivalent diameter [mm]", "count")
        if pooled_bands:
            stages["pstage6_porosity_vs_height"] = draw_bars(
                [b["porosity_percent"] for b in pooled_bands], [f"{b['z_lo_mm']:.0f}" for b in pooled_bands],
                f"{stem}: porosity vs height above base [mm]", "porosity %", color=cvol.ORANGE)
        f = float(out["image_downscale"])
        for name, im in stages.items():
            is_plot = name.startswith(("pstage5", "pstage6"))
            cv2.imwrite(str(out_dir / f"{stem}_{name}.png"), im if is_plot else cvol.shrink(im, f))
    if out["save_profile_csv"]:
        with open(out_dir / f"{stem}_pores.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=PORE_CSV_KEYS, extrasaction="ignore")
            wr.writeheader()
            for r in records:
                wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        if pooled_bands:
            with open(out_dir / f"{stem}_porosity_profile.csv", "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["z_lo_mm", "z_hi_mm", "porosity_percent"])
                wr.writerows((f"{b['z_lo_mm']:.2f}", f"{b['z_hi_mm']:.2f}", f"{b['porosity_percent']:.3f}")
                             for b in pooled_bands)
    if out["save_json"]:
        with open(out_dir / f"{stem}_porosity.json", "w") as fh:
            json.dump(summary, fh, indent=2, default=cvol._json_default)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*",
                    help="input photographs of cut cakes (default: image.input_pattern in image.input_dir)")
    ap.add_argument("--config", "-c", default=None, help="YAML parameter file (default: built-in defaults)")
    ap.add_argument("--bottom-radius", type=float, default=None, help="override geometry.bottom_radius")
    ap.add_argument("--mass-g", type=float, default=None, help="cake mass in g (applies to all given images)")
    ap.add_argument("--out-dir", default=None, help="override output.out_dir")
    args = ap.parse_args(argv)
    cfg = cvol.apply_cli_overrides(cvol.load_config(args.config), args.bottom_radius, args.out_dir)

    print(f"{'image':<22} {'faces':>5} {'poros %':>8} {'spread %':>8} {'cells/cm2':>9} {'d50 mm':>7} "
          f"{'large %':>8} {'wall mm':>8} {'grav %':>7}")
    for p in cvol.resolve_images(args.images, cfg):
        s = process_image(p, cfg, args.mass_g)
        if s is None:
            continue
        grav = f"{s['gravimetric_porosity_percent']:7.1f}" if "gravimetric_porosity_percent" in s else "      -"
        print(f"{p.name:<22} {s['n_faces']:>5} {s['porosity_2d_percent']:>8.1f} {s['porosity_spread_percent']:>8.1f} "
              f"{s['cell_density_per_cm2']:>9.0f} {s['d50_mm']:>7.2f} {100 * s['large_pore_area_fraction']:>8.1f} "
              f"{s['mean_wall_thickness_mm']:>8.2f} {grav}")
        for m in s["pieces"]:
            print(f"    piece {m['piece']}: porosity={m['porosity_2d_percent']:.1f} %  cells={m['n_cells']} "
                  f"({m['cell_density_per_cm2']:.0f}/cm2)  d50={m['d50_mm']:.2f} mm  "
                  f"large={100 * m['large_pore_area_fraction']:.0f} %  wall={m['mean_wall_thickness_mm']:.2f} mm  "
                  f"thr={m['threshold']:.0f}")
    print(f"outputs written to {cfg['output']['out_dir']}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
