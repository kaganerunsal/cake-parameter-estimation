# Pipeline documentation

Three command-line tools analyse studio photographs of round cakes:

| tool | input | output |
|---|---|---|
| `cake_volume.py` | front-view photo of the cake cut through its centre, both halves standing on their base with the cut faces towards the camera | volume, height, radius profile r(z) |
| `cake_porosity.py` | the same photos | crumb-grain metrics of the cut faces: 2-D porosity, cell density, cell-size distribution, wall thickness, porosity vs. height, optional gravimetric void fraction |
| `cake_crust.py` | uncut-cake photos (surface colour) and the cut-face photos (crust thickness) | CIELAB crust colour, browning index, colour uniformity, crust thickness of top / side / bottom, crust area fraction |

All three read every tunable from [`params.yaml`](../params.yaml) and write all intermediate
results as images, so any step can be checked and the parameters tuned.

Contents

1. [Setup and usage](#1-setup-and-usage)
2. [Volume pipeline](#2-volume-pipeline)
3. [Porosity pipeline](#3-porosity-pipeline)
4. [Crust pipeline](#4-crust-pipeline)
5. [Photography guidelines](#5-photography-guidelines)
6. [Output files](#6-output-files)
7. [References](#7-references)

---

## 1. Setup and usage

```bash
bash setup_env.sh                                    # once: creates .venv and installs requirements.txt

# all cut-face photos in pictures/ (image.input_dir + image.input_pattern in params.yaml)
.venv/bin/python cake_volume.py   -c params.yaml
.venv/bin/python cake_porosity.py -c params.yaml
.venv/bin/python cake_crust.py    -c params.yaml     # cut faces (thickness) + uncut photos (surface colour)

# specific photos, overriding the bottom radius and the output folder
.venv/bin/python cake_volume.py   pictures/CF001-CRUMB.jpg -c params.yaml --bottom-radius 32.5 --out-dir run1
.venv/bin/python cake_porosity.py pictures/CF001-CRUMB.jpg -c params.yaml --mass-g 61.2

.venv/bin/python cake_volume.py --dump-default-config > params.yaml   # regenerate the default parameter file
```

The parameter file is validated: a missing key falls back to the default, an unknown key
(e.g. a typo) aborts with a message listing the valid keys.

---

## 2. Volume pipeline

### 2.1 Geometric model

The cake is a **solid of revolution** about its vertical axis. A cut through the axis exposes
the meridian profile `r(z)` on the cut face. The base of the cake (tin bottom) has a known
radius `R`, so the width of the base row in pixels gives the scale

```
mm_per_px = 2 R / base_width_px
```

and the volume follows by disc integration over the image rows

```
V = Σ_rows π · r(z)² · dz ,     r(z) = width_px(z) · mm_per_px / 2 ,   dz = mm_per_px
```

Both halves show the same section, so they are evaluated separately and the spread between
them is reported as a consistency check.

Why not other approaches:

* *Hough transform* finds circles or lines; a front view of a domed cake has neither, so it
  cannot add anything to a plain segmentation mask.
* *Metric monocular depth* is noisy (several percent scale error), still needs the
  symmetry assumption for the invisible back of the cake, and its only contribution, the
  scale, is already fixed by the known base radius.

### 2.2 Stages

Every stage is saved as `results/<image>_stage<N>_*.png` when `output.save_stages` is true.
The example images are `pictures/CF001-CRUMB.jpg`.

#### Stage 0 – load

`cv2.imread` applies the EXIF orientation tag (`image.apply_exif_rotation`), so the base of
the cake is at the bottom of the frame. `image.downscale` shrinks the image before processing;
all pixel-sized parameters are scaled with it.

![stage 0](img/CF001-CRUMB_stage0_input.png)

#### Stage 1 – colour channel

The HSV **saturation** channel separates the yellow/brown cake from the white or grey studio
background (`segmentation.channel: saturation`). For a dark cake on a bright background use
`inverted_value`.

![stage 1](img/CF001-CRUMB_stage1_channel.png)

#### Stage 2 – threshold

Otsu's method (`segmentation.threshold: auto`) or a fixed value 0–255. Raise the value if the
background or the shadow leaks into the mask, lower it if pale crumb is lost.

![stage 2](img/CF001-CRUMB_stage2_threshold.png)

#### Stage 3 – clean mask

Morphological closing and opening with a `segmentation.morph_kernel_px` kernel remove
speckle and fill small holes; connected components smaller than
`segmentation.min_area_fraction` of the image (crumbs, dust) are dropped.

![stage 3](img/CF001-CRUMB_stage3_mask.png)

#### Stage 4 – split touching halves

The two halves usually touch at the top. For each blob the column-height profile (black curve)
is smoothed with `split.smooth_window_px`; if its minimum inside `split.search_band` is lower
than `split.min_notch_ratio` × the maximum, the blob is cut at that column (black line). One
piece per colour; an uncut cake simply yields one piece.

![stage 4](img/CF001-CRUMB_stage4_pieces.png)

#### Stage 5 – deskew, base and radial profile

For each piece:

1. **Deskew**: a Theil–Sen line is fitted to the lowest pixel of the central
   `deskew.column_band` of columns and the piece is rotated so that the base is horizontal
   (orange line, rotation printed as *skew*). Fits beyond `deskew.max_angle_deg` are ignored.
2. **Base model** (`profile.base_model`):
   * `line` – the base is the lowest row whose width is at least `profile.base_width_ratio`
     × the maximum width (drops crumbs and the shadow tail). Correct for cut faces.
   * `ellipse` – for an uncut cake photographed from above cake level the bottom of the
     silhouette is the front arc of the base ellipse. The arc is fitted, the base row is the
     ellipse centre, the camera tilt is `asin(b/a)` and heights are corrected by `1/cos(tilt)`.
   * `auto` (default) – the ellipse is fitted and used only if `b/a ≥ profile.ellipse_min_ratio`.
     Cut faces give b/a ≤ 0.04, uncut cakes shot from slightly above give ≥ 0.2.
3. **Radial profile**: width of every row between the top row and the base row (green edge
   lines). The base width is the median of the `profile.base_rows_fraction` rows just above
   the base row (orange band); the magenta bar is `2R` and defines the scale.

![stage 5](img/CF001-CRUMB_stage5_deskew_piece1.png)

#### Stage 6 – profile plot

`r(z)` of every piece in millimetres, the direct input of the disc integration. The two
halves should overlap; a systematic offset means one half shows its side crust
(see §2.4).

![stage 6](img/CF001-CRUMB_stage6_profile.png)

#### Stage 7 – overlay

Result on the photo: piece contours, base lines, split column, volume of every piece, their
spread, and the aggregated value (`profile.aggregate`: mean, min or max).

![overlay](img/CF001-CRUMB_overlay.png)

### 2.3 Parameters by stage

| stage | parameters |
|---|---|
| 0 load | `image.input_dir`, `image.input_pattern`, `image.downscale`, `image.apply_exif_rotation` |
| 1–3 segmentation | `segmentation.channel`, `threshold`, `morph_kernel_px`, `min_area_fraction` |
| 4 split | `split.enabled`, `smooth_window_px`, `search_band`, `min_notch_ratio` |
| 5 deskew | `deskew.enabled`, `column_band`, `max_angle_deg` |
| 5 profile | `profile.base_model`, `base_width_ratio`, `base_rows_fraction`, `top_rows_fraction`, `smooth_window_px`, `base_band_fraction`, `ellipse_min_ratio` |
| 7 result | `geometry.bottom_radius`, `geometry.units`, `profile.aggregate` |
| output | `output.out_dir`, `save_overlay`, `save_stages`, `save_profile_csv`, `save_json`, `image_downscale` |

### 2.4 Failure modes and what to look at

| symptom | cause | remedy |
|---|---|---|
| spread between halves > ~15 % | one half is turned about the vertical axis and shows its outer side crust next to the cut face, which only ever *inflates* its width (CF003, right half) | reshoot with the cut face parallel to the camera, or `profile.aggregate: min` |
| mask has bays / background patches (stage 3) | threshold too low/high, coloured background | fix `segmentation.threshold`, raise `morph_kernel_px` |
| halves not split (stage 4) | notch too shallow | raise `split.min_notch_ratio`, widen `search_band` |
| base line tilted (stage 5) | crumbs under the piece, corner in the fit band | narrow `deskew.column_band`; raise `profile.base_width_ratio` |
| uncut cake gives 40–60 % too much volume | camera above cake level, base read at the front tip of the ellipse | `profile.base_model: auto/ellipse` handles it; better: camera at cake mid-height |
| dark cake not segmented | saturation too low | `segmentation.channel: inverted_value` |

### 2.5 Results on the sample images (R = 30 mm)

| image | halves [cm³] | mean [cm³] | spread | H [mm] | R_max [mm] |
|---|---|---|---|---|---|
| CF001-CRUMB | 261.8 / 276.0 | 268.9 | 5.3 % | 76.3 | 41.0 |
| CF002-CRUMB | 256.0 / 276.9 | 266.4 | 7.9 % | 74.9 | 40.3 |
| CF003-CRUMB | 292.0 / 226.6 | 259.3 | 25.2 % | 72.9 | 39.8 |

---

## 3. Porosity pipeline

### 3.1 What is measured

The cut face is a planar section through the crumb. Cells that the knife opened appear as
**shadowed dark cavities** against the bright cell walls, so after correcting the illumination
they can be separated by intensity. Stereology (Delesse principle) says that the *area*
fraction of a phase in a random section equals its *volume* fraction, so the pore area
fraction is an estimate of porosity.

Two caveats make the optical value a **comparative** rather than absolute quantity:

* only cavities that were opened by the cut and are large enough to cast a shadow are seen
  (cells below ~0.2 mm = 3 px at this resolution are invisible), so the value is biased low;
* the exact pore/wall boundary depends on lighting and on the threshold rule. Cakes
  photographed in the same setup and analysed with the same parameters are comparable;
  the ranking of the sample cakes is the same for all four threshold methods.

The physically complete void fraction needs the cake mass: with the measured volume `V`
and the density of the pore-free crumb material `ρ_solid`

```
ε = 1 − (m / V) / ρ_solid
```

is reported when `porosity.mass_g` (or `--mass-g`) is given.

### 3.2 Stages

Saved as `results/<image>_pstage<N>_*.png`. Stages 0–5 of the volume pipeline run first
(segmentation, split, deskew, base, scale). Pieces whose base was fitted as an ellipse
(uncut cake surfaces) are skipped unless `porosity.analyse_uncut` is true.

#### P1 – crumb region (ROI)

The piece outline with holes filled (`porosity.roi_fill_holes`), minus a band of
`porosity.crust_margin_mm` along the whole outline (dark crust and cut edge) and an extra
`porosity.base_margin_mm` above the base (thick bottom crust). The ROI therefore follows the
outer border at a constant distance; it never enters the crumb.

![P1](img/CF001-CRUMB_pstage1_roi_piece0.png)

#### P2 – illumination flattening

The L channel (CIELAB) is divided by a Gaussian illumination model of scale
`porosity.flatten_sigma_mm`, estimated from cake pixels only (normalised convolution), so the
lighting gradient across the face disappears while cavities smaller than the scale keep their
contrast. `porosity.pre_smooth_mm` then removes single-pixel crumb texture.

![P2](img/CF001-CRUMB_pstage2_flat_piece0.png)

#### P3 – pore mask

Dark pixels inside the ROI are pores (`porosity.method`):

| method | rule | finds |
|---|---|---|
| `otsu` (default) | global Otsu threshold on the flattened image | large cavities and medium cells, robust |
| `adaptive` | darker than the local mean of a `adaptive_block_mm` neighbourhood by `adaptive_offset` | fine cells; misses cavities larger than the block |
| `combined` | union of the two | both |
| `kmeans` | 2-cluster k-means on intensity | ≈ otsu |

Post-processing: opening with `pore_open_px`, removal of pores below `min_pore_area_mm2`,
hole filling, and, with `split_touching`, a marker-controlled **watershed** on the distance
transform that separates cells touching in the mask (`watershed_min_distance_mm` = minimum
distance between two cell centres). Without the split, neighbouring cells merge into a few
huge "pores" and the cell count is meaningless.

The stage image is the binary pore mask: **white = pore pixels** (the pixels that were dark in
the flattened image P2), black = cell walls and everything outside the ROI. The thin black
lines running through white blobs are the watershed cuts that separate touching cells; each
white region between them is counted as one cell.

Terminology: *cell* and *pore* denote the same object, one connected white region of this
mask (a gas cell of the crumb opened by the cut). "Large pores" are simply the cells whose
equivalent diameter exceeds `porosity.large_pore_mm`.

![P3](img/CF001-CRUMB_pstage3_pores_piece0.png)

#### P4 – overlay

Pores on the cut face: blue = cells, red = pores with equivalent diameter above
`porosity.large_pore_mm` (tunnels, holes), green = ROI.

![P4](img/CF001-CRUMB_pstage4_overlay_piece0.png)

#### P5 – cell size histogram

Equivalent diameter `d = 2·sqrt(area/π)` of every pore, pooled over the pieces of the image.

![P5](img/CF001-CRUMB_pstage5_cell_size_hist.png)

#### P6 – porosity vs. height

Pore area fraction in horizontal bands of `porosity.z_bin_mm` above the base (area-weighted
over the pieces). Shows dense/open gradients between bottom and top.

![P6](img/CF001-CRUMB_pstage6_porosity_vs_height.png)

### 3.3 Metrics (JSON keys)

| key | definition |
|---|---|
| `porosity_2d_percent` | pore area / ROI area |
| `porosity_spread_percent` | (max − min)/mean of the per-piece porosity: the two halves show the same section and should agree |
| `n_cells`, `cell_density_per_cm2` | number of pores, per cm² of ROI |
| `mean_cell_area_mm2`, `cell_area_cv` | mean and coefficient of variation of pore area (uniformity) |
| `d10_mm`, `d50_mm`, `d90_mm` | percentiles of the equivalent diameter |
| `large_pore_count`, `large_pore_area_fraction` | pores with d > `large_pore_mm` and their share of the pore area |
| `mean_cell_intercept_mm` | stereological mean chord length of the pore phase, `π·A_pore / P` |
| `mean_wall_thickness_mm` | mean chord length of the wall phase, `π·A_wall / P` (P = total pore perimeter) |
| `glcm_contrast`, `glcm_homogeneity`, `glcm_energy` | grey-level co-occurrence texture of the flattened crumb at `texture_offset_mm` (fineness/coarseness, comparative) |
| `porosity_vs_height` | list of bands with `z_lo_mm`, `z_hi_mm`, `porosity_percent` |
| `mass_g`, `bulk_density_g_cm3`, `gravimetric_porosity_percent` | only when a mass is given |

Per-pore data (`<image>_pores.csv`): area, equivalent diameter, perimeter, circularity,
aspect ratio and orientation of the fitted ellipse, and position (x from the axis, z above
the base, in mm).

### 3.4 Results on the sample images (`method: otsu`)

| image | porosity | spread halves | cells/cm² | d50 [mm] | large-pore share | wall [mm] |
|---|---|---|---|---|---|---|
| CF001-CRUMB | 18.5 % | 14.2 % | 14 | 0.63 | 43 % | 3.28 |
| CF002-CRUMB | 17.3 % | 8.0 % | 12 | 0.61 | 51 % | 4.35 |
| CF003-CRUMB | 20.1 % | 11.0 % | 15 | 0.60 | 46 % | 2.74 |

Sensitivity to the threshold rule (porosity in %, CF001 / CF002 / CF003):
otsu 18.5 / 17.3 / 20.1, combined 21.3 / 19.2 / 21.7, adaptive 9.8 / 8.7 / 9.0,
kmeans 17.9 / 16.6 / 31.5. The absolute level moves with the rule, the ordering of
CF002 < CF001 ≤ CF003 does not (except for k-means, which is unstable on CF003).

---

## 4. Crust pipeline

### 4.1 What is measured

Bakery studies characterise the crust in two ways: by its **colour** (CIELAB values,
browning index and the colour difference dE to the crumb, which follow Maillard and
caramelisation kinetics during baking) and by its **thickness** on a cross-section, which is
defined by a colour criterion for the crust/crumb boundary. Jusoh et al. (2009) read bread crust
thickness from L\*a\*b\* images (crust = L\* < 62.3 and dE > 9.2 against the crumb) and found it
tracks the surface colour with R² ≈ 0.9; Ureta et al. (2014, 2017) follow the browning index of
muffin and sponge-cake crust with computer vision and report crust thickness and crust/crumb ratio.

`cake_crust.py` does both:

* **Part A, surface photos** (`crust.surface_pattern`): colour statistics of the visible crust
  of the uncut cake.
* **Part B, cut-face photos** (`crust.face_pattern`): colour-vs-depth profiles from the outline
  inwards and the resulting crust thickness, separately for the top, side and bottom crust.

Colour is only comparable between photos if the illumination is the same, so both parts first
**white-balance and exposure-normalise** on the studio background: the RGB channels are scaled
so that the bright background becomes neutral grey with lightness `crust.background_target_L`
(white paper ≈ 90). This removes the phone's automatic white balance and exposure. A grey card
in the frame would do this better; see §5.

Definitions (Buera et al. 1986; CIE 1976):

```
BI = 100 (x − 0.31) / 0.172 ,   x = (a* + 1.75 L*) / (5.645 L* + a* − 3.012 b*)
dE = sqrt(ΔL*² + Δa*² + Δb*²)
```

The browning index is a chroma-to-lightness ratio and is **not monotonic** for heavily browned
crust: a dark, low-chroma crust gets a *lower* BI than a golden one, and the formula becomes
undefined for very dark pixels (reported as `BI_valid_fraction`). For dark crusts use L\* and
dE, which are monotonic; BI is reported because it is the conventional quantity.

### 4.2 Part A – surface colour (stages C1–C3)

The cake is segmented as in the volume pipeline, deskewed and its base located (the elliptical
base model applies here because uncut cakes are usually photographed from slightly above).
The region is the silhouette minus `surface_margin_mm` along the edge and
`surface_base_margin_mm` above the base (table shadow).

Reported: mean L\*, a\*, b\*, `BI_mean` (mean of per-pixel BI) and `BI_of_mean_colour`,
`L_std` and `BI_std` as uniformity measures, `dark_fraction` (share of pixels with
L\* < `dark_L_threshold`), the dE of the surface to the crumb of the same cake (when the cut-face
photo with the same stem prefix was processed in the same run), and L\*/BI per height band.

![C1](img/CF001-CRUST_cstage1_surface_wb.png)
![C2](img/CF001-CRUST_cstage2_surface_bi.png)
![C3](img/CF001-CRUST_cstage3_surface_L_bands.png)

### 4.3 Part B – crust thickness on the cut face (stages C4–C5)

1. **Outline regions.** The background ring around the face is classified by the outward
   normal of the outline: *top* if the normal is within `top_normal_deg` of vertical, *bottom*
   within `bottom_band_mm` of the base row, *side* otherwise, and *cut* along the column where the
   two halves touched (excluded).
2. **Depth map.** The distance transform gives every face pixel its depth from the outline and,
   through `distanceTransformWithLabels`, the region of its nearest outline point.
3. **Crumb reference.** Mean L\*a\*b\* of all pixels deeper than `thickness_max_mm`.
4. **Profiles.** Per region, mean colour in depth bins of `thickness_step_mm` and its dE to the
   crumb reference.
5. **Thickness** (`thickness_rule`):
   * `midpoint` (default, self-calibrating): depth at which dE falls below half of its maximum
     in the outer `outer_band_mm`;
   * `threshold`: deepest contiguous depth with L\* < `crust_L_max` and dE > `crust_dE_min`
     (bread values of Jusoh et al.; recalibrate for cake and for your exposure normalisation).
6. **Crust area fraction** = pixels within their region's thickness / face area, plus mean
   crust and crumb colour and their dE.

![C4](img/CF001-CRUMB_cstage4_face_regions_piece0.png)
![C5](img/CF001-CRUMB_cstage5_face_depth_profile_piece0.png)

The depth profile is a gradual decay rather than a step, because the browned zone under the
dry crust fades into the crumb and because the outline of a torn cut face is not sharp. The
midpoint rule therefore measures the *half-colour depth* of that transition, which is larger than
the visually dark skin; use it comparatively, or switch to the `threshold` rule with calibrated
values if an absolute definition is required.

### 4.4 Results on the sample images

| cake | surface L\* | a\* | b\* | BI | dark fraction | crust thickness top / side / bottom [mm] | crust area | crust L\* → crumb L\* | dE |
|---|---|---|---|---|---|---|---|---|---|
| CF001 | 40.5 | 19.5 | 26.9 | 164 | 69 % | 5.2 / 3.7 / 3.9 | 22 % | 45 → 57 | 14 |
| CF002 | 36.3 | 19.0 | 23.2 | 162 | 75 % | 6.6 / 3.2 / 3.6 | 22 % | 43 → 56 | 15 |
| CF003 | 38.6 | 19.5 | 27.0 | 168 | 77 % | 4.8 / 4.4 / 4.6 | 24 % | 41 → 57 | 18 |

---

## 5. Photography guidelines

* White or light grey, unsaturated background; even, diffuse light; no coloured cast.
* Camera at the **mid-height of the cake**, optical axis horizontal. A camera above the cake
  turns the base into an ellipse (handled for uncut cakes, but avoidable).
* Cut through the centre; stand both halves on their base with the **cut face parallel to the
  sensor**. A half turned by a few degrees shows its side crust and inflates its width.
* Fill the frame: the cake should span at least a third of the image width. At 4000 px width
  the samples give ~18 px/mm, enough to resolve cells of 0.2 mm.
* Keep the tin's bottom radius with the photos; it is the only absolute length used.
* For the gravimetric void fraction weigh the cake before cutting.
* For colour work keep the light, camera settings and background identical between shoots, or
  put a grey/white card in the frame. Phone JPEGs are auto-exposed and auto-white-balanced;
  the tools normalise on the background, a card makes that exact.

---

## 6. Output files

All in `output.out_dir` (default `results/`), prefixed with the image stem:

| file | content |
|---|---|
| `_overlay.png` | volume result on the photo |
| `_stage0…6_*.png` | volume pipeline stages |
| `_piece<i>_profile.csv` | `z_mm, r_mm` per row |
| `_result.json` | volume, height, radii, scale, skew, base model, tilt, threshold |
| `_pstage1…6_*.png` | porosity pipeline stages |
| `_pores.csv` | one row per pore |
| `_porosity_profile.csv` | porosity per height band |
| `_porosity.json` | all porosity metrics, per piece and pooled |
| `_cstage1…5_*.png` | crust pipeline stages (C1–C3 surface photos, C4–C5 cut faces) |
| `_crust_profile.csv` | colour vs depth per outline region (cut faces) |
| `_crust_bands.csv` | L\* and BI per height band (surface photos) |
| `_crust.json` | crust colour and thickness metrics |

---

## 7. References

Crumb structure / porosity

* Scanlon, M. G., & Zghal, M. C. (2001). Bread properties and crumb structure. *Food Research
  International*, 34, 841–864. — review of crumb cellular structure and its image-analysis
  descriptors (cell density, cell size, void fraction).
  https://www.sciencedirect.com/science/article/abs/pii/S0963996901001090
* Gonzales-Barron, U., & Butler, F. (2006). A comparison of seven thresholding techniques with the
  k-means clustering algorithm for measurement of bread-crumb features by digital image analysis.
  *Journal of Food Engineering*, 74, 268–278. — shows how strongly void fraction and cell
  uniformity depend on the threshold rule; the reason the tool reports the rule and a spread.
  https://www.sciencedirect.com/science/article/abs/pii/S0260877405001652
* Olakanmi, S. J., Jayas, D. S., & Paliwal, J. (2023). Applications of imaging systems for the
  assessment of quality characteristics of bread and other baked goods: a review. *Comprehensive
  Reviews in Food Science and Food Safety*, 22. https://ift.onlinelibrary.wiley.com/doi/10.1111/1541-4337.13131
* Delesse principle / stereology: area fraction of a phase in a random section equals its volume
  fraction; mean intercept length of a phase = π·A/P in 2-D (Underwood, E. E. (1970).
  *Quantitative Stereology*. Addison-Wesley).

Crust colour and thickness

* Jusoh, Y. M. M., Chin, N. L., Yusof, Y. A., & Rahman, R. A. (2009). Bread crust thickness
  measurement using digital imaging and L a b colour system. *Journal of Food Engineering*, 94,
  366–371. — crust defined on L\*a\*b\* cross-section images; thickness correlates with surface
  L\* and dE. https://www.sciencedirect.com/science/article/abs/pii/S0260877409001885
* Purlis, E., & Salvadori, V. O. (2009). Modelling the browning of bread during baking. *Food
  Research International*, 42, 865–870. — browning index kinetics from computer vision.
  https://www.sciencedirect.com/science/article/abs/pii/S0963996909000817
* Ureta, M. M., Olivera, D. F., & Salvadori, V. O. (2014). Baking of muffins: kinetics of crust
  color development and optimal baking time. *Food and Bioprocess Technology*, 7, 3208–3216.
  https://link.springer.com/article/10.1007/s11947-014-1292-z
* Ureta, M. M., Olivera, D. F., & Salvadori, V. O. (2017). Influence of baking conditions on the
  quality attributes of sponge cake. *Food Science and Technology International*, 23, 156–165.
  — crust colour, crust thickness and crust/crumb ratio of sponge cake.
  https://journals.sagepub.com/doi/10.1177/1082013216666618
* Buera, M. P., Lozano, R. D., & Petriella, C. (1986). Definition of colour in the non enzymatic
  browning process. *Die Farbe*, 32/33, 318–322. — origin of the browning index formula.
* Kinetics of the crust thickness development of bread during baking (2015). *Journal of Food
  Science and Technology*. https://pmc.ncbi.nlm.nih.gov/articles/PMC4571265/
