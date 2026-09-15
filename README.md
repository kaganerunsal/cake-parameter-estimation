# Cake parameter estimation from studio photos

Three tools for front-view photographs of a round cake (uncut, and cut through its centre with both halves
standing on their base, cut faces towards the camera, white background):

* **`cake_volume.py`** – volume, height and radius profile from the cut faces, given the
  radius of the cake base (tin bottom radius).
* **`cake_porosity.py`** – crumb-grain analysis of the cut faces: 2-D porosity, cell
  density, cell-size distribution, large-pore share, wall thickness, porosity vs. height,
  and the gravimetric void fraction when the cake mass is known.
* **`cake_crust.py`** – crust colour of the uncut cake (white-balanced CIELAB, browning
  index, uniformity, dE to the crumb) and crust thickness of top, side and bottom read from
  the colour-vs-depth profile of the cut faces.

Full description of every stage, parameter and output: [docs/PIPELINE.md](docs/PIPELINE.md).

## Method in one paragraph

The cake is modelled as a solid of revolution; the cut face is its meridian profile `r(z)`.
The base width in pixels is matched to the known base diameter, which gives the mm/px scale,
and `V = Σ π r(z)² dz` over the image rows. For porosity the illumination of the cut face is
flattened, the shadowed cavities are thresholded, touching cells are separated by a watershed,
and the pores are measured. Optical porosity is a comparative quantity (only opened cells are
visible); the gravimetric value `ε = 1 − (m/V)/ρ_solid` is the complete one.

## Setup

```bash
bash setup_env.sh        # creates ./.venv and installs requirements.txt (OpenCV, NumPy, SciPy, PyYAML)
```

## Usage

Put the photos in `pictures/`. Cut-face photos are selected by `image.input_pattern`
(default `*-CRUMB.*`); uncut ("CRUST") photos are not used.

```bash
# run every cut-face photo in pictures/ (and, for the crust tool, every uncut photo too)
.venv/bin/python cake_volume.py   -c params.yaml
.venv/bin/python cake_porosity.py -c params.yaml
.venv/bin/python cake_crust.py    -c params.yaml

# run selected photos
.venv/bin/python cake_volume.py   pictures/CF001-CRUMB.jpg pictures/CF002-CRUMB.jpg -c params.yaml
.venv/bin/python cake_porosity.py pictures/CF001-CRUMB.jpg -c params.yaml --mass-g 61.2

# overrides and defaults
.venv/bin/python cake_volume.py -c params.yaml --bottom-radius 32.5 --out-dir run1
.venv/bin/python cake_volume.py --dump-default-config > params.yaml
```

Console output lists every piece separately plus the aggregated value per image. The
**spread** between the two halves is the built-in consistency check: a few percent is normal,
20 % or more means one half is not showing a clean cut face.

## Parameters

Everything lives in [`params.yaml`](params.yaml); every key carries a comment saying what it
does and when to change it. Unknown keys raise an error, so typos cannot silently fall back
to defaults. Most often tuned:

| parameter | meaning |
|---|---|
| `geometry.bottom_radius`, `geometry.units` | radius of the cake base; sets the mm/px scale |
| `image.input_dir`, `image.input_pattern` | which photos are processed when none are given on the command line |
| `segmentation.threshold` | `auto` (Otsu) or 0–255; raise if background leaks in, lower if pale crumb is lost |
| `split.min_notch_ratio` | how deep the notch between the halves must be before they are split |
| `profile.base_width_ratio` | lowest row counted as cake (drops crumbs and shadow tails) |
| `profile.aggregate` | `mean`, `min` or `max` over pieces; `min` is safer when a half is turned |
| `porosity.method` | `otsu` (default), `adaptive`, `combined`, `kmeans` |
| `porosity.crust_margin_mm`, `porosity.base_margin_mm` | bands excluded along the outline / above the base |
| `porosity.split_touching`, `porosity.watershed_min_distance_mm` | separation of touching cells |
| `porosity.mass_g`, `porosity.solid_density_g_cm3` | gravimetric void fraction |
| `crust.background_target_L` | exposure normalisation on the studio background (null = camera exposure) |
| `crust.thickness_rule`, `crust.thickness_max_mm` | crust/crumb boundary rule and search depth |
| `output.save_stages` | write all intermediate images |

## Outputs (in `results/`)

`<image>_overlay.png`, `<image>_stage*.png`, `<image>_piece<i>_profile.csv`,
`<image>_result.json` from the volume tool; `<image>_pstage*.png`, `<image>_pores.csv`,
`<image>_porosity_profile.csv`, `<image>_porosity.json` from the porosity tool;
`<image>_cstage*.png`, `<image>_crust_profile.csv` / `_crust_bands.csv`, `<image>_crust.json`
from the crust tool.

## Results on the sample images (R = 30 mm, `method: otsu`)

| image | V [cm³] (halves) | spread | H [mm] | porosity | cells/cm² | d50 [mm] | wall [mm] |
|---|---|---|---|---|---|---|---|
| CF001 | 268.9 (261.8 / 276.0) | 5.3 % | 76.3 | 18.5 % | 14 | 0.63 | 3.28 |
| CF002 | 266.4 (256.0 / 276.9) | 7.9 % | 74.9 | 17.3 % | 12 | 0.61 | 4.35 |
| CF003 | 259.3 (292.0 / 226.6) | 25.2 % | 72.9 | 20.1 % | 15 | 0.60 | 2.74 |

Crust (surface L\* after exposure normalisation; thickness by the midpoint rule):

| image | surface L\* | BI | dark fraction | thickness top / side / bottom [mm] | crust area |
|---|---|---|---|---|---|
| CF001 | 40.5 | 164 | 69 % | 5.2 / 3.7 / 3.9 | 22 % |
| CF002 | 36.3 | 162 | 75 % | 6.6 / 3.2 / 3.6 | 22 % |
| CF003 | 38.6 | 168 | 77 % | 4.8 / 4.4 / 4.6 | 24 % |

## Assumptions and limitations

* Axisymmetric cake, cut through the axis, pieces standing on their base with the cut face
  parallel to the camera. A turned half shows its side crust and inflates its width (CF003).
* Camera at about cake mid-height. Uncut cakes photographed from above are handled by an
  elliptical base fit (`profile.base_model`), but the volume tool is meant for the cut faces.
* Background brighter and less saturated than the cake (`segmentation.channel: inverted_value`
  for dark cakes).
* Optical porosity depends on lighting and threshold rule: compare cakes shot in the same
  setup with the same parameters; use the mass for an absolute void fraction.
* Crust colour is normalised on the studio background; the browning index is not monotonic for
  dark crusts (use L\* and dE), and the midpoint thickness is the half-colour depth of the
  crust-to-crumb transition, not the visually dark skin. References in
  [docs/PIPELINE.md](docs/PIPELINE.md#7-references).
