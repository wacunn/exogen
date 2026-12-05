# EXO-GEN

Parametric 3D alien head generator with procedural textures, physically based materials, and interactive controls for Blender, the browser, and Python.

![EXO-GEN Walkthrough Preview](docs/exogen_preview.gif)

> **Video Walkthrough (60s, 1080p):** [docs/exogen_walkthrough.mp4](docs/exogen_walkthrough.mp4)

## How It Works

Each model is defined by:

1. **10 discrete anatomical traits** (`CATEGORICAL_TRAITS`):
   - `eye_count`: `none` (0), `cyclops` (1), `pair` (2), `triad` (3), `quad` (4), `hex` (6)
   - `eye_type`: `lidded`, `lidless`, `compound`, `slit_pit`
   - `nose_type`: `none`, `slits`, `bridged`, `snout`
   - `mouth_type`: `none`, `lipped`, `slit`, `mandible`, `orifice`
   - `ear_type`: `none`, `pinna`, `frill`, `tympanic`
   - `horn_type`: `none`, `swept`, `ram`, `crown`, `central`
   - `tendril_type`: `none`, `jaw`, `oral`, `cheek`
   - `integument`: `dermis`, `scales`, `carapace`, `mucosal`
   - `biolum_pattern`: `none`, `glyphs`, `photophores`, `veins`, `rings`
   - `bust_type`: `humanoid`, `stalk`, `cowl`, `gilled`
2. **120 continuous parameters** (`CATEGORIES`, each in `[-1, 1]`) grouped into 8 sections (`cranial`, `orbital`, `nasal`, `mandibular`, `appendages`, `epidermal`, `pigmentation`, `biolum`).

Given `(vector, cats)`, `exogen` deforms a foveated 3D head mesh, places socket-anchored eyes and appendages, evaluates seamless 3D spherical noise fields (`fBM` and `Worley`) for albedo, 32-bit bump, roughness, and emission maps, and renders the scene with Blender's Cycles or Eevee engine.

![EXO-GEN Sample Gallery](models/gallery_sheet.jpg)

## Repository Layout

```
exogen/latent.py            10 discrete traits, 120 continuous parameters, presets, and samplers
exogen/geometry.py          3D head mesh, eye sockets, ears, horns, mandibles, tendrils, and neck shapes
exogen/textures.py          3D spherical procedural albedo, bump, roughness, emission, and eye textures
exogen/render.py            Blender Cycles & Eevee scene setup, lighting presets, and PBR materials
blender_addon/              Blender 4.2+/5.x extension (sidebar trait menus + 120 live sliders)
web/index.html              standalone Three.js browser studio
scripts/render_stimuli.py   batch renderer writing PNGs, CSV/NPY parameters, and contact sheets
scripts/render_vector.py    render a single parameter vector or JSON file from the CLI
scripts/build_addon.py      package `dist/exogen_blender_addon.zip`
```

## Installation

```bash
# Python 3.13 is required for Blender 5.x `bpy` wheels (Python 3.11 for `bpy` 4.x)
conda create -n exogen python=3.13 -y
conda activate exogen

pip install -r requirements.txt
pip install -e .
```

The renderer uses Metal automatically on Apple Silicon (`--device AUTO`) and supports `--device CUDA`, `--device OPTIX`, or `--device CPU` on Linux and Windows.

## Usage

### 1. Blender Add-on

1. Install Blender (4.2 or newer).
2. Drag `dist/exogen_blender_addon.zip` into Blender (or go to `Edit > Preferences > Get Extensions > Install from Disk...`).
3. Press `N` in the 3D Viewport, open the **EXO-GEN** tab, and click **Set Up Scene**.
   - Use **00. Bauplan** to switch discrete anatomy and **01–08** to adjust the 120 continuous sliders.
   - Open **Render & Export** to switch between Eevee and Cycles and save a PNG + parameter JSON.

### 2. Browser App

Open `web/index.html` in any modern web browser (or serve locally with `python -m http.server`) to explore presets, interpolate between parameter vectors, and export `.obj` meshes.

### 3. Python API & CLI

```python
from exogen import sample_genome, sample_individual_genome
from exogen.render import AlienRenderer, settings_for

# Sample a preset genome (vector + discrete traits) and generate a variation
vec, cats = sample_genome(seed="demo-01", species="horned")
var_vec, var_cats = sample_individual_genome(vec, cats, seed="var-01")

renderer = AlienRenderer(settings_for("final", device="AUTO"))
renderer.render(vec, "out/horned_front.png", yaw_deg=0.0, cats=cats)
renderer.render(var_vec, "out/horned_var_yaw30.png", yaw_deg=30.0, cats=var_cats)
```

Batch rendering from the command line:

```bash
# Render 24 random specimens across presets + contact sheet
python scripts/render_stimuli.py --out renders/mixed --n 24 --quality draft --sheet

# Render 16 variations of a single preset across two camera angles
python scripts/render_stimuli.py --out renders/saurian --species saurian --n 16 --views 0 30 --sheet

# Render one saved JSON or NPY parameter file
python scripts/render_vector.py --vector out/horned_front.json --out out/rerender.png --quality final
```
