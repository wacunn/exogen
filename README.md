# EXO-GEN: Hybrid Parametric Alien Faces for Perception & Learning Studies

EXO-GEN is a deterministic, non-AI 3D morphable xenomorphology generator and neural inversion suite designed for cognitive psychology, psychophysics, and neural-decoding studies. Every specimen is uniquely specified by a **hybrid genome**:

1. **10 Categorical Bauplan Traits (`CATEGORICAL_TRAITS`)** controlling discrete anatomical body-plan topology (so species need not resemble humans in eye count, oral/olfactory presence, or skin structure):
   - `eye_count`: `none` (0, blind), `cyclops` (1), `pair` (2), `triad` (3), `quad` (4), `hex` (6)
   - `eye_type`: `lidded`, `lidless`, `compound` (hexagonal ommatidia), `slit_pit`
   - `nose_type`: `none` (smooth midface), `slits`, `bridged`, `snout`
   - `mouth_type`: `none` (mouthless), `lipped`, `slit`, `mandible` (articulated lateral jaws), `orifice`
   - `ear_type`: `none`, `pinna`, `frill` (webbed fin), `tympanic` (recessed membrane ring)
   - `horn_type`: `none`, `swept`, `ram`, `crown`, `central`
   - `tendril_type`: `none`, `jaw`, `oral` (perioral tentacles), `cheek`
   - `integument`: `dermis` (SSS pores & sulci), `scales` (Voronoi reptilian scales), `carapace` (chitin plates), `mucosal` (wet chromatophore dermis)
   - `biolum_pattern`: `none`, `glyphs`, `photophores`, `veins`, `rings`
   - `bust_type`: `humanoid` (SCM tendons & trapezius), `stalk`, `cowl`, `gilled`
2. **120 Continuous Dimensions (`CATEGORIES`, each in `[-1, 1]`)** smoothly controlling cranial/facial proportions, individuating micro-anatomy, continuous 3D spherical skin textures (zero UV seams, zero slider-drag hash jumps), chromatics, and 9 Eigen-Identity harmonics.

```
exogen/latent.py            10 categorical bauplans + 120 continuous dims, 10 species priors + mixed, observability masks
exogen/geometry.py          foveated back-seam head bust, socket-anchored 0..6 eyes, diverse noses/mouths/horns/tendrils
exogen/textures.py          seamless 3D spherical fBM/Worley albedo, 32-bit bump, roughness, emission & eye maps
exogen/render.py            Blender Cycles & Eevee PBR scene (alien SSS, corneal coat, layered keratin horns)
blender_addon/              Blender 4.2+/5.x studio extension (10 bauplan dropdowns + 120 live sliders)
web/index.html              standalone Three.js real-time browser studio
scripts/render_stimuli.py   experimental stimulus sets + CSV/NPY genomes + contact sheets
scripts/make_dataset.py     race-safe shardable dataset generator (mixes species priors + decorrelated OOD hybrids)
scripts/train_inverse.py    deep GroupNorm ConvNeXt + spatial-query HybridEncoder with VAE/OOD corruption curriculum
scripts/invert.py           image -> (categorical posteriors + 120-D vector + per-dim uncertainty + optional re-render)
```

## Setup (Apple Silicon)

```bash
conda create -n exogen python=3.13 -y && conda activate exogen   # bpy 5.x wheels use Python 3.13
python -m pip install bpy numpy pillow torch
```

## Blender Slider & Bauplan Studio

1. Run `python scripts/build_addon.py` (writes `dist/exogen_blender_addon.zip`).
2. In Blender (4.2+ or 5.x): `Edit > Preferences > Get Extensions > Install from Disk...` (or drag `dist/exogen_blender_addon.zip` into Blender).
3. Press `N` in the 3D Viewport, open the **EXO-GEN** tab, and click **Set Up Scene**.
   - **00. Bauplan (10 Categorical)** switches discrete anatomy (e.g., mouthless, cyclops, compound eyes, mandibles, oral tentacles, carapace).
   - **01–08 Continuous Sections** adjust all 120 continuous dimensions smoothly in real time.

## Typical Workflow

```bash
# 1. Render a diverse stimulus gallery across all species priors
python scripts/render_stimuli.py --out look/mixed --n 24 --quality draft --sheet

# 2. Render individuals sharing one species bauplan (varying individuating features)
python scripts/render_stimuli.py --out look/oracle --species oracle --n 16 --views 0 30 --sheet

# 3. Generate training pairs (55% species priors + 45% decorrelated uniform OOD hybrids)
python scripts/make_dataset.py --out data/train --n 30000 --size 224 --samples 16

# 4. Train the deep OOD/VAE-resilient HybridEncoder (--arch small | base | large)
python scripts/train_inverse.py --data data/train --out models/inverse --arch base --epochs 60

# 5. Invert images (outputs categorical posteriors, 120-D vector, and per-dimension uncertainty)
python scripts/invert.py --model models/inverse/encoder.pt --images look/mixed/alien_0000_yaw+0.png --rerender
```
