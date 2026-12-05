# EXO-GEN: parametric alien faces for experiments

This is a FaceGen-style generator: a 120-dimensional parameter vector controls a 3D mesh, procedural skin
textures and physically based materials, and Blender's Cycles path tracer renders the result. It uses no
generative AI, so a given vector and render settings always produce exactly the same image. An inverse
network (image → vector) is trained on renders sampled from this space.

```
exogen/latent.py     120 named dimensions, 10 species priors, samplers (population, same-species individuals)
exogen/geometry.py   vector -> head mesh, eyes, ears, horns, brow horns, cheek spines, tendrils
exogen/textures.py   vector -> albedo / bump / emission skin maps and eye texture
exogen/render.py     Blender Cycles scene: subsurface-scattering skin, corneal coat, keratin horns, lights
scripts/render_stimuli.py   stimulus sets + vectors.csv (one row per image)
scripts/make_dataset.py     (image, vector) training pairs, shardable
scripts/train_inverse.py    CNN encoder image -> vector, per-dimension R² report
scripts/invert.py           image -> vector (+ optional re-render side by side)
```

## Setup (Apple silicon)

```bash
conda create -n exogen python=3.13 -y && conda activate exogen   # bpy 5.x wheels need exactly Python 3.13
python -m pip install bpy numpy pillow torch
```

The scripts pick the Metal GPU automatically on Apple silicon (`--device AUTO`). The very first Cycles
render on Metal compiles GPU kernels, which can take a few minutes. They're cached afterwards.

## Slider studio (Blender add-on)

1. Install the free Blender app (4.2 or newer).
2. Run `python scripts/build_addon.py` (or use the prebuilt `dist/exogen_blender_addon.zip`).
3. In Blender: Edit > Preferences > Get Extensions > the v menu at the top right > Install from Disk..., pick
   the zip, or just drag the zip into the Blender window.
4. File > New > General, press N in the 3D view, open the **EXO-GEN** tab and click **Set Up Scene**.

The viewport switches to a live Eevee render through the EXO-GEN camera. Shape sliders update straight away.
Colour, skin and glow sliders repaint the textures after a short pause, because texture painting takes a
few hundred ms. Under the main panel are buttons for species sampling, new individuals of the same species,
mutate, and copy/paste of the vector as JSON (the same format as the browser page and the scripts). The
**Render** sub-panel switches between Eevee and Cycles, sets samples and size, and has **Render & Save**,
which writes a PNG plus a JSON of the vector.

## Speed / quality presets (`--quality`)

| preset  | engine | size | samples | use |
|---------|--------|------|---------|-----|
| preview | Eevee  | 384  | 16      | on-demand browsing; real-time rasterizer |
| draft   | Cycles | 384  | 24      | default; path traced, denoised |
| final   | Cycles | 768  | 128     | stimuli for a study |

Each image is a deterministic function of the vector and the settings, but the engines differ in shading.
Use one engine for a whole stimulus set, and train the inverse model on images from the engine you'll invert.

## Typical workflow

```bash
# 1. Look at the space
python scripts/render_stimuli.py --out look/mixed --n 32 --quality preview --sheet
python scripts/render_stimuli.py --out look/spire --species spire --n 16 --views 0 30 --sheet

# 2. Training data for the inverse model (shard across terminals with --start/--stop)
python scripts/make_dataset.py --out data/train --n 30000

# 3. Train the encoder (uses MPS automatically)
python scripts/train_inverse.py --data data/train --out models/inverse --epochs 60

# 4. Invert renders
python scripts/invert.py --model models/inverse/encoder.pt --images look/mixed/alien_0003_yaw+0.png --rerender
```

`models/inverse/per_dim.csv` lists the R² for every dimension on held-out renders. A low value means the
dimension barely changes a front-view image at that resolution. For stimulus work those dimensions are
candidates to drop, rescale or exaggerate before running a study.

## Species

The species priors are `mixed`, `spire`, `abyss`, `chitin`, `horned`, `grey`, `mantid`, `cephalo` and
`saurian`. Each one is a Gaussian over all 120 dimensions with species-defining dimensions fixed to ranges.
`sample_individual(base, seed)` keeps a species' macro traits and redraws the identity dimensions (the
nose, mouth, jaw, ears, complexion and the 9 eigen-identity harmonics).

## Caveats

- The encoder only knows images from this renderer: the same camera, lighting preset and background. To
  invert under other conditions, render training data under those conditions (`--lighting`, `--yaw`).
- Dimension 110 (biolum pulse speed) only animates in the browser, so it can't be seen in a still image.
  It's excluded from the training loss.
- The head is still a sculpted sphere. The next quality step is a proper head base mesh with eyelids and
  teeth/mouth interior, and higher-frequency displacement in place of bump-only detail.

## First results (sandbox: 2 CPU cores, no GPU)

The encoder was trained on 3,060 renders (128 px, front view, studio lighting) and tested on 540 held-out
renders:

- Mean R² is 0.23 and median R² is 0.19 across the 119 visible dimensions. With 1,530 training images the
  mean was 0.17, so performance is still climbing with more data, and the network badly overfits at this
  size (its training loss is far below its validation loss). The 30k-image run on the Mac is the real test.
- Well recovered (R² 0.6 to 0.84): ear size, skin hue and saturation, glow intensity, tendrils, horns,
  vault height, eye size and spacing, sagittal ridge, face width, cheekbones, jaw, and several
  eigen-identity harmonics.
- `models/sensitivity.csv` is a check that doesn't depend on the encoder. It flips each dimension from
  -0.8 to +0.8 and measures how much the pixels change. 22 dimensions change the 128 px image by less than
  1.4× the render-noise floor (the floor is the change measured for dim 110, which has no effect):
  nostril, septum and philtrum details, mouth width and corner slant, pupil slit, iris luminance, freckles,
  stripes, camouflage, scars and veins. No model can recover these at this resolution. For stimuli, either
  amplify their geometric and texture effect or treat them as fixed.
