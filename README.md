# EXO-GEN

Parametric 3D alien head generator with procedural textures, physically based materials, continuous 10-state expression dynamics, and interactive controls for Blender, the browser, and Python.

| Studio & Latent Overview | Dynamic Expression Movement (Fixed Identity) |
| :---: | :---: |
| ![EXO-GEN Walkthrough Preview](docs/exogen_preview.gif) | ![EXO-GEN Dynamic Expression Pulse](docs/exogen_expression_pulse.gif) |

> **Video Walkthrough (70s, 1080p):** [docs/exogen_walkthrough.mp4](docs/exogen_walkthrough.mp4) &bull; **Technical Report (PDF):** [paper/exogen_tech_report.pdf](paper/exogen_tech_report.pdf) &bull; **Alienify a Portrait:** [Inverse Encoder & Alienify](#inverse-encoder--portrait-transfer-modelsinverse)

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
3. **10 continuous expression states** (`EXPRESSION_SPECS`, each in `[0.0, 1.0]`): `flare`, `coil`, `flush`, `pallor`, `gular`, `bristle`, `pinback`, `cant`, `trill`, and `clench`, mapping onto 29 physiological action channels (ocular/pupil, cranio-dermal, respiratory/gular, appendage/oral, and vascular/bioluminescent) while holding baseline morphological identity fixed at `e = 0`.

Given `(vector, cats)`, `exogen` deforms a foveated 3D head mesh, places socket-anchored eyes and appendages, evaluates seamless 3D spherical noise fields (`fBM` and `Worley`) for albedo, 32-bit bump, roughness, and emission maps, and renders the scene with Blender's Cycles or Eevee engine.

![EXO-GEN Bauplan Diversity](paper/figures/fig1_bauplan_diversity.jpg)

## Repository Layout

```
exogen/latent.py            10 discrete traits, 120 continuous parameters, presets, and samplers
exogen/expressions.py       10-state continuous expression space, action matrix, and dynamic envelopes
exogen/geometry.py          3D head mesh, eye sockets, ears, horns, mandibles, tendrils, and neck shapes
exogen/textures.py          3D spherical procedural albedo, bump, roughness, emission, and eye textures
exogen/fast_gpu.py          PyTorch MPS/CUDA texture synthesis and batched RGBA buffer packing
exogen/render.py            Blender Cycles & Eevee scene setup, lighting presets, and PBR materials
exogen/realtime.py          persistent multi-worker render pool and async background prefetch
blender_addon/              Blender 4.2+/5.x extension (bauplan menus, 10 expression sliders, 120 traits)
web/index.html              Three.js studio, real-time expression transitions, batch WebGL API, ?embed=1
scripts/render_stimuli.py   batch renderer writing PNG/JPGs, CSV/NPY parameters, and contact sheets
scripts/render_expressions.py render expression matrices, intensity sweeps, and animated GIF/WebP clips
scripts/render_vector.py    render a single parameter vector or JSON file from the CLI
scripts/make_dataset.py     multi-factor sharded dataset generator (expressions, lighting, pose, mutations)
scripts/adhoc_producer.py   background ad-hoc shard producer streaming multi-factor faces during training
scripts/train_inverse.py    HybridEncoderV2 multi-scale inverse network trainer with live telemetry
scripts/train_continual_v2.py continual replay trainer with anchor replay and zero-leakage holdout isolation
scripts/live_monitor.py     local HTTP monitor streaming batch losses and per-epoch 3D forward(inverse) renders
scripts/invert.py           image-to-parameter inversion, uncertainty readout, and `--alienify` transfer
scripts/alienify.py         one-command portrait-to-alien CLI (direct readout, xenotype twins, optional GIF)
scripts/run_million_scale.sh single-command million-image dataset generation and streaming training
scripts/build_addon.py      package `dist/exogen_blender_addon.zip`
models/inverse/             pretrained `HybridEncoderV2` checkpoint (`encoder.pt`), `per_dim.csv`, `summary.json`
paper/                      LaTeX source, figures, and compiled PDF technical report
CITATION.cff                academic citation metadata
LICENSE                     academic & open research software license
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
   - Use **00. Bauplan** to switch discrete anatomy, **00b. Expression Display** to scrub or keyframe the 10 continuous expression states (`0.0 -> 1.0`), and **01–08** to adjust the 120 continuous sliders.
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

## High-Throughput & Low-Latency Generation

EXO-GEN includes three mechanisms for sub-second batch generation and million-image dataset rendering:

### 1. Browser WebGL Batch API & Embed Mode (`web/index.html`)

For client-side web applications, `window.ExoGenAPI` renders batches directly on the browser's WebGL context (`~15–20 ms` per image) without server round-trips:

```javascript
// Render 10 deterministic 512x512 WebP images on the client GPU
const batch = window.ExoGenAPI.renderBatch(10, {
  size: 512,
  format: 'image/webp',
  quality: 0.92,
  district: 'mixed',
  seed: 'block-01',
});
// batch -> [{ id, vector, dataUrl, ms }, ...]
```

Appending `?embed=1` (e.g. `web/index.html?embed=1&seed=item-01&district=spire&yaw=15`) hides all studio chrome for clean `<iframe>` embedding and exposes `window.postMessage` handlers (`exogen:setVector`, `exogen:randomize`, `exogen:generateIndividual`, `exogen:renderBatch`).

### 2. GPU Texture Synthesis & Fast Mesh LOD (`exogen/fast_gpu.py`)

When PyTorch (`mps` or `cuda`) is installed, `AlienRenderer` automatically keeps the 3D spherical `fBM` and `Worley` basis tensors in GPU memory (`texture_backend="auto"` or `"gpu"`), cutting procedural PBR texture synthesis + RGBA packing from `~109 ms` (CPU NumPy) to `~6.5 ms` per head. Combining `settings_for("realtime")` (`mesh_lod="fast"`, `144x108` foveated mesh) with fast JPEG/PNG output renders 10 heads in `~0.68 s` on a single Eevee worker:

```python
from exogen import AlienRenderer, settings_for, sample_genome

renderer = AlienRenderer(settings_for("realtime", file_format="JPEG"))
for i in range(10):
    v, cats = sample_genome(f"item-{i}", species="mixed")
    renderer.render(v, f"out/item_{i:02d}.jpg", cats=cats)
```

### 3. Persistent Multi-Worker Pool & Async Prefetch (`exogen/realtime.py`)

`AlienRenderPool` maintains pre-warmed `spawn` worker processes, supporting both parallel synchronous batches (`render_batch`) and non-blocking background rendering (`prefetch_block`, returning a `concurrent.futures.Future` in `<0.3 ms` so upcoming batches finish with `0 ms` foreground wait):

```python
from exogen import AlienRenderPool, RenderSettings, sample_genome

genomes = [sample_genome(f"next-{i}") for i in range(10)]
settings = RenderSettings(engine="EEVEE", size=384, samples=8, texture_size=512,
                          texture_backend="gpu", mesh_lod="fast", file_format="JPEG")

with AlienRenderPool(n_workers=4, settings=settings) as pool:
    # Non-blocking background render while foreground code continues running
    future = pool.prefetch_block(genomes, "out/next_block")
    # ... run foreground work ...
    paths = future.result()  # already on disk -> ~0 ms wait
```

For million-scale training sets, `scripts/make_dataset.py` supports `--workers`, `--fast`, `--format jpg`, and automatic subdirectory sharding (`images/0000/0000000.jpg` when `--n >= 100000`), paired with streaming `DataLoader` training in `scripts/train_inverse.py`:

```bash
python scripts/make_dataset.py --out data/train_1m --n 1000000 \
  --size 224 --engine EEVEE --samples 8 --fast --format jpg --workers 4
```

## Continuous Expression Displays (10 States)

The expression module (`exogen/expressions.py`) modulates a fixed specimen across 10 non-human ethological states (`flare`, `coil`, `flush`, `pallor`, `gular`, `bristle`, `pinback`, `cant`, `trill`, `clench`) with unipolar intensity `e in [0.0, 1.0]^10` (`0.0` = exact neutral identity, `0.2–0.4` = subtle threshold cues, `1.0` = full display).

![EXO-GEN 10-State Expression Matrix](docs/exogen_expressions.jpg)

### Browser Real-Time Transitions & Clip Rendering

```javascript
// Smooth 60 FPS onset -> hold -> return-to-neutral transition in the live WebGL viewport
await window.ExoGenAPI.transitionExpression('gular', {
  intensity: 0.75,
  onsetMs: 380,
  holdMs: 650,
  releaseMs: 480,
  returnNeutral: true,
});

// Render a 16-frame dynamic expression clip on the client GPU
const frames = window.ExoGenAPI.renderExpressionClip(null, 'cant', {
  peak: 0.85,
  frames: 16,
  size: 384,
  format: 'image/webp',
});
```

### Python Static & Dynamic Expression Rendering

```python
from exogen import AlienRenderer, settings_for, sample_genome

v, cats = sample_genome("specimen-01", species="saurian")
renderer = AlienRenderer(settings_for("preview"))

# Single subtle expression frame (intensity = 0.35) or blended dict
renderer.render(v, "out/subtle_coil.png", cats=cats, expr="coil", intensity=0.35)
renderer.render(v, "out/blended.png", cats=cats, expr={"gular": 0.6, "trill": 0.4})

# Animated onset-apex-offset GIF or WebP clip
renderer.render_expression_clip(v, "out/gular_pulse.gif", expr="gular", peak=0.9, n_frames=20, cats=cats)
```

From the CLI:

```bash
python scripts/render_expressions.py --out renders/expr_demo --species saurian --intensities 0.35 1.0 --clip --sheet
```

## Inverse Encoder & Portrait Transfer (`models/inverse/`)

`HybridEncoderV2` (`scripts/train_inverse.py` & `scripts/train_continual_v2.py`, `26.8M` parameters), trained via continual experience replay across `494,500` unique multi-factor specimens (`~3.0M` presentations) and evaluated on `7,000` strictly unseen holdout specimens (`5,600` unseen identities, zero identity overlap), maps a single `224x224` RGB image back to:

1. **10 discrete bauplan posteriors** (`95.5%` mean unseen-identity accuracy; `99.9%` horn type, `99.9%` tendril type, `99.7%` eye count, `99.2%` nose type, `97.5%` bust type, `96.5%` mouth type, `93.3%` ear type, `92.1%` eye type, `91.5%` integument, `85.2%` bioluminescent pattern).
2. **120 continuous parameters and per-dimension uncertainties** (`median R² = 0.576`, `mean R² = 0.523`, `MAE = 0.262`, with `56` dimensions above `R² = 0.60` and `29` above `R² = 0.80` across observability-gated traits under random 3D poses, 4 lighting presets, varied backdrops, and active expressions; `r = 0.898` cross-condition identity correlation on unseen individuals).
3. **10 continuous expression intensities** (`mean R² = 0.651`, `overall MAE = 0.045`, `active MAE = 0.180`) plus auxiliary 3D head pose (`0.76°` yaw MAE) and illumination preset (`99.9%`).

![Held-Out Multi-Factor Alien Inversion](models/inversion_demo_sheet.png)

### Inverting Images & Alienifying Human Portraits

Passing a photograph with `--human-portrait` projects the subject directly into the EXO-GEN parameter space ("what the encoder sees") and, with `--alienify`, transfers the extracted craniofacial proportions (`INDIVIDUAL_DIMS` + `Eigen-Identity 1..9`), complexion luminance, head pose, and expression onto target xenotypes:

![Human Portrait Latent Readout and Alienify Transfer](docs/human_alienify_demo.jpg)

```bash
# One-command portrait alienify (saves Direct Readout + spire, horned, saurian, abyss twins + sheet)
python scripts/alienify.py your_photo.jpg --out out/my_alien

# Optional: also render an animated expression pulse GIF of your alienified twin
python scripts/alienify.py your_photo.jpg --species spire horned --gif gular --out out/my_alien

# General CLI for batch alien/portrait inversion
python scripts/invert.py --model models/inverse/encoder.pt \
  --images stim_01.png stim_02.png --rerender --out out/inverted
```

### Multi-Factor Training, Live Visual Monitor & Million-Scale Runs

```bash
# Start the live browser monitor (loss curves + per-epoch Forward(Inverse) 3D re-renders)
python scripts/live_monitor.py --model-dir models/inverse --port 8765

# Render a multi-factor dataset and train HybridEncoderV2 on Apple Metal (MPS) or CUDA
python scripts/make_dataset.py --out data/train_v04 --n 45000 --size 224 --engine EEVEE --samples 6 --fast --format jpg --workers 8
python scripts/train_inverse.py --data data/train_v04 --out models/inverse --arch base --epochs 26 --batch 128

# Continual ad-hoc shard streaming + experience-replay training (25% anchor replay + 75% fresh shards)
python scripts/adhoc_producer.py --stream-dir data/stream_shards --shard-size 4000 --size 224 --workers 4 &
python scripts/train_continual_v2.py --anchor-data data/train_v04 --stream-dir data/stream_shards \
  --init-ckpt models/inverse/encoder_v2_initial_40k.pt --out models/inverse_continual --rounds 80

# Turnkey 1,000,000-image sharded generation + streaming training (safe Ctrl-C resume)
bash scripts/run_million_scale.sh 1000000 8 large 24
```

## Technical Report & Citation

Technical details, mathematical formulation, and empirical rendering benchmarks are documented in [paper/exogen_tech_report.pdf](paper/exogen_tech_report.pdf). If you use EXO-GEN in research, datasets, or software, please cite:

```bibtex
@techreport{cunningham2026exogen,
  author      = {Cunningham, William A.},
  title       = {{EXO-GEN}: A Hybrid Categorical-Continuous {3D} Morphable Model and Dynamic Expression Space for Out-of-Distribution Face Synthesis},
  institution = {Department of Psychology and Department of Computer Science, University of Toronto},
  year        = {2026},
  month       = dec,
  type        = {Technical Report},
  url         = {https://github.com/wacunn/exogen/blob/main/paper/exogen_tech_report.pdf}
}
```

## License

Released under the [EXO-GEN Academic & Open Research Software License](LICENSE) (see `blender_addon/blender_manifest.toml` for GPL-3.0-or-later Blender extension packaging compatibility).
