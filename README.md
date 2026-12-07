# EXO-GEN

Parametric 3D alien head generator with procedural textures, physically based materials, continuous 10-state expression dynamics, and interactive controls for Blender, the browser, and Python.

| Studio & Latent Overview | Dynamic Expression Movement (Fixed Identity) |
| :---: | :---: |
| ![EXO-GEN Walkthrough Preview](docs/exogen_preview.gif) | ![EXO-GEN Dynamic Expression Pulse](docs/exogen_expression_pulse.gif) |

> **Video Walkthrough (70s, 1080p):** [docs/exogen_walkthrough.mp4](docs/exogen_walkthrough.mp4) &bull; **Technical Report (PDF):** [paper/exogen_tech_report.pdf](paper/exogen_tech_report.pdf) &bull; **Causal Counterfactuals:** [Frontalize, Rotate & Re-Express](#causal-latent-manipulation-frontalization-novel-views--expression-transfer) &bull; **Alienify a Portrait:** [Inverse Encoder & Alienify](#inverse-encoder--portrait-transfer-modelsinverse)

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
exogen/morphometrics.py     32 gauge-invariant 3D craniofacial calipers & surface optical traits (`Median R^2 = 0.957`)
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
scripts/adhoc_highlod_set3.py pure 320x320 High-LOD (224x168 mesh, 1024px PBR) shard producer for Set 3
scripts/train_inverse.py    HybridEncoderV2 & HybridEncoderV2Foveal inverse networks with live telemetry
scripts/train_continual_v2.py continual replay trainer with anchor replay and zero-leakage holdout isolation
scripts/train_set3_highlod.py dual-scale foveal 320x320 continual trainer targeting fine micro-anatomy
scripts/live_monitor.py     local HTTP monitor streaming losses, matched reconstructions, and causal cards
scripts/invert.py           image-to-parameter inversion, `--multiview`, `--refine`, and `--alienify` transfer
scripts/causal_reconstruct.py causal `do(...)` frontalization, 3D rotation, emotion transfer, and GT benchmark
scripts/compute_pixel_jacobian.py 120-D rendered pixel-Jacobian, 3D collinearity & identifiability baseline
scripts/score_psych_biases.py 32-trait 3D morphometric calibration & paired de-attenuated human bias scorer
scripts/multiview_benchmark.py multi-view Bayesian precision pooling benchmark (1 vs 2, 3, and 4 views)
scripts/abs_benchmark.py    feedforward vs recurrent Analysis-by-Synthesis (`--refine`) benchmark
scripts/evaluate_inversion.py standalone unseen High-LOD per-dim R^2 benchmark & Cycles demo-sheet evaluator
scripts/alienify.py         one-command portrait-to-alien CLI (direct readout, xenotype twins, optional GIF)
scripts/reproduce_set3_pipeline.sh end-to-end 3-stage training (Set 1 -> Set 2 -> Set 3) & causal benchmark
scripts/run_million_scale.sh single-command million-image dataset generation and streaming training
scripts/build_addon.py      package `dist/exogen_blender_addon.zip`
models/inverse/             pretrained `HybridEncoderV2Foveal` (`encoder.pt`), per-stage summaries, `per_dim.csv`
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

`HybridEncoderV2Foveal` (`scripts/train_inverse.py` & `scripts/train_set3_highlod.py`, `31.9M` parameters, `models/inverse/encoder.pt`) combines a `224x224` multi-scale global/bauplan stream with a `320x320` foveal convolutional pyramid and localized facial-zone luminance/specular/high-frequency statistics (`574,500+` unique generated faces across three cumulative training stages, evaluated with zero identity overlap):

| Weight Set | Input / Architecture | Unique Pool | Unseen High-LOD Med $R^2$ | Mean $R^2$ | Micro-20 Mean $R^2$ | Bauplan Acc | Expression $R^2$ | Yaw MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Set 1** (`summary_40k.json`) | `224x224` `HybridEncoderV2` | `40,500` | `0.440` | `0.435` | `0.020` | `93.4%` | `0.492` | `1.27°` |
| **Set 2** (`summary_495k.json`) | `224x224` `HybridEncoderV2` | `494,500` | `0.599` | `0.538` | `0.085` | `95.8%` | `0.645` | `0.75°` |
| **Set 3** (`encoder.pt`, `summary_set3.json`) | `320x320` `HybridEncoderV2Foveal` | `574,500+` (`+80k` `1024px` High-LOD) | **`0.610`** (peak `0.611`) | **`0.549`** | **`0.099`** | **`96.0%`** | **`0.668`** | **`0.74°`** |

On the `2,500`-image unseen High-LOD multi-factor holdout (`2,000` unseen identities across random 3D poses, 4 lighting presets, varied backdrops, and active expressions; `7,000`-image standard holdout also logged in `models/inverse/summary.json`), the default Set 3 checkpoint recovers:

1. **10 discrete bauplan posteriors** (`96.0%` mean unseen-identity accuracy; `100.0%` horn type, `99.8%` tendril type, `99.6%` eye count, `99.4%` nose type, `99.1%` bust type, `96.7%` mouth type, `94.7%` ear type, `93.0%` integument, `92.2%` eye type, `85.1%` bioluminescent pattern).
2. **120 continuous parameters and per-dimension uncertainties** (`median R² = 0.610`, `mean R² = 0.549`, `MAE = 0.252`, with `62` dimensions above `R² = 0.60` and `30` above `R² = 0.80` under exact forward-model Jacobian observability gating; `r = 0.899` cross-condition identity correlation across pose/lighting/expression changes).
3. **10 continuous expression intensities** (`mean R² = 0.668`, `overall MAE = 0.044`, `active MAE = 0.178`) plus auxiliary 3D head pose (`0.74°` yaw MAE) and illumination preset (`100.0%`).

![Held-Out Multi-Factor Alien Inversion](models/inversion_demo_sheet.png)

### Causal Latent Manipulation: Frontalization, Novel Views & Expression Transfer

Because `invert_full` separates invariant 3D morphology `(c_hat, v_hat)` from transient viewing and physiological state `(e_hat, p_hat, l_hat)`, a single raw 2D image (captured at an oblique angle, side-lit, and mid-expression) supports both **(a) matched-state reconstruction** (`Render(v_hat, c_hat, p_hat, e_hat, l_hat)`) and **(b) causal `do(...)` interventions** holding `(v_hat, c_hat)` fixed while setting canonical frontal pose (`yaw = 0°, expr = 0`), opposite-hemisphere 3D rotations (`±28°`), or novel expressions (`flare`, `gular`, `cant`, `clench`, `trill`):

![Causal 3D Turntable and Expression Synthesis from a Single 2D Input](docs/causal_turntable.gif)

On `12` strictly unseen Cycles path-traced multi-species subjects rendered only once at steep oblique angles (`|yaw| in [24°, 28°]`) with strong active expressions (`intensity = 0.88`) and varied lighting (`models/inverse/causal_counterfactual_metrics.json`), causal forward interventions from the single input image closely track ground-truth 3D counterfactuals (vs. non-causal 2D input copying):

| Target Condition from Single Oblique+Expressive 2D Input | PSNR (dB) | Foreground RGB $r$ | Full-Frame RGB $r$ | 3D Silhouette IoU |
| :--- | :---: | :---: | :---: | :---: |
| *Naive 2D Input Copy vs. Face-On Neutral Ground Truth* | `17.96` | `0.317` | `0.540` | `0.851` |
| *Naive 2D Input Copy vs. Opposite `±28°` Ground Truth (`~54°` turn)* | `17.70` | `0.252` | `0.483` | `0.832` |
| **(a) Matched Reconstruction** (`p_hat, e_hat, l_hat`) | **`22.69`** | **`0.733`** | **`0.821`** | **`0.921`** |
| **(b1) Causal Face-On Neutral** (`do(yaw=0°, expr=0, studio)`) | **`23.62`** | **`0.804`** | **`0.860`** | **`0.921`** |
| **(b2) Causal Opposite 3/4 Pose** (`do(yaw=±28°, expr=0)`, `~54°` turn) | **`23.41`** | **`0.774`** | **`0.839`** | **`0.912`** |
| **(b3) Causal Novel Emotion** (`do(yaw=0°, expr=e_novel:0.88)`) | **`23.49`** | **`0.796`** | **`0.853`** | **`0.910`** |
| **(b4) Joint Novel Pose + Emotion** (`do(yaw=±22°, expr=e_novel2:0.88)`) | **`23.33`** | **`0.767`** | **`0.828`** | **`0.915`** |

![Causal Counterfactual Ground-Truth Verification and Human OOD Manipulation](docs/causal_counterfactual_demo.jpg)

```bash
# Given raw pixels: (a) matched reconstruction + (b) face-on neutral, novel rotations, novel emotions, and 3D turntable GIF
python scripts/causal_reconstruct.py --model models/inverse/encoder.pt \
  --images face.png --novel-poses -28,2 +28,2 --novel-expressions flare gular cant clench \
  --turntable-gif --out out_causal/

# Same pipeline on a real human portrait (plus optional alienified counterfactual row)
python scripts/causal_reconstruct.py --model models/inverse/encoder.pt \
  --images portrait.jpg --human-portrait --alienify-species spire --turntable-gif --out out_causal/

# Direct causal flags on `scripts/invert.py`
python scripts/invert.py --model models/inverse/encoder.pt --images stim_01.png --rerender \
  --frontalize --novel-poses=-28,2 +28,2 --novel-expressions flare gular --sheet out_inv/sheet.jpg

# Reproduce the unseen ground-truth counterfactual benchmark + plate + turntable GIF
python scripts/causal_reconstruct.py --model models/inverse/encoder.pt \
  --verify-unseen 12 --showcase-subjects 3 \
  --showcase-out docs/causal_counterfactual_demo.jpg \
  --turntable-out docs/causal_turntable.gif \
  --metrics-out models/inverse/causal_counterfactual_metrics.json
```

### Computational Psychophysics Suite: Physical 3D Morphometrics, De-Attenuated Bias Scoring, Multi-View Pooling & Analysis-by-Synthesis

All extensions operate strictly on top of the frozen Set 3 weights (`models/inverse/encoder.pt`):

#### 1. Gauge-Invariant 3D Physical Morphometrics (`Median R² = 0.957`) & Paired De-Attenuated Bias Scoring (`exogen/morphometrics.py`, `scripts/score_psych_biases.py`)
Because EXO-GEN's 120 sculpting sliders include collinear handles (e.g., 4 sliders stretching vertical head height, 4 pushing nasal projection, 3 modulating dermal lightness), raw slider `R²` (`0.610`) reflects authoring gauge freedom rather than 3D shape error (`3D head vertex XYZ R² = 0.907`, `UV skin albedo R² = 0.959`). Measuring **32 deterministic physical 3D calipers and surface optical traits** (`Head Height`, `Crown/Temple/Cheekbone/Jaw/Neck Width`, `Eye Diameter`, `Inter-Orbital Spacing`, `Nose/Brow/Chin Projection`, `Ear/Horn/Tendril Span`, `Skin Lightness/Opponent Color/Chroma/Gloss`, `Biolum Flux`) on the `2,500` unseen High-LOD holdout faces (`models/inverse/morphometric_calibration_32d.csv`) achieves **`Median R² = 0.957` (`Median r = 0.979`)**, with `20 / 32` traits above `R² = 0.90` and `30 / 32` above `R² = 0.71`.

To score human perceptual or memory reconstruction biases without MMSE regression-to-the-mean artifacts, `scripts/score_psych_biases.py` passes **both** `stimulus_image` and `response_image` through the frozen encoder and normalizes by the held-out calibration slope `gamma_k` (`Delta_cal = (Phi(f(I_resp)) - Phi(f(I_stim))) / gamma_k`), achieving exact zero bias under the null hypothesis and `r = 0.947` (`RMSE = 0.094 SD`) bias-profile recovery across `300` unseen simulated trials (`models/inverse/bias_recovery_validation.json`):

![32 Physical 3D Morphometrics R^2 and Simulated Human Bias Recovery](docs/morphometric_validity_and_bias_recovery.png)

```bash
# Score real participant (stimulus_image, response_image) trial pairs -> trial_level_biases.csv & group_bias_summary.csv
python scripts/score_psych_biases.py --pairs-csv my_study_trials.csv --out results/psych_biases/

# Reproduce the 2,500-face 32-trait morphometric calibration + 300-trial bias-recovery validation
python scripts/score_psych_biases.py --fit-calibration --validate-bias-recovery 300 --workers 6
```

#### 2. 120-D Physical Pixel-Jacobian & Collinearity Baseline (`models/inverse/pixel_jacobian_120d.csv`)
Finite-difference High-LOD perturbations (`v_d = -0.70` vs. `+0.70` across `2,856` paired renders in `scripts/compute_pixel_jacobian.py`) measure how strongly each parameter physically alters 2D RGB pixels (`rms_rgb`, `peak_p99_rgb`, `salient_area_frac`), 3D rotation parallax (`yaw30_to_frontal_ratio`), and 3D mesh Jacobian cosine collinearity (`max_mesh_collinear_cos` in `models/inverse/identifiability_report.json`):
- Physical 2D signal energy correlates strongly with unseen recovery (`Spearman rho = 0.592`, `p < 1e-12`).
- Quantifies exact physical ceilings for psychophysical regression covariates: e.g., posterior occlusion (`Occipital Protrusion`: `0.3%` area, `7.8x` `30°/0°` parallax), Z-depth foreshortening (`Eye Protrusion`: `2.3x` `30°/0°` parallax), and algebraically coupled cranial pairs whose combined variance reaches the Bayes-optimal ceiling (`Crown Tapering [5] + Parietal Bulge [7]`: `|cos| = 1.000`, `R² = 0.603 + 0.401 = 1.004`; `Vault Height [9] + Forehead Height [12]`: `|cos| = 1.000`, `R² = 0.849 + 0.193 = 1.041`).

![120-D Physical 2D Pixel Identifiability vs Unseen R^2](docs/identifiability_vs_r2.png)

#### 3. Multi-View Bayesian Precision Pooling (`--multiview` / `invert_multiview`)
When stimuli include multiple angles or video frames of the same individual, `invert_multiview` (`scripts/invert.py`, benchmarked across `400` unseen identities / `1,600` renders in `models/inverse/multiview_metrics.json`) pools discrete bauplan log-posteriors and combines per-view continuous estimates via heteroscedastic precision `sigma_kd^-2` weighted by view-angle depth parallax:

| Observation Condition (`400` Unseen Identities) | Median $R^2$ | Mean $R^2$ | Sagittal Depth-16 $R^2$ | Dims $R^2 > 0.60$ | Bauplan Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single Oblique Expressive View (`-28°`) | `0.502` | `0.476` | `0.318` | `42` | `95.3%` |
| Single Frontal View (`0°`) | `0.610` | `0.561` | `0.370` | `61` | `96.4%` |
| 2-View Precision Pool (`0°` + `+28°`) | `0.633` | `0.568` | `0.381` | `61` | `97.2%` |
| 3-View Turntable Pool (`-28°, 0°, +28°`) | `0.623` | `0.572` | `0.390` | `63` | `97.1%` |
| **4-View Multi-Angle Pool** | **`0.638`** | **`0.582`** | **`0.402`** | **`65`** | **`97.5%`** |

#### 4. Recurrent Test-Time Analysis-by-Synthesis (`--refine` / `refine_inversion_abs`)
Pairs the fast feedforward pass (`~19 ms` CPU/MPS ventral readout) with an optional `22`-step closed-loop forward-renderer pass (`~2.5 s` Eevee inner loop combining predictive-coding latent residual feedback and uncertainty-ranked coordinate search, anchored to `N(mu_0, sigma_0^2)`). Across `16` unseen oblique expressive subjects (`8` Cycles path-traced OOD + `8` Eevee in `models/inverse/abs_refinement_metrics.json`):

| Inference Mode (`16` Unseen Oblique + Expressive Subjects) | Active Latent $r$ | Yaw MAE | Matched PSNR | Matched FG $r$ | Unseen `0°` Face-On PSNR | Face-On FG $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pass 1: Feedforward Only** (`invert_full`) | `0.744` | `1.24°` | `23.33 dB` | `0.781` | `24.57 dB` | `0.841` |
| **Pass 2: Feedforward + Recurrent AbS** (`--refine`) | **`0.772`** | **`0.70°`** | **`26.13 dB`** | **`0.864`** | **`26.46 dB`** | **`0.884`** |

![Feedforward Pass vs Recurrent Analysis-by-Synthesis Refinement](docs/analysis_by_synthesis_demo.jpg)

```bash
# Multi-view precision pooling across 2+ angles/frames of the same subject
python scripts/invert.py --model models/inverse/encoder.pt \
  --images subj_left28.png subj_front0.png subj_right28.png --multiview --rerender --frontalize --out out_mv/

# Single-image inversion + recurrent Analysis-by-Synthesis refinement (`--refine`) + causal frontalization
python scripts/causal_reconstruct.py --model models/inverse/encoder.pt \
  --images stim_01.png --refine --refine-steps 22 --out out_abs/

# Reproduce the 120-D pixel-Jacobian table, 400-ID multi-view benchmark, and 16-subject AbS benchmark
python scripts/compute_pixel_jacobian.py --workers 6
python scripts/multiview_benchmark.py --n-identities 400 --workers 6
python scripts/abs_benchmark.py --n-subjects 16 --refine-steps 22
```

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

### Reproducing Evaluation, Multi-Stage Training & Million-Scale Runs

```bash
# 1. Reproduce unseen High-LOD per-dim R^2 + Cycles demo sheet directly from shipped `encoder.pt` (zero pre-existing data needed)
python scripts/evaluate_inversion.py --model models/inverse/encoder.pt \
  --render-unseen 2500 --workers 4 --demo-sheet out_eval/inversion_demo_sheet.png --out out_eval/

# 2. Reproduce the full 3-stage training pipeline from scratch (Set 1 -> Set 2 -> Set 3 + unseen & causal benchmarks)
bash scripts/reproduce_set3_pipeline.sh

# 3. Start the live browser monitor (loss curves + Matched Recon + Causal Face-On / 3D Rotation / Novel Emotion cards)
python scripts/live_monitor.py --model-dir models/inverse_set3 \
  --baseline-model models/inverse/encoder_v2_495k.pt --port 8765

# 4. Individual stage commands (Anchor -> Continual 224px -> Set 3 320px Dual-Scale Foveal)
python scripts/make_dataset.py --out data/train_v04 --n 45000 --size 224 --engine EEVEE --samples 6 --fast --format jpg --workers 8
python scripts/train_inverse.py --data data/train_v04 --out models/inverse_set1 --arch base --epochs 26 --batch 128

python scripts/adhoc_highlod_set3.py --stream-dir data/v3_pipeline/set3_highlod_shards --shard-size 2000 --target-new 80000 --size 320 --texture-size 1024 --workers 4 &
python scripts/train_set3_highlod.py --out models/inverse_set3 --promote-default models/inverse/encoder.pt --rounds 36 --size 320

# 5. Turnkey 1,000,000-image sharded generation + streaming training (safe Ctrl-C resume)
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
