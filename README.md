# sr_degrade

A super-resolution degradation pipeline. If you train SR models and want realistic LR data — phone photos, re-shared social-media JPEGs, archival scans — this gives you a drop-in module that turns HR batches into LR batches on the GPU, with per-sample randomness, and named severity profiles you can sweep over.

Real-ESRGAN-style, runs entirely on GPU as a single `nn.Module`.

```python
from sr_degrade import DegradationPipeline, gpu_augment

degrade = DegradationPipeline.from_profile('medium', scale=4).to(device)

# Per step:
hr = hr.to(device, non_blocking=True)   # [B, 3, H, W] float in [0, 1]
hr = gpu_augment(hr)
lr = degrade(hr)                        # [B, 3, H/4, W/4] float in [0, 1]
```

### What it simulates

A pipeline is a list of stages run in order. Atomic stages:

- **Capture-side:** `VignetteStage`, `ChromaticAberrationStage`, `UnsharpMaskStage`
- **Blur (one kernel family each):** `GaussianBlurStage`, `SincBlurStage`, `DiscBlurStage`, `MotionBlurStage`
- **Other spatial:** `ResizeStage`
- **Pixel-domain:** `NoiseStage` (Gaussian or Poisson), `JPEGStage` (GPU-native `DiffJPEG`), `ToneWashStage`, `ToneClipStage`, `QuantizeStage`

Compositional primitives:

- **`Coupled(prob=p, stages=[...])`** — share one per-sample fire mask across multiple stages, so correlated artifacts co-occur (e.g. vignette + chromatic aberration as a "cheap-lens cluster", or tone drift + sub-8-bit + 3rd JPEG as an "archival cluster")
- **`OneOf(weights=[...], stages=[...])`** — per-sample categorical pick of one inner stage. Leftover weight is pass-through. Used to multiplex blur kernel families so each sample gets exactly one kernel.

Every atomic stage takes a `prob` argument (default `1.0`) that gates per-sample firing.

### Three tiers of API

Pick by how much control you need.

**Tier 1 — named profile.** Five severity steps. The "I want sensible LR for training, leave me alone" tier.

```python
DegradationPipeline.from_profile('low'       , scale=4)   # clean LR + light noise
DegradationPipeline.from_profile('medium'    , scale=4)   # phone photos, mild JPEG
DegradationPipeline.from_profile('high'      , scale=4)   # social-media re-shares
DegradationPipeline.from_profile('higher'    , scale=4)   # heavy compression
DegradationPipeline.from_profile('very_high' , scale=4)   # archival worst-case
```

**Tier 2 — severity vector.** Five continuous axes, each ∈ [0, ∞). Each named profile is just one of these vectors. Use this for severity sweeps, interpolation between named profiles, single-axis tweaks, or stress-testing past canonical max.

| Axis          | Controls                                                              |
|---------------|-----------------------------------------------------------------------|
| `capture`     | Vignette + chromatic aberration fire rate, sensor noise σ, USM        |
| `blur`        | Gaussian σ range; disc + motion blur weights in the kernel multiplex  |
| `resample`    | Resize aggressiveness (up/down/keep mix and range), sinc weights      |
| `compression` | JPEG quality range, chroma offset, 2nd-JPEG fire rate                 |
| `generation`  | 3rd-JPEG quality, sub-8-bit quantize, tone-curve drift                |

```python
# Direct kwargs.
DegradationPipeline.from_severity(
    capture=0.4, blur=0.5, resample=0.5, compression=0.6, generation=0.2,
    scale=4,
)

# "high but with extra blur"
axes = dict(DEGRADATION_PROFILES['high'])
axes['blur'] = 0.7
DegradationPipeline.from_severity(scale=4, **axes)

# Severity sweep for hyperparameter search.
for blur in [0.1, 0.3, 0.5, 0.7, 0.9]:
    pipe = DegradationPipeline.from_severity(
        capture=0.3, blur=blur, resample=0.3, compression=0.3, generation=0.1,
        scale=4,
    )
    # ... train and evaluate
```

The axes are a pragmatic dial, not a clean factorization (USM lives under `capture` for convenience; sinc weight scales with `resample` for historical reasons). They earn their keep as a coarse tuning surface, not a principled one.

**Tier 3 — explicit stage list.** Full control. See "Composing your own" below.

### Composing your own

Build a pipeline by passing a list of stages:

```python
from sr_degrade import (
    DegradationPipeline,
    VignetteStage, ChromaticAberrationStage, UnsharpMaskStage,
    GaussianBlurStage, SincBlurStage, DiscBlurStage, MotionBlurStage,
    ResizeStage, NoiseStage, JPEGStage,
    ToneWashStage, QuantizeStage,
    Coupled, OneOf,
)

# Reusable blur multiplexer — Gaussian 70%, others 10% each.
def blur_mux(sigma_hi):
    return OneOf(weights=[0.7, 0.1, 0.1, 0.1], stages=[
        GaussianBlurStage(sigma_range=(0.0, sigma_hi)),
        SincBlurStage(),
        DiscBlurStage(radius_range=(1, 4)),
        MotionBlurStage(length_range=(3, 12)),
    ])

pipeline = DegradationPipeline([
    Coupled(prob=0.3, stages=[VignetteStage(), ChromaticAberrationStage()]),
    UnsharpMaskStage(prob=0.4),

    blur_mux(3.0),
    ResizeStage(random_scale_prob=(0.2, 0.7, 0.1)),
    NoiseStage(sigma_range=(0, 20)),
    JPEGStage(quality_range=(30, 95)),

    blur_mux(1.5),
    ResizeStage(random_scale_prob=(0.4, 0.4, 0.2)),
    NoiseStage(sigma_range=(0, 12)),
    JPEGStage(quality_range=(30, 95), prob=0.7),

    ResizeStage(scale=4),
    Coupled(prob=0.2, stages=[
        ToneWashStage(severity=0.4),
        JPEGStage(quality_range=(15, 50)),
        QuantizeStage(bit_depth_range=(6, 7)),
    ]),
    QuantizeStage(bit_depth_range=(8, 8)),
]).to(device)
print(pipeline.summary())
```

Every stage takes and returns `[B, 3, H, W]` float in `[0, 1]`. Reordering or inserting stages is moving a line. Don't want motion blur in your kernel mux? Drop `MotionBlurStage` from the `OneOf` and renormalize the weights.

### Save and reload a run's degradation

`config()` round-trips with `from_config`, so the exact degradation distribution can be archived alongside a training run:

```python
import json
(run_dir / 'degradation.json').write_text(json.dumps(pipeline.config()))

# Months later:
cfg = json.loads((run_dir / 'degradation.json').read_text())
pipeline = DegradationPipeline.from_config(cfg).to(device)
```

