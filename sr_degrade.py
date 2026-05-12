"""
sr_degrade — composable image degradation for super-resolution training.

Takes batches of high-resolution images and produces low-resolution
versions with realistic capture, compression, and archival artifacts.
Built to run entirely on GPU so it can sit inline in a training loop
without stalling on CPU↔GPU transfers.

    Input:  [B, 3, H, W] float in [0, 1]
    Output: [B, 3, H', W'] float in [0, 1]

A pipeline is a list of stages run in order. Atomic stages:

    VignetteStage              ChromaticAberrationStage   UnsharpMaskStage
    GaussianBlurStage          SincBlurStage              DiscBlurStage
    MotionBlurStage            ResizeStage                NoiseStage
    JPEGStage                  ToneWashStage              ToneClipStage
    QuantizeStage

Compositional primitives:

    Coupled(stages=[s1, s2], prob=p)        # shared per-sample fire mask
    OneOf(weights=[w1, w2], stages=[s1,s2]) # per-sample categorical pick

The pipeline itself just runs stages in order:

    pipeline = DegradationPipeline([
        Coupled(prob=0.3, stages=[VignetteStage(), ChromaticAberrationStage()]),
        UnsharpMaskStage(prob=0.4),
        OneOf(weights=[0.7, 0.1, 0.1, 0.1], stages=[
            GaussianBlurStage(sigma_range=(0.2, 3.0)),
            SincBlurStage(),
            DiscBlurStage(radius_range=(1, 4)),
            MotionBlurStage(length_range=(3, 12)),
        ]),
        ResizeStage(random_scale_prob=(0.2, 0.7, 0.1)),
        NoiseStage(sigma_range=(0, 20)),
        JPEGStage(quality_range=(30, 95)),
        ResizeStage(scale=4),
        Coupled(prob=0.2, stages=[
            ToneWashStage(severity=0.4),
            JPEGStage(quality_range=(15, 50)),
            QuantizeStage(bit_depth_range=(6, 7)),
        ]),
        QuantizeStage(bit_depth_range=(8, 8)),
    ])
    lr = pipeline(hr)

Three tiers of API by control vs convenience:

    # Named profile — coarse dial, 5 names.
    pipeline = DegradationPipeline.from_profile('medium', scale=4)

    # Severity vector — 5-axis continuous dial; good for sweeps.
    pipeline = DegradationPipeline.from_severity(
        capture=0.3, blur=0.3, resample=0.35, compression=0.4, generation=0.1,
        scale=4,
    )

    # Explicit stage list — full control (the example above).
    pipeline = DegradationPipeline([...])

Configs round-trip:

    cfg = pipeline.config()                          # list[dict]
    pipe2 = DegradationPipeline.from_config(cfg)

Stage contract:

    forward(img: Tensor) -> Tensor
        img: [B, 3, H, W] float in [0, 1]
        out: same range; same shape unless this stage resizes

Stages with `prob < 1.0` fire per-sample (each image in the batch flips
its own coin). ResizeStage has no `prob` arg — its `random` mode bakes
in a "keep" probability instead, since resize changes spatial dims
uniformly across the batch.

`gpu_augment` is a separate top-level helper for flip / 90°-rotation
augmentation. Call it on the HR batch before degradation.
"""

from __future__ import annotations

import math
import random as py_random
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ── Top-level utility ────────────────────────────────────────────────


def gpu_augment(batch: Tensor) -> Tensor:
    """Per-sample flips + per-batch 90° rotation. Square patches assumed."""
    hflip = torch.rand(batch.shape[0], 1, 1, 1, device=batch.device) < 0.5
    batch = torch.where(hflip, batch.flip(-1), batch)
    vflip = torch.rand(batch.shape[0], 1, 1, 1, device=batch.device) < 0.5
    batch = torch.where(vflip, batch.flip(-2), batch)
    rot = py_random.randint(0, 3)
    if rot > 0:
        batch = torch.rot90(batch, rot, [2, 3])
    return batch


# ── Internal kernel + resize helpers ─────────────────────────────────


def _resize(img: Tensor, h: int, w: int, mode: str) -> Tensor:
    """Resize, with antialias=True on bilinear/bicubic downsamples.

    Without it, LR drifts from the MATLAB ``imresize`` / PIL ``BICUBIC``
    convention every standard SR benchmark LR pair assumes.
    """
    kw: dict = {'size': (h, w), 'mode': mode}
    if mode != 'area':
        kw['align_corners'] = False
    is_downsample = h < img.shape[2] or w < img.shape[3]
    if mode in ('bilinear', 'bicubic') and is_downsample:
        kw['antialias'] = True
    return F.interpolate(img, **kw)


def _gaussian_family_kernels_batch(
    kernel_size: int,
    sigma_x: Tensor, sigma_y: Tensor,
    angle_rad: Tensor, beta: Tensor,
    device: torch.device,
) -> Tensor:
    """Per-sample rotated anisotropic generalized Gaussian kernels."""
    center = kernel_size // 2
    axis = torch.arange(kernel_size, device=device, dtype=torch.float32) - center
    y_grid, x_grid = torch.meshgrid(axis, axis, indexing='ij')
    x_grid = x_grid[None, :, :]
    y_grid = y_grid[None, :, :]

    cos_a = torch.cos(angle_rad)[:, None, None]
    sin_a = torch.sin(angle_rad)[:, None, None]
    x_rot =  cos_a * x_grid + sin_a * y_grid
    y_rot = -sin_a * x_grid + cos_a * y_grid

    sx = sigma_x[:, None, None].clamp(min=1e-3)
    sy = sigma_y[:, None, None].clamp(min=1e-3)
    elliptical_dist_sq = (x_rot ** 2) / (sx ** 2) + (y_rot ** 2) / (sy ** 2)
    weights = torch.exp(-0.5 * torch.pow(elliptical_dist_sq, beta[:, None, None] / 2.0))
    return weights / weights.sum(dim=(1, 2), keepdim=True)


def _sinc_kernels_batch(
    kernel_size: int,
    omega: Tensor,
    device: torch.device,
) -> Tensor:
    """Per-sample Hann-windowed 2D sinc kernels."""
    center = kernel_size // 2
    axis = torch.arange(kernel_size, device=device, dtype=torch.float32) - center
    y_grid, x_grid = torch.meshgrid(axis, axis, indexing='ij')
    radius = torch.sqrt(x_grid ** 2 + y_grid ** 2)

    cutoff = omega[:, None, None]
    radius_b = radius[None, :, :]
    # At r=0, sin(ω·r) / (π·r) is 0/0; L'Hôpital gives the limit as ω/π.
    sinc = torch.where(
        radius_b < 1e-6,
        cutoff / math.pi,
        torch.sin(cutoff * radius_b) / (math.pi * radius_b),
    )
    hann = torch.where(
        radius <= center,
        0.5 * (1.0 + torch.cos(math.pi * radius / center)),
        torch.zeros_like(radius),
    )
    weights = sinc * hann[None, :, :]
    return weights / weights.sum(dim=(1, 2), keepdim=True)


def _disc_kernels_batch(
    kernel_size: int,
    disc_radius: Tensor,
    device: torch.device,
) -> Tensor:
    """Per-sample antialiased disc kernels for defocus / bokeh blur."""
    center = kernel_size // 2
    axis = torch.arange(kernel_size, device=device, dtype=torch.float32) - center
    y_grid, x_grid = torch.meshgrid(axis, axis, indexing='ij')
    radius = torch.sqrt(x_grid ** 2 + y_grid ** 2)

    # +0.5 shift makes the disc boundary a 1-pixel antialiased ramp.
    signed_dist_inside = disc_radius[:, None, None] - radius[None, :, :]
    weights = torch.clamp(signed_dist_inside + 0.5, 0.0, 1.0)
    return weights / weights.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)


def _motion_kernels_batch(
    kernel_size: int,
    length: Tensor,
    angle: Tensor,
    device: torch.device,
) -> Tensor:
    """Per-sample linear motion blur kernels."""
    center = kernel_size // 2
    axis = torch.arange(kernel_size, device=device, dtype=torch.float32) - center
    y_grid, x_grid = torch.meshgrid(axis, axis, indexing='ij')
    x_grid = x_grid[None, :, :]
    y_grid = y_grid[None, :, :]

    cos_a = torch.cos(angle)[:, None, None]
    sin_a = torch.sin(angle)[:, None, None]
    along  =  cos_a * x_grid + sin_a * y_grid
    across = -sin_a * x_grid + cos_a * y_grid

    half_len = length[:, None, None] / 2.0
    along_w  = torch.clamp(half_len - torch.abs(along) + 0.5, 0.0, 1.0)
    across_w = torch.clamp(1.0 - torch.abs(across), 0.0, 1.0)

    weights = along_w * across_w
    return weights / weights.sum(dim=(1, 2), keepdim=True).clamp(min=1e-6)


def _apply_per_sample_kernel(img: Tensor, kernels: Tensor) -> Tensor:
    """Apply a different 2D kernel to each image in a batch, in one conv call.

    Uses the grouped-conv trick: collapse the batch into the channel
    axis and treat each (sample, channel) pair as its own group.
    """
    B, C, H, W = img.shape
    ks = kernels.shape[-1]

    img_as_groups = img.reshape(1, B * C, H, W)
    weights = (
        kernels.unsqueeze(1)
               .expand(B, C, ks, ks)
               .reshape(B * C, 1, ks, ks)
    )
    out = F.conv2d(img_as_groups, weights, padding=ks // 2, groups=B * C)
    return out.reshape(B, C, H, W)


def _sample_chroma_offset(B: int, prob: float, lo: int, hi: int,
                          device: torch.device) -> Tensor:
    """Per-sample chroma quality offset; ``[B]`` tensor, zero where the prob doesn't fire."""
    fire_mask = torch.rand(B, device=device) < prob
    offset = torch.randint(lo, hi + 1, (B,), device=device).float()
    return torch.where(fire_mask, offset, torch.zeros_like(offset))


# ── DiffJPEG ─────────────────────────────────────────────────────────


class DiffJPEG(nn.Module):
    """GPU-native JPEG simulation in [0, 255]; per-sample quality and chroma offset.

    Pipeline: RGB → YCbCr, 4:2:0 chroma subsampling, 8×8 block DCT, Annex K
    quantization, inverse DCT, chroma upsample, YCbCr → RGB.

    Public callers should usually use :class:`JPEGStage` (which works in
    [0, 1] like the rest of the pipeline). DiffJPEG is exposed for tools
    that already speak the [0, 255] convention.
    """

    def __init__(self):
        super().__init__()
        dct_basis = torch.zeros(8, 8)
        for i in range(8):
            for j in range(8):
                if i == 0:
                    dct_basis[i, j] = 1.0 / math.sqrt(8.0)
                else:
                    dct_basis[i, j] = math.sqrt(2.0 / 8.0) * math.cos(
                        (2 * j + 1) * i * math.pi / 16.0)
        self.register_buffer('dct_basis',   dct_basis)
        self.register_buffer('dct_basis_T', dct_basis.t())

        # Annex K of the JPEG spec.
        self.register_buffer('y_table', torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ], dtype=torch.float32))
        self.register_buffer('c_table', torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ], dtype=torch.float32))

    def _scale_table(self, base: Tensor, quality: Tensor) -> Tensor:
        q = quality.clamp(1.0, 100.0)
        # libjpeg: q 1 → ×50, q 50 → ×1, q 100 → ×0.
        scale = torch.where(q < 50.0, 5000.0 / q, 200.0 - 2.0 * q)
        scaled = base[None, :, :] * scale[:, None, None]
        return torch.clamp(torch.floor((scaled + 50.0) / 100.0), 1, 255)

    def _compress(self, x: Tensor, qtable: Tensor) -> Tensor:
        B, _, H, W = x.shape
        bh, bw = H // 8, W // 8
        blocks = (x.reshape(B, bh, 8, bw, 8).permute(0, 1, 3, 2, 4))
        coeffs = self.dct_basis @ blocks @ self.dct_basis_T
        qt = qtable[:, None, None, :, :]
        quantized = torch.round(coeffs / qt) * qt
        rec = self.dct_basis_T @ quantized @ self.dct_basis
        return rec.permute(0, 1, 3, 2, 4).reshape(B, 1, H, W)

    @torch.no_grad()
    def forward(self, x: Tensor, quality, chroma_quality_offset=0) -> Tensor:
        B, _, H, W = x.shape
        device = x.device

        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        q_per = (quality if isinstance(quality, Tensor)
                 else torch.full((B,), float(quality), device=device)).float()
        co_per = (chroma_quality_offset if isinstance(chroma_quality_offset, Tensor)
                  else torch.full((B,), float(chroma_quality_offset), device=device)).float()
        chroma_q = torch.clamp(q_per - co_per, min=5.0)

        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y  =  0.299    * r + 0.587    * g + 0.114    * b
        cb = -0.168736 * r - 0.331264 * g + 0.5      * b + 128.0
        cr =  0.5      * r - 0.418688 * g - 0.081312 * b + 128.0

        cb_sub = F.avg_pool2d(cb, 2)
        cr_sub = F.avg_pool2d(cr, 2)

        luma_qt   = self._scale_table(self.y_table, q_per)
        chroma_qt = self._scale_table(self.c_table, chroma_q)

        y      = self._compress(y      - 128, luma_qt)   + 128
        cb_sub = self._compress(cb_sub - 128, chroma_qt) + 128
        cr_sub = self._compress(cr_sub - 128, chroma_qt) + 128

        cb = F.interpolate(cb_sub, scale_factor=2, mode='bilinear', align_corners=False)
        cr = F.interpolate(cr_sub, scale_factor=2, mode='bilinear', align_corners=False)

        out_r = y + 1.402    * (cr - 128)
        out_g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
        out_b = y + 1.772    * (cb - 128)
        out = torch.clamp(torch.cat([out_r, out_g, out_b], dim=1), 0, 255)
        return out[:, :, :H, :W] if (pad_h or pad_w) else out


# ── Stage bases ──────────────────────────────────────────────────────


def _jsonify(v):
    """Coerce tuples → lists recursively so config() is stable across JSON round-trips."""
    if isinstance(v, tuple) or isinstance(v, list):
        return [_jsonify(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonify(x) for k, x in v.items()}
    return v


class _BaseStage(nn.Module):
    """Records init kwargs for config() round-tripping."""

    def __init__(self):
        super().__init__()
        self._init_kwargs: dict = {}

    def _stash(self, **kwargs) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)
            self._init_kwargs[k] = v

    def config(self) -> dict:
        return {'type': type(self).__name__, **_jsonify(self._init_kwargs)}


class Stage(_BaseStage):
    """Atomic stage with per-sample probability gating.

    Subclasses implement :meth:`_transform` (the unconditional pass);
    :meth:`forward` wraps it with per-sample firing based on ``prob``.
    Coupled and OneOf bypass ``forward`` and call ``_transform`` directly
    so they can apply their own fire/selection masks.

    Named ``_transform`` rather than ``_apply`` because ``nn.Module._apply``
    is the internal hook PyTorch uses for ``.to(device)`` and the like —
    overriding it would break device migration.
    """

    @torch.no_grad()
    def forward(self, img: Tensor) -> Tensor:
        if self.prob <= 0.0:
            return img
        applied = self._transform(img)
        if self.prob >= 1.0:
            return applied
        B = img.shape[0]
        fire = torch.rand(B, device=img.device) < self.prob
        return torch.where(fire[:, None, None, None], applied, img)

    def _transform(self, img: Tensor) -> Tensor:
        raise NotImplementedError


# ── Atomic stages ────────────────────────────────────────────────────


class VignetteStage(Stage):
    """Radial illumination falloff (cheap-lens look)."""

    def __init__(self, *,
                 strength_range: tuple[float, float] = (0.1, 0.4),
                 falloff_range:  tuple[float, float] = (1.5, 3.0),
                 center_offset:  float = 0.15,
                 prob: float = 1.0):
        super().__init__()
        self._stash(strength_range=strength_range,
                    falloff_range=falloff_range,
                    center_offset=center_offset,
                    prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        B, _, H, W = img.shape
        device = img.device
        off = self.center_offset
        cx = torch.empty(B, device=device).uniform_(-off, off)
        cy = torch.empty(B, device=device).uniform_(-off, off)
        strength = torch.empty(B, device=device).uniform_(*self.strength_range)
        falloff  = torch.empty(B, device=device).uniform_(*self.falloff_range)

        ny = torch.linspace(-1, 1, H, device=device)
        nx = torch.linspace(-1, 1, W, device=device)
        y_grid, x_grid = torch.meshgrid(ny, nx, indexing='ij')
        dx = x_grid[None] - cx[:, None, None]
        dy = y_grid[None] - cy[:, None, None]
        # √2 normalization puts a centered frame's corner at r ≈ 1.
        r = (torch.sqrt(dx ** 2 + dy ** 2) / math.sqrt(2.0)).clamp(0.0, 1.5)
        mult = (1.0 - strength[:, None, None] * r.pow(falloff[:, None, None])).clamp(min=0.0)
        return (img * mult[:, None, :, :]).clamp(0, 1)


class ChromaticAberrationStage(Stage):
    """Per-channel sub-pixel shift of R and B vs G."""

    def __init__(self, *,
                 shift_range: tuple[float, float] = (0.0, 2.0),
                 prob: float = 1.0):
        super().__init__()
        self._stash(shift_range=shift_range, prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        B, _, H, W = img.shape
        device = img.device
        max_px = self.shift_range[1]
        # rb_shifts[:, c, :] = (x_shift, y_shift) for channel c in {0=R, 1=B}.
        rb_px = torch.empty(B, 2, 2, device=device).uniform_(-max_px, max_px)

        pixel_to_grid = torch.tensor(
            [2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1)], device=device,
        )
        rb_shifts = rb_px * pixel_to_grid

        ny = torch.linspace(-1, 1, H, device=device)
        nx = torch.linspace(-1, 1, W, device=device)
        y_grid, x_grid = torch.meshgrid(ny, nx, indexing='ij')
        identity_grid = torch.stack([x_grid, y_grid], dim=-1)[None]

        r_grid = identity_grid + rb_shifts[:, 0, :].view(B, 1, 1, 2)
        b_grid = identity_grid + rb_shifts[:, 1, :].view(B, 1, 1, 2)
        r_shifted = F.grid_sample(img[:, 0:1], r_grid, mode='bilinear',
                                  padding_mode='reflection', align_corners=True)
        b_shifted = F.grid_sample(img[:, 2:3], b_grid, mode='bilinear',
                                  padding_mode='reflection', align_corners=True)
        return torch.cat([r_shifted, img[:, 1:2], b_shifted], dim=1)


class UnsharpMaskStage(Stage):
    """Per-sample USM: ``img + amount * (img - blur(img))``."""

    def __init__(self, *,
                 radius_range: tuple[float, float] = (0.5, 1.5),
                 amount_range: tuple[float, float] = (0.3, 1.0),
                 kernel_size:  int = 11,
                 prob: float = 1.0):
        super().__init__()
        self._stash(radius_range=radius_range,
                    amount_range=amount_range,
                    kernel_size=kernel_size,
                    prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        sigma  = torch.empty(B, device=device).uniform_(*self.radius_range)
        amount = torch.empty(B, device=device).uniform_(*self.amount_range)
        angle = torch.zeros(B, device=device)
        beta  = torch.full((B,), 2.0, device=device)
        kernels = _gaussian_family_kernels_batch(
            self.kernel_size, sigma, sigma, angle, beta, device,
        )
        blurred = _apply_per_sample_kernel(img, kernels)
        return torch.clamp(img + amount[:, None, None, None] * (img - blurred), 0, 1)


class GaussianBlurStage(Stage):
    """Per-sample Gaussian blur with optional anisotropic / generalized variants.

    Variants compose on top of the isotropic default:
      * ``aniso_prob`` fires rotated anisotropic (σx ≠ σy via ratio)
      * ``gen_beta_prob`` fires generalized (β ≠ 2; controls falloff shape)

    Both modifiers can fire together on the same sample. To select among
    blur kernel families (Gaussian vs sinc vs disc vs motion), wrap this
    and the others in :class:`OneOf`.
    """

    def __init__(self, *,
                 sigma_range:       tuple[float, float] = (0.2, 3.0),
                 kernel_size:       int = 21,
                 aniso_prob:        float = 0.3,
                 aniso_ratio_range: tuple[float, float] = (1.0, 2.5),
                 gen_beta_prob:     float = 0.15,
                 gen_beta_range:    tuple[float, float] = (0.5, 4.0),
                 prob: float = 1.0):
        super().__init__()
        self._stash(sigma_range=sigma_range, kernel_size=kernel_size,
                    aniso_prob=aniso_prob, aniso_ratio_range=aniso_ratio_range,
                    gen_beta_prob=gen_beta_prob, gen_beta_range=gen_beta_range,
                    prob=prob)

    def _draw_params(self, n: int, device: torch.device):
        sigma_x = torch.empty(n, device=device).uniform_(*self.sigma_range)
        sigma_y = sigma_x.clone()
        angle = torch.zeros(n, device=device)
        beta = torch.full((n,), 2.0, device=device)

        aniso_mask = torch.rand(n, device=device) < self.aniso_prob
        ratio = torch.empty(n, device=device).uniform_(*self.aniso_ratio_range)
        aniso_angle = torch.empty(n, device=device).uniform_(0.0, math.pi)
        sigma_y = torch.where(aniso_mask, sigma_x / ratio, sigma_y)
        angle = torch.where(aniso_mask, aniso_angle, angle)

        gen_mask = torch.rand(n, device=device) < self.gen_beta_prob
        gen_beta = torch.empty(n, device=device).uniform_(*self.gen_beta_range)
        beta = torch.where(gen_mask, gen_beta, beta)
        return sigma_x, sigma_y, angle, beta

    def sample_kernels(self, n: int, device: str | torch.device = 'cpu') -> Tensor:
        """Draw ``n`` kernels from this stage's distribution."""
        device = torch.device(device)
        sx, sy, angle, beta = self._draw_params(n, device)
        return _gaussian_family_kernels_batch(self.kernel_size, sx, sy, angle, beta, device)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        sx, sy, angle, beta = self._draw_params(B, device)
        kernels = _gaussian_family_kernels_batch(self.kernel_size, sx, sy, angle, beta, device)
        blurred = _apply_per_sample_kernel(img, kernels)
        # σ < 0.3 produces a delta-like kernel; skip blur on those samples.
        skip = sx < 0.3
        return torch.where(skip[:, None, None, None], img, blurred)


class SincBlurStage(Stage):
    """Per-sample Hann-windowed 2D sinc blur. Produces ringing artifacts.

    ``omega_range`` is the cutoff frequency in radians/pixel; higher ω →
    sharper response with more visible ringing.
    """

    def __init__(self, *,
                 omega_range: tuple[float, float] = (math.pi / 3, math.pi),
                 kernel_size: int = 21,
                 prob: float = 1.0):
        super().__init__()
        self._stash(omega_range=omega_range, kernel_size=kernel_size, prob=prob)

    def sample_kernels(self, n: int, device: str | torch.device = 'cpu') -> Tensor:
        device = torch.device(device)
        omega = torch.empty(n, device=device).uniform_(*self.omega_range)
        return _sinc_kernels_batch(self.kernel_size, omega, device)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        omega = torch.empty(B, device=device).uniform_(*self.omega_range)
        kernels = _sinc_kernels_batch(self.kernel_size, omega, device)
        return _apply_per_sample_kernel(img, kernels)


class DiscBlurStage(Stage):
    """Per-sample antialiased disc kernel. Defocus / bokeh blur."""

    def __init__(self, *,
                 radius_range: tuple[float, float] = (1.0, 4.0),
                 kernel_size:  int = 21,
                 prob: float = 1.0):
        super().__init__()
        self._stash(radius_range=radius_range, kernel_size=kernel_size, prob=prob)

    def sample_kernels(self, n: int, device: str | torch.device = 'cpu') -> Tensor:
        device = torch.device(device)
        radius = torch.empty(n, device=device).uniform_(*self.radius_range)
        return _disc_kernels_batch(self.kernel_size, radius, device)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        radius = torch.empty(B, device=device).uniform_(*self.radius_range)
        kernels = _disc_kernels_batch(self.kernel_size, radius, device)
        return _apply_per_sample_kernel(img, kernels)


class MotionBlurStage(Stage):
    """Per-sample linear motion blur. Camera or subject motion during exposure.

    ``length_range`` in pixels; ``angle_range`` in radians (angle and
    angle+π produce identical kernels by symmetry).
    """

    def __init__(self, *,
                 length_range: tuple[float, float] = (3.0, 12.0),
                 angle_range:  tuple[float, float] = (0.0, math.pi),
                 kernel_size:  int = 21,
                 prob: float = 1.0):
        super().__init__()
        self._stash(length_range=length_range, angle_range=angle_range,
                    kernel_size=kernel_size, prob=prob)

    def sample_kernels(self, n: int, device: str | torch.device = 'cpu') -> Tensor:
        device = torch.device(device)
        length = torch.empty(n, device=device).uniform_(*self.length_range)
        angle = torch.empty(n, device=device).uniform_(*self.angle_range)
        return _motion_kernels_batch(self.kernel_size, length, angle, device)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        length = torch.empty(B, device=device).uniform_(*self.length_range)
        angle = torch.empty(B, device=device).uniform_(*self.angle_range)
        kernels = _motion_kernels_batch(self.kernel_size, length, angle, device)
        return _apply_per_sample_kernel(img, kernels)


class ResizeStage(_BaseStage):
    """Resize stage. Exactly one of ``scale``, ``target_size``, ``random_scale_prob`` must be set.

    Modes:
      * ``scale=k``                            — divide H, W by k (LR resize at end of pipeline)
      * ``target_size=(h, w)``                 — explicit absolute target
      * ``random_scale_prob=(up, down, keep)`` — per-batch categorical draw, scale from ``random_scale_range``

    In ``scale`` mode, when this stage is run inside a
    :class:`DegradationPipeline`, the divisor applies to the *pipeline
    input* size, not this stage's direct input. Upstream stages may have
    drifted the spatial size; for the LR resize at the end you want the
    output to be exactly ``H_HR/k × W_HR/k`` regardless. Standalone use
    falls back to the direct-input size.

    No ``prob`` argument: resize changes spatial dims uniformly across
    the batch, so per-sample firing isn't well-defined. Use the
    ``keep`` slot of ``random_scale_prob`` for "sometimes don't resize."
    """

    def __init__(self, *,
                 scale: int | None = None,
                 target_size: tuple[int, int] | None = None,
                 random_scale_prob:  tuple[float, float, float] | None = None,
                 random_scale_range: tuple[float, float] = (0.15, 1.5),
                 mode: str = 'random'):
        super().__init__()
        modes_set = sum(x is not None for x in (scale, target_size, random_scale_prob))
        if modes_set != 1:
            raise ValueError(
                "ResizeStage requires exactly one of: scale, target_size, random_scale_prob"
            )
        self._stash(scale=scale, target_size=target_size,
                    random_scale_prob=random_scale_prob,
                    random_scale_range=random_scale_range,
                    mode=mode)

    def _pick_mode(self) -> str:
        if self.mode == 'random':
            return py_random.choice(['bilinear', 'bicubic', 'area'])
        return self.mode

    @torch.no_grad()
    def forward(self, img: Tensor) -> Tensor:
        H, W = img.shape[2], img.shape[3]
        if self.scale is not None:
            return _resize(img, H // self.scale, W // self.scale, self._pick_mode())
        if self.target_size is not None:
            return _resize(img, self.target_size[0], self.target_size[1], self._pick_mode())

        up_p, down_p, _ = self.random_scale_prob
        roll = py_random.random()
        if roll < up_p:
            s = py_random.uniform(1.0, self.random_scale_range[1])
        elif roll < up_p + down_p:
            s = py_random.uniform(self.random_scale_range[0], 1.0)
        else:
            return img

        def snap16(n: int) -> int:
            return max(((n + 15) // 16) * 16, 16)

        return _resize(img, snap16(int(round(H * s))), snap16(int(round(W * s))), self._pick_mode())


class NoiseStage(Stage):
    """Additive noise. σ is in 8-bit units (0–255); Poisson uses λ = (255/σ)²."""

    def __init__(self, *,
                 sigma_range:  tuple[float, float] = (0, 20),
                 gray_prob:    float = 0.4,
                 poisson_prob: float = 0.5,
                 prob: float = 1.0):
        super().__init__()
        self._stash(sigma_range=sigma_range, gray_prob=gray_prob,
                    poisson_prob=poisson_prob, prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device

        sigma_8bit = torch.empty(B, device=device).uniform_(*self.sigma_range)
        skip = sigma_8bit < 0.5
        gray_mask = torch.rand(B, device=device) < self.gray_prob

        if py_random.random() < self.poisson_prob:
            noisy = self._poisson(img, sigma_8bit, gray_mask)
        else:
            noisy = self._gaussian(img, sigma_8bit, gray_mask)
        noisy = noisy.clamp(0, 1)
        return torch.where(skip[:, None, None, None], img, noisy)

    def _gaussian(self, img: Tensor, sigma_8bit: Tensor, gray_mask: Tensor) -> Tensor:
        B, C, H, W = img.shape
        sigma = (sigma_8bit / 255.0)[:, None, None, None]
        color_noise = torch.randn_like(img) * sigma
        gray_noise = (torch.randn(B, 1, H, W, device=img.device, dtype=img.dtype) * sigma
                      ).expand(B, C, H, W)
        return img + torch.where(gray_mask[:, None, None, None], gray_noise, color_noise)

    def _poisson(self, img: Tensor, sigma_8bit: Tensor, gray_mask: Tensor) -> Tensor:
        B, C, H, W = img.shape
        sigma_clamped = torch.clamp(sigma_8bit, min=1e-3)
        # λ = (255/σ)² makes Poisson at mid-grey match Gaussian σ on uniform input.
        lam = ((255.0 / sigma_clamped) ** 2)[:, None, None, None]
        img_c = img.clamp(0, 1)
        color_noisy = torch.poisson(img_c * lam) / lam
        luma = 0.299 * img_c[:, 0:1] + 0.587 * img_c[:, 1:2] + 0.114 * img_c[:, 2:3]
        noisy_luma = torch.poisson(luma * lam) / lam
        gray_noisy = img + (noisy_luma - luma).expand(B, C, H, W)
        return torch.where(gray_mask[:, None, None, None], gray_noisy, color_noisy)


class JPEGStage(Stage):
    """Per-sample JPEG with random quality and chroma offset.

    Owns its own :class:`DiffJPEG`. Scales ``[0, 1]`` ↔ ``[0, 255]`` at
    the boundary so the public contract stays normalized.
    """

    def __init__(self, *,
                 quality_range:       tuple[int, int] = (30, 95),
                 chroma_offset_prob:  float = 0.4,
                 chroma_offset_range: tuple[int, int] = (0, 20),
                 prob: float = 1.0):
        super().__init__()
        self._stash(quality_range=quality_range,
                    chroma_offset_prob=chroma_offset_prob,
                    chroma_offset_range=chroma_offset_range,
                    prob=prob)
        self.jpeg = DiffJPEG()

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        q_lo, q_hi = self.quality_range
        quality = torch.empty(B, device=device).uniform_(float(q_lo), float(q_hi))
        co_lo, co_hi = self.chroma_offset_range
        chroma_off = _sample_chroma_offset(B, self.chroma_offset_prob, co_lo, co_hi, device)
        x255 = (img * 255.0).clamp(0, 255)
        out = self.jpeg(x255, quality, chroma_off)
        return (out / 255.0).clamp(0, 1)


class ToneWashStage(Stage):
    """Info-preserving tone wash: lift blacks, drop whites, shift gamma.

    ``y = lift + (1 - lift - drop) · x^gamma``. Output stays in
    ``[lift, 1 - drop] ⊂ [0, 1]`` by construction; no clipping needed.
    """

    def __init__(self, *, severity: float = 0.5, prob: float = 1.0):
        super().__init__()
        self._stash(severity=severity, prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        s = self.severity
        lift  = torch.empty(B, device=device).uniform_(0.0, s * 0.10)
        drop  = torch.empty(B, device=device).uniform_(0.0, s * 0.10)
        gamma = torch.empty(B, device=device).uniform_(1.0 - s * 0.15, 1.0 + s * 0.25)
        lift_b  = lift[:, None, None, None]
        drop_b  = drop[:, None, None, None]
        gamma_b = gamma[:, None, None, None]
        return lift_b + (1.0 - lift_b - drop_b) * img.clamp(0, 1).pow(gamma_b)


class ToneClipStage(Stage):
    """Per-end highlight/shadow clipping. Each end fires independently."""

    def __init__(self, *,
                 severity:       float = 0.5,
                 highlight_prob: float = 0.3,
                 shadow_prob:    float = 0.3,
                 prob: float = 1.0):
        super().__init__()
        self._stash(severity=severity,
                    highlight_prob=highlight_prob,
                    shadow_prob=shadow_prob,
                    prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        s = self.severity

        hi_fire = torch.rand(B, device=device) < self.highlight_prob
        hi_gain = torch.empty(B, device=device).uniform_(1.0, 1.0 + s * 0.30)
        hi_clipped = (hi_gain[:, None, None, None] * img).clamp(0, 1)
        img = torch.where(hi_fire[:, None, None, None], hi_clipped, img)

        lo_fire = torch.rand(B, device=device) < self.shadow_prob
        # Shadow offset specified in 8-bit units for user convention.
        lo_off_8bit = torch.empty(B, device=device).uniform_(0.0, s * 30.0)
        lo_off = (lo_off_8bit / 255.0)[:, None, None, None]
        lo_clipped = (img - lo_off).clamp(0, 1)
        return torch.where(lo_fire[:, None, None, None], lo_clipped, img)


class QuantizeStage(Stage):
    """Bit-depth quantization.

    ``bit_depth_range=(8, 8)`` is the 8-bit baseline you typically want
    at the end of every pipeline. Lower ranges (e.g. (6, 7)) simulate
    archival banding artifacts.
    """

    def __init__(self, *,
                 bit_depth_range: tuple[int, int] = (8, 8),
                 prob: float = 1.0):
        super().__init__()
        self._stash(bit_depth_range=bit_depth_range, prob=prob)

    def _transform(self, img: Tensor) -> Tensor:
        bits_lo, bits_hi = self.bit_depth_range
        if bits_lo == bits_hi:
            levels = float(2 ** bits_lo - 1)
            return torch.round(img.clamp(0, 1) * levels) / levels

        B = img.shape[0]
        bits = torch.randint(bits_lo, bits_hi + 1, (B,), device=img.device).float()
        levels = (2.0 ** bits - 1.0)[:, None, None, None]
        return torch.round(img.clamp(0, 1) * levels) / levels


# ── Compositional primitives ─────────────────────────────────────────


class Coupled(_BaseStage):
    """Share one per-sample fire mask across multiple inner stages.

    Inner stages must be :class:`Stage` subclasses (not :class:`ResizeStage`).
    Their own ``prob`` is ignored — Coupled's ``prob`` is the gate;
    every member runs unconditionally on fired samples.
    """

    def __init__(self, *, prob: float, stages: Sequence[Stage]):
        super().__init__()
        for s in stages:
            if not isinstance(s, Stage):
                raise TypeError(
                    f"Coupled stages must be Stage subclasses; got {type(s).__name__}"
                )
        self._init_kwargs['prob'] = float(prob)
        self.prob = float(prob)
        self.inner = nn.ModuleList(stages)

    @torch.no_grad()
    def forward(self, img: Tensor) -> Tensor:
        if self.prob <= 0.0:
            return img
        modified = img
        for s in self.inner:
            modified = s._transform(modified)
        if self.prob >= 1.0:
            return modified
        B = img.shape[0]
        fire = torch.rand(B, device=img.device) < self.prob
        return torch.where(fire[:, None, None, None], modified, img)

    def config(self) -> dict:
        return _jsonify({'type': 'Coupled', 'prob': self.prob,
                         'stages': [s.config() for s in self.inner]})


class OneOf(Stage):
    """Per-sample categorical pick of one inner stage.

    Each sample picks ``stages[i]`` with probability ``weights[i]``. The
    residual ``1 - sum(weights)`` is the per-sample pass-through
    probability. Weights must sum to ≤ 1.

    Inner stages' own ``prob`` is ignored — picked stages run
    unconditionally on the samples that selected them. Usable inside
    :class:`Coupled` like any other Stage.

    Typical use: multiplexing blur kernel families::

        OneOf(weights=[0.7, 0.1, 0.1, 0.1], stages=[
            GaussianBlurStage(sigma_range=(0.2, 3.0)),
            SincBlurStage(),
            DiscBlurStage(radius_range=(1, 4)),
            MotionBlurStage(length_range=(3, 12)),
        ])
    """

    def __init__(self, *, weights: Sequence[float], stages: Sequence[Stage]):
        super().__init__()
        weights = [float(w) for w in weights]
        if len(weights) != len(stages):
            raise ValueError("weights and stages must have same length")
        total = sum(weights)
        if total > 1.0 + 1e-6:
            raise ValueError(f"weights must sum to ≤ 1.0; got {total}")
        for s in stages:
            if not isinstance(s, Stage):
                raise TypeError(
                    f"OneOf stages must be Stage subclasses; got {type(s).__name__}"
                )
        self._init_kwargs['weights'] = weights
        self.weights = weights
        self.prob = 1.0
        self.inner = nn.ModuleList(stages)

    def _transform(self, img: Tensor) -> Tensor:
        B = img.shape[0]
        device = img.device
        # Per-sample categorical: picked[b] ∈ [0, len(stages)]; len(stages) = pass-through.
        roll = torch.rand(B, device=device)
        cumulative = torch.tensor(
            [sum(self.weights[:i + 1]) for i in range(len(self.weights))],
            device=device,
        )
        picked = (roll[:, None] >= cumulative[None, :]).sum(dim=1)

        out = img
        for i, stage in enumerate(self.inner):
            applied = stage._transform(img)
            mask = (picked == i)
            out = torch.where(mask[:, None, None, None], applied, out)
        return out

    def config(self) -> dict:
        return _jsonify({
            'type': 'OneOf',
            'weights': self.weights,
            'stages': [s.config() for s in self.inner],
        })


# ── Pipeline ─────────────────────────────────────────────────────────


# Registry of stage classes constructible by from_config; keep in sync with the module's public stages.
_STAGE_REGISTRY: dict[str, type] = {}


def _register_stages():
    for cls in (VignetteStage, ChromaticAberrationStage, UnsharpMaskStage,
                GaussianBlurStage, SincBlurStage, DiscBlurStage, MotionBlurStage,
                ResizeStage, NoiseStage, JPEGStage,
                ToneWashStage, ToneClipStage, QuantizeStage,
                Coupled, OneOf):
        _STAGE_REGISTRY[cls.__name__] = cls


_register_stages()


def _build_stage(cfg: dict) -> nn.Module:
    cfg = dict(cfg)
    cls = _STAGE_REGISTRY[cfg.pop('type')]
    if cls in (Coupled, OneOf):
        cfg['stages'] = [_build_stage(s) for s in cfg['stages']]
    return cls(**cfg)


class DegradationPipeline(nn.Module):
    """Sequence of stages, run in order.

    Optionally, ``clean_bypass_prob`` flips a per-batch coin and, when it
    fires, skips all stages — returning ``hr`` bicubic-resized to
    ``H // clean_bypass_scale, W // clean_bypass_scale`` and quantized
    to 8 bits. Useful for mixing some clean LR pairs into training.
    """

    def __init__(self,
                 stages: Sequence[nn.Module],
                 *,
                 clean_bypass_prob: float = 0.0,
                 clean_bypass_scale: int | None = None):
        super().__init__()
        if clean_bypass_prob > 0 and clean_bypass_scale is None:
            raise ValueError(
                "clean_bypass_scale must be set when clean_bypass_prob > 0"
            )
        self.stages = nn.ModuleList(stages)
        self.clean_bypass_prob = float(clean_bypass_prob)
        self.clean_bypass_scale = clean_bypass_scale

    @torch.no_grad()
    def forward(self, hr: Tensor) -> Tensor:
        if self.clean_bypass_prob > 0 and py_random.random() < self.clean_bypass_prob:
            H, W = hr.shape[2], hr.shape[3]
            s = self.clean_bypass_scale
            clean = _resize(hr, H // s, W // s, 'bicubic').clamp(0, 1)
            return torch.round(clean * 255.0) / 255.0
        H, W = hr.shape[2], hr.shape[3]
        x = hr
        for stage in self.stages:
            # ResizeStage(scale=k) is pipeline-input-relative; upstream
            # resamples may have drifted the spatial size and we want
            # the LR resize to be exactly (H_HR/k, W_HR/k) regardless.
            if isinstance(stage, ResizeStage) and stage.scale is not None:
                x = _resize(x, H // stage.scale, W // stage.scale, stage._pick_mode())
            else:
                x = stage(x)
        return x

    @classmethod
    def from_profile(cls, name: str, *, scale: int = 4) -> 'DegradationPipeline':
        """Build a pipeline from a named severity profile.

        ``name`` is one of ``DEGRADATION_PROFILES``
        ('low', 'medium', 'high', 'higher', 'very_high'). Thin wrapper
        around :meth:`from_severity`.
        """
        if name not in _PROFILE_SEVERITIES:
            raise ValueError(
                f"unknown degradation profile {name!r}; "
                f"expected one of {sorted(_PROFILE_SEVERITIES)}"
            )
        return cls.from_severity(_PROFILE_SEVERITIES[name], scale=scale)

    @classmethod
    def from_severity(
        cls,
        severity: 'Severity | None' = None,
        *,
        scale: int = 4,
        **axes: float,
    ) -> 'DegradationPipeline':
        """Build a pipeline from an explicit 5-axis severity vector.

        Pass either a :class:`Severity` instance positionally::

            DegradationPipeline.from_severity(Severity(0.4, 0.5, 0.5, 0.6, 0.2))

        or the axes as kwargs::

            DegradationPipeline.from_severity(
                capture=0.4, blur=0.5, resample=0.5, compression=0.6, generation=0.2,
            )

        The kwargs form is what you want for "start from a named profile,
        bump one axis"::

            axes = dict(DEGRADATION_PROFILES['high'])   # severity-axis dict
            axes['blur'] = 0.7
            pipe = DegradationPipeline.from_severity(scale=4, **axes)
        """
        if severity is not None:
            if axes:
                raise TypeError(
                    "from_severity takes either a Severity instance OR axis kwargs, not both"
                )
        else:
            try:
                severity = Severity(**axes)
            except TypeError as e:
                raise TypeError(
                    f"from_severity needs a Severity or all 5 axes as kwargs "
                    f"(capture, blur, resample, compression, generation); got {sorted(axes)}"
                ) from e

        stages = _build_profile_stages(severity, scale)
        clean_p = max(0.0, 0.20 - 0.20 * max(
            severity.capture, severity.blur, severity.resample,
            severity.compression, severity.generation,
        ))
        return cls(stages, clean_bypass_prob=clean_p,
                   clean_bypass_scale=scale if clean_p > 0 else None)

    @classmethod
    def from_config(cls, cfg: dict | list) -> 'DegradationPipeline':
        """Rebuild a pipeline from :meth:`config`.

        Accepts the full dict (stages + clean-bypass) or just the
        bare stage list.
        """
        if isinstance(cfg, list):
            return cls([_build_stage(s) for s in cfg])
        return cls(
            [_build_stage(s) for s in cfg['stages']],
            clean_bypass_prob=cfg.get('clean_bypass_prob', 0.0),
            clean_bypass_scale=cfg.get('clean_bypass_scale'),
        )

    def config(self) -> dict:
        """Round-trips with :meth:`from_config`. JSON-safe."""
        return _jsonify({
            'stages': [self._stage_config(s) for s in self.stages],
            'clean_bypass_prob': self.clean_bypass_prob,
            'clean_bypass_scale': self.clean_bypass_scale,
        })

    @staticmethod
    def _stage_config(stage: nn.Module) -> dict:
        if isinstance(stage, (_BaseStage, Coupled)):
            return stage.config()
        raise TypeError(f"stage {type(stage).__name__} is not archivable")

    def summary(self) -> str:
        lines = [f'DegradationPipeline ({len(self.stages)} stages, per-sample params)']
        if self.clean_bypass_prob > 0:
            lines.append(f'  clean bypass: {self.clean_bypass_prob:.0%} '
                         f'(/scale={self.clean_bypass_scale})')
        for i, stage in enumerate(self.stages):
            lines.append(f'  [{i}] {_summary_line(stage)}')
        return '\n'.join(lines)


def _summary_line(stage: nn.Module) -> str:
    name = type(stage).__name__
    if isinstance(stage, Coupled):
        inner = ', '.join(type(s).__name__ for s in stage.inner)
        return f'Coupled(prob={stage.prob:.0%}) [{inner}]'
    if isinstance(stage, OneOf):
        parts = [f'{type(s).__name__} @ {w:.0%}'
                 for s, w in zip(stage.inner, stage.weights)]
        residual = 1.0 - sum(stage.weights)
        if residual > 0:
            parts.append(f'pass-through @ {residual:.0%}')
        return f'OneOf [{", ".join(parts)}]'
    if isinstance(stage, ResizeStage):
        if stage.scale is not None:           return f'ResizeStage(scale={stage.scale})'
        if stage.target_size is not None:     return f'ResizeStage(target_size={stage.target_size})'
        return f'ResizeStage(random {stage.random_scale_prob}, range {stage.random_scale_range})'
    if isinstance(stage, _BaseStage):
        prob = getattr(stage, 'prob', 1.0)
        return f'{name}(prob={prob:.0%})'
    return name


# ── Severity profiles ────────────────────────────────────────────────


@dataclass(frozen=True)
class Severity:
    """5-axis severity vector for :meth:`DegradationPipeline.from_severity`.

    Each axis s ∈ [0, 1] scales BOTH fire probability AND magnitude of its
    artifacts. At s=0 the axis contributes nothing; at s=1 it's at canonical
    maximum (named profiles cap below 1.0 so stress-test runs can push past).
    Values above 1.0 are allowed for stress-testing.

    Axes:
        capture     — vignette + CA + sensor noise + USM
        blur        — Gaussian blur + disc (defocus) + motion blur
        resample    — resize aggressiveness + sinc ringing + final sinc
        compression — JPEG quality + chroma offset + 2nd-JPEG fire
        generation  — 3rd-JPEG + bit-depth + tone-curve drift

    Axes are a pragmatic dial, not a clean factorization. USM lives under
    ``capture`` because lens-and-sharpening felt coherent; sinc weight
    scales with ``resample`` because sinc is mostly resize-ringing in
    Real-ESRGAN's framing. If you want surgical control, drop a tier and
    pass an explicit stage list to ``DegradationPipeline(...)`` instead.
    """
    capture:     float
    blur:        float
    resample:    float
    compression: float
    generation:  float


_PROFILE_SEVERITIES: dict[str, Severity] = {
    'low':       Severity(0.15, 0.15, 0.20, 0.20, 0.05),
    'medium':    Severity(0.30, 0.30, 0.35, 0.40, 0.10),
    'high':      Severity(0.45, 0.40, 0.50, 0.55, 0.20),
    'higher':    Severity(0.60, 0.50, 0.65, 0.70, 0.30),
    'very_high': Severity(0.75, 0.60, 0.80, 0.85, 0.45),
}


def _build_profile_stages(s: Severity, scale: int) -> list[nn.Module]:
    """Expand a severity vector into the canonical stage list."""
    cap, blr, rs, comp, gen = s.capture, s.blur, s.resample, s.compression, s.generation

    def r(x: float) -> float:
        return round(x, 3)
    def rng(lo: float, hi: float) -> tuple[float, float]:
        return (r(lo), r(hi))

    blur_ks = 9 + 2 * int(round(6 * max(blr, rs)))
    stages: list[nn.Module] = []

    lens_p = 0.60 * cap
    if lens_p > 0:
        stages.append(Coupled(
            prob=r(lens_p),
            stages=[
                VignetteStage(
                    strength_range=rng(0.10 * cap, 0.55 * cap),
                    falloff_range=rng(1.5, 1.5 + 2.5 * cap),
                    center_offset=r(0.30 * cap),
                ),
                ChromaticAberrationStage(shift_range=rng(0.0, 4.0 * cap)),
            ],
        ))

    usm_p = 0.70 * cap
    if usm_p > 0:
        stages.append(UnsharpMaskStage(
            radius_range=rng(0.5, 0.5 + 2.7 * cap),
            amount_range=rng(0.2 + 0.4 * cap, 0.5 + 1.3 * cap),
            kernel_size=11,
            prob=r(usm_p),
        ))

    # Blur family weights: same shape for both resamples; Gaussian gets the
    # leftover so weights always sum to 1.
    sinc_w   = r(0.30 * rs)
    disc_w   = r(0.25 * blr)
    motion_w = r(0.25 * blr)
    gauss_w  = r(max(0.0, 1.0 - sinc_w - disc_w - motion_w))

    def _blur_oneof(sigma_hi: float) -> OneOf:
        return OneOf(
            weights=[gauss_w, sinc_w, disc_w, motion_w],
            stages=[
                GaussianBlurStage(
                    sigma_range=rng(0.0, sigma_hi),
                    kernel_size=blur_ks,
                    aniso_prob=r(0.5 * blr),
                    aniso_ratio_range=rng(1.0, 1.0 + 3.0 * blr),
                ),
                SincBlurStage(kernel_size=blur_ks),
                DiscBlurStage(
                    radius_range=rng(1.0, 1.0 + 8.0 * blr),
                    kernel_size=blur_ks,
                ),
                MotionBlurStage(
                    length_range=rng(3.0, 3.0 + 25.0 * blr),
                    kernel_size=blur_ks,
                ),
            ],
        )

    # Resample 1: blur → resize → noise → JPEG.
    stages.extend([
        _blur_oneof(5.0 * blr),
        ResizeStage(
            random_scale_prob=(r(0.20 * rs), r(0.80 * rs), r(1.0 - rs)),
            random_scale_range=rng(max(0.10, 1.0 - 1.0 * rs), 1.0 + 1.0 * rs),
        ),
        NoiseStage(sigma_range=rng(0.0, 40.0 * cap), gray_prob=r(0.5 * cap)),
        JPEGStage(
            quality_range=(int(round(95 - 75 * comp)), 95),
            chroma_offset_prob=r(0.65 * comp),
            chroma_offset_range=(0, int(round(25 * comp))),
        ),
    ])

    # Resample 2: same shape, milder ranges; JPEG fires per-batch at `comp`.
    stages.extend([
        _blur_oneof(2.5 * blr),
        ResizeStage(
            random_scale_prob=(r(0.40 * rs), r(0.60 * rs), r(1.0 - rs)),
            random_scale_range=rng(max(0.20, 1.0 - 0.85 * rs), 1.0 + 0.65 * rs),
        ),
        NoiseStage(sigma_range=rng(0.0, 33.0 * cap), gray_prob=r(0.5 * cap)),
        JPEGStage(
            quality_range=(int(round(95 - 75 * comp)), 95),
            chroma_offset_prob=r(0.65 * comp),
            chroma_offset_range=(0, int(round(25 * comp))),
            prob=r(comp),
        ),
    ])

    stages.append(ResizeStage(scale=scale))

    if rs > 0:
        stages.append(SincBlurStage(kernel_size=blur_ks, prob=r(rs)))

    archival_p = 0.90 * gen
    if archival_p > 0:
        stages.append(Coupled(
            prob=r(archival_p),
            stages=[
                ToneWashStage(severity=r(gen)),
                JPEGStage(
                    quality_range=(max(10, int(round(45 - 50 * gen))),
                                   max(25, int(round(55 - 25 * gen)))),
                    chroma_offset_prob=r(0.65 * comp),
                    chroma_offset_range=(0, int(round(25 * comp))),
                ),
                QuantizeStage(bit_depth_range=(6, 7)),
            ],
        ))

    if gen > 0 and 0.5 * gen > 0:
        stages.append(ToneClipStage(
            severity=r(gen),
            highlight_prob=r(0.5 * gen),
            shadow_prob=r(0.5 * gen),
        ))

    stages.append(QuantizeStage(bit_depth_range=(8, 8)))
    return stages


# Public, JSON-serializable view of the named profiles. Each value is the
# severity-axis dict; expand to full pipeline config via
# DegradationPipeline.from_profile(name, scale).config().
DEGRADATION_PROFILES: dict[str, dict] = {
    name: asdict(sev) for name, sev in _PROFILE_SEVERITIES.items()
}
