"""Pixel metrics for atlas cells.

Every function takes ``[H, W, C]`` float tensors in [0, 1] and returns plain
floats, so the manifest stays JSON-serialisable and the renderer never has to
know about metrics.

The decomposition is deliberately crude. An average pool at ``LAYOUT_KERNEL``
splits a signed difference into a low-frequency field (what moved) and the
remainder (what changed in place). That is enough to separate "the composition
shifted" from "the texture changed", which is the distinction the atlas reads.
An affine tone fit runs first: without it a global contrast change reads as
structure, because it is not a constant offset.
"""

import torch
import torch.nn.functional as F

LAYOUT_KERNEL = 16

# One 8-bit step. Anything smaller is not visible in the saved PNG.
VISIBLE_STEP = 1.0 / 255.0


def low_frequency(signed, kernel=LAYOUT_KERNEL):
    """Signed difference averaged over ``kernel`` pixels, back at full size."""
    if min(signed.shape[0], signed.shape[1]) < kernel:
        return signed
    channels_first = signed.permute(2, 0, 1).unsqueeze(0)
    low = F.avg_pool2d(channels_first, kernel, kernel)
    low = F.interpolate(low, size=signed.shape[:2], mode="nearest")
    return low.squeeze(0).permute(1, 2, 0)


def _tone_fit(probe, baseline):
    """Least-squares ``probe ~= gain * baseline + offset`` per channel.

    Returns the gain and offset vectors plus the residual. A global exposure or
    contrast change lands in ``gain``/``offset``; a local edit survives in the
    residual. This is what separates "the block tints the frame" from "the block
    moves something", which mean-subtraction alone cannot do: a gain change is
    not a constant offset.
    """
    channels = baseline.shape[-1]
    flat_b = baseline.reshape(-1, channels)
    flat_p = probe.reshape(-1, channels)
    b_mean = flat_b.mean(dim=0, keepdim=True)
    p_mean = flat_p.mean(dim=0, keepdim=True)
    var = ((flat_b - b_mean) ** 2).mean(dim=0, keepdim=True)
    cov = ((flat_b - b_mean) * (flat_p - p_mean)).mean(dim=0, keepdim=True)
    safe = var > 1e-6
    gain = torch.where(safe, cov / var.clamp_min(1e-6), torch.ones_like(var))
    offset = p_mean - gain * b_mean
    residual = probe - (baseline * gain + offset)
    return gain.flatten(), offset.flatten(), residual


def image_metrics(probe, baseline):
    """Compare one atlas cell against the unprobed baseline.

    ``mean_abs`` includes the global tone change. ``tone_residual_*`` removes a
    per-channel affine fit first and is the structure signal to rank blocks by.
    ``centered_*`` removes only the per-channel mean, so a contrast change still
    shows up there; it is kept for continuity, not for interpretation.
    """
    probe = probe.float()
    baseline = baseline.float()
    signed = probe - baseline
    dc = signed.mean(dim=(0, 1), keepdim=True)
    centered = signed - dc

    low = low_frequency(signed)
    high = signed - low
    centered_low = low_frequency(centered)
    centered_high = centered - centered_low

    gain, offset, residual = _tone_fit(probe, baseline)
    residual_low = low_frequency(residual)
    residual_high = residual - residual_low

    changed = (signed.abs().amax(dim=2) > VISIBLE_STEP).float().mean()
    mean_abs = float(signed.abs().mean())
    residual_abs = float(residual.abs().mean())
    return {
        "mean_abs": mean_abs,
        "max_abs": float(signed.abs().max()),
        "changed_fraction": float(changed),
        "layout_delta": float(low.abs().mean()),
        "texture_delta": float(high.abs().mean()),
        "rgb_shift": [float(dc[0, 0, channel]) for channel in range(signed.shape[2])],
        "dc_share": float(dc.abs().mean() / max(mean_abs, 1e-9)),
        "centered_abs": float(centered.abs().mean()),
        "centered_layout_delta": float(centered_low.abs().mean()),
        "centered_texture_delta": float(centered_high.abs().mean()),
        "tone_gain": [float(value) for value in gain],
        "tone_offset": [float(value) for value in offset],
        "tone_residual_abs": residual_abs,
        "tone_residual_layout": float(residual_low.abs().mean()),
        "tone_residual_texture": float(residual_high.abs().mean()),
        "tone_explained": float(
            1.0 - residual.pow(2).mean() / signed.pow(2).mean().clamp_min(1e-12)
        ),
    }
