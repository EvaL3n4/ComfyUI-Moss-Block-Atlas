"""Pixel metrics for atlas cells.

Every function takes ``[H, W, C]`` float tensors in [0, 1] and returns plain
floats, so the manifest stays JSON-serialisable and the renderer never has to
know about metrics.

The decomposition is deliberately crude. An average pool at ``LAYOUT_KERNEL``
splits a signed difference into a low-frequency field (what moved) and the
remainder (what changed in place). That is enough to separate "the composition
shifted" from "the texture changed", which is the distinction the atlas reads.
"""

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


def image_metrics(probe, baseline):
    """Compare one atlas cell against the unprobed baseline.

    Two decompositions are reported. ``layout_delta`` and ``texture_delta``
    split the raw difference, so a uniform brightness shift lands entirely in
    ``layout_delta`` and inflates it. ``centered_*`` removes the per-channel
    mean first: that is the structure signal, and the one to rank blocks by.
    ``dc_share`` is how much of the raw difference the uniform shift explains.
    """
    signed = probe.float() - baseline.float()
    dc = signed.mean(dim=(0, 1), keepdim=True)
    centered = signed - dc

    low = low_frequency(signed)
    high = signed - low
    centered_low = low_frequency(centered)
    centered_high = centered - centered_low

    changed = (signed.abs().amax(dim=2) > VISIBLE_STEP).float().mean()
    mean_abs = float(signed.abs().mean())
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
    }
