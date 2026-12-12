"""Block-boundary patches for MOSS-Image.

ComfyUI's ``patches_replace`` seam hands a patch the block's input together
with a callback for the original block::

    out = patch({"img": x, "pe": rope, "vec": modulation, ...},
                {"original_block": block_wrap})

MOSS-Image is uniform: every block takes the joint ``[image; text]`` sequence
and returns a sequence of the same shape, so the intervention is a residual
scale that holds for all 42 blocks:

    x' = x + alpha * (block(x) - x)

``alpha = 1`` returns the original tensor object untouched (bit-exact, no
arithmetic), ``alpha = 0`` removes the block's contribution, and values above
one amplify it. Scaling the residual rather than replacing the output is what
keeps the arithmetic honest — the residual stream stays intact and only the
block's write to it changes.

**Native MOSS blocks mutate the input in place** (``x.addcmul_`` inside
``gated_residual``), so ``block(x)`` returns the same tensor object it was
handed. The patch therefore copies the pre-block state *before* calling the
block; without that copy ``source`` and ``target`` are identical and every
alpha is a no-op. That failure is silent, which is why the README's firing gate
exists.

Captures are pass-through patches. They record norms and gates per call and
return the original output unchanged, so installing them cannot move a pixel.

This module depends on tensor inputs but imports no framework: the tests drive
it with tensors alone, and it never imports comfy.
"""

import contextlib
import math


def _pause_malloc():
    """Allocate outside the model's prefetch allocator when comfy is present.

    Native MOSS-Image blocks run inside ``comfy.model_prefetch``'s malloc
    graph and update the residual stream **in place** (``x.addcmul_``). The
    probe has to snapshot the input before the block runs, and that snapshot is
    an ordinary allocation — the malloc graph does not own it. ``pause`` hands
    it back to the normal allocator.
    """
    try:
        from comfy.model_prefetch import pause_malloc_graph
    except Exception:
        return contextlib.nullcontext()
    return pause_malloc_graph()


def _sigma_from_options(options):
    """Current denoise sigma from ``transformer_options``, or None."""
    if not options:
        return None
    sigmas = options.get("sigmas")
    if sigmas is None:
        return None
    try:
        flat = sigmas.reshape(-1)
        if flat.numel() == 0:
            return None
        return float(flat[0])
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None


def call_original(args, extra, previous=None):
    """Invoke the next patch in the chain, or the block itself if last."""
    if previous is not None:
        return previous(args, extra)
    return extra["original_block"](args)


def dit_patches(patcher):
    """The ``dit`` replacement table on a ModelPatcher, or an empty dict."""
    return (
        patcher.model_options.get("transformer_options", {})
        .get("patches_replace", {})
        .get("dit", {})
    )


def previous_patch(patcher, index):
    """The patch that already owns this block, if any."""
    return dit_patches(patcher).get(("single_block", index))


def register_block_patch(patcher, index, make_patch):
    """Wrap whatever patch already owns this block, preserving graph order."""
    patcher.set_model_patch_replace(
        make_patch(previous_patch(patcher, index)), "dit", "single_block", index
    )


class BlockScalePatch:
    """Scale one block's residual contribution by ``alpha``."""

    def __init__(self, index, alpha, previous=None, sigma_min=0.0, sigma_max=math.inf):
        if not math.isfinite(alpha):
            raise ValueError(f"block {index}: alpha must be finite")
        if sigma_min > sigma_max:
            raise ValueError(
                f"block {index}: sigma_min {sigma_min:g} is above sigma_max {sigma_max:g}"
            )
        self.index = index
        self.alpha = float(alpha)
        self.previous = previous
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

    def active_alpha(self, args):
        """Alpha for this call, or None when the sigma window excludes it."""
        if self.sigma_min <= 0.0 and self.sigma_max == math.inf:
            return self.alpha
        sigma = _sigma_from_options(args.get("transformer_options"))
        if sigma is None:
            # No sigma in scope (direct model call, tests): apply rather than
            # silently do nothing.
            return self.alpha
        if self.sigma_min <= sigma <= self.sigma_max:
            return self.alpha
        return None

    def __call__(self, args, extra):
        alpha = self.active_alpha(args)
        source = args.get("img")
        if alpha is None or alpha == 1.0 or source is None:
            return call_original(args, extra, self.previous)

        # Native MOSS blocks mutate the input in place, so the pre-block state
        # must be copied before the call. Without this the patch is a no-op:
        # source and target are the same tensor and every alpha returns target.
        with _pause_malloc():
            before = source.clone()

        out = call_original(args, extra, self.previous)
        target = out.get("img") if isinstance(out, dict) else None
        if target is None or target.shape != before.shape:
            # A different model was patched through us. Never guess shapes.
            return out

        with _pause_malloc():
            scaled = residual_scale(before, target, alpha)

        result = dict(out)
        result["img"] = scaled
        return result


class CaptureRecorder:
    """Rows of per-call block statistics, optionally streamed to a sink."""

    def __init__(self, sink=None):
        self.rows = []
        self.sink = sink
        self._call = 0

    def record(self, index, source, target, vec=None, options=None, image_tokens=0):
        self._call += 1
        source_f = source.float()
        target_f = target.float()
        delta_f = target_f - source_f
        in_norm = float(source_f.norm())
        delta_norm = float(delta_f.norm())

        row = {
            "call": self._call,
            "block": int(index),
            "sigma": _sigma_from_options(options),
            "seq_len": int(source.shape[1]),
            "in_norm": in_norm,
            "out_norm": float(target_f.norm()),
            "delta_norm": delta_norm,
            "delta_ratio": delta_norm / (in_norm + 1e-12),
        }

        if vec is not None and vec.ndim == 3 and vec.shape[1] >= 6:
            # _Block.forward unbinds shift_a, scale_a, gate_a, shift_f,
            # scale_f, gate_f in that order.
            row["gate_attn"] = float(vec[0, 2].float().mean())
            row["gate_ffn"] = float(vec[0, 5].float().mean())

        if 0 < image_tokens < source.shape[1]:
            row["image_in_norm"] = float(source_f[:, :image_tokens].norm())
            row["text_in_norm"] = float(source_f[:, image_tokens:].norm())
            row["image_delta_norm"] = float(delta_f[:, :image_tokens].norm())
            row["text_delta_norm"] = float(delta_f[:, image_tokens:].norm())

        self.rows.append(row)
        if self.sink is not None:
            self.sink(row)
        return row

    def summary(self):
        return summarize_rows(self.rows)


def _mean(rows, key):
    values = [row[key] for row in rows if key in row]
    return sum(values) / len(values) if values else None


def summarize_rows(rows):
    """Per-block means over every recorded call."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["block"], []).append(row)

    summary = []
    for index in sorted(grouped):
        calls = grouped[index]
        entry = {
            "block": index,
            "calls": len(calls),
            "mean_delta_norm": _mean(calls, "delta_norm"),
            "mean_delta_ratio": _mean(calls, "delta_ratio"),
            "mean_gate_attn": _mean(calls, "gate_attn"),
            "mean_gate_ffn": _mean(calls, "gate_ffn"),
        }
        sigmas = [row["sigma"] for row in calls if row["sigma"] is not None]
        if sigmas:
            entry["sigma_first"] = sigmas[0]
            entry["sigma_last"] = sigmas[-1]
        summary.append(entry)
    return summary


class CapturePatch:
    """Pass-through patch that records one block's input/output statistics."""

    def __init__(self, index, recorder, previous=None, image_tokens=0):
        self.index = index
        self.recorder = recorder
        self.previous = previous
        self.image_tokens = int(image_tokens)

    def __call__(self, args, extra):
        source = args.get("img")
        if source is None:
            return call_original(args, extra, self.previous)

        # Same in-place problem as BlockScalePatch: copy before the block runs.
        with _pause_malloc():
            before = source.clone()

        out = call_original(args, extra, self.previous)
        target = out.get("img") if isinstance(out, dict) else None
        if target is not None and before.shape == target.shape:
            self.recorder.record(
                self.index,
                before,
                target,
                vec=args.get("vec"),
                options=args.get("transformer_options"),
                image_tokens=self.image_tokens,
            )
        return out


def residual_scale(source, target, alpha):
    """The residual-scale arithmetic, exposed for tests and other callers."""
    if alpha == 1.0:
        return target
    if alpha == 0.0:
        return source
    return (source.float() + alpha * (target.float() - source.float())).to(target.dtype)
