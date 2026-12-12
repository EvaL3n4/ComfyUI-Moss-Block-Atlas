"""ComfyUI node surface for MOSS-Image block probing.

Three nodes:

``MOSS Block Probe``
    Residual-scale any subset of the 42 DiT blocks by a profile string. The
    profile grammar is the one comfyUI-Realtime-Lora's MOSS loader accepts, so
    a profile copied from that node pastes in unchanged.

``MOSS Block Capture Arm``
    Pass-through recorder. Writes one JSONL row per block call while sampling
    runs, and returns the capture path.

``MOSS Block Capture Flush``
    Aggregates the JSONL after sampling. Wire its ``images`` input downstream
    of the decode so it executes after the sampler — a node's outputs are
    computed before sampling, which is why the Arm cannot return its own rows.

The Arm/Flush split is the price of ComfyUI's execution model, not a style
choice. Capture rows exist only between the first block call and the last.
"""

import json
import os
import re
import time
import uuid

from moss_patch import (
    BlockScalePatch,
    CapturePatch,
    CaptureRecorder,
    summarize_rows,
)
from moss_profile import (
    BLOCK_COUNT,
    ProfileError,
    format_profile,
    parse_block_selection,
    parse_profile,
)

CAPTURE_DIR = "moss_block_capture"

# Open JSONL sinks, keyed by path, so Flush can close the handle the Arm opened.
_SINKS = {}


def _dit_patches(patcher):
    return (
        patcher.model_options.get("transformer_options", {})
        .get("patches_replace", {})
        .get("dit", {})
    )


def _previous(patcher, index):
    return _dit_patches(patcher).get(("single_block", index))


def _register(patcher, index, make_patch):
    """Wrap whatever patch already owns this block, preserving graph order."""
    patcher.set_model_patch_replace(
        make_patch(_previous(patcher, index)), "dit", "single_block", index
    )


def _output_dir():
    try:
        import folder_paths

        root = folder_paths.get_output_directory()
    except Exception:
        import tempfile

        root = tempfile.gettempdir()
    path = os.path.join(root, CAPTURE_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def _safe_name(raw):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "capture")).strip("._")
    return name or "capture"


class _JsonlSink:
    def __init__(self, path):
        self.path = path
        self.handle = open(path, "w", encoding="utf-8")

    def __call__(self, row):
        self.handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.handle.flush()

    def close(self):
        if not self.handle.closed:
            self.handle.close()


def _require_moss(patcher, node_name):
    """Refuse an architecture this patch was not written for.

    The same ``single_block`` key exists on Flux and other DiTs, and their
    block argument shapes are close enough that a silent wrong-model
    intervention would produce plausible-looking images. When the diffusion
    object cannot be inspected (test doubles, exotic wrappers) the check
    stands down rather than blocking the run.
    """
    diffusion_model = None
    try:
        diffusion_model = patcher.get_model_object("diffusion_model")
    except Exception:
        diffusion_model = getattr(
            getattr(patcher, "model", None), "diffusion_model", None
        )
    if diffusion_model is None:
        return
    if "MOSS" not in type(diffusion_model).__name__.upper():
        raise ValueError(
            f"{node_name}: this node patches MOSS-Image blocks, but the model "
            f"is {type(diffusion_model).__name__}. Use the architecture-specific "
            "node instead."
        )


class MOSSBlockProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "profile": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "%default=1.0",
                        "tooltip": (
                            "Per-block residual scale. Same grammar as "
                            "Realtime-Lora's MOSS block string: "
                            "%default=1, layer0-13=0.8, layer22=1.2. "
                            "1.0 is a no-op, 0 removes a block's contribution."
                        ),
                    },
                ),
                "sigma_min": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.01,
                        "tooltip": "Only apply inside this denoise sigma window.",
                    },
                ),
                "sigma_max": (
                    "FLOAT",
                    {
                        "default": 1000.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.01,
                        "tooltip": "Set sigma_max below 1 to gate to late steps only.",
                    },
                ),
                "verbose": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "summary")
    FUNCTION = "apply_profile"
    CATEGORY = "AnimaLens/blocks"
    DESCRIPTION = (
        "Scales MOSS-Image block residuals (42 blocks) before LoRA application. "
        "1.0 is bit-exact identity; 0 removes that block's contribution. "
        "Optional sigma window gates the intervention to early or late steps."
    )

    def apply_profile(self, model, profile, sigma_min, sigma_max, verbose):
        if sigma_min > sigma_max:
            raise ValueError(
                f"sigma_min {sigma_min:g} is above sigma_max {sigma_max:g}"
            )
        try:
            parsed = parse_profile(profile)
        except ProfileError as error:
            raise ValueError(f"MOSS Block Probe: {error}") from None
        _require_moss(model, "MOSS Block Probe")

        patched = model.clone()
        indices = [i for i, alpha in enumerate(parsed.alphas) if alpha != 1.0]
        for index in indices:
            _register(
                patched,
                index,
                lambda previous, index=index, alpha=parsed.alphas[index]: (
                    BlockScalePatch(
                        index,
                        alpha,
                        previous=previous,
                        sigma_min=sigma_min,
                        sigma_max=sigma_max,
                    )
                ),
            )

        summary = {
            "profile": format_profile(parsed.alphas),
            "blocks_patched": len(indices),
            "blocks": indices,
            "sigma_window": [sigma_min, sigma_max],
            "ignored": list(parsed.ignored),
        }
        if verbose:
            print(f"[MOSS Block Probe] {json.dumps(summary)}")
        return (patched, json.dumps(summary, indent=2))


class MOSSBlockCaptureArm:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "name": (
                    "STRING",
                    {"default": "capture", "tooltip": "Prefix for the capture file."},
                ),
                "blocks": (
                    "STRING",
                    {
                        "default": "all",
                        "tooltip": "all, none, or a list such as 0-13,22,30-41.",
                    },
                ),
                "image_tokens": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1 << 20,
                        "tooltip": (
                            "Optional: image token count (latent_h//2 * latent_w//2). "
                            "0 records aggregate stats only."
                        ),
                    },
                ),
                "verbose": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "capture_path")
    FUNCTION = "arm"
    CATEGORY = "AnimaLens/blocks"
    DESCRIPTION = (
        "Records per-block, per-step norms and gates while sampling runs. "
        "Connect capture_path to MOSS Block Capture Flush after the decode."
    )

    def arm(self, model, name, blocks, image_tokens, verbose):
        try:
            indices = parse_block_selection(blocks)
        except ProfileError as error:
            raise ValueError(f"MOSS Block Capture: {error}") from None
        _require_moss(model, "MOSS Block Capture")

        path = os.path.join(
            _output_dir(),
            f"{_safe_name(name)}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.jsonl",
        )
        sink = _JsonlSink(path)
        _SINKS[path] = sink
        recorder = CaptureRecorder(sink=sink)

        patched = model.clone()
        for index in indices:
            _register(
                patched,
                index,
                lambda previous, index=index: CapturePatch(
                    index,
                    recorder,
                    previous=previous,
                    image_tokens=image_tokens,
                ),
            )

        if verbose:
            print(f"[MOSS Block Capture] {len(indices)} blocks -> {path}")
        return (patched, path)


class MOSSBlockCaptureFlush:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "capture_path": (
                    "STRING",
                    {"forceInput": True, "tooltip": "capture_path from the Arm node."},
                ),
                "verbose": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "summary", "json_path")
    FUNCTION = "flush"
    CATEGORY = "AnimaLens/blocks"
    DESCRIPTION = (
        "Aggregates a block capture after sampling. Runs only when wired "
        "downstream of the decode, which is what makes the rows exist."
    )

    def flush(self, images, capture_path, verbose):
        if not capture_path or not os.path.isfile(capture_path):
            raise ValueError(
                f"MOSS Block Capture Flush: no capture at {capture_path!r}. "
                "Wire capture_path from the Arm node in the same run."
            )

        sink = _SINKS.pop(capture_path, None)
        if sink is not None:
            sink.close()

        rows = []
        with open(capture_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        if not rows:
            raise ValueError(
                "MOSS Block Capture Flush: the capture is empty. This node ran "
                "before the sampler—wire its images input downstream of the "
                "decode so the rows exist."
            )

        summary = summarize_rows(rows)
        payload = {
            "capture_path": capture_path,
            "rows": len(rows),
            "blocks": len(summary),
            "summary": summary,
        }
        json_path = os.path.splitext(capture_path)[0] + ".json"
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        if verbose:
            print(
                f"[MOSS Block Capture Flush] {len(rows)} rows, "
                f"{len(summary)} blocks -> {json_path}"
            )
        return (images, json.dumps(payload, indent=2), json_path)


NODE_CLASS_MAPPINGS = {
    "MOSSBlockProbe": MOSSBlockProbe,
    "MOSSBlockCaptureArm": MOSSBlockCaptureArm,
    "MOSSBlockCaptureFlush": MOSSBlockCaptureFlush,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MOSSBlockProbe": "MOSS Block Probe",
    "MOSSBlockCaptureArm": "MOSS Block Capture Arm",
    "MOSSBlockCaptureFlush": "MOSS Block Capture Flush",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "BLOCK_COUNT"]
