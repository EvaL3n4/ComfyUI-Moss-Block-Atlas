"""Realtime profile sweep: one render per MOSS profile, exact LoRA semantics.

The atlas scales a block's *output*. Realtime scales the LoRA's *delta* before
it is applied. This node closes that gap by reloading the LoRA for each cell
through comfyUI-Realtime-Lora's own registered loader, so every cell is the
intervention Realtime would perform at that profile string.

Feed the raw MODEL and CLIP. Do not put a Realtime loader upstream of this
node: it owns the LoRA load, and a pre-loaded model would apply the LoRA twice.

The baseline is full strength (``%default=1.0``) and every metric is relative to
it. An optional LoRA-off cell (``%default=0.0``) shows the LoRA's total
contribution.
"""

import json

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths

from moss_metrics import image_metrics
from moss_realtime_core import DEFAULT_PROFILE, build_cells, parse_profiles
from moss_sheet import build_sheet, decode_latent

# Each cell re-reads the LoRA and applies it, so the cap is tighter than the
# atlas's. A profile shortlist is ten cells, not a 42-block grid.
MAX_CELLS = 32


def _resolve_loader():
    """The Realtime MOSS loader class, as registered by ComfyUI."""
    import nodes

    for obj in nodes.NODE_CLASS_MAPPINGS.values():
        if getattr(obj, "__name__", "") == "MOSSImageSelectiveLoRALoader":
            return obj
    raise RuntimeError(
        "MOSS Realtime Profile Sweep: Realtime's MOSS loader "
        "(MOSSImageSelectiveLoRALoader) is not registered. Install or pin "
        "comfyui-Realtime-Lora."
    )


def _apply_profile(loader, model, clip, lora_name, strength, profile):
    """Reload the LoRA with one profile; return the patched model and metadata."""
    result = loader.load_lora(
        model,
        clip,
        lora_name,
        strength,
        "Custom",
        block_weights_string=profile,
    )
    payload = result.get("result", ()) if isinstance(result, dict) else result
    if not payload or len(payload) < 2:
        raise RuntimeError(
            f"MOSS Realtime Profile Sweep: Realtime loader returned no model "
            f"for profile {profile!r}"
        )
    info = str(payload[2]) if len(payload) > 2 else ""
    weights = str(payload[3]) if len(payload) > 3 else ""
    if info.startswith("Error"):
        raise RuntimeError(f"MOSS Realtime Profile Sweep: {info} (profile {profile!r})")
    return payload[0], info, weights


class MOSSRealtimeProfileSweep:
    CATEGORY = "AnimaLens/blocks"
    FUNCTION = "sweep"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "sheet", "manifest", "diff_sheet", "baseline")
    OUTPUT_TOOLTIPS = (
        "Every cell in order: full, optional LoRA-off, then each profile.",
        "Labelled contact sheet, one tile per profile.",
        "JSON manifest: lora, profiles, and per-cell metrics against full strength.",
        "|cell - full| amplified by diff_gain.",
        "The full-strength render every cell is measured against.",
    )
    DESCRIPTION = (
        "Renders one cell per Realtime MOSS profile. Each cell reloads the LoRA "
        "through comfyUI-Realtime-Lora's loader, so the semantics match a "
        "Realtime profile exactly. Feed the raw MODEL and CLIP; do not pre-load "
        "the LoRA. Metrics are relative to full strength."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "vae": ("VAE",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "profiles": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "\n".join(
                            [
                                "%default=1.0, layer2-5=0.7",
                                "%default=1.0, layer2-5=1.3",
                                "%default=1.0, layer12-18=0.7",
                                "%default=1.0, layer12-18=1.3",
                            ]
                        ),
                        "tooltip": "One Realtime profile per line. Blank lines and "
                        "# comments are skipped.",
                    },
                ),
                "lora_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -5.0,
                        "max": 5.0,
                        "step": 0.05,
                        "tooltip": "Overall LoRA multiplier, applied after the "
                        "per-layer profile. Keep at 1.0 when comparing profiles.",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Held constant across every cell and the baseline.",
                    },
                ),
                "steps": ("INT", {"default": 4, "min": 1, "max": 200, "step": 1}),
                "cfg": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1},
                ),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "base_sampler": (
                    comfy.samplers.KSampler.SAMPLERS,
                    {"default": "euler"},
                ),
                "scheduler": (
                    comfy.samplers.KSampler.SCHEDULERS,
                    {"default": "sgm_uniform"},
                ),
            },
            "optional": {
                "include_off": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Add a %default=0.0 cell that disables the LoRA, "
                        "so the sheet shows its total contribution.",
                    },
                ),
                "tile_columns": (
                    "INT",
                    {"default": 0, "min": 0, "max": MAX_CELLS, "step": 1},
                ),
                "label_font_size": (
                    "INT",
                    {"default": 22, "min": 8, "max": 96, "step": 1},
                ),
                "diff_gain": (
                    "FLOAT",
                    {
                        "default": 4.0,
                        "min": 1.0,
                        "max": 16.0,
                        "step": 0.5,
                        "tooltip": "Amplification for the difference sheet.",
                    },
                ),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    def sweep(
        self,
        model,
        clip,
        positive,
        negative,
        latent,
        vae,
        lora_name,
        profiles,
        lora_strength,
        seed,
        steps,
        cfg,
        denoise,
        base_sampler,
        scheduler,
        include_off=True,
        tile_columns=0,
        label_font_size=22,
        diff_gain=4.0,
        verbose=False,
    ):
        try:
            profile_list = parse_profiles(profiles)
        except ValueError as error:
            raise ValueError(f"MOSS Realtime Profile Sweep: {error}") from None

        cells = build_cells(profile_list, include_off=bool(include_off))
        if len(cells) > MAX_CELLS:
            raise ValueError(
                f"MOSS Realtime Profile Sweep: {len(cells)} cells exceeds the "
                f"{MAX_CELLS}-cell cap; split the profile list."
            )

        loader = _resolve_loader()()

        samples = latent["samples"]
        if samples.shape[0] != 1:
            raise ValueError(
                f"latent batch size is {samples.shape[0]}; the sweep needs 1 so "
                "every cell shares identical noise."
            )

        ksampler = comfy.samplers.KSampler(
            model,
            steps=steps,
            device=model.load_device,
            sampler=base_sampler,
            scheduler=scheduler,
            denoise=denoise,
            model_options=model.model_options,
        )
        sigmas = ksampler.sigmas
        if len(sigmas) < 2:
            raise ValueError(
                f"Scheduler produced {len(sigmas)} sigmas; need at least 2"
            )

        latent_image = comfy.sample.fix_empty_latent_channels(
            model,
            samples,
            latent.get("downscale_ratio_spacial", None),
            latent.get("downscale_ratio_temporal", None),
        )
        noise_mask = latent.get("noise_mask", None)
        sampler = comfy.samplers.sampler_object(base_sampler)
        noise = comfy.sample.prepare_noise(latent_image, seed)

        progress = comfy.utils.ProgressBar(len(cells))

        def render(render_model):
            sampled = comfy.sample.sample_custom(
                render_model,
                noise,
                cfg,
                sampler,
                sigmas,
                positive,
                negative,
                latent_image,
                noise_mask=noise_mask,
                disable_pbar=not verbose,
                seed=seed,
            )
            decoded = latent.copy()
            decoded.pop("downscale_ratio_spacial", None)
            decoded.pop("downscale_ratio_temporal", None)
            decoded["samples"] = sampled
            return decode_latent(vae, decoded).to(device="cpu", dtype=torch.float32)

        baseline = None
        tiles = []
        manifest_cells = []
        for index, cell in enumerate(cells):
            comfy.model_management.throw_exception_if_processing_interrupted()
            cell_model, info, weights = _apply_profile(
                loader,
                model,
                clip,
                lora_name,
                lora_strength,
                cell["profile"],
            )
            image = render(cell_model)
            if baseline is None:
                baseline = image[0]
            tiles.append(image)
            manifest_cells.append(
                {
                    "index": index,
                    "profile": cell["profile"],
                    "label": cell["label"],
                    "role": cell["role"],
                    "info": info,
                    "weights": weights,
                    "metrics": image_metrics(image[0], baseline),
                }
            )
            progress.update(1)
            if verbose:
                print(
                    f"[MOSS Realtime Profile Sweep] {index + 1}/{len(cells)} "
                    f"{cell['label']}"
                )

        batch = torch.cat(tiles, dim=0)
        del tiles
        diff_batch = (
            (batch - baseline.unsqueeze(0)).abs().mul_(diff_gain).clamp_(0.0, 1.0)
        )

        columns = int(tile_columns) if int(tile_columns) > 0 else min(3, len(cells))
        labels = [cell["label"] for cell in manifest_cells]
        short_name = lora_name if len(lora_name) <= 48 else lora_name[:45] + "..."
        title = (
            f"{len(cells)} cells · {short_name} @ {lora_strength:g} · seed {seed} "
            f"· {steps} steps · cfg {cfg:g}"
        )
        sheet = build_sheet(
            [batch[i] for i in range(batch.shape[0])],
            labels,
            columns=columns,
            font_size=int(label_font_size),
            title=title,
        )
        diff_sheet = build_sheet(
            [diff_batch[i] for i in range(diff_batch.shape[0])],
            labels,
            columns=columns,
            font_size=int(label_font_size),
            title=f"|cell - full| × {diff_gain:g} · seed {seed}",
        )

        manifest = json.dumps(
            {
                "lora": lora_name,
                "lora_strength": lora_strength,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "denoise": denoise,
                "sampler": base_sampler,
                "scheduler": scheduler,
                "baseline": DEFAULT_PROFILE,
                "diff_gain": diff_gain,
                "cells": manifest_cells,
            },
            indent=2,
        )
        return (batch, sheet, manifest, diff_sheet, baseline.unsqueeze(0))


NODE_CLASS_MAPPINGS = {"MOSSRealtimeProfileSweep": MOSSRealtimeProfileSweep}
NODE_DISPLAY_NAME_MAPPINGS = {"MOSSRealtimeProfileSweep": "MOSS Realtime Profile Sweep"}
