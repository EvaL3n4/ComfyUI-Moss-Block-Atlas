"""Atlas grid runner: one render per (block, alpha) cell.

The probe node changes one profile for the whole graph. An atlas needs 42 (or
more) profiles from one execution, so this node drives the sampling loop
itself, the same way ``animalens-sweep`` does for sampler parameters.

Invariants that make the grid readable:

* one noise tensor, drawn once, reused by every cell and by the baseline;
* one sigma schedule, built once from the incoming model;
* the baseline is rendered first, unpatched, and every metric is relative to
  it — so a cell's numbers answer "what changed versus no intervention".

Cells are block-major: all alphas of block 0, then block 1, and so on. With
``tile_columns`` equal to the number of alphas, the sheet reads as one row per
block.
"""

import json

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils

from moss_grid import MAX_TILES, cell_label, check_grid, expand_cells
from moss_metrics import image_metrics
from moss_patch import BlockScalePatch, register_block_patch
from moss_profile import ALPHA_MAX, ALPHA_MIN, parse_block_selection
from moss_sheet import build_sheet, decode_latent, parse_values

# The API container's request timeout is 30 minutes. At 512x512 and four steps
# a cell is a few seconds; at 832x1216 it is more. MAX_TILES leaves headroom for
# the slow path and refuses a 42x4 grid that would time out halfway.


class MOSSBlockAtlasSweep:
    CATEGORY = "AnimaLens/blocks"
    FUNCTION = "sweep"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("images", "sheet", "manifest", "diff_sheet")
    OUTPUT_TOOLTIPS = (
        "Every cell, block-major (all alphas of block 0, then block 1, ...).",
        "Labelled contact sheet; one row per block when columns equals alphas.",
        "JSON manifest: seed, schedule and per-cell metrics against the baseline.",
        "|cell - baseline| amplified by diff_gain: a flat field is a global tint, "
        "edges and grain are structure.",
    )
    DESCRIPTION = (
        "Renders one grid of MOSS-Image block interventions from a single "
        "prompt. The seed, noise and sigma schedule are fixed; only the block "
        "and alpha change per tile."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
                "vae": ("VAE",),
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
                "blocks": (
                    "STRING",
                    {
                        "default": "all",
                        "tooltip": "all, or a selection such as 0-13,22,30-41.",
                    },
                ),
                "alphas": (
                    "STRING",
                    {
                        "default": "1.5",
                        "tooltip": "Comma-separated residual scales. 1.0 is identity; "
                        "0 removes the block's contribution.",
                    },
                ),
                "sigma_min": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.01},
                ),
                "sigma_max": (
                    "FLOAT",
                    {"default": 1000.0, "min": 0.0, "max": 1000.0, "step": 0.01},
                ),
            },
            "optional": {
                "tile_columns": (
                    "INT",
                    {"default": 0, "min": 0, "max": MAX_TILES, "step": 1},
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
                        "tooltip": "Amplification for the difference sheet. Raise it "
                        "when subtle changes disappear into black.",
                    },
                ),
                "verbose": ("BOOLEAN", {"default": False}),
            },
        }

    def sweep(
        self,
        model,
        positive,
        negative,
        latent,
        vae,
        seed,
        steps,
        cfg,
        denoise,
        base_sampler,
        scheduler,
        blocks,
        alphas,
        sigma_min,
        sigma_max,
        tile_columns=0,
        label_font_size=22,
        diff_gain=4.0,
        verbose=False,
    ):
        if sigma_min > sigma_max:
            raise ValueError(
                f"sigma_min {sigma_min:g} is above sigma_max {sigma_max:g}"
            )
        try:
            block_list = parse_block_selection(blocks)
        except ValueError as error:
            raise ValueError(f"MOSS Block Atlas: {error}") from None
        alpha_list = parse_values(alphas, float, "alphas")
        for alpha in alpha_list:
            if not ALPHA_MIN <= alpha <= ALPHA_MAX:
                raise ValueError(
                    f"alphas: {alpha:g} is outside {ALPHA_MIN:g}..{ALPHA_MAX:g}"
                )

        try:
            cells = check_grid(expand_cells(block_list, alpha_list))
        except ValueError as error:
            raise ValueError(f"MOSS Block Atlas: {error}") from None

        samples = latent["samples"]
        if samples.shape[0] != 1:
            raise ValueError(
                f"latent batch size is {samples.shape[0]}; an atlas needs 1 so every "
                "cell shares identical noise."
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

        progress = comfy.utils.ProgressBar(len(cells) + 1)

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

        baseline = render(model)[0]
        progress.update(1)

        tiles = []
        manifest_cells = []
        for index, (block, alpha) in enumerate(cells):
            comfy.model_management.throw_exception_if_processing_interrupted()
            patched = model.clone()
            register_block_patch(
                patched,
                block,
                lambda previous, block=block, alpha=alpha: BlockScalePatch(
                    block,
                    alpha,
                    previous=previous,
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                ),
            )
            image = render(patched)
            tiles.append(image)
            manifest_cells.append(
                {
                    "index": index,
                    "block": block,
                    "alpha": alpha,
                    "label": cell_label(block, alpha),
                    "metrics": image_metrics(image[0], baseline),
                }
            )
            progress.update(1)
            if verbose:
                print(
                    f"[MOSS Block Atlas] {index + 1}/{len(cells)} "
                    f"{cell_label(block, alpha)}"
                )

        batch = torch.cat(tiles, dim=0)
        del tiles
        diff_batch = (
            (batch - baseline.unsqueeze(0)).abs().mul_(diff_gain).clamp_(0.0, 1.0)
        )
        columns = int(tile_columns) if int(tile_columns) > 0 else len(alpha_list)
        labels = [cell["label"] for cell in manifest_cells]
        title = (
            f"{len(cells)} cells · seed {seed} · {steps} steps · cfg {cfg:g} "
            f"· sigma {sigma_min:g}..{sigma_max:g}"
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
            title=f"|cell - baseline| × {diff_gain:g} · seed {seed} · {steps} steps",
        )

        manifest = json.dumps(
            {
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "denoise": denoise,
                "sampler": base_sampler,
                "scheduler": scheduler,
                "sigma_window": [sigma_min, sigma_max],
                "blocks": block_list,
                "alphas": alpha_list,
                "diff_gain": diff_gain,
                "cells": manifest_cells,
            },
            indent=2,
        )
        return (batch, sheet, manifest, diff_sheet)


NODE_CLASS_MAPPINGS = {"MOSSBlockAtlasSweep": MOSSBlockAtlasSweep}
NODE_DISPLAY_NAME_MAPPINGS = {"MOSSBlockAtlasSweep": "MOSS Block Atlas Sweep"}
