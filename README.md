# moss-block-atlas

Causal block probing for MOSS-Image. Built to answer one question before any
profile is worth tuning: **what does block _i_ write to the residual stream, and
what changes in the image when that write is scaled?**

Realtime-Lora's MOSS analyzer ranks blocks by weight magnitude. That says where
a LoRA is _loud_, not what the block _does_. This pack intervenes at the block
boundary and measures the image, which is the only way to get a behavioural map.

**First campaign results:** see [FINDINGS.md](FINDINGS.md) for the 42-block map,
the group phase transitions, and the caveats.

## The intervention

MOSS-Image is 42 uniform single-stream blocks. Every block takes the joint
`[image; text]` sequence and returns a sequence of the same shape, so one
residual scale holds for all of them:

```
x' = x + alpha * (block(x) - x)
```

| alpha    | meaning                                                                |
| -------- | ---------------------------------------------------------------------- |
| `1.0`    | identity — the patch returns the original tensor object, no arithmetic |
| `0.0`    | the block's contribution is removed (residual stream intact)           |
| `1.5`    | the block writes 1.5x its delta                                        |
| negative | reverses the block's write                                             |

Scaling the residual rather than replacing the output is what keeps the
arithmetic honest: the stream stays intact and only the block's write changes.

**In-place caveat.** Native MOSS blocks update the residual stream in place
(`x.addcmul_` inside `gated_residual`), so `block(x)` returns the same tensor it
was handed. The probe copies the pre-block state before calling the block;
without that copy `source` and `target` are the same object and every alpha
returns the already-updated tensor — a silent no-op. The firing gate in this
README exists because that failure mode produced a pixel-identical render.

This is a different intervention from Realtime's per-layer slider, which scales
the **LoRA's learned delta**. Both use the same 0–41 numbering and the same
profile grammar, and the two are directly comparable — but `0.5` means "half the
LoRA's write to this block" in one node and "half the base block's write" in the
other. Keep that distinction in mind when reading an atlas cell.

## Nodes

### MOSS Block Probe — `MODEL → MODEL, summary`

Scales any subset of the 42 blocks by a profile string. Optional
`sigma_min`/`sigma_max` gates the intervention to a denoise window, so the same
block can be probed early (structure) and late (detail) in separate runs.

```
%default=1.0, layer0-13=0.8, layer22=1.2
```

The grammar is Realtime-Lora's MOSS block string, so a profile copied from that
node pastes in unchanged:

| form                   | meaning                                                     |
| ---------------------- | ----------------------------------------------------------- |
| `%default=X`           | base value for blocks not named                             |
| `%layer0-13=X`         | inclusive range                                             |
| `%layer22=X`           | single block (`layer_22` also accepted)                     |
| `%layer=X` or `%all=X` | every block                                                 |
| `%other_weights=X`     | accepted and ignored — there is no block residual behind it |
| `42,43` bare values    | Realtime's `weights_output`; a 43rd value is ignored        |

Identity blocks are not registered at all, so `%default=1.0` is a true no-op.

### MOSS Block Capture Arm — `MODEL → MODEL, capture_path`

Pass-through recorder. Writes one JSONL row per block call while sampling runs:

| field                               | meaning                                                       |
| ----------------------------------- | ------------------------------------------------------------- |
| `block`, `call`, `sigma`            | where and when                                                |
| `in_norm`, `out_norm`, `delta_norm` | residual magnitudes                                           |
| `delta_ratio`                       | `delta_norm / in_norm` — how hard the block writes            |
| `gate_attn`, `gate_ffn`             | the shared modulation's output gates                          |
| `image_*`, `text_*`                 | only when `image_tokens` is set (`latent_h//2 * latent_w//2`) |

Returning the rows from this node is impossible — a node's outputs are computed
before sampling. The Arm therefore writes incrementally and returns the path.

### MOSS Block Capture Flush — `IMAGE → IMAGE, summary, json_path`

Closes the file, aggregates per block, and writes `<capture>.json`. **Wire its
`images` input downstream of the decode.** If it executes before the sampler it
will truthfully report zero rows, because zero rows is what exists.

### MOSS Block Atlas Sweep — `MODEL, COND, LATENT, VAE → IMAGE, IMAGE, STRING, IMAGE, IMAGE`

Renders one cell per `(block, alpha)` pair from a single prompt. One noise
tensor and one sigma schedule, built once; the baseline is rendered first
unpatched, and every cell's metrics are relative to it. Cells are block-major,
so with `tile_columns` equal to the alpha count the sheet is one row per block.

```text
blocks  = all              # or 0-13,22,30-41
alphas  = 0.5,1.5          # 1.0 is an identity cell
groups  =                  # optional; overrides blocks
```

`groups` takes semicolon-separated selections, one per cell:
`0-5;6-11;36-41`. Every block in a selection gets the same alpha, so the cell
measures a range as a unit. That is the shape of a Realtime profile, and it is
how to find where single-block redundancy stops being enough. Group cells are
labelled `g0-5 a0`; the manifest records `group` and the full `blocks` list
instead of a single `block`.

Outputs are `images` (every cell), `sheet` (labelled contact sheet), `manifest`
(JSON), `diff_sheet` (`|cell - baseline| × diff_gain`), and `baseline` (the
unpatched render). The diff sheet is the one to read for structure: a flat
field means the cell only shifted global brightness, while edges and grain mean
it moved something. A full-size atlas preview cannot show that distinction; the
diff sheet can. Save the baseline alongside a sheet when a detail looks added
or removed — the difference sheet says where it changed, not which direction.

The manifest carries, per cell: `mean_abs`, `max_abs`, `changed_fraction`,
`layout_delta` and `texture_delta` on the raw difference, per-channel
`rgb_shift`, and `dc_share`. Rank structure by `tone_residual_abs` (or its
`_layout` / `_texture` split): it removes a per-channel affine fit
(`tone_gain`, `tone_offset`) and keeps what the fit cannot explain. A global
exposure or contrast change has gain away from 1 and a small residual; a cell
that moves composition or typography keeps a large residual. `tone_explained`
is the least-squares fraction of difference energy the fit accounts for (0-1;
near 1 means the cell is almost a pure global tone shift). `centered_*`
removes only the per-channel mean, so a gain change survives it; it is kept for
continuity, not for ranking.

`MAX_TILES` is 96, not a taste choice: the API container times out at 30 minutes
per request. At 512×512 and four steps a cell is a few seconds; a 42×4 grid at
832×1216 is not. Split by block range or alpha when in doubt.

`example_workflows/atlas_sweep_api.json` is the 42-block, alpha 0.5/1.5 run at
512×512 on the 4-step SFT LoRA. `example_workflows/group_sweep_api.json` is the
seven contiguous groups × alpha 0/0.5/1.5. Run the gates before reading either
output.

### MOSS Realtime Profile Sweep — `MODEL, CLIP, COND, LATENT, VAE → IMAGE, IMAGE, STRING, IMAGE, IMAGE`

The atlas scales a block's output. Realtime scales the LoRA's delta before it is
applied. This node closes that gap: each cell reloads the LoRA through
comfyUI-Realtime-Lora's own `MOSSImageSelectiveLoRALoader`, so the cell is the
exact intervention a profile string performs.

Feed the **raw** MODEL and CLIP. Do not put a Realtime loader upstream of this
node — it owns the LoRA load, and a pre-loaded model would apply the LoRA twice.

```text
profiles:
%default=1.0, layer2-5=0.7
%default=1.0, layer2-5=1.3
%default=1.0, layer12-18=0.7
%default=1.0, layer12-18=1.3
```

One profile per line; blank lines and `#` comments are skipped. Each line is
parsed by the same grammar as the probe before the first render, so a typo fails
immediately. `lora_strength` is the overall multiplier applied after the
per-layer values; keep it at 1.0 when comparing profiles.

Cells are `full` (`%default=1.0`, the baseline), an optional `off`
(`%default=0.0`, LoRA disabled), then each profile. Every cell shares one noise
tensor and one sigma schedule, and metrics are relative to full strength, so the
`off` cell's numbers are the LoRA's total contribution.

Outputs are `images`, `sheet`, `manifest`, `diff_sheet`, and `baseline`. The
manifest records each cell's profile, role, loader `info`, the 42-value
`weights` string, and the same metric block as the atlas.

Two limits. The cap is 32 cells because each cell re-reads and re-applies the
LoRA. And the sweep changes DiT layer strengths only: a LoRA's text-encoder
deltas are not re-encoded, because conditioning arrives already encoded. This is
the right tool for the layer profiles Realtime exposes; it is not a replacement
for the atlas's residual map.

`example_workflows/realtime_profile_sweep_api.json` is the 2-5/12-18 pairs at
512×512 on Hyper-Girly; swap `lora_name` for your LoRA.

## The correctness gates

Run these before trusting any atlas cell.

1. **Firing gate.** Probe `%default=0` (every block's contribution removed) at
   cfg 1 and compare against the same graph without the probe. It must differ
   substantially. Native MOSS blocks mutate the residual stream in place, so a
   patch that forgets to snapshot the input is a silent no-op — and the
   identity gate cannot catch that, because identity registers no patch at all.
   `example_workflows/firing_gate_api.json` is this comparison; the capture arm
   is the second opinion (block 22 must record a nonzero `delta_norm`).
2. **Identity gate.** Probe with `%default=1.0` and compare against the same
   graph without the node. The images must be pixel-identical. This guards the
   clone/graph path, not the arithmetic.
3. **Anchor gate.** Compare a block-22 ablation against the SLG toggle.
   `example_workflows/anchor_gate_api.json` does this on the base SFT at 25
   steps and cfg 3. SLG skips layer 22 in the CFG unconditional branch, so it
   needs **cfg > 1**; at cfg 1 the comparison is inert and proves nothing. With
   cfg > 1 the match is directional, not exact, because the probe cannot gate by
   branch.

`example_workflows/identity_gate_api.json` runs both branches in one graph —
same seed, same latent settings, one sampler through the probe at
`%default=1.0`, one straight through — into two `SaveImage` nodes. Because both
samplers run in the same process, any difference is the patch, not kernel
nondeterminism. Download both PNGs and:

```
python tools/compare_identity.py probe.png baseline.png
```

Exit code 0 is the gate. Do not read atlas cells from a run whose gate failed.

## Development loop

MOSS-Image is native in current ComfyUI (`UNETLoader` + `CLIPLoader` type
`moss_image` + `VAELoader`); the examples use that path, not the older
`moss-image` node pack.

The local ComfyUI at `/data/ComfyUI` enumerates models from **0-byte stubs** for
dispatch to Modal. Nothing runs there; all renders happen on the API container.

This pack is baked exactly like `animalens-sweep` (`app.py`):

- `add_local_dir("moss-block-atlas", "/opt/moss-block-atlas", copy=True)` on
  both the API and UI images
- `_restore_block_atlas_node()` nukes and re-copies it onto the nodes volume on
  every boot, so a node edit lands on redeploy without a full re-bake

Iterate the pure code (`moss_profile.py`, `moss_patch.py`) with the unit tests —
they need no GPU, no comfy, no models. Every live render is a deploy + a cold
ComfyUI boot, so spend them on the gates and the atlas, not on syntax.

```
python -m pytest tests/test_moss_block_atlas.py -q
```

(`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` if the local langsmith plugin is broken.)

## What to look for

With seed, prompt and sampler fixed, scale one block and read the semantic
delta, not just the pixel distance:

| signature                              | block family                             |
| -------------------------------------- | ---------------------------------------- |
| subject position / framing shifts      | structural                               |
| palette / contrast shifts              | tone (usually late)                      |
| face or identity drifts                | subject                                  |
| skin / texture quality changes         | detail                                   |
| glyphs corrupt or move                 | text rendering                           |
| nothing until `alpha=0`, then collapse | hinge — the model cannot route around it |
| changes only in the early sigma window | layout                                   |
| changes only in the late sigma window  | detail                                   |

A block that is loud in a LoRA but inert here is a block the LoRA writes into
without the base model depending on it. That mismatch is often where per-layer
profiles can be pushed hardest.

## Limits

- Block roles are prompt- and step-dependent. The atlas is a map of
  _sensitivities_, not a semantic spec.
- Stacked probes compose multiplicatively (`0.5` then `0.5` is `0.25`), and
  `alpha=0` discards anything an inner patch did. Prefer one probe per block.
- The probe cannot gate by cond/uncond branch. CFG affects both branches; the
  block-22 anchor above is the closest validation available.
- `other_weights` (text refiner, shared modulation, embedders) has no block
  residual and is out of scope here.
