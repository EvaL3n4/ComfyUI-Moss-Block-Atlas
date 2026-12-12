# moss-block-atlas

Causal block probing for MOSS-Image. Built to answer one question before any
profile is worth tuning: **what does block _i_ write to the residual stream, and
what changes in the image when that write is scaled?**

Realtime-Lora's MOSS analyzer ranks blocks by weight magnitude. That says where
a LoRA is _loud_, not what the block _does_. This pack intervenes at the block
boundary and measures the image, which is the only way to get a behavioural map.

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

## The two correctness gates

Run these before trusting any atlas cell.

1. **Identity gate.** Probe with `%default=1.0` and compare against the same
   graph without the node. The images must be pixel-identical. The unit tests
   assert the object-identity path; only a live render proves the graph path.
2. **Anchor gate.** Compare a block-22 ablation against the SLG toggle the MOSS
   templates ship (layer 22 is the official skip layer in the CFG
   unconditional branch). The probe cannot gate by branch, so the match is
   directional, not exact — but if ablating 22 produces nothing in the same
   visual family as SLG, suspect the hook is not firing where you think it is.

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
