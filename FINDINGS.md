# MOSS-Image block findings

First campaign: one prompt, one seed, one model configuration. The block
localization is the durable result; the specific imagery (three apples, a cut
half) is this prompt's prior. Read the limits before generalizing.

## Setup

- **Model**: `moss_image_sft_bf16.safetensors`, native `UNETLoader`
- **Text encoder**: `qwen3.5_9b_int8_convrot.safetensors`, `CLIPLoader` type `moss_image`
- **VAE**: `flux2-vae.safetensors`
- **LoRA**: `moss_image_sft_4_steps_lora_v2_600_avg_rank_72_bf16.safetensors` (distilled 4-step)
- **Sampling**: `ModelSamplingAuraFlow` shift 5.0, sampling flow; 4 steps, cfg 1.0, euler / sgm_uniform
- **Resolution / seed**: 512x512, seed 42, full sigma window
- **Positive prompt**: `A studio poster of a red apple on a white table. The word APPLE is printed in bold black letters above it.`
- **Negative prompt**: `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`

The anchor gate uses the base SFT checkpoint without the distill LoRA: 25
steps, cfg 3, `SkipLayerGuidanceDiTSimple` on layer 22.

## What the probe does

Each block returns a delta that is added to the residual stream. The probe
scales that delta:

```
x_out = x_in + alpha * (block(x_in) - x_in)
```

`alpha = 1` is a bit-exact no-op, `alpha = 0` removes the block's write, and
`alpha > 1` amplifies it. The native MOSS blocks mutate the residual stream in
place, so the patch snapshots the pre-block input under
`pause_malloc_graph()` before calling the original; without that snapshot every
alpha is a silent no-op.

The profile grammar matches Realtime-Lora's MOSS block string, so a profile can
move between the probe and the LoRA loader unchanged:

```
%default=1.0, layer0-13=0.8, layer22=1.2
```

A sigma window gates the patch to a timestep range; all results below use the
full window `[0, 1000]`.

## Gates

1. **Firing**: `%default=0` on all blocks must differ substantially from the
   unpatched render. It produces noise, which is correct: the head sees the raw
   embedding.
2. **Identity**: `%default=1.0` must be pixel-identical to the unpatched render.
   This checks the graph path only; it cannot catch a patch that registers
   nothing, because alpha 1 registers no patch.
3. **Anchor**: block 22 at zero against SKIP-LAYER-GUIDANCE on layer 22, at cfg
   3 on the base checkpoint. The two are expected to differ; the anchor is a
   difference test, not an identity test.

## Reading the numbers

- `mean_abs` is the mean absolute pixel difference and includes any global
  brightness shift.
- `tone_gain` / `tone_offset` are a per-channel least-squares fit
  `probe ~= gain * baseline + offset`. `tone_residual_abs` is what the fit
  cannot explain, and is the field to rank blocks by.
- A global exposure change has `gain` away from 1 and a small residual; a cell
  that moves composition or typography keeps a large residual.
- `tone_explained` is the least-squares fraction of difference energy the fit
  accounts for (0-1). Higher means closer to a pure tone shift.
- `tex` / `layout` split the difference at a 16-pixel pool.
- The **sheet** is the arbiter. Magnitude and semantics diverge: 30-31 at
  alpha 0 has a larger `mean_abs` (0.110) than 25-28 (0.074) but looks
  untouched, while 25-28 changes the object count. The diff sheet shows where;
  the baseline tile settles add-versus-remove.

## Single-block map

84 cells, alpha 0.5 and 1.5. `res` = `tone_residual_abs`; `gain` is the mean
per-channel gain at alpha 0.5.

| block | res @0.5 | res @1.5 | 1.5/0.5 | shape          | gain @0.5 |
| ----: | -------: | -------: | ------: | -------------- | --------: |
|     0 |   0.1418 |   0.0545 |    0.38 | hinge          |     0.810 |
|     1 |   0.0296 |   0.0721 |    2.44 | accel 2.4x     |     0.971 |
|     2 |   0.0729 |   0.0225 |    0.31 | brake 3.2x     |     0.940 |
|     3 |   0.0603 |   0.0211 |    0.35 | brake 2.9x     |     0.971 |
|     4 |   0.0332 |   0.0436 |    1.31 | two-sided 1.3x |     0.991 |
|     5 |   0.0663 |   0.0170 |    0.26 | brake 3.9x     |     0.945 |
|     6 |   0.0317 |   0.0312 |    0.98 | two-sided 1.0x |     0.984 |
|     7 |   0.0330 |   0.0600 |    1.82 | accel 1.8x     |     0.978 |
|     8 |   0.0472 |   0.0531 |    1.13 | two-sided 1.1x |     0.933 |
|     9 |   0.0273 |   0.0496 |    1.81 | accel 1.8x     |     0.973 |
|    10 |   0.0522 |   0.0366 |    0.70 | two-sided 1.4x |     0.958 |
|    11 |   0.0557 |   0.0241 |    0.43 | brake 2.3x     |     0.958 |
|    12 |   0.0432 |   0.0352 |    0.81 | two-sided 1.2x |     0.974 |
|    13 |   0.0310 |   0.0345 |    1.11 | two-sided 1.1x |     0.985 |
|    14 |   0.0216 |   0.0517 |    2.39 | accel 2.4x     |     1.002 |
|    15 |   0.0656 |   0.0190 |    0.29 | brake 3.5x     |     0.969 |
|    16 |   0.0616 |   0.0509 |    0.82 | two-sided 1.2x |     0.953 |
|    17 |   0.0353 |   0.0129 |    0.37 | brake 2.7x     |     0.992 |
|    18 |   0.0432 |   0.0424 |    0.98 | two-sided 1.0x |     0.978 |
|    19 |   0.0615 |   0.0105 |    0.17 | brake 5.9x     |     0.957 |
|    20 |   0.0369 |   0.0299 |    0.81 | two-sided 1.2x |     0.977 |
|    21 |   0.0164 |   0.0319 |    1.95 | accel 1.9x     |     0.979 |
|    22 |   0.0269 |   0.0582 |    2.16 | accel 2.2x     |     1.019 |
|    23 |   0.0369 |   0.0575 |    1.56 | two-sided 1.6x |     0.965 |
|    24 |   0.0353 |   0.0532 |    1.51 | two-sided 1.5x |     0.925 |
|    25 |   0.0518 |   0.0500 |    0.97 | two-sided 1.0x |     0.938 |
|    26 |   0.0538 |   0.0318 |    0.59 | two-sided 1.7x |     0.931 |
|    27 |   0.0390 |   0.0450 |    1.15 | two-sided 1.2x |     0.971 |
|    28 |   0.0267 |   0.0646 |    2.42 | accel 2.4x     |     0.980 |
|    29 |   0.0362 |   0.0474 |    1.31 | two-sided 1.3x |     0.993 |
|    30 |   0.0383 |   0.0217 |    0.57 | brake 1.8x     |     0.961 |
|    31 |   0.0429 |   0.0363 |    0.85 | two-sided 1.2x |     0.960 |
|    32 |   0.0452 |   0.0376 |    0.83 | two-sided 1.2x |     0.938 |
|    33 |   0.0407 |   0.0210 |    0.52 | brake 1.9x     |     0.932 |
|    34 |   0.0508 |   0.0158 |    0.31 | brake 3.2x     |     0.970 |
|    35 |   0.0421 |   0.0344 |    0.82 | two-sided 1.2x |     0.919 |
|    36 |   0.0263 |   0.0244 |    0.93 | two-sided 1.1x |     0.987 |
|    37 |   0.0511 |   0.0291 |    0.57 | brake 1.8x     |     0.938 |
|    38 |   0.0364 |   0.0335 |    0.92 | two-sided 1.1x |     0.931 |
|    39 |   0.0346 |   0.0095 |    0.27 | brake 3.7x     |     0.960 |
|    40 |   0.0205 |   0.0338 |    1.65 | two-sided 1.7x |     0.985 |
|    41 |   0.0276 |   0.0361 |    1.31 | two-sided 1.3x |     1.019 |

**Reading.** Block 0 is the hinge: highest residual at alpha 0.5 by roughly
2x, the only strong global gain (0.81), and the only grain outlier. Every other
block is local.

Brakes (lowering restructures, raising is absorbed): **19** (5.9x), **5**
(3.9x), **39** (3.7x), **15** (3.5x), **2** and **34** (3.2x), **3** (2.9x),
**17** (2.7x), **11** (2.3x), **33** (1.9x), **30** and **37** (1.8x).

Accelerators (raising restructures): **1** (2.4x), **28** (2.4x), **14**
(2.4x), **22** (2.2x), **21** (1.9x), **7** and **9** (1.8x).

Two-sided: 4, 6, 8, 10, 12, 13, 16, 18, 20, 23, 24, 25, 26, 27, 29, 31, 32,
35, 36, 38, 40, 41.

Only block 0 has a real global gain. b37 is not a pure tone knob: gain 0.94 with
green and blue down (0.92 / 0.91) plus a residual of 0.051, so it is a mild
warm desaturation plus local change.

## Full ablation

16-block shortlist at alpha 0 / 0.5 / 1.5. Every block except 0 still yields a
recognizable apple at alpha 0; block 0 yields noise (`mean_abs` 0.587).

| block | res @0 | res @0.5 | res @1.5 | read                                       |
| ----: | -----: | -------: | -------: | ------------------------------------------ |
|     0 |      — |   0.1420 |   0.0544 | noise; metric meaningless at 0             |
|     1 | 0.0719 |   0.0291 |   0.0707 | removal and amplification both big         |
|     2 | 0.0823 |   0.0728 |   0.0224 | saturating brake                           |
|     5 | 0.0601 |   0.0671 |   0.0101 | saturating brake                           |
|     7 | 0.0432 |   0.0330 |   0.0581 | amplification cliff                        |
|     9 | 0.0651 |   0.0286 |   0.0513 | amplification cliff                        |
|    14 | 0.0288 |   0.0222 |   0.0520 | amplification only; removal nearly free    |
|    15 | 0.0798 |   0.0657 |   0.0188 | saturating brake                           |
|    16 | 0.0670 |   0.0607 |   0.0491 | mild in both directions                    |
|    17 | 0.0697 |   0.0419 |   0.0128 | removal wall                               |
|    19 | 0.0552 |   0.0609 |   0.0110 | saturating brake                           |
|    22 | 0.0417 |   0.0270 |   0.0579 | amplification cliff                        |
|    25 | 0.1412 |   0.0514 |   0.0505 | removal wall; strong darkening (gain 0.67) |
|    28 | 0.0547 |   0.0264 |   0.0662 | amplification cliff                        |
|    34 | 0.1016 |   0.0506 |   0.0139 | removal wall; strong darkening (gain 0.76) |
|    39 | 0.0664 |   0.0349 |   0.0090 | removal wall; darkening (gain 0.81)        |

The response is asymmetric: lowering to 0.5 is usually tolerated, raising to
1.5 often is not. On the accelerator set, 1.5 is 1.8-2.5x the half-strength
effect; on the brakes, 1.5 is 0.2-0.6x. Full removal reveals non-linearity:
**25** and **34** are moderate at 0.5 but 2-2.8x larger at 0.

## Group map

### Six blocks at a time

21 cells, alpha 0 / 0.5 / 1.5.

| group |    a0 |  a0.5 |  a1.5 | read                                                    |
| ----- | ----: | ----: | ----: | ------------------------------------------------------- |
| 0-5   | 0.340 | 0.115 | 0.070 | a0 noise (b0); a0.5 coherent, invents a leaf            |
| 6-11  | 0.046 | 0.055 | 0.062 | redundant; all three cells nearly identical             |
| 12-17 | 0.069 | 0.038 | 0.063 | palette; a0 cream/beige, structure intact               |
| 18-23 | 0.192 | 0.048 | 0.062 | typography and scale; a0 corrupts APPLE, enlarges fruit |
| 24-29 | 0.117 | 0.055 | 0.066 | object count; a0 three apples, corrupted text           |
| 30-35 | 0.501 | 0.141 | 0.064 | a0 noise; a0.5 cut apple with falling slice             |
| 36-41 | 0.279 | 0.064 | 0.041 | a0 blank canvas; a0.5 normal                            |

Single-block redundancy does not extend to six blocks. The failure mode is
depth-ordered: 0-5 foundation, 6-11 redundant, 12-17 palette, 18-23
typography, 24-29 count, 30-41 renderer. `mean_abs` cannot distinguish noise
(30-35) from blank (36-41); the sheet is the arbiter.

### Three-block halves

20 cells, alpha 0 / 0.5.

| half  |    a0 |  a0.5 | read                                            |
| ----- | ----: | ----: | ----------------------------------------------- |
| 12-14 | 0.023 | 0.037 | clean                                           |
| 15-17 | 0.066 | 0.047 | nearly clean; carries most of the palette shift |
| 18-20 | 0.030 | 0.051 | clean                                           |
| 21-23 | 0.115 | 0.036 | text garbled                                    |
| 24-26 | 0.109 | 0.077 | text garbled + striped apple                    |
| 27-29 | 0.165 | 0.036 | apple + cut half                                |
| 30-32 | 0.201 | 0.081 | a0 faded ghost; a0.5 cut slice                  |
| 33-35 | 0.214 | 0.106 | a0 degraded; a0.5 clean with leaf               |
| 36-38 | 0.203 | 0.082 | a0 faded; a0.5 clean with leaf                  |
| 39-41 | 0.085 | 0.020 | a0 clean; a0.5 clean with leaf                  |

### Localization pass

Seven groups, alpha 0 / 0.5.

| group |    a0 |  a0.5 | read                                 |
| ----- | ----: | ----: | ------------------------------------ |
| 21-22 | 0.062 | 0.035 | clean; typography unharmed           |
| 23    | 0.073 | 0.034 | heavier, slightly odd typeface       |
| 30-31 | 0.110 | 0.062 | clean at both alphas                 |
| 32    | 0.091 | 0.049 | clean at both alphas                 |
| 24-27 | 0.093 | 0.055 | text garbled (7NIPO) + striped apple |
| 25-28 | 0.074 | 0.046 | three apples                         |
| 26-29 | 0.111 | 0.046 | cut apple + green garnish            |

The late 20s act like a mode selector. Three overlapping 4-block windows, the
same number of blocks removed, three different poster variants: 24-27 gives a
striped apple with mangled text, 25-28 gives three apples, 26-29 gives a cut
apple with garnish. The effect is set-specific, not count-specific.

Text is distributed: 21-22 at alpha 0 is clean, 23 alone changes the typeface,
21-23 together garbles it, and 24-27 independently garbles it. There are at
least two corruption paths.

30-31 and 32 are each clean at both alphas; together they produce the ghost at
alpha 0 and the cut slice at alpha 0.5. That effect will not localize further.

## Two tiers of function

- **Localized circuits** — one window reproduces the effect: typography across
  21-27 (first sensitive at 23), palette at 15-17, object count at 25-28,
  cut-apple-and-garnish at 26-29, stripes at 24-27.
- **Collective stages** — neither half reproduces the whole, and the halves
  compose to a phase change: 30-32 ghost/cut-slice, 30-35 noise, 33-35
  degradation, 36-41 blank. The blank is the sharpest example: 36-38 fades,
  39-41 is clean, and together they produce an empty canvas.

## Ablation does not just remove

The baseline is a whole apple with a stem, no leaf, no slice. Weakening blocks
_invents_ details:

- leaf: 0-5 at alpha 0.5, b34 at alpha 0
- cut half: b39 at alpha 0, 27-29 at alpha 0, 26-29 at alpha 0, 30-32 at alpha 0.5
- three apples: 25-28 at alpha 0
- green garnish: 26-29 at alpha 0

The cut-apple motif clusters in the late 20s-30s. Ablation is not only
degradation; it flips the model into another mode of the same concept.

## Practical guidance

**The residual map is not a Realtime strength recipe.** The atlas scales the
block's _output_. Realtime scales a LoRA's _delta_ at that layer. A strength
change is only meaningful where the LoRA has weights. Use this map to decide
which layers to inspect or train, not as a direct promise that strength 0.5 on
25-28 reproduces the three-apple mode.

The converse also fails. A base block can be functionally quiet under this
prompt and still carry a LoRA's new capability. On `Hyper-Girly_ii_exp_e20`,
the atlas found 6-11 fully redundant on the apple poster, yet Realtime
`layer6-11=0.7` damaged hand anatomy. The LoRA uses that band for a feature the
atlas prompt never exercises. Base-block redundancy is a statement about the
base model and this prompt, not about a LoRA's deltas.

- For typography, look at 21-27 (23 first).
- For palette, 15-17.
- For object count, 25-28.
- For the cut-apple prior, 26-29.
- Avoid 30-41 for semantic edits: the halves look viable alone, but full
  removals phase-change.
- Single-block edits are within the redundancy budget; six-block removals in
  the late stack are not.
- Raising above 1.0 only matters on the accelerator set (1, 7, 9, 14, 21, 22,
  28). Lowering matters broadly, and the brakes saturate by 0.5.

## Limits

- One prompt, one seed, one model configuration. The modes are this poster's
  priors; the localization is the claim to test elsewhere.
- 4-step distilled model at cfg 1. The base checkpoint at 25 steps / cfg 3 will
  have a different sensitivity profile.
- Full sigma window. No temporal split yet; early vs late function is unknown.
- 512x512, pixel metrics, one negative prompt.
- Group granularity is 6, 3, 4, and 2 blocks. Nothing below 2 blocks was swept.
- The LoRA lens (see `lora-anatomy/`) measures weight delta, not causal effect.
  Base-block redundancy does not imply LoRA-delta redundancy: 6-11 was inert
  here but load-bearing for hands under Hyper-Girly.
- One LoRA and one content domain (Hyper-Girly, fashion/makeup) were tested
  against this map.

## Reproduce

- Gates: `example_workflows/firing_gate_api.json`,
  `identity_gate_api.json`, `anchor_gate_api.json`
- Single-block atlas: `example_workflows/atlas_sweep_api.json`
- Group atlas: `example_workflows/group_sweep_api.json`
- Sampling: 4 steps, cfg 1.0, euler / sgm_uniform, shift 5.0, seed 42, 512x512
- Group strings: `0-5;6-11;12-17;18-23;24-29;30-35;36-41`,
  `12-14;15-17;18-20;21-23;24-26;27-29;30-32;33-35;36-38;39-41`,
  `21-22;23;30-31;32;24-27;25-28;26-29`
- Manifest fields: `tone_residual_abs`, `tone_gain`, `tone_explained`,
  `mean_abs`, `layout_delta`, `texture_delta`, `changed_fraction`; cells carry
  `block` or `group` plus `blocks`.

## Open questions

1. **LoRA lens** — done for Hyper-Girly. Which blocks do other LoRAs move, and
   do their deltas in atlas-inert bands also carry out-of-distribution features?
2. **Composition** — do two localized edits compose, or does one gate the
   other? E.g. typography (21-23) plus count (25-28) in one profile.
3. **Prompt generality** — does 25-28 select count for a different prompt, or
   was that this apple poster's prior?
4. **Temporal signature** — early vs late sigma windows for the same blocks.
5. **Base checkpoint** — the same atlas at cfg 3 / 25 steps.
6. **Hand circuit** — is 6-11 a hand-specific band for Hyper-Girly? Does 1.3
   improve hands or distort them, and does the effect survive a different prompt?
