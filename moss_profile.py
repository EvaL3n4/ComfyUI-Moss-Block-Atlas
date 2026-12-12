"""Profile parsing for MOSS-Image block probes.

The grammar mirrors the block-weight string accepted by
comfyUI-Realtime-Lora's MOSS selective loader, so a profile copied out of that
node drops in here unchanged::

    %default=1.0, layer0-13=0.8, layer22=1.2

Bare numeric forms are accepted too: 42 comma-separated values (one per block),
or 43 with a trailing ``other`` value that this probe ignores. The probe scales
block residuals, and ``other_weights`` — the text refiner, the shared
modulation, the embedders — has no block residual to scale. Ignoring it is
reported, never silent.

Everything here is stdlib and importable without torch or comfy, which is what
lets the tests run on a laptop while the renders happen on Modal.
"""

import math

BLOCK_COUNT = 42

# Realtime's MOSS loader bounds per-layer strengths to [-5, 5]. Block residual
# scaling is a different intervention but the same useful range: 0 removes the
# block's contribution, 1 is identity, >1 amplifies the block's delta.
ALPHA_MIN = -5.0
ALPHA_MAX = 5.0


class ProfileError(ValueError):
    """A profile string that cannot be turned into 42 block values."""


class Profile:
    """Parsed block alphas plus anything the grammar accepted but ignored."""

    __slots__ = ("alphas", "ignored")

    def __init__(self, alphas, ignored=()):
        self.alphas = tuple(alphas)
        self.ignored = tuple(ignored)

    def __eq__(self, other):
        if not isinstance(other, Profile):
            return NotImplemented
        return self.alphas == other.alphas and self.ignored == other.ignored

    def __repr__(self):
        return f"Profile({list(self.alphas)!r}, ignored={list(self.ignored)!r})"


def _parse_alpha(raw, where):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ProfileError(f"{where}: {raw!r} is not a number") from None
    if not math.isfinite(value):
        raise ProfileError(f"{where}: {raw!r} is not a finite number")
    if not ALPHA_MIN <= value <= ALPHA_MAX:
        raise ProfileError(
            f"{where}: {value:g} is outside the supported {ALPHA_MIN:g}..{ALPHA_MAX:g}"
        )
    return value


def _split(text):
    """Comma or semicolon separated, tolerant of spaces and trailing separators."""
    return [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]


def _parse_bare(text, block_count):
    parts = _split(text)
    ignored = ()
    if len(parts) == block_count + 1:
        # Realtime's weights_output ends in an `other_weights` value.
        ignored = ("other_weights",)
        parts = parts[:-1]
    if len(parts) != block_count:
        raise ProfileError(
            f"bare profile needs {block_count} values "
            f"(or {block_count + 1} with a trailing other value), got {len(parts)}"
        )
    return Profile(
        [_parse_alpha(part, f"value {index}") for index, part in enumerate(parts)],
        ignored,
    )


def _parse_layer_name(name):
    """``layer12`` / ``layer_12`` / ``layer0-13`` → (start, end)."""
    if not name.startswith("layer"):
        return None
    rest = name[len("layer") :].lstrip("_")
    if not rest:
        return None
    if "-" in rest:
        start_raw, _, end_raw = rest.partition("-")
    else:
        start_raw = end_raw = rest
    if not start_raw.isdigit() or not end_raw.isdigit():
        return None
    start, end = int(start_raw), int(end_raw)
    if start > end:
        raise ProfileError(f"{name}: range start is after its end")
    return start, end


def _parse_named(text, block_count):
    default = 1.0
    overrides = {}
    ignored = []

    for part in _split(text[1:]):
        if "=" not in part:
            raise ProfileError(f"named profile entry {part!r} has no '='")
        name, raw = part.split("=", 1)
        name = name.strip().lower()
        alpha = _parse_alpha(raw, name)

        if name == "default":
            default = alpha
            continue
        if name in ("layer", "all"):
            overrides.update({index: alpha for index in range(block_count)})
            continue
        if name in ("other", "other_weights"):
            # Accepted so a Realtime profile pastes cleanly; the probe has no
            # block residual behind it to scale.
            ignored.append(name)
            continue

        span = _parse_layer_name(name)
        if span is None:
            raise ProfileError(
                f"unknown block {name!r}; use default, layer (all), "
                "layerN, layerN-M, or other_weights"
            )
        start, end = span
        if end >= block_count:
            raise ProfileError(f"{name}: block {end} is outside 0..{block_count - 1}")
        overrides.update({index: alpha for index in range(start, end + 1)})

    return Profile(
        [overrides.get(index, default) for index in range(block_count)],
        ignored,
    )


def parse_profile(text, block_count=BLOCK_COUNT):
    """Parse a profile string into a :class:`Profile`.

    Empty or missing text is the identity profile (every block at 1.0), so a
    probe with no profile is a no-op rather than an error.
    """
    if text is None or not str(text).strip():
        return Profile([1.0] * block_count)
    stripped = str(text).strip()
    if stripped.startswith("%"):
        return _parse_named(stripped, block_count)
    return _parse_bare(stripped, block_count)


def parse_block_selection(text, block_count=BLOCK_COUNT):
    """Parse a block list such as ``all``, ``0-13,22,30-41`` or ``none``."""
    stripped = "" if text is None else str(text).strip().lower()
    if not stripped or stripped == "all":
        return list(range(block_count))
    if stripped == "none":
        return []
    selected = set()
    for part in _split(stripped):
        if "-" in part:
            start_raw, _, end_raw = part.partition("-")
            start_raw, end_raw = start_raw.strip(), end_raw.strip()
            if not start_raw.isdigit() or not end_raw.isdigit():
                raise ProfileError(f"block selection {part!r} is not a range")
            start, end = int(start_raw), int(end_raw)
            if start > end:
                raise ProfileError(f"block selection {part!r} starts after its end")
            if end >= block_count:
                raise ProfileError(
                    f"block selection {part!r} exceeds 0..{block_count - 1}"
                )
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ProfileError(f"block selection {part!r} is not a number")
            index = int(part)
            if index >= block_count:
                raise ProfileError(
                    f"block selection {part!r} exceeds 0..{block_count - 1}"
                )
            selected.add(index)
    return sorted(selected)


def format_profile(alphas):
    """Compact human-readable summary: contiguous runs of equal alpha."""
    if not alphas:
        return "empty"
    runs = []
    start = 0
    for index in range(1, len(alphas) + 1):
        if index == len(alphas) or alphas[index] != alphas[start]:
            span = str(start) if index - 1 == start else f"{start}-{index - 1}"
            runs.append(f"{span}:{alphas[start]:g}")
            start = index
    return ", ".join(runs)
