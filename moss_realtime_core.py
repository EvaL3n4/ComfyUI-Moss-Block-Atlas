"""Pure helpers for the Realtime profile sweep.

The sweep renders one cell per Realtime profile string. This module holds the
parts that do not need ComfyUI: parsing the multiline profile list, turning it
into cells, and shortening a profile for the contact-sheet label.
"""

import re

from moss_profile import ProfileError, parse_profile

DEFAULT_PROFILE = "%default=1.0"
OFF_PROFILE = "%default=0.0"
LABEL_LIMIT = 30


def parse_profiles(raw):
    """One profile per line; blank lines and ``#`` comments are skipped.

    Each line is validated with the same parser the probe uses, so a typo is
    reported before the first render instead of halfway through the sweep.
    """
    text = "" if raw is None else str(raw)
    profiles = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            parse_profile(line)
        except ProfileError as error:
            raise ValueError(f"profiles line {number}: {error}") from None
        profiles.append(line)
    return profiles


def _normalise(text):
    return re.sub(r"\s+", "", text).lower()


def short_profile_label(profile, index):
    """``%default=1.0, layer8-16=0.6`` -> ``p2: layer8-16=0.6``.

    The sheet label bar is narrow; the manifest keeps the full string.
    """
    text = profile.strip()
    text = re.sub(r"%default\s*=\s*1(?:\.0+)?\s*,?", "", text, flags=re.IGNORECASE)
    text = text.strip(" ,")
    if not text:
        text = "default"
    if len(text) > LABEL_LIMIT:
        text = text[: LABEL_LIMIT - 3] + "..."
    return f"p{index}: {text}"


def build_cells(profiles, include_off=True):
    """Baseline full-strength first, then optional LoRA-off, then profiles.

    The baseline is the full-strength LoRA every metric is measured against;
    the off cell is the same render with no LoRA at all. Duplicate full/off
    lines are dropped so a pasted list cannot render the baseline twice.
    """
    cells = [{"profile": DEFAULT_PROFILE, "label": "full", "role": "baseline"}]
    seen = {_normalise(DEFAULT_PROFILE)}
    if include_off:
        cells.append({"profile": OFF_PROFILE, "label": "off", "role": "lora-off"})
        seen.add(_normalise(OFF_PROFILE))

    number = 0
    for profile in profiles:
        key = _normalise(profile)
        if key in seen:
            continue
        seen.add(key)
        number += 1
        cells.append(
            {
                "profile": profile,
                "label": short_profile_label(profile, number),
                "role": "profile",
            }
        )
    return cells
