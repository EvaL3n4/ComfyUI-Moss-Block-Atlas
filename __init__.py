"""moss-block-atlas — causal block probing for MOSS-Image.

The pack answers one question at a time: what does this block write to the
residual stream, and what changes in the image when that write is scaled?

``moss_nodes.py`` is the ComfyUI surface, ``moss_patch.py`` is the block-boundary
math, ``moss_profile.py`` is the profile grammar, ``moss_atlas.py`` drives the
grid, ``moss_realtime.py`` sweeps Realtime profiles through Realtime's own
loader, and ``moss_metrics.py`` scores each cell. The grammar deliberately
matches comfyUI-Realtime-Lora's MOSS block string so a profile can move between
the two nodes without translation.

``_HERE`` goes on ``sys.path`` because ComfyUI loads this file by path and the
sibling modules import by plain name. Module names carry the ``moss_`` prefix so
they cannot shadow another pack's generic ``patch`` or ``profile``.

The atlas runner imports comfy at module scope; the probe and capture nodes do
not. Registration is therefore guarded, so the pure tests can import this pack
in a process with no comfy on the path.
"""

import logging
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from moss_nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS as NODE_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as DISPLAY_MAPPINGS,
)

NODE_CLASS_MAPPINGS = dict(NODE_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS = dict(DISPLAY_MAPPINGS)

try:
    import comfy.samplers  # noqa: F401
except Exception:  # pragma: no cover - only on a bare host
    logging.getLogger(__name__).info(
        "[moss-block-atlas] comfy is not importable; grid nodes not registered"
    )
else:
    from moss_atlas import (
        NODE_CLASS_MAPPINGS as ATLAS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as ATLAS_DISPLAY_MAPPINGS,
    )
    from moss_realtime import (
        NODE_CLASS_MAPPINGS as REALTIME_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as REALTIME_DISPLAY_MAPPINGS,
    )

    NODE_CLASS_MAPPINGS.update(ATLAS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(ATLAS_DISPLAY_MAPPINGS)
    NODE_CLASS_MAPPINGS.update(REALTIME_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(REALTIME_DISPLAY_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
