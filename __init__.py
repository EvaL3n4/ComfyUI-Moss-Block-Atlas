"""moss-block-atlas — causal block probing for MOSS-Image.

The pack answers one question at a time: what does this block write to the
residual stream, and what changes in the image when that write is scaled?

``moss_nodes.py`` is the ComfyUI surface, ``moss_patch.py`` is the block-boundary
math, and ``moss_profile.py`` is the profile grammar. The grammar deliberately
matches comfyUI-Realtime-Lora's MOSS block string so a profile can move between
the two nodes without translation.

``_HERE`` goes on ``sys.path`` because ComfyUI loads this file by path and the
sibling modules import by plain name. Module names carry the ``moss_`` prefix so
they cannot shadow another pack's generic ``patch`` or ``profile``.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from moss_nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
