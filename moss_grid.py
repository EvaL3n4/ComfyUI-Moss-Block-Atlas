"""Grid construction for the atlas runner.

Pure stdlib: no torch, no comfy, so the ordering and the tile cap are testable
without a GPU. The cap is not a taste choice — the API container times out at
30 minutes per request, and a grid that overruns it produces nothing.
"""

from moss_profile import parse_block_selection

MAX_TILES = 96


def expand_cells(blocks, alphas):
    """Block-major: every alpha for block 0, then block 1, ..."""
    return [(block, alpha) for block in blocks for alpha in alphas]


def parse_groups(text):
    """Semicolon-separated block selections, one per cell group."""
    chunks = [chunk.strip() for chunk in str(text).split(";") if chunk.strip()]
    if not chunks:
        raise ValueError("groups is empty — give at least one selection")
    groups = []
    for chunk in chunks:
        blocks = parse_block_selection(chunk)
        if not blocks:
            raise ValueError(f"groups: {chunk!r} selects no blocks")
        groups.append((chunk.replace(" ", ""), blocks))
    return groups


def expand_group_cells(groups, alphas):
    """Group-major: every alpha for group 0, then group 1, ..."""
    return [(label, blocks, alpha) for label, blocks in groups for alpha in alphas]


def group_label(label, alpha):
    return f"g{label} a{alpha:g}"


def cell_label(block, alpha):
    return f"b{block} a{alpha:g}"


def check_grid(cells, max_tiles=MAX_TILES):
    if not cells:
        raise ValueError("the grid is empty")
    if len(cells) > max_tiles:
        raise ValueError(
            f"{len(cells)} cells exceeds {max_tiles}. The API container times out "
            "at 30 minutes; split the run by block range or alpha."
        )
    return cells
