"""Grid construction for the atlas runner.

Pure stdlib: no torch, no comfy, so the ordering and the tile cap are testable
without a GPU. The cap is not a taste choice — the API container times out at
30 minutes per request, and a grid that overruns it produces nothing.
"""

MAX_TILES = 96


def expand_cells(blocks, alphas):
    """Block-major: every alpha for block 0, then block 1, ..."""
    return [(block, alpha) for block in blocks for alpha in alphas]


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
