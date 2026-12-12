"""Contact-sheet helpers for the atlas runner.

The same logic as ``animalens-sweep/sweep.py`` (``parse_values``,
``decode_latent``, ``build_sheet``). It is copied rather than imported because
this pack is also its own repository: depending on a sibling custom-node folder
would make it installable only next to AnimaLens' sweep pack.

``build_sheet`` composites decoded tiles into one ``[1, H, W, 3]`` image with
each tile's parameters burned in. The atlas reads as a grid, so the labels are
not decoration — they are the index back to the manifest.
"""

import math
import os

import torch


def parse_values(raw, cast, axis_name):
    """Parse a comma-separated axis, tolerating spaces, semicolons and trailing commas."""
    text = "" if raw is None else str(raw)
    chunks = [chunk.strip() for chunk in text.replace(";", ",").split(",")]
    values = []
    for chunk in chunks:
        if not chunk:
            continue
        try:
            values.append(cast(chunk))
        except ValueError:
            kind = "integer" if cast is int else "number"
            raise ValueError(f"{axis_name}: {chunk!r} is not a valid {kind}") from None
    if not values:
        raise ValueError(f"{axis_name} is empty — give at least one value")
    return values


def decode_latent(vae, samples):
    """Decode a LATENT dict to an IMAGE tensor, matching ComfyUI's VAEDecode."""
    images = vae.decode(samples["samples"])
    if images.ndim == 5:
        images = images.reshape(
            -1, images.shape[-3], images.shape[-2], images.shape[-1]
        )
    return images


def load_font(size):
    """Best available TrueType font at ``size``, falling back to Pillow's bitmap."""
    from PIL import ImageFont

    candidates = []
    try:
        import matplotlib

        candidates.append(
            os.path.join(
                os.path.dirname(matplotlib.__file__),
                "mpl-data",
                "fonts",
                "ttf",
                "DejaVuSans-Bold.ttf",
            )
        )
    except Exception:
        pass
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tile_to_rgb_bytes(tile):
    """Pack an ``[H, W, C]`` float tile in [0, 1] into RGB bytes and its size."""
    array = (tile.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().contiguous()
    if array.ndim == 2:
        array = array.unsqueeze(-1)
    channels = array.shape[-1]
    if channels == 1:
        array = array.repeat(1, 1, 3)
    elif channels == 2:
        array = array.repeat(1, 1, 2)[..., :3]
    elif channels > 3:
        array = array[..., :3]
    array = array.contiguous()
    buffer = bytearray(array.numel())
    torch.frombuffer(buffer, dtype=torch.uint8).copy_(array.flatten())
    return bytes(buffer), array.shape[0], array.shape[1]


def build_sheet(tiles, labels, columns=0, font_size=22, title=None):
    """Composite tiles into one labelled contact sheet, ``[1, H, W, 3]``."""
    from PIL import Image, ImageDraw

    if not tiles:
        raise ValueError("nothing to composite")
    count = len(tiles)
    columns = int(columns) if columns else math.ceil(math.sqrt(count))
    columns = max(1, min(columns, count))
    rows = math.ceil(count / columns)
    height, width = tiles[0].shape[0], tiles[0].shape[1]

    font = load_font(font_size)
    pad = max(6, font_size // 2)
    bar = font_size + pad
    title_height = bar + pad if title else 0

    canvas = Image.new(
        "RGB", (columns * width, title_height + rows * (height + bar)), (12, 12, 14)
    )
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, pad // 2), title, font=font, fill=(235, 235, 240))

    for index, (tile, label) in enumerate(zip(tiles, labels)):
        row, col = divmod(index, columns)
        x0 = col * width
        y0 = title_height + row * (height + bar)
        raw, tile_h, tile_w = tile_to_rgb_bytes(tile)
        canvas.paste(Image.frombytes("RGB", (tile_w, tile_h), raw), (x0, y0))
        draw.rectangle(
            [x0, y0 + height, x0 + width, y0 + height + bar], fill=(24, 24, 28)
        )
        if label:
            draw.text(
                (x0 + pad, y0 + height + pad // 2),
                label,
                font=font,
                fill=(235, 235, 240),
            )

    raw = canvas.tobytes()
    sheet = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    sheet = sheet.reshape(canvas.height, canvas.width, 3)
    return sheet.float().div_(255.0).unsqueeze(0)
