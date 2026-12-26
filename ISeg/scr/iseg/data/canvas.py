"""Shared RGB canvas normalization and pixel-center affine transforms for ISeg training and inference."""

MIN_INPUT_SIDE = 32
MAX_VIEW_SIDE = 1024


def model_canvas(rgb):
    """Limit the long edge; only pad a dimension if the backbone requires at least MIN_INPUT_SIDE pixels."""
    from PIL import Image

    width, height = rgb.size
    scale = min(1.0, MAX_VIEW_SIDE / max(width, height))
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    pixels = rgb if resized == rgb.size else rgb.resize(resized, Image.Resampling.LANCZOS)
    rw, rh = resized
    canvas_size = (max(rw, MIN_INPUT_SIDE), max(rh, MIN_INPUT_SIDE))
    left, top = (canvas_size[0] - rw) // 2, (canvas_size[1] - rh) // 2
    canvas = pixels
    if canvas_size != resized:
        canvas = Image.new("RGB", canvas_size, "white")
        canvas.paste(pixels, (left, top))
    sx, sy = rw / width, rh / height
    tx, ty = left + (sx - 1) / 2, top + (sy - 1) / 2
    forward = [[sx, 0, tx], [0, sy, ty], [0, 0, 1]]
    inverse = [[1 / sx, 0, -tx / sx], [0, 1 / sy, -ty / sy], [0, 0, 1]]
    return canvas, [left, top, left + rw, top + rh], forward, inverse
