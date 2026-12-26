"""Lossless image normalization driven only by explicit transparency evidence."""
from __future__ import annotations
import hashlib
from pathlib import Path

from scr.route.contracts.digest import sha256_file


def normalize_image(source, output, soft_mask=None):
    """Composite alpha/declared PDF SMask on white, never infer alpha from black.

    `soft_mask` must be an already decoded grayscale mask with identical raster
    dimensions, already honoring /Decode. No PDF parser runs here, and no
    inversion is guessed: an inverted mask must be decoded before this call.
    """
    from PIL import Image, ImageChops
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.exists():
        raise ValueError('normalization_output_must_be_new')
    if output.suffix.lower() != '.png':
        raise ValueError('normalization_output_requires_png')
    with Image.open(source) as opened:
        explicit_alpha = 'A' in opened.getbands() or 'transparency' in opened.info
        rgba = opened.convert('RGBA')
    alpha = rgba.getchannel('A')
    mask_path = Path(soft_mask).resolve() if soft_mask is not None else None
    if mask_path is not None:
        with Image.open(mask_path) as opened:
            if opened.mode != 'L' or opened.size != rgba.size:
                raise ValueError('soft_mask_requires_matching_grayscale_raster')
            mask = opened.copy()
        alpha = ImageChops.multiply(alpha, mask)
    rgb = Image.composite(rgba.convert('RGB'), Image.new('RGB', rgba.size, 'white'), alpha)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing evidence and the source even on races.
    with output.open('xb') as stream:
        rgb.save(stream, format='PNG')
    return dict(format='f2d-image-normalization.v1', source=str(source), image_path=str(output),
                source_sha256=sha256_file(source), image_sha256=sha256_file(output),
                decoded_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                size=list(rgb.size), alpha_applied=explicit_alpha, soft_mask_applied=mask_path is not None,
                soft_mask_sha256=sha256_file(mask_path) if mask_path else None,
                soft_mask_decoded_by_caller=mask_path is not None, background='white',
                black_pixels_reinterpreted=False, geometry_changed=False)
