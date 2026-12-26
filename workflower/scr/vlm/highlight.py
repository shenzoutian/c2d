"""Deterministic legend-symbol attention hint on its native RGB context.

The external ring does not establish semantic identity or replace native Mask
support. It never marks chart instances or receives child/series candidates.
"""
from io import BytesIO
from copy import deepcopy
from pathlib import Path
import hashlib

import numpy as np
from PIL import Image, ImageFilter


METHOD = 'native_external_mask_rings'
COLORS = {'L': [0, 176, 255]}
MARKERS = {'L': 'predicted legend symbol; identity unverified'}
SYMBOL_FORMAT = 'f2d-symbol-highlight.v1'
SYMBOL_ROLE = 'symbol_context_highlight'
SYMBOL_PARAMETERS = dict(support='all_nonzero_native_uint8', minimum_external_radius_px=2,
                         maximum_external_radius_px=8, ring_width_px=2, minimum_annotation_pixels=32,
                         marker_color_rgb=COLORS['L'], text_on_image=False, resampling='none')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path, mode, *, png=False):
    path = Path(path).resolve()
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as opened:
        if opened.mode != mode:
            raise ValueError(f'Symbol highlight requires native {mode} pixels')
        if png and opened.format != 'PNG':
            raise ValueError('Symbol highlight derivatives must be actual PNG files')
        image = opened.copy()
    return image, dict(path=str(path), shape=[image.height, image.width], mode=mode,
                      file_sha256=_sha(data), pixel_sha256=_sha(image.tobytes()))


def _external_ring(support, protected):
    """Move a sparse ring outside protected native support without drawing over it."""
    binary = Image.fromarray(support.astype('uint8') * 255)
    ring = np.zeros_like(support)
    radius = 2
    if not support.any():
        return ring, radius
    for radius in range(2, 9):
        outer = np.asarray(binary.filter(ImageFilter.MaxFilter(2 * radius + 1))) != 0
        inner_radius = radius - 2
        inner = support if not inner_radius else np.asarray(
            binary.filter(ImageFilter.MaxFilter(2 * inner_radius + 1))) != 0
        ring = outer & ~inner & ~protected
        if ring.sum() >= 32:
            break
    return ring, radius


def _symbol_sources(focus):
    from .focus import validate_symbol_focus
    if not isinstance(focus, dict):
        raise ValueError('Native symbol focus is required for a symbol highlight')
    sources = focus.get('source_images')
    if not isinstance(sources, list) or len(sources) != 2:
        raise ValueError('Symbol highlight requires verified original RGB/symbol sources')
    if any(not isinstance(source, dict) or not isinstance(source.get('path'), str) for source in sources):
        raise ValueError('Symbol highlight source paths are required')
    paths = validate_symbol_focus(focus, sources[0]['path'], sources[1]['path'])
    rgb, rgb_receipt = _read(paths[0], 'RGB', png=True)
    symbol, symbol_receipt = _read(paths[1], 'L', png=True)
    receipts = [dict(role='symbol_context_rgb', **rgb_receipt),
                dict(role='symbol_context_mask', **symbol_receipt)]
    return rgb, symbol, receipts


def _symbol_derive(focus, rgb, symbol):
    support = np.asarray(symbol) != 0
    ring, radius = _external_ring(support, support)
    pixels = np.asarray(rgb).copy()
    pixels[ring] = COLORS['L']
    metadata = dict(canvas_shape=[rgb.height, rgb.width], original_source_shape=focus['source_shape'],
        crop_bbox=focus['crop_bbox'], source_to_highlight=focus['source_to_focus'],
        highlight_to_source=focus['focus_to_source'],
        support_pixels=int(support.sum()), support_bbox=list(symbol.getbbox()),
        annotation_pixels=int(ring.sum()),
        annotation_radius_px=radius,
        annotation_support_sha256=_sha(np.ascontiguousarray(ring).tobytes()),
        original_support_preserved=True)
    return Image.fromarray(pixels, mode='RGB'), metadata


def create_symbol_highlight(focus, output):
    """Add a legend-only native external-ring hint for candidate-free reading."""
    rgb, symbol, receipts = _symbol_sources(focus)
    image, geometry = _symbol_derive(focus, rgb, symbol)
    directory = Path(output).resolve()
    path = directory / 'symbol-context-highlight.png'
    source_paths = {Path(item['path']) for item in [*receipts, *focus['source_images']]}
    if path.resolve() in source_paths:
        raise ValueError('Symbol highlight must not overwrite source images')
    if path.exists():
        raise FileExistsError('Symbol highlight derivative already exists')
    directory.mkdir(parents=True, exist_ok=True)
    stream = BytesIO(); image.save(stream, format='PNG')
    data = stream.getvalue()
    with path.open('xb') as handle:
        handle.write(data)
    derivative = dict(role=SYMBOL_ROLE, path=str(path), shape=[image.height, image.width],
        mode='RGB', file_sha256=_sha(data), pixel_sha256=_sha(image.tobytes()))
    return deepcopy(dict(format=SYMBOL_FORMAT, method=METHOD,
        evidence_kind='derived_attention_hint_not_measurement', parameters=SYMBOL_PARAMETERS,
        markers={'L': MARKERS['L']}, **geometry, source_images=receipts, images=[derivative]))


def validate_symbol_highlight(highlight, focus):
    """Verify native context sources and exact legend-only hint pixels."""
    if not isinstance(highlight, dict):
        raise ValueError('Symbol highlight receipt is required')
    rgb, symbol, receipts = _symbol_sources(focus)
    expected_image, geometry = _symbol_derive(focus, rgb, symbol)
    expected = dict(format=SYMBOL_FORMAT, method=METHOD,
        evidence_kind='derived_attention_hint_not_measurement', parameters=SYMBOL_PARAMETERS,
        markers={'L': MARKERS['L']}, **geometry, source_images=receipts)
    if set(highlight) != set(expected) | {'images'} or any(highlight.get(k) != v for k, v in expected.items()):
        raise ValueError('Symbol highlight source, parameters or derivation changed')
    images = highlight.get('images')
    if (not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict)
            or images[0].get('role') != SYMBOL_ROLE or not isinstance(images[0].get('path'), str)):
        raise ValueError('Symbol highlight requires a single legend-only image role')
    item = images[0]
    path = Path(item['path']).resolve()
    if path in {Path(source['path']) for source in [*receipts, *focus['source_images']]}:
        raise ValueError('Symbol highlight derivative must be separate from sources')
    image, receipt = _read(path, 'RGB', png=True)
    if item != {'role': SYMBOL_ROLE, **receipt}:
        raise ValueError('Symbol highlight derivative file/pixel identity changed')
    if image.size != expected_image.size or image.tobytes() != expected_image.tobytes():
        raise ValueError('Symbol highlight pixels do not match native context derivation')
    return path
