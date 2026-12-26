"""CPU-only legend attention hint: source integrity and hostile receipt tests."""
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from scr.vlm.focus import create_symbol_focus
from scr.vlm.highlight import (
    create_symbol_highlight, validate_symbol_highlight,
)



def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(tmp_path):
    shape = (60, 110)
    y, x = np.indices(shape)
    rgb = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype('uint8')
    symbol, geometry, visible = [np.zeros(shape, dtype='uint8') for _ in range(3)]
    symbol[8:11, 18:23] = 127; symbol[8, 18] = 1; symbol[10, 22] = 255
    geometry[30, 35:82] = 255
    visible[33, 35:80] = 255; visible[30, 40:44] = 1
    paths = [tmp_path / f'{role}.png' for role in ('original', 'symbol', 'geometry', 'visible')]
    for path, array in zip(paths, (rgb, symbol, geometry, visible)):
        Image.fromarray(array).save(path)
    return paths, (rgb, symbol, geometry, visible)


def rehash(item):
    with Image.open(item['path']) as image:
        item.update(file_sha256=digest(item['path']), pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                    shape=[image.height, image.width], mode=image.mode)


def test_symbol_hint_only_reads_native_focus_and_retains_original_support(tmp_path):
    paths, _ = inputs(tmp_path)
    focus = create_symbol_focus(*paths[:2], tmp_path / 'focus')
    before = [digest(item['path']) for item in focus['images']]
    hint = create_symbol_highlight(focus, tmp_path / 'symbol-hint')
    path = validate_symbol_highlight(hint, focus)
    rgb = np.asarray(Image.open(focus['images'][0]['path']))
    mask = np.asarray(Image.open(focus['images'][1]['path']))
    marked = np.asarray(Image.open(path))
    assert np.array_equal(marked[mask != 0], rgb[mask != 0])
    assert np.any(marked != rgb)
    assert hint['source_images'] == focus['images']
    assert hint['source_to_highlight'] == focus['source_to_focus']
    assert hint['highlight_to_source'] == focus['focus_to_source']
    assert hint['markers'].keys() == {'L'}
    assert not {'identity', 'target_id', 'child_id', 'group_id', 'semantic', 'candidate_label'} & hint.keys()
    assert before == [digest(item['path']) for item in focus['images']]


@pytest.mark.parametrize('fault', ['pixels', 'focus_pixels', 'transform', 'target_id', 'params'])
def test_symbol_hint_rejects_forged_pixels_focus_or_extra_semantics(tmp_path, fault):
    paths, _ = inputs(tmp_path)
    focus = create_symbol_focus(*paths[:2], tmp_path / 'focus')
    hint = create_symbol_highlight(focus, tmp_path / 'symbol-hint')
    if fault in {'pixels', 'focus_pixels'}:
        item = hint['images'][0] if fault == 'pixels' else focus['images'][0]
        image = Image.open(item['path']); image.putpixel((0,0), (1,2,3)); image.save(item['path'])
        rehash(item)
    elif fault == 'transform':
        hint['highlight_to_source'][1][2] += 1
    elif fault == 'target_id':
        hint['target_id'] = 'forbidden-target-id'
    else:
        hint['parameters']['minimum_external_radius_px'] += 1
    with pytest.raises(ValueError):
        validate_symbol_highlight(hint, focus)


def test_symbol_hint_refuses_existing_destination(tmp_path):
    paths, _ = inputs(tmp_path)
    focus = create_symbol_focus(*paths[:2], tmp_path / 'focus')
    hint = create_symbol_highlight(focus, tmp_path / 'symbol-hint')
    before = digest(hint['images'][0]['path'])
    with pytest.raises(FileExistsError):
        create_symbol_highlight(focus, tmp_path / 'symbol-hint')
    assert digest(hint['images'][0]['path']) == before
