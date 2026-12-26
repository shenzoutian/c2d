"""A shared cap cannot establish which filled GT series owns a V2 bar."""
import json

import numpy as np

from ISeg.ISeg_f2d.storage import Writer
from scr.metric.parent_quality import _identity_matches


def test_bar_cap_area_does_not_select_the_shorter_gt(tmp_path):
    shape = [12, 8]
    shared = np.zeros(shape, np.uint8)
    shared[10, 2:6] = 255
    assets = {}
    series = []
    for label, top in [('short', 8), ('tall', 1)]:
        body = np.zeros(shape, np.uint8)
        body[top:11, 2:6] = 255
        assets[label] = body
        series.append(dict(series_id=label, family='bar', mask_key=label, label=label))
    # Both bodies contain all observed pixels. IoU with the short bar is larger.
    assert (shared > 0).sum() / (assets['short'] > 0).sum() > (shared > 0).sum() / (assets['tall'] > 0).sum()
    folder = tmp_path / 'views/p0/mask'
    writer = Writer(folder / 'masks', 'p0')
    try:
        key = writer.add('bar-3-0.boundary', shared)
    finally:
        writer.close()
    parent = dict(parent_id='series-2', kind='bar', children=[
        dict(child_id='bar-3-0', geometry_mask=key, geometry_semantics='native_bar_cap_boundary')])
    (folder / 'mask_index.json').write_text(json.dumps(dict(shape=shape, parents=[parent], storage=writer.storage)))
    view = dict(view_id='p0', view=dict(view_size_hw=shape, source_size_hw=shape, source_to_view=np.eye(3).tolist()))
    groups = {'series-2': [dict(kind='bar')]}
    result = _identity_matches(groups, {'series-2': ''}, series, view, tmp_path, assets)
    ref, proof = result['series-2']
    assert ref is None and proof == dict(method='unresolved', reason='native_bar_caps_not_comparable_to_filled_gt_mask')
    groups['series-7'] = [dict(kind='bar')]
    result = _identity_matches(groups, {'series-2': 'tall', 'series-7': ''}, series, view, tmp_path, assets)
    assert result['series-2'][0]['series_id'] == 'tall' and result['series-2'][1]['method'] == 'unique_family_legend'
    assert result['series-7'][0]['series_id'] == 'short' and result['series-7'][1]['method'] == 'unique_remaining_family'
