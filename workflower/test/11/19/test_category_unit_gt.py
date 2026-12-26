from copy import deepcopy

import pytest

from scr.metric.end_to_end import _category_unit_quality


def panel_truth():
    return dict(region_id='r', axis_categories=dict(x=['A', 'B', 'C']),
                data_to_pixel_affine=[[10, 0, 4], [0, 1, 0], [0, 0, 1]],
                series=[dict(series_id='bars', family='bar', bar_orientation='vertical', x=[1, 2, 4]),
                        dict(series_id='line', family='curve', x=[.5, 1, 1.5, 2, 3, 4, 6])])


def test_converts_category_units_from_independent_nonuniform_native_positions():
    panel = panel_truth()
    original = deepcopy(panel)
    result = _category_unit_quality({}, dict(panels=[panel]), [])
    assert (result['target_panels'], result['assessed_panels']) == (1, 0)
    target = result['panels'][0]
    assert target['series_x_targets'][0]['x'] == [-.5, 0, .5, 1, 1.5, 2, 3]
    assert target['bar_category_targets'][0]['labels'] == ['A', 'B', 'C']
    assert panel == original


def test_uses_screen_order_and_excludes_numeric_and_pure_bar_panels():
    panel = panel_truth()
    panel['data_to_pixel_affine'][0][0] = -10
    numeric = dict(panel, axis_categories={})
    pure_bar = dict(panel, series=panel['series'][:1])
    result = _category_unit_quality({}, dict(panels=[panel, numeric, pure_bar]), [])
    assert result['target_panels'] == 1
    target = result['panels'][0]
    assert [a['category'] for a in target['anchors']] == ['C', 'B', 'A']
    assert target['series_x_targets'][0]['x'] == [2.5, 2, 1.5, 1, .5, 0, -1]


def test_inverse_view_transform_probes_category_mapping_only_on_primary_x():
    panel = panel_truth()
    # source x = 2 * view x + 4
    cal = dict(kind='category_unit', status='valid', axis_id='x', raw=dict(side='bottom', dimension='x'),
               slots=[dict(pixel=5, index=0, text='A'), dict(pixel=10, index=1, text='B'), dict(pixel=20, index=2, text='C')])
    view = dict(view_id='v', view=dict(crop_to_source=[[2,0,4],[0,2,0],[0,0,1]]),
                measurement=dict(components=[dict(component_id='c', type='curve', calibrations={'x':cal})]))
    matches = [dict(predicted_view_id='v', target_region_id='r')]
    def run():
        return _category_unit_quality(dict(views=[view]), dict(panels=[panel]), matches)
    assert run()['panels'][0]['max_abs_category_units'] == pytest.approx(0.)
    cal['slots'][1]['index'] = 1.25
    assert run()['panels'][0]['max_abs_category_units'] == pytest.approx(.25)
    cal['raw']['side'] = 'top'
    assert run()['assessed_panels'] == 0


def test_ambiguous_native_bar_positions_keep_target_explicitly_unassessed():
    panel = panel_truth()
    panel['series'][0]['x'].append(2.1)
    result = _category_unit_quality({}, dict(panels=[panel]), [])
    assert result['target_panels'] == 1
    assert result['panels'][0]['reason'] == 'oracle_category_centers_unresolved'
