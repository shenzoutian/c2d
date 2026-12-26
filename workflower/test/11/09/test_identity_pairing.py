"""Identity pairing regressions: bars pair by construction, ticks by declared order."""
import numpy as np
import pytest

from scr.cv_measure.calibration.numeric import calibrate_axis
from scr.cv_measure.api import _attach_bar_endpoint_evidence


def axis(dimension, labels, positions=None, scale='linear', side=None, facing=None, order=None):
    return dict(axis_id=dimension, dimension=dimension, side=side or ('bottom' if dimension == 'x' else 'left'),
                scale_type=scale, tick_labels=list(labels), annotations=[], unit_raw=None,
                increasing_towards=facing or ('right' if dimension == 'x' else 'up'),
                tick_labels_order=order or ('left_to_right' if dimension == 'x' else 'top_to_bottom'))


def slots(positions):
    return dict(status='bound', positions=list(positions))


def test_tick_labels_in_reading_order_bind():
    x = calibrate_axis(axis('x', ['0', '5', '10']), slots([10, 60, 110]))
    y = calibrate_axis(axis('y', ['10', '5', '0']), slots([10, 60, 110]))
    assert x['status'] == y['status'] == 'valid'
    assert x['slope'] > 0 > y['slope']
    assert x['axis_direction']['labels_reversed'] is False


@pytest.mark.parametrize('dim,order', [('x','right_to_left'),('y','bottom_to_top')])
def test_reverse_reading_order_is_rejected_even_with_inverted_axis_opt_in(dim, order):
    result = calibrate_axis(axis(dim, ['0','5','10'], order=order),
                            slots([10,60,110]), allow_declared_inverted=True)
    assert result['status'] == 'held'
    assert result['reason'] == 'tick_label_order_not_screen_order'


def test_a_sorted_label_list_is_held_by_the_opt_in_gate():
    # Labels arrive numerically ascending, which reads as a downward-growing y
    # axis: the physical evidence says inverted, so only the run may release it.
    inverted = calibrate_axis(axis('y', ['0.3', '0.5', '0.7', '0.9'], facing='down'), slots([10, 60, 110, 160]))
    assert inverted['status'] == 'held' and inverted['reason'] == 'declared_inverted_axis_requires_opt_in'
    assert inverted['direction_evidence']['enable_with'] == 'measure.allow_declared_inverted_axes'
    released = calibrate_axis(axis('y', ['0.3', '0.5', '0.7', '0.9'], facing='down'), slots([10, 60, 110, 160]),
                              allow_declared_inverted=True)
    assert released['status'] == 'valid'
    assert released['axis_direction']['source'] == 'axis_observation.v7; declared_inverted_axis_opt_in'
    assert released['axis_direction']['opposes_screen_reading_convention'] is True


def test_printed_labels_decide_the_sign_and_a_contradicting_claim_is_published():
    # The live v7 figures transcribed y labels 0.9 -> 0.3 (top to bottom) while
    # declaring 'down'. The labels are the physical evidence and decide the
    # sign; the disagreement is recorded instead of blocking the axis.
    y = calibrate_axis(axis('y', ['0.9', '0.8', '0.7'], facing='down'), slots([10, 60, 110]))
    assert y['status'] == 'valid' and y['slope'] < 0
    assert y['values'] == [0.9, 0.8, 0.7]
    assert y['axis_direction']['derived_from_printed_labels'] == 'up'
    assert y['axis_direction']['advisory_conflict'] == dict(claimed='down', derived_from_printed_labels='up',
        note='the declaration disagrees with the printed labels; the labels decide the sign and the disagreement is published')
    assert y['axis_direction']['opposes_screen_reading_convention'] is False
    x = calibrate_axis(axis('x', ['0', '5', '10'], facing='left'), slots([10, 60, 110]))
    assert x['status'] == 'valid' and x['slope'] > 0
    assert x['axis_direction']['derived_from_printed_labels'] == 'right'
    assert x['axis_direction']['advisory_conflict']['claimed'] == 'left'
    # A genuinely leftward-growing x axis is inverted evidence, so the run must opt in.
    leftwards = calibrate_axis(axis('x', ['10', '5', '0']), slots([10, 60, 110]))
    assert leftwards['status'] == 'held' and leftwards['reason'] == 'declared_inverted_axis_requires_opt_in'
    assert leftwards['direction_evidence']['derived_from_printed_labels'] == 'left'


def test_a_missing_reading_order_holds_the_axis():
    missing = dict(axis('x', ['0', '5', '10']))
    missing.pop('tick_labels_order')
    held = calibrate_axis(missing, slots([10, 60, 110]))
    assert held['status'] == 'held' and held['reason'] == 'tick_label_order_not_observed'


def test_a_conventional_axis_is_marked_as_following_the_reading_convention():
    right = calibrate_axis(axis('x', ['0', '5', '10'], facing='right'), slots([10, 60, 110]))
    up = calibrate_axis(axis('y', ['10', '5', '0'], facing='up'), slots([10, 60, 110]))
    assert right['status'] == up['status'] == 'valid'
    assert right['axis_direction']['opposes_screen_reading_convention'] is False
    assert up['axis_direction']['opposes_screen_reading_convention'] is False
    assert up['axis_direction']['reading_convention'] == 'x_values_increase_rightwards; y_values_increase_upwards'


def test_a_categorical_axis_pairs_by_declared_order_without_a_value_direction():
    bars = calibrate_axis(axis('x', ['alpha', 'beta'], scale='categorical', facing='unknown', order='left_to_right'),
                          slots([10, 90]))
    assert bars['status'] == 'valid' and bars['kind'] == 'categorical'
    assert [s['text'] for s in bars['slots']] == ['alpha', 'beta']
    assert [s['index'] for s in bars['slots']] == [0, 1]


def test_an_unobserved_axis_direction_holds_the_axis():
    held = calibrate_axis(axis('x', ['0', '5', '10'], facing='unknown'), slots([10, 60, 110]))
    assert held['status'] == 'held' and held['reason'] == 'axis_value_direction_not_observed'
    assert held['direction_evidence']['undecided_between'] == ['values_increase_rightwards', 'values_increase_leftwards']


def bar_component():
    return dict(orientation='vertical')


def child(bbox, end_a=None, end_b=None):
    return dict(child_id='c', bbox=list(bbox), end_a=end_a, end_b=end_b,
                mask_key='mask', visible_mask_key='mask')


def test_bar_rows_and_children_are_paired_positionally_and_verified():
    component = dict(calibrations={})
    rows = [dict(rect_px=[0, 0, 10, 20])]
    calibration = dict(kind='linear', slope=1.0, intercept=0.0, status='valid')
    _attach_bar_endpoint_evidence(rows, [child([0, 0, 10, 20], end_a=(0, 20), end_b=(0, 0))], bar_component(),
                                  dict(y_axis_id='y'), dict(y=calibration))
    assert rows[0]['child_id'] == 'c' and rows[0]['endpoint_status'] == 'measured_from_raster'
    with pytest.raises(ValueError, match='bar_row_geometry_mismatch'):
        _attach_bar_endpoint_evidence([dict(rect_px=[0, 0, 10, 20])], [child([5, 5, 15, 25])],
                                      bar_component(), dict(y_axis_id='y'), dict(y=calibration))


def test_no_measured_bar_row_means_nothing_to_attach():
    rows = []
    _attach_bar_endpoint_evidence(rows, [child([0, 0, 10, 20])], bar_component(),
                                  dict(y_axis_id='y'), dict(y=dict(kind='linear', slope=1.0, intercept=0.0, status='valid')))
    assert rows == []
    with pytest.raises(ValueError, match='bar_row_child_inventory_mismatch'):
        _attach_bar_endpoint_evidence([dict(rect_px=[0, 0, 1, 1]), dict(rect_px=[1, 1, 2, 2])],
                                      [child([0, 0, 1, 1])], bar_component(), dict(y_axis_id='y'),
                                      dict(y=dict(kind='linear', slope=1.0, intercept=0.0, status='valid')))
