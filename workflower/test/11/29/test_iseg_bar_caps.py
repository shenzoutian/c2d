"""Native ISeg bar caps are geometrically ordered and have no signed value roles."""
import pytest

from scr.cv_measure.api import _attach_bar_endpoint_evidence


def measure_caps(a, b, *, orientation='vertical', arrangement='simple', kind='linear'):
    bbox = [0, 0, 64, 64]
    child = dict(child_id='bar-1-2', bbox=bbox, end_a=a, end_b=b, mask_key='boundary',
                 end_a_mask_key='end_a', end_b_mask_key='end_b')
    row = dict(rect_px=bbox)
    cal = dict(status='valid', kind=kind, slope=1., intercept=-10.)
    _attach_bar_endpoint_evidence([row], [child], dict(orientation=orientation, arrangement=arrangement),
                                  dict(x_axis_id='x', y_axis_id='y'), dict(x=cal, y=cal))
    return row


@pytest.mark.parametrize('orientation', ['vertical', 'horizontal'])
@pytest.mark.parametrize('swapped', [True, False])
def test_zero_cap_sets_signed_value_independently_of_native_order(orientation, swapped):
    points = [(12, 10), (12, 4)] if orientation == 'vertical' else [(10, 12), (4, 12)]
    row = measure_caps(*reversed(points) if swapped else points, orientation=orientation)
    assert row['measurement_valid'] and row['baseline'] == 0 and row['value'] == -6
    assert row['baseline_cap'] == ('end_b' if swapped else 'end_a')
    assert row['baseline_evidence'] == 'unique_calibrated_zero_cap'


@pytest.mark.parametrize(('a', 'b'), [(20, 35), (9, 11)])
def test_raised_or_ambiguous_baseline_preserves_two_values(a, b):
    row = measure_caps((4, a), (4, b), arrangement='stacked')
    assert [row['end_a_value'], row['end_b_value']] == [a-10, b-10]
    assert not row['measurement_valid'] and row['endpoint_status'] == 'bar_endpoint_roles_unresolved'
    assert all(row[key] is None for key in ('baseline', 'value', 'start', 'end', 'segment_delta'))


def test_tall_bar_with_spine_quantization_zero_offset_resolves_uniquely():
    # Near cap sits 4.5 px from calibrated zero (y=10) while far cap sits 30 px away: unambiguously zero-based.
    row = measure_caps((12, 14.5), (12, 40.0), orientation='vertical')
    assert row['measurement_valid'] and row['baseline_cap'] == 'end_a'
    assert row['baseline_evidence'] == 'unique_calibrated_zero_cap'
    assert row['value'] == pytest.approx(30.0)
    # Short bar with 4.5 px near cap and only 12 px far cap (< 4 * 4.5 = 18 px) stays held.
    short = measure_caps((12, 14.5), (12, 22.0), orientation='vertical')
    assert not short['measurement_valid'] and short['endpoint_status'] == 'bar_endpoint_roles_unresolved'


def test_log_axis_and_missing_cap_preserve_observations():
    row = measure_caps((4, 10), (4, 12), kind='log')
    assert row['end_a_value'] == 1 and row['end_b_value'] == 100 and row['value'] is None
    partial = measure_caps(None, (4, 12))
    assert partial['end_a_value'] is None and partial['end_b_value'] == 2
    assert partial['endpoint_status'] == 'missing_endpoint_mask' and not partial['measurement_valid']
