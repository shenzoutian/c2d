import pytest

from scr.cv_measure.calibration.numeric import calibrate_axis, map_pixel, number


def reviewed(scale, labels):
    positions = [10., 30., 50.]
    slots = [
        dict(position=p, status='uncertain' if t is None else 'anchor',
             text='nan' if t is None else t, source_index=None)
        for p, t in zip(positions, labels)
    ]
    axis = dict(axis_id='x', dimension='x', scale_type=scale, annotations=[],
                increasing_towards='unknown', tick_labels=['unreadable original'],
                tick_audit=dict(status='reviewed', slots=slots))
    return axis, dict(status='bound', positions=positions)


@pytest.mark.parametrize('scale,labels,midpoint,order,direction', [
    ('linear', ['−7.0k', None, '7.0k'], 0, None, 'right'),
    ('linear', ['20k', None, '-20k'], 0, 'unknown', 'left'),
    ('log', ['5.0x10⁻³', None, '5.0x10⁻¹'], .05, 'unknown', 'right'),
])
def test_numeric_calibration_uses_only_paired_values(scale, labels, midpoint, order, direction):
    axis, evidence = reviewed(scale, labels)
    if order is not None:
        axis['tick_labels_order'] = order
    result = calibrate_axis(axis, evidence)
    assert result['status'] == 'valid'
    assert result['anchor_count'] == 2 and result['ignored_slot_count'] == 1
    assert result['axis_direction']['source'] == 'reviewed_tick_positions_and_values'
    assert result['axis_direction']['derived_from_printed_labels'] == direction
    assert map_pixel(result, 30) == pytest.approx(midpoint, abs=1e-10)


@pytest.mark.parametrize('raw,expected', [
    ('−14.0k', -14_000), ('300x10^-6', .0003), ('8.0x10^19', 8e19),
    ('4.5x10⁻³', .0045), ('-1.2 × 10^−3', -.0012), ('10²', 100),
    ('3,6', None), ('1,000', None), ('20K', None), ('10kV', None),
])
def test_printed_numeric_formats(raw, expected):
    if expected is None:
        assert number(raw) is None
    else:
        assert number(raw) == pytest.approx(expected)


def test_anchor_count_survives_held_evidence_and_nonpositive_log():
    axis, evidence = reviewed('log', ['0', None, '10'])
    result = calibrate_axis(axis, evidence)
    assert result['reason'] == 'nonpositive_log_tick' and result['anchor_count'] == 2
    evidence.update(status='held', reason='no_predicted_tick_slots', positions=[])
    axis['tick_audit']['slots'] = []
    result = calibrate_axis(axis, evidence)
    assert result['reason'] == 'no_predicted_tick_slots' and result['anchor_count'] == 0


@pytest.mark.parametrize('scale,audited', [('categorical', True), ('linear', False)])
def test_list_based_axis_still_requires_label_order(scale, audited):
    axis, evidence = reviewed(scale, ['0', None, '1'])
    if not audited:
        del axis['tick_audit']
    result = calibrate_axis(axis, evidence)
    assert result['status'] == 'held' and result['reason'] == 'tick_label_order_not_observed'
