"""Regression examples for the final-GT, native-child measurement policy."""
import numpy as np
import pytest

from scr.cv_measure.calibration.numeric import calibrate_axis, map_pixel
from scr.cv_measure.geometry.curve import extract_curve_trace


def test_0494_bad_negative_anchor_does_not_erase_four_consistent_anchors():
    positions = [169., 260., 351., 442., 533., 624., 714.5, 805., 896.]
    labels = ['−1.00', 'nan', '−0.75', 'nan', '0.00', 'nan', '0.50', 'nan', '1.00']
    slots = [dict(position=p, text=t, status='extra' if t=='nan' else 'anchor',
                  source_index=None if t=='nan' else i)
             for i, (p, t) in enumerate(zip(positions, labels))]
    axis = dict(axis_id='x', dimension='x', scale_type='linear', annotations=[],
                tick_labels_order='left_to_right', increasing_towards='right',
                tick_labels=labels, tick_audit=dict(status='reviewed', slots=slots))
    cal = calibrate_axis(axis, dict(status='bound', positions=positions))
    assert cal['discarded_anchor_pixels'] == [351.]
    assert cal['fitted_anchor_pixels'] == [169., 533., 714.5, 896.]
    assert cal['ignored_slot_count'] == 4
    assert map_pixel(cal, 351.) == pytest.approx(-.5, abs=.001)


def test_multiple_paths_in_one_child_preserve_child_and_path_boundaries():
    mask = np.zeros((40, 100), np.uint8)
    mask[10, 5:95] = 1
    mask[30, 5:95] = 1
    result = extract_curve_trace(mask, mask.astype(float), target_id='childmask',
                                 series_id='native-parent', binding=dict(
                                     status='mask_instance_verified', image_source='ISeg',
                                     mask_key='childmask', group_id='native-parent'))
    assert result.quality['review_reasons'] == ['assigned_entity_contains_multiple_paths']
    assert sorted(len(s) for s in result.source_segments_px) == [90, 90]
    assert {tuple(sorted({y for _, y in s})) for s in result.source_segments_px} == {(10.,), (30.,)}
    assert len(result.source_points_px) == 180
