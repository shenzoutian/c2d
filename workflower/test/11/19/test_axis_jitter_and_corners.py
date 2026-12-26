import numpy as np

from scr.cv_measure.axis.whole import bind_axes, physical_axes


def declared(dim, side):
    return dict(axis_id=dim, dimension=dim, side=side, tick_labels=[], sequence_complete=True)


def test_jittery_spine_recovers_original_tick_centers_without_fabricating_a_tick_in_a_gap():
    mask = np.zeros((256, 256), np.uint8)
    for row in range(24, 221):
        mask[row, 40 + (row // 9) % 2] = 255
    mask[99:101] = 0
    for row in [51, 84, 147, 193]:
        mask[row, 35:42] = 255
    original = mask.copy()
    result = bind_axes(mask, [declared('y', 'left')])['y']
    assert result['spine_span'] == [24, 220]
    assert 40 <= result['spine_position'] <= 41
    assert result['positions'] == [51, 84, 147, 193]
    np.testing.assert_array_equal(mask, original)


def test_search_center_in_a_completely_empty_column_has_finite_raw_normal():
    mask = np.zeros((256, 256), np.uint8)
    for row in range(25, 225):
        mask[row, 39 if (row // 7) % 2 else 41] = 255
    assert not mask[:, 40].any()
    result = bind_axes(mask, [declared('y', 'left')])['y']
    assert 39 <= result['spine_position'] <= 41
    assert result['positions'] == []


def test_corner_inward_spine_edge_is_rejected_and_outward_tick_preserved():
    mask = np.zeros((256, 256), np.uint8)
    mask[40:211, 40] = 255
    mask[204:211, 41] = 255  # damaged short edge of the vertical spine
    mask[210, 40:211] = 255
    mask[211:216, 120] = 255
    # Simulate a crossing arm whose width varies along a substantial span.
    mask[130:180, 41] = 255
    axis = declared('x', 'bottom')
    assert bind_axes(mask, [axis])['x']['positions'] == [120]
    mask[211:216, 40] = 255
    result = bind_axes(mask, [axis])['x']
    assert result['positions'] == [40, 120]
    assert result['crossing_arm_support_rejected']


def test_reusing_an_older_inventory_relocalizes_on_the_original_mask():
    mask = np.zeros((256, 256), np.uint8)
    mask[180, 20:220] = 255
    for row in range(30, 181):
        mask[row, 20 + row % 2] = 255
    inventory = [dict(p, method='iseg-whole-axis-geometry.v3') for p in physical_axes(mask)
                 if p['dimension'] == 'x']
    axis = declared('y', 'left')
    assert bind_axes(mask, [axis], inventory)['y'] == bind_axes(mask, [axis])['y']


def _broken_frame():
    # The long right frame and bottom reach their common corner. The left
    # frame fragments are each too short for the full-canvas spine opening.
    mask=np.zeros((300,300),np.uint8)
    mask[230,40:251]=255
    mask[41:231,250]=255
    for y in range(41,226,17):
        mask[y:y+13,40]=255
    return mask


def test_declared_left_axis_recovers_observed_fragments_at_perpendicular_edge():
    mask=_broken_frame()
    ticks=np.zeros_like(mask)
    ticks[[58,92,143,194],35:44]=255
    union=np.maximum(mask,ticks)
    axes=physical_axes(union)
    assert [p['normal'] for p in axes if p['dimension']=='y']==[250.]
    axis=declared('y','left')
    slots=bind_axes(union,[axis],axes,for_tick_review=True,tick_mask=ticks)['y']
    assert slots['spine_position']==40
    assert slots['positions']==[58,92,143,194]
    assert slots['spine_recovery']['observed_longitudinal_pixels']>130
    assert len(slots['spine_fragments'])>=8
    # Binding the missing side must not consume the opposite physical axis.
    both=bind_axes(union,[dict(axis,axis_id='left'),dict(axis,side='right',axis_id='right')],axes,
                   for_tick_review=True,tick_mask=ticks)
    assert both['left']['spine_position']==40 and both['right']['spine_position']==250
    assert 'spine_recovery' not in both['right']


def test_frame_edge_requires_narrow_foreground_throughout_the_measured_span():
    axis=declared('y','left')
    for kind in ('empty','interior','one_end','broad'):
        mask=_broken_frame()
        mask[:230,40]=0
        if kind=='interior':
            for y in range(41,226,17):
                mask[y:y+13,77]=255
        elif kind=='one_end':
            mask[41:70,40]=255
        elif kind=='broad':
            for y in range(41,226,17):
                mask[y:y+13,38:44]=255
        slots=bind_axes(mask,[axis],for_tick_review=True)['y']
        assert 'spine_recovery' not in slots


def test_recovery_is_symmetric_on_a_fragmented_bottom_axis():
    mask=np.flipud(_broken_frame().T).copy()
    axis=declared('x','bottom')
    slots=bind_axes(mask,[axis],for_tick_review=True)['x']
    assert slots['spine_position']==259 and 'spine_recovery' in slots
