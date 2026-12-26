"""A tick stroke that survives the mask as a one pixel sliver is still a tick.

Real figures show short ticks cut to a single column beyond the spine by the
hard 0.5 threshold. Requiring two pixels of perpendicular support discarded
observed ticks outright, so the minimum is one pixel; the equality gate between
measured slots and the text inventory still decides whether an axis may publish.
"""
import numpy as np

from scr.cv_measure.axis.whole import MIN_TICK_SUPPORT, bind_axes, physical_axes

PIECES = [(33, 86), (93, 148), (167, 226), (241, 310)]


def spine_with_ticks(ticks, *, tick_columns=(24,), pieces=((33, 300),)):
    """400x200 mask: a two pixel spine plus strokes protruding to its left."""
    mask = np.zeros((400, 200), np.uint8)
    for start, end in pieces:
        mask[start:end + 1, 25:27] = 255
    for row in ticks:
        for column in tick_columns:
            mask[row, column] = 255
    mask[350, 25:176] = 255  # an unrelated bottom axis
    return mask


def declared_axis(labels):
    return dict(axis_id='a1', dimension='y', side='left', scale_type='linear',
                tick_labels=list(labels), sequence_complete=True, unit_raw=None,
                tick_labels_order='top_to_bottom', increasing_towards='up')


def test_the_shipped_minimum_support_is_one_pixel():
    assert MIN_TICK_SUPPORT == 1


def test_a_one_pixel_tick_stroke_is_measured():
    ticks = [40, 120, 200, 280]
    result = bind_axes(spine_with_ticks(ticks), [declared_axis(['4', '3', '2', '1'])])['a1']
    assert result['status'] == 'bound' and result['positions'] == [float(t) for t in ticks]
    assert result['tick_stub_lengths'] == [1.0, 1.0, 1.0, 1.0]
    assert result['minimum_tick_support'] == 1 and result['thin_tick_slot_count'] == 4


def test_a_thicker_stroke_measures_the_same_coordinate():
    ticks = [40, 120, 200, 280]
    thin = bind_axes(spine_with_ticks(ticks), [declared_axis(['4', '3', '2', '1'])])['a1']
    thick = bind_axes(spine_with_ticks(ticks, tick_columns=(22, 23, 24)),
                      [declared_axis(['4', '3', '2', '1'])])['a1']
    assert thin['positions'] == thick['positions'] == [float(t) for t in ticks]
    assert thick['thin_tick_slot_count'] == 0 and thick['tick_stub_lengths'] == [3.0] * 4


def test_thin_slots_still_have_to_match_the_text_inventory():
    ticks = [40, 120, 200]
    result = bind_axes(spine_with_ticks(ticks), [declared_axis(['4', '3', '2', '1'])])['a1']
    assert result['status'] == 'held' and result['reason'] == 'axis_mask_tick_text_inventory_mismatch'
    assert result['tick_count_measured'] == 3 and result['text_slot_count'] == 4


def test_a_spine_without_ticks_measures_nothing():
    result = bind_axes(spine_with_ticks([]), [declared_axis(['2', '1'])])['a1']
    assert result['status'] == 'held' and result['tick_count_measured'] == 0
    assert result['thin_tick_slot_count'] == 0 and result['tick_stub_lengths'] == []


def test_thin_ticks_on_collinear_pieces_are_all_measured():
    ticks = [45, 110, 190, 260]
    mask = spine_with_ticks(ticks, pieces=PIECES)
    ids = [p['physical_axis_id'] for p in sorted(physical_axes(mask), key=lambda p: p['span'][0])
           if p['dimension'] == 'y']
    result = bind_axes(mask, [declared_axis(['4', '3', '2', '1'])])['a1']
    assert result['status'] == 'bound' and result['positions'] == [float(t) for t in ticks]
    assert result['physical_axis_id'] == '+'.join(ids)
    assert result['collinear_gaps'] == [6, 18, 14] and result['thin_tick_slot_count'] == 4
