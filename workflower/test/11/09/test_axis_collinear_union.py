"""One declared axis scans every collinear piece of its line, not one fragment.

The physical inventory still reports separate pieces: an unlabelled mask cannot
prove that two collinear lines are one spine. The declared axis is the evidence
that names the side, so the binding unions the pieces on that line, records the
gaps it bridged, and measures across the whole axis.
"""
import numpy as np

from scr.cv_measure.axis.whole import COLLINEAR_NORMAL_TOLERANCE, bind_axes, physical_axes

PIECES = [(33, 86), (93, 148), (167, 226), (241, 310)]  # a left spine broken by 6/18/14 px gaps


def broken_left_spine(ticks, *, second_spine=False, pieces=PIECES):
    """A 400x200 mask: collinear left-spine pieces plus an unrelated bottom axis."""
    mask = np.zeros((400, 200), np.uint8)
    for start, end in pieces:
        mask[start:end + 1, 25] = 255
    for row in ticks:
        mask[row, 20:25] = 255
    mask[350, 25:176] = 255
    if second_spine:
        mask[33:311, 60] = 255
    return mask


def left_pieces(mask):
    return sorted((p for p in physical_axes(mask) if p['dimension'] == 'y' and p['normal'] < 40),
                  key=lambda p: p['span'][0])


def declared_axis(labels, dimension='y', side='left'):
    return dict(axis_id='a1', dimension=dimension, side=side, scale_type='linear',
                tick_labels=list(labels), sequence_complete=True, unit_raw=None,
                tick_labels_order='top_to_bottom' if dimension == 'y' else 'left_to_right',
                increasing_towards='up' if dimension == 'y' else 'right')


def test_the_inventory_keeps_collinear_pieces_separate():
    assert [p['span'] for p in left_pieces(broken_left_spine([]))] == [list(span) for span in PIECES]


def test_one_declared_axis_measures_across_every_piece_of_its_line():
    ticks = [45, 70, 110, 190, 260, 290]
    mask = broken_left_spine(ticks)
    ids = [p['physical_axis_id'] for p in left_pieces(mask)]
    result = bind_axes(mask, [declared_axis(['6', '5', '4', '3', '2', '1'])])['a1']
    assert result['status'] == 'bound' and result['positions'] == [float(t) for t in ticks]
    assert result['physical_axis_id'] == '+'.join(ids)
    assert result['collinear_pieces'] == ids and result['collinear_gaps'] == [6, 18, 14]
    assert result['spine_span'] == [PIECES[0][0], PIECES[-1][1]]
    # Every tick comes from the union, so the axis is no longer limited to the
    # first fragment's 54 px.
    assert max(result['positions']) > PIECES[0][1]


def test_a_piece_on_another_line_is_never_scanned_with_it():
    mask = broken_left_spine([45, 110, 190, 260], second_spine=True)
    result = bind_axes(mask, [declared_axis(['4', '3', '2', '1'])])['a1']
    side_piece = [p for p in physical_axes(mask) if p['dimension'] == 'y' and p['normal'] > 40]
    assert len(side_piece) == 1 and side_piece[0]['physical_axis_id'] not in result['collinear_pieces']
    assert result['status'] == 'bound' and result['positions'] == [45.0, 110.0, 190.0, 260.0]


def test_collinearity_tolerance_is_two_pixels_of_the_same_line():
    mask = np.zeros((400, 200), np.uint8)
    mask[33:86, 25] = 255
    mask[93:148, 25 + COLLINEAR_NORMAL_TOLERANCE] = 255
    mask[93:148, 25 + COLLINEAR_NORMAL_TOLERANCE + 3] = 255
    pairs = sorted((p['normal'], p['physical_axis_id']) for p in physical_axes(mask) if p['dimension'] == 'y')
    result = bind_axes(mask, [declared_axis(['2', '1'])])['a1']
    assert len(pairs) == 3
    assert result['collinear_pieces'] == [pairs[0][1], pairs[1][1]] and pairs[2][1] not in result['collinear_pieces']


def test_an_unbroken_spine_declares_no_union():
    result = bind_axes(broken_left_spine([45], pieces=[(33, 200)]), [declared_axis(['1'])])['a1']
    assert result['status'] == 'bound' and result['collinear_pieces'] is None and result['collinear_gaps'] is None
