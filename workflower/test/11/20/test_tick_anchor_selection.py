import json
from copy import deepcopy

import numpy as np
from PIL import Image

from scr.cv_measure.axis.whole import physical_axes
from scr.cv_measure.calibration.numeric import calibrate_axis, map_pixel
from scr.route.axis_view import coordinate_view
from scr.route.contracts.semantic import TickAudit
from scr.route.tick_recheck import select_numeric_anchors


def select(readings, scale='linear', annotations=()):
    axis = dict(axis_id='x', dimension='x', scale_type=scale, annotations=list(annotations),
                increasing_towards='right', tick_labels_order='left_to_right')
    slots = [dict(position=px, text=text, status='anchor', confidence=confidence, source_index=None)
             for px,text,confidence in readings]
    initial = dict(status='reviewed', slots=slots, original_labels=[], missing_source_indices=[])
    original = deepcopy(initial)
    routed, receipt = select_numeric_anchors(axis,initial)
    assert initial == original
    TickAudit.model_validate(routed)
    axis.update(tick_audit=routed, tick_labels=[s['text'] for s in routed['slots']])
    calibration = calibrate_axis(axis,dict(status='bound', positions=[s['position'] for s in slots]))
    return routed['slots'], receipt, calibration


def test_confidence_then_pixel_span_and_no_migration():
    slots, receipt, cal = select([(5,'0','medium'),(15,'1','high'),(25,'2','high'),
                                  (35,'3','high'),(45,'4','low')])
    assert receipt['selected_slot_ids'] == ['slot_1','slot_3']
    assert [s['text'] for s in slots] == ['nan','1','nan','3','nan']
    assert slots[2]['status'] == 'unused' and receipt['candidates']['slot_2']['text'] == '2'
    assert np.isclose(map_pixel(cal,25),2)


def test_tied_confidence_rejects_clear_conflict_even_at_widest_endpoint():
    slots, receipt, cal = select([(10,'0','high'),(20,'1','high'),(30,'2','high'),
                                  (40,'3','high'),(50,'9','high')])
    assert receipt['selected_slot_ids'] == ['slot_0','slot_3']
    assert slots[-1]['text'] == 'nan' and np.isclose(map_pixel(cal,50),4)


def test_duplicate_printed_value_requires_unique_higher_confidence():
    slots, _, cal = select([(10,'1','medium'),(12,'1.0','high'),(32,'3','medium')])
    assert [s['text'] for s in slots] == ['nan','1.0','3']
    assert cal['anchor_count'] == 2
    slots, receipt, cal = select([(10,'1','high'),(12,'1.0','high'),(32,'3','medium')])
    assert receipt['selected_slot_ids'] == ['slot_2']
    assert [s['text'] for s in slots] == ['nan','nan','3']
    assert cal['status'] == 'held' and cal['reason'] == 'insufficient_numeric_slots'


def test_log_with_offset_and_single_readable_value():
    slots, receipt, cal = select([(10,'-1','high'),(20,'0','high'),(30,'9','medium')],
                                 'log',['+1'])
    assert receipt['selected_slot_ids'] == ['slot_1','slot_2']
    assert slots[0]['text'] == 'nan' and np.isclose(map_pixel(cal,25),10**.5)
    slots, _, cal = select([(10,'0','high'),(20,'1','low')])
    assert slots[1]['text'] == 'nan' and cal['anchor_count'] == 1 and cal['status'] == 'held'


def test_overlay_tints_independent_enhanced_ticks_and_keeps_axis_texture(tmp_path):
    spine = np.zeros((100,150),np.uint8)
    spine[60:62,10:140] = 255
    ticks = np.zeros_like(spine)
    ticks[52:69,[35,95]] = 255
    combined = np.maximum(spine,ticks)
    pixels = np.full((*spine.shape,3),255,np.uint8)
    pixels[spine>0] = 0
    image = tmp_path/'source.png'
    Image.fromarray(pixels).save(image)
    enhanced, _ = coordinate_view(image,dict(_coordinate_mask=combined,_tick_mask=ticks,
        coordinate_mask_key='combined',tick_part_key='ticks',axes=physical_axes(combined)),tmp_path)
    with Image.open(enhanced) as view:
        assert view.getpixel((65,60)) == (0,0,0)
        assert view.getpixel((35,52)) == (89,232,232)
    receipt = json.loads(enhanced.with_suffix('.json').read_text())
    assert receipt['mask_key'] == 'ticks' and receipt['support_pixels'] == np.count_nonzero(ticks)
