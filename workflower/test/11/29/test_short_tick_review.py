import json

import numpy as np
from PIL import Image

from scr.cv_measure.axis.short_ticks import short_tick_sides
from scr.cv_measure.axis.whole import bind_axes
from scr.cv_measure.calibration.numeric import calibrate_axis
from scr.route.axis_view import read_coordinates
from scr.vlm.runtime import VLMRuntime


def test_no_rail_marks_flow_through_the_same_review_and_calibration(tmp_path):
    ticks = np.zeros((180, 220), np.uint8)
    ticks[[40, 100], 24:29] = 255
    sides = short_tick_sides(ticks, [28, 20, 196, 160])
    axis = dict(axis_id='y', dimension='y', side='left', title=None, unit_raw=None, scale_type='linear',
                increasing_towards='up', tick_labels_order='top_to_bottom', tick_labels=['6','0'],
                sequence_complete=True, annotations=[])
    assert bind_axes(ticks,[axis],short_tick_sides=sides)['y']['status'] == 'held'
    source = tmp_path/'panel.png'
    Image.fromarray(255-ticks).convert('RGB').save(source)

    class Client:
        max_attempts = 1

        def complete_json(self, path, **kwargs):
            assert path == source
            if kwargs['response_schema_name'] == 'tick_audit':
                assert all(p.is_file() for p in kwargs['additional_image_paths'])
                return dict(status='ok', category_unit=False, missing_source_indices=[],
                            slots={f'slot_{i}':dict(status='anchor', text=text, confidence='high')
                                   for i,text in enumerate(axis['tick_labels'])})
            return dict(status='ok', schema_version='f2d.vlm.v7', images_id='panel.png', image_son_id='p000',
                        coordinate=dict(axes=[axis], systems=[], complete=True))

    geometry = dict(_coordinate_mask=ticks, _tick_mask=ticks, coordinate_mask_key='axis', axes=[],
                    short_tick_sides=sides)
    observed = read_coordinates(VLMRuntime(Client(),model='mock'),source,geometry,
                                dict(types=['curve'],other_types=[],complete=True),tmp_path,
                                images_id='panel.png',image_son_id='p000')
    routed = observed['coordinate']['axes'][0]
    evidence = bind_axes(ticks,[routed],short_tick_sides=sides)['y']
    assert evidence['physical_axis_id'] is None
    assert evidence['positions'] == [40.,100.]
    assert calibrate_axis(routed,evidence)['status'] == 'valid'
    receipt = json.loads((tmp_path/'axis-0-slots.json').read_text())
    assert len(receipt['crop_boxes']) == 2
    assert receipt['geometry']['components'] == evidence['components']
    assert all(ticks[int(y),evidence['reference_normal']] for y in evidence['positions'])


def test_missing_opposite_ambiguous_and_long_marks_are_not_slots():
    ticks = np.zeros((100, 160), np.uint8)
    box = [24, 10, 145, 90]
    ticks[17:21,40] = 255
    ticks[10,30:145] = 255
    assert 'top' not in short_tick_sides(ticks,box)
    ticks[[30,60],135:145] = 255
    assert 'left' not in short_tick_sides(ticks,box)
    ticks[[20,50],22:25] = 255
    ticks[[32,62],27:30] = 255
    assert 'left' not in short_tick_sides(ticks,box)


def test_horizontal_marks_do_not_enter_a_second_axis_on_the_same_side():
    ticks = np.zeros((150,170),np.uint8)
    ticks[108:112,[35,85,130]] = 255
    sides = short_tick_sides(ticks,[10,20,150,111])
    axis = dict(axis_id='x', dimension='x', side='bottom')
    evidence = bind_axes(ticks,[axis],for_tick_review=True,short_tick_sides=sides)['x']
    assert evidence['positions'] == [35.,85.,130.]
    held = bind_axes(ticks,[axis,dict(axis,axis_id='other')],for_tick_review=True,short_tick_sides=sides)
    assert all(row['reason']=='axis_mask_physical_axis_ambiguous' for row in held.values())
