import json

import numpy as np
from PIL import Image

from scr.cv_measure.axis.whole import bind_axes, physical_axes
from scr.cv_measure.calibration.numeric import calibrate_axis
from scr.route.axis_view import coordinate_view


def test_missing_middle_tick_keeps_original_neighbor_coordinates(tmp_path):
    rgb = np.full((300, 240, 3), 255, dtype=np.uint8)
    rgb[150, 25:31] = 0  # Printed tick survives in RGB only.
    source = tmp_path/'source.png'
    Image.fromarray(rgb).save(source)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[30:271, 30:32] = 255
    for y in (50, 100, 200, 250):
        mask[y, 25:30] = 255
    view, lines = coordinate_view(source, dict(_coordinate_mask=mask, axes=physical_axes(mask),
        coordinate_mask_key='axis'), tmp_path)
    receipt = json.loads(view.with_suffix('.json').read_text())
    assert lines == receipt['lines']
    assert [line['positions'] for line in receipt['lines'].values()] == [[50, 100, 200, 250]]
    with Image.open(view) as overlay:
        assert overlay.getpixel((27,150)) == (0,0,0)
    axis = dict(axis_id='y', dimension='y', side='left', tick_labels=['5','4','2','1'],
        sequence_complete=True, tick_labels_order='top_to_bottom', scale_type='linear',
        increasing_towards='up', annotations=[])
    result = calibrate_axis(axis, bind_axes(mask,[axis])['y'])
    assert result['status'] == 'valid'
    assert np.isclose(result['slope'], -.02)
    axis['tick_labels'].insert(2,'3')
    assert bind_axes(mask,[axis])['y']['status'] == 'held'


def test_audit_reviews_equal_counts_skips_missing_keeps_extra_slot(tmp_path):
    from scr.route.axis_view import read_coordinates
    from scr.vlm.runtime import VLMRuntime

    mask = np.zeros((300,240),np.uint8)
    mask[30:270,80:82] = 255
    mask[[50,100,200],76:80] = 255
    source=tmp_path/'rgb.png'
    Image.fromarray(np.zeros((300,240,3),np.uint8)).save(source)
    class Client:
        max_attempts=1
        def complete_json(self,path,**kwargs):
            if kwargs['response_schema_name']=='tick_audit':
                assert path==source and kwargs['additional_image_paths'][0].is_file()
                return dict(status='ok',category_unit=False,missing_source_indices=[1],
                    slots=dict(slot_0=dict(status='anchor',text='4',confidence='high'),
                               slot_1=dict(status='extra',text='nan',confidence='high'),
                               slot_2=dict(status='anchor',text='1',confidence='high')))
            assert path==source
            axis=dict(axis_id='a1',dimension='y',side='left',title=None,unit_raw=None,
                      scale_type='linear',increasing_towards='up',tick_labels_order='top_to_bottom',
                      tick_labels=['4','3','1'],sequence_complete=True,annotations=[])
            return dict(status='ok',schema_version='f2d.vlm.v7',images_id='rgb.png',image_son_id='p000',
                        coordinate=dict(axes=[axis],systems=[],complete=True))
    vlm=VLMRuntime(Client(),model='mock')
    routed=read_coordinates(vlm,source,dict(_coordinate_mask=mask,axes=physical_axes(mask),coordinate_mask_key='axis'),
        dict(types=['curve'],other_types=[],complete=True),tmp_path,images_id='rgb.png',image_son_id='p000')
    raw=json.loads((tmp_path/'coordinate_original.json').read_text())
    assert raw['coordinate']['axes'][0]['tick_labels']==['4','3','1']
    axis=routed['coordinate']['axes'][0]
    assert axis['tick_labels']==['4','nan','1']
    assert [s['position'] for s in axis['tick_audit']['slots']]==[50,100,200]
    assert axis['tick_audit']['missing_source_indices']==[1]


def test_adjacent_false_tick_has_its_own_registered_crop_and_locator(tmp_path):
    from scr.route.axis_view import _slot_crops

    rgb=np.full((110,180,3),255,dtype=np.uint8)
    # One actual printed stroke at row 52, no printed stroke at row 58.
    rgb[52,98:105]=0
    source=tmp_path/'source.png'
    Image.fromarray(rgb).save(source)
    mask=np.zeros(rgb.shape[:2],dtype=np.uint8)
    mask[[52,58],98:105]=255
    sheet=tmp_path/'sheet.png'
    boxes=_slot_crops(source,mask,dict(dimension='y',side='left'),
                      dict(positions=[52.,58.],spine_position=105),sheet)
    assert boxes[1][1]-boxes[0][1]==6
    with Image.open(sheet) as image:
        w=boxes[0][2]-boxes[0][0]
        assert image.width == 2*(w+8)
        for i,box in enumerate(boxes):
            x0=i*(w+8)+2
            centre_y=(52,58)[i]-box[1]
            cx=105-box[0]
            assert image.getpixel((x0+cx+4,18+centre_y))==(200,0,81)
            # The target stroke is dark in the true slot and white in the
            # extra slot beneath the same translucent cyan mask.
            expected=(0,143,143) if i==0 else (89,232,232)
            assert image.getpixel((x0+cx-3,18+centre_y))==expected


def test_only_tick_strokes_extend_along_their_length():
    from ISeg.ISeg_f2d.ticks import extend_tick_part
    raw = np.zeros((48, 48), np.uint8)
    raw[8,10:16] = raw[20:26,32] = raw[40,40] = 255
    extended = extend_tick_part(raw)
    expected = raw.copy()
    expected[8,6:20] = expected[16:30,32] = 255
    assert np.array_equal(extended,expected)
    assert np.count_nonzero(raw)==13


def test_extension_follows_diagonal_and_preserves_isotropic_support():
    from ISeg.ISeg_f2d.ticks import extend_tick_part
    ticks = np.zeros((32, 32), np.uint8)
    ticks[np.arange(10,16), np.arange(12,18)] = 255
    ticks[25:27,2:4] = 255
    expected = ticks.copy()
    expected[np.arange(7,19), np.arange(9,21)] = 255
    assert np.array_equal(extend_tick_part(ticks), expected)

def test_independent_ticks_survive_fragmented_spine_and_exclude_axis_roughness():
    combined=np.zeros((180,240),np.uint8)
    combined[119:121,120:220]=255
    combined[115:120,155]=255  # union/spine artefact with no corresponding tick.
    ticks=np.zeros_like(combined)
    ticks[116:127, [30,80,140,200]]=255
    ticks[123,40:66]=255  # perpendicular axis tick nearby, parallel to x.
    axis=dict(axis_id='x',dimension='x',side='bottom')
    slots=bind_axes(np.maximum(combined,ticks),[axis],for_tick_review=True,tick_mask=ticks)['x']
    assert slots['positions']==[30,80,140,200]
    assert slots['tick_localization']=='extended_independent_tick_mask'
    spine=combined.copy()
    spine[:119]=0
    empty=bind_axes(spine,[axis],for_tick_review=True,tick_mask=np.zeros_like(ticks))['x']
    assert empty['positions']==[] and empty['reason']=='no_predicted_tick_slots'


def test_textual_title_annotation_does_not_consume_a_numeric_transformation():
    from scr.cv_measure.calibration.numeric import annotation_transform

    axis=dict(title='Main response',unit_raw=None,annotations=['Transmittance (a.u.)','Wavelength (nm)','×10³','+2'])
    assert annotation_transform(axis)==((1000.,2.),None)
    axis['annotations']=['Wavelength (×10³)']
    assert annotation_transform(axis)==(None,'uninterpreted_axis_annotation')

def test_sparse_tick_head_routes_real_spine_protrusions_through_review():
    union=np.zeros((180,240),np.uint8)
    union[120,30:222]=255
    union[119:129,[70,140,190]]=255
    isolated=np.zeros_like(union)
    isolated[117:127,70]=255
    axis=dict(axis_id='x',dimension='x',side='bottom',tick_labels=[])
    review=bind_axes(union,[axis],for_tick_review=True,tick_mask=isolated)['x']
    assert review['positions']==[70,140,190]
    assert review['tick_slot_sources']==['extended_independent_tick_mask',
        'combined_mask_spine_protrusion','combined_mask_spine_protrusion']
    # The measurement call uses the identical candidates that the VLM saw.
    audited=dict(axis,tick_audit=dict(status='reviewed'))
    assert bind_axes(union,[audited],tick_mask=isolated)['x']['positions']==review['positions']
    assert bind_axes(union,[axis],tick_mask=isolated)['x']['positions']==[70]
