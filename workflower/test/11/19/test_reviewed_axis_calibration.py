import numpy as np
import pytest

from scr.cv_measure.axis.whole import bind_axes
from scr.cv_measure.calibration.numeric import calibrate_axis, map_pixel


def observed(scale='linear'):
    categorical = scale == 'categorical'
    source = ['A','B','C'] if categorical else ['0','1','2']
    slots = [
        dict(position=20., status='anchor', text=source[0], source_index=0),
        dict(position=30., status='extra', text='nan', source_index=None),
        dict(position=60., status='anchor', text=source[2], source_index=2),
    ]
    return dict(axis_id='x',dimension='x',side='bottom',annotations=[],scale_type=scale,
                increasing_towards='right',tick_labels_order='left_to_right',sequence_complete=True,
                tick_labels=source if categorical else [s['text'] for s in slots],
                tick_audit=dict(status='reviewed',slots=slots,original_labels=source,missing_source_indices=[1]))


def bind(axis):
    mask=np.zeros((100,100),np.uint8)
    mask[70:72,10:90]=255
    mask[72:75,[20,30,60]]=255
    return bind_axes(mask,[axis])['x']


def test_extra_slot_and_missing_printed_label_do_not_shift_numeric_anchors():
    axis=observed()
    axis['increasing_towards']='unknown'
    cal=calibrate_axis(axis,bind(axis))
    assert cal['status']=='valid' and cal['anchor_count']==2
    assert cal['ignored_slot_count']==1 and map_pixel(cal,40)==pytest.approx(1)


def test_category_keeps_source_ordinals_and_does_not_bind_extra_slot():
    axis=observed('categorical')
    cal=calibrate_axis(axis,bind(axis))
    assert [(s['index'],s['text'],s['pixel']) for s in cal['slots']]==[(0,'A',20.),(2,'C',60.)]
    assert map_pixel(cal,30) is None


def test_reject_stale_positions_failed_review_and_single_numeric_anchor():
    axis=observed()
    evidence=bind(axis)
    axis['tick_audit']['slots'][1]['position']=31.
    assert calibrate_axis(axis,evidence)['reason']=='axis_slot_contract_mismatch'
    axis=observed()
    axis['tick_audit']['slots'][0].update(status='uncertain',text='nan',source_index=None)
    axis['tick_labels'][0]='nan'
    assert calibrate_axis(axis,bind(axis))['reason']=='insufficient_numeric_slots'
    axis['tick_audit']['status']='failed'
    assert calibrate_axis(axis,bind(axis))['reason']=='axis_tick_review_failed'
