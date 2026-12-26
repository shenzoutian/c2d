"""Whole axis contains major and minor ticks; text supplies no geometry."""
import numpy as np
from scr.cv_measure.axis.whole import tick_slots


def observed(labels):
    mask=np.zeros((200,200),np.uint8);mask[160,20:181]=255
    for x in (20,100,180):mask[161:167,x]=255
    for x in (60,140):mask[161:164,x]=255
    axis=dict(axis_id='x',dimension='x',side='bottom',tick_labels=labels,sequence_complete=True)
    physical=dict(physical_axis_id='x-0',normal_band=[160,161],normal=160.,span=[20,180])
    return mask,axis,physical


def test_major_minor_inventory_is_inferred_without_text_count():
    result=tick_slots(*observed(['0','5','10']))
    assert result['status']=='bound'
    assert result['positions']==[20.,100.,180.]
    assert result['all_tick_positions']==[20.,60.,100.,140.,180.]
    assert result['label_slot_policy']=='distinct_longer_stub_population'
    assert result['evidence_kind']=='derived_geometry'


def test_text_count_never_selects_top_k_ticks():
    result=tick_slots(*observed(['0','10']))
    assert result['status']=='held' and result['positions']==[20.,100.,180.]
    mask,axis,physical=observed(['0','5','10'])
    for x in (60,140):mask[161:167,x]=255
    result=tick_slots(mask,axis,physical)
    assert result['status']=='held' and len(result['positions'])==5


def test_one_damaged_short_tick_is_not_a_minor_population():
    mask,axis,physical=observed(['0','1','2','3','4'])
    for x in (60,140):mask[161:167,x]=255
    mask[163:167,100]=0
    result=tick_slots(mask,axis,physical)
    assert result['status']=='bound'
    assert result['positions']==[20.,60.,100.,140.,180.]
    assert result['label_slot_policy']=='single_observed_length_population'


def test_review_includes_minor_slots_before_selecting_anchors():
    result=tick_slots(*observed(['0','5','10']),for_tick_review=True)
    assert result['positions']==result['all_tick_positions']==[20.,60.,100.,140.,180.]
    assert result['label_slot_policy']=='all_measured_slots_for_vlm_review'
