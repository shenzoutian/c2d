"""Observed spine fragments must not discard ticks outside the first fragment."""
import numpy as np
from scr.cv_measure.axis.whole import physical_axes,bind_axes


def test_small_spine_holes_keep_all_observed_ticks():
    mask=np.zeros((200,200),np.uint8)
    mask[160,20:181]=255;mask[160,98:101]=0
    for x in (40,80,120,160):mask[161:166,x]=255
    axis=dict(axis_id='x',dimension='x',side='bottom',tick_labels=['1','2','3','4'],sequence_complete=True)
    physical=physical_axes(mask)
    assert len(physical)==1 and len(physical[0]['fragments'])==2
    result=bind_axes(mask,[axis])['x']
    assert result['status']=='bound' and result['positions']==[40.,80.,120.,160.]


def test_parallel_pixels_of_thick_spine_merge_without_merging_other_axes():
    mask=np.zeros((200,200),np.uint8)
    mask[20:181,25]=255;mask[20:181,27]=255
    mask[98:101,25]=0;mask[20:181,175]=255
    for y in (40,80,120,160):mask[y,20:25]=255
    axis=dict(axis_id='y',dimension='y',side='left',tick_labels=['4','3','2','1'],sequence_complete=True)
    physical=physical_axes(mask)
    assert len(physical)==2
    result=bind_axes(mask,[axis],physical)['y']
    assert result['status']=='bound' and result['positions']==[40.,80.,120.,160.]
    assert len(result['spine_fragments'])==3


def test_separate_collinear_spines_are_not_joined_over_large_gaps():
    mask=np.zeros((200,200),np.uint8)
    mask[160,10:80]=255;mask[160,100:180]=255
    assert len(physical_axes(mask))==2


def test_one_pixel_holes_in_tick_strokes_do_not_duplicate_tick_slots():
    mask=np.zeros((200,200),np.uint8)
    mask[160,20:181]=255
    for center in (40,80,120,160):
        mask[161:166,center-1]=255;mask[161:166,center+1]=255
    axis=dict(axis_id='x',dimension='x',side='bottom',tick_labels=['1','2','3','4'],sequence_complete=True)
    result=bind_axes(mask,[axis])['x']
    assert result['status']=='bound' and result['positions']==[40.,80.,120.,160.]
