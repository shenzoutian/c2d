"""CPU-only nested-frame safety; synthetic cases are not model-quality claims."""
from copy import deepcopy
import numpy as np

from scr.route.frame_scope import physical_frames, component_frame_conflicts
from scr.route.publication import publish as _publish


def publish(measurement, *args, **kwargs):
    """State this test's gate evidence explicitly instead of defaulting it away.

    publish() requires every evidence input because each one gates a blocking
    check. A test that supplies none says so here, and the measurement's own
    coordinate_evidence is reused when it has one; gate_coverage records it.
    """
    for name, empty in (('scope', None), ('masks', None), ('axis_inventory', []),
                        ('coordinate_evidence', measurement.get('coordinate_evidence') or {})):
        if kwargs.get(name) is None:
            kwargs[name] = empty
    return _publish(measurement, *args, **kwargs)
from scr.cv_measure import measure
from test_child_measurement import evidence, semantic, relation


def rectangle(prefix,bbox,closed=True):
    x0,y0,x1,y1=bbox
    axes=[dict(physical_axis_id=prefix+'l',dimension='y',normal=x0,span=[y0,y1]),
          dict(physical_axis_id=prefix+'r',dimension='y',normal=x1,span=[y0,y1])]
    if closed:axes.append(dict(physical_axis_id=prefix+'b',dimension='x',normal=y1,span=[x0,x1]))
    return axes


def fixture(inside=True,outside=True):
    axes=rectangle('o',(10,10,110,110))+rectangle('i',(65,20,100,60))
    mask=np.zeros((120,120),np.uint8)
    if inside:mask[30,75]=64
    if outside:mask[90,40]=255
    sem={'coordinate':{'systems':[dict(coordinate_id='xy',x_axis_id='x',y_axis_id='y')]}}
    slots={'x':dict(status='bound',physical_axis_id='ob'),'y':dict(status='bound',physical_axis_id='ol')}
    return axes,mask,sem,slots


def conflicts(axes,mask,sem,slots):
    return component_frame_conflicts({'coordinate_id':'xy'},mask,sem,slots,physical_frames(axes))


def test_mixed_frame_geometry_is_held_without_pixel_changes():
    axes,mask,sem,slots=fixture();before=mask.copy()
    out=conflicts(axes,mask,sem,slots)
    assert len(out)==1 and out[0]['code']=='component_geometry_crosses_independent_frames'
    assert out[0]['inner_interior_support_pixels']==out[0]['outer_exclusive_support_pixels']==1
    assert out[0]['inner_frame']['bbox']==[65,20,100,60]
    assert out[0]['inner_frame']['physical_axis_ids']==['ib','il','ir']
    assert out[0]['closure_tolerance_px']==2
    assert np.array_equal(mask,before)


def test_geometry_entirely_inside_foreign_inset_has_distinct_reason():
    out=conflicts(*fixture(outside=False))
    assert out[0]['code']=='component_geometry_inside_unassigned_frame'
    assert out[0]['outer_exclusive_support_pixels']==0


def test_single_frame_and_component_outside_inset_remain_unchanged():
    axes,mask,sem,slots=fixture()
    assert conflicts(axes[:3],mask,sem,slots)==[]
    assert conflicts(*fixture(inside=False))==[]


def test_unclosed_parallel_noise_does_not_invent_inset():
    axes,mask,sem,slots=fixture()
    axes=axes[:3]+rectangle('noise',(65,20,100,60),closed=False)
    assert len(physical_frames(axes))==1
    assert conflicts(axes,mask,sem,slots)==[]


def test_shared_frame_dual_axes_are_not_independent_regions():
    axes,mask,sem,slots=fixture();axes=axes[:3]+rectangle('twin',(10,10,110,110))
    sem['coordinate']['systems'].append(dict(coordinate_id='dual',x_axis_id='x',y_axis_id='y2'))
    slots['y2']=dict(status='bound',physical_axis_id='twinr')
    frames=physical_frames(axes)
    assert len(frames)==1
    assert component_frame_conflicts({'coordinate_id':'dual'},mask,sem,slots,frames)==[]
    assert conflicts(axes,mask,sem,slots)==[]


def test_tolerance_band_alone_does_not_claim_inner_data():
    axes,mask,sem,slots=fixture(inside=False)
    mask[20:22,70]=255
    assert conflicts(axes,mask,sem,slots)==[]


def test_inset_assigned_geometry_is_allowed_until_it_crosses_outer_area():
    axes,mask,sem,slots=fixture(outside=False)
    slots['x']['physical_axis_id']='ib';slots['y']['physical_axis_id']='il'
    assert conflicts(axes,mask,sem,slots)==[]
    mask[90,40]=255
    assert conflicts(axes,mask,sem,slots)[0]['code']=='component_geometry_crosses_independent_frames'


def test_frame_evidence_reaches_the_live_publication_boundary(tmp_path):
    """The real publish() with masks and axis inventory live, not the wrapper."""
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(70,40),(40,70)])
    associations=[relation('child0'),relation('child1')]
    measured=measure(ev,sem,associations)
    axes=rectangle('outer',(20,20,100,100))
    axes[0]['physical_axis_id']=measured['coordinate_evidence']['y']['physical_axis_id']
    axes[2]['physical_axis_id']=measured['coordinate_evidence']['x']['physical_axis_id']
    axes+=rectangle('inset',(60,25,90,55))
    masks={}
    for component in measured['components']:
        mask=np.zeros((120,120),np.uint8)
        if component['component_id']=='child0':mask[40,70:72]=[64,192]
        else:mask[70,40:42]=[64,192]
        masks[component['instance_id']]=mask
    out=_publish(measured,sem,associations,scope=None,masks=masks,axis_inventory=axes,
                 coordinate_evidence=measured['coordinate_evidence'])
    assert out['released_count']==2 and out['candidate_count']==2
    assert out['components'][0]['quality_warnings']==['component_geometry_inside_unassigned_frame']
    assert out['gate_coverage']['scope'] is False
    assert out['gate_coverage']['not_assessed']==['scope']
    assert all(out['gate_coverage'][name] for name in ('masks','axis_inventory','coordinate_evidence'))


def test_publication_marks_only_geometry_affected_component(tmp_path,monkeypatch):
    from PIL import Image
    def forbidden(*args,**kwargs):raise AssertionError('No RGB access is allowed')
    monkeypatch.setattr(Image,'open',forbidden)
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(70,40),(40,70)])
    associations=[relation('child0'),relation('child1')]
    measured=measure(ev,sem,associations);before=deepcopy(measured)
    # Supply a closed-frame inventory. The shared fixture has only an open L
    # whose endpoint ticks extend the spans; that alone cannot prove a frame.
    axes=rectangle('outer',(20,20,100,100))
    axes[0]['physical_axis_id']=measured['coordinate_evidence']['y']['physical_axis_id']
    axes[2]['physical_axis_id']=measured['coordinate_evidence']['x']['physical_axis_id']
    axes+=rectangle('inset',(60,25,90,55))
    masks={}
    for component in measured['components']:
        mask=np.zeros((120,120),np.uint8)
        if component['component_id']=='child0':mask[40,70:72]=[64,192]
        else:mask[70,40:42]=[64,192]
        masks[component['instance_id']]=mask
    out=publish(measured,sem,associations,masks=masks,axis_inventory=axes)
    assert out['released_count']==2 and out['candidate_count']==2
    assert out['components'][0]['quality_warnings']==['component_geometry_inside_unassigned_frame']
    assert out['components'][1]['status']=='released'
    assert out['components'][0]['rows'][0]['measurement_valid'] is True
    assert out['components'][0]['rows'][0]['released'] is True
    assert measured==before
