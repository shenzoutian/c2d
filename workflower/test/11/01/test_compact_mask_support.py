"""Exact CPU Mask ROI publication checks; synthetic data, no model inference."""
from copy import deepcopy
from itertools import combinations
import numpy as np
import pytest

from scr.cv_measure.geometry.support import compact_support,union_support,support_coordinates,support_overlap,SupportMask
from scr.route.contracts.semantic import validate
from scr.route.frame_scope import physical_frames,component_frame_conflicts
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


def dense(mask):
    value=np.zeros(mask.shape,dtype=bool);x0,y0,x1,y1=mask.bbox
    value[y0:y1,x0:x1]=mask.pixels
    return value


def frames_fixture(size=120):
    def frame(prefix,bbox):
        x0,y0,x1,y1=bbox
        return [dict(physical_axis_id=prefix+'l',dimension='y',normal=x0,span=[y0,y1]),
            dict(physical_axis_id=prefix+'r',dimension='y',normal=x1,span=[y0,y1]),
            dict(physical_axis_id=prefix+'b',dimension='x',normal=y1,span=[x0,x1])]
    axes=frame('o',(5,5,size-5,size-5))+frame('i',(size*.5,size*.2,size*.8,size*.6))
    semantic=dict(coordinate=dict(systems=[dict(coordinate_id='xy',x_axis_id='x',y_axis_id='y')]))
    slots=dict(x=dict(status='bound',physical_axis_id='ob'),y=dict(status='bound',physical_axis_id='ol'))
    return physical_frames(axes),semantic,slots


@pytest.mark.parametrize('shape',[(1,1),(17,29),(120,120)])
def test_support_owns_only_native_nonzero_bbox_and_preserves_offsets(shape):
    rng=np.random.default_rng(14);mask=rng.integers(0,256,size=shape,dtype=np.uint8)
    mask[:shape[0]//2]=0;mask[:,:shape[1]//2]=0
    value=compact_support(mask)
    assert value.pixels.dtype==bool and value.pixels.base is None and not value.pixels.flags.writeable
    assert np.array_equal(dense(value),mask>0)
    actual=support_coordinates(value);expected=np.nonzero(mask>0)
    assert all(np.array_equal(a,b) for a,b in zip(actual,expected))
    before=dense(value);mask[:]=0
    assert np.array_equal(dense(value),before)
    assert compact_support(value) is value


def test_empty_support_union_and_canvas_guards():
    empty=compact_support(np.zeros((37,51),np.uint8))
    assert empty.bbox==(0,0,0,0) and empty.area==empty.pixels.nbytes==0
    assert union_support([],empty.shape).bbox==empty.bbox
    assert support_overlap(empty,empty)==dict(intersection=0,union=0,iou=0.,intersection_bbox=None)
    with pytest.raises(ValueError):compact_support(np.zeros((3,3,3),np.uint8))
    with pytest.raises(ValueError):union_support([np.zeros((3,3),bool)],(4,4))
    with pytest.raises(ValueError):support_overlap(empty,np.zeros((3,3),bool))


def test_union_and_overlap_match_full_boolean_reference_with_fractional_coverage():
    rng=np.random.default_rng(41);shape=(91,113);masks=[]
    for x,y,w,h in [(5,9,9,16),(8,15,14,18),(90,70,20,15),(0,0,0,0)]:
        mask=np.zeros(shape,np.uint8)
        mask[y:y+h,x:x+w]=rng.choice(np.array([0,1,64,127,255],np.uint8),size=(h,w))
        masks.append(mask)
    union=union_support(iter(masks),shape)
    assert np.array_equal(dense(union),np.logical_or.reduce([m>0 for m in masks]))
    for left,right in combinations(masks,2):
        result=support_overlap(left,right);intersection=(left>0)&(right>0);full_union=(left>0)|(right>0)
        n=int(np.count_nonzero(intersection));u=int(np.count_nonzero(full_union))
        assert result['intersection']==n and result['union']==u and result['iou']==(n/u if u else 0.)
        y,x=np.nonzero(intersection)
        assert result['intersection_bbox']==((int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1) if n else None)


def test_native_frame_counts_are_identical_for_full_and_compact_masks():
    frames,semantic,slots=frames_fixture();component=dict(coordinate_id='xy')
    rng=np.random.default_rng(52)
    for _ in range(12):
        mask=np.zeros((120,120),np.uint8);y=rng.integers(0,120,70);x=rng.integers(0,120,70);mask[y,x]=64
        compact=compact_support(mask)
        assert component_frame_conflicts(component,mask,semantic,slots,frames)==component_frame_conflicts(component,compact,semantic,slots,frames)
        coordinates=support_coordinates(compact)
        assert all(np.array_equal(a,b) for a,b in zip(coordinates,np.nonzero(mask>0)))


def test_128_children_on_1536_canvas_store_1152_bytes_and_keep_exact_pairwise_iou():
    shape=(1536,1536);native=np.zeros(shape,np.uint8);supports=[];reference=[]
    for n in range(128):
        # Duplicate some supports so the disjoint shortcut cannot mask IoU errors.
        position=n if n%17 else max(0,n-1)
        x=10+(position%16)*90;y=10+(position//16)*170
        native.fill(0);native[y:y+3,x:x+3]=64
        support=compact_support(native);supports.append(support)
        reference.append(frozenset((yy,xx) for yy in range(y,y+3) for xx in range(x,x+3)))
    assert sum(s.pixels.nbytes for s in supports)==1152
    assert 128*np.prod(shape)==301989888
    assert all(s.pixels.base is None for s in supports)
    for i,j in combinations(range(128),2):
        intersection=len(reference[i]&reference[j]);union=len(reference[i]|reference[j])
        result=support_overlap(supports[i],supports[j])
        assert result['intersection']==intersection and result['union']==union and result['iou']==intersection/union
    # One dense reference at a time: the test itself does not allocate 128 full canvases.
    frames,semantic,slots=frames_fixture(1536)
    for support in supports:
        assert component_frame_conflicts({'coordinate_id':'xy'},support,semantic,slots,frames)==component_frame_conflicts(
            {'coordinate_id':'xy'},dense(support),semantic,slots,frames)


def publication_fixture(masks,*,kind='bar',categories=None):
    count=len(masks);categories=categories or [1]*count
    axis=dict(axis_id='x',dimension='x',side='bottom',title=None,unit_raw=None,scale_type='categorical',increasing_towards='unknown', tick_labels_order='left_to_right',
        tick_labels=['A','B','C'],sequence_complete=True,annotations=[])
    semantic=dict(schema_version='f2d.vlm.v7',images_id='fixture.png',image_son_id=None,
        chart_type=dict(types=[kind],other_types=[],complete=True),
        legend=dict(entries=[dict(entry_id='e',text='Group',label_role='series',binding=dict(status='resolved',series_ids=['e']))],
            series=[dict(series_id='e',predicted_entry_id='e',components=[])],complete=True),
        coordinate=dict(axes=[axis,dict(axis,axis_id='y',dimension='y',side='left',scale_type='linear',increasing_towards='up', tick_labels_order='top_to_bottom',tick_labels=['10','5','0'])],
            systems=[dict(coordinate_id='xy',x_axis_id='x',y_axis_id='y')],bindings=[],complete=True))
    relations=[];components=[]
    for i in range(count):
        cid=f'child{i}';key=f'mask{i}'
        spec=dict(type=kind,component_id=cid,subseries_id=cid,
            provenance=dict(source='iseg',predicted_entry_id='e',group_id='g',child_id=cid),color=dict(description=None,rgb_hint=None))
        if kind=='bar':spec.update(orientation='vertical',arrangement='unknown')
        elif kind=='curve':spec['line_style']='unknown'
        else:spec['marker']=dict(shape='unknown',filled=None)
        semantic['legend']['series'][0]['components'].append(spec)
        semantic['coordinate']['bindings'].append(dict(component_id=cid,binding=dict(status='resolved',coordinate_id='xy')))
        relation=dict(target_id=cid,child_id=cid,group_id='g',kind=kind,entry_id='e',series_id='e',
            component_id=cid,subseries_id=cid,coordinate_id='xy',status='resolved',evidence={})
        relations.append(relation)
        row={k:v for k,v in relation.items() if k not in ('status','evidence','kind')}
        row.update(measurement_valid=True,mask_keys=[key],orientation='vertical',category_index=categories[i],category='B')
        components.append(dict(instance_id=cid,group_id='g',kind=kind,series_id='e',component_id=cid,subseries_id=cid,
            coordinate_id='xy',child_ids=[cid],target_ids=[cid],mask_keys=[key],entry_ids=['e'],rows=[row],diagnostics=[],
            geometry=dict(children=[dict(child_id=cid,mask_key=key)]),calibrations={}))
    validate('semantic_record',semantic)
    return dict(components=components),semantic,relations,{c['instance_id']:mask for c,mask in zip(components,masks)}


def rectangle(x0,y0,x1,y1):
    mask=np.zeros((120,120),np.uint8);mask[y0:y1,x0:x1]=64
    return mask


def publish_fixture(fixture,*,compact=False):
    measurement,semantic,relations,masks=fixture
    if compact:masks={key:compact_support(mask) for key,mask in masks.items()}
    return publish(measurement,semantic,relations,masks=masks)


def test_publication_full_boolean_and_roi_outputs_are_exactly_equal():
    fixture=publication_fixture([rectangle(20,30,28,90),rectangle(21,32,29,91),rectangle(70,30,78,90)])
    original=deepcopy(fixture[:3])
    assert publish_fixture(fixture)==publish_fixture(fixture,compact=True)
    assert fixture[:3]==original


def test_same_series_same_category_overlap_flags_both_children_including_flagged_peer():
    fixture=publication_fixture([rectangle(20,30,28,90),rectangle(21,32,29,91)])
    fixture[0]['components'][1]['release_reasons']=['already_held_for_other_evidence']
    result=publish_fixture(fixture,compact=True)
    assert result['candidate_count']==2 and result['released_count']==2
    for component in result['components']:
        assert 'bar_same_series_category_mask_overlap' in component['quality_warnings']
        proof=next(c for c in component['identity_conflicts'] if c.get('code')=='bar_same_series_category_mask_overlap')
        assert proof['mask_iou']>.1 and proof['iou_threshold']==.1 and proof['iou_comparison']=='>'
        assert proof['minimum_intersection_span_pixels']==2 and proof['intersection_span_pixels']['x']>=2
        assert proof['shared_categories']==[dict(axis_id='x',category_index=1)]
        assert component['rows'][0]['measurement_valid'] is True and component['rows'][0]['released'] is True


@pytest.mark.parametrize('masks,categories',[
    ([rectangle(20,30,28,61),rectangle(20,60,28,91)],[1,1]),
    ([rectangle(20,30,28,90),rectangle(27,30,35,90)],[1,1]),
    ([rectangle(20,30,28,90),rectangle(40,30,48,90)],[1,1]),
    ([rectangle(20,30,28,90),rectangle(21,32,29,91)],[0,1]),
])
def test_shared_one_pixel_boundary_disjoint_bodies_or_different_slots_keep_independent_children(masks,categories):
    result=publish_fixture(publication_fixture(masks,categories=categories),compact=True)
    assert result['released_count']==2 and result['candidate_count']==2
    assert all('bar_same_series_category_mask_overlap' not in c['release_reasons'] for c in result['components'])


def test_bar_overlap_rule_does_not_lower_curve_identity_iou_threshold():
    masks=[rectangle(20,30,28,90),rectangle(21,32,29,91)]
    assert .1<support_overlap(*masks)['iou']<.9
    result=publish_fixture(publication_fixture(masks,kind='curve'),compact=True)
    assert result['released_count']==2


def test_production_measure_artifacts_passes_only_compact_support_for_128_children(tmp_path,monkeypatch):
    import scr.route.pipeline as pipeline
    import scr.cv_measure as measurement_module
    from ISeg.ISeg_f2d import storage as archive_module
    measured,semantic,relations,_=publication_fixture([None]*128,kind='scatter')
    index=dict(shape=[1536,1536],parents=[dict(parent_id='g',kind='scatter',children=[
        dict(child_id=f'child{i}',geometry_mask=f'mask{i}',visible_mask=f'mask{i}') for i in range(128)])])
    requested=[];captured={}
    class NativeArchive:
        def __init__(self,*args):pass
        def __getitem__(self,key):
            requested.append(key);number=int(key.removeprefix('mask'))
            mask=np.zeros((1536,1536),np.uint8);x=10+(number%16)*90;y=10+(number//16)*170
            mask[y:y+3,x:x+3]=64
            return mask
        def close(self):pass
    def capture_publish(*args,**kwargs):
        masks=kwargs['masks'];captured.update(masks)
        assert all(isinstance(value,SupportMask) for value in masks.values())
        assert sum(value.pixels.nbytes for value in masks.values())==1152
        return publish(*args,**kwargs)
    monkeypatch.setattr(archive_module,'Archive',NativeArchive)
    monkeypatch.setattr(pipeline,'associate',lambda *args,**kwargs:relations)
    monkeypatch.setattr(measurement_module,'measure',lambda *args,**kwargs:deepcopy(measured))
    monkeypatch.setattr(pipeline,'publish',capture_publish)
    result=pipeline.measure_artifacts(index,tmp_path,semantic,{},tmp_path/'output',geometry=dict(axes=[]))
    assert len(captured)==128 and len(requested)==128 and result['released_count']==128


def test_overlapping_bars_from_different_series_do_not_use_same_series_gate():
    fixture=publication_fixture([rectangle(20,30,28,90),rectangle(21,32,29,91)])
    measurement,semantic,relations,_=fixture
    spec=semantic['legend']['series'][0]['components'].pop()
    spec['provenance'].update(predicted_entry_id='e2',group_id='g2')
    semantic['legend']['series'].append(dict(series_id='e2',predicted_entry_id='e2',components=[spec]))
    semantic['legend']['entries'].append(dict(entry_id='e2',text='Other group',label_role='series',binding=dict(status='resolved',series_ids=['e2'])))
    relations[1].update(entry_id='e2',series_id='e2',group_id='g2')
    measurement['components'][1].update(series_id='e2',group_id='g2',entry_ids=['e2'])
    measurement['components'][1]['rows'][0].update(entry_id='e2',series_id='e2',group_id='g2')
    validate('semantic_record',semantic)
    result=publish_fixture(fixture,compact=True)
    assert result['released_count']==2
