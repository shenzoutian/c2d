import copy
import json
import numpy as np
import pytest
from PIL import Image, ImageDraw

from scr.cv_measure import extract_geometry, measure, public_evidence
from scr.cv_measure.axis.whole import physical_axes, bind_axes
from ISeg.ISeg_f2d.storage import Archive
from scr.cv_measure.calibration.numeric import calibrate_axis, map_pixel


def axes_mask():
    a=np.zeros((120,120),np.uint8);a[100,20:101]=255;a[20:101,20]=255
    for p in (20,60,100):a[100:105,p]=255;a[p,16:21]=255
    return a


def semantic(kind='scatter',count=1):
    x=dict(axis_id='x',dimension='x',side='bottom',title=None,unit_raw=None,scale_type='linear',increasing_towards='right', tick_labels_order='left_to_right',tick_labels=['0','5','10'],annotations=[],sequence_complete=True)
    y=dict(x,axis_id='y',dimension='y',side='left',increasing_towards='up', tick_labels_order='top_to_bottom',tick_labels=['10','5','0'])
    components=[]
    for i in range(count):
        cid=f'c{i}'
        component=dict(component_id=cid,subseries_id=cid,type=kind,
            provenance=dict(source='iseg',predicted_entry_id='e',group_id='g',child_id=cid),
            color=dict(description=None,rgb_hint=None))
        if kind=='bar':component.update(orientation='vertical',arrangement='simple')
        elif kind=='curve':component['line_style']='unknown'
        else:component['marker']=dict(shape='unknown',filled=None)
        components.append(component)
    return dict(schema_version='f2d.vlm.v7',images_id='fixture.png',image_son_id=None,
        chart_type=dict(types=[kind],other_types=[],complete=True),
        legend=dict(series=[dict(series_id='e',predicted_entry_id='e',components=components)],
            entries=[dict(entry_id='e',text='Series',label_role='series',binding=dict(status='resolved',series_ids=['e']))],complete=True),
        coordinate=dict(axes=[x,y],systems=[dict(coordinate_id='xy',x_axis_id='x',y_axis_id='y')],
            bindings=[dict(component_id=f'c{i}',binding=dict(status='resolved',coordinate_id='xy')) for i in range(count)],complete=True))


def associations(kind='scatter',count=1):
    return [dict(target_id=f'c{i}',child_id=f'c{i}',group_id='g',kind=kind,entry_id='e',
                 series_id='e',component_id=f'c{i}',subseries_id=f'c{i}',coordinate_id='xy',status='resolved',evidence={})
            for i in range(count)]


def make_index(kind='scatter'):
    return dict(format='iseg-f2d-mask.v2',visual_interface='rgb_shape_v1',
        shape=[120,120],parent_semantics='predicted_legend_entry_and_type',children_status='computed',
        coordinate_space='view_pixels',parents=[dict(parent_id='g',entry_id='e',kind=kind,type_score=.9,
        children=[dict(child_id='c0',geometry_mask='data',visible_mask='data',presence_score=.9)])],
        entries=[dict(entry_id='e',box=[0,0,1,1],symbol_mask='axes')],
        axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=[120,120],mask='axes'),
        storage={k:{} for k in ['data','axes','base','value']+[f'{prefix}{i}' for prefix in 'dbv' for i in range(3)]})


def test_actual_mask_to_calibrated_scatter_is_not_rgb_or_internal_geometry(tmp_path):
    index=make_index();m=np.zeros((120,120),np.uint8);m[60,60]=255
    e=extract_geometry(index,tmp_path,masks={'data':m,'axes':axes_mask()})
    out=measure(e,semantic(),associations())
    row=out['components'][0]['rows'][0]
    assert row['x']==pytest.approx(5) and row['y']==pytest.approx(5)
    assert row['measurement_valid'] and not row['released']
    assert out['measurement_valid_count']==1
    assert all(s['evidence_kind']=='derived_geometry' for s in out['coordinate_evidence'].values())


def test_fractional_point_centroid_preserved(tmp_path):
    m=np.zeros((120,120),np.uint8);m[60,60]=64;m[60,61]=192
    e=extract_geometry(make_index(),tmp_path,masks={'data':m,'axes':axes_mask()})
    assert e['instances'][0]['children'][0]['center']==[60.75,60.]


def test_tick_count_not_chosen_from_vlm_labels():
    axes=semantic()['coordinate']['axes'];axes[0]['tick_labels']=['0','10']
    out=bind_axes(axes_mask(),axes)
    assert out['x']['positions']==[20.,60.,100.]
    assert out['x']['status']=='held'


def test_missing_axis_does_not_fall_back_to_image(tmp_path):
    m=np.zeros((120,120),np.uint8);m[60,60]=255
    e=extract_geometry(make_index(),tmp_path,masks={'data':m,'axes':np.zeros_like(m)})
    out=measure(e,semantic(),associations())
    assert not out['components'][0]['rows'][0]['measurement_valid']
    assert out['calibrations']['x']['reason']=='axis_mask_spine_missing'


def test_unresolved_visual_identity_is_not_invented(tmp_path):
    m=np.zeros((120,120),np.uint8);m[60,60]=255
    e=extract_geometry(make_index(),tmp_path,masks={'data':m,'axes':axes_mask()})
    out=measure(e,semantic(),[])
    assert out['components'][0]['reason']=='instance_semantic_binding_unresolved'
    assert out['candidate_count']==0


def test_multiple_axis_names_cannot_reuse_single_physical_axis():
    axes=semantic()['coordinate']['axes'];axes.append(dict(axes[0],axis_id='x2',side='top'))
    out=bind_axes(axes_mask(),axes)
    assert out['x2']['reason']=='axis_mask_physical_axis_reused'


def test_curve_real_gap_retained(tmp_path):
    index=make_index('curve');m=np.zeros((120,120),np.uint8);m[50,25:45]=255;m[50,55:80]=255
    e=extract_geometry(index,tmp_path,masks={'data':m,'axes':axes_mask()})
    child=e['instances'][0]['children'][0]
    assert len(child['segments'])==2
    assert not any(45<=x<55 for x,y in child['points'])
    assert child['quality']['interpolated_point_count']==0


def test_bar_null_category_keeps_later_identity_and_endpoint_masks(tmp_path):
    index=make_index('bar');index['parents'][0]['children']=[];masks={'axes':axes_mask()}
    for i,(x,y) in enumerate([(30,60),(60,70),(90,80)]):
        mask=np.zeros((120,120),np.uint8);mask[y:101,x-3:x+4]=255
        base=np.zeros_like(mask);base[100,x]=255
        value=np.zeros_like(mask);value[y,x]=255
        masks.update({f'd{i}':mask,f'b{i}':base,f'v{i}':value})
        index['parents'][0]['children'].append(dict(child_id=f'c{i}',geometry_mask=f'd{i}',visible_mask=f'd{i}',end_a_mask=f'b{i}',end_b_mask=f'v{i}',presence_score=.9))
    sem=semantic('bar',3);sem['coordinate']['axes'][0].update(scale_type='categorical',tick_labels=['A',None,'C'])
    e=extract_geometry(index,tmp_path,masks=masks)
    out=measure(e,sem,associations('bar',3))
    assert [c['component_id'] for c in out['components']]==['c0','c1','c2']
    assert [c['subseries_id'] for c in out['components']]==['c0','c1','c2']
    assert {c['series_id'] for c in out['components']}=={'e'}
    assert all(len(c['rows'])==1 for c in out['components'])
    rows=[r for c in out['components'] for r in c['rows']]
    assert [r['category_index'] for r in rows]==[0,1,2]
    assert all(r['measurement_valid'] for r in rows)
    assert rows[1]['category'] is None and rows[1]['category_status']=='unreadable'
    assert rows[1]['value']==pytest.approx(3.75)
    assert rows[0]['value']==pytest.approx(5.)
    assert rows[2]['end_b_value']==pytest.approx(2.5)


def test_axis_unreadable_slot_does_not_silently_delete_slot():
    ax=semantic()['coordinate']['axes'][0];ax['tick_labels']=['0',None,'10']
    evidence=bind_axes(axes_mask(),[ax])['x']
    assert calibrate_axis(ax,evidence)['reason']=='unreadable_tick_text'


def test_numeric_slot_contract_mismatch_held_instead_of_polyfit_error():
    ax=semantic()['coordinate']['axes'][0]
    assert calibrate_axis(ax,dict(status='bound',positions=[20,100]))['reason']=='axis_slot_contract_mismatch'


def test_log_overflow_is_unmeasurable_not_nonfinite_output():
    assert map_pixel(dict(status='valid',kind='log',slope=1.,intercept=0.),400.) is None


def test_archive_refuses_outside_path_and_mask_rgb(tmp_path):
    i=make_index();i['storage']={'data':dict(file='../outside.npz',array='x',offset_xy=[0,0],shape=[1,1])}
    with pytest.raises(ValueError,match='escapes archive'):Archive(tmp_path,i)['data']
    with pytest.raises(ValueError,match='uint8_canvas'):extract_geometry(make_index(),tmp_path,masks={'data':np.zeros((120,120,3),np.uint8),'axes':axes_mask()})


def test_geometry_public_form_is_json_without_numpy(tmp_path):
    m=np.zeros((120,120),np.uint8);m[60,60]=255
    evidence=extract_geometry(make_index(),tmp_path,masks={'data':m,'axes':axes_mask()})
    json.dumps(public_evidence(evidence),allow_nan=False)


def test_two_disjoint_caps_use_observed_pixel_cell_edges(tmp_path):
    index = make_index('bar')
    index['parents'][0]['children'][0].update(end_a_mask='base', end_b_mask='value')
    base = np.zeros((120,120), np.uint8)
    end = np.zeros_like(base)
    base[40,60:64] = 255
    end[70,60:64] = 255
    data = np.maximum(base, end)
    evidence = extract_geometry(index, tmp_path, masks=dict(axes=axes_mask(), data=data, base=base, value=end))
    child = evidence['instances'][0]['children'][0]
    assert child['bbox'] == [59.5, 39.5, 63.5, 70.5] and child['foreground_pixels'] == 8
    assert child['orientation_evidence']['orientation'] == 'vertical'


def test_thin_bar_retains_endpoint_measurement_and_uncertain_width(tmp_path):
    index=make_index('bar');index['parents'][0]['children']=[dict(child_id='c0',geometry_mask='data',visible_mask='data',end_a_mask='base',end_b_mask='value',presence_score=.9)]
    m=np.zeros((120,120),np.uint8);m[[40,100],60]=255
    base=np.zeros_like(m);base[100,60]=255;value=np.zeros_like(m);value[40,60]=255
    e=extract_geometry(index,tmp_path,masks={'data':m,'base':base,'value':value,'axes':axes_mask()})
    child=e['instances'][0]['children'][0]
    assert child['coverage_status']=='held' and child['bbox'][2]>child['bbox'][0]
    sem=semantic('bar');sem['coordinate']['axes'][0].update(scale_type='categorical',tick_labels=['A'])
    result=measure(e,sem,associations('bar'))
    row=result['components'][0]['rows'][0]
    assert row['coverage_reason']=='bar_extent_limited_to_one_pixel' and row['measurement_valid']
    assert row['end_b_value']==pytest.approx(7.5)
