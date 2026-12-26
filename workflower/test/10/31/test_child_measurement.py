"""CPU-only V5 physical-child contracts, independent of VLM/model quality."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from scr.cv_measure import extract_geometry, measure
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
from scr.route.legend_binding import FORMAT
from scr.route.reporting import _rows, _snapshot_matching


def axis_mask():
    a=np.zeros((120,120),np.uint8);a[100,20:101]=255;a[20:101,20]=255
    for p in (20,60,100):a[100:105,p]=255;a[p,16:21]=255
    return a


def semantic(kind, children=('child0','child1'), *, categories=None):
    x=dict(axis_id='x',dimension='x',side='bottom',title=None,unit_raw=None,scale_type='linear',increasing_towards='right', tick_labels_order='left_to_right',
           tick_labels=['0','5','10'],annotations=[],sequence_complete=True)
    y=dict(x,axis_id='y',dimension='y',side='left',increasing_towards='up', tick_labels_order='top_to_bottom',tick_labels=['10','5','0'])
    if categories is not None:x.update(scale_type='categorical',tick_labels=categories)
    cs=[]
    for child in children:
        component=dict(component_id=child,subseries_id=child,type=kind,
            color=dict(description=None,rgb_hint=None),
            provenance=dict(source='iseg',predicted_entry_id='predicted',group_id='g',child_id=child))
        if kind=='bar':component.update(orientation='vertical',arrangement='unknown')
        elif kind=='curve':component['line_style']='unknown'
        else:component['marker']=dict(shape='unknown',filled=None)
        cs.append(component)
    return dict(schema_version='f2d.vlm.v7',images_id='test.png',image_son_id=None,
        chart_type=dict(types=[kind],other_types=[],complete=True),
        legend=dict(series=[dict(series_id='predicted',predicted_entry_id='predicted',components=cs)],complete=True,
                    entries=[dict(entry_id='predicted',text='Label',label_role='series',
                        binding=dict(status='resolved',series_ids=['predicted']))]),
        coordinate=dict(axes=[x,y],systems=[dict(coordinate_id='xy',x_axis_id='x',y_axis_id='y')],complete=True,
                        bindings=[dict(component_id=child,binding=dict(status='resolved',coordinate_id='xy')) for child in children]))


def relation(child,kind='scatter',**updates):
    result=dict(target_id=child,group_id='g',child_id=child,kind=kind,entry_id='predicted',series_id='predicted',
                component_id=child,subseries_id=child,coordinate_id='xy',status='resolved',evidence={})
    result.update(updates);return result


def evidence(tmp_path, kind, coordinates):
    masks={'axis':axis_mask()};children=[]
    for n,(x,y) in enumerate(coordinates):
        key='mask'+str(n);mask=np.zeros((120,120),np.uint8)
        if kind=='scatter':mask[y,x]=64;mask[y,x+1]=192
        elif kind=='curve':mask[y,x:x+8]=255;mask[y,x+12:x+20]=255
        else:mask[y:101,x-3:x+4]=255
        masks[key]=mask
        child=dict(child_id='child'+str(n),geometry_mask=key,visible_mask=key,presence_score=.9,geometry_quality=.8,visible_quality=.7)
        if kind=='bar':
            base=np.zeros_like(mask);base[100,x]=255;value=np.zeros_like(mask);value[y,x]=255
            masks[key+'-base']=base;masks[key+'-value']=value
            child.update(end_a_mask=key+'-base',end_b_mask=key+'-value')
        children.append(child)
    index=dict(format='iseg-f2d-mask.v2',visual_interface='rgb_shape_v1',shape=[120,120],
               parent_semantics='predicted_legend_entry_and_type',children_status='computed',coordinate_space='view_pixels',
               parents=[dict(parent_id='g',entry_id='predicted',kind=kind,type_score=.9,children=children)],
               entries=[dict(entry_id='predicted',box=[0,0,1,1],symbol_mask='axis')],
               axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=[120,120],mask='axis'),
               storage={key:{} for key in masks})
    return extract_geometry(index,tmp_path,masks=masks)


def test_same_parent_same_family_independent_subseries_release(tmp_path):
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,60),(80,40)])
    assoc=[relation('child0'),relation('child1')]
    measured=measure(ev,sem,assoc);out=publish(measured,sem,assoc)
    assert out['released_count']==2 and out['status']=='complete'
    assert out['prediction_inventory_status']=='complete' and out['coverage_status']=='unknown'
    assert out['quality_assessment']['status']=='not_evaluated'
    assert all(c['coverage_status']=='unknown' for c in out['components'])
    assert {c['subseries_id'] for c in out['components']}=={'child0','child1'}
    assert [c['child_ids'] for c in out['components']]==[['child0'],['child1']]
    assert [c['mask_keys'] for c in out['components']]==[['mask0'],['mask1']]
    assert {r['legend_text'] for c in out['components'] for r in c['rows']}=={'Label'}
    assert out['components'][0]['rows'][0]['x']==pytest.approx((40.75-20)/8)


def test_scatter_children_are_independent_components_with_shared_series(tmp_path):
    sem=semantic('scatter',('child0','child1','child2'));ev=evidence(tmp_path,'scatter',[(40,60),(60,40),(80,30)])
    assoc=[relation('child'+str(i)) for i in range(3)]
    measured=measure(ev,sem,assoc)
    assert len(measured['components'])==3
    assert [c['component_id'] for c in measured['components']]==['child0','child1','child2']
    assert {c['series_id'] for c in measured['components']}=={'predicted'}
    assert all(len(c['rows'])==1 and c['rows'][0]['child_id']==c['component_id'] for c in measured['components'])
    assert measured['measurement_valid_count']==3


def test_empty_child_does_not_create_false_complete_coverage(tmp_path):
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,60),(60,40)])
    ev['instances'][0]['children'][1]['center']=None
    assoc=[relation('child0'),relation('child1')]
    out=publish(measure(ev,sem,assoc),sem,assoc)
    assert out['released_count']==1 and out['prediction_inventory_status']=='partial'
    assert out['coverage_status']=='unknown' and out['quality_assessment']['status']=='not_evaluated'
    assert out['components'][1]['unmeasured_child_ids']==['child1']


def test_unbound_child_does_not_block_its_sibling(tmp_path):
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,60),(80,40)])
    assoc=[relation('child0')]
    out=publish(measure(ev,sem,assoc),sem,assoc)
    assert out['released_count']==1 and out['prediction_inventory_status']=='partial'
    assert out['coverage_status']=='unknown' and out['quality_assessment']['status']=='not_evaluated'
    held=next(c for c in out['components'] if c['child_ids']==['child1'])
    assert held['reason']=='instance_semantic_binding_unresolved'
    parent,=out['parents']
    assert parent['parent_id']=='g' and parent['status']=='partial'
    assert parent['attempted_child_ids']==parent['input_child_ids']==['child0','child1']
    assert parent['numeric_child_ids']==['child0']
    assert [c['status'] for c in parent['child_outcomes']]==['numeric','pixel_only']
    assert held['input_mask_keys']=={'axis_tick':'axis','child_masks':['mask1']}
    assert held['geometry']['children'][0]['center']==[80.75,40.0]


def test_curves_keep_child_and_gap_boundaries_and_model_quality(tmp_path):
    sem=semantic('curve');ev=evidence(tmp_path,'curve',[(25,40),(65,65)])
    assoc=[relation('child0',kind='curve'),relation('child1',kind='curve')]
    out=measure(ev,sem,assoc)
    assert len(out['components'])==2
    assert len({c['instance_id'] for c in out['components']})==2
    for component in out['components']:
        child=component['geometry']['children'][0]
        assert child['quality']['geometry_quality']==.8 and child['quality']['visible_quality']==.7
        assert len(child['segments'])==2
        assert {r['child_id'] for r in component['rows']}=={child['child_id']}
        assert {r['segment_index'] for r in component['rows']}=={0,1}
        assert all(r['target_id']==child['child_id'] for r in component['rows'])
    out=publish(out,sem,assoc)
    assert out['released_count']>0


@pytest.mark.parametrize('change',[{'subseries_id':'wrong'},{'coordinate_id':'missing'},{'component_id':'missing'},{'entry_id':'missing'}])
def test_invalid_explicit_identity_stays_held_without_family_fallback(tmp_path,change):
    ev=evidence(tmp_path,'scatter',[(60,60)]);sem=semantic('scatter',('child0',))
    result=measure(ev,sem,[relation('child0',**change)])
    assert result['candidate_count']==0
    assert result['components'][0]['reason']=='component_semantic_binding_conflict'


def test_resolved_coordinate_is_mandatory_and_target_is_exact(tmp_path):
    ev=evidence(tmp_path,'scatter',[(60,60)]);sem=semantic('scatter',('child0',))
    with pytest.raises(ValidationError):measure(ev,sem,[relation('child0',coordinate_id=None)])
    with pytest.raises(ValidationError):measure(ev,sem,[relation('g',child_id=None)])
    with pytest.raises(ValueError,match='not_in_geometry'):measure(ev,sem,[relation('other')])
    out=measure(ev,sem,[relation('child0'),relation('child0')])
    assert out['candidate_count']==0
    ev['version']='f2d-mask-measurement.v1'
    with pytest.raises(ValueError,match='unsupported_geometry_evidence_version'):measure(ev,sem,[])


def test_zero_child_parent_remains_an_explicit_held_target(tmp_path):
    ev=evidence(tmp_path,'scatter',[]);sem=semantic('scatter',())
    assoc=[dict(target_id='g',group_id='g',child_id=None,kind='scatter',status='unassigned',evidence={},
                **{k:None for k in ('entry_id','series_id','component_id','subseries_id','coordinate_id')})]
    out=measure(ev,sem,assoc)
    assert out['components'][0]['target_ids']==['g']
    assert out['components'][0]['child_ids']==[]
    assert out['components'][0]['reason']=='no_measurable_instances'


def test_bars_measure_independent_children_with_parent_derived_category_slots(tmp_path):
    labels=['First','Second','Third','Fourth']
    children=tuple('child'+str(i) for i in range(4))
    sem=semantic('bar',children,categories=labels);ev=evidence(tmp_path,'bar',[(30,60),(50,50),(70,40),(90,30)])
    assoc=[relation(child,kind='bar') for child in children]
    out=publish(measure(ev,sem,assoc),sem,assoc)
    assert out['released_count']==4 and len(out['components'])==4
    for n,c in enumerate(out['components']):
        assert c['child_ids']==[children[n]] and len(c['geometry']['children'])==1
        assert c['calibrations']['x']['method']=='parent_mask_order.v1'
        assert c['calibrations']['x']['source_child_ids']==list(children)
        assert [r['category'] for r in c['rows']]==[labels[n]]
        row=c['rows'][0]
        assert row['mask_keys']==['mask'+str(n),'mask'+str(n)+'-base','mask'+str(n)+'-value']
        assert row['endpoint_status']=='measured_from_raster'
        assert row['subseries_id']==row['component_id']==children[n]


def test_scope_and_identity_failures_are_component_local(tmp_path):
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,60),(80,40)])
    assoc=[relation('child0'),relation('child1')];m=measure(ev,sem,assoc)
    out=publish(m,sem,assoc,scope={'removed_support_pixels':{'mask0':1}})
    assert out['released_count']==2
    assert 'physical_scope_truncated_instance' in out['components'][0]['quality_warnings']
    bad=deepcopy(m);bad['components'][0]['rows'][0]['child_id']='child1'
    out=publish(bad,sem,assoc)
    assert out['released_count']==1 and 'row_child_identity_conflict' in out['components'][0]['release_reasons']
    bad=deepcopy(m);bad['components'][0]['mask_keys']+=['mask1']
    out=publish(bad,sem,assoc)
    assert out['released_count']==1 and 'component_child_mask_inventory_conflict' in out['components'][0]['release_reasons']
    bad=deepcopy(m);bad['components'][0]['rows'][0]['mask_keys']=['mask1']
    out=publish(bad,sem,assoc)
    assert out['released_count']==1 and 'row_child_mask_inventory_conflict' in out['components'][0]['release_reasons']


def test_missing_axis_stays_unmeasured_without_rgb_fallback(tmp_path,monkeypatch):
    from PIL import Image
    def forbidden(*a,**k):raise AssertionError('CV must never read source RGB')
    monkeypatch.setattr(Image,'open',forbidden)
    ev=evidence(tmp_path,'scatter',[(60,60)]);ev['_coordinate_mask'][:]=0;ev['axes']=[]
    out=measure(ev,semantic('scatter',('child0',)),[relation('child0')])
    assert out['candidate_count']==1 and out['measurement_valid_count']==0
    assert out['calibrations']['x']['reason']=='axis_mask_spine_missing'


def test_row_export_keeps_child_subseries_coordinate(tmp_path):
    sem=semantic('scatter',('child0',));ev=evidence(tmp_path,'scatter',[(60,60)]);assoc=[relation('child0')]
    out=publish(measure(ev,sem,assoc),sem,assoc)
    rows=_rows({'sample_id':'sample','role':'benchmark'},{'views':[{'view_id':'v','measurement':out}]})
    assert rows[0]['child_id']=='child0' and rows[0]['subseries_id']=='child0' and rows[0]['coordinate_id']=='xy'


def test_matching_snapshot_preserves_image_bytes_and_relocates_receipts(tmp_path):
    trace=tmp_path/'trace';mask=trace/'views/v/mask';matching=mask/'legend_binding';target=matching/'target-0000';target.mkdir(parents=True)
    original=matching/'original-rgb.png';original.write_bytes(b'RGB image bytes')
    geometry=target/'geometry.png';geometry.write_bytes(b'grayscale mask bytes')
    filehash=hashlib.sha256(original.read_bytes()).hexdigest();maskhash=hashlib.sha256(geometry.read_bytes()).hexdigest()
    item={'mask_evidence':[{'path':str(geometry),'file_sha256':maskhash,'pixel_sha256':'pixels'}]}
    record={'format':FORMAT,'original_rgb':{'path':str(original),'file_sha256':filehash,'pixel_sha256':'rgb-pixels'},'items':[item]}
    (target/'binding.json').write_text(json.dumps(item));(target/'request.json').write_text(json.dumps({'target_id':'child0'}))
    for p in [mask/'bindings.json',matching/'bindings.json']:p.write_text(json.dumps(record))
    source_bytes=(mask/'bindings.json').read_bytes();asset=tmp_path/'assets';asset.mkdir()
    path=_snapshot_matching(trace,'v',asset,'view')
    receipt=json.loads(path.read_text());copied=path.parent/receipt['original_rgb']['path']
    assert copied.read_bytes()==original.read_bytes() and receipt['original_rgb']['file_sha256']==filehash
    copied_mask=path.parent/receipt['items'][0]['mask_evidence'][0]['path']
    assert copied_mask.read_bytes()==geometry.read_bytes()
    assert (mask/'bindings.json').read_bytes()==source_bytes
    assert (asset/'view-legend-binding/target-0000/request.json').exists()
    receipt['original_rgb']['path']=str(tmp_path/'outside.png');(mask/'bindings.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='not an archived'):_snapshot_matching(trace,'v',asset,'bad')


def test_matching_snapshot_preserves_semantic_issue_pointers(tmp_path):
    from PIL import Image
    trace=tmp_path/'trace';mask=trace/'views/v/mask';matching=mask/'legend_binding';target=matching/'target-0000';target.mkdir(parents=True)
    original=matching/'original-rgb.png';Image.new('RGB',(3,2),(20,40,60)).save(original)
    geometry=target/'geometry.png';Image.new('L',(3,2),128).save(geometry)
    item={'mask_evidence':[{'path':str(geometry),'file_sha256':hashlib.sha256(geometry.read_bytes()).hexdigest()}]}
    record={'format':FORMAT,'original_rgb':{'path':str(original),'file_sha256':hashlib.sha256(original.read_bytes()).hexdigest()},'items':[item]}
    sem=semantic('scatter',('child0',))
    sem['legend']['issues']=[dict(path='/entries/0/text',reason='ambiguous',candidates=['A','B'])]
    sem['coordinate']['issues']=[dict(path='/axes/0/tick_labels/0',reason='conflict'),dict(path='',reason='incomplete')]
    request={'target_id':'child0','semantic':sem}
    (target/'request.json').write_text(json.dumps(request));(target/'binding.json').write_text(json.dumps(item))
    for path in (mask/'bindings.json',matching/'bindings.json'):path.write_text(json.dumps(record))
    asset=tmp_path/'assets';asset.mkdir();top=_snapshot_matching(trace,'v',asset,'view')
    assert json.loads((asset/'view-legend-binding/target-0000/request.json').read_text())==request
    for receipt_path in (top,asset/'view-legend-binding/bindings.json',asset/'view-legend-binding/target-0000/binding.json'):
        receipt=json.loads(receipt_path.read_text())
        images=([receipt['original_rgb']] if 'original_rgb' in receipt else [])
        images+=receipt.get('mask_evidence',[])
        images+=[e for child in receipt.get('items',[]) for e in child['mask_evidence']]
        for image in images:
            relative=Path(image['path'])
            assert not relative.is_absolute()
            copied=(receipt_path.parent/relative).resolve()
            assert copied.is_relative_to(asset.resolve()) and copied.is_file()
            assert hashlib.sha256(copied.read_bytes()).hexdigest()==image['file_sha256']


def test_conflicting_coordinate_associations_for_one_child_cannot_publish(tmp_path):
    sem=semantic('scatter')
    sem['coordinate']['systems'].append(dict(coordinate_id='other',x_axis_id='x',y_axis_id=None))
    sem['coordinate']['bindings'][0]['binding']={'status':'ambiguous','candidate_coordinate_ids':['xy','other']}
    ev=evidence(tmp_path,'scatter',[(40,60),(80,40)])
    baseline=measure(ev,sem,[relation('child0'),relation('child1')])
    assoc=[relation('child0'),relation('child0',coordinate_id='other'),relation('child1')]
    measured=measure(ev,sem,assoc)
    assert measured['components'][0]['reason']=='instance_semantic_binding_unresolved'
    assert measured['measurement_valid_count']==1
    assert measured['coordinate_conflicts'][0]['coordinate_ids']==['other','xy']
    out=publish(baseline,sem,assoc)
    assert out['released_count']==1
    assert 'component_coordinate_conflict' in out['components'][0]['release_reasons']
    assert 'visual_semantic_identity_unresolved' in out['components'][0]['release_reasons']
    assert publish(measure(ev,sem,[relation('child0'),relation('child1')]),sem,
        [relation('child0'),relation('child1')])['released_count']==2


def test_child_cannot_borrow_another_valid_child_component(tmp_path):
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,60),(80,40)])
    assoc=[relation('child0',component_id='child1',subseries_id='child1'),relation('child1')]
    measured=measure(ev,sem,assoc)
    assert measured['components'][0]['reason']=='component_semantic_binding_conflict'
    assert publish(measured,sem,assoc)['released_count']==1


def dual_coordinate_fixture(tmp_path):
    from scr.cv_measure.axis.whole import physical_axes
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,40),(80,60)])
    second=sem['legend']['series'][0]['components'].pop()
    second['provenance'].update(predicted_entry_id='predicted-other',group_id='g-other')
    sem['legend']['series'].append(dict(series_id='predicted-other',predicted_entry_id='predicted-other',components=[second]))
    sem['legend']['entries'].append(dict(entry_id='predicted-other',text='Other label',label_role='series',
        binding=dict(status='resolved',series_ids=['predicted-other'])))
    other=deepcopy(ev['instances'][0]);other.update(instance_id='g-other.scatter',group_id='g-other',entry_id='predicted-other')
    other['children']=[ev['instances'][0]['children'].pop()];ev['instances'].append(other)
    right=dict(sem['coordinate']['axes'][1],axis_id='z',side='right')
    sem['coordinate']['axes'].append(right)
    sem['coordinate']['systems'].append(dict(coordinate_id='xz',x_axis_id='x',y_axis_id='z'))
    sem['coordinate']['bindings'][1]['binding']['coordinate_id']='xz'
    m=ev['_coordinate_mask'];m[20:101,100]=255
    for y in (20,60,100):m[y,100:105]=255
    ev['axes']=physical_axes(m)
    return sem,ev,[relation('child0'),relation('child1',coordinate_id='xz',group_id='g-other',
        entry_id='predicted-other',series_id='predicted-other')]


@pytest.mark.parametrize('module,path,affected',[
    ('legend','/series/0/components/0/subseries_id',{'child0'}),
    ('legend','/entries/0/text',{'child0'}),
    ('legend','/series/0',{'child0'}),
    ('legend','/complete',{'child0','child1'}),
    ('coordinate','/axes/1/tick_labels/0',{'child0'}),
    ('coordinate','/systems/0/x_axis_id',{'child0'}),
    ('coordinate','/bindings/1/binding/coordinate_id',{'child1'}),
    ('coordinate','',{'child0','child1'}),
])
def test_semantic_conflicts_follow_exact_pointer_scope(tmp_path,module,path,affected):
    sem,ev,assoc=dual_coordinate_fixture(tmp_path)
    baseline=measure(ev,sem,assoc)
    assert baseline['measurement_valid_count']==2
    sem[module]['issues']=[{'path':path,'reason':'conflict','note':'Explicit disputed evidence'}]
    measured=measure(ev,sem,assoc)
    assert {c['component_id'] for c in measured['components'] if c.get('semantic_issues')}==affected
    assert all(c['semantic_issues'][0]['path']==path for c in measured['components'] if c['component_id'] in affected)
    if path.startswith('/axes/1'):
        assert measured['calibrations']['y']['status']=='valid'
        assert measured['calibrations']['z']['status']=='valid'
        assert measured['calibrations']['y']['semantic_issues'][0]['path']==path
    out=publish(measured,sem,assoc)
    assert out['released_count']==2
    assert {c['component_id'] for c in out['components'] if 'semantic_issue_conflict' in c['quality_warnings']}==affected
    # The publication boundary must also retain issues on an earlier result.
    out=publish(baseline,sem,assoc)
    assert out['released_count']==2
    assert {c['component_id'] for c in out['components'] if 'semantic_issue_conflict' in c['quality_warnings']}==affected


def test_ambiguous_issue_marks_only_selected_entry(tmp_path):
    sem,ev,assoc=dual_coordinate_fixture(tmp_path)
    sem['legend']['issues']=[dict(path='/entries/0/text',reason='ambiguous',candidates=['A','B'])]
    out=publish(measure(ev,sem,assoc),sem,assoc)
    assert out['released_count']==2
    assert out['components'][0]['semantic_issues'][0]['candidates']==['A','B']
    assert 'semantic_issue_ambiguous' in out['components'][0]['quality_warnings']
    assert out['components'][1]['status']=='released'


def test_nonconflict_and_unrelated_semantic_issues_do_not_block(tmp_path):
    sem,ev,assoc=dual_coordinate_fixture(tmp_path)
    sem['legend']['issues']=[dict(path='/complete',reason=r) for r in ('unreadable','incomplete','unsupported','out_of_view')]
    sem['legend']['entries'].append(dict(entry_id='empty-entry',text=None,label_role='series',binding=dict(status='unknown')))
    sem['legend']['series'].append(dict(series_id='empty-entry',predicted_entry_id='empty-entry',components=[]))
    sem['legend']['issues'].append(dict(path='/entries/2/text',reason='ambiguous'))
    out=publish(measure(ev,sem,assoc),sem,assoc)
    assert out['released_count']==2
    assert not any(c['release_reasons'] for c in out['components'])


def test_parent_category_binding_keeps_ambiguous_label_warning(tmp_path):
    sem=semantic('bar',categories=['A','B']);ev=evidence(tmp_path,'bar',[(30,40),(80,60)])
    sem['coordinate']['issues']=[dict(path='/axes/0/tick_labels/0',reason='ambiguous')]
    assoc=[relation('child0',kind='bar'),relation('child1',kind='bar')]
    measured=measure(ev,sem,assoc)
    assert measured['calibrations']['x']['status']=='held'
    assert measured['components'][0]['calibrations']['x']['status']=='valid'
    assert measured['measurement_valid_count']==2
    published=publish(measured,sem,assoc)
    assert published['released_count']==2
    assert all('semantic_issue_ambiguous' in c['quality_warnings'] for c in published['components'])


def mixed_category_fixture(tmp_path, *, request_unit=True, kind='scatter'):
    """Two labeled categories with one vertical bar each; one independent series."""
    sem=semantic('bar',categories=['first','second'])
    ev=evidence(tmp_path,'bar',[(30,60),(90,45)])
    if request_unit:
        from scr.cv_measure.axis.whole import bind_axes
        axis=sem['coordinate']['axes'][0]
        positions=bind_axes(ev['_coordinate_mask'],[axis],ev['axes'])['x']['positions']
        axis.update(category_unit=True,tick_audit=dict(status='reviewed',original_labels=axis['tick_labels'],
            slots=[dict(position=p,status='extra',text='nan',source_index=None) for p in positions],
            missing_source_indices=[0,1]))
    other_sem=semantic(kind,('point',))
    component=other_sem['legend']['series'][0]['components'][0]
    component['provenance'].update(predicted_entry_id='second',group_id='other')
    sem['chart_type']['types'].append(kind)
    sem['legend']['series'].append(dict(series_id='second',predicted_entry_id='second',components=[component]))
    sem['legend']['entries'].append(dict(entry_id='second',text='Signal',label_role='series',
        binding=dict(status='resolved',series_ids=['second'])))
    sem['coordinate']['bindings'].extend(other_sem['coordinate']['bindings'])
    other=evidence(tmp_path,kind,[(60,50)])['instances'][0]
    other.update(group_id='other',entry_id='second',instance_id='other.'+kind)
    other['children'][0]['child_id']='point'
    ev['instances'].append(other)
    assoc=[relation('child0','bar'),relation('child1','bar'),
           relation('point',kind,group_id='other',entry_id='second',series_id='second')]
    return sem,ev,assoc


@pytest.mark.parametrize('kind',['scatter','curve'])
def test_mixed_category_unit_is_component_local_and_bars_keep_labels(tmp_path,kind):
    sem,ev,assoc=mixed_category_fixture(tmp_path,kind=kind)
    result=publish(measure(ev,sem,assoc),sem,assoc)
    bars,signal=result['components'][:2],result['components'][2]
    assert [c['rows'][0]['category'] for c in bars]==['first','second']
    assert all('x_value_basis' not in c['rows'][0] for c in bars)
    cal=signal['calibrations']['x']
    assert cal['kind']=='category_unit' and cal['method']=='ordered_bar_category_centres'
    assert cal['source_parent_ids']==['g']
    for row in signal['rows']:
        assert row['released'] and row['x_value_basis']=='category_index'
        assert row['x']==pytest.approx((row['pixel'][0]-30)/60)
    assert signal['rows']


def test_category_unit_requires_vlm_evidence_and_same_x_axis(tmp_path):
    sem,ev,assoc=mixed_category_fixture(tmp_path,request_unit=False)
    row=measure(ev,sem,assoc)['components'][2]['rows'][0]
    assert not row['measurement_valid'] and 'x_value_basis' not in row
    sem['coordinate']['axes'].append(dict(sem['coordinate']['axes'][0],axis_id='top',side='top',category_unit=True,
        tick_audit=dict(status='reviewed',original_labels=['first','second'],slots=[],missing_source_indices=[0,1])))
    sem['coordinate']['systems'].append(dict(coordinate_id='otherxy',x_axis_id='top',y_axis_id='y'))
    sem['coordinate']['bindings'][2]['binding']['coordinate_id']='otherxy'
    assoc[2]['coordinate_id']='otherxy'
    row=measure(ev,sem,assoc)['components'][2]['rows'][0]
    assert not row['measurement_valid'] and 'x_value_basis' not in row


def test_reviewed_mixed_category_ticks_survive_missing_bar_prediction(tmp_path):
    from scr.cv_measure.axis.whole import bind_axes

    sem,ev,assoc=mixed_category_fixture(tmp_path)
    ev['instances']=ev['instances'][1:]
    sem['legend']['series']=sem['legend']['series'][1:]
    sem['legend']['entries']=sem['legend']['entries'][1:]
    sem['coordinate']['bindings']=sem['coordinate']['bindings'][2:]
    axis=sem['coordinate']['axes'][0]
    positions=bind_axes(ev['_coordinate_mask'],[axis],ev['axes'],for_tick_review=True)['x']['positions']
    axis['tick_labels']=['first','middle','last']
    axis['tick_audit']=dict(status='reviewed',original_labels=axis['tick_labels'],missing_source_indices=[],
        slots=[dict(position=p,status='anchor',source_index=i,text=axis['tick_labels'][i]) for i,p in enumerate(positions)])
    result=measure(ev,sem,assoc[2:])
    [signal]=result['components']
    assert signal['calibrations']['x']['source_parent_ids']==[]
    assert signal['calibrations']['x']['method']=='reviewed_category_ticks'
    assert signal['rows'][0]['child_id']=='point' and signal['rows'][0]['x_value_basis']=='category_index'
    assert signal['rows'][0]['x']==pytest.approx((signal['rows'][0]['pixel'][0]-positions[1])/(positions[2]-positions[1])+1)


def test_missing_category_tick_does_not_renumber_later_anchors_or_assign_absent_category():
    from scr.cv_measure.calibration.numeric import map_pixel
    slots=[dict(index=0,text='A',pixel=10),dict(index=2,text='C',pixel=90),
           dict(index=3,text='D',pixel=110)]
    cal=dict(kind='category_unit',status='valid',slots=slots)
    assert map_pixel(cal,50)==pytest.approx(1)
    assert map_pixel(cal,100)==pytest.approx(2.5)
    assert map_pixel(dict(cal,kind='categorical'),50) is None


def test_sparse_reviewed_category_ticks_preserve_original_indices(tmp_path):
    from scr.cv_measure.axis.whole import bind_axes
    sem,ev,assoc=mixed_category_fixture(tmp_path)
    axis=sem['coordinate']['axes'][0]
    positions=bind_axes(ev['_coordinate_mask'],[axis],ev['axes'],for_tick_review=True)['x']['positions']
    assert len(positions)==3
    labels=['first','middle','last']
    axis.update(tick_labels=labels,tick_audit=dict(status='reviewed',original_labels=labels,slots=[
        dict(position=positions[0],status='anchor',text='first',source_index=0),
        dict(position=positions[1],status='extra',text='nan',source_index=None),
        dict(position=positions[2],status='anchor',text='last',source_index=2)],missing_source_indices=[1]))
    signal=measure(ev,sem,assoc)['components'][2]
    assert signal['calibrations']['x']['method']=='reviewed_category_ticks'
    row=signal['rows'][0]
    assert row['measurement_valid'] and row['x']==pytest.approx((row['pixel'][0]-positions[0])*2/(positions[2]-positions[0]))
    assert [s['index'] for s in signal['calibrations']['x']['slots']]==[0,2]


def test_incomplete_bar_inventory_cannot_define_category_units(tmp_path):
    sem,ev,assoc=mixed_category_fixture(tmp_path)
    ev['instances'][0]['children'][0]['bbox']=None
    signal=measure(ev,sem,assoc)['components'][2]
    assert signal['calibrations']['x']['reason']=='insufficient_category_unit_anchors'
    assert signal['rows'][0]['x'] is None
