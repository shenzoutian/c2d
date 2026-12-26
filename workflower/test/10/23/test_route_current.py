"""Current raster-bound routing and publication gates (CPU mocks)."""
from copy import deepcopy
import json
import numpy as np
import pytest
from PIL import Image

from scr.route.association import associate
from scr.route.legend_binding import observe_legend_entries,bind_legend_entries
from scr.route.semantic_graph import build_semantic_record
from scr.cv_measure import extract_geometry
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
from scr.route.scope import apply_scope
from ISeg.ISeg_f2d.storage import Writer,Archive
from scr.route.contracts.bindings import Association
from scr.vlm.runtime import VLMRuntime
from scr.vlm.client import VLMHTTPClient
from scr.vlm.messages import system_prompt
from test_pipeline import make_source,FakePredictor,FakeClient,semantic,setup_pipeline


def artifacts(tmp_path):
    image=make_source(tmp_path/'source.png');root=tmp_path/'masks'
    index=FakePredictor().predict(image,root,sample_id='p000')
    sem=semantic(image.name,'p000');runtime=VLMRuntime(FakeClient(),model='cpu-mock')
    observations=observe_legend_entries(index,root,image,tmp_path/'matching',runtime)
    sem=build_semantic_record(index,observations['legend_items'],sem['chart_type'],{k:v for k,v in sem['coordinate'].items() if k!='bindings'},images_id=image.name,image_son_id='p000',geometry=extract_geometry(index,root))
    bindings=bind_legend_entries(index,root,observations,sem,tmp_path/'matching')
    return index,root,sem,bindings


def test_association_requires_exact_child_receipt_and_preserves_ambiguity(tmp_path):
    index,root,sem,bindings=artifacts(tmp_path)
    result=associate(index,root,sem,bindings)
    assert {x['component_id'] for x in result}=={'series-a.child','series-b.child'}
    assert all(Association.model_validate(x) for x in result)
    with pytest.raises(ValueError,match='Current|legacy'):associate(index,root,sem,[])
    bad=deepcopy(bindings);bad['items'].append(bad['items'][0])
    with pytest.raises(ValueError,match='inventory'):associate(index,root,sem,bad)
    bad=deepcopy(bindings);bad['items'][0]['binding']['observed_text']='other'
    with pytest.raises(ValueError,match='frozen legend|derivation'):associate(index,root,sem,bad)
    bad=deepcopy(bindings);bad['items'][0]['binding']['component_id']='missing'
    with pytest.raises(ValueError,match='derivation'):associate(index,root,sem,bad)
    # A caller cannot replace deterministic inheritance with an arbitrary refusal.
    bad=deepcopy(bindings);bad['items'][0]['binding']['reason']='uncertain'
    with pytest.raises(ValueError,match='derivation'):associate(index,root,sem,bad)


def test_association_rejects_semantic_or_raster_drift(tmp_path):
    index,root,sem,bindings=artifacts(tmp_path)
    changed=deepcopy(sem);changed['legend']['entries'][0]['text']='Changed'
    with pytest.raises(ValueError,match='semantic record changed'):associate(index,root,changed,bindings)
    bad=deepcopy(bindings);bad['items'][0]['mask_evidence'][0]['pixel_sha256']='0'*64
    with pytest.raises(ValueError,match='pixels changed'):associate(index,root,sem,bad)


def test_scope_preserves_gray_evidence_and_replay_root(tmp_path):
    raw=tmp_path/'raw';writer=Writer(raw,'sample');mask=np.zeros((40,40),np.uint8)
    symbol=mask.copy();symbol[5:10,5:10]=255;sk=writer.add('g.legend',symbol,'legend')
    np.savez(raw/'visual.npz',rgb=np.zeros((32,32,3),np.uint8))
    mask[25,20]=64;mask[25,21]=192;key=writer.add('g.bar.0',mask)
    index=dict(format='iseg-f2d-mask.v2',sample_id='sample',shape=[40,40],
        visual_interface='rgb_shape_v1',parent_semantics='predicted_legend_entry_and_type',
        coordinate_space='view_pixels',children_status='computed',provenance={'mock':True,'quality_gate_passed':False},
        entries=[dict(entry_id='g',box=[4,4,11,11],symbol_mask=sk,visual=dict(file='visual.npz'))],
        parents=[dict(parent_id='g',entry_id='g',kind='bar',children=[dict(child_id='g.c',geometry_mask=key,visible_mask=key,end_a_mask=key,end_b_mask=key)])],
        axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=[40,40],mask=writer.add('axes',np.zeros((40,40),np.uint8),'coordinate')))
    index['storage']=writer.storage;writer.close()
    valid=np.full((40,40),255,np.uint8);valid[25,20]=0
    path=tmp_path/'valid.png';Image.fromarray(valid).save(path)
    scoped=apply_scope(index,raw,path,tmp_path/'scoped')
    with Archive(raw,index) as a,Archive(tmp_path/'scoped',scoped) as b:
        assert a['g.bar.0'][25,20]==64 and b['g.bar.0'][25,20]==0 and b['g.bar.0'][25,21]==192
    assert scoped['physical_scope']['removed_support_pixels']['g.bar.0']==1
    assert scoped['provenance']['quality_gate_passed'] is False
    assert scoped['mask_root']==str((tmp_path/'scoped').resolve())


def publication_input(tmp_path):
    source=make_source(tmp_path/'source.png')
    pipeline,_,_=setup_pipeline(source)
    result=pipeline.run(source,tmp_path/'run')
    assert result['status']=='complete',result
    view=result['views'][0]
    associations=json.loads((tmp_path/'run/views/p000/mask/measurement/associations.json').read_text())
    return view['measurement'],view['semantic'],associations


def test_publication_keeps_independent_valid_rows_and_incomplete_inventory(tmp_path):
    measured,sem,associations=publication_input(tmp_path);sem['legend']['complete']=False
    measured['components'][0]['rows'][0]['measurement_valid']=False
    result=publish(measured,sem,associations)
    assert result['released_count']==1 and result['status']=='partial'
    assert measured['components'][1]['rows'][0]['released']


@pytest.mark.parametrize('fault',['unknown_legend','annotation','diagnostic','scope','row_identity'])
def test_physical_warnings_preserve_measurements_and_ownership_corruption_blocks_only_affected_child(tmp_path,fault):
    measured,sem,associations=publication_input(tmp_path);kwargs={};first=measured['components'][0]
    if fault=='unknown_legend':
        eid=associations[0]['entry_id'];next(e for e in sem['legend']['entries'] if e['entry_id']==eid)['binding']={'status':'unknown'}
    if fault=='annotation':sem['coordinate']['unassigned_annotations']=[{'text':'×10','candidate_axis_ids':[]}]
    if fault=='diagnostic':first['diagnostics']=[{'code':'ambiguous_geometry','blocking':True}]
    if fault=='scope':kwargs['scope']={'removed_support_pixels':{first['mask_keys'][0]:1}}
    if fault=='row_identity':first['rows'][0]['child_id']='wrong-child'
    result=publish(measured,sem,associations,**kwargs)
    component=result['components'][0]
    if fault=='row_identity':
        assert result['released_count']==1
        assert 'row_child_identity_conflict' in component['release_reasons']
    else:
        assert result['released_count']==2
        assert component['rows'][0]['child_id']==associations[0]['child_id']
        warnings=dict(annotation='unassigned_axis_annotation',diagnostic='ambiguous_geometry',scope='physical_scope_truncated_instance')
        if fault in warnings:
            assert warnings[fault] in component['quality_warnings']


def test_unrelated_opaque_group_keys_do_not_block_scope(tmp_path):
    measured,sem,associations=publication_input(tmp_path)
    result=publish(measured,sem,associations,scope={'removed_support_pixels':{'unrelated.mask':1}})
    assert result['released_count']==2


def test_duplicate_pixels_are_flagged_for_both_native_identities(tmp_path):
    measured,sem,associations=publication_input(tmp_path);mask=np.ones((2,2),bool)
    result=publish(measured,sem,associations,masks={c['instance_id']:mask for c in measured['components']})
    assert result['released_count']==2
    assert all('component_mask_identity_overlap' in c['quality_warnings'] for c in result['components'])


def test_http_rejects_duplicate_keys_without_repair(tmp_path,monkeypatch):
    path=tmp_path/'a.png';Image.new('RGB',(10,10),'white').save(path)
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'choices':[{'finish_reason':'stop','message':{'content':'{"a": 1, "a": 2}'}}]}
    monkeypatch.setattr('scr.vlm.client.requests.post',lambda *a,**kw:Response())
    client=VLMHTTPClient(base_url='http://unused.invalid')
    result=client.complete_json(path,user_prompt='test',model='test',response_schema={'type':'object','properties':{'a':{'type':'integer'}},'required':['a'],'additionalProperties':False},
        response_schema_name='duplicate_test',training_message_format=True,system_prompt=system_prompt(),response_validator=lambda _:None)
    assert result['status']=='failed' and 'duplicate JSON key' in result['error']
    assert len(client.response_traces)==1
