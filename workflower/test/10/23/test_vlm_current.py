"""Selected current semantic invariants copied from figure2data, independent fixtures."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from jsonschema import Draft202012Validator
from PIL import Image
from scr.route.contracts.semantic import validate
from scr.vlm.data import file_hash, prepare_annotations
from scr.vlm.messages import build_messages, build_user_text, verify_contract, system_prompt
from scr.vlm.release import SCHEMAS
from scr.vlm.training import serialize_with_spans, align_tokens, mask_to_visual_tokens
from scr.route.contracts.semantic import TRACE_PREFIX


def record():
    return dict(schema_version='f2d.vlm.v7',images_id='test.png',image_son_id=None,
        chart_type=dict(types=['bar'],other_types=[],complete=True),
        legend=dict(entries=[dict(entry_id='e1',text='A',label_role='series',
            binding=dict(status='resolved',series_ids=['e1']))],series=[dict(series_id='e1',predicted_entry_id='e1',components=[
                dict(component_id='k1',subseries_id='k1',provenance=dict(source='iseg',predicted_entry_id='e1',group_id='p1',child_id='k1'),type='bar',color=dict(description=None,rgb_hint='#FF0000'),
                     orientation='vertical',arrangement='grouped')])],complete=True),
        coordinate=dict(axes=[dict(axis_id='a1',dimension='x',side='bottom',title='Category',
            unit_raw=None,scale_type='categorical',increasing_towards='unknown', tick_labels_order='left_to_right',tick_labels=['A','B'],sequence_complete=True,annotations=[])],
            systems=[dict(coordinate_id='c1',x_axis_id='a1',y_axis_id=None)],
            bindings=[dict(component_id='k1',binding=dict(status='resolved',coordinate_id='c1'))],complete=True))


def test_same_text_category_title_legend_keep_separate_field_identities():
    r=record();r['coordinate']['axes'][0]['title']='A'
    text,spans=serialize_with_spans(r)
    pointers=['/legend/entries/0/text','/coordinate/axes/0/title','/coordinate/axes/0/tick_labels/0']
    assert len({spans[p] for p in pointers})==3
    assert all(text[slice(*spans[p])]=='A' for p in pointers)
    offsets=[(i,i+1) for i in range(len(text))]
    assert len({tuple(align_tokens(offsets,spans[p])) for p in pointers})==3


def test_escaped_json_and_unicode_spans():
    text,spans=serialize_with_spans({'a/b':{'~text':'α"\\\n'},'n':None})
    assert json.loads(text)['a/b']['~text']=='α"\\\n'
    assert text[slice(*spans['/a~1b/~0text'])]=='α\\"\\\\\\n'


@pytest.mark.parametrize('task,context',[('chart_type',{}),('coordinate',{'chart_type':record()['chart_type']})])
def test_frozen_messages_allow_only_semantic_context(task,context):
    messages=build_messages(task,'/tmp/host_only.png',images_id='test.png',context=context)
    assert len(messages)==2 and messages[0]=={'role':'system','content':system_prompt()}
    assert [b['type'] for b in messages[1]['content']]==['image','text']
    with pytest.raises(ValueError):
        build_user_text(task,images_id='test.png',context=dict(context,source_bbox=[0,0,1,1]))


def test_request_ids_and_committed_components_are_enforced():
    r=record(); r['coordinate']['bindings']=[]
    with pytest.raises(ValueError):
        validate('semantic_record',r)
    with pytest.raises(ValueError):
        build_messages('chart_type','/tmp/test.png',images_id='other.png',context={},
                       response={k:v for k,v in record().items() if k not in {'legend','coordinate'}})


def test_mask_grid_merge_and_empty_mask():
    mask=np.zeros((64,64),dtype='uint8');mask[:16,:16]=255
    result=mask_to_visual_tokens(mask,[1,4,4],patch_size=16,merge_size=2)
    assert result['merged_token_mask'].tolist()==[True,False,False,False]
    assert not mask_to_visual_tokens(mask*0,[1,4,4],patch_size=16,merge_size=2)['merged_token_mask'].any()


def test_import_rejects_heldout_even_if_row_claims_reviewed(tmp_path):
    source=tmp_path/'test.png';Image.new('RGB',(16,16),'white').save(source)
    r=record();row=dict(task='chart_type',image=str(source),images_id=source.name,image_son_id=None,
        response={k:v for k,v in r.items() if k not in {'legend','coordinate'}},context={},
        source_id='heldout',source_image=str(source),source_sha256=file_hash(source),split='train',
        group_keys=['template:t'],context_kind='gt',review={'visible_content_verified':True,'raw_text_verified':True})
    path=tmp_path/'annotations.jsonl';path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='leakage'):
        prepare_annotations(path,tmp_path/'out',holdout={'source_ids':['heldout'],'image_sha256':[]})


def test_contract_frozen():
    assert verify_contract()['tasks']==['layout','chart_type','coordinate']


def test_v5_http_messages_pixel_profile_and_strict_json(tmp_path,monkeypatch):
    from scr.vlm.client import VLMHTTPClient
    image=tmp_path/'test.png';Image.new('RGB',(10,10),'white').save(image)
    client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    kwargs=dict(user_prompt='exact frozen prompt',model='one-full-model',
        response_schema=json.loads((SCHEMAS/'chart_type.schema.json').read_text()),
        response_schema_name=TRACE_PREFIX+'_chart_type',training_message_format=True,system_prompt=system_prompt())
    payload=client.build_payload(image,**kwargs)
    assert len(payload['messages'])==2 and [m['role'] for m in payload['messages']]==['system','user']
    assert [b['type'] for b in payload['messages'][1]['content']]==['image_url','text']
    assert payload['mm_processor_kwargs']=={'min_pixels':65536,'max_pixels':1048576}
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'choices':[{'finish_reason':'length','message':{'content':'{}'}}]}
    monkeypatch.setattr('scr.vlm.client.requests.post',lambda *a,**kw:Response())
    result=client.complete_json(image,response_validator=lambda value:None,**kwargs)
    assert result['status']=='failed' and len(client.response_traces)==1


def test_v5_annotation_import_both_global_tasks_and_no_split_overlap(tmp_path):
    rows=[]
    for split,color in [('train','red'),('val','blue')]:
        image=tmp_path/(split+'.png');Image.new('RGB',(10,10),color).save(image)
        r=record();r['images_id']=image.name;r['layout']=dict(layout_type='single',complete=True,issues=[])
        for task in ['layout','chart_type','coordinate']:
            response={k:v for k,v in r.items() if k in {'schema_version','images_id','image_son_id',task}}
            context={'chart_type':r['chart_type']} if task=='coordinate' else {}
            if task=='coordinate':response['coordinate']={k:v for k,v in r['coordinate'].items() if k!='bindings'}
            rows.append(dict(task=task,image=str(image),images_id=image.name,image_son_id=None,response=response,
                context=context,source_id=split,source_image=str(image),source_sha256=file_hash(image),split=split,
                group_keys=['template:'+split],context_kind='gt',review={'visible_content_verified':True,'raw_text_verified':True}))
    source=tmp_path/'annotation.jsonl';source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=prepare_annotations(source,tmp_path/'prepared',holdout={'source_ids':[],'image_sha256':[]})
    assert len(result['counts'])==6 and all(v==1 for v in result['counts'].values())
    assert result['train_ready'] is False
    for row in rows:
        row['group_keys']=['template:same']
    source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='cross-split'):
        prepare_annotations(source,tmp_path/'leaky',holdout={'source_ids':[],'image_sha256':[]})


def test_http_rejection_retains_backend_reason(tmp_path,monkeypatch):
    import requests
    from scr.vlm.client import VLMHTTPClient
    source=tmp_path/'image.png';Image.new('RGB',(16,16),'white').save(source)
    response=requests.Response();response.status_code=400
    response._content=b'{"error":{"message":"unsupported structured schema"}}'
    monkeypatch.setattr('scr.vlm.client.requests.post',lambda *a,**kw:response)
    client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    result=client.complete_json(source,user_prompt='test',model='test',
        response_schema=json.loads((SCHEMAS/'chart_type.schema.json').read_text()),
        response_schema_name=TRACE_PREFIX+'_chart_type',training_message_format=True,
        system_prompt=system_prompt(),response_validator=lambda value:None)
    assert result['status']=='failed'
    trace=client.response_traces[0]
    assert trace['http_status']==400 and trace['error_category']=='transport'
    assert trace['transport_error_response']['error']['message']=='unsupported structured schema'


def test_full_parameter_audit_rejects_frozen_or_omitted_parameters():
    import torch
    from scr.vlm.training import audit_parameters
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.language_model=torch.nn.Linear(2,2)
            self.visual=torch.nn.ModuleDict({'encoder':torch.nn.Linear(2,2),'merger':torch.nn.Linear(2,2)})
    model=Model()
    optimizer=torch.optim.AdamW(model.language_model.parameters())
    with pytest.raises(ValueError,match='omits'):
        audit_parameters(model,optimizer)
    model.visual['encoder'].weight.requires_grad_(False)
    with pytest.raises(ValueError,match='frozen'):
        audit_parameters(model)


def test_wire_overlay_keeps_authoritative_schema_and_full_text():
    from scr.vlm.client import wire_schema
    schema=json.loads((SCHEMAS/'coordinate.schema.json').read_text())
    original=copy.deepcopy(schema);wire=wire_schema(schema)
    assert schema==original
    assert schema['properties']['images_id']['minLength']==1
    assert 'minLength' not in wire['properties']['images_id']
    assert 'pattern' not in wire['properties']['images_id']
    assert all(axis['properties']['axis_id']['pattern']==r'^[A-Za-z][A-Za-z0-9_.-]*$'
               for axis in wire['$defs']['Axis']['anyOf'])
    assert list(wire['properties'])==['schema_version','images_id','image_son_id','coordinate']
    assert list(wire['$defs']['CoordinateObservation']['properties'])[:2]==['axes','systems']
    value={k:v for k,v in record().items() if k in {'schema_version','images_id','image_son_id','coordinate'}}
    value['coordinate']={k:v for k,v in value['coordinate'].items() if k!='bindings'}
    value['coordinate']['axes'][0]['title']='Capacity retention (%)'
    validate('coordinate',value)
    value['coordinate']['axes'][0]['title']='   '
    with pytest.raises(ValueError):validate('coordinate',value)


def test_causal_serializer_and_wire_declare_discriminators_first():
    from scr.vlm.messages import serialize_response
    from scr.vlm.client import wire_schema
    r=record();text,spans=serialize_with_spans(r)
    assert text==serialize_response(r)
    assert text.index('"entries":') < text.index('"series":')
    assert text.index('"type":') < text.index('"component_id":')
    assert text.index('"systems":') < text.index('"bindings":')
    assert text.index('"status":') < text.index('"series_ids":')
    schema=wire_schema(json.loads((SCHEMAS/'semantic_record.schema.json').read_text()))
    assert list(schema['$defs']['Bar']['properties'])[0]=='type'
    assert list(schema['$defs']['SeriesResolved']['properties'])[0]=='status'


def test_request_bound_generation_cannot_invent_components_or_axis_roles():
    from scr.vlm.client import wire_schema
    r=record();value={k:v for k,v in r.items() if k in {'schema_version','images_id','image_son_id','coordinate'}}
    value['coordinate']={k:v for k,v in value['coordinate'].items() if k!='bindings'}
    context=dict(images_id='test.png',image_son_id=None,chart_type=r['chart_type'])
    schema=wire_schema(json.loads((SCHEMAS/'coordinate.schema.json').read_text()),request_context=context)
    validator=Draft202012Validator(schema);validator.validate(value)
    for invented in ([],[dict(component_id='invented',binding=dict(status='unknown'))]):
        bad=copy.deepcopy(value);bad['coordinate']['bindings']=invented
        assert not validator.is_valid(bad)
    bad=copy.deepcopy(value);bad['coordinate']['axes'][0]['side']='right'
    assert not validator.is_valid(bad)
    bad=copy.deepcopy(value);bad['images_id']='other.png'
    assert not validator.is_valid(bad)


def test_context_footer_preserves_y_scan_rule_after_chart_observation():
    text=build_user_text('coordinate',images_id='test.png',context={'chart_type':record()['chart_type']})
    assert text.index('COMMITTED_CONTEXT_JSON') < text.index('执行前最后核对')
    assert 'tick_labels[0]' in text and '不补等差数列' in text

