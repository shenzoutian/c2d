"""Candidate-free legend observation and actual wire-schema checks; CPU only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from scr.route.contracts.bindings import (
    SymbolObservation,SymbolObservationResponse,
)
from scr.vlm.client import VLMHTTPClient,wire_schema
from scr.vlm.focus import create_symbol_focus
from scr.vlm.highlight import create_symbol_highlight
from scr.vlm.messages import ROOT,system_prompt
from scr.vlm.serialization import ordered_response
from scr.vlm.symbol import observe_symbol
from scr.route.contracts.semantic import TRACE_PREFIX


def observation(status='readable',text='Specimen 1'):
    return dict(observed_text=text,candidate_texts=[],color=dict(description=None,rgb_hint=None),reason=None,
        uniqueness='unique' if status=='readable' else 'none',status=status)


def release():
    return SimpleNamespace(prompts={name:(ROOT/'prompts'/f'{name}.txt').read_text().strip()
        for name in ('system','symbol_observation')},
        processor=json.loads((ROOT/'processor.json').read_text()))


def focus(tmp_path):
    rgb=Image.new('RGB',(260,100),'white');mask=Image.new('L',rgb.size)
    rgb.putpixel((130,50),(0,80,160));mask.putpixel((130,50),127)
    image=tmp_path/'image.png';symbol=tmp_path/'symbol.png'
    rgb.save(image);mask.save(symbol)
    return create_symbol_focus(image,symbol,tmp_path/'focus')


@pytest.mark.parametrize('status,text',[
    ('readable','Specimen 1'),('readable','试样 甲'),('readable','  Specimen 1  '),
    ('unreadable',None),('unassigned',None),
])
def test_observation_canonical_states_preserve_text(status,text):
    value={'observation':observation(status,text)}
    assert SymbolObservationResponse.model_validate(value).model_dump()==value
    Draft202012Validator(SymbolObservationResponse.model_json_schema()).validate(value)


@pytest.mark.parametrize('change',[
    {'status':'readable','observed_text':None},
    {'status':'readable','observed_text':''},
    {'status':'readable','observed_text':' \t\n'},
    {'status':'unreadable','observed_text':'Specimen 1'},
    {'status':'unassigned','observed_text':'null'},
    {'status':'resolved'}, {'observed_text':123}, {'reason':123},
    {'entry_id':'e1'}, {'bbox':[0,0,1,1]},
])
def test_observation_rejects_state_conflicts_and_any_identity_or_location(change):
    value={'observation':dict(observation(),**change)}
    with pytest.raises(ValueError):SymbolObservationResponse.model_validate(value)
    assert not Draft202012Validator(SymbolObservationResponse.model_json_schema()).is_valid(value)


def test_observation_schema_file_and_actual_xgrammar_state_constraints():
    import xgrammar as xgr
    from test_vlm_generation import installed_vllm_schema_guard
    canonical=SymbolObservationResponse.model_json_schema()
    assert json.loads((ROOT.parent/'route/schema/symbol_observation.schema.json').read_text())==canonical
    schema=wire_schema(canonical)
    assert not installed_vllm_schema_guard()(schema)
    xgr.Grammar.from_json_schema(schema)
    info=xgr.TokenizerInfo([bytes([i]) for i in range(256)],stop_token_ids=[])
    compiled=xgr.GrammarCompiler(info,max_threads=1).compile_json_schema(schema,any_whitespace=False)
    def accepts(value):
        matcher=xgr.GrammarMatcher(compiled,terminate_without_stop_token=True)
        return matcher.accept_string(json.dumps(ordered_response(value))) and matcher.is_terminated()
    for status,text in [('readable','Specimen 1'),('readable','试样甲'),('unreadable',None),('unassigned',None)]:
        assert accepts({'observation':observation(status,text)})
    for status,text in [('readable',None),('unreadable','Specimen 1'),('unassigned','null')]:
        assert not accepts({'observation':observation(status,text)})
    # Safe basic strings are generated; nonempty/whitespace remains strict Host validation.
    empty={'observation':observation('readable','')}
    assert accepts(empty)
    with pytest.raises(ValueError):SymbolObservationResponse.model_validate(empty)
    for branch in schema['$defs']['SymbolObservation']['anyOf']:
        assert list(branch['properties'])==['observed_text','candidate_texts','color','reason','uniqueness','status']


def test_observation_sends_native_context_and_derived_cue_with_complete_trace(tmp_path,monkeypatch):
    import scr.vlm.client as client_module
    evidence=focus(tmp_path);highlight=create_symbol_highlight(evidence,tmp_path/'highlight');captured=[]
    value={'observation':observation()}
    class Response:
        status_code=200
        def raise_for_status(self):pass
        def json(self):return dict(choices=[dict(finish_reason='stop',message=dict(content=json.dumps(ordered_response(value))))],usage={'completion_tokens':20})
    def post(url,**kwargs):captured.append(kwargs['json']);return Response()
    monkeypatch.setattr(client_module.requests,'post',post)
    client=VLMHTTPClient(base_url='http://cpu.invalid/v1',release=release())
    assert observe_symbol(client,client.release,'cpu-fixture',evidence,highlight)==observation()
    assert len(captured)==1
    payload=captured[0];content=payload['messages'][1]['content']
    assert payload['max_tokens']==768 and payload['temperature']==0
    assert payload['messages'][0]['content']==system_prompt(client.release)
    assert [block['type'] for block in content]==['text','image_url']*3+['text']
    assert 'symbol_context_rgb' in content[0]['text'] and 'symbol_context_mask' in content[2]['text']
    assert content[-1]['text']==client.release.prompts['symbol_observation']
    assert 'COMMITTED_CONTEXT_JSON' not in str(content) and 'MATCH_REQUEST_JSON' not in str(content)
    trace=client.response_traces[0]
    assert trace['status']=='accepted' and trace['raw_text']==json.dumps(ordered_response(value))
    assert trace['image_paths']==[item['path'] for item in evidence['images']+highlight['images']]
    assert trace['image_sha256s']==[item['file_sha256'] for item in evidence['images']+highlight['images']]
    assert trace['image_roles']==['symbol_context_rgb','symbol_context_mask','symbol_context_highlight']
    assert trace['image_canvas_groups']==[0,0,0]
    assert trace['task']==TRACE_PREFIX+'_symbol_observation' and len(trace['request_sha256'])==64


def test_observation_does_not_send_request_context_or_normalize_text(tmp_path):
    evidence=focus(tmp_path);highlight=create_symbol_highlight(evidence,tmp_path/'highlight')
    class Client:
        max_attempts=1
        def complete_json(self,image,**kwargs):
            assert 'request_context' not in kwargs
            assert image==Path(evidence['images'][0]['path'])
            assert kwargs['additional_image_paths']==[Path(evidence['images'][1]['path']),Path(highlight['images'][0]['path'])]
            return dict(observation=observation(text='  Specimen 1  '),status='ok')
    assert observe_symbol(Client(),release(),'cpu',evidence,highlight)['observed_text']=='  Specimen 1  '


@pytest.mark.parametrize('fault',['source_identity','swapped_roles','derived_pixel'])
def test_observation_rejects_bad_evidence_before_request(tmp_path,fault):
    evidence=focus(tmp_path);highlight=create_symbol_highlight(evidence,tmp_path/'highlight')
    if fault=='source_identity':evidence['source_images'][0]['file_sha256']='0'*64
    elif fault=='swapped_roles':evidence['images'].reverse()
    else:
        item=evidence['images'][1];path=Path(item['path'])
        with Image.open(path) as opened:changed=opened.copy()
        changed.putpixel((0,0),255);changed.save(path)
        item.update(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            pixel_sha256=hashlib.sha256(changed.tobytes()).hexdigest())
    class Client:
        max_attempts=1
        def complete_json(self,*args,**kwargs):raise AssertionError('must not send invalid evidence')
    with pytest.raises(ValueError):observe_symbol(Client(),release(),'cpu',evidence,highlight)


@pytest.mark.parametrize('result',[
    dict(status='failed',error='HTTP rejection'),
    dict(status='ok',observation=observation('unreadable','Specimen 1')),
    dict(status='ok',observation={**observation(),'entry_id':'e1'}),
])
def test_observation_does_not_repair_failure_or_invalid_client_result(tmp_path,result):
    class Client:
        max_attempts=1
        def complete_json(self,*args,**kwargs):return deepcopy(result)
    evidence=focus(tmp_path);highlight=create_symbol_highlight(evidence,tmp_path/'highlight')
    with pytest.raises(ValueError):observe_symbol(Client(),release(),'cpu',evidence,highlight)


def test_release_exposes_two_global_observations_and_local_symbol_prompt(monkeypatch):
    import scr.vlm.release as module
    monkeypatch.setattr(module,'verify_release',lambda:dict(tasks=list(module.TASKS)))
    loaded=module.load_release()
    assert module.TASKS==('layout','chart_type','coordinate')
    assert tuple(loaded.schemas)==module.TASKS
    assert loaded.prompts['symbol_observation']==release().prompts['symbol_observation']


def test_symbol_prompt_reads_adjacent_label_without_requiring_text_inside_mask():
    prompt=release().prompts['symbol_observation']
    assert '通常不覆盖文字' in prompt and '高亮也不需要覆盖文字' in prompt
    assert '不能拼接多个标签' in prompt and '不评判该结构' in prompt
    assert '不得输出或索取候选 ID' in prompt
