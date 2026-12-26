"""CPU contracts for observing labels/text before semantic commitments.

These tests prove serialization/decoder compatibility, not visual model quality.
"""
from copy import deepcopy
import json
import pytest

from scr.route.contracts.semantic import CoordinateResponse,validate
from scr.route.contracts.bindings import SymbolObservationResponse
from scr.vlm.client import wire_schema
from scr.vlm.messages import serialize_response
from scr.vlm.serialization import ordered_response,ordered_schema
from scr.vlm.training import serialize_with_spans


def coordinate_response():
    return dict(schema_version='f2d.vlm.v7',images_id='panel.png',image_son_id=None,
        coordinate=dict(axes=[dict(axis_id='ay',dimension='y',side='left',title='Response (mV)',
            unit_raw='mV',scale_type='linear',increasing_towards='up', tick_labels_order='top_to_bottom',tick_labels=['7.0',None,'−3'],sequence_complete=True,
            annotations=['×10³'],category_groups=[])],
            systems=[dict(coordinate_id='xy',x_axis_id=None,y_axis_id='ay')],
            complete=True,issues=[dict(path='/axes/0/tick_labels/1',reason='unreadable')]))


def grammar_accepts(schema,payload):
    import xgrammar as xgr
    info=xgr.TokenizerInfo([bytes([i]) for i in range(256)],stop_token_ids=[])
    compiled=xgr.GrammarCompiler(info,max_threads=1).compile_json_schema(schema,any_whitespace=False)
    matcher=xgr.GrammarMatcher(compiled,terminate_without_stop_token=True)
    return matcher.accept_string(serialize_response(payload)) and matcher.is_terminated()


def test_coordinate_transcription_precedes_scale_without_changing_slots_or_spans():
    value=coordinate_response();original=deepcopy(value)
    expected=['axis_id','dimension','side','tick_labels_order','tick_labels','sequence_complete','title',
        'unit_raw','annotations','category_groups','scale_type','increasing_towards']
    ordered=ordered_response(value)
    assert list(ordered['coordinate']['axes'][0])==expected
    schema=wire_schema(CoordinateResponse.model_json_schema())
    for branch in schema['$defs']['Axis']['anyOf']:assert list(branch['properties'])==expected
    assert grammar_accepts(schema,value)
    validate('coordinate',ordered)
    text,spans=serialize_with_spans(value)
    assert text==serialize_response(value)
    start,end=spans['/coordinate/axes/0/tick_labels/1']
    assert text[start:end]=='null'
    start,end=spans['/coordinate/axes/0/tick_labels/2']
    assert text[start:end]=='−3'
    assert json.loads(text)==original and value==original


def test_module_relative_issue_paths_cover_empty_collections_without_repair():
    value=coordinate_response();body=value['coordinate']
    body.update(systems=[],complete=False)
    body['issues']=[dict(path='/systems',reason='incomplete')]
    validate('coordinate',value)
    for wrong in ['/coordinate/systems','/systems/0/coordinate_id','/bindings']:
        bad=deepcopy(value);bad['coordinate']['issues'][0]['path']=wrong
        with pytest.raises(ValueError,match='issue path does not exist'):validate('coordinate',bad)
        assert bad['coordinate']['issues'][0]['path']==wrong


def test_symbol_text_precedes_status_without_identity_commitment():
    value=dict(observation=dict(observed_text='Alpha',candidate_texts=[],color=dict(description=None,rgb_hint=None),
        reason='Label adjacent to marked symbol',uniqueness='unique',status='readable'))
    expected=['observed_text','candidate_texts','color','reason','uniqueness','status']
    assert list(ordered_response(value)['observation'])==expected
    schema=ordered_schema(SymbolObservationResponse.model_json_schema())
    for branch in schema['$defs']['SymbolObservation']['anyOf']:
        assert list(branch['properties'])==expected
    assert grammar_accepts(wire_schema(SymbolObservationResponse.model_json_schema()),value)
    text,_=serialize_with_spans(value)
    assert text==serialize_response(value) and json.loads(text)==value


def test_coordinate_order_is_shared_with_the_axis_contract():
    value=coordinate_response()
    schema=ordered_schema(CoordinateResponse.model_json_schema())
    expected=list(schema['$defs']['Axis']['properties'])
    assert list(ordered_response(value)['coordinate']['axes'][0])==expected
    assert expected[:3]==['axis_id','dimension','side']
    text,_=serialize_with_spans(value)
    assert text==serialize_response(value)
