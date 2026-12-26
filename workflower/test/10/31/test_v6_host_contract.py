"""CPU regression for the single ISeg-owned physical identity graph."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from scr.route.contracts.semantic import MODELS,VERSION,CoordinateResponse,export_schemas,validate
from scr.route.contracts.bindings import SymbolObservationResponse,resolve_legend_binding,validate_legend_binding,derive_instance_binding
from scr.vlm.messages import TASKS,build_user_text
from scr.vlm.runtime import VLMRuntime


def observation(text='Alpha'):
    return dict(status='readable',uniqueness='unique',observed_text=text,candidate_texts=[],
        color=dict(description=None,rgb_hint=None),reason=None)


def graph():
    def component(eid,cid):
        return dict(type='curve',component_id=cid,subseries_id=cid,
            provenance=dict(source='iseg',predicted_entry_id=eid,group_id='parent-'+eid,child_id=cid),
            color=dict(description=None,rgb_hint=None),line_style='unknown')
    return dict(schema_version=VERSION,images_id='image.png',image_son_id=None,
        chart_type=dict(types=['curve'],other_types=[],complete=True),
        legend=dict(entries=[dict(entry_id=eid,text='Alpha',label_role='series',
            binding=dict(status='resolved',series_ids=[eid])) for eid in ('e1','e2')],
            series=[dict(series_id='e1',predicted_entry_id='e1',components=[component('e1','c1'),component('e1','c2')]),
                dict(series_id='e2',predicted_entry_id='e2',components=[])],complete=True),
        coordinate=dict(axes=[dict(axis_id='x',dimension='x',side='bottom',title=None,unit_raw=None,
            scale_type='linear',increasing_towards='right', tick_labels_order='left_to_right',tick_labels=['0','1'],sequence_complete=True,annotations=[])],
            systems=[dict(coordinate_id='xy',x_axis_id='x',y_axis_id=None)],
            bindings=[dict(component_id=cid,binding=dict(status='resolved',coordinate_id='xy')) for cid in ('c1','c2')],complete=True))


def target(cid='c1'):
    return dict(target_id=cid,group_id='parent-e1',child_id=cid,kind='curve',predicted_entry_id='e1')


def test_same_label_different_native_entries_remain_distinct_and_empty_series_survives():
    semantic=graph();validate('semantic_record',semantic)
    for eid in ('e1','e2'):
        binding=resolve_legend_binding(eid,{'observation':observation()},semantic)
        assert binding['entry_id']==eid and binding['series_id']==eid
        assert binding['status']=='resolved'
    assert semantic['legend']['series'][1]['components']==[]


def test_same_kind_siblings_bind_their_own_physical_child_instead_of_competing():
    semantic=graph();legend=resolve_legend_binding('e1',{'observation':observation()},semantic)
    for cid in ('c1','c2'):
        result=derive_instance_binding(target(cid),legend,semantic)
        assert result['status']=='resolved' and result['component_id']==result['subseries_id']==cid
        assert result['coordinate_id']=='xy'


@pytest.mark.parametrize('field,value',[('group_id','other-parent'),('child_id','c2'),('predicted_entry_id','e2')])
def test_child_provenance_cannot_be_reassigned(field,value):
    semantic=graph();legend=resolve_legend_binding('e1',{'observation':observation()},semantic)
    semantic['legend']['series'][0]['components'][0]['provenance'][field]=value
    with pytest.raises(ValueError):derive_instance_binding(target(),legend,semantic)


def test_coordinate_ambiguity_preserves_known_legend_and_one_child_identity_in_candidates():
    semantic=graph();semantic['coordinate']['systems'].append(dict(coordinate_id='other',x_axis_id=None,y_axis_id='y'))
    semantic['coordinate']['axes'].append(dict(axis_id='y',dimension='y',side='left',title=None,unit_raw=None,
        scale_type='linear',increasing_towards='up', tick_labels_order='top_to_bottom',tick_labels=['1','0'],sequence_complete=True,annotations=[]))
    semantic['coordinate']['bindings'][0]['binding']=dict(status='ambiguous',candidate_coordinate_ids=['xy','other'])
    legend=resolve_legend_binding('e1',{'observation':observation()},semantic)
    value=derive_instance_binding(target(),legend,semantic)
    assert value['status']=='ambiguous' and value['legend_binding']['series_id']=='e1'
    assert {c['component_id'] for c in value['candidates']}=={'c1'}
    assert {c['coordinate_id'] for c in value['candidates']}=={'xy','other'}


def test_local_multiple_labels_remain_ambiguous_without_composed_text_or_series_choice():
    receipt={'observation':dict(observation(),status='unassigned',uniqueness='ambiguous',observed_text=None,candidate_texts=['Alpha','Beta'])}
    SymbolObservationResponse.model_validate(receipt)
    semantic=graph();semantic['legend']['entries'][0].update(text=None,binding=dict(status='unknown'))
    legend=resolve_legend_binding('e1',receipt,semantic)
    assert legend['status']=='ambiguous' and legend['entry_id'] is None and legend['observed_text'] is None
    binding=derive_instance_binding(target(),legend,semantic)
    assert binding['status']=='ambiguous' and binding['candidates']==[]
    assert receipt['observation']['candidate_texts']==['Alpha','Beta']


@pytest.mark.parametrize('change',[
    {'uniqueness':'ambiguous'}, {'candidate_texts':['Alpha','Beta']}, {'uniqueness':'none'},
    {'status':'unassigned'}, {'status':'unassigned','observed_text':None,'uniqueness':'ambiguous','candidate_texts':['Alpha',' Alpha ']},
    {'entry_id':'e1'}, {'components':[]}, {'bbox':[0,0,1,1]},
])
def test_observation_rejects_ambiguous_readable_and_identity_fields(change):
    with pytest.raises(ValueError):SymbolObservationResponse.model_validate({'observation':{**observation(),**change}})


def test_binding_rejects_second_text_read_and_forged_semantic_identity():
    receipt={'observation':observation()};semantic=graph()
    binding=resolve_legend_binding('e1',receipt,semantic)
    forged=deepcopy(binding);forged.update(entry_id='e2',series_id='e2')
    with pytest.raises(ValueError):validate_legend_binding(forged,receipt,semantic)
    semantic['legend']['entries'][0]['text']=' Alpha '
    with pytest.raises(ValueError,match='frozen local legend text'):resolve_legend_binding('e1',receipt,semantic)


def test_semantic_record_requires_child_identity_and_entry_ownership():
    for mutation in ('component','subseries','series','entry','unassigned'):
        semantic=graph()
        if mutation in ('component','subseries'):semantic['legend']['series'][0]['components'][0][mutation+'_id']='fabricated'
        elif mutation=='series':semantic['legend']['series'][0]['series_id']='invented'
        elif mutation=='entry':semantic['legend']['entries'][0]['binding']['series_ids']=['e2']
        else:semantic['legend']['unassigned_components']=[]
        with pytest.raises(ValueError):validate('semantic_record',semantic)


def test_coordinate_observation_has_no_component_bindings_or_legend_context():
    semantic=graph();coordinate={k:v for k,v in semantic['coordinate'].items() if k!='bindings'}
    envelope={k:semantic[k] for k in ('schema_version','images_id','image_son_id')}
    validate('coordinate',{**envelope,'coordinate':coordinate})
    with pytest.raises(ValueError):validate('coordinate',{**envelope,'coordinate':semantic['coordinate']})
    assert 'ComponentBinding' not in CoordinateResponse.model_json_schema().get('$defs',{})
    prompt=build_user_text('coordinate',images_id='image.png',context={'chart_type':semantic['chart_type']})
    assert 'COMMITTED_CONTEXT_JSON' in prompt
    with pytest.raises(ValueError):build_user_text('coordinate',images_id='image.png',context={'legend':semantic['legend']})


def test_global_legend_and_combined_vlm_semantic_interfaces_are_removed():
    import scr.vlm.messages as messages
    import scr.route.contracts.semantic as contracts
    assert TASKS==('layout','chart_type','coordinate')
    assert not hasattr(VLMRuntime,'semantic') and not hasattr(messages,'join_semantic')
    assert not hasattr(contracts,'LegendResponse') and not hasattr(contracts,'UnknownComponent')
    root=Path(__file__).resolve().parents[3]
    assert not (root/'scr/vlm/prompts/legend.txt').exists()
    assert not (root/'scr/route/schema/legend.schema.json').exists()
    with pytest.raises(ValueError):build_user_text('legend',images_id='image.png')


@pytest.mark.parametrize('receipt',[
    {'error':'empty_symbol_mask'},
    {'observation':dict(observation(),status='unreadable',uniqueness='none',observed_text=None)},
    {'observation':dict(observation(),status='unassigned',uniqueness='ambiguous',observed_text=None,candidate_texts=['Alpha','Beta'])},
])
def test_failed_or_ambiguous_local_evidence_cannot_keep_a_resolved_host_label(receipt):
    with pytest.raises(ValueError,match='cannot establish a Host label'):
        resolve_legend_binding('e1',receipt,graph())


@pytest.mark.parametrize('kind',['curve','scatter','bar'])
def test_native_iseg_colon_child_ids_survive_host_composition_and_binding(kind):
    from scr.route.semantic_graph import build_semantic_record
    eid='entry-003';pid=f'{eid}:{kind}'
    cids=[f'{pid}:child-{number:04d}' for number in (99,64)]
    index=dict(sample_id='panel',entries=[dict(entry_id=eid)],
        parents=[dict(parent_id=pid,entry_id=eid,kind=kind,children=[dict(child_id=cid) for cid in cids])])
    geometry=dict(instances=[dict(children=[dict(child_id=cid,orientation_evidence=dict(orientation='vertical')) for cid in cids])])
    coordinate={k:v for k,v in graph()['coordinate'].items() if k!='bindings'}
    record=build_semantic_record(index,[dict(predicted_entry_id=eid,symbol_observation=dict(observation=observation()))],
        dict(types=[kind],other_types=[],complete=True),coordinate,
        images_id='image.png',image_son_id='panel',geometry=geometry)
    validate('semantic_record',record)
    components=record['legend']['series'][0]['components']
    assert [c['component_id'] for c in components]==[c['subseries_id'] for c in components]==cids
    assert [c['component_id'] for c in record['coordinate']['bindings']]==cids
    legend=resolve_legend_binding(eid,dict(observation=observation()),record)
    for cid in cids:
        native=dict(target_id=cid,group_id=pid,child_id=cid,kind=kind,predicted_entry_id=eid)
        result=derive_instance_binding(native,legend,record)
        assert result['status']=='resolved' and result['component_id']==result['subseries_id']==cid


@pytest.mark.parametrize('field',['axis_id','coordinate_id'])
def test_vlm_local_axis_and_system_ids_do_not_adopt_physical_colon_ids(field):
    semantic=graph();coordinate={k:v for k,v in semantic['coordinate'].items() if k!='bindings'}
    if field=='axis_id':
        coordinate['axes'][0]['axis_id']='axis:invalid'
        coordinate['systems'][0]['x_axis_id']='axis:invalid'
    else:coordinate['systems'][0]['coordinate_id']='system:invalid'
    envelope={k:semantic[k] for k in ('schema_version','images_id','image_son_id')}
    with pytest.raises(ValueError):validate('coordinate',{**envelope,'coordinate':coordinate})


def test_shipped_schemas_are_exactly_the_exported_contract(tmp_path):
    """Every pinned schema file, and nothing else, is what the contracts export.

    run.py export-schemas is the only writer, so this test fails if a schema is
    hand-edited, dropped or added without regenerating it.
    """
    from scr.vlm.release import SCHEMAS
    written=export_schemas(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir())==written
    assert sorted(p.name for p in SCHEMAS.iterdir())==written
    for name in written:
        assert json.loads((SCHEMAS/name).read_text())==json.loads((tmp_path/name).read_text()),name
