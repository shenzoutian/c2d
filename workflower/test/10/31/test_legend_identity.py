"""Entry-authoritative identity and strict frozen-evidence derivation, CPU only."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from scr.route.contracts.bindings import (LegendBinding,InstanceBinding,Association,
    resolve_legend_binding,validate_legend_binding,derive_instance_binding,allowed_identities)
from test_v6_host_contract import graph as semantic,observation,target


def receipt(text='Alpha',status='readable'):
    value=observation(text)
    if status!='readable':value.update(status=status,uniqueness='none',observed_text=None)
    return dict(observation=value)


@pytest.mark.parametrize('text',['Alpha',' Alpha ','\nAlpha\t','alpha','Ａ','Alpha.','Series\t \nA'])
def test_single_local_read_is_preserved_exactly_without_second_global_matching(text):
    sem=semantic();sem['legend']['entries'][0]['text']=text
    result=resolve_legend_binding('e1',receipt(text),sem)
    assert result['status']=='resolved' and result['observed_text']==text
    assert result['series_id']=='e1'
    assert validate_legend_binding(result,receipt(text),sem).model_dump()==result


@pytest.mark.parametrize('status',['unreadable','unassigned'])
def test_unreadable_or_unassigned_observation_never_gets_identity(status):
    sem=semantic();sem['legend']['entries'][0].update(text=None,binding=dict(status='unknown'))
    legend=resolve_legend_binding('e1',receipt(status=status),sem)
    binding=derive_instance_binding(target(),legend,sem)
    assert legend['status']==binding['status']==status
    assert legend['observed_text'] is None and binding['series_id'] is None


def test_transport_error_is_not_an_observation():
    sem=semantic();sem['legend']['entries'][0].update(text=None,binding=dict(status='unknown'))
    legend=resolve_legend_binding('e1',{'error':'transport failed'},sem)
    assert legend['status']=='unassigned' and legend['observed_text'] is None
    with pytest.raises(ValueError):resolve_legend_binding('e1',dict(receipt(),error='failed'),sem)
    with pytest.raises(ValueError):resolve_legend_binding('e1',{},sem)


@pytest.mark.parametrize('relation',[
    {'status':'unknown'},
    {'status':'ambiguous','candidate_series_ids':['e1','e2']},
    {'status':'resolved','series_ids':['e1','e2']},
    {'status':'resolved','series_ids':['e2']},
])
def test_host_cannot_override_unique_observation_with_another_series_relation(relation):
    sem=semantic();sem['legend']['entries'][0]['binding']=relation
    with pytest.raises(ValueError):resolve_legend_binding('e1',receipt(),sem)


def test_unknown_coordinate_never_expands_to_available_system():
    sem=semantic();sem['coordinate']['bindings'][0]['binding']={'status':'unknown'}
    legend=resolve_legend_binding('e1',receipt(),sem)
    assert {edge['component_id'] for edge in allowed_identities(sem,'curve')}=={'c2'}
    binding=derive_instance_binding(target(),legend,sem)
    assert binding['status']=='unassigned' and binding['reason']=='component_coordinate_unassigned'
    assert binding['legend_binding']['series_id']=='e1' and binding['coordinate_id'] is None


@pytest.mark.parametrize('known_coordinate_count',[0,1,2])
def test_same_kind_component_cannot_borrow_its_siblings_known_coordinate(known_coordinate_count):
    sem=semantic()
    for item in sem['coordinate']['bindings'][known_coordinate_count:]:item['binding']={'status':'unknown'}
    legend=resolve_legend_binding('e1',receipt(),sem)
    for i,cid in enumerate(('c1','c2')):
        binding=derive_instance_binding(target(cid),legend,sem)
        assert binding['status']==('resolved' if i<known_coordinate_count else 'unassigned')
        assert binding['legend_binding']['series_id']=='e1'
        if i<known_coordinate_count:assert binding['component_id']==cid


@pytest.mark.parametrize('preflight',['empty_geometry_mask','measurement_preflight_failed'])
def test_preflight_does_not_erase_established_legend_identity(preflight):
    sem=semantic();legend=resolve_legend_binding('e1',receipt(),sem)
    binding=derive_instance_binding(target(),legend,sem,preflight_reason=preflight)
    assert binding['status']=='unassigned' and binding['reason']==preflight and binding['legend_binding']==legend


def test_no_child_still_retains_series_and_parent_target():
    sem=semantic();legend=resolve_legend_binding('e1',receipt(),sem)
    native=target();native.update(child_id=None,target_id=native['group_id'])
    binding=derive_instance_binding(native,legend,sem)
    assert binding['target_id']=='parent-e1' and binding['status']=='unassigned'
    assert binding['reason']=='predicted_parent_has_no_children' and binding['legend_binding']['series_id']=='e1'


def test_kind_mismatch_cannot_switch_component_or_series():
    sem=semantic();legend=resolve_legend_binding('e1',receipt(),sem)
    native=target();native['kind']='scatter'
    with pytest.raises(ValueError,match='native ISeg'):derive_instance_binding(native,legend,sem)


@pytest.mark.parametrize('fault',['reason','series_id','status','observed_text','candidates'])
def test_recomputation_rejects_forged_legend_binding(fault):
    sem=semantic();legend=resolve_legend_binding('e1',receipt(),sem)
    values={'reason':'invented','series_id':'other','status':'unassigned','observed_text':'B',
        'candidates':[dict(entry_id='e1',series_id='e1')]}
    legend[fault]=values[fault]
    with pytest.raises(ValueError):validate_legend_binding(legend,receipt(),sem)


def test_predicted_entry_link_cannot_be_replaced():
    with pytest.raises(ValueError):resolve_legend_binding('another-entry',receipt(),semantic())
    legend=resolve_legend_binding('e2',receipt(),semantic())
    with pytest.raises(ValueError,match='parent legend'):derive_instance_binding(target(),legend,semantic())


def test_schemas_match_current_models_and_retired_binding_fields_are_rejected():
    schema_dir=Path(__file__).resolve().parents[3]/'scr/route/schema'
    for name,model in [('legend_binding',LegendBinding),('instance_binding',InstanceBinding),('association',Association)]:
        assert json.loads((schema_dir/(name+'.schema.json')).read_text())==model.model_json_schema()
    assert not (schema_dir/'mask_binding.schema.json').exists()
    legend=resolve_legend_binding('e1',receipt(),semantic())
    old=derive_instance_binding(target(),legend,semantic());old['visual_consistency']={}
    with pytest.raises(ValueError):InstanceBinding.model_validate(old)
