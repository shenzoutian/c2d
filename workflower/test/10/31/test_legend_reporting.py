"""CPU-only report checks for legend observation and structural inheritance."""
import copy
import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from scr.route.reporting import _legend_binding_panels, _snapshot_matching, write_report
from scr.route.contracts.bindings import InstanceBinding
from scr.route.legend_binding import FORMAT
from scr.route.contracts.semantic import TRACE_PREFIX


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def legend_archive(tmp_path):
    trace=tmp_path/'trace';base=trace/'views/v/mask';archive=base/'legend_binding'
    def image(relative, role, mode='L', size=(12,8)):
        path=archive/relative;path.parent.mkdir(parents=True,exist_ok=True)
        Image.new(mode,size,40).save(path)
        return dict(role=role,path=str(path),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rgb=image('original-rgb.png','original_rgb','RGB')
    symbol=image('entry-0000/symbol.png','symbol')
    contexts=[image('entry-0000/context-rgb.png','symbol_context_rgb','RGB',(6,4)),
              image('entry-0000/context-mask.png','symbol_context_mask','L',(6,4))]
    hint=image('entry-0000/context-highlight.png','symbol_context_highlight','RGB',(6,4))
    focus=dict(images=contexts,source_images=[rgb,symbol],method='test_native_crop')
    highlight=dict(images=[hint],source_images=contexts,method='test_outer_ring')
    observation=dict(observation={'status':'readable','observed_text':'Series A'},
        source_file_sha256s=[rgb['file_sha256'],symbol['file_sha256']],
        context_file_sha256s=[i['file_sha256'] for i in contexts],
        highlight_file_sha256s=[hint['file_sha256']],request_sha256='legend-request',cache_hit=False)
    binding=dict(predicted_entry_id='predicted-0',status='resolved',entry_id='legend-0',series_id='series-a',
                 observed_text='Series A',candidates=[],reason='exact_legend_text_unique_series')
    entry=dict(predicted_entry_id='predicted-0',symbol_evidence=symbol,symbol_focus=focus,
               symbol_highlight=highlight,symbol_observation=observation,binding=binding)
    items=[]
    for number in range(2):
        target='target-'+str(number)
        masks=[image(target+'/'+role+'.png',role) for role in ('symbol','geometry','visible','axis_tick','end_a','end_b')]
        child_binding=dict(target_id=target,status='resolved' if number==0 else 'unassigned',
            entry_id='legend-0' if number==0 else None,series_id='series-a' if number==0 else None,
            observed_text='Series A',candidates=[],legend_binding=copy.deepcopy(binding),
            component_id='component-0' if number==0 else None,coordinate_id='coordinate-0' if number==0 else None,
            subseries_id='sub-0' if number==0 else None,reason=None if number==0 else 'component_coordinate_ambiguous')
        InstanceBinding.model_validate(child_binding)
        item=dict(target_id=target,child_id='child-'+str(number),group_id='parent-0',kind='scatter',
                  predicted_entry_id='predicted-0',mask_roles=['geometry','visible','axis_tick'],mask_evidence=masks,binding=child_binding)
        items.append(item);save(archive/target/'binding.json',item)
    record=dict(format=FORMAT,origin='iseg',semantic_sha256='semantic',
                original_rgb=rgb,legend_items=[entry],items=items)
    save(base/'bindings.json',record);save(archive/'entry-0000/binding.json',entry)
    save(archive/'entry-0000/request.json',dict(symbol_evidence=symbol,symbol_focus=focus,symbol_highlight=highlight,
        semantic={'issues':[{'path':'/legend/entries/0','reason':'literal pointer'}]}))
    trace_row=dict(task=TRACE_PREFIX+'_symbol_observation',request_sha256='legend-request',
        image_paths=[e['path'] for e in contexts+[hint]],image_sha256s=[e['file_sha256'] for e in contexts+[hint]],
        image_roles=[e['role'] for e in contexts+[hint]],http_status=200,status='accepted',raw_text='{"observed_text":"Series A"}')
    return trace,record,trace_row


def render(tmp_path, trace, traces, view=None):
    asset=tmp_path/'assets';asset.mkdir(exist_ok=True)
    receipt=_snapshot_matching(trace,'v',asset,'v')
    body,audit=_legend_binding_panels(receipt,trace/'views/v/mask/bindings.json',traces,tmp_path,lambda p,c:c,view)
    return receipt,body,audit


def test_one_legend_http_observation_is_shared_without_sending_child_geometry(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    view={'measurement':{'components':[dict(target_ids=['target-1'],status='held',
        reason='component_coordinate_ambiguous',rows=[])]}}
    _,body,audit=render(tmp_path,trace,[http],view)
    legend,*children=audit
    assert legend['transmission']=='http_response_verified'
    assert legend['inherited_target_ids']==['target-0','target-1'] and legend['inherited_child_count']==2
    assert all(row['transmission']=='not_sent_to_vlm' for row in children)
    assert children[1]['program_inheritance']['series_identity_known']
    assert children[1]['program_inheritance']['series_identity_preserved']
    assert children[1]['program_inheritance']['child_series_id']=='series-a'
    assert children[1]['program_inheritance']['measurement_series_id'] is None
    assert children[1]['program_inheritance']['component_id'] is None
    assert children[1]['cv_measurement_gates'][0]['status']=='held'
    assert 'SERIES KNOWN: series-a' in body and 'inherited by 2 child targets' in body
    assert 'geometry · LOCAL MASK EVIDENCE / NOT SENT TO VLM' in body
    assert 'visual_consistency' not in body and 'target_legend_highlight' not in body
    assert legend['observation']['origin_requests'][0]['raw_text']==http['raw_text']
    assert 'Known legend series was not preserved' not in body


def test_ambiguous_measurement_keeps_nested_series_and_aggregated_cv_rows_are_per_child(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    binding=record['items'][1]['binding'];binding.update(status='ambiguous',reason='multiple_components_for_predicted_kind',
        candidates=[dict(entry_id='legend-0',series_id='series-a',component_id='component-'+str(n),
                         subseries_id='sub-'+str(n),coordinate_id='coordinate-0') for n in range(2)])
    InstanceBinding.model_validate(binding)
    save(trace/'views/v/mask/bindings.json',record)
    rows=[dict(target_id=target,released=True,measurement_valid=True) for target in ['target-0','target-0','target-1']]
    view={'measurement':{'components':[dict(target_ids=['target-0','target-1'],status='held',rows=rows)]}}
    _,body,audit=render(tmp_path,trace,[http],view)
    assert audit[2]['program_inheritance']['series_identity_preserved']
    assert audit[2]['program_inheritance']['child_binding_status']=='ambiguous'
    assert audit[2]['program_inheritance']['measurement_series_id'] is None
    assert audit[1]['cv_measurement_gates'][0]['candidate_rows']==2
    assert audit[2]['cv_measurement_gates'][0]['candidate_rows']==1
    assert audit[2]['cv_measurement_gates'][0]['component_candidate_rows']==3
    assert 'Known legend series was not preserved' not in body


def test_legend_snapshot_relocates_entry_and_child_images_without_rewriting_semantic_paths(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    receipt,_,_=render(tmp_path,trace,[http]);copied=json.loads(receipt.read_text())
    paths=[copied['original_rgb'],copied['legend_items'][0]['symbol_evidence']]
    for key in ('symbol_focus','symbol_highlight'):
        paths+=copied['legend_items'][0][key]['images']+copied['legend_items'][0][key]['source_images']
    paths+=copied['items'][0]['mask_evidence']
    for evidence in paths:
        assert not Path(evidence['path']).is_absolute()
        path=(receipt.parent/evidence['path']).resolve()
        assert path.is_relative_to(tmp_path/'assets') and path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==evidence['file_sha256']
    request=json.loads((tmp_path/'assets/v-legend-binding/entry-0000/request.json').read_text())
    assert request['semantic']['issues'][0]['path']=='/legend/entries/0'
    assert not Path(request['symbol_evidence']['path']).is_absolute()


@pytest.mark.parametrize('fault',['http','roles','hash','path','request','two_images'])
def test_legend_requires_exact_three_image_http_origin(tmp_path,fault):
    trace,record,http=legend_archive(tmp_path)
    if fault=='http':http['http_status']=None
    elif fault=='roles':http['image_roles'][2]='geometry'
    elif fault=='hash':http['image_sha256s'][2]='wrong'
    elif fault=='path':http['image_paths'][2]='/other/hint.png'
    elif fault=='request':http['request_sha256']='another-request'
    else:
        for key in ('image_roles','image_paths','image_sha256s'):http[key]=http[key][:2]
    _,body,audit=render(tmp_path,trace,[http])
    assert audit[0]['transmission']=='unconfirmed' and 'PREPARED ONLY' in body
    assert all(row['transmission']=='not_sent_to_vlm' for row in audit[1:])


def test_historical_matching_trace_does_not_prove_current_legend_or_child_transmission(tmp_path):
    trace,record,http=legend_archive(tmp_path);http['task']='f2d_v4_mask_matching'
    _,body,audit=render(tmp_path,trace,[http])
    assert audit[0]['transmission']=='unconfirmed'
    assert all(row['transmission']=='not_sent_to_vlm' for row in audit[1:])


def test_missing_child_inheritance_is_exposed_without_erasing_known_legend_series(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    record['items'][1]['binding']['series_id']=None
    record['items'][1]['binding'].pop('legend_binding')
    save(trace/'views/v/mask/bindings.json',record)
    _,body,audit=render(tmp_path,trace,[http])
    inheritance=audit[2]['program_inheritance']
    assert inheritance['series_identity_known'] and not inheritance['series_identity_preserved']
    assert not inheritance['nested_legend_binding_matches_source']
    assert 'Known legend series was not preserved' in body


def test_legend_without_children_and_duplicate_legend_ids_are_visible(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    record['items']=[];save(trace/'views/v/mask/bindings.json',record)
    _,body,audit=render(tmp_path,trace,[http])
    assert len(audit)==1 and audit[0]['inherited_child_count']==0 and 'inherited by 0 child targets' in body
    record['legend_items'].append(copy.deepcopy(record['legend_items'][0]))
    save(trace/'views/v/mask/bindings.json',record)
    with pytest.raises(ValueError,match='Duplicate predicted legend'):render(tmp_path,trace,[http])


def test_parent_without_child_is_not_counted_as_inherited_child(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    record['items']=record['items'][:1];record['items'][0]['child_id']=None
    save(trace/'views/v/mask/bindings.json',record)
    _,_,audit=render(tmp_path,trace,[http])
    assert audit[0]['inherited_child_count']==0
    assert audit[0]['associated_target_ids']==['target-0']
    assert audit[1]['program_inheritance']['series_identity_known']


def test_empty_symbol_does_not_claim_prepared_or_sent_images(tmp_path):
    trace,record,http=legend_archive(tmp_path)
    entry=record['legend_items'][0]
    entry.pop('symbol_focus');entry.pop('symbol_highlight')
    entry['symbol_observation']={'error':'empty_symbol_mask'}
    save(trace/'views/v/mask/bindings.json',record)
    _,body,audit=render(tmp_path,trace,[http])
    assert audit[0]['transmission']=='not_prepared' and audit[0]['roles']==[]
    assert 'NO LEGEND CONTEXT PREPARED' in body


def test_corrupt_snapshot_is_not_presented_as_verified_legend_input(tmp_path):
    trace,record,http=legend_archive(tmp_path);receipt,_,_=render(tmp_path,trace,[http])
    entry=json.loads(receipt.read_text())['legend_items'][0]
    (receipt.parent/entry['symbol_highlight']['images'][0]['path']).write_bytes(b'bad')
    with pytest.raises(ValueError,match='SHA differs'):
        _legend_binding_panels(receipt,trace/'views/v/mask/bindings.json',[http],tmp_path,lambda p,c:c)


def test_full_current_report_uses_legend_and_inheritance_summary_not_old_matching(tmp_path):
    trace,record,http=legend_archive(tmp_path);image=Path(record['original_rgb']['path'])
    save(trace/'provider_traces.json',[http])
    save(trace/'result.json',dict(status='held',views=[dict(view_id='v',view={'image_path':str(image)},
        status='held',reason='component_coordinate_ambiguous',measurement={'components':[]})]))
    path=write_report(tmp_path,[dict(sample_id='sample',role='benchmark',image_path=str(image),trace_dir=str(trace),
        prediction_path=str(trace/'result.json'))],{})
    sample=json.loads((tmp_path/'report-summary.json').read_text())['samples'][0]
    assert len(sample['legend_transmissions'])==1 and len(sample['instance_inheritance'])==2
    assert 'matching_transmissions' not in sample
    assert 'Legend-only observation and program inheritance' in path.read_text()
    assert 'visual_consistency' not in path.read_text()
