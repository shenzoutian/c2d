"""CPU receipt tests: elapsed phases, failed attempts and unassessed coverage."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import requests

from scr.vlm.client import VLMHTTPClient
from scr.route.assembly import _initialization_stage
from scr.route.reporting import _performance_summary, _snapshot_mask_archive, write_report


@pytest.mark.parametrize('outcome', ['accepted', 'timeout', 'http_error', 'truncated', 'canonical_error', 'missing_image'])
def test_http_timing_preserves_success_and_failure_phases(tmp_path, monkeypatch, outcome):
    image=tmp_path/'input.png';Image.new('RGB',(12,8),'white').save(image)
    release=SimpleNamespace(prompts={'system':'fixed system'},processor={'api_mm_processor_kwargs':{}})
    client=VLMHTTPClient(base_url='http://test.invalid/v1',release=release)
    calls=[]
    def post(*args,**kwargs):
        calls.append(kwargs)
        if outcome=='timeout':raise requests.Timeout('timed out')
        response=requests.Response();response.status_code=503 if outcome=='http_error' else 200
        response._content=json.dumps(dict(choices=[dict(finish_reason='length' if outcome=='truncated' else 'stop',
            message={'content':'{"answer":"ok"}'})],usage={'prompt_tokens':12,'completion_tokens':5,'total_tokens':17})).encode()
        return response
    monkeypatch.setattr('scr.vlm.client.requests.post',post)
    def validate(value):
        if outcome=='canonical_error':raise ValueError('canonical reference failure')
    result=client.complete_json(image if outcome!='missing_image' else tmp_path/'absent.png',
        response_validator=validate,user_prompt='fixed task',model='test',response_schema_name='test_task',
        training_message_format=True,system_prompt='fixed system',response_schema={'type':'object',
            'properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False})
    assert result['status']==('ok' if outcome=='accepted' else 'failed')
    assert len(client.response_traces)==1
    trace=client.response_traces[0]
    assert trace['status']==('accepted' if outcome=='accepted' else 'failed')
    assert datetime.fromisoformat(trace['started_at']).utcoffset().total_seconds()==0
    assert datetime.fromisoformat(trace['finished_at'])>=datetime.fromisoformat(trace['started_at'])
    assert trace['elapsed_seconds']>=trace['encoding_seconds']>=0
    if outcome=='missing_image':
        assert not calls and trace['request_seconds'] is None and trace['validation_seconds'] is None
        assert trace['request_started_at'] is None and trace['error_category']=='request_preparation'
    else:
        assert len(calls)==1 and trace['request_seconds']>=0
        assert datetime.fromisoformat(trace['request_finished_at'])>=datetime.fromisoformat(trace['request_started_at'])
        assert trace['elapsed_seconds']>=sum(trace[key] or 0 for key in ('encoding_seconds','request_seconds','validation_seconds'))
        assert (trace['validation_seconds'] is None)==(outcome=='timeout')


def test_failed_initialization_persists_prior_stages_and_error(tmp_path):
    timings=[]
    with _initialization_stage(timings,tmp_path,'imports'):pass
    with pytest.raises(ValueError,match='weights unavailable'):
        with _initialization_stage(timings,tmp_path,'iseg_predictor'):
            raise ValueError('weights unavailable')
    receipt=json.loads((tmp_path/'initialization_timings.json').read_text())
    assert [r['status'] for r in receipt['stages']]==['complete','failed']
    assert 'weights unavailable' in receipt['stages'][1]['error']
    assert all(r['elapsed_seconds']>=0 and r['started_at'] and r['finished_at'] for r in receipt['stages'])
    assert 'excludes_external_VLM_server_startup' in receipt['scope']


def test_aggregates_expose_incomplete_timing_and_token_receipts_without_zero_fill():
    traces=[dict(task='coordinate',status='accepted',http_status=200,elapsed_seconds=2.,request_seconds=1.5,
        usage=dict(prompt_tokens=7,completion_tokens=3,total_tokens=10)),
        dict(task='coordinate',status='failed',error='older receipt has no times'),
        dict(task='symbol',status='accepted',http_status=200,elapsed_seconds=1.,request_seconds=.9,
            usage=dict(prompt_tokens=6,completion_tokens=2,total_tokens=8))]
    summary=_performance_summary(traces)
    assert summary['trace_count']==3 and summary['failed_count']==1 and summary['http_response_count']==2
    timing=summary['timings']['request_seconds']
    assert timing==dict(total=None,observed_sum=2.4,measured_count=2,missing_count=1)
    tokens=summary['tokens']['total_tokens']
    assert tokens==dict(total=None,observed_sum=18,measured_count=2,missing_count=1)
    assert summary['by_task']['symbol']['tokens']['total_tokens']['total']==8
    assert _performance_summary([])['timings']['elapsed_seconds']['total'] is None


def test_report_complete_execution_keeps_source_coverage_unknown_and_stage_receipts(tmp_path):
    image=tmp_path/'input.png';Image.new('RGB',(12,8),'white').save(image)
    trace=tmp_path/'trace';trace.mkdir()
    stages=[dict(stage='iseg',status='complete',elapsed_seconds=.8)]
    (trace/'result.json').write_text(json.dumps(dict(status='complete',coverage_status='complete',
        candidate_count=0,released_count=0,stage_timings=stages,views=[])))
    (trace/'provider_traces.json').write_text(json.dumps([dict(task='coordinate',status='accepted',
        http_status=200,elapsed_seconds=1.2,usage=dict(prompt_tokens=3,completion_tokens=2,total_tokens=5))]))
    initialization=[dict(stage='module_imports',status='complete',elapsed_seconds=.2)]
    (tmp_path/'run_manifest.json').write_text(json.dumps(dict(model_initialization_seconds=.5,
        initialization_timings=initialization,initialization_timing_scope='local_only')))
    html=write_report(tmp_path,[dict(sample_id='regression',role='showcase',image_path=str(image),
        trace_dir=str(trace),prediction_path=str(trace/'result.json'),elapsed_seconds=2.)],{})
    summary=json.loads((tmp_path/'report-summary.json').read_text());sample=summary['samples'][0]
    assert sample['status']=='complete' and sample['coverage_status']=='unknown'
    assert sample['quality_assessment']['status']=='not_evaluated' and sample['stage_timings']==stages
    assert summary['initialization']['stages']==initialization
    assert summary['performance']['tokens']['total_tokens']['total']==5
    assert 'Execution status' in html.read_text() and 'Source coverage' in html.read_text()


def test_probability_archive_snapshot_preserves_bytes_and_rejects_bad_hash(tmp_path):
    masks=tmp_path/'masks';(masks/'diagnostics').mkdir(parents=True)
    path=masks/'diagnostics/probability.npz';path.write_bytes(b'opaque probability archive')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    index=dict(mask_root=str(masks),storage={},entries=[],diagnostics=dict(
        coordinate_space='model_canvas_pixels',measurement_effect='none',
        probability_archive=dict(file='diagnostics/probability.npz',sha256=digest)))
    source=tmp_path/'index.json';source.write_text(json.dumps(index))
    asset=tmp_path/'assets';asset.mkdir()
    result=_snapshot_mask_archive(source,asset,'v')
    copied=json.loads(result.read_text())
    assert (asset/copied['mask_root']/'diagnostics/probability.npz').read_bytes()==path.read_bytes()
    assert copied['diagnostics']['coordinate_space']=='model_canvas_pixels'
    index['diagnostics']['probability_archive']['sha256']='wrong';source.write_text(json.dumps(index))
    with pytest.raises(ValueError,match='SHA differs'):_snapshot_mask_archive(source,asset,'bad')
