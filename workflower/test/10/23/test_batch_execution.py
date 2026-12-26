"""Batch integration boundaries without torch, CUDA, VLM or model loading."""
import builtins
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
from scr.route import batch


def fixture_run(tmp_path,monkeypatch, *, roles=('benchmark','showcase')):
    original_import=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name=='torch' or name.startswith('torch.'):
            raise AssertionError('CPU orchestration test must not import torch')
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    datasets=[]
    for i,role in enumerate(roles):
        path=tmp_path/f'original-{i}.png';Image.new('RGB',(16,16),'white').save(path)
        item=dict(sample_id=f'GT-recipe-{i}',role=role,image_path=str(path),
                  image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),group={'hidden':'GT-group'},source={'recipe_id':'GT-recipe'})
        datasets.append(dict(dataset_path=f'catalog-{i}',database_sha256='pinned',role=role,inputs=[item]))
    selection=dict(selected_count=len(roles),datasets=datasets)
    monkeypatch.setattr(batch,'resolve_selection',lambda *a,**k:selection)
    monkeypatch.setattr(batch,'database_digest',lambda *a:'pinned')
    config=SimpleNamespace(iseg=SimpleNamespace(device='cpu'),datasets=SimpleNamespace(
        roles=lambda:{'benchmark':'catalog-0','showcase':'catalog-showcase'}),model_dump=lambda:{'test':'no models'})
    calls=[];evaluation_calls=[]
    def evaluate(records,roles):
        assert len(records)==len(roles)
        assert all(Path(r['prediction_path']).is_file() for r in records)
        evaluation_calls.append(records)
        return dict(status='complete',aggregate=None,groups={})
    monkeypatch.setattr(batch,'_evaluate',evaluate)
    monkeypatch.setattr(batch,'_write_report',lambda output,*a:output/'report.html')
    output=tmp_path/'run'
    return config,selection,calls,evaluation_calls,output


def prediction():
    return dict(status='complete',views=[dict(measurement=dict(released_count=1,components=[
        dict(status='released',released_count=1,rows=[dict(released=True)])]))],candidate_count=1,released_count=1)


def test_batch_failures_keep_siblings_roles_and_opaque_image_inputs(tmp_path,monkeypatch):
    config,selection,calls,evaluations,output=fixture_run(tmp_path,monkeypatch)
    def run(image,trace):
        calls.append((image,trace))
        assert image.name.startswith('image-') and 'GT' not in image.name
        assert Image.open(image).size==(16,16)
        if len(calls)==1:raise ValueError('first sample failed')
        return prediction()
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=run))
    result=batch.run_batch('ignored',config,output)
    assert result['status']=='partial' and len(result['records'])==2
    assert [r['status'] for r in result['records']]==['failed','complete']
    assert [r['role'] for r in result['records']]==['benchmark','showcase']
    assert result['execution']['roles']['benchmark']['selected_count']==1
    assert result['execution']['roles']['showcase']['released_sample_count']==1
    assert len(evaluations)==1 and json.loads((output/'run_manifest.json').read_text())['processed_count']==2


def test_batch_model_initialization_failure_keeps_full_denominator(tmp_path,monkeypatch):
    config,selection,calls,evaluations,output=fixture_run(tmp_path,monkeypatch)
    def fail(*a):raise RuntimeError('weights failed')
    monkeypatch.setattr(batch,'build_pipeline',fail)
    result=batch.run_batch('ignored',config,output)
    assert result['status']=='failed' and len(result['records'])==2
    assert all(r['status']=='failed' for r in result['records']) and len(evaluations)==1
    manifest=json.loads((output/'run_manifest.json').read_text())
    assert manifest['processed_count']==manifest['selected_count']==2
    assert 'weights failed' in manifest['initialization_error']


def test_source_disappearing_after_inference_preserves_failure_and_later_samples(tmp_path,monkeypatch):
    config,selection,calls,evaluations,output=fixture_run(tmp_path,monkeypatch)
    def run(image,trace):
        calls.append(image)
        if len(calls)==1:Path(selection['datasets'][0]['inputs'][0]['image_path']).unlink()
        return prediction()
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=run))
    result=batch.run_batch('ignored',config,output)
    assert len(calls)==2 and result['status']=='failed'
    assert result['records'][0]['released_count']==0 and result['records'][1]['released_count']==1
    failed=json.loads(Path(result['records'][0]['prediction_path']).read_text())
    assert failed['views'][0]['measurement']['components'][0]['rows'][0]['released'] is False


def test_changed_database_prevents_GT_reads_but_retains_predictions(tmp_path,monkeypatch):
    config,selection,calls,evaluations,output=fixture_run(tmp_path,monkeypatch)
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=lambda *a:prediction()))
    monkeypatch.setattr(batch,'database_digest',lambda *a:'changed')
    result=batch.run_batch('ignored',config,output)
    assert result['status']=='failed' and not evaluations and len(result['records'])==2
    evaluation=json.loads(Path(result['evaluation']).read_text())
    assert evaluation['aggregate'] is None and 'no_GT_evaluation' in evaluation['error']


def test_non_image_input_never_reaches_pipeline(tmp_path,monkeypatch):
    config,selection,calls,evaluations,output=fixture_run(tmp_path,monkeypatch,roles=('historical',))
    item=selection['datasets'][0]['inputs'][0];path=Path(item['image_path'])
    path.write_text('{"GT":42}');item['image_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=lambda *a:calls.append(a)))
    result=batch.run_batch('ignored',config,output)
    assert result['status']=='failed' and not calls and len(result['records'])==1


def test_evaluation_failure_keeps_predictions_and_records_partial_status(tmp_path,monkeypatch):
    config,selection,calls,evaluations,output=fixture_run(tmp_path,monkeypatch)
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=lambda *a:prediction()))
    def fail(*a):raise ValueError('GT unavailable')
    monkeypatch.setattr(batch,'_evaluate',fail)
    result=batch.run_batch('ignored',config,output)
    assert result['status']=='partial' and result['postprocessing_errors']
    assert all(Path(r['prediction_path']).is_file() for r in result['records'])
    pinned=(output/'selection.json').read_bytes()
    with pytest.raises(FileExistsError):batch.run_batch('ignored',config,output)
    assert (output/'selection.json').read_bytes()==pinned


def test_cli_batch_exception_preserves_detailed_progress_manifest(tmp_path,monkeypatch):
    import run
    output=tmp_path/'cli';output.mkdir()
    monkeypatch.setattr(run,'prepare_output',lambda *a:output)
    def fail(*a,**kw):
        (output/'run_manifest.json').write_text(json.dumps(dict(format='f2d-real-batch.v1',processed_count=4,selected_count=10,status='evaluating')))
        raise ValueError('report failed')
    monkeypatch.setattr(batch,'run_batch',fail)
    with pytest.raises(ValueError,match='report failed'):
        run.main(['batch','--manifest','ignored'])
    manifest=json.loads((output/'run_manifest.json').read_text())
    assert manifest['status']=='failed' and manifest['processed_count']==4 and manifest['selected_count']==10


def test_cli_partial_batch_returns_nonzero_and_does_not_claim_complete(tmp_path,monkeypatch):
    import run
    output=tmp_path/'cli';output.mkdir();monkeypatch.setattr(run,'prepare_output',lambda *a:output)
    def partial_batch(*a,**kw):
        (output/'run_manifest.json').write_text(json.dumps(dict(command='batch',status='partial')))
        return dict(status='partial')
    monkeypatch.setattr(batch,'run_batch',partial_batch)
    assert run.main(['batch','--manifest','ignored'])==2
    assert json.loads((output/'run_manifest.json').read_text())['status']=='partial'


def test_serve_parser_exposes_supported_resource_controls_without_importing_models():
    import run
    args=run.parser().parse_args(['serve','--model','model','--tensor-parallel-size','2','--max-num-seqs','3','--no-enforce-eager'])
    assert args.tensor_parallel_size==2 and args.max_num_seqs==3 and args.enforce_eager is False


def test_provider_transport_retry_replaces_exact_ordinal_before_GT_and_preserves_first_attempt(tmp_path,monkeypatch):
    from scr.route.io import save_json,sha256
    config, _, calls, evaluated, output = fixture_run(tmp_path,monkeypatch)
    timeout = dict(task='tick_audit',status='failed',error_category='transport',
                   error='Read timed out. (read timeout=240.0)',request_sha256='timeout-request')
    invalid = dict(task='coordinate',status='failed',error_category='canonical_or_references',error='invalid binding')
    def run(image, trace):
        assert not evaluated
        calls.append((image,trace))
        trace.mkdir(parents=True)
        transient = len(calls)==1
        obs = timeout if transient else invalid if len(calls)==2 else dict(task='tick_audit',status='accepted')
        save_json(trace/'provider_traces.json',[obs])
        result = dict(prediction(),source_sha256=sha256(image),source_unchanged=True)
        if transient:
            result.update(status='held',candidate_count=0,released_count=0)
        save_json(trace/'result.json',result)
        return result
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=run))
    result = batch.run_batch('ignored',config,output)
    assert len(calls)==3 and calls[0]==calls[2] and len(evaluated)==1
    assert [r['attempt'] for r in evaluated[0]]==[2,1]
    a,b = result['records']
    assert a['candidate_count']==1 and a['status']=='complete' and b['attempt']==1
    receipt = a['transport_retry_history'][0]
    assert receipt['original_ordinal']==1 and not receipt['remaining_transport_errors']
    original = output/receipt['previous_evidence']
    assert json.loads((original/'prediction.json').read_text())['released_count']==0
    assert json.loads((original/'trace/provider_traces.json').read_text())==[timeout]
    assert json.loads(Path(a['prediction_path']).read_text())['transport_retry_history']==a['transport_retry_history']
    assert [json.loads(s)['attempt'] for s in (output/'prediction_manifest.jsonl').read_text().splitlines()]==[2,1]
    assert json.loads((output/'run_manifest.json').read_text())['transport_retries'][0]['sample_ids']==[a['sample_id']]


def test_manual_transport_retry_rolls_back_partial_replacement_and_resumes_without_using_quality(tmp_path,monkeypatch):
    from scr.route.io import save_json,sha256
    from scr.route import config as cfg
    config,_,calls,evaluated,output=fixture_run(tmp_path,monkeypatch)
    # A finished first run predating automatic retries.
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=lambda *a:prediction()))
    initial=batch.run_batch('ignored',config,output)
    save_json(output/'result.json',initial)
    saved=json.loads((output/'run_manifest.json').read_text())
    save_json(output/'run_manifest.json',dict(saved,command_status=initial['status']))
    a,b=initial['records']
    trace=Path(b['trace_dir'])
    failure=dict(task='layout',status='failed',error_category='transport',http_status=503,error='Server unavailable')
    save_json(trace/'provider_traces.json',[failure])
    monkeypatch.setattr(cfg,'load_config',lambda p:config)
    original=Path(b['prediction_path']).read_bytes()
    Phase={'raise':True}
    def run(image, path):
        calls.append((image,path))
        assert image.stem=='image-000002' and path==trace
        path.mkdir(parents=True)
        if Phase['raise']:
            raise RuntimeError('simulated local failure before provider')
        save_json(path/'provider_traces.json',[dict(task='layout',status='accepted')])
        return dict(prediction(),source_sha256=sha256(image),source_unchanged=True)
    monkeypatch.setattr(batch,'build_pipeline',lambda *a:SimpleNamespace(run=run))
    with pytest.raises(RuntimeError,match='verified_provider_trace'):
        batch.retry_batch_transport(output)
    assert json.loads((trace/'provider_traces.json').read_text())==[failure]
    assert Path(b['prediction_path']).read_bytes()==original
    assert (output/'_job/transport_retries/pending.json').is_file()
    assert len(evaluated)==1
    Phase['raise']=False
    done=batch.retry_batch_transport(output)
    assert done['sample_ids']==[b['sample_id']] and len(evaluated)==2
    m=json.loads((output/'run_manifest.json').read_text())
    r=json.loads((output/'result.json').read_text())
    assert m['processed_count']==2 and m['execution']==r['execution']
    assert [row['attempt'] for row in r['records']]==[1,2]
    assert json.loads((output/done['archive']/'previous-run/result.json').read_text())['records']==initial['records']
    assert not (output/'_job/transport_retries/pending.json').exists()
    assert batch.retry_batch_transport(output)['sample_ids']==[] and len(evaluated)==2


def test_transport_retry_only_selects_network_and_retryable_statuses(tmp_path):
    from scr.route.transport_retry import transport_errors
    from scr.route.io import save_json
    records=[]
    for code in (200,400,401,403,404,408,422,429,500,504,None):
        records.append(dict(task='task',status='failed',error_category='transport',http_status=code,error='connection closed'))
    records += [dict(task='layout',status='failed',error_category='canonical_or_references',
                     error='read timeout'),dict(task='layout',status='accepted',http_status=200)]
    save_json(tmp_path/'provider_traces.json',records)
    assert [r['http_status'] for r in transport_errors(tmp_path)]==[408,429,500,504,None]


def test_resume_keeps_committed_predictions_and_restarts_incomplete_ordinal(tmp_path,monkeypatch):
    from scr.route import config as cfg
    config,_,calls,evaluations,output=fixture_run(tmp_path,monkeypatch)
    monkeypatch.setattr(cfg,'load_config',lambda path:config)
    def run(image,trace):
        calls.append(image.name)
        trace.mkdir(parents=True)
        if len(calls)==2:
            (trace/'incomplete.txt').write_text('last frame')
            raise KeyboardInterrupt
        return prediction()
    monkeypatch.setattr(batch,'build_pipeline',lambda *args:SimpleNamespace(run=run))
    with pytest.raises(KeyboardInterrupt):
        batch.run_batch('unused',config,output)
    assert not evaluations
    first=output/'predictions/GT-recipe-0.json'
    before=first.read_bytes()
    with batch._batch_lock(output),pytest.raises(BlockingIOError):
        batch.resume_batch(output)
    first.write_bytes(before+b' ')
    with pytest.raises(ValueError,match='completed_sample_mismatch'):
        batch.resume_batch(output)
    first.write_bytes(before)
    done=batch.resume_batch(output)
    assert calls==['image-000001.png','image-000002.png','image-000002.png']
    assert len(evaluations)==1 and done['status']=='complete' and first.read_bytes()==before
    assert [r['sample_id'] for r in done['records']]==['GT-recipe-0','GT-recipe-1']
    assert len(list((output/'_job/interrupted').rglob('incomplete.txt')))==1
    assert json.loads((output/'run_manifest.json').read_text())['reused_predictions']==1
    assert len((output/'prediction_manifest.jsonl').read_text().splitlines())==2
    assert batch.resume_batch(output)['status']=='complete' and len(calls)==3
