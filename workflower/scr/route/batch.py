"""Real-model batch execution with image-only inference and post-run evaluation."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from importlib import metadata
from pathlib import Path
import json
import os
import shutil
import sys
import time
from uuid import uuid4

from .assembly import build_pipeline
from .contracts.status import COMPLETE, FAILED, HELD, PARTIAL, TERMINAL
from .datasets import load_inputs, database_digest
from .io import save_json, sha256


def resolve_selection(manifest_path, sample_ids=None, *, roles=None):
    """Re-read catalogs and hashes; never trust arbitrary image paths in a manifest."""
    selection=json.loads(Path(manifest_path).read_text())
    requested=None if sample_ids is None else set(sample_ids)
    if requested is not None and len(requested)!=len(sample_ids):
        raise ValueError('duplicate_requested_sample_id')
    datasets=[]; found=set()
    for pinned in selection['datasets']:
        inputs=[x for x in pinned['inputs'] if requested is None or x['sample_id'] in requested]
        if not inputs:continue
        actual=load_inputs(pinned['dataset_path'],[x['sample_id'] for x in inputs],roles=roles)
        if actual['database_sha256']!=pinned['database_sha256'] or actual['role']!=pinned['role']:
            raise ValueError('dataset_manifest_provenance_mismatch')
        if len(inputs)!=len(actual['inputs']):raise ValueError('dataset_selection_count_mismatch')
        for expected,observed in zip(inputs,actual['inputs']):
            if expected['sample_id']!=observed['sample_id']:raise ValueError('dataset_selection_identity_mismatch')
            if expected['image_sha256']!=observed['image_sha256']:
                raise ValueError('selected_image_hash_changed')
            if observed['sample_id'] in found:raise ValueError('cross_dataset_duplicate_sample_id')
            found.add(observed['sample_id'])
        datasets.append(actual)
    if requested is not None and found!=requested:raise ValueError('unknown_requested_sample_id')
    if not found:raise ValueError('empty_batch_selection')
    return dict(format='f2d-batch-selection.v1',manifest_sha256=sha256(manifest_path),
        selected_count=len(found),datasets=datasets,
        restrictions=selection.get('restrictions',[]))


def summarize(records):
    """Execution summary is not an accuracy/quality score."""
    roles={}
    for role in ('benchmark','showcase','historical','partial_reference'):
        items=[r for r in records if r['role']==role]
        roles[role]=dict(selected_count=len(items),status_counts=dict(Counter(r['status'] for r in items)),
            released_sample_count=sum(r['released_count']>0 for r in items),
            candidate_count=sum(r['candidate_count'] for r in items),
            released_count=sum(r['released_count'] for r in items),
            scope='processed_benchmark_images_execution_only' if role=='benchmark' else 'per_sample_execution_only')
    return dict(format='f2d-execution-summary.v1',roles=roles,
        quality_metric=False,sample_count=len(records),coverage_status='unknown',
        released_count_definition='Computable prediction rows before GT. Verified exports use evaluation.numeric_quality.',
        quality_assessment=dict(status='not_evaluated',scope='execution_summary_not_source_recovery'),
        source_unchanged=all(r['source_unchanged'] for r in records))


def _runtime_metadata(config):
    """Observe an already loaded runtime; never import torch to build a receipt."""
    try:version=metadata.version('torch')
    except metadata.PackageNotFoundError:version=None
    result=dict(torch=version,iseg_device=config.iseg.device)
    module=sys.modules.get('torch')
    if module is not None:
        result.update(torch=module.__version__,cuda=module.version.cuda)
        if str(config.iseg.device).startswith('cuda') and module.cuda.is_initialized():
            result['device_name']=module.cuda.get_device_name(config.iseg.device)
    return result


def _source_integrity(source, expected):
    try:return sha256(source)==expected,None
    except OSError as exc:return False,f'{type(exc).__name__}: {exc}'


def _invalidate_publication(value):
    if isinstance(value,dict):
        if 'released' in value:value['released']=False
        if 'released_count' in value:value['released_count']=0
        if value.get('status')=='released':value['status']='held'
        for child in value.values():_invalidate_publication(child)
    elif isinstance(value,list):
        for child in value:_invalidate_publication(child)


def _evaluate(records, roles):
    from scr.metric.end_to_end import evaluate_run
    return evaluate_run(records, roles=roles)


def _write_report(output, records, evaluation):
    from .reporting import write_report
    return write_report(output,records,evaluation)


def _result_status(records, *, integrity=True, postprocessing_failed=False):
    """Worst-first precedence: any failure or missing record makes the run fail."""
    if not integrity or not records:return FAILED
    statuses={r['status'] for r in records}
    if statuses=={FAILED}:return FAILED
    if statuses=={COMPLETE} and not postprocessing_failed:return COMPLETE
    if any(r['released_count']>0 for r in records) or COMPLETE in statuses:return PARTIAL
    return PARTIAL if postprocessing_failed else HELD


def _process_sample(job, pipeline, initialization_error=None, *, reuse_input=None):
    ordinal, item, dataset_path, output = job
    sid=item['sample_id']; source=Path(item['image_path'])
    # Catalog IDs can contain chart family or recipe names. Only opaque
    # Host IDs may reach the VLM's images_id field via Pipeline.
    image=output/'inputs'/f'image-{ordinal:06d}{source.suffix.lower()}'
    trace=output/'diagnostics'/'processing_trace'/sid
    pred=output/'predictions'/(sid+'.json')
    began=time.monotonic();sample_started_at=datetime.now(timezone.utc).isoformat()
    try:
        if sha256(source)!=item['image_sha256']:raise ValueError('source_changed_before_inference')
        from PIL import Image
        with Image.open(source) as opened:
            if opened.format not in {'PNG','JPEG','WEBP','GIF'}:raise ValueError('unsupported_batch_image_format')
            if getattr(opened,'is_animated',False) or getattr(opened,'n_frames',1)!=1:
                raise ValueError('unsupported_animated_batch_image')
            suffix={'PNG':'.png','JPEG':'.jpg','WEBP':'.webp','GIF':'.gif'}[opened.format]
            image=output/'inputs'/f'image-{ordinal:06d}{suffix}'
            opened.verify()
        if reuse_input is None:
            shutil.copyfile(source,image)
        elif reuse_input != image:
            raise ValueError('transport_retry_opaque_input_path_changed')
        if sha256(image)!=item['image_sha256']:raise ValueError('input_copy_hash_mismatch')
        if initialization_error:raise RuntimeError('model_initialization_failed: '+initialization_error)
        # No database, original sample ID or catalog field enters inference.
        result=pipeline.run(image,trace)
        if not isinstance(result,dict) or result.get('status') not in set(TERMINAL):
            raise ValueError('invalid_pipeline_result_status')
        candidate,released=result.get('candidate_count',0),result.get('released_count',0)
        if type(candidate) is not int or type(released) is not int or not 0<=released<=candidate:
            raise ValueError('invalid_pipeline_result_counts')
    except Exception as exc:
        result=dict(format='f2d-result.v1',status='failed',views=[],candidate_count=0,released_count=0,
            error=f'{type(exc).__name__}: {exc}')
    unchanged,integrity_error=_source_integrity(source,item['image_sha256'])
    if not unchanged:
        _invalidate_publication(result)
        result.update(status='failed',error='original_source_changed_or_unreadable_during_run',
                      source_integrity_error=integrity_error)
    result.setdefault('coverage_status','unknown')
    result.setdefault('quality_assessment',dict(status='not_evaluated',scope='source_image_recovery'))
    result.update(sample_id=sid,dataset_role=item['role'],source_unchanged=unchanged,attempt=1)
    save_json(pred,result)
    record=dict(item,attempt=1,dataset_path=dataset_path,original_image_path=str(source),image_path=str(image),
        prediction_path=str(pred),trace_dir=str(trace),status=result['status'],
        candidate_count=result.get('candidate_count',0),released_count=result.get('released_count',0),
        source_unchanged=unchanged,started_at=sample_started_at,finished_at=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-began,stage_timings=result.get('stage_timings',[]),
        coverage_status=result['coverage_status'],quality_assessment=result['quality_assessment'],
        prediction_inventory_status=result.get('prediction_inventory_status'))
    if reuse_input is None:
        save_json(output/'_job'/'completed'/(sid+'.json'),
                  dict(ordinal=ordinal,prediction_sha256=sha256(pred),record=record))
    return record


def _initialize_worker(config, output):
    global _worker_pipeline, _worker_initialization_error
    _worker_pipeline = None
    _worker_initialization_error = None
    folder = output/'_job'/'workers'/str(os.getpid())
    try:
        _worker_pipeline = build_pipeline(config,folder)
    except Exception as exc:
        _worker_initialization_error = f'{type(exc).__name__}: {exc}'
        save_json(folder/'initialization_error.json',dict(error=_worker_initialization_error))


def _process_worker(job):
    return _process_sample(job,_worker_pipeline,_worker_initialization_error)


@contextmanager
def _batch_lock(output):
    (output/'_job').mkdir(parents=True,exist_ok=True)
    with (output/'_job'/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_batch(manifest_path, config, output, *, sample_ids=None, workers=1, dataset_path=None):
    output = Path(output).resolve()
    with _batch_lock(output):
        return _start_batch(manifest_path,config,output,sample_ids,workers,dataset_path)


def _start_batch(manifest_path,config,output,sample_ids,workers,dataset_path):
    if workers<1:
        raise ValueError('workers must be positive')
    reserved=('selection.json','config.json','run_manifest.json','predictions','inputs',
              'prediction_manifest.jsonl','evaluation','initialization_timings.json')
    if any((output/name).exists() for name in reserved):raise FileExistsError('batch_output_already_contains_run')
    if dataset_path is None:
        selection=resolve_selection(manifest_path,sample_ids,roles=config.datasets.roles())
    else:
        if manifest_path is not None:
            raise ValueError('select_exactly_one_dataset_or_manifest')
        catalog=load_inputs(dataset_path,sample_ids,roles=config.datasets.roles())
        if not catalog['selected_count']:
            raise ValueError('empty_batch_selection')
        selection=dict(format='f2d-batch-selection.v1',datasets=[catalog],selected_count=catalog['selected_count'],
                       restrictions=[])
    save_json(output/'selection.json',selection)
    save_json(output/'config.json',config.model_dump())
    (output/'predictions').mkdir(exist_ok=False)
    (output/'inputs').mkdir(exist_ok=False)
    manifest=dict(format='f2d-real-batch.v1',command='batch',status='initializing',
        started_at=datetime.now(timezone.utc).isoformat(),python=sys.executable,
        cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),selected_count=selection['selected_count'],
        processed_count=0,config=config.model_dump(),selection_sha256=sha256(output/'selection.json'),
        inference_policy='image_pixels_only_no_GT_no_catalog_prompt_context',
        evaluation_policy='after_all_predictions_written',real_models=True,coverage_status='unknown',
        quality_assessment=dict(status='not_evaluated',scope='execution_manifest_not_source_recovery'))
    save_json(output/'run_manifest.json',manifest)
    return _run_selected(output,config,selection,manifest,workers,{})


def _recover_samples(jobs,output):
    completed={}
    archive=output/'_job'/'interrupted'/uuid4().hex
    for ordinal,item,dataset_path,_ in jobs:
        sid=item['sample_id']
        prediction=output/'predictions'/(sid+'.json')
        trace=output/'diagnostics'/'processing_trace'/sid
        receipt=output/'_job'/'completed'/(sid+'.json')
        if receipt.is_file():
            saved=json.loads(receipt.read_text())
            record=saved['record']
            image=Path(record['image_path'])
            if (saved['ordinal']!=ordinal or record['sample_id']!=sid or record['dataset_path']!=dataset_path
                    or record['image_sha256']!=item['image_sha256'] or record['role']!=item['role']
                    or Path(record['original_image_path'])!=Path(item['image_path'])
                    or sha256(item['image_path'])!=item['image_sha256']
                    or Path(record['trace_dir'])!=trace or Path(record['prediction_path'])!=prediction
                    or image.parent!=output/'inputs' or image.stem!=f'image-{ordinal:06d}'
                    or (record['status']!=FAILED and sha256(image)!=item['image_sha256'])
                    or sha256(prediction)!=saved['prediction_sha256']):
                raise ValueError('batch_resume_completed_sample_mismatch:'+sid)
            completed[sid]=record
        else:
            # Preserve uncommitted evidence before retrying the same ordinal.
            for path in (trace,prediction):
                if path.exists():
                    destination=archive/path.relative_to(output)
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    path.rename(destination)
    return completed


def resume_batch(run,*,workers=1):
    from .config import load_config
    from .transport_retry import jobs_for_selection

    output=Path(run).resolve()
    manifest_file=output/'run_manifest.json'
    if not manifest_file.is_file() or workers<1:
        raise ValueError('batch_resume_requires_existing_run_and_positive_workers')
    with _batch_lock(output):
        manifest=json.loads(manifest_file.read_text())
        if manifest.get('command')!='batch':
            raise ValueError('batch_resume_requires_batch')
        config=load_config(output/'config.json')
        if config.model_dump()!=manifest['config'] or sha256(output/'selection.json')!=manifest['selection_sha256']:
            raise ValueError('batch_resume_config_or_selection_changed')
        selection=json.loads((output/'selection.json').read_text())
        for dataset in selection['datasets']:
            if database_digest(dataset['dataset_path'])!=dataset['database_sha256']:
                raise ValueError('batch_resume_database_changed')
        if (output/'_job'/'transport_retries'/'pending.json').is_file():
            return retry_batch_transport(output,workers=min(workers,4))
        if manifest.get('execution_finished') and (output/'result.json').is_file():
            return dict(status=manifest['status'],report=manifest.get('report'))
        completed=_recover_samples(jobs_for_selection(selection,output),output)
        manifest['resumed_at']=datetime.now(timezone.utc).isoformat()
        manifest['reused_predictions']=len(completed)
        manifest.pop('error',None)
        return _run_selected(output,config,selection,manifest,workers,completed)


def _run_selected(output,config,selection,manifest,workers,completed):
    from .transport_retry import jobs_for_selection,retry_plan,run_retry_pass,finish_retry_pass
    jobs=jobs_for_selection(selection,output)
    pending=[job for job in jobs if job[1]['sample_id'] not in completed]
    start=time.monotonic();pipeline=None;initialization_error=None
    manifest['model_initialization_started_at']=datetime.now(timezone.utc).isoformat()
    try:
        if workers==1 and pending: pipeline=build_pipeline(config,output)
    except Exception as exc:
        initialization_error=f'{type(exc).__name__}: {exc}'
        manifest['initialization_error']=initialization_error
    manifest.update(status='running',model_initialization_seconds=time.monotonic()-start,
                    model_initialization_finished_at=datetime.now(timezone.utc).isoformat(),
                    runtime=_runtime_metadata(config))
    timing_path=output/'initialization_timings.json'
    manifest['initialization_timings']=(json.loads(timing_path.read_text())['stages']
        if timing_path.is_file() else getattr(pipeline,'initialization_timings',[]))
    manifest['initialization_timing_scope']='local_pipeline_construction_excludes_external_VLM_server_startup'
    if workers>1:
        manifest.update(workers=workers,model_initialization_seconds=None,model_initialization_finished_at=None,
                        initialization_timing_scope='separate_pipeline_per_worker',
                        worker_receipt_directory='_job/workers')
    if pipeline is not None:
        manifest['iseg_model_provenance']=getattr(getattr(pipeline,'predictor',None),'metadata',{})
    save_json(output/'run_manifest.json',manifest)
    records=[]
    from contextlib import ExitStack
    with ExitStack() as stack:
        if workers>1 and pending:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            pool=stack.enter_context(ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                initializer=_initialize_worker,initargs=(config,output)))
            results=pool.map(_process_worker,pending)
        else:
            results=(_process_sample(job,pipeline,initialization_error) for job in pending)
        manifest['workers']=workers
        with (output/'prediction_manifest.jsonl').open('w',encoding='utf8') as stream:
            for job in jobs:
                sid=job[1]['sample_id']
                record=completed[sid] if sid in completed else next(results)
                records.append(record)
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                stream.flush()
                manifest['processed_count']=len(records)
                save_json(output/'run_manifest.json',manifest)
                if sid not in completed:
                    print(json.dumps({k:record[k] for k in ('sample_id','status','candidate_count','released_count','elapsed_seconds')},ensure_ascii=False),flush=True)
    manifest['predictions_finished_at']=datetime.now(timezone.utc).isoformat()
    if workers>1:
        worker_timings=[]
        for path in sorted((output/'_job'/'workers').glob('*/initialization_timings.json')):
            worker_timings.extend(dict(stage,worker=path.parent.name) for stage in
                json.loads(path.read_text())['stages'] if stage['stage']!='crop_detector')
        manifest['initialization_timings']=worker_timings
        if worker_timings:
            started=min(item['started_at'] for item in worker_timings)
            finished=max(item['finished_at'] for item in worker_timings)
            manifest.update(model_initialization_started_at=started,model_initialization_finished_at=finished,
                model_initialization_seconds=(datetime.fromisoformat(finished)-datetime.fromisoformat(started)).total_seconds())
    with (output/'_job'/'transport-retry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = retry_plan(output,selection,records,workers=min(workers,3))
        if plan:
            # The retry pipeline needs a fresh VLM observation cache; release
            # the serial first-pass model before loading the same checkpoint.
            pipeline = None
            manifest.update(status='retrying_transport',transport_retry_pass=plan['pass_id'])
            save_json(output/'run_manifest.json',manifest)
            receipt = run_retry_pass(output,config,selection,records,plan,build_pipeline=build_pipeline,process_sample=_process_sample)
            manifest['transport_retries'] = [receipt]
            manifest['predictions_finished_at'] = datetime.now(timezone.utc).isoformat()
        result = _finish_batch(output,config,selection,records,manifest)
        save_json(output/'result.json',result)
        manifest['command_status']=result['status']
        save_json(output/'run_manifest.json',manifest)
        if plan and not result['postprocessing_errors']:
            finish_retry_pass(output,plan)
        return result


def _finish_batch(output,config,selection,records,manifest):
    manifest['status']='evaluating';checks=[]
    for dataset in selection['datasets']:
        check=dict(dataset_path=dataset['dataset_path'],expected_sha256=dataset['database_sha256'])
        try:
            actual=database_digest(dataset['dataset_path'])
            check.update(actual_sha256=actual,unchanged=actual==dataset['database_sha256'])
        except OSError as exc:check.update(unchanged=False,error=f'{type(exc).__name__}: {exc}')
        checks.append(check)
    manifest['database_checks']=checks
    manifest['databases_unchanged']=all(c['unchanged'] for c in checks)
    save_json(output/'run_manifest.json',manifest)
    execution=summarize(records)
    save_json(output/'evaluation'/'execution.json',execution)
    postprocessing_errors=[]
    try:
        if not manifest['databases_unchanged']:raise ValueError('database_changed_no_GT_evaluation_permitted')
        evaluation=_evaluate(records,config.datasets.roles())
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}';postprocessing_errors.append(error)
        evaluation=dict(format='f2d-evaluation-failure.v1',status='failed',error=error,
            sample_count=len(records),aggregate=None,groups={},predictions_retained=True)
    save_json(output/'evaluation'/'evaluation.json',evaluation)
    report=None
    try:report=_write_report(output,records,evaluation)
    except Exception as exc:postprocessing_errors.append(f'report: {type(exc).__name__}: {exc}')
    status=_result_status(records,integrity=manifest['databases_unchanged'] and execution['source_unchanged'],
                          postprocessing_failed=bool(postprocessing_errors))
    manifest.update(status=status,result_status=status,execution_finished=True,
        finished_at=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(manifest['started_at'])).total_seconds(),
        report=str(report) if report else None,execution=execution,postprocessing_errors=postprocessing_errors)
    save_json(output/'run_manifest.json',manifest)
    return dict(format='f2d-batch-result.v1',status=status,execution=execution,
        evaluation=str(output/'evaluation/evaluation.json'),report=str(report) if report else None,
        postprocessing_errors=postprocessing_errors,records=records)

def retry_batch_transport(run, *, workers=1):
    """Replay a finished batch's transport failures, or resume its interrupted retry pass."""
    import fcntl
    from .config import load_config
    from .reporting import records_from_run
    from .transport_retry import retry_plan, run_retry_pass, archive_prior_report, finish_retry_pass

    output = Path(run).resolve()
    if not 1 <= workers <= 4:
        raise ValueError('transport_retry_workers_must_be_between_1_and_4')
    manifest_path = output/'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    pending = output/'_job'/'transport_retries'/'pending.json'
    if manifest.get('command') != 'batch' or (not pending.exists() and not (
            manifest.get('execution_finished') and manifest.get('command_status') in TERMINAL
            and (output/'result.json').is_file())):
        raise ValueError('transport_retry_requires_finalized_batch')
    with (output/'_job'/'transport-retry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads(manifest_path.read_text())
        config = load_config(output/'config.json')
        if config.model_dump() != manifest['config'] or sha256(output/'selection.json') != manifest['selection_sha256']:
            raise ValueError('transport_retry_config_or_selection_changed')
        selection = json.loads((output/'selection.json').read_text())
        records = records_from_run(output)
        plan = retry_plan(output,selection,records,workers=workers)
        if not plan:
            return dict(status=manifest['status'],sample_ids=[],report=manifest.get('report'),
                        postprocessing_errors=manifest.get('postprocessing_errors',[]))
        archive_prior_report(output,plan)
        manifest.update(status='retrying_transport',execution_finished=False,transport_retry_pass=plan['pass_id'])
        save_json(manifest_path,manifest)
        receipt = run_retry_pass(output,config,selection,records,plan,build_pipeline=build_pipeline,process_sample=_process_sample)
        manifest['transport_retries'] = [item for item in manifest.get('transport_retries',[]) if
            item['pass_id'] != plan['pass_id']] + [receipt]
        manifest['predictions_finished_at'] = datetime.now(timezone.utc).isoformat()
        result = _finish_batch(output,config,selection,records,manifest)
        save_json(output/'result.json',result)
        manifest.update(command_status=result['status'])
        save_json(manifest_path,manifest)
        if not result['postprocessing_errors']:
            finish_retry_pass(output,plan)
        return dict(status=result['status'],report=result['report'],postprocessing_errors=result['postprocessing_errors'],**receipt)
