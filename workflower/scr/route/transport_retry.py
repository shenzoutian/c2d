"""Transactional replay of complete samples selected solely by provider transport traces."""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .io import save_json, sha256


def transport_errors(trace):
    path = Path(trace) / 'provider_traces.json'
    if not path.is_file():
        return []
    errors = []
    for observation in json.loads(path.read_text()):
        if observation.get('status') != 'failed' or observation.get('error_category') != 'transport':
            continue
        code = observation.get('http_status')
        message = str(observation.get('error', '')).lower()
        connection = any(term in message for term in (
            'timed out', 'timeout', 'connection', 'remotedisconnected', 'broken pipe',
            'incomplete read', 'incompleteread', 'chunkedencodingerror', 'name resolution'))
        if code in (408, 429) or (type(code) is int and 500 <= code < 600) or (code is None and connection):
            errors.append({k:observation.get(k) for k in
                           ('task','request_sha256','http_status','error_category','error','started_at')})
    return errors


def jobs_for_selection(selection, output):
    items = [(item, dataset['dataset_path']) for dataset in selection['datasets'] for item in dataset['inputs']]
    return [(n,item,dataset,output) for n,(item,dataset) in enumerate(items, 1)]


def _write_inventory(output, records):
    path = output/'prediction_manifest.jsonl'
    tmp = path.with_suffix('.jsonl.tmp')
    with tmp.open('w',encoding='utf8') as stream:
        for record in records:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def retry_plan(output, selection, records, *, workers=1):
    """Pin a pass before touching predictions. A partially committed pass reuses this plan."""
    work = output/'_job'/'transport_retries'
    pending = work/'pending.json'
    if pending.is_file():
        return json.loads(pending.read_text())
    jobs = jobs_for_selection(selection, output)
    if len(jobs) != len(records):
        raise ValueError('transport_retry_incomplete_prediction_inventory')
    targets = []
    for (ordinal,item,_,_), record in zip(jobs,records):
        sid = item['sample_id']
        if sid != record['sample_id'] or Path(sid).name != sid or sid in ('.','..'):
            raise ValueError('transport_retry_selection_identity_mismatch')
        trace = output/'diagnostics'/'processing_trace'/sid
        if trace.resolve() != Path(record['trace_dir']).resolve():
            raise ValueError('transport_retry_trace_path_mismatch')
        errors = transport_errors(trace)
        if errors:
            targets.append(dict(ordinal=ordinal,sample_id=sid,errors=errors,
                                previous_attempt=record.get('attempt',1)))
    if not targets:
        return None
    plan = dict(pass_id=uuid4().hex,policy='all_samples_with_retriable_provider_transport_error',
                max_concurrency=min(len(targets),workers),created_at=datetime.now(timezone.utc).isoformat(),targets=targets)
    save_json(pending,plan)
    return plan


def run_retry_pass(output, config, selection, records, plan, *, build_pipeline, process_sample):
    """Persist each completed replacement. Interrupted writes recover from the original trace."""
    work = output/'_job'/'transport_retries'/plan['pass_id']
    jobs = jobs_for_selection(selection,output)
    targets = [(target,jobs[target['ordinal']-1],records[target['ordinal']-1],work)
               for target in plan['targets']]
    workers = min(plan['max_concurrency'],len(targets))
    from contextlib import ExitStack
    with ExitStack() as stack:
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            from .batch import _initialize_worker
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                initializer=_initialize_worker,initargs=(config,work)))
            results = pool.map(_process_retry_worker,targets)
        else:
            pipeline = build_pipeline(config,work/('initialization-'+uuid4().hex))
            results = (_retry_sample(task,pipeline,process_sample) for task in targets)
        for target, record in zip(plan['targets'],results):
            records[target['ordinal']-1] = record
            _write_inventory(output,records)
    _write_inventory(output,records)
    return dict(pass_id=plan['pass_id'],policy=plan['policy'],max_concurrency=workers,
                sample_ids=[t['sample_id'] for t in plan['targets']],
                remaining_transport_sample_ids=[r['sample_id'] for r in records if
                    r.get('transport_retry_history') and r['transport_retry_history'][-1]['remaining_transport_errors']],
                archive=str(work.relative_to(output)))


def _process_retry_worker(task):
    from .batch import _worker_pipeline, _worker_initialization_error, _process_sample
    if _worker_initialization_error:
        raise RuntimeError(_worker_initialization_error)
    return _retry_sample(task,_worker_pipeline,_process_sample)


def _retry_sample(task,pipeline,process_sample):
    target, job, previous, work = task
    output = job[3]
    ordinal, sid = target['ordinal'], target['sample_id']
    if job[1]['sample_id'] != sid or previous['sample_id'] != sid:
        raise ValueError('transport_retry_selection_order_changed')
    folder = work/sid
    committed = folder/'replacement-record.json'
    if committed.is_file():
        return json.loads(committed.read_text())
    trace = output/'diagnostics'/'processing_trace'/sid
    prediction = output/'predictions'/(sid+'.json')
    image = Path(previous['image_path'])
    source = Path(job[1]['image_path'])
    if (Path(previous['trace_dir']).resolve() != trace or Path(previous['prediction_path']).resolve() != prediction
            or image.parent != output/'inputs' or image.stem != f'image-{ordinal:06d}'
            or sha256(image) != job[1]['image_sha256'] or sha256(source) != job[1]['image_sha256']):
        raise ValueError('transport_retry_input_paths_or_hash_changed:'+sid)
    before = folder/'previous'
    before.mkdir(parents=True,exist_ok=True)
    if not (before/'prediction.json').is_file():
        tmp = before/'prediction.tmp'
        shutil.copyfile(prediction,tmp)
        tmp.replace(before/'prediction.json')
    if not (before/'record.json').is_file():
        save_json(before/'record.json',previous)
    if not (before/'trace').exists():
        trace.rename(before/'trace')
    elif trace.exists():
        # Incomplete new inference from an interrupted pass; keep its own evidence.
        trace.rename(folder/('interrupted-trace-'+uuid4().hex))
    try:
        # Pipeline writes native absolute artifact paths at this one canonical
        # location. The opaque input is the exact file originally presented.
        updated = process_sample(job,pipeline,reuse_input=image)
        provider_trace = trace/'provider_traces.json'
        if not provider_trace.is_file() or not json.loads(provider_trace.read_text()) or not updated['source_unchanged']:
            raise RuntimeError('transport_retry_did_not_produce_a_verified_provider_trace:'+sid)
        result = json.loads(prediction.read_text())
        input_digest = sha256(image)
        if (result.get('source_sha256') != job[1]['image_sha256'] or input_digest != job[1]['image_sha256']
                or result.get('source_unchanged') is not True):
            raise RuntimeError('transport_retry_prediction_source_mismatch:'+sid)
        audit = dict(attempt=target['previous_attempt']+1,prior_attempt=target['previous_attempt'],
                     original_ordinal=ordinal,opaque_input_sha256=input_digest,
                     previous_evidence=str(before.relative_to(output)),previous_errors=target['errors'],
                     remaining_transport_errors=transport_errors(trace))
        history = [*previous.get('transport_retry_history',[]),audit]
        for entry in (result,updated):
            entry.update(attempt=audit['attempt'],transport_retry_history=history)
        save_json(prediction,result)
        native_result = trace/'result.json'
        if native_result.is_file():
            native = json.loads(native_result.read_text())
            native.update(attempt=audit['attempt'],transport_retry_history=history)
            save_json(native_result,native)
        save_json(committed,updated)
        return updated
    except BaseException:
        if trace.exists():
            trace.rename(folder/('interrupted-trace-'+uuid4().hex))
        (before/'trace').rename(trace)
        shutil.copyfile(before/'prediction.json',prediction)
        raise


def archive_prior_report(output, plan):
    """Move obsolete exports intact; a new report may contain different views and masks."""
    work = output/'_job'/'transport_retries'/plan['pass_id']/'previous-run'
    work.mkdir(parents=True,exist_ok=True)
    if (work/'archived.json').is_file():
        return
    for name in ('run_manifest.json','prediction_manifest.jsonl'):
        if not (work/name).exists():
            shutil.copyfile(output/name,work/name)
    for name in ('evaluation','reconstruction','report_assets','report.html','result.json'):
        if (output/name).exists() and not (work/name).exists():
            (output/name).rename(work/name)
    save_json(work/'archived.json',{'complete':True})


def finish_retry_pass(output,plan):
    work = output/'_job'/'transport_retries'
    (work/'pending.json').replace(work/plan['pass_id']/'plan.json')
