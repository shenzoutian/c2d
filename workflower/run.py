"""F2D's only command entry point. Imports do not configure or initialize GPUs."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import os
import sqlite3  # Preload conda RPATH libstdc++.so.6 before wheel extensions
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scr.route.contracts.status import TERMINAL


def parser():
    from scr.vlm.server import ServerOptions

    p = argparse.ArgumentParser(description='F2D: chart layout → ISeg series and instances per view → calibrated measurements')
    sub = p.add_subparsers(dest='command',required=True)
    s = sub.add_parser('generate-charts', help='Generate synthetic chart images and annotations with Chart Foundation')
    s.add_argument('--out', required=True, type=Path, help='New directory for image/JSON shards and manifests')
    s.add_argument('--split', default='train', choices=('train', 'val_seen', 'test_seen', 'val_unseen', 'test_unseen'))
    selection = s.add_mutually_exclusive_group(required=True)
    selection.add_argument('--count', type=int, help='Number of attempts, including rejected samples')
    selection.add_argument('--indices', type=Path, help='Text file of unique nonnegative sample indices')
    s.add_argument('--start', type=int, default=0)
    s.add_argument('--workers', type=int, default=1)
    s.add_argument('--shard-size', type=int, default=1000)
    s.add_argument('--renderers', help='Comma-separated renderer names (default: CF_RENDERERS or matplotlib,seaborn)')
    s = sub.add_parser('serve',help='Serve the configured local Qwen vision model using qwen3vl-vllm')
    s.add_argument('--model',type=Path,help='Defaults to vlm.model in configs/default.json')
    s.add_argument('--host',default=ServerOptions.host)
    s.add_argument('--port',type=int,help='Defaults to the port in the authoritative runtime config')
    s.add_argument('--served-model-name',default=None,help='Defaults to the served model path, the id vLLM advertises without this flag')
    s.add_argument('--gpu-memory-utilization',type=float,default=ServerOptions.gpu_memory_utilization)
    s.add_argument('--max-model-len',type=int,default=ServerOptions.max_model_len)
    s.add_argument('--tensor-parallel-size',type=int,default=ServerOptions.tensor_parallel_size)
    s.add_argument('--max-num-seqs',type=int,default=ServerOptions.max_num_seqs)
    s.add_argument('--enforce-eager',action=argparse.BooleanOptionalAction,default=ServerOptions.enforce_eager)
    s.add_argument('--output',type=Path)
    s = sub.add_parser('vlm-eval',help='Isolated VLM task evaluation; no ISeg or data publication')
    s.add_argument('--config',type=Path)
    s.add_argument('--output',type=Path)
    s.add_argument('--count',type=int,default=100)
    s.add_argument('--workers',type=int,default=3)
    s.add_argument('--stress-suite',action='store_true',help='Four controlled synthetic axis stress cases, reported separately')
    s.add_argument('--wide-context',action='store_true',help='Experimental full-width legend strip; no production policy change')
    s.add_argument('--legend-review',type=Path,help='Reviewed symbol-support manifest for paired legend evaluation')
    s.add_argument('--baseline-run',type=Path,help='Existing ISeg/VLM run for A inputs')
    s = sub.add_parser('batch',help='Run a hash-pinned image-only dataset selection with real models')
    s.add_argument('--workers',type=int,default=1,help='Independent per-process pipelines for batch inference')
    selection = s.add_mutually_exclusive_group(required=True)
    selection.add_argument('--manifest',type=Path)
    selection.add_argument('--dataset',type=Path,help='Read the complete image catalog directly from this dataset')
    selection.add_argument('--resume',type=Path,help='Resume the pinned selection and configuration in an interrupted batch')
    s.add_argument('--sample-id',action='append',help='Optional selected IDs for a pilot run')
    s.add_argument('--config',type=Path)
    s.add_argument('--output',type=Path)
    for name in ('extract','crop'):
        s = sub.add_parser(name)
        s.add_argument('source',type=Path)
        s.add_argument('--config',type=Path)
        s.add_argument('--output',type=Path)
        s.add_argument('--soft-mask',type=Path,help='Explicit PDF image SMask; never inferred from black pixels')
    s = sub.add_parser('measure',help='Re-measure current ISeg artifacts without model inference')
    s.add_argument('--index',required=True,type=Path)
    s.add_argument('--mask-root',required=True,type=Path)
    s.add_argument('--semantic',required=True,type=Path)
    s.add_argument('--bindings',required=True,type=Path)
    s.add_argument('--config',type=Path)
    s.add_argument('--output',type=Path)
    s = sub.add_parser('report',help='Render report.html and its audit files for an existing run directory; loads no model')
    s.add_argument('--run',required=True,type=Path,help='Run directory written by extract or batch')
    s = sub.add_parser('retry-transport',help='Replay samples with provider transport errors in a finalized batch and rebuild evaluation and reporting')
    s.add_argument('--run',required=True,type=Path)
    s.add_argument('--workers',type=int,choices=range(1,5),default=1)
    s = sub.add_parser('evaluate',help='Re-evaluate finalized batch predictions against GT, then render report; no model inference')
    s.add_argument('--run',required=True,type=Path)
    s = sub.add_parser('vlm-score',help='Re-score saved VLM observations without new inference')
    s.add_argument('--run',required=True,type=Path)
    s = sub.add_parser('export-schemas',help='Regenerate every shipped schema from its contract and re-pin the VLM release')
    s = sub.add_parser('doctor',help='Check environment and local release/assets; never query models')
    s.add_argument('--config',type=Path)
    s = sub.add_parser('validate',help='Structurally validate one contract, and re-derive bindings when a semantic record is given')
    s.add_argument('task',choices=('layout','chart_type','coordinate','semantic_record','legend_binding','instance_binding'))
    s.add_argument('json_file',type=Path)
    s.add_argument('--semantic',type=Path,help='Semantic record; enables cross-reference re-derivation for binding contracts')
    s.add_argument('--legend-bindings',type=Path,help='Current legend binding archive; re-checks nested bindings of an instance binding')
    return p


TERMINAL_STATUSES = set(TERMINAL)
# A served process reports its own phase: up (prepared/running) is the outcome
# that was asked for, an exit or a crash is not.
SERVICE_STATUSES = {'prepared': 'complete', 'running': 'complete',
                    'exited': 'interrupted', 'failed': 'failed'}


def run_status(command,result):
    """Map one command's own status onto the run verdict without ever guessing."""
    status = result.get('status')
    if command=='serve':
        if status not in SERVICE_STATUSES:
            raise ValueError('unexpected_service_status:'+str(status))
        return SERVICE_STATUSES[status],status
    if status not in TERMINAL_STATUSES:
        raise ValueError('unexpected_command_status:'+str(status))
    return status,status


def prepare_output(selected,command):
    from scr.route.config import PROJECT
    from scr.route.io import new_run
    if selected is None:
        if command=='batch':
            from datetime import datetime
            from zoneinfo import ZoneInfo
            root=PROJECT/'output'
            root.mkdir(parents=True,exist_ok=True)
            prefix=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_')
            numbers=[int(p.name[len(prefix):]) for p in root.iterdir()
                     if p.is_dir() and p.name.startswith(prefix) and p.name[len(prefix):].isascii() and p.name[len(prefix):].isdecimal()]
            number=max(numbers,default=0)+1
            while True:
                destination=root/f'{prefix}{number}'
                try:
                    destination.mkdir()
                    return destination
                except FileExistsError:
                    number+=1
        if command=='extract':
            root=PROJECT/'output';root.mkdir(parents=True,exist_ok=True)
            count=1
            while True:
                destination=root/f'all_test_{count}'
                try:destination.mkdir();return destination
                except FileExistsError:count+=1
        return new_run(PROJECT/'output',command)
    selected = selected.resolve()
    if command == 'serve' and not selected.is_relative_to((PROJECT/'output').resolve()):
        raise ValueError('service_output_must_be_inside_F2D_output')
    if command=='batch' and selected.is_dir() and {p.name for p in selected.iterdir()}=={'_job'}:
        return selected
    selected.mkdir(parents=True,exist_ok=False)
    return selected


def main(argv=None):
    args = parser().parse_args(argv)
    if os.environ.get('F2D_ENV_PREFIX'):
        expected_prefix = Path(os.environ['F2D_ENV_PREFIX']).resolve()
        if os.environ.get('F2D_ALLOW_ANY_ENV') != '1' and Path(sys.prefix).resolve() != expected_prefix:
            raise RuntimeError(f'Run Chart2data using {expected_prefix}/bin/python (or unset F2D_ENV_PREFIX)')
    if args.command == 'generate-charts':
        from scr.route.chart_generation import generate_charts
        return generate_charts(args)
    from scr.route.config import load_config,resolve
    from scr.route.io import save_json,sha256
    if args.command=='export-schemas':
        # One command owns both halves: the schema files and the release pins.
        from scr.route.contracts.semantic import export_schemas
        from scr.vlm.release import SCHEMAS,refresh_manifest
        written=export_schemas(SCHEMAS)
        changed=refresh_manifest()
        print(json.dumps(dict(schemas=written,repinned=changed),ensure_ascii=False,indent=2))
        return 0
    if args.command=='validate':
        value=json.loads(args.json_file.read_text())
        if args.task in ('legend_binding','instance_binding'):
            from scr.route.contracts.bindings import InstanceBinding,LegendBinding,validate_legend_binding
            instance=args.task=='instance_binding'
            contract=InstanceBinding if instance else LegendBinding
            # A bare contract object and a current archive are both accepted; only
            # an archive carries the frozen observations a re-derivation needs.
            items=value.get('items') if isinstance(value,dict) else None
            archive=items is not None
            items=items if archive else ([value] if instance else [dict(binding=value)])
            for item in items:
                contract.model_validate(item if instance else item['binding'])
            cross_reference='not_performed_here'
            if args.semantic is not None and archive:
                # Structure alone accepts a binding the pipeline would reject, so
                # re-deriving it is what makes this a real cross-check.
                semantic=json.loads(args.semantic.read_text())
                if not instance:
                    for item in items:
                        validate_legend_binding(item['binding'],item['symbol_observation'],semantic)
                    cross_reference='rederived_from_semantic_record'
                else:
                    if args.legend_bindings is None:
                        raise ValueError('instance_binding_recheck_requires_legend_bindings_archive')
                    observations={item['predicted_entry_id']:item for item in json.loads(args.legend_bindings.read_text())['items']}
                    for item in items:
                        validate_legend_binding(item['legend_binding'],
                            observations[item['legend_binding']['predicted_entry_id']]['symbol_observation'],semantic)
                    cross_reference='nested_legend_rederived;iseg_graph_still_pipeline_only'
            print(json.dumps(dict(task=args.task,structural='valid',cross_reference=cross_reference),
                             ensure_ascii=False,indent=2))
            return 0
        from scr.route.contracts.semantic import validate
        validate(args.task,value)
        print(json.dumps(dict(task=args.task,structural='valid',cross_reference='contract_validator'),
                         ensure_ascii=False,indent=2))
        return 0
    if args.command=='doctor':
        from scr.vlm.release import verify_release
        config = load_config(args.config)
        report = dict(python=sys.executable,environment=Path(sys.prefix).name,vlm_release=verify_release()['format'],assets={})
        for name,path,expected in [('matmm',config.crop.weights,config.crop.sha256),
                                   ('iseg',config.iseg.checkpoint,config.iseg.sha256)]:
            actual = resolve(path)
            report['assets'][name] = dict(path=str(actual),exists=actual.is_file(),
                hash_matches=bool(expected and actual.is_file() and sha256(actual)==expected))
        report['dependencies'] = {}
        for name in ('numpy','scipy','Pillow','pydantic','jsonschema','requests','torch','torchvision','timm','transformers','safetensors','ultralytics'):
            try:report['dependencies'][name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:report['dependencies'][name]=None
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return 0 if all(a['hash_matches'] for a in report['assets'].values()) and all(report['dependencies'].values()) else 2
    if args.command=='batch' and args.resume:
        if args.config or args.sample_id or args.output:
            raise ValueError('batch_resume_uses_original_config_selection_and_output')
        from scr.route.batch import resume_batch
        result=resume_batch(args.resume,workers=args.workers)
        print(args.resume.resolve())
        return 0 if result['status']=='complete' else 2
    if args.command=='retry-transport':
        from scr.route.batch import retry_batch_transport
        receipt=retry_batch_transport(args.run,workers=args.workers)
        print(json.dumps(receipt,ensure_ascii=False,indent=2))
        return 2 if receipt.get('remaining_transport_sample_ids') or receipt.get('postprocessing_errors') else 0
    if args.command=='evaluate':
        from scr.metric.end_to_end import evaluate_run
        from scr.route.reporting import records_from_run,write_report
        root=args.run.resolve()
        if not (root/'prediction_manifest.jsonl').is_file():raise ValueError('evaluation_requires_batch_manifest')
        manifest=json.loads((root/'run_manifest.json').read_text())
        if not manifest.get('execution_finished'):raise ValueError('batch_predictions_not_finalized')
        records=records_from_run(root)
        if len(records)!=manifest['selected_count']:raise ValueError('batch_inventory_incomplete')
        evaluation=evaluate_run(records,roles=load_config(root/'config.json').datasets.roles())
        save_json(root/'evaluation'/'evaluation.json',evaluation)
        path=write_report(root,records,evaluation)
        print(json.dumps(dict(report=str(path),evaluation=str(root/'evaluation/evaluation.json')),ensure_ascii=False))
        return 0
    if args.command=='report':
        from scr.route.reporting import run_report
        path=run_report(args.run)
        print(json.dumps(dict(format='f2d-report.v1',run=str(Path(args.run).resolve()),report=str(path)),ensure_ascii=False))
        return 0
    if args.command=='vlm-score':
        from scr.route.vlm_benchmark import rescore_run
        print(json.dumps(rescore_run(args.run),ensure_ascii=False))
        return 0
    output = prepare_output(args.output,args.command)
    # Batch owns its manifest and rejects pre-existing run artifacts.
    if args.command!='batch':
        save_json(output/'run_manifest.json',dict(format='f2d-run.v1',command=args.command,python=sys.executable,status='running'))
    try:
        if args.command=='serve':
            from scr.vlm.server import ServerOptions,serve
            from urllib.parse import urlparse
            config=load_config().vlm
            port=args.port if args.port is not None else urlparse(config.base_url).port
            if port is None:raise ValueError('VLM configuration must include an explicit service port')
            model=args.model if args.model is not None else resolve(Path(config.model).expanduser())
            served_model_name=args.served_model_name or (str(args.model) if args.model is not None else config.model)
            result=serve(ServerOptions(model=model,host=args.host,port=port,
                served_model_name=served_model_name,gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,tensor_parallel_size=args.tensor_parallel_size,
                max_num_seqs=args.max_num_seqs,enforce_eager=args.enforce_eager),output)
        elif args.command=='vlm-eval':
            from scr.route.vlm_benchmark import run_vlm_benchmark
            if args.stress_suite:
                from scr.route.vlm_benchmark import run_vlm_stress
                result=run_vlm_stress(load_config(args.config),output)
            elif args.legend_review:
                from scr.route.vlm_benchmark import run_legend_ab
                result=run_legend_ab(load_config(args.config),output,args.legend_review,args.baseline_run,wide_context=args.wide_context)
            else:
                result=run_vlm_benchmark(load_config(args.config),output,count=args.count,workers=args.workers)
        elif args.command=='batch':
            from scr.route.batch import run_batch
            if args.workers<1:raise ValueError('workers must be positive')
            result=run_batch(args.manifest,load_config(args.config),output,sample_ids=args.sample_id,
                             workers=args.workers,dataset_path=args.dataset)
        elif args.command=='measure':
            from scr.route.pipeline import measure_artifacts
            result = measure_artifacts(json.loads(args.index.read_text()),args.mask_root,
                json.loads(args.semantic.read_text()),json.loads(args.bindings.read_text()),output/'measurement',
                allow_declared_inverted_axes=load_config(args.config).measure.allow_declared_inverted_axes)
        else:
            from scr.cv_crop import crop_panels
            from scr.route.assembly import build_detector,build_pipeline
            config = load_config(args.config)
            save_json(output/'config.json',config.model_dump())
            if args.command=='crop':
                detector = build_detector(config,output)
                options = dict(min_confidence=config.crop.confidence,duplicate_iou=config.crop.duplicate_iou,
                               refine=config.crop.content_aware)
                result = crop_panels(args.source,output/'crops',detector,soft_mask=args.soft_mask,**options)
            else:
                # The same assembly path as batch; only the input cardinality differs.
                pipeline = build_pipeline(config,output)
                result = pipeline.run(args.source,output/'extraction',soft_mask=args.soft_mask)
        save_json(output/'result.json',result)
        if args.command=='extract':
            # The same renderer batch uses; a report failure is recorded, never
            # allowed to hide an otherwise finished extraction.
            try:
                from scr.route.reporting import run_report
                result['report']=str(run_report(output))
            except Exception as exc:
                result['report_error']=f'{type(exc).__name__}: {exc}'
            save_json(output/'result.json',result)
        manifest=json.loads((output/'run_manifest.json').read_text())
        verdict,command_status=run_status(args.command,result)
        manifest.update(status=verdict,command_status=command_status)
        save_json(output/'run_manifest.json',manifest)
        print(output)
        return 0 if verdict not in {'failed','held','partial','interrupted'} else 2
    except (Exception, KeyboardInterrupt) as exc:
        # Preserve batch progress, pinned selection and model receipts on errors.
        try:manifest=json.loads((output/'run_manifest.json').read_text())
        except (OSError,ValueError):manifest=dict(format='f2d-run.v1')
        manifest.update(command=args.command,status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                        error=f'{type(exc).__name__}: {exc}')
        save_json(output/'run_manifest.json',manifest)
        raise


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'F2D error: {type(exc).__name__}: {exc}',file=sys.stderr)
        raise SystemExit(1)
