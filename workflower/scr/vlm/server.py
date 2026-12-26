"""Transparent local vLLM launch support for the unique run.py entry point.

The vLLM child inherits the host's device mask when supplied. The project
default applies only to the service child and is recorded in its receipt.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from scr.route.contracts.digest import sha256_file
import json
import math
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OUTPUT_ROOT = PROJECT / 'output'
PYTHON = Path(os.environ.get('C2D_VLLM_PYTHON', sys.executable))
QWEN4_PYTHON = Path(os.environ.get('C2D_QWEN4_PYTHON', os.environ.get('C2D_VLLM_PYTHON', sys.executable)))
PROCESSOR = ROOT / 'processor.json'


@dataclass(frozen=True)
class ServerOptions:
    model: str | Path
    host: str = '127.0.0.1'
    # The endpoint and the advertised model id come from the authoritative
    # runtime config; this class never carries its own copy of them.
    port: int | None = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = .90
    max_model_len: int = 16384
    served_model_name: str | None = None
    max_num_seqs: int = 1
    enforce_eager: bool = True
    python_executable: str | Path | None = None


_sha256 = sha256_file


def _save(path, value):
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def _processor():
    profile=json.loads(PROCESSOR.read_text())
    bounds=profile['api_mm_processor_kwargs']
    if set(bounds)!={'min_pixels','max_pixels'} or any(type(v) is not int or v<=0 for v in bounds.values()):
        raise ValueError('invalid_vlm_processor_pixel_contract')
    if bounds['min_pixels']>bounds['max_pixels']:
        raise ValueError('invalid_vlm_processor_pixel_range')
    return profile, bounds


def model_receipt(model):
    """Inspect file metadata and small config hashes without loading tensors.

    A full weight content hash is intentionally not claimed. HF blob filenames
    and the weight-index hash are recorded as identifiers, not verified hashes.
    """
    root=Path(model).expanduser().resolve()
    if not root.is_dir():raise ValueError('vlm_model_must_be_an_existing_local_directory')
    has_index=(root/'model.safetensors.index.json').is_file()
    has_single=(root/'model.safetensors').is_file()
    if not (has_index or has_single):raise ValueError('vlm_model_missing_file: model.safetensors')
    names=('config.json','preprocessor_config.json','tokenizer_config.json')
    if has_index:names=(*names,'model.safetensors.index.json')
    tokenizers=[name for name in ('tokenizer.json','tiktoken.model','tokenizer-compat/tokenizer.json') if (root/name).is_file()]
    if not tokenizers:raise ValueError('vlm_model_missing_file: tokenizer.json')
    templates=[name for name in ('chat_template.jinja','chat_template.json','encoding_qwen4.py','tokenizer-compat/chat_template.jinja') if (root/name).is_file()]
    if not templates:raise ValueError('vlm_model_missing_chat_template')
    names=(*names,*tokenizers,*templates)
    for name in names:
        if not (root/name).is_file():raise ValueError('vlm_model_missing_file: '+name)
    config=json.loads((root/'config.json').read_text())
    if config.get('model_type') not in {'qwen3_vl','qwen3_5','qwen4_moe'}:
        raise ValueError('server_requires_supported_qwen_vision_model')
    if config.get('language_model_only') is True:
        raise ValueError('server_requires_vision_model')
    if has_index:
        index=json.loads((root/'model.safetensors.index.json').read_text())
        shards=sorted(set(index.get('weight_map',{}).values()))
        if not shards:raise ValueError('vlm_model_weight_index_empty')
        total_size=index.get('metadata',{}).get('total_size')
    else:
        shards=['model.safetensors']
        total_size=(root/'model.safetensors').stat().st_size
    weights=[]
    for name in shards:
        if not isinstance(name,str) or Path(name).name!=name:
            raise ValueError('vlm_model_shard_name_must_be_local_basename')
        path=root/name
        if not path.is_file():raise ValueError('vlm_model_missing_shard: '+name)
        stat=path.stat()
        if stat.st_size<=0:raise ValueError('vlm_model_empty_shard: '+name)
        weights.append(dict(name=name,resolved_path=str(path.resolve()),bytes=stat.st_size,
                            mtime_ns=stat.st_mtime_ns))
    quant_cfg=config.get('quantization_config')
    quant_method=quant_cfg.get('quant_method') if isinstance(quant_cfg,dict) else None
    return dict(path=str(root),model_type=config['model_type'],architectures=config.get('architectures'),
        text_dtype=config.get('text_config',{}).get('dtype'),
        quantization_method=quant_method,
        max_position_embeddings=config.get('text_config',{}).get('max_position_embeddings'),
        weight_index_total_bytes=total_size,weights=weights,
        weight_content_hashes_verified=False,
        config_sha256={name:_sha256(root/name) for name in names})


def build_command(options: ServerOptions):
    """Return argv only; this function does not import an engine or touch a GPU."""
    if not isinstance(options,ServerOptions):raise TypeError('ServerOptions required')
    if not options.host or any(char.isspace() for char in options.host):raise ValueError('invalid_server_host')
    if type(options.port) is not int or not 1<=options.port<=65535:raise ValueError('invalid_server_port')
    for value in (options.tensor_parallel_size,options.max_model_len,options.max_num_seqs):
        if type(value) is not int or value<=0:raise ValueError('server_resource_limits_must_be_positive_integers')
    if isinstance(options.gpu_memory_utilization,bool) or not math.isfinite(options.gpu_memory_utilization) or not 0<options.gpu_memory_utilization<1:
        raise ValueError('invalid_gpu_memory_utilization')
    if type(options.enforce_eager) is not bool:raise ValueError('enforce_eager_must_be_boolean')
    if options.served_model_name is not None and not options.served_model_name.strip():
        raise ValueError('invalid_served_model_name')
    model=model_receipt(options.model)
    if model['max_position_embeddings'] and options.max_model_len>model['max_position_embeddings']:
        raise ValueError('server_context_exceeds_model_position_limit')
    _,bounds=_processor()
    python_bin=Path(options.python_executable) if options.python_executable is not None else (
        QWEN4_PYTHON if model.get('model_type')=='qwen4_moe' else PYTHON)
    dtype_arg='auto' if model.get('quantization_method') else 'bfloat16'
    command=[str(python_bin),'-m','vllm.entrypoints.openai.api_server',
        '--model',model['path'],'--host',options.host,'--port',str(options.port),
        '--tensor-parallel-size',str(options.tensor_parallel_size),
        '--gpu-memory-utilization',str(options.gpu_memory_utilization),
        '--max-model-len',str(options.max_model_len),'--max-num-seqs',str(options.max_num_seqs),
        '--dtype',dtype_arg,'--limit-mm-per-prompt',json.dumps({'image':3,'video':0},separators=(',',':')),
        # vLLM 0.28 can retain API-only image entries after rejected requests,
        # producing P0/P1 cache drift on later multi-image requests. Send the
        # actual processed images to the engine for every request.
        '--mm-processor-cache-gb','0',
        '--max-num-batched-tokens','4096' if options.max_num_seqs>1 else '2048',
        '--default-chat-template-kwargs',json.dumps({'enable_thinking':False},separators=(',',':')),
        '--mm-processor-kwargs',json.dumps(bounds,sort_keys=True,separators=(',',':')),
        '--structured-outputs-config',json.dumps({'backend':'xgrammar','disable_any_whitespace':True},separators=(',',':'))]
    if model.get('model_type')=='qwen4_moe':
        command.extend(['--trust-remote-code','--trust-request-mm-kwargs','--mm-encoder-attn-backend','TORCH_SDPA'])
    if options.max_num_seqs>1:command.append('--enable-prefix-caching')
    if options.served_model_name is not None:command.extend(['--served-model-name',options.served_model_name])
    if options.enforce_eager:command.append('--enforce-eager')
    return command


def _child_environment(output, inherited, *, python_bin=PYTHON):
    environment=dict(inherited)
    caches={
        'XDG_CACHE_HOME':'cache/xdg','HF_HOME':'cache/huggingface',
        'HF_HUB_CACHE':'cache/huggingface/hub','HUGGINGFACE_HUB_CACHE':'cache/huggingface/hub',
        'TORCH_HOME':'cache/torch','TORCHINDUCTOR_CACHE_DIR':'cache/torchinductor',
        'TORCH_EXTENSIONS_DIR':'cache/torch-extensions','NUMBA_CACHE_DIR':'cache/numba',
        'TRITON_CACHE_DIR':'cache/triton','VLLM_CACHE_ROOT':'cache/vllm',
        'FLASHINFER_WORKSPACE_BASE':'cache/flashinfer-workspace','TVM_FFI_CACHE_DIR':'cache/tvm-ffi',
        'VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR':'cache/flashinfer-autotune',
        'VLLM_CONFIG_ROOT':'cache/vllm-config','CUDA_CACHE_PATH':'cache/cuda',
        'PYTHONPYCACHEPREFIX':'cache/python','TMPDIR':'tmp','TEMP':'tmp','TMP':'tmp'}
    for key,relative in caches.items():
        path=output/relative;path.mkdir(parents=True,exist_ok=True);environment[key]=str(path)
    environment.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                       VLLM_ALLOW_RUNTIME_LORA_UPDATING='0',VLLM_NO_USAGE_STATS='1',
                       DO_NOT_TRACK='1',PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1')
    # Prevent accidental package/code injection from another Conda checkout.
    environment.pop('PYTHONPATH',None);environment.pop('PYTHONHOME',None)
    environment.pop('ALL_PROXY',None);environment.pop('all_proxy',None)
    environment['CONDA_PREFIX']=str(python_bin.parent.parent)
    environment['PATH']=str(python_bin.parent)+os.pathsep+environment.get('PATH','')
    # torch may otherwise load the older system libstdc++ first, leaving
    # Conda's SQLite/ICU extension unable to resolve its newer CXXABI symbols.
    library=str(python_bin.parent.parent/'lib')
    inherited_libraries=[p for p in environment.get('LD_LIBRARY_PATH','').split(os.pathsep) if p and p!=library]
    environment['LD_LIBRARY_PATH']=os.pathsep.join([library,*inherited_libraries])
    return environment,{key:environment[key] for key in caches}


def serve(options: ServerOptions, output, *, wait=True):
    """Start this run's server child and return its receipt (not readiness).

    Only explicit output paths inside F2D/output are allowed. ``wait=False``
    records a detached running child; it does not claim API readiness. ``wait``
    observes only this child. Interruptions never send signals to any process.
    """
    if os.environ.get('F2D_ENV_PREFIX'):
        expected=Path(os.environ['F2D_ENV_PREFIX']).resolve()
        if Path(sys.prefix).resolve()!=expected:
            raise RuntimeError('vlm_server_requires_configured_env')
    command=build_command(options)
    output=Path(output).expanduser().resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()):raise ValueError('server_output_must_be_inside_F2D_output')
    if output==Path(options.model).resolve() or output.is_relative_to(Path(options.model).resolve()):
        raise ValueError('server_output_cannot_overlap_model_directory')
    receipt_path=output/'server-receipt.json';log_path=output/'server.log'
    if receipt_path.exists() or log_path.exists():raise FileExistsError('server_run_already_exists')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    devices=[v.strip() for v in visible.split(',')] if visible else []
    if not devices or any(not v or v=='-1' for v in devices) or len(devices)!=len(set(devices)):
        raise ValueError('explicit_nonempty_CUDA_VISIBLE_DEVICES_required')
    if len(devices)<options.tensor_parallel_size:raise ValueError('tensor_parallel_size_exceeds_visible_device_count')
    output.mkdir(parents=True,exist_ok=True)
    receipt_model=model_receipt(options.model)
    python_bin=Path(options.python_executable) if options.python_executable is not None else (
        QWEN4_PYTHON if receipt_model.get('model_type')=='qwen4_moe' else PYTHON)
    environment,caches=_child_environment(output,os.environ,python_bin=python_bin)
    environment['CUDA_VISIBLE_DEVICES']=visible
    profile,_=_processor()
    versions=json.loads(subprocess.check_output([str(python_bin),'-c',
        "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ('vllm','torch','torchvision','transformers','tokenizers','xgrammar')}))"],env=environment,text=True))
    receipt=dict(format='f2d-vlm-server.v1',status='prepared',ready=False,
        created_at=datetime.now(timezone.utc).isoformat(),argv=command,
        cwd=str(output),python=str(python_bin),cuda_visible_devices=visible,
        model=receipt_model,served_model_name=options.served_model_name or str(Path(options.model).resolve()),
        host=options.host,port=options.port,base_url=f'http://{options.host}:{options.port}/v1',
        lora_enabled=False,processor=profile,processor_sha256=_sha256(PROCESSOR),
        serving_pixel_parity_certified=bool(profile.get('serving_pixel_parity_certified',False)),
        dependencies=versions,cache_paths=caches,log_path=str(log_path),
        runtime_library_path_prefix=str(python_bin.parent.parent/'lib'),
        readiness_policy='Host must check /health and /v1/models; process creation is not readiness')
    _save(receipt_path,receipt)
    process=None
    try:
        with log_path.open('xb') as log:
            process=subprocess.Popen(command,cwd=output,env=environment,stdin=subprocess.DEVNULL,
                                     stdout=log,stderr=subprocess.STDOUT,start_new_session=not wait)
            receipt.update(status='running',pid=process.pid)
            _save(receipt_path,receipt)
            if wait:
                code=process.wait()
                receipt.update(status='exited' if code==0 else 'failed',exit_code=code,
                               exited_at=datetime.now(timezone.utc).isoformat())
            else:
                code=process.poll()
                if code is not None:receipt.update(status='exited' if code==0 else 'failed',exit_code=code)
    except KeyboardInterrupt:
        receipt.update(status='interrupted',exit_code=process.poll() if process is not None else None)
        _save(receipt_path,receipt)
        raise
    except Exception as exc:
        receipt.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        _save(receipt_path,receipt)
        raise
    _save(receipt_path,receipt)
    return receipt
