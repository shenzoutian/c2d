import json
from pathlib import Path
import pytest
from scr.vlm import server


@pytest.fixture
def model(tmp_path):
    root=tmp_path/'model';root.mkdir()
    config=dict(model_type='qwen3_vl',architectures=['Qwen3VLForConditionalGeneration'],
                text_config=dict(dtype='bfloat16',max_position_embeddings=262144))
    (root/'config.json').write_text(json.dumps(config))
    for name in ('preprocessor_config.json','tokenizer.json','tokenizer_config.json','chat_template.json'):
        (root/name).write_text('{}')
    (root/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={'total_size':4},weight_map={'layer':'weights.safetensors'})))
    (root/'weights.safetensors').write_bytes(b'fake')
    return root


def test_server_command_is_explicit_current_contract_without_model_import(model):
    options=server.ServerOptions(model,port=8011,served_model_name='c2d-qwen3-vl-2b')
    command=server.build_command(options)
    assert command[:3]==[str(server.PYTHON),'-m','vllm.entrypoints.openai.api_server']
    assert command[command.index('--gpu-memory-utilization')+1]=='0.9'
    assert command[command.index('--host')+1]=='127.0.0.1'
    assert command[command.index('--port')+1]=='8011'
    assert '--enforce-eager' in command and '--enable-lora' not in command
    assert json.loads(command[command.index('--limit-mm-per-prompt')+1])==dict(image=3,video=0)
    assert command[command.index('--mm-processor-cache-gb')+1]=='0'
    profile=json.loads(server.PROCESSOR.read_text())
    assert json.loads(command[command.index('--mm-processor-kwargs')+1])==profile['api_mm_processor_kwargs']
    assert json.loads(command[command.index('--structured-outputs-config')+1])==dict(backend='xgrammar',disable_any_whitespace=True)


def test_server_requires_an_explicit_port_from_the_runtime_config(model):
    with pytest.raises(ValueError,match='invalid_server_port'):server.build_command(server.ServerOptions(model))


@pytest.mark.parametrize('kwargs',[{'gpu_memory_utilization':float('nan')},{'gpu_memory_utilization':1.},
    {'tensor_parallel_size':0},{'max_model_len':262145},{'port':0},{'max_num_seqs':False}])
def test_server_rejects_invalid_resource_limits(model,kwargs):
    with pytest.raises(ValueError):server.build_command(server.ServerOptions(model,**kwargs))


def test_server_rejects_missing_weight_and_remote_model_id(model):
    (model/'weights.safetensors').unlink()
    with pytest.raises(ValueError,match='missing_shard'):server.build_command(server.ServerOptions(model,port=8011))
    with pytest.raises(ValueError,match='local_directory'):server.build_command(server.ServerOptions('Qwen/Qwen3-VL-8B-Instruct',port=8011))


def test_server_requires_explicit_devices_before_start(model,tmp_path,monkeypatch):
    monkeypatch.setattr(server,'OUTPUT_ROOT',tmp_path/'output')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(ValueError,match='explicit_nonempty'):
        server.serve(server.ServerOptions(model,port=8011),tmp_path/'output/run',wait=False)
    assert not (tmp_path/'output/run').exists()


@pytest.mark.parametrize('mask', [None, '0', ''], ids=['default', 'override', 'disabled'])
def test_service_device_selection_through_entry_points(model, tmp_path, monkeypatch, mask):
    import run

    if mask is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    monkeypatch.setattr(server, 'OUTPUT_ROOT', tmp_path)
    monkeypatch.setattr(run, 'prepare_output', lambda *_: tmp_path)
    monkeypatch.setattr(server.subprocess, 'check_output', lambda *args, **kwargs: '{}')
    devices = []

    class Process:
        pid = 123456

        def __init__(self, command, *, env, **kwargs):
            devices.append(env['CUDA_VISIBLE_DEVICES'])

        def wait(self):
            return 0

    monkeypatch.setattr(server.subprocess, 'Popen', Process)
    args = ['--model', str(model)]
    if mask == '':
        with pytest.raises(ValueError, match='explicit_nonempty'):
            run.main(['serve', *args])
        assert not devices
    else:
        run.main(['serve', *args])
        expected = mask or '0'
        assert devices == [expected]
        receipt = json.loads((tmp_path / 'server-receipt.json').read_text())
        assert receipt['cuda_visible_devices'] == expected
    assert server.os.environ.get('CUDA_VISIBLE_DEVICES') == mask


def test_server_receipt_and_child_only_cache_environment(model,tmp_path,monkeypatch):
    output=tmp_path/'output';monkeypatch.setattr(server,'OUTPUT_ROOT',output)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1');monkeypatch.setenv('SECRET_FOR_TEST','never-log-this')
    monkeypatch.setenv('PYTHONPATH','/unrelated/environment');captured={}
    monkeypatch.setenv('LD_LIBRARY_PATH','/system-or-unrelated/lib')
    class Process:
        pid=123456
        def poll(self):return None
        def wait(self):return 0
    def fake(command,**kwargs):captured.update(command=command,**kwargs);return Process()
    monkeypatch.setattr(server.subprocess,'check_output',lambda *a,**k:'{}')
    monkeypatch.setattr(server.subprocess,'Popen',fake)
    result=server.serve(server.ServerOptions(model,port=8011),output/'run',wait=False)
    assert result['status']=='running' and result['pid']==123456 and not result['ready']
    assert not result['model']['weight_content_hashes_verified']
    assert all(Path(path).is_relative_to(output/'run') for path in result['cache_paths'].values())
    assert 'PYTHONPATH' not in captured['env']
    assert captured['env']['CUDA_VISIBLE_DEVICES']=='0,1' and captured['env']['VLLM_ALLOW_RUNTIME_LORA_UPDATING']=='0'
    assert server.os.environ['PYTHONPATH']=='/unrelated/environment'
    expected_lib=str(server.PYTHON.parent.parent/'lib')
    assert captured['env']['LD_LIBRARY_PATH'].split(':')==[expected_lib,'/system-or-unrelated/lib']
    assert server.os.environ['LD_LIBRARY_PATH']=='/system-or-unrelated/lib'
    assert result['runtime_library_path_prefix']==expected_lib
    assert 'never-log-this' not in (output/'run/server-receipt.json').read_text()
    with pytest.raises(FileExistsError):server.serve(server.ServerOptions(model,port=8011),output/'run',wait=False)


def test_server_own_child_exit_is_recorded_without_readiness_claim(model,tmp_path,monkeypatch):
    output=tmp_path/'output';monkeypatch.setattr(server,'OUTPUT_ROOT',output);monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1')
    class Process:
        pid=123456
        def wait(self):return 9
    monkeypatch.setattr(server.subprocess,'check_output',lambda *a,**k:'{}')
    monkeypatch.setattr(server.subprocess,'Popen',lambda *a,**kw:Process())
    result=server.serve(server.ServerOptions(model,port=8011),output/'run')
    assert result['status']=='failed' and result['exit_code']==9 and not result['ready']


def test_qwen38_native_template_and_bf16_dual_gpu_command(model):
    config=json.loads((model/'config.json').read_text())
    config.update(model_type='qwen3_5',architectures=['Qwen3_5ForConditionalGeneration'],language_model_only=False)
    (model/'config.json').write_text(json.dumps(config))
    (model/'chat_template.json').unlink()
    (model/'chat_template.jinja').write_text('{{ messages }}')
    command=server.build_command(server.ServerOptions(model,port=8000,tensor_parallel_size=2))
    for key,value in {'--tensor-parallel-size':'2','--dtype':'bfloat16','--max-model-len':'16384',
                      '--max-num-seqs':'1','--max-num-batched-tokens':'2048'}.items():
        assert command[command.index(key)+1]==value
    assert json.loads(command[command.index('--default-chat-template-kwargs')+1])=={'enable_thinking':False}
    assert 'chat_template.jinja' in server.model_receipt(model)['config_sha256']


def test_single_file_safetensors_model_receipt(tmp_path):
    root=tmp_path/'host2b';root.mkdir()
    (root/'config.json').write_text(json.dumps(dict(model_type='qwen3_vl',architectures=['Qwen3VLForConditionalGeneration'],text_config=dict(dtype='bfloat16',max_position_embeddings=262144))))
    for name in ('preprocessor_config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'):
        (root/name).write_text('{}')
    (root/'model.safetensors').write_bytes(b'fake-single-shard')
    receipt=server.model_receipt(root)
    assert len(receipt['weights'])==1 and receipt['weights'][0]['name']=='model.safetensors'


def test_qwen4_moe_fp8_auto_python_and_trust_remote_code(tmp_path):
    root=tmp_path/'qwen4';root.mkdir()
    config=dict(model_type='qwen4_moe',architectures=['Qwen4MoeForConditionalGeneration'],
                language_model_only=False,
                quantization_config=dict(quant_method='compressed-tensors'),
                text_config=dict(dtype='bfloat16',max_position_embeddings=1048576))
    (root/'config.json').write_text(json.dumps(config))
    for name in ('preprocessor_config.json','tokenizer_config.json','tiktoken.model','encoding_qwen4.py'):
        (root/name).write_text('{}')
    (root/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={'total_size':4},weight_map={'layer':'weights.safetensors'})))
    (root/'weights.safetensors').write_bytes(b'fake')
    command=server.build_command(server.ServerOptions(root,port=8000,max_num_seqs=8))
    assert command[:3]==[str(server.QWEN4_PYTHON),'-m','vllm.entrypoints.openai.api_server']
    assert command[command.index('--dtype')+1]=='auto'
    assert command[command.index('--max-num-seqs')+1]=='8'
    assert '--trust-remote-code' in command
    assert '--trust-request-mm-kwargs' in command
    assert command[command.index('--mm-encoder-attn-backend')+1]=='TORCH_SDPA'
    assert '--enable-prefix-caching' in command
    receipt=server.model_receipt(root)
    assert receipt['quantization_method']=='compressed-tensors'
    assert 'tiktoken.model' in receipt['config_sha256'] and 'encoding_qwen4.py' in receipt['config_sha256']
