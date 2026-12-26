"""Candidate-free three-image observation caching and explicit preflight holds."""
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, PngImagePlugin

from scr.vlm.focus import create_symbol_focus
from scr.vlm.highlight import create_symbol_highlight
from scr.vlm.runtime import VLMRuntime
from scr.route.contracts.semantic import TRACE_PREFIX


def runtime_release():
    folder=Path(__file__).resolve().parents[3]/'scr/vlm/prompts'
    return SimpleNamespace(prompts={name:(folder/(name+'.txt')).read_text().strip()
        for name in ('system','symbol_observation')})


def evidence(root,*,full_canvas=False):
    root.mkdir();rgb=Image.new('RGB',(260,100),'white');mask=Image.new('L',rgb.size)
    mask.putpixel((130,50),127)
    if full_canvas:
        mask.putpixel((0,0),1);mask.putpixel((259,99),255)
    image=root/'original.png';symbol=root/'symbol.png';rgb.save(image);mask.save(symbol)
    focus=create_symbol_focus(image,symbol,root/'focus')
    return focus,create_symbol_highlight(focus,root/'highlight')


class RecordingClient:
    max_attempts=1
    def __init__(self,fail_observation=False):
        self.response_traces=[];self.observations=0;self.fail_observation=fail_observation
    def complete_json(self,image,**kwargs):
        assert kwargs['response_schema_name']==TRACE_PREFIX+'_symbol_observation'
        self.observations+=1
        assert len(kwargs['additional_image_paths'])==2
        assert kwargs['image_roles']==['symbol_context_rgb','symbol_context_mask','symbol_context_highlight']
        assert kwargs['image_canvas_groups']==[0,0,0]
        assert 'request_context' not in kwargs
        self.response_traces.append({'request_sha256':f'observation-{self.observations}'})
        if self.fail_observation:return dict(status='failed',error='fixture transport failure')
        return dict(status='ok',observation=dict(status='readable',uniqueness='unique',observed_text='Label 1',candidate_texts=[],color=dict(description=None,rgb_hint=None),reason=None))


def test_cache_reuses_identical_wire_bytes_at_new_paths_but_not_reencoded_highlight(tmp_path):
    focus,hint=evidence(tmp_path/'first');client=RecordingClient()
    runtime=VLMRuntime(client,model='cpu-fixture',release=runtime_release())
    first=runtime.observe_legend_symbol(focus=focus,highlight=hint)
    other,other_hint=evidence(tmp_path/'other')
    second=runtime.observe_legend_symbol(focus=other,highlight=other_hint)
    assert client.observations==1 and first['cache_hit'] is False and second['cache_hit'] is True
    assert second['request_sha256']=='observation-1'
    # Caller mutation never corrupts the cached receipt.
    second['observation']['observed_text']='tampered'
    assert runtime.observe_legend_symbol(focus=other,highlight=other_hint)['observation']['observed_text']=='Label 1'
    # Equivalent pixels with different PNG metadata are distinct wire evidence.
    item=other_hint['images'][0];path=Path(item['path'])
    with Image.open(path) as image:pixels=image.copy()
    metadata=PngImagePlugin.PngInfo();metadata.add_text('fixture','lossless reencoding')
    pixels.save(path,pnginfo=metadata);item['file_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    third=runtime.observe_legend_symbol(focus=other,highlight=other_hint)
    assert client.observations==2 and third['cache_hit'] is False
    assert third['request_sha256']=='observation-2'
    assert third['highlight_file_sha256s']==[item['file_sha256']]


def test_source_bytes_are_in_cache_identity_even_when_context_pixels_unchanged(tmp_path):
    focus,hint=evidence(tmp_path/'first');client=RecordingClient()
    runtime=VLMRuntime(client,model='cpu-fixture',release=runtime_release())
    first=runtime.observe_legend_symbol(focus=focus,highlight=hint)
    source=Path(focus['source_images'][0]['path'])
    with Image.open(source) as image:pixels=image.copy()
    metadata=PngImagePlugin.PngInfo();metadata.add_text('fixture','source bytes changed')
    pixels.save(source,pnginfo=metadata)
    revised=create_symbol_focus(source,focus['source_images'][1]['path'],tmp_path/'revised-focus')
    revised_hint=create_symbol_highlight(revised,tmp_path/'revised-highlight')
    second=runtime.observe_legend_symbol(focus=revised,highlight=revised_hint)
    assert first['context_file_sha256s']==second['context_file_sha256s']
    assert first['highlight_file_sha256s']==second['highlight_file_sha256s']
    assert first['source_file_sha256s']!=second['source_file_sha256s']
    assert client.observations==2 and second['cache_hit'] is False


def test_failed_observation_is_cached_with_all_source_and_payload_receipts(tmp_path):
    focus,hint=evidence(tmp_path/'first');client=RecordingClient(fail_observation=True)
    runtime=VLMRuntime(client,model='cpu-fixture',release=runtime_release())
    first=runtime.observe_legend_symbol(focus=focus,highlight=hint)
    receipt=runtime.observe_legend_symbol(focus=focus,highlight=hint)
    assert 'error' in receipt and 'observation' not in receipt and receipt['cache_hit'] is True
    assert first['cache_hit'] is False
    assert receipt['source_file_sha256s']==[i['file_sha256'] for i in focus['source_images']]
    assert receipt['context_file_sha256s']==[i['file_sha256'] for i in focus['images']]
    assert receipt['highlight_file_sha256s']==[i['file_sha256'] for i in hint['images']]
    assert receipt['request_sha256']=='observation-1' and client.observations==1


def test_full_canvas_context_is_held_without_http_or_removing_mask_support(tmp_path):
    focus,hint=evidence(tmp_path/'full',full_canvas=True);client=RecordingClient()
    runtime=VLMRuntime(client,model='cpu-fixture',release=runtime_release())
    before=[Path(i['path']).read_bytes() for i in focus['source_images']+focus['images']]
    for _ in range(2):
        receipt=runtime.observe_legend_symbol(focus=focus,highlight=hint)
        assert receipt['error']=='legend_context_is_full_canvas'
        assert receipt['request_sha256'] is None and receipt['cache_hit'] is False
        assert receipt['source_file_sha256s']==[i['file_sha256'] for i in focus['source_images']]
        assert receipt['context_file_sha256s']==[i['file_sha256'] for i in focus['images']]
        assert receipt['highlight_file_sha256s']==[i['file_sha256'] for i in hint['images']]
    assert client.observations==0 and client.response_traces==[]
    assert before==[Path(i['path']).read_bytes() for i in focus['source_images']+focus['images']]
    assert focus['support_pixels']==3


@pytest.mark.parametrize('field',['focus','highlight'])
def test_cached_observation_still_validates_current_derivatives(tmp_path,field):
    focus,hint=evidence(tmp_path/'first');client=RecordingClient()
    runtime=VLMRuntime(client,model='cpu-fixture',release=runtime_release())
    runtime.observe_legend_symbol(focus=focus,highlight=hint)
    corrupt=deepcopy(focus if field=='focus' else hint)
    corrupt['images'][0]['file_sha256']='0'*64
    with pytest.raises(ValueError):runtime.observe_legend_symbol(
        focus=corrupt if field=='focus' else focus,highlight=corrupt if field=='highlight' else hint)
    assert client.observations==1


def test_retired_instance_api_is_absent():
    import scr.vlm.highlight as highlight
    import scr.vlm.generation as generation
    assert not hasattr(VLMRuntime,'match_masks')
    assert not hasattr(highlight,'create_target_highlight')
    assert not hasattr(highlight,'validate_target_highlight')
    assert not hasattr(generation,'mask_binding_choices')
