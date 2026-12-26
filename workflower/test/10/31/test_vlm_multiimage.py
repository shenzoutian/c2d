"""Single semantic image and exact three-image legend observation transport."""
import base64
import hashlib
from io import BytesIO
import json
from PIL import Image
import pytest
from scr.vlm.client import VLMHTTPClient
from scr.vlm.messages import system_prompt
from scr.route.contracts.semantic import TRACE_PREFIX

ROLES=['symbol_context_rgb','symbol_context_mask','symbol_context_highlight']


@pytest.fixture
def images(tmp_path):
    panel=tmp_path/'context.png';mask=tmp_path/'symbol.png';hint=tmp_path/'hint.png'
    Image.new('RGB',(20,12),'red').save(panel)
    image=Image.new('L',(20,12),0);image.putpixel((3,4),127);image.save(mask)
    Image.new('RGB',(20,12),'blue').save(hint)
    return panel,mask,hint


def options():
    return dict(user_prompt='Read only the adjacent legend label.',model='cpu-test',
        response_schema=dict(type='object',properties={'answer':{'type':'string'}},required=['answer'],additionalProperties=False),
        response_schema_name=TRACE_PREFIX+'_symbol_observation',training_message_format=True,system_prompt=system_prompt())


def mock_post(monkeypatch,captured):
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'choices':[{'finish_reason':'stop','message':{'content':'{"answer": "unassigned"}'}}]}
    def post(*args,**kwargs):captured.append(kwargs['json']);return Response()
    monkeypatch.setattr('scr.vlm.client.requests.post',post)


def test_three_native_images_keep_exact_roles_modes_bytes_and_one_canvas(images):
    panel,mask,hint=images;client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    payload=client.build_payload(panel,additional_image_paths=(mask,hint),image_roles=ROLES,**options())
    content=payload['messages'][1]['content']
    assert [block['type'] for block in content]==['text','image_url']*3+['text']
    for index,path in enumerate(images):
        assert ROLES[index] in content[index*2]['text']
        prefix,encoded=content[index*2+1]['image_url']['url'].split(',',1)
        assert prefix=='data:image/png;base64' and base64.b64decode(encoded)==path.read_bytes()
    with Image.open(BytesIO(base64.b64decode(content[3]['image_url']['url'].split(',',1)[1]))) as seen:
        assert seen.mode=='L' and seen.size==(20,12) and seen.getpixel((3,4))==127
    assert payload['mm_processor_kwargs']=={'min_pixels':65536,'max_pixels':1048576}


def test_trace_records_three_images_and_mask_changes_request_identity(images,monkeypatch):
    panel,mask,hint=images;captured=[];mock_post(monkeypatch,captured)
    client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    for shade in (127,255):
        image=Image.new('L',(20,12),0);image.putpixel((3,4),shade);image.save(mask)
        result=client.complete_json(panel,additional_image_paths=(mask,hint),image_roles=ROLES,
            image_canvas_groups=[0,0,0],response_validator=lambda _:None,**options())
        assert result['status']=='ok'
        trace=client.response_traces[-1]
        assert trace['image_paths']==[str(path.resolve()) for path in images]
        assert trace['image_sha256s']==[hashlib.sha256(path.read_bytes()).hexdigest() for path in images]
        assert trace['image_roles']==ROLES and trace['image_canvas_groups']==[0,0,0]
        redacted=trace['request_payload_without_image']['messages'][1]['content']
        assert [block['type'] for block in redacted]==['text','image_url']*3+['text']
        assert 'base64' not in json.dumps(trace)
    first,second=client.response_traces
    assert first['image_sha256']==second['image_sha256']
    assert first['image_sha256s'][1]!=second['image_sha256s'][1]
    assert first['request_sha256']!=second['request_sha256']
    assert first['request_order_sensitive_sha256']!=second['request_order_sensitive_sha256']


def test_single_image_retains_semantic_message_and_trace_contract(images,monkeypatch):
    panel,*_=images;captured=[];mock_post(monkeypatch,captured)
    client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    assert client.complete_json(panel,response_validator=lambda _:None,**options())['status']=='ok'
    assert [block['type'] for block in captured[0]['messages'][1]['content']]==['image_url','text']
    trace=client.response_traces[0]
    assert trace['image_paths']==[trace['image_path']] and trace['image_sha256s']==[trace['image_sha256']]


@pytest.mark.parametrize('extra_count',[1,3,4,6,8,9])
def test_other_image_counts_are_rejected_before_transport(images,extra_count):
    panel,mask,_=images;client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    with pytest.raises(ValueError,match='exactly one or three'):
        client.build_payload(panel,additional_image_paths=(mask,)*extra_count,**options())


@pytest.mark.parametrize('roles',[None,[],['original_rgb','symbol','geometry'],ROLES[::-1],ROLES[:2]])
def test_three_images_require_exact_ordered_roles(images,roles):
    panel,mask,hint=images;client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    with pytest.raises(ValueError,match='exact ordered'):
        client.build_payload(panel,additional_image_paths=(mask,hint),image_roles=roles,**options())


def test_every_image_format_mode_and_canvas_is_checked(images,tmp_path):
    panel,mask,hint=images;client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    bad=tmp_path/'mask.tiff';bad.write_bytes(mask.read_bytes())
    with pytest.raises(ValueError,match='unsupported image format'):
        client.build_payload(panel,additional_image_paths=(bad,hint),image_roles=ROLES,**options())
    with pytest.raises(TypeError,match='sequence of paths'):
        client.build_payload(panel,additional_image_paths=mask,**options())
    with pytest.raises(ValueError,match='native RGB, L, RGB'):
        client.build_payload(panel,additional_image_paths=(panel,hint),image_roles=ROLES,**options())
    changed=tmp_path/'resized.png';Image.new('L',(19,12),0).save(changed)
    with pytest.raises(ValueError,match='share the original canvas'):
        client.build_payload(panel,additional_image_paths=(changed,hint),image_roles=ROLES,**options())
    with pytest.raises(ValueError,match='same native canvas'):
        client.build_payload(panel,additional_image_paths=(mask,hint),image_roles=ROLES,image_canvas_groups=[0,1,0],**options())
    with pytest.raises(ValueError,match='shared system prompt'):
        client.build_payload(panel,**dict(options(),system_prompt=''))


def test_axis_audit_uses_registered_pair_and_independent_slot_sheet(images,tmp_path):
    panel,mask,hint=images
    sheet=tmp_path/'sheet.png'
    Image.new('RGB',(40,35),'white').save(sheet)
    client=VLMHTTPClient(base_url='http://unused.invalid/v1')
    kwargs=dict(options(),response_schema_name='tick_audit',image_roles=['original_rgb','axis_tick_review','axis_tick_slot_crops'],
                image_canvas_groups=[0,0,1])
    content=client.build_payload(panel,additional_image_paths=[hint,sheet],**kwargs)['messages'][1]['content']
    assert [b['type'] for b in content]==['text','image_url']*3+['text']
    with pytest.raises(ValueError,match='native RGB'):
        client.build_payload(panel,additional_image_paths=[mask,sheet],**kwargs)
    with pytest.raises(ValueError,match='exact ordered'):
        client.build_payload(panel,additional_image_paths=[hint,sheet],**dict(kwargs,response_schema_name='coordinate'))
