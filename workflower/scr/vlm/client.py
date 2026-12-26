"""Current OpenAI/vLLM transport: shared system message and native images."""
import base64
import hashlib
from copy import deepcopy
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .messages import ROOT, digest, system_prompt
from .serialization import ordered_schema
from .generation import generation_invariants


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def request_image_paths(image_path, additional_image_paths=()):
    """Accept one semantic image or the three legend/tick-review images."""
    if isinstance(additional_image_paths,(str,bytes,Path)):
        raise TypeError('additional_image_paths must be a sequence of paths')
    paths=[Path(image_path),*(Path(path) for path in additional_image_paths)]
    if len(paths) not in (1,3):
        raise ValueError('VLM permits exactly one or three images per request')
    return paths


def wire_schema(canonical_schema,*,request_context=None):
    r"""Generation-only overlay for xgrammar 0.2.3; Host remains authoritative.

    That backend compiles the unanchored JSON-Schema /\S/ search into a
    one-character grammar; Text.minLength also excludes JSON escaped strings.
    Issue.path's canonical wildcard also compiles to an UNESCAPED character
    range containing JSON quotes/control bytes, allowing the grammar to absorb
    arbitrary trailing output as the path string. Generate it as basic_string
    and validate its JSON Pointer syntax in the canonical validator. This is
    deliberately not a raw-response repair or a relaxed JSON grammar.
    Property order matches causal SFT targets, without changing JSON meaning.
    """
    schema=deepcopy(canonical_schema)
    def walk(value):
        if isinstance(value,dict):
            if value.get('pattern')==r'\S':
                value.pop('pattern')
                value.pop('minLength',None)
                value.pop('maxLength',None)
            elif value.get('pattern')==r'^(?:/.*)?$':
                value.pop('pattern')
            for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    walk(schema)
    return ordered_schema(generation_invariants(schema,request_context))


class VLMHTTPClient:
    max_attempts = 1

    def __init__(self, *, base_url, api_key='EMPTY', timeout=180, release=None,
                 repetition_penalty=None, retry_on_loop_or_timeout=False):
        self.base_url, self.api_key, self.timeout = base_url.rstrip('/'), api_key, timeout
        self.response_traces = []
        self._trace_lock = threading.Lock()
        self.release = release
        self.repetition_penalty = float(repetition_penalty) if repetition_penalty is not None else None
        self.retry_on_loop_or_timeout = bool(retry_on_loop_or_timeout)

    def build_payload(self, image_path, *, user_prompt, model, response_schema,
                      response_schema_name, max_tokens=8192, additional_image_paths=(), image_roles=None,
                      image_canvas_groups=None, repetition_penalty=None, **kwargs):
        expected_system=system_prompt(self.release)
        if not kwargs.get('training_message_format') or kwargs.get('system_prompt')!=expected_system:
            raise ValueError('VLM requires the shared system prompt followed by native images and task text')
        from PIL import Image
        paths=request_image_paths(image_path,additional_image_paths)
        tick_review=response_schema_name=='tick_audit'
        expected_roles=(['original_rgb','axis_tick_review','axis_tick_slot_crops'] if tick_review else
                        ['symbol_context_rgb','symbol_context_mask','symbol_context_highlight'])
        if len(paths)==3 or tick_review:
            if len(paths)!=3 or not isinstance(image_roles,(list,tuple)) or list(image_roles)!=expected_roles:
                raise ValueError('Three-image observation requires exact ordered task roles')
        elif image_roles is not None and (not isinstance(image_roles,(list,tuple))
                or list(image_roles)!=['original_rgb']):
            raise ValueError('Single-image semantics permits only the original_rgb role')
        groups=image_canvas_groups if image_canvas_groups is not None else [0]*len(paths)
        if not isinstance(groups,(list,tuple)) or len(groups)!=len(paths) or any(type(group) is not int or group<0 for group in groups):
            raise ValueError('Every image needs a nonnegative canvas group')
        if tick_review and list(groups)!=[0,0,1]:
            raise ValueError('Tick review requires a registered RGB pair and a separate crop sheet')
        if not tick_review and any(groups):
            raise ValueError('All request images must use the same native canvas group')
        content=[];canvases={}
        for index,image in enumerate(paths):
            mime = {'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png',
                    '.webp':'image/webp'}.get(image.suffix.lower())
            if mime is None:
                raise ValueError('unsupported image format')
            with Image.open(image) as opened:
                if tick_review and opened.mode!='RGB':
                    raise ValueError('Axis review requires native RGB images')
                if len(paths)==3 and not tick_review and opened.mode!=('RGB','L','RGB')[index]:
                    raise ValueError('Symbol observation requires native RGB, L, RGB image modes')
                group=groups[index]
                if group not in canvases:canvases[group]=opened.size
                elif opened.size!=canvases[group]:raise ValueError('all request images in a group must share the original canvas')
            if image_roles is not None:
                content.append(dict(type='text',text=f'Image {index+1}: {image_roles[index]} (aligned canvas group {groups[index]}).'))
            content.append(dict(type='image_url',image_url=dict(
                url=f'data:{mime};base64,'+base64.b64encode(image.read_bytes()).decode())))
        content.append(dict(type='text',text=user_prompt))
        processor = self.release.processor if self.release else json.loads((ROOT/'processor.json').read_text())
        rp = repetition_penalty if repetition_penalty is not None else self.repetition_penalty
        payload = dict(model=model,temperature=0,seed=42,max_tokens=max_tokens,
            mm_processor_kwargs=processor['api_mm_processor_kwargs'],
            response_format={'type':'json_schema','json_schema':dict(name=response_schema_name,
                strict=True,schema=wire_schema(response_schema,request_context=kwargs.get('request_context')))},
            messages=[dict(role='system',content=expected_system),dict(role='user',content=content)])
        if rp is not None:
            payload['repetition_penalty'] = float(rp)
        return payload

    def complete_json(self, image_path, *, response_validator, additional_image_paths=(), request_timeout=None,
                      _attempt=1, **kwargs):
        started=time.monotonic()
        trace=dict(task=kwargs.get('response_schema_name'),model=kwargs.get('model'),attempt=_attempt,
            started_at=datetime.now(timezone.utc).isoformat(),finished_at=None,elapsed_seconds=None,
            encoding_seconds=None,request_seconds=None,validation_seconds=None,
            request_started_at=None,request_finished_at=None,
            timing_scope='encoding includes local image/schema preparation; request includes HTTP serialization, server work and response download; validation includes response decoding and Host checks')
        with self._trace_lock:
            self.response_traces.append(trace)
        phase='request_preparation';phase_start=started
        retryable=False
        try:
            paths=request_image_paths(image_path,additional_image_paths)
            payload=self.build_payload(paths[0],additional_image_paths=paths[1:],**kwargs)
            image_blocks=[block for block in payload['messages'][1]['content'] if block['type']=='image_url']
            # Hash actual wire bytes rather than reading mutable files again.
            image_hashes=[hashlib.sha256(base64.b64decode(block['image_url']['url'].split(',',1)[1],validate=True)).hexdigest()
                          for block in image_blocks]
            trace.update(request_sha256=digest(payload),model=payload['model'],
                image_path=str(paths[0].resolve()),image_sha256=image_hashes[0],
                image_paths=[str(path.resolve()) for path in paths],image_sha256s=image_hashes,
                image_roles=kwargs.get('image_roles'),image_canvas_groups=kwargs.get('image_canvas_groups'),
                request_order_sensitive_sha256=hashlib.sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest(),
                wire_schema_order_sensitive_sha256=hashlib.sha256(json.dumps(payload['response_format']['json_schema']['schema'],ensure_ascii=False).encode()).hexdigest(),
                system_prompt=kwargs['system_prompt'],user_prompt=kwargs['user_prompt'],
                request_payload_without_image={**payload,'messages':[payload['messages'][0],{'role':'user','content':[
                    {'type':'image_url','image_url':{'url':'<image bytes recorded by sha256>'}}
                    if block['type']=='image_url' else deepcopy(block)
                    for block in payload['messages'][1]['content']]}]},
                canonical_schema_sha256=digest(kwargs['response_schema']),
                wire_schema_sha256=digest(payload['response_format']['json_schema']['schema']),
                wire_policy='causal properties; safe JSON strings; semantic context references; remaining Text/pointer/reference/uniqueness invariants checked by canonical Host validator')
            trace['encoding_seconds']=time.monotonic()-phase_start
            phase='request';phase_start=time.monotonic()
            trace['request_started_at']=datetime.now(timezone.utc).isoformat()
            try:
                response=requests.post(self.base_url+'/chat/completions',json=payload,
                    headers={'Authorization':'Bearer '+self.api_key},
                    timeout=self.timeout if request_timeout is None else min(self.timeout, request_timeout))
            finally:
                trace['request_seconds']=time.monotonic()-phase_start
                trace['request_finished_at']=datetime.now(timezone.utc).isoformat()
            phase='validation';phase_start=time.monotonic()
            trace['http_status']=getattr(response,'status_code',None)
            if isinstance(trace['http_status'],int) and trace['http_status']>=400:
                try:trace['transport_error_response']=response.json()
                except ValueError:trace['transport_error_response']={'text':response.text[:8192]}
            response.raise_for_status()
            envelope=response.json();trace['transport_response']=envelope
            choice=envelope['choices'][0]
            trace.update(finish_reason=choice.get('finish_reason'),usage=envelope.get('usage'),
                         raw_text=choice.get('message',{}).get('content'))
            try:
                diagnostic_value=json.loads(trace['raw_text'])
                Draft202012Validator(payload['response_format']['json_schema']['schema']).validate(diagnostic_value)
                trace['decoder_conformance']='wire_schema_valid'
            except (ValueError,TypeError,ValidationError) as diagnostic_error:
                trace.update(decoder_conformance='not_wire_schema_valid',decoder_diagnostic=str(diagnostic_error))
            if choice['finish_reason']!='stop':
                raise ValueError('incomplete response: '+str(choice['finish_reason']))
            raw=choice['message']['content']
            def reject_constant(value):raise ValueError('nonfinite JSON literal: '+value)
            value=json.loads(raw,parse_constant=reject_constant,object_pairs_hook=strict_object)
            if kwargs.get('response_schema_name') != 'tick_audit':
                Draft202012Validator(payload['response_format']['json_schema']['schema']).validate(value)
                trace['decoder_conformance']='wire_schema_valid'
                Draft202012Validator(kwargs['response_schema']).validate(value)
            # Tick reviews use the same strict generation schema. The task's
            # Host validator checks observations per physical slot, including
            # missing keys. Retain the actual wire conformance above.
            if not isinstance(value,dict):
                raise ValueError('Expected a JSON object from the VLM')
            response_validator(value)
            trace.update(status='accepted',usage=envelope.get('usage'),raw_text=raw)
            return dict(value,status='ok',provenance={'source':'vlm_http_client','model':payload['model'],'attempt':_attempt})
        except (requests.RequestException,ValidationError,ValueError,KeyError,IndexError,TypeError,OSError) as exc:
            category=('request_preparation' if phase=='request_preparation' else
                      'transport' if isinstance(exc,requests.RequestException) else
                      'truncated' if trace.get('finish_reason') not in (None,'stop') else
                      'wire_schema' if isinstance(exc,ValidationError) and trace.get('decoder_conformance')!='wire_schema_valid' else
                      'canonical_or_references')
            trace.update(status='failed',error=str(exc),error_category=category)
            retryable = (
                self.retry_on_loop_or_timeout
                and _attempt == 1
                and (category == 'truncated' or isinstance(exc, requests.Timeout))
            )
            if not retryable:
                return dict(status='failed',error=str(exc))
        finally:
            if phase=='request_preparation':trace['encoding_seconds']=time.monotonic()-phase_start
            elif phase=='validation':trace['validation_seconds']=time.monotonic()-phase_start
            trace.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        retry_kwargs = dict(kwargs)
        retry_kwargs['repetition_penalty'] = max(1.12, float(kwargs.get('repetition_penalty') or self.repetition_penalty or 1.05))
        return self.complete_json(image_path, response_validator=response_validator,
            additional_image_paths=additional_image_paths, request_timeout=request_timeout,
            _attempt=_attempt + 1, **retry_kwargs)
