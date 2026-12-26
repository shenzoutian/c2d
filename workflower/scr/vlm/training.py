"""v5 assistant-boundary serialization spans, token alignment and parameter audit.

Every symbol here is consumed by the current release, by the annotation import
or by the server/parameter contracts; no training entry point lives in F2D.
"""
from __future__ import annotations

from .messages import canonical, serialize_response
from .serialization import ordered_keys


def serialize_with_spans(value):
    """Canonical JSON and exact scalar spans, keyed by JSON Pointer (not text)."""
    coordinate_task=isinstance(value,dict) and 'coordinate' in value
    parts, spans, offset = [], {}, 0
    def emit(text):
        nonlocal offset
        parts.append(text)
        offset += len(text)
    def walk(item, pointer):
        if isinstance(item, dict):
            emit('{')
            for index, key in enumerate(ordered_keys(item,coordinate_task=coordinate_task)):
                if index:
                    emit(', ')
                emit(canonical(key)+': ')
                walk(item[key], pointer+'/'+key.replace('~','~0').replace('/','~1'))
            emit('}')
        elif isinstance(item, list):
            emit('[')
            for index, child in enumerate(item):
                if index:
                    emit(', ')
                walk(child, pointer+'/'+str(index))
            emit(']')
        else:
            encoded = canonical(item)
            begin = offset
            emit(encoded)
            spans[pointer] = (begin+1, offset-1) if isinstance(item, str) else (begin, offset)
    walk(value, '')
    answer = ''.join(parts)
    if answer != serialize_response(value):
        raise AssertionError('serialization drift')
    return answer, spans


def align_tokens(offsets, span):
    """Only tokens wholly inside this scalar; no punctuation/adjacent-field spill."""
    begin, end = span
    return [i for i, (left, right) in enumerate(offsets)
            if right > left and begin <= left and right <= end]


def mask_to_visual_tokens(mask, grid_thw, *, patch_size, merge_size):
    """Exact resize-only single-image grid, then spatial-merge occupancy.

    The caller must use the actual processor grid AFTER crop/exclusion and must
    certify resize-only preprocessing. This is alignment metadata, not SMAM.
    """
    import numpy as np
    from PIL import Image
    t, h, w = map(int,grid_thw)
    if t != 1 or h % merge_size or w % merge_size or min(h,w,patch_size,merge_size)<1:
        raise ValueError('unsupported video/invalid processor grid')
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError('phrase mask must be a single-channel image')
    resized = np.asarray(Image.fromarray((array>0).astype('uint8')*255).resize(
        (w*patch_size,h*patch_size),Image.Resampling.NEAREST)) != 0
    patches = resized.reshape(h,patch_size,w,patch_size).any(axis=(1,3))
    merged = patches.reshape(h//merge_size,merge_size,w//merge_size,merge_size).any(axis=(1,3))
    return dict(patch_mask=patches,merged_token_mask=merged.reshape(-1),grid_thw=[t,h,w])


def parameter_scope(name):
    if '.visual.' in '.'+name or name.startswith('visual.'):
        return 'multimodal_merger' if 'merger' in name else 'vision_encoder'
    return 'language_model'


def audit_parameters(model, optimizer=None, *, require_gradients=False):
    """Inspect every parameter, including vision, DeepStack mergers and LM head."""
    result = {scope:dict(parameters=0, elements=0, gradient_elements=0)
              for scope in ('language_model','vision_encoder','multimodal_merger')}
    names = []
    optimized = None if optimizer is None else {id(p) for g in optimizer.param_groups for p in g['params']}
    for name, param in model.named_parameters():
        if 'lora_' in name or 'adapter' in name.lower():
            raise ValueError('Adapter parameter in full-parameter model: '+name)
        if not param.requires_grad:
            raise ValueError('frozen parameter in full-parameter model: '+name)
        if optimized is not None and id(param) not in optimized:
            raise ValueError('optimizer omits parameter: '+name)
        if require_gradients and param.grad is None:
            raise ValueError('missing gradient: '+name)
        if param.grad is not None and not param.grad.isfinite().all():
            raise ValueError('nonfinite gradient: '+name)
        scope = result[parameter_scope(name)]
        scope['parameters'] += 1
        scope['elements'] += getattr(param,'ds_numel',param.numel())
        if param.grad is not None:
            scope['gradient_elements'] += param.numel()
        names.append(name)
    if any(not r['parameters'] for r in result.values()):
        raise ValueError('not all three parameter scopes are present')
    return dict(scopes=result, trainable_parameter_names=names)
