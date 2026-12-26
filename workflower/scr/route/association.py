"""Recompute parent-derived identities using native Masks and frozen text receipts.

RGB files and rendered PNGs are never opened at this measurement boundary.
"""
from copy import deepcopy
from hashlib import sha256
import json
import numpy as np
from .contracts.masks import NO_LEGEND_SYMBOL, validate_masks
from .contracts.semantic import validate
from .contracts.bindings import Association,InstanceBinding,validate_legend_binding,derive_instance_binding,IDENTITY_FIELDS
from .legend_binding import FORMAT,target_inventory,pixel_sha256,mask_origin,symbol_preflight
from ISeg.ISeg_f2d.storage import Archive


def _keys(value,required,optional=(),*,name):
    if not isinstance(value,dict) or not set(required)<=set(value) or set(value)-set(required)-set(optional):
        raise ValueError(f'{name} has missing or unsupported fields')


def _hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _raster(evidence,role,key,array,shape):
    _keys(evidence,('role','mask_key','pixel_sha256','file_sha256','shape','mode','support_pixels','path'),name='Native Mask evidence')
    if (evidence['role']!=role or evidence['mask_key']!=key or evidence['shape']!=shape or evidence['mode']!='L'
            or evidence['pixel_sha256']!=pixel_sha256(array) or not _hash(evidence['file_sha256'])
            or evidence['support_pixels']!=int(np.count_nonzero(array))):
        raise ValueError('Bound raster pixels changed')


def _same_image(actual,expected):
    return isinstance(actual,dict) and all(actual.get(k)==expected.get(k)
        for k in ('role','file_sha256','pixel_sha256','shape','mode'))


def _bbox(array):
    y,x=np.nonzero(array)
    return [int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1] if x.size else None


def _focus_receipts(item,original,symbol):
    """Verify Mask-derived crop metadata and all observation hash links, not RGB."""
    evidence=item['symbol_evidence'];receipt=item['symbol_observation']
    if not isinstance(receipt,dict):raise ValueError('Invalid symbol observation receipt')
    _keys(receipt,(),('source_file_sha256s','context_file_sha256s','highlight_file_sha256s',
        'request_sha256','cache_hit','observation','error'),name='Symbol observation receipt')
    source_hashes=[original['file_sha256'],evidence['file_sha256']]
    if not np.any(symbol):
        if receipt.get('error')!='empty_symbol_mask' or 'observation' in receipt:
            raise ValueError('Empty symbol requires its explicit unread observation failure')
        if any(item.get(key) is not None for key in ('symbol_focus','symbol_highlight')):
            raise ValueError('Empty symbol cannot carry focus or highlight evidence')
        if 'source_file_sha256s' in receipt and receipt['source_file_sha256s']!=source_hashes:
            raise ValueError('Symbol observation source identity changed')
        return
    focus=item.get('symbol_focus');highlight=item.get('symbol_highlight')
    if not isinstance(focus,dict) or not isinstance(highlight,dict):
        raise ValueError('Nonempty legend requires complete native focus and highlight receipts')
    support=_bbox(symbol);left,top,right,bottom=support;h,w=symbol.shape
    px=max(220,8*(right-left));py=max(16,2*(bottom-top))
    x0,y0,x1,y1=max(0,left-px),max(0,top-py),min(w,right+px),min(h,bottom+py)
    expected=dict(format='f2d-symbol-focus.v1',method='nonzero_symbol_shared_native_crop',
        source_shape=[h,w],symbol_support_bbox=support,support_pixels=int(np.count_nonzero(symbol)),
        padding_px=dict(x=px,y=py),crop_bbox=[x0,y0,x1,y1],
        source_to_focus=[[1,0,-x0],[0,1,-y0],[0,0,1]],focus_to_source=[[1,0,x0],[0,1,y0],[0,0,1]])
    _keys(focus,(*expected,'source_images','images'),name='Symbol focus')
    if any(focus.get(k)!=v for k,v in expected.items()):raise ValueError('Symbol-focus native crop changed')
    sources=focus['source_images']
    if not isinstance(sources,list) or len(sources)!=2 or not all(_same_image(a,b) for a,b in zip(sources,(original,evidence))):
        raise ValueError('Symbol-focus source identity changed')
    images=focus['images'];shape=[y1-y0,x1-x0]
    if (not isinstance(images,list) or len(images)!=2 or
        any(not isinstance(i,dict) or i.get('role')!=role or i.get('shape')!=shape or i.get('mode')!=mode
            or not _hash(i.get('file_sha256')) or not _hash(i.get('pixel_sha256'))
            for i,role,mode in zip(images,('symbol_context_rgb','symbol_context_mask'),('RGB','L')))
        or images[1]['pixel_sha256']!=pixel_sha256(symbol[y0:y1,x0:x1])):
        raise ValueError('Symbol-focus context identity changed')
    if (highlight.get('format')!='f2d-symbol-highlight.v1' or highlight.get('method')!='native_external_mask_rings'
        or highlight.get('source_images')!=images or highlight.get('canvas_shape')!=shape
        or highlight.get('original_source_shape')!=[h,w] or highlight.get('crop_bbox')!=expected['crop_bbox']
        or highlight.get('source_to_highlight')!=expected['source_to_focus']
        or highlight.get('highlight_to_source')!=expected['focus_to_source']
        or highlight.get('support_pixels')!=expected['support_pixels']
        or highlight.get('support_bbox')!=_bbox(symbol[y0:y1,x0:x1])
        or highlight.get('original_support_preserved') is not True):
        raise ValueError('Symbol highlight context source changed')
    derived=highlight.get('images')
    if (not isinstance(derived,list) or len(derived)!=1 or not isinstance(derived[0],dict)
        or derived[0].get('role')!='symbol_context_highlight' or derived[0].get('shape')!=shape
        or derived[0].get('mode')!='RGB' or not _hash(derived[0].get('file_sha256'))
        or not _hash(derived[0].get('pixel_sha256'))):
        raise ValueError('Symbol highlight image identity changed')
    if receipt.get('source_file_sha256s')!=source_hashes:raise ValueError('Symbol observation source identity changed')
    if receipt.get('context_file_sha256s')!=[i['file_sha256'] for i in images]:raise ValueError('Symbol observation context identity changed')
    if receipt.get('highlight_file_sha256s')!=[i['file_sha256'] for i in derived]:raise ValueError('Symbol observation highlight identity changed')
    reason=symbol_preflight(symbol)
    if reason and ('observation' in receipt or receipt.get('error')!='ValueError: '+reason):
        raise ValueError('Ambiguous symbol topology cannot receive a readable observation')


def _observation_summary(item):
    """Transport evidence leaves only hashes, frozen text and request provenance."""
    receipt=item['symbol_observation']
    return deepcopy({key:receipt[key] for key in ('source_file_sha256s','context_file_sha256s',
        'highlight_file_sha256s','request_sha256','cache_hit','observation','error') if key in receipt})


def associate(index,mask_root,semantic,bindings,*,geometry=None):
    validate_masks(index);validate('semantic_record',semantic)
    if not isinstance(bindings,dict) or bindings.get('format')!=FORMAT:
        raise ValueError('Current legend binding receipt required; legacy binding formats rejected')
    _keys(bindings,('format','origin','semantic_sha256','original_rgb','legend_items','items'),name='Legend binding record')
    origin=mask_origin(index)
    if bindings['origin']!=origin:raise ValueError('Mask inference origin changed')
    original=bindings['original_rgb']
    if (not isinstance(original,dict) or original.get('role')!='original_rgb' or original.get('mode')!='RGB'
        or original.get('shape')!=index['shape'] or not _hash(original.get('file_sha256'))
        or not _hash(original.get('pixel_sha256'))):raise ValueError('Invalid original RGB provenance summary')
    if origin['mode']=='ISeg_inference' and original.get('input_file_sha256')!=origin['image_sha256']:
        raise ValueError('Binding original RGB differs from Mask inference input')
    semantic_sha=sha256(json.dumps(semantic,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    if bindings['semantic_sha256']!=semantic_sha:raise ValueError('Bound semantic record changed')
    entries={entry['entry_id']:entry for entry in index['entries']}
    legend_items=bindings['legend_items']
    if (not isinstance(legend_items,list) or any(not isinstance(i,dict) for i in legend_items)
        or len(legend_items)!=len(entries) or {i.get('predicted_entry_id') for i in legend_items}!=set(entries)):
        raise ValueError('Legend binding inventory must cover every predicted entry exactly once')
    # Rebuild physical identity solely from native graph + frozen observations.
    # This catches forged child/component provenance even with a rewritten hash.
    from .semantic_graph import build_semantic_record
    if geometry is None:
        from scr.cv_measure import extract_geometry
        geometry=extract_geometry(index,mask_root)
    expected=build_semantic_record(index,legend_items,semantic['chart_type'],
        {k:v for k,v in semantic['coordinate'].items() if k!='bindings'},
        images_id=semantic['images_id'],image_son_id=semantic['image_son_id'],geometry=geometry)
    if expected!=semantic:raise ValueError('Semantic graph differs from authoritative ISeg graph derivation')
    targets={t['target_id']:t for t in target_inventory(index)};items=bindings['items']
    if (not isinstance(items,list) or any(not isinstance(i,dict) for i in items)
        or len(items)!=len(targets) or {i.get('target_id') for i in items}!=set(targets)):
        raise ValueError('Binding inventory must cover every predicted child/empty parent exactly once')
    parent_entries={parent['parent_id']:parent['entry_id'] for parent in index['parents']}
    archive=Archive(mask_root,index);result=[];legends={}
    native_coordinates={b['component_id']:b['binding'] for b in semantic['coordinate']['bindings']}
    try:
        for item in legend_items:
            predicted = item['predicted_entry_id']
            entry = entries[predicted]
            if entry.get('symbol_status') == 'unavailable':
                _keys(item, ('predicted_entry_id','symbol_observation','binding','error'), name='Unavailable legend symbol')
                if item['symbol_observation'] != {'error':NO_LEGEND_SYMBOL} or item['error'] != NO_LEGEND_SYMBOL:
                    raise ValueError('Unavailable ISeg legend symbol cannot carry observed text')
            else:
                _keys(item,('predicted_entry_id','symbol_evidence','symbol_observation','binding'),
                    ('symbol_focus','symbol_highlight','error'),name='Legend binding item')
                key=entry['symbol_mask'];symbol=archive[key]
                _raster(item['symbol_evidence'],'symbol',key,symbol,index['shape'])
                _focus_receipts(item,original,symbol)
            legend=validate_legend_binding(item['binding'],item['symbol_observation'],semantic)
            if legend.predicted_entry_id!=predicted:raise ValueError('Predicted legend entry identity changed')
            legends[predicted]=(item,legend.model_dump())
        for item in items:
            target=targets[item['target_id']]
            _keys(item,(*target,'mask_evidence','binding'),name='Instance binding item')
            if any(item.get(k)!=v for k,v in target.items()):raise ValueError('Predicted target identity changed')
            if not isinstance(item['mask_evidence'],list) or any(not isinstance(e,dict) for e in item['mask_evidence']):
                raise ValueError('Mask evidence inventory mismatch')
            observed={e.get('role'):e for e in item['mask_evidence']}
            if len(observed)!=len(item['mask_evidence']) or set(observed)!=set(target['mask_roles']):raise ValueError('Mask evidence inventory mismatch')
            for role,key in target['mask_roles'].items():_raster(observed[role],role,key,archive[key],index['shape'])
            # Use the native index parent link, never a mutable claimed series/type shortcut.
            legend_item,legend=legends[parent_entries[target['group_id']]]
            if 'symbol' in observed and any(observed['symbol'][k]!=legend_item['symbol_evidence'][k]
                    for k in ('mask_key','pixel_sha256','file_sha256','shape','mode','support_pixels')):
                raise ValueError('Instance symbol differs from its native parent legend evidence')
            preflight=('predicted_parent_has_no_children' if target['child_id'] is None else
                'empty_geometry_mask' if observed['geometry']['support_pixels']==0 else None)
            expected=derive_instance_binding(target,legend,semantic,preflight_reason=preflight)
            binding=InstanceBinding.model_validate(item['binding'])
            if binding.model_dump()!=expected:raise ValueError('Instance binding differs from ISeg parent graph derivation')
            identities={key:getattr(binding,key) for key in IDENTITY_FIELDS}
            status=binding.status
            basis='legend_and_coordinate'
            coord=native_coordinates.get(target['child_id'],{})
            if status!='resolved' and not preflight and coord.get('status')=='resolved':
                # The text observation may be unreadable while the already
                # authenticated ISeg parent/child graph and frame are unique.
                eid=parent_entries[target['group_id']]
                identities=dict(entry_id=eid,series_id=eid,component_id=target['child_id'],
                                subseries_id=target['child_id'],coordinate_id=coord['coordinate_id'])
                status='resolved'
                basis='native_parent_and_coordinate'
            result.append(Association.model_validate(dict(
                **{k:target[k] for k in ('target_id','group_id','child_id','kind')},
                **identities,status=status,
                evidence=dict(method='iseg_parent_child_semantic_derivation.v1',measurement_identity_basis=basis,predicted_entry_id=parent_entries[target['group_id']],
                    mask_evidence=deepcopy(item['mask_evidence']),observed_text=binding.observed_text,
                    legend_binding=deepcopy(legend),symbol_observation=_observation_summary(legend_item),
                    candidates=[c.model_dump() for c in binding.candidates],reason=binding.reason))).model_dump())
    finally:archive.close()
    return result
