"""Read each legend symbol once and inherit ISeg's structural association.

Only symbol-derived local RGB/Mask evidence reaches the VLM. Child geometry,
visible support and axis Masks remain measurement evidence, never a request to
reconsider the predicted entry → typed parent → child relation.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256 as digest
from copy import deepcopy
import json
import numpy as np
from PIL import Image
from .io import sha256, save_json
from .contracts.masks import NO_LEGEND_SYMBOL, validate_masks
from .contracts.semantic import validate
from .contracts.bindings import resolve_legend_binding, derive_instance_binding
from ISeg.ISeg_f2d.storage import Archive
from scr.vlm.focus import create_symbol_focus
from scr.vlm.highlight import create_symbol_highlight

FORMAT = 'f2d-legend-bindings.v2'


def pixel_sha256(array):
    return digest(np.ascontiguousarray(array).tobytes()).hexdigest()


def mask_origin(index):
    provenance = index.get('provenance', {})
    identity = dict(sample_id=index.get('sample_id'), shape=index['shape'])
    if provenance.get('mock') is True:
        return dict(mode='test_fixture_not_model_evidence', **identity)
    keys = ('image_sha256', 'checkpoint_sha256', 'model_config_sha256')
    if any(not isinstance(provenance.get(k), str) or len(provenance[k]) != 64
           or any(c not in '0123456789abcdef' for c in provenance[k]) for k in keys):
        raise ValueError('Verified production Mask provenance required')
    return dict(mode='ISeg_inference', **identity, **{k: provenance[k] for k in keys})


def target_inventory(index):
    entries = {e['entry_id']: e for e in index['entries']}
    for parent in index['parents']:
        for child in parent['children'] or [None]:
            entry = entries[parent['entry_id']]
            roles = dict(axis_tick=index['axis_tick']['mask'])
            if 'symbol_mask' in entry:
                roles['symbol'] = entry['symbol_mask']
            if child:
                roles.update(geometry=child['geometry_mask'], visible=child['visible_mask'])
                if parent['kind'] == 'bar':
                    roles.update(end_a=child['end_a_mask'], end_b=child['end_b_mask'])
            yield dict(target_id=child['child_id'] if child else parent['parent_id'], group_id=parent['parent_id'],
                       child_id=child['child_id'] if child else None, kind=parent['kind'],
                       predicted_entry_id=parent['entry_id'], mask_roles=roles)


def _write_mask(array, role, key, path, shape):
    Image.fromarray(array, mode='L').save(path)
    return dict(role=role, mask_key=key, pixel_sha256=pixel_sha256(array), file_sha256=sha256(path),
                shape=shape, mode='L', support_pixels=int(np.count_nonzero(array)), path=str(path.resolve()))


def symbol_preflight(symbol):
    """Conservatively reject two substantial, separated symbol rows.

    This is a Mask topology gate, not an OCR/legend-region detector. Horizontal
    dashes and line+marker symbols in one row remain valid. No pixels are edited.
    Two rows may be a legitimate unusual glyph, so the result is ambiguity,
    never a repaired single-symbol Mask or a claimed segmentation error.
    """
    support=np.asarray(symbol)>0
    y,x=np.nonzero(support)
    if not len(x):return 'empty_symbol_mask'
    counts=support.sum(axis=1);rows=np.flatnonzero(counts)
    separation=max(4,int(np.ceil((x.max()-x.min()+1)*.25)))
    groups=np.split(rows,np.flatnonzero(np.diff(rows)>separation)+1)
    substantial=[g for g in groups if int(counts[g].sum())>=max(4,len(x)*.2)]
    if len(substantial)>1:return 'symbol_multiple_separated_rows'
    return None


def observe_legend_entries(index, mask_root, image_path, output, vlm, *, max_vlm_workers: int = 1):
    validate_masks(index)
    origin = mask_origin(index)
    expected = index.get('provenance', {}).get('image_sha256')
    if expected is not None and sha256(image_path) != expected:
        raise ValueError('Legend source RGB differs from the ISeg input')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(image_path) as source:
        rgb = np.array(source.convert('RGB'))
    if list(rgb.shape[:2]) != index['shape']:
        raise ValueError('Legend source/mask canvas mismatch')
    rgb_path = output/'original-rgb.png'
    Image.fromarray(rgb).save(rgb_path)
    original = dict(role='original_rgb', mask_key=None, pixel_sha256=pixel_sha256(rgb), shape=index['shape'],
                    mode='RGB', file_sha256=sha256(rgb_path), path=str(rgb_path.resolve()),
                    input_file_sha256=sha256(image_path))
    record = dict(format=FORMAT, origin=origin, original_rgb=original, legend_items=[], items=[])
    archive = Archive(mask_root, index)
    prepared = []
    try:
        # Phase 1: Prepare all local symbol masks/crops deterministically.
        for ordinal, entry in enumerate(index['entries']):
            folder = output/f'entry-{ordinal:04d}'
            folder.mkdir()
            if entry.get('symbol_status') == 'unavailable':
                item = dict(predicted_entry_id=entry['entry_id'],
                            symbol_observation=dict(error=NO_LEGEND_SYMBOL), error=NO_LEGEND_SYMBOL)
                prepared.append((folder, item, None))
                continue
            symbol = archive[entry['symbol_mask']]
            evidence = _write_mask(symbol, 'symbol', entry['symbol_mask'], folder/'symbol.png', index['shape'])
            item = dict(predicted_entry_id=entry['entry_id'], symbol_evidence=evidence)
            if not evidence['support_pixels']:
                prepared.append((folder, item, ('done', dict(error='empty_symbol_mask'))))
            else:
                focus = create_symbol_focus(rgb_path, evidence['path'], folder/'symbol-context')
                highlight = create_symbol_highlight(focus, folder/'symbol-highlight')
                item.update(symbol_focus=focus, symbol_highlight=highlight)
                save_json(folder/'request.json', dict(predicted_entry_id=entry['entry_id'],
                    purpose='legend_symbol_text_only', symbol_focus=focus, symbol_highlight=highlight))
                reason = symbol_preflight(symbol)
                if reason:
                    receipt = dict(error=f'ValueError: {reason}',
                        source_file_sha256s=[i['file_sha256'] for i in focus['source_images']],
                        context_file_sha256s=[i['file_sha256'] for i in focus['images']],
                        highlight_file_sha256s=[i['file_sha256'] for i in highlight['images']],
                        request_sha256=None, cache_hit=False)
                    prepared.append((folder, item, ('done', receipt)))
                else:
                    prepared.append((folder, item, ('vlm', focus, highlight)))
    finally:
        archive.close()

    # Phase 2: Dispatch VLM symbol observations (concurrent when max_vlm_workers > 1), preserving ordinal order.
    vlm_jobs = [(idx, spec[1], spec[2]) for idx, (_f, _it, spec) in enumerate(prepared) if spec and spec[0] == 'vlm']

    def _call_vlm(job):
        idx, focus, highlight = job
        try:
            receipt = vlm.observe_legend_symbol(focus=focus, highlight=highlight)
        except Exception as exc:
            receipt = dict(error=f'{type(exc).__name__}: {exc}',
                source_file_sha256s=[i['file_sha256'] for i in focus['source_images']],
                context_file_sha256s=[i['file_sha256'] for i in focus['images']],
                highlight_file_sha256s=[i['file_sha256'] for i in highlight['images']],
                request_sha256=None, cache_hit=False)
        return idx, receipt

    vlm_results = {}
    workers = max(1, min(int(max_vlm_workers), len(vlm_jobs))) if vlm_jobs else 1
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, receipt in pool.map(_call_vlm, vlm_jobs):
                vlm_results[idx] = receipt
    else:
        for job in vlm_jobs:
            idx, receipt = _call_vlm(job)
            vlm_results[idx] = receipt

    for idx, (folder, item, spec) in enumerate(prepared):
        if spec is not None:
            receipt = spec[1] if spec[0] == 'done' else vlm_results[idx]
            item['symbol_observation'] = deepcopy(receipt)
            if 'error' in receipt:
                item['error'] = receipt['error']
        record['legend_items'].append(item)
        save_json(folder/'binding.json', item)

    save_json(output/'observations.json', record)
    return record


def bind_legend_entries(index, mask_root, observations, semantic, output):
    """Freeze the Host graph after the single per-entry observation pass."""
    validate_masks(index)
    validate('semantic_record',semantic)
    output=Path(output)
    record=deepcopy(observations)
    record['semantic_sha256']=digest(json.dumps(semantic,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    if record['origin']!=mask_origin(index):raise ValueError('Mask inference origin changed')
    by_entry={}
    for ordinal,item in enumerate(record['legend_items']):
        eid=item['predicted_entry_id']
        item['binding']=resolve_legend_binding(eid,item['symbol_observation'],semantic)
        by_entry[eid]=item
        save_json(output/f'entry-{ordinal:04d}'/'binding.json',item)
    archive=Archive(mask_root,index)
    try:
        for ordinal, target in enumerate(target_inventory(index)):
            folder = output/f'target-{ordinal:04d}'
            folder.mkdir()
            legend_item = by_entry[target['predicted_entry_id']]
            evidence = []
            by_key = {}
            for role, key in target['mask_roles'].items():
                if role == 'symbol':
                    raster = deepcopy(legend_item['symbol_evidence'])
                elif key in by_key:
                    raster = dict(by_key[key], role=role)
                else:
                    raster = _write_mask(archive[key], role, key, folder/(role+'.png'), index['shape'])
                by_key[key] = raster
                evidence.append(raster)
            observed = {e['role']: e for e in evidence}
            preflight = ('predicted_parent_has_no_children' if target['child_id'] is None else
                         'empty_geometry_mask' if observed['geometry']['support_pixels'] == 0 else None)
            binding = derive_instance_binding(target, legend_item['binding'], semantic, preflight_reason=preflight)
            item = dict(target, mask_evidence=evidence, binding=binding)
            record['items'].append(item)
            save_json(folder/'binding.json', item)
    finally:
        archive.close()
    save_json(output/'bindings.json', record)
    return record
