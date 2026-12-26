"""Apply physical view exclusions without deleting the original neural evidence."""
from copy import deepcopy
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image


def apply_scope(index, mask_root, valid_mask_path, output_root):
    from ISeg.ISeg_f2d.storage import Writer,save
    from ISeg.ISeg_f2d.storage import Archive
    from ISeg.ISeg_f2d.artifacts import copy_visuals,copy_evidence
    from .contracts.masks import validate_masks
    validate_masks(index)
    with Image.open(valid_mask_path) as image:
        valid = np.asarray(image.convert('L')) > 0
    if list(valid.shape) != index['shape']:
        raise ValueError('Scope/mask coordinate frame mismatch')
    result = deepcopy(index)
    archive,writer = Archive(mask_root,index),Writer(output_root,index['sample_id'])
    affected,local_removed = {},{}
    previous=deepcopy(index.get('physical_scope',{}))
    families = {v['symbol_mask']:'legend' for v in index['entries'] if 'symbol_mask' in v}
    families[index['axis_tick']['mask']]='axis-tick'
    try:
        for key in index['storage']:
            raw = archive[key]
            local_removed[key] = int(np.count_nonzero(raw[~valid]))
            affected[key] = local_removed[key] + previous.get('removed_support_pixels',{}).get(key,0)
            effective = np.where(valid,raw,0).astype(np.uint8)
            writer.add(key,effective,families.get(key,'data'))
        result['storage'] = writer.storage
    finally:
        archive.close();writer.close()
    gutter = result.get('axis_tick', {}).get('gutter_tick_sides')
    if isinstance(gutter, dict):
        h, w = valid.shape
        scoped_gutter = {}
        for side, info in gutter.items():
            vertical = side in ('left', 'right')
            normal = int(np.clip(round(float(info['reference_normal'])), 0, (w if vertical else h) - 1))
            kept_pos, kept_src = [], []
            sources = info.get('slot_sources') or ['wp1_gutter_tick_peak'] * len(info['positions'])
            for pos, src in zip(info['positions'], sources):
                coord = int(np.clip(round(float(pos)), 0, (h if vertical else w) - 1))
                iy, ix = (coord, normal) if vertical else (normal, coord)
                if valid[iy, ix]:
                    kept_pos.append(pos)
                    kept_src.append(src)
            if len(kept_pos) >= 2:
                scoped_gutter[side] = dict(info, positions=kept_pos, slot_sources=kept_src)
        result['axis_tick']['gutter_tick_sides'] = scoped_gutter
    copy_visuals(index,mask_root,output_root)
    copy_evidence(index,mask_root,output_root)
    # The cumulative count remains conservative for publication. Preserve the
    # distinct causes: discarding model padding is not a view/inset exclusion.
    stages=deepcopy(previous.get('stages',[]))
    if previous and not stages:stages.append(previous)
    current=dict(method='view_valid_mask.v1',raw_root=str(Path(mask_root).resolve()),
        removed_support_pixels=local_removed,valid_mask=dict(path=str(Path(valid_mask_path).resolve()),
            sha256=hashlib.sha256(Path(valid_mask_path).read_bytes()).hexdigest(),shape=list(valid.shape),
            valid_pixels=int(np.count_nonzero(valid)),excluded_pixels=int(np.count_nonzero(~valid))))
    result['physical_scope'] = dict(method='view_valid_mask.v1',raw_root=current['raw_root'],
                                  removed_support_pixels=affected,stages=stages+[current])
    result['mask_root'] = str(Path(output_root).resolve())
    save(Path(output_root)/'annotations'/f"{index['sample_id']}.json",result)
    return result
