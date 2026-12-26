"""Structural contract for the ISeg Mask archive consumed by F2D.

One authority for the index every Host stage consumes: format id, canvas,
entries, parent/child Mask roles and the axis-tick record. Structure only --
the archive itself is what proves the pixels.

The measurement-side Mask key names are the index-side names of the same Mask,
so both tuples correspond positionally; a stage reads the names here instead of
restating the list.
"""
from ISeg.ISeg_f2d.contract import AXIS_SEMANTICS, FORMAT, NO_LEGEND_SYMBOL

KINDS = ('curve', 'scatter', 'bar')
INDEX_CHILD_KEYS = ('geometry_mask', 'visible_mask', 'end_a_mask', 'end_b_mask')
MEASUREMENT_CHILD_KEYS = ('mask_key', 'visible_mask_key', 'end_a_mask_key', 'end_b_mask_key')


def index_mask_keys(child):
    """Every Mask key an ISeg index child declares, in canonical order."""
    return list(dict.fromkeys(child[key] for key in INDEX_CHILD_KEYS if key in child))


def measurement_mask_keys(child):
    """Every Mask key a measurement geometry child declares, in canonical order."""
    return list(dict.fromkeys(child[key] for key in MEASUREMENT_CHILD_KEYS if key in child))


def _key(value, where):
    if not isinstance(value, str) or not value:
        raise ValueError('Invalid Mask key: ' + where)
    return value


def _canvas(shape, where):
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in shape)):
        raise ValueError('Invalid Mask canvas: ' + where)
    return list(shape)


def validate_masks(index):
    """Reject an index that is not the exact schema every Host stage reads."""
    if not isinstance(index, dict):
        raise ValueError('Mask index must be an object')
    if index.get('format') != FORMAT:
        raise ValueError('Current ISeg Mask index required')
    _canvas(index.get('shape'), 'shape')
    axis = index.get('axis_tick')
    if not isinstance(axis, dict) or axis.get('semantics') != AXIS_SEMANTICS:
        raise ValueError('Invalid axis status, semantics or canvas')
    if axis.get('status') not in ('computed', 'not_computed'):
        raise ValueError('Invalid axis status, semantics or canvas')
    if list(axis.get('shape') or []) != list(index['shape']):
        raise ValueError('Invalid axis status, semantics or canvas')
    if axis['status'] == 'computed':
        _key(axis.get('mask'), 'axis_tick.mask')
    elif 'mask' in axis:
        raise ValueError('An uncomputed axis cannot carry a predicted Mask')
    if index.get('children_status') not in ('computed', 'not_computed'):
        raise ValueError('Missing child computation status')
    entries = index.get('entries')
    if not isinstance(entries, list):
        raise ValueError('Mask index entries must be a list')
    entry_ids = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Invalid Mask index entry')
        entry_id = _key(entry.get('entry_id'), 'entries[].entry_id')
        if entry_id in entry_ids:
            raise ValueError('Duplicate Mask entry_id: ' + entry_id)
        entry_ids.add(entry_id)
        if entry.get('symbol_status') == 'unavailable':
            if (entry.get('symbol_source') != NO_LEGEND_SYMBOL or 'symbol_mask' in entry
                    or 'visual' in entry):
                raise ValueError('Unavailable ISeg legend symbol has invalid provenance or raster')
        else:
            _key(entry.get('symbol_mask'), 'entries[].symbol_mask')
    parents = index.get('parents')
    if not isinstance(parents, list):
        raise ValueError('Mask index parents must be a list')
    parent_ids, child_ids = set(), set()
    for parent in parents:
        if not isinstance(parent, dict):
            raise ValueError('Invalid Mask index parent')
        parent_id = _key(parent.get('parent_id'), 'parents[].parent_id')
        if parent_id in parent_ids:
            raise ValueError('Duplicate Mask parent_id: ' + parent_id)
        parent_ids.add(parent_id)
        if parent.get('kind') not in KINDS:
            raise ValueError('Unsupported predicted instance kind: ' + str(parent.get('kind')))
        if parent.get('entry_id') not in entry_ids:
            raise ValueError('Parent references an unknown legend entry: ' + parent_id)
        children = parent.get('children')
        if not isinstance(children, list):
            raise ValueError('Mask index parent children must be a list')
        for child in children:
            if not isinstance(child, dict):
                raise ValueError('Invalid Mask index child')
            child_id = _key(child.get('child_id'), 'children[].child_id')
            if child_id in child_ids:
                raise ValueError('Duplicate Mask child_id: ' + child_id)
            child_ids.add(child_id)
            roles = INDEX_CHILD_KEYS if parent['kind'] == 'bar' else INDEX_CHILD_KEYS[:2]
            for role in roles:
                _key(child.get(role), child_id + '.' + role)
    return index
