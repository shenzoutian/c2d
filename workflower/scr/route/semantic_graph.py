"""The sole physical identity authority: ISeg entry → parent → child.

Legend text is read once beside each predicted symbol. VLM coordinate output
contains no components or instance identities. These are derived here, never
matched by family or manufactured by a second semantic inventory.
"""
from copy import deepcopy
import re
from .contracts.semantic import VERSION, validate
from .contracts.bindings import SymbolObservation

_STOPWORDS = frozenset({'the', 'and', 'for', 'with', 'per', 'vs', 'versus', 'of', 'in', 'on', 'at', 'to', 'by'})


def _lex_tokens(raw):
    if not isinstance(raw, str) or not raw.strip():
        return set()
    return {
        tok for tok in re.findall(r'[a-zA-Z\u0370-\u03ff\u4e00-\u9fff]+', raw.casefold())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def _unit_tokens(raw):
    if not isinstance(raw, str) or not raw.strip():
        return set()
    cleaned = raw.strip().strip('()[]{}').strip()
    if not cleaned:
        return set()
    out = {cleaned.casefold()}
    for m in re.findall(r'[\(\[\{]([^)\]\}]{1,24})[\)\]\}]', raw):
        u = m.strip().casefold()
        if u:
            out.add(u)
    return out


def _score_entry_against_system(text, sys_obj, axes_by_id, varying_dims):
    if not isinstance(text, str) or not text.strip():
        return 0
    entry_words = _lex_tokens(text)
    entry_units = _unit_tokens(text)
    text_cf = text.casefold()
    score = 0
    for dim, key in (('x', 'x_axis_id'), ('y', 'y_axis_id')):
        if dim not in varying_dims:
            continue
        ax = axes_by_id.get(sys_obj.get(key)) or {}
        title = ax.get('title')
        unit_raw = ax.get('unit_raw')
        ax_words = _lex_tokens(title)
        shared_words = entry_words & ax_words
        score += 2 * len(shared_words)
        if isinstance(title, str) and len(title.strip()) >= 3 and title.strip().casefold() in text_cf:
            score += 3
        for u in _unit_tokens(unit_raw) | (_unit_tokens(title) - ({title.strip().casefold()} if isinstance(title, str) else set())):
            if u and (u in entry_units or re.search(r'(?:^|[\s\(\[\{/])' + re.escape(u) + r'(?:$|[\s\)\]\},;])', text_cf)):
                score += 3
    return score


def _resolve_system_assignments(entry_texts, sys_objs, axes_by_id):
    """Assign each entry_id to a coordinate_id; return (by_entry, has_unassigned_fallback)."""
    if not sys_objs:
        return {}, False
    if len(sys_objs) == 1:
        cid = sys_objs[0]['coordinate_id']
        return {eid: cid for eid in entry_texts}, False

    def _sys_rank(s):
        x_side = (axes_by_id.get(s.get('x_axis_id')) or {}).get('side')
        y_side = (axes_by_id.get(s.get('y_axis_id')) or {}).get('side')
        return (0 if y_side == 'left' else 1, 0 if x_side == 'bottom' else 1)

    ordered_sys = sorted(sys_objs, key=_sys_rank)
    primary_id = ordered_sys[0]['coordinate_id']
    varying_dims = set()
    if len({s.get('x_axis_id') for s in ordered_sys}) > 1:
        varying_dims.add('x')
    if len({s.get('y_axis_id') for s in ordered_sys}) > 1:
        varying_dims.add('y')

    matched = {}
    for eid, text in entry_texts.items():
        scores = [(s['coordinate_id'], _score_entry_against_system(text, s, axes_by_id, varying_dims)) for s in ordered_sys]
        best_cid, best_score = max(scores, key=lambda item: item[1])
        if best_score > 0 and sum(1 for _, sc in scores if sc == best_score) == 1:
            matched[eid] = best_cid

    # Two-series / two-system complement rule: when one series uniquely matches one axis
    # and the second series has zero positive affinity for that already-claimed axis, assign
    # the remaining series to the complementary axis.
    if len(ordered_sys) == 2 and len(entry_texts) == 2 and len(matched) == 1:
        claimed_eid, claimed_cid = next(iter(matched.items()))
        other_eid = next(eid for eid in entry_texts if eid != claimed_eid)
        other_sys = next(s for s in ordered_sys if s['coordinate_id'] != claimed_cid)
        claimed_sys = next(s for s in ordered_sys if s['coordinate_id'] == claimed_cid)
        if (entry_texts[other_eid]
                and _score_entry_against_system(entry_texts[other_eid], claimed_sys, axes_by_id, varying_dims) == 0):
            matched[other_eid] = other_sys['coordinate_id']

    assigned = {}
    fallback_used = False
    for eid in entry_texts:
        if eid in matched:
            assigned[eid] = matched[eid]
        else:
            assigned[eid] = primary_id
            fallback_used = True
    unclaimed_sys = set(s['coordinate_id'] for s in ordered_sys) - set(assigned.values())
    return assigned, (fallback_used or bool(unclaimed_sys))


def build_semantic_record(index, legend_items, chart_type, coordinate, *, images_id, image_son_id, geometry):
    if index.get('sample_id') is not None and image_son_id != index['sample_id']:
        raise ValueError('Mask and semantic view identity mismatch')
    if any(not isinstance(item,dict) or not {'predicted_entry_id','symbol_observation'}<=set(item) for item in legend_items):
        raise ValueError('Legend observations require entry identity and a receipt')
    observed = {item['predicted_entry_id']:item['symbol_observation'] for item in legend_items}
    if len(observed)!=len(legend_items) or set(observed)!={e['entry_id'] for e in index['entries']}:
        raise ValueError('Legend observations must cover the exact ISeg entry inventory')
    children = {c['child_id']:c for parent in geometry['instances'] for c in parent['children']}
    entries, series, bindings, issues = [], [], [], []
    coord_copy = deepcopy(coordinate)
    axes_by_id = {a['axis_id']: a for a in coord_copy.get('axes', [])}
    sys_objs = coord_copy.get('systems', [])
    systems = [s['coordinate_id'] for s in sys_objs]

    parsed_entries = []
    entry_texts = {}
    for entry in index['entries']:
        eid = entry['entry_id']
        receipt = observed[eid]
        if not isinstance(receipt, dict) or ('observation' in receipt) == ('error' in receipt):
            raise ValueError('Symbol receipt requires an observation or only an explicit error')
        observation = SymbolObservation.model_validate(receipt['observation']) if 'observation' in receipt else None
        readable = observation is not None and observation.status == 'readable'
        text = observation.observed_text if readable else None
        parsed_entries.append((eid, receipt, observation, readable, text))
        entry_texts[eid] = text

    assigned_systems, dual_axis_fallback = _resolve_system_assignments(entry_texts, sys_objs, axes_by_id)
    if len(systems) > 1 and dual_axis_fallback:
        coord_issues = coord_copy.setdefault('issues', [])
        if not any(it.get('note') == 'dual_axis_secondary_unassigned' for it in coord_issues):
            coord_issues.append(dict(
                path='/systems',
                reason='ambiguous',
                candidates=systems,
                note='dual_axis_secondary_unassigned',
            ))

    for ordinal, (eid, receipt, observation, readable, text) in enumerate(parsed_entries):
        entries.append(dict(entry_id=eid,text=text,label_role='series',
            binding=dict(status='resolved',series_ids=[eid]) if readable else dict(status='unknown')))
        if not readable:
            candidates=observation.candidate_texts if observation is not None else []
            issues.append(dict(path=f'/entries/{ordinal}/text',reason='ambiguous' if candidates else 'unreadable',
                candidates=candidates,note=(observation.reason if observation else receipt.get('error')) or 'legend_text_unresolved'))
        color=observation.color.model_dump() if readable else dict(description=None,rgb_hint=None)
        components=[]
        target_sys_id = assigned_systems.get(eid)
        for parent in index['parents']:
            if parent['entry_id']!=eid:continue
            for child in parent['children']:
                cid=child['child_id'];kind=parent['kind']
                component=dict(component_id=cid,subseries_id=cid,type=kind,color=deepcopy(color),style_note=None,
                    provenance=dict(source='iseg',predicted_entry_id=eid,group_id=parent['parent_id'],child_id=cid))
                if kind=='curve':component['line_style']='unknown'
                elif kind=='scatter':component['marker']=dict(shape='unknown',filled=None)
                else:
                    orientation=children[cid].get('orientation_evidence',{}).get('orientation','unknown')
                    component.update(orientation=orientation,arrangement='unknown')
                components.append(component)
                binding=(dict(status='resolved',coordinate_id=target_sys_id) if target_sys_id is not None
                    else dict(status='unknown'))
                bindings.append(dict(component_id=cid,binding=binding))
        series.append(dict(series_id=eid,predicted_entry_id=eid,components=components))
    record=dict(schema_version=VERSION,images_id=images_id,image_son_id=image_son_id,chart_type=deepcopy(chart_type),
        legend=dict(entries=entries,series=series,complete=not issues,issues=issues),
        coordinate={**coord_copy, 'bindings':bindings})
    validate('semantic_record',record)
    return record
