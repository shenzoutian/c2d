"""Current ISeg Mask -> geometry -> calibrated candidate API."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math
import numpy as np

from scr.route.contracts.masks import measurement_mask_keys

from ISeg.ISeg_f2d.storage import Archive as MaskArchive
from .geometry.coverage import centroid, support_bbox
from .geometry.curve import extract_curve_trace
from .geometry.curve_tabular import build_curve_tabular_rows
from .geometry.types import MaskGeometryResult, BarRectangle
from .axis.whole import physical_axes, bind_axes
from .calibration.bar_categories import grouped_bar_categories, is_bar_categorical_axis
from .calibration.numeric import calibrate_axis, reconstruct, map_pixel

VERSION = 'f2d-mask-measurement.v2'


def endpoint_orientation(end_a,end_b):
    """Infer the bar axis from displacement between its unordered physical ends."""
    result=dict(method='raster_endpoint_displacement.v1',orientation='unknown',minimum_displacement_px=1.,dominance_ratio=4.)
    if end_a is None or end_b is None:return dict(result,reason='missing_endpoint_mask')
    dx,dy=abs(end_b[0]-end_a[0]),abs(end_b[1]-end_a[1])
    result['absolute_displacement_px']=[dx,dy]
    if dx>=max(1.,4*dy):result['orientation']='horizontal'
    elif dy>=max(1.,4*dx):result['orientation']='vertical'
    else:result['reason']='endpoint_direction_ambiguous'
    return result


def _body_endpoint_positions(visible, masks, orientation, minimum):
    """Pick observed integer pixels. Prefer the same transverse position at both ends."""
    normal = int(orientation == 'vertical')
    if orientation not in ('horizontal', 'vertical'):
        raise ValueError('unknown_bar_body_orientation')
    positions, tangents = [None, None], []
    for mask in masks:
        if np.any((mask != 0) & (visible == 0)):
            raise ValueError('bar_endpoint_outside_child_body')
        y,x = np.nonzero(mask)
        n,t = (y,x) if normal else (x,y)
        if len(n) and np.ptp(n) != 0:
            raise ValueError('bar_endpoint_support_spans_multiple_faces')
        runs = np.split(t, np.flatnonzero(np.diff(t) != 1)+1)
        supported = [run for run in runs if len(run) >= minimum]
        tangents.append((n,np.concatenate(supported) if supported else np.empty(0, int)))
    same = np.intersect1d(tangents[0][1],tangents[1][1])
    for i,(n,t) in enumerate(tangents):
        if len(t):
            observed = same if same.size else np.sort(t)
            a,b = int(observed[len(observed)//2]),int(n[0])
            positions[i] = [a,b] if normal else [b,a]
    return positions


def extract_geometry(mask_index, mask_root, *, masks=None):
    """Consume only a versioned predicted-mask archive, never source RGB/GT."""
    index = json.loads(Path(mask_index).read_text()) if isinstance(mask_index,(str,Path)) else deepcopy(mask_index)
    from scr.route.contracts.masks import validate_masks
    validate_masks(index)
    if index.get('coordinate_space','view_pixels') != 'view_pixels':
        raise ValueError('measurement_requires_view_pixel_masks')
    archive = MaskArchive(mask_root,index,masks)
    result = dict(version=VERSION,shape=index['shape'],coordinate_space='view_pixels',
                  model_source='ISeg',parent_semantics=index['parent_semantics'],instances=[],axes=[],
                  mask_index=index,mask_root=str(Path(mask_root).resolve()))
    seen = set()
    try:
        for entry in index['parents']:
            gid,kind = entry['parent_id'],entry['kind']
            if kind not in ('curve','scatter','bar'):
                raise ValueError('unsupported_predicted_mask_kind')
            if (gid,kind) in seen:
                raise ValueError('duplicate_group_kind')
            seen.add((gid,kind))
            instance = dict(instance_id=gid+'.'+kind,group_id=gid,kind=kind,
                entry_id=entry['entry_id'],entry_score=entry.get('entry_score'),confidence=entry.get('type_score'),children=[],source='ISeg.predicted_mask')
            for child in entry['children']:
                key = child['geometry_mask'];mask=archive[key]
                item = dict(child_id=child['child_id'],visible_mask_key=child['visible_mask'],mask_key=key,confidence=child.get('presence_score'),foreground_pixels=int(np.count_nonzero(mask)))
                for role in ('end_a','end_b'):
                    if role+'_mask' in child:item[role+'_mask_key']=child[role+'_mask']
                item['quality']={k:child[k] for k in ('presence_score','geometry_quality','visible_quality','geometry_score','visible_score') if k in child}
                if kind == 'scatter':
                    item.update(center=centroid(mask),method='gray_coverage_centroid')
                elif kind == 'bar':
                    cap_masks = [archive[child[role+'_mask']] for role in ('end_a','end_b')]
                    body_readout = child.get('geometry_semantics') == 'native_bar_coarse_body'
                    visible = archive[child['visible_mask']] if body_readout else mask
                    if body_readout:
                        if np.any((visible != 0) & (mask == 0)):
                            raise ValueError('bar_visible_pixels_outside_child_roi')
                        end_a,end_b = _body_endpoint_positions(visible, cap_masks, child['orientation'],
                            child['endpoint_observation']['minimum_edge_run_px'])
                        item['endpoint_observation'] = dict(child['endpoint_observation'],
                            scoped_edge_support_pixels=[int(np.count_nonzero(v)) for v in cap_masks],
                            scoped_visible_body_pixels=int(np.count_nonzero(visible)))
                    else:
                        end_a,end_b = [centroid(v) for v in cap_masks]
                    bbox = support_bbox(visible)
                    if bbox is not None:
                        # Pixel centres are integers. Use symmetric cell edges for the category centre.
                        bbox = [coordinate - .5 for coordinate in bbox]
                    orientation = endpoint_orientation(end_a, end_b)
                    if 'orientation' in child:
                        orientation['native_orientation'] = child['orientation']
                        if orientation['orientation'] not in ('unknown', child['orientation']):
                            orientation.update(orientation='unknown', reason='bar_cap_orientation_conflict')
                    coverage_reason = None
                    if bbox is None:
                        coverage_reason = 'no_bar_body_pixels' if body_readout else 'no_bar_cap_pixels'
                    elif min(bbox[2] - bbox[0], bbox[3] - bbox[1]) <= 1:
                        coverage_reason = 'bar_extent_limited_to_one_pixel'
                    elif body_readout and child['endpoint_observation']['competing_child_ids']:
                        coverage_reason = 'multiple_children_claim_same_bar_ends'
                    elif body_readout and orientation['orientation'] == 'unknown':
                        coverage_reason = orientation['reason']
                    item.update(bbox=bbox, end_a=end_a, end_b=end_b,
                                method='native_bar_body_endpoints' if body_readout else 'native_bar_cap_boundary',
                                coverage_status='held' if coverage_reason else 'measured',
                                coverage_reason=coverage_reason,
                                coverage_center=centroid(visible), orientation_evidence=orientation)
                else:
                    geo=extract_curve_trace((mask>=64).astype(np.uint8),mask.astype(float)/255.,
                        target_id=key,series_id=gid,mask_confidence=float(child.get('presence_score',0)),
                        binding=dict(status='mask_instance_verified',image_source='ISeg',mask_key=key,group_id=gid))
                    item.update(points=[list(p) for p in geo.source_points_px],
                                segments=[[list(p) for p in s] for s in geo.source_segments_px],quality={**item['quality'],**geo.quality})
                instance['children'].append(item)
            result['instances'].append(instance)
        axis=index['axis_tick']
        mask=archive[axis['mask']]
        tick_key = axis.get('parts', {}).get('tick')
        if tick_key is not None:
            result['_tick_mask'] = archive[tick_key]
            result['tick_part_key'] = tick_key
            if 'postprocess' in axis:
                result['_original_tick_mask'] = archive[axis['postprocess']['original_tick_key']]
                if 'plot_xyxy' in axis:
                    from .axis.short_ticks import short_tick_sides
                    result['short_tick_sides'] = short_tick_sides(result['_original_tick_mask'], axis['plot_xyxy'])
        if 'plot_xyxy' in axis and axis['plot_xyxy'] is not None:
            result['plot_xyxy'] = [float(v) for v in axis['plot_xyxy']]
        if axis.get('gutter_tick_sides'):
            result['gutter_tick_sides'] = deepcopy(axis['gutter_tick_sides'])
        result['_coordinate_mask']=mask
        result['axes']=physical_axes(mask)
        result['coordinate_mask_key']=axis['mask']
    finally:
        archive.close()
    return result


def public_evidence(evidence):
    """Serializable geometry; archive index/root retain exact raster replay."""
    return {k:deepcopy(v) for k,v in evidence.items() if not k.startswith('_')}


def _restore_axis_masks(evidence):
    if '_coordinate_mask' in evidence:
        return evidence['_coordinate_mask'], evidence.get('_tick_mask')
    archive=MaskArchive(evidence['mask_root'],evidence['mask_index'])
    try:
        ticks = archive[evidence['tick_part_key']] if evidence.get('tick_part_key') else None
        return archive[evidence['coordinate_mask_key']], ticks
    finally:archive.close()


_child_mask_keys = measurement_mask_keys


def _measurement_items(evidence, semantic, associations):
    """Partition physical children using explicit, validated semantic graph edges."""
    from scr.route.contracts.bindings import Association, IDENTITY_FIELDS, allowed_identities
    targets={}
    for instance in evidence['instances']:
        for child in instance['children'] or [None]:
            target=child['child_id'] if child else instance['group_id']
            if target in targets:raise ValueError('duplicate_measurement_target')
            targets[target]=(instance,child)
    by_target={}
    for raw in associations:
        relation=Association.model_validate(raw).model_dump()
        target=relation['target_id']
        if target not in targets:raise ValueError('association_target_not_in_geometry')
        instance,child=targets[target]
        if (relation['group_id']!=instance['group_id'] or relation['kind']!=instance['kind']
                or relation['child_id']!=(child['child_id'] if child else None)):
            raise ValueError('association_physical_target_conflict')
        by_target.setdefault(target,[]).append(relation)
    allowed={kind:{tuple(x[k] for k in IDENTITY_FIELDS) for x in allowed_identities(semantic,kind)}
             for kind in ('curve','scatter','bar')}
    components={c['component_id']:c for s in semantic['legend']['series'] for c in s['components']}
    items={}
    for target,(instance,child) in targets.items():
        local=by_target.get(target,[])
        relation=local[0] if len(local)==1 and local[0]['status']=='resolved' else None
        reason=None
        if relation and tuple(relation[k] for k in IDENTITY_FIELDS) not in allowed[instance['kind']]:
            reason='component_semantic_binding_conflict';relation=None
        if relation:
            provenance=components[relation['component_id']]['provenance']
            if (relation['component_id']!=target or relation['subseries_id']!=target
                or provenance!=dict(source='iseg',predicted_entry_id=instance['entry_id'],
                    group_id=instance['group_id'],child_id=target)):
                reason='component_semantic_binding_conflict';relation=None
        if relation is None:reason=reason or ('no_measurable_instances' if child is None else 'instance_semantic_binding_unresolved')
        # Every ISeg child is independently measured, including points/bars.
        key=(instance['group_id'],target,relation['coordinate_id']) if relation else ('unresolved',target)
        if key not in items:
            suffix=hashlib.sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()[:16]
            geometry={**deepcopy(instance),'children':[]}
            item=dict(instance_id=instance['instance_id']+':'+suffix,group_id=instance['group_id'],kind=instance['kind'],
                      child_ids=[],target_ids=[],mask_keys=[],entry_ids=[],geometry=geometry,association_evidence=[],
                      status='held',rows=[],diagnostics=[],candidate_count=0,released_count=0)
            if relation:
                item.update({k:relation[k] for k in ('series_id','component_id','subseries_id','coordinate_id')})
                item['type']=instance['kind']
            else:item['reason']=reason
            items[key]=item
        item=items[key];item['target_ids'].append(target);item['association_evidence'].extend(deepcopy(local))
        if child:
            item['child_ids'].append(child['child_id']);item['geometry']['children'].append(deepcopy(child))
            item['mask_keys']=list(dict.fromkeys(item['mask_keys']+_child_mask_keys(child)))
        if relation and relation['entry_id'] not in item['entry_ids']:item['entry_ids'].append(relation['entry_id'])
    return list(items.values())


def semantic_issue_scopes(semantic):
    """Locate explicit conflicts by their owning-task JSON Pointer, never text guesses."""
    from scr.route.contracts.semantic import Issue, resolve_pointer
    scopes=[]
    for module in ('legend','coordinate'):
        body=semantic[module]
        for raw in body.get('issues',[]):
            issue=Issue.model_validate(raw).model_dump()
            if issue['reason'] not in ('ambiguous','conflict'):continue
            try:resolve_pointer(body,issue['path'])
            except (KeyError,IndexError,TypeError,ValueError) as exc:
                raise ValueError('invalid_semantic_issue_pointer') from exc
            parts=[p.replace('~1','/').replace('~0','~') for p in issue['path'].split('/')[1:]]
            scope=dict(module=module,**issue,code='semantic_issue_'+issue['reason'],global_scope=False,
                       axis_ids=[],coordinate_ids=[],component_ids=[],series_ids=[],entry_ids=[])
            head=parts[0] if parts else None
            if module=='legend' and head=='series':
                if len(parts)>3 and parts[2]=='components':
                    scope['component_ids']=[body['series'][int(parts[1])]['components'][int(parts[3])]['component_id']]
                else:
                    values=[body['series'][int(parts[1])]] if len(parts)>1 else body['series']
                    scope['series_ids']=[v['series_id'] for v in values]
            elif module=='legend' and head=='entries':
                values=[body[head][int(parts[1])]] if len(parts)>1 else body[head]
                scope['entry_ids']=[v['entry_id'] for v in values]
            elif module=='coordinate' and head in ('axes','systems','bindings'):
                values=[body[head][int(parts[1])]] if len(parts)>1 else body[head]
                key={'axes':'axis_id','systems':'coordinate_id','bindings':'component_id'}[head]
                scope[{'axes':'axis_ids','systems':'coordinate_ids','bindings':'component_ids'}[head]]=[v[key] for v in values]
            elif module=='coordinate' and head=='unassigned_annotations':
                values=[body[head][int(parts[1])]] if len(parts)>1 else body[head]
                if any(not v.get('candidate_axis_ids') for v in values):scope['global_scope']=True
                else:scope['axis_ids']=sorted({aid for v in values for aid in v['candidate_axis_ids']})
            else:scope['global_scope']=True
            scopes.append(scope)
    return scopes


def issues_for_component(component, semantic, scopes):
    systems={s['coordinate_id']:s for s in semantic['coordinate']['systems']}
    system=systems.get(component.get('coordinate_id'),{})
    axes={system.get('x_axis_id'),system.get('y_axis_id')}-{None}
    entries=set(component.get('entry_ids',[]))|{r.get('entry_id') for r in component.get('association_evidence',[]) if r.get('status')=='resolved'}
    return [deepcopy(s) for s in scopes if s['global_scope']
            or component.get('component_id') in s['component_ids']
            or component.get('series_id') in s['series_ids']
            or component.get('coordinate_id') in s['coordinate_ids']
            or bool(entries & set(s['entry_ids'])) or bool(axes & set(s['axis_ids']))]


def component_coordinate_conflicts(associations, semantic):
    """A component/subseries has one coordinate system even across parents/children."""
    from scr.route.contracts.bindings import IDENTITY_FIELDS, allowed_identities
    allowed={kind:{tuple(v[k] for k in IDENTITY_FIELDS) for v in allowed_identities(semantic,kind)}
             for kind in ('curve','scatter','bar')}
    grouped={}
    for association in associations:
        if (association.get('status')!='resolved'
                or tuple(association.get(k) for k in IDENTITY_FIELDS) not in allowed.get(association.get('kind'),set())):continue
        key=(association['component_id'],association['subseries_id'])
        grouped.setdefault(key,[]).append(association)
    return {key:dict(component_id=key[0],subseries_id=key[1],
                     coordinate_ids=sorted({r['coordinate_id'] for r in records}),
                     target_ids=sorted({r['target_id'] for r in records}))
            for key,records in grouped.items() if len({r['coordinate_id'] for r in records})>1}


def _record_semantic_evidence(item, issues, conflict):
    if issues:item['semantic_issues']=deepcopy(issues)
    for issue in issues:
        item['diagnostics'].append(dict(code=issue['code'],blocking=False,stage='semantic',evidence=deepcopy(issue)))
    if conflict:
        item['coordinate_conflict']=deepcopy(conflict)
        item['diagnostics'].append(dict(code='component_coordinate_conflict',blocking=True,stage='semantic',evidence=deepcopy(conflict)))



def category_slots_from_parent(evidence,component,axis):
    """Match complete label order to distinct bar centres of one typed parent.

    This is derived ordinal evidence, not detected text/tick positions. It is
    shared by the independently measured children; no per-child count matching.
    Geometrically repeated/overlapping slots and missing bars remain unresolved.
    """
    parent_id=component['provenance']['group_id']
    parent=next(p for p in evidence['instances'] if p['group_id']==parent_id and p['kind']=='bar')
    horizontal=component['orientation']=='horizontal'
    children=parent['children'];labels=axis['tick_labels']
    result=dict(axis_id=axis['axis_id'],raw=axis,kind='categorical',status='held',
        reason='category_parent_inventory_mismatch',method='parent_mask_order.v1',derived=True,
        source_parent_id=parent_id,source_child_ids=[c['child_id'] for c in children],required=True)
    if not axis['sequence_complete'] or not labels or len(labels)!=len(children) or any(c.get('bbox') is None for c in children):return result
    if any(c.get('orientation_evidence',{}).get('orientation')!=component['orientation'] for c in children):
        return dict(result,reason='category_parent_orientation_conflict')
    centers=sorted((((c['bbox'][1]+c['bbox'][3])/2 if horizontal else (c['bbox'][0]+c['bbox'][2])/2,c)
        for c in children),key=lambda pair:pair[0])
    for (a,ca),(b,cb) in zip(centers,centers[1:]):
        left_a,right_a=(ca['bbox'][1],ca['bbox'][3]) if horizontal else (ca['bbox'][0],ca['bbox'][2])
        left_b,right_b=(cb['bbox'][1],cb['bbox'][3]) if horizontal else (cb['bbox'][0],cb['bbox'][2])
        if b-a<=.5 or min(right_a,right_b)-max(left_a,left_b)>.5:
            return dict(result,reason='category_parent_slots_overlap')
    return dict(result,status='valid',reason=None,required=False,
        slots=[dict(index=i,text=text,pixel=center,axis_id=axis['axis_id'],method='parent_mask_order.v1',derived=True)
            for i,(text,(center,_)) in enumerate(zip(labels,centers))])


def _category_unit_calibrations(components, registry, systems, calibrations, parent_slots, evidence):
    """Assign unit category intervals only on a shared, VLM-designated mixed x axis."""
    bar_parents = {}
    other_x_axes = set()
    for item in components:
        if not item.get('component_id'):
            continue
        component = registry[item['component_id']][1]
        x_id = systems[item['coordinate_id']]['x_axis_id']
        axis = calibrations.get(x_id, {}).get('raw', {})
        if not axis.get('category_unit') or not axis['sequence_complete']:
            continue
        if component['type'] == 'bar' and component['orientation'] == 'vertical':
            by_parent = bar_parents.setdefault(x_id, {})
            by_parent.setdefault(item['group_id'], set()).add(item['component_id'])
        elif component['type'] in ('scatter', 'curve'):
            other_x_axes.add(x_id)

    result = {}
    for x_id in other_x_axes:
        base = calibrations[x_id]
        slots = base.get('slots', []) if base['status'] == 'valid' else []
        parents = bar_parents.get(x_id, {})
        source = 'reviewed_category_ticks'
        if len(slots) < 2:
            if not parents:
                continue
            # Every participating bar parent must contribute a complete sequence
            # bound to this axis. Grouped bars share the middle of each cluster.
            inventories = []
            for parent_id, child_ids in parents.items():
                key = (parent_id, x_id)
                if key not in parent_slots:
                    component = registry[next(iter(child_ids))][1]
                    parent_slots[key] = category_slots_from_parent(evidence, component, base['raw'])
                inventory = parent_slots[key]
                if inventory['status'] != 'valid' or set(inventory['source_child_ids']) != child_ids:
                    break
                inventories.append(inventory['slots'])
            else:
                columns = list(zip(*inventories))
                bounds = [(min(s['pixel'] for s in col), max(s['pixel'] for s in col)) for col in columns]
                if len(bounds) >= 2 and all(b[1] < c[0] for b, c in zip(bounds, bounds[1:])):
                    slots = [dict(index=i, text=col[0]['text'], pixel=(lo+hi)/2)
                             for i, (col, (lo, hi)) in enumerate(zip(columns, bounds))]
                    source = 'ordered_bar_category_centres'
        enough = len(slots) >= 2
        result[x_id] = dict(axis_id=x_id, raw=base['raw'], status='valid' if enough else 'held',
                            reason=None if enough else 'insufficient_category_unit_anchors',
                            required=True, kind='category_unit', value_basis='category_index',
                            method=source, slots=slots, origin=0, unit_step=1, derived=True,
                            source_parent_ids=sorted(parents) if source == 'ordered_bar_category_centres' else [])
    return result


def measure(evidence, semantic, associations, *, allow_declared_inverted_axes=False, bar_tip_overrides=None):
    """Measure only Masks and explicit per-child semantic/coordinate identities.

    No source image, parent-family matching, coordinate fallback, or implicit
    ownership is accepted here. Publication remains a separate route decision.
    """
    if evidence.get('version')!=VERSION:raise ValueError('unsupported_geometry_evidence_version')
    semantic=semantic.get('record',semantic)
    from scr.route.contracts.semantic import validate
    validate('semantic_record',semantic)
    axes=semantic.get('coordinate',{}).get('axes',[])
    systems={s['coordinate_id']:s for s in semantic.get('coordinate',{}).get('systems',[])}
    coordinate_mask, ticks = _restore_axis_masks(evidence)
    slots=bind_axes(coordinate_mask,axes,evidence.get('axes'),tick_mask=ticks,
                    short_tick_sides=evidence.get('short_tick_sides'),
                    gutter_tick_sides=evidence.get('gutter_tick_sides'),
                    plot_xyxy=evidence.get('plot_xyxy'))
    calibrations={a['axis_id']:calibrate_axis(a,slots[a['axis_id']],
        allow_declared_inverted=allow_declared_inverted_axes) for a in axes}
    issue_scopes=semantic_issue_scopes(semantic)
    for aid,calibration in calibrations.items():
        affected=[s for s in issue_scopes if s['module']=='coordinate' and (s['global_scope'] or aid in s['axis_ids'])]
        if affected:
            calibration['semantic_issues']=deepcopy(affected)
    axis_map={a['axis_id']:a for a in axes}
    registry={}
    for series in semantic['legend']['series']:
        for component in series['components']:
            if component['component_id'] in registry:raise ValueError('duplicate_semantic_component')
            registry[component['component_id']]=(series['series_id'],component)
    result=dict(version=VERSION,components=_measurement_items(evidence,semantic,associations),calibrations=calibrations,
                coordinate_evidence=slots,candidate_count=0,released_count=0,status='held')
    # Run-level audit of every axis whose value direction was declared against
    # the usual reading convention; consumers can see it without opening the
    # calibrations.
    result['axis_direction_claims']=[dict(axis_id=aid,**cal['axis_direction'])
        for aid,cal in calibrations.items() if cal.get('axis_direction')]
    result['axis_direction_holds']=[dict(axis_id=aid,reason=cal['reason'],**cal['direction_evidence'])
        for aid,cal in calibrations.items() if cal.get('reason')=='declared_inverted_axis_requires_opt_in']
    result['measure_policy']=dict(allow_declared_inverted_axes=bool(allow_declared_inverted_axes))
    conflicts=component_coordinate_conflicts(associations,semantic)
    result['parent_inventory']=[dict(parent_id=instance['group_id'],entry_id=instance['entry_id'],kind=instance['kind'],
        input_child_ids=[c['child_id'] for c in instance['children']]) for instance in evidence['instances']]
    result['semantic_issues']=deepcopy(issue_scopes)
    result['coordinate_conflicts']=list(conflicts.values())
    parent_slots = {}
    group_categories = grouped_bar_categories(
        result['components'], registry, systems, calibrations,
        gutter_tick_sides=evidence.get('gutter_tick_sides'),
    )
    unit_calibrations = _category_unit_calibrations(
        result['components'], registry, systems, calibrations, parent_slots, evidence)
    associated=set()
    for item in result['components']:
        item['input_mask_keys']=dict(axis_tick=evidence['coordinate_mask_key'],child_masks=list(item['mask_keys']))
        if 'component_id' not in item:continue
        sid,component=registry[item['component_id']];associated.add(component['component_id'])
        instance=item['geometry'];system=systems[item['coordinate_id']]
        component_cal=dict(calibrations)
        if component['type']=='bar':
            category_id=system.get('y_axis_id' if component.get('orientation')=='horizontal' else 'x_axis_id')
            if category_id in axis_map and (axis_map[category_id]['scale_type']=='categorical' or is_bar_categorical_axis(axis_map[category_id])):
                # Prefer actual axis-tick positions. Only a complete physical
                # parent inventory or verified grouped-bar alignment can establish derived categories.
                axis = axis_map[category_id]
                eff_axis = axis if axis['scale_type'] == 'categorical' else {**axis, 'scale_type': 'categorical'}
                tick_cal = component_cal[category_id]
                if axis['scale_type'] == 'unknown' and tick_cal['status'] != 'valid':
                    derived_tick = calibrate_axis(eff_axis, slots[category_id],
                                                  allow_declared_inverted=allow_declared_inverted_axes)
                    if derived_tick['status'] == 'valid':
                        component_cal[category_id] = derived_tick
                        tick_cal = derived_tick
                if tick_cal['status'] != 'valid' or len(tick_cal['slots']) < len(eff_axis['tick_labels']):
                    key = (item['group_id'], category_id)
                    if key not in parent_slots:
                        parent_slots[key] = category_slots_from_parent(evidence, component, eff_axis)
                    if parent_slots[key]['status'] == 'valid' or tick_cal['status'] != 'valid':
                        component_cal[category_id] = parent_slots[key]
                grouped = group_categories.get(category_id)
                current = component_cal[category_id]
                if grouped and (grouped['evidence_reason'] == 'reviewed_slots_shifted'
                                or current.get('method') != 'parent_mask_order.v1' or current['status'] != 'valid'):
                    component_cal[category_id] = grouped
        elif system.get('x_axis_id') in unit_calibrations:
            component_cal[system['x_axis_id']] = unit_calibrations[system['x_axis_id']]
        relations={r['child_id']:r for r in item['association_evidence'] if r['status']=='resolved'}
        rows=[]
        if instance['kind']=='bar':
            rectangles,rect_children=[],[]
            for child in instance['children']:
                if child['bbox'] is not None:
                    x0,y0,x1,y1=child['bbox'];rectangles.append(BarRectangle(x0,x1,y0,y1,child['foreground_pixels']))
                    rect_children.append(child)
            geo=MaskGeometryResult(item['instance_id'],sid,'bar',float(instance.get('confidence') or 0),'rectangles')
            rows,valid=reconstruct(component,geo,rectangles,system,component_cal,diagnostics=item['diagnostics'])
            for row in rows:row.setdefault('measurement_valid',bool(valid))
            # reconstruct emits one row per rectangle in this exact order, so the
            # row and its child are paired by construction, never by geometry.
            try:
                _attach_bar_endpoint_evidence(rows,rect_children,component,system,component_cal,
                                              bar_tip_overrides=bar_tip_overrides)
            except ValueError as exc:
                # The geometry is retained on the component. Unpaired rows cannot inherit a child ID.
                item['diagnostics'].append(dict(code='bar_row_pairing_failed', reason=str(exc)))
                item['reason'] = str(exc)
                rows = []
        else:
            for child in instance['children']:
                points=child['points'] if instance['kind']=='curve' else ([child['center']] if child['center'] is not None else [])
                geo=MaskGeometryResult(child['child_id'],sid,instance['kind'],float(child.get('confidence') or 0),
                                      'trace' if instance['kind']=='curve' else 'points',source_points_px=points)
                child_rows,_=reconstruct(component,geo,[],system,component_cal,diagnostics=item['diagnostics'])
                segments={tuple(p):n for n,segment in enumerate(child.get('segments',[])) for p in segment}
                review=instance['kind']=='curve' and bool(child['quality'].get('review_reasons'))
                x_cal=component_cal.get(system.get('x_axis_id'))
                cat_curve=instance['kind']=='curve' and x_cal is not None and x_cal.get('kind')=='categorical' and x_cal.get('status')=='valid'
                if cat_curve:
                    # On a discrete categorical x-axis, keep only the closest measured curve pixel per reviewed category slot.
                    best_by_cat={}
                    for row in child_rows:
                        xv,yv=row.get('x'),row.get('y')
                        if isinstance(xv,dict) and isinstance(xv.get('text'),str) and xv['text'].strip() and isinstance(yv,(int,float)) and math.isfinite(yv):
                            dist=abs(float(row['pixel'][0])-float(xv['pixel']))
                            key=(xv.get('index'),xv['text'])
                            prev=best_by_cat.get(key)
                            if prev is None or dist<prev[0]:
                                best_by_cat[key]=(dist,row)
                    picked={id(pair[1]) for pair in best_by_cat.values()}
                    child_rows=[row for row in child_rows if id(row) in picked] if picked else child_rows
                for row in child_rows:
                    xv,yv=row.get('x'),row.get('y')
                    x_valid=(isinstance(xv,(int,float)) and math.isfinite(xv)) or (
                        cat_curve and isinstance(xv,dict) and isinstance(xv.get('text'),str) and bool(xv['text'].strip()))
                    y_valid=isinstance(yv,(int,float)) and math.isfinite(yv)
                    row.update(child_id=child['child_id'],mask_keys=_child_mask_keys(child),
                               measurement_valid=bool(x_valid and y_valid))
                    if system.get('x_axis_id') in unit_calibrations:
                        row['x_value_basis'] = 'category_index'
                    if instance['kind']=='curve':row['segment_index']=segments.get(tuple(row['pixel']))
                if review:item.setdefault('quality_warnings',[]).append('curve_geometry_requires_review')
                rows.extend(child_rows)
        for row in rows:
            relation=relations[row['child_id']]
            row.update(target_id=relation['target_id'],group_id=item['group_id'],entry_id=relation['entry_id'],
                       series_id=sid,component_id=component['component_id'],subseries_id=component['subseries_id'],
                       coordinate_id=item['coordinate_id'],released=False)
        item.update(rows=rows,candidate_count=len(rows),measurement_valid_count=sum(bool(r.get('measurement_valid')) for r in rows),
                    status='measured' if any(r.get('measurement_valid') for r in rows) else 'held',
                    unmeasured_child_ids=sorted(set(item['child_ids'])-{r['child_id'] for r in rows}),
                    calibrations={k:component_cal.get(k) for k in (system.get('x_axis_id'),system.get('y_axis_id')) if k})
        if instance['kind']=='curve' and item['measurement_valid_count']:
            x_cal=component_cal.get(system.get('x_axis_id'))
            item['tabular_export']=build_curve_tabular_rows(rows,x_cal)
        if not rows:item.setdefault('reason','no_measurable_instances')
        _record_semantic_evidence(item,issues_for_component(item,semantic,issue_scopes),
                                    conflicts.get((item['component_id'],item['subseries_id'])))
        result['candidate_count']+=len(rows)
    _resolve_shared_bar_baseline(result['components'], systems, calibrations, evidence, slots)
    _resolve_stacked_bar_chains(result['components'], systems, calibrations)
    result['unmeasured_components']=sorted(set(registry)-associated)
    result['measurement_valid_count']=sum(c.get('measurement_valid_count',0) for c in result['components'])
    result['status']='measured' if result['measurement_valid_count'] else 'held'
    return result


def _resolve_shared_bar_baseline(components, systems, calibrations, evidence, slots, *,
                                 max_floor_dist_px=10.0, max_base_spread_px=5.0,
                                 min_bar_span_px=2.5, min_max_span_px=10.0):
    """Ground bars that share a physical baseline (zero-floor rescue for short bars, or non-zero/log axis floor)."""
    groups = {}
    for comp in components:
        if comp.get('kind') != 'bar' or not comp.get('coordinate_id'):
            continue
        for row in comp.get('rows', []):
            ori = row.get('orientation')
            if ori not in ('vertical', 'horizontal'):
                continue
            groups.setdefault((comp['coordinate_id'], ori), []).append((comp, row))

    plot_xyxy = evidence.get('plot_xyxy') if isinstance(evidence, dict) else None
    phys_axes = (evidence.get('axes') or []) if isinstance(evidence, dict) else []
    updated_comps = set()

    for (coord_id, ori), entries in groups.items():
        if len(entries) < 2:
            continue
        horizontal = ori == 'horizontal'
        val_dim = 0 if horizontal else 1
        cat_dim = 'y' if horizontal else 'x'
        sys_entry = systems.get(coord_id, {})
        val_axis_id = sys_entry.get('x_axis_id' if horizontal else 'y_axis_id')
        cat_axis_id = sys_entry.get('y_axis_id' if horizontal else 'x_axis_id')
        val_cal = calibrations.get(val_axis_id)
        if not val_cal or val_cal.get('status') != 'valid' or val_cal.get('kind') not in ('linear', 'log'):
            continue

        derived = (val_cal.get('axis_direction') or {}).get('derived_from_printed_labels')
        if derived not in ('up', 'down', 'left', 'right'):
            slope = float(val_cal.get('slope', 0.0))
            if slope == 0.0:
                continue
            derived = ('right' if slope > 0 else 'left') if horizontal else ('down' if slope > 0 else 'up')
        if horizontal and derived not in ('left', 'right'):
            continue
        if (not horizontal) and derived not in ('up', 'down'):
            continue

        spec = {
            'up': (-1.0, 'bottom', 3),
            'down': (1.0, 'top', 1),
            'right': (1.0, 'left', 0),
            'left': (-1.0, 'right', 2),
        }[derived]
        grow_sign, floor_side, plot_idx = spec

        # Case A (R3): Some bars in this group already verified a calibrated zero cap.
        # Use the median pixel coordinate of those verified zero caps to rescue short/jittered
        # unresolved bars sitting on the exact same floor (never touching upper stacked bars!).
        zero_anchors = []
        zero_spans = []
        for _comp, row in entries:
            if (row.get('measurement_valid') is True
                    and row.get('baseline_evidence') == 'unique_calibrated_zero_cap'
                    and row.get('baseline_cap') in ('end_a', 'end_b')):
                ea, eb = row.get('end_a_mask_center'), row.get('end_b_mask_center')
                rect = row.get('rect_px')
                if ea is not None and eb is not None:
                    b_px = float((ea if row['baseline_cap'] == 'end_a' else eb)[val_dim])
                    zero_anchors.append(b_px)
                    if rect is not None:
                        c_lo, c_hi = (float(rect[1]), float(rect[3])) if horizontal else (float(rect[0]), float(rect[2]))
                        zero_spans.append((c_lo, c_hi))
        if zero_anchors:
            zero_floor_px = float(np.median(zero_anchors))
            for comp, row in entries:
                if row.get('measurement_valid') is True or row.get('endpoint_status') != 'bar_endpoint_roles_unresolved':
                    continue
                ea, eb = row.get('end_a_mask_center'), row.get('end_b_mask_center')
                va, vb = row.get('end_a_value'), row.get('end_b_value')
                rect = row.get('rect_px')
                if ea is None or eb is None or not (isinstance(va, (int, float)) and isinstance(vb, (int, float))):
                    continue
                # Guard: do not ground a segment sitting transversely on top of an already zero-grounded bar.
                if rect is not None:
                    c_lo, c_hi = (float(rect[1]), float(rect[3])) if horizontal else (float(rect[0]), float(rect[2]))
                    if any((min(c_hi, z_hi) - max(c_lo, z_lo)) >= 0.60 * max(1.0, min(c_hi - c_lo, z_hi - z_lo))
                           for z_lo, z_hi in zero_spans):
                        continue
                pa, pb = float(ea[val_dim]), float(eb[val_dim])
                near_i = 0 if abs(pa - zero_floor_px) <= abs(pb - zero_floor_px) else 1
                near_px = pa if near_i == 0 else pb
                far_px = pb if near_i == 0 else pa
                if abs(near_px - zero_floor_px) <= 6.5 and abs(far_px - near_px) >= 2.0:
                    vals = [float(va), float(vb)]
                    base_v, end_v = vals[near_i], vals[1 - near_i]
                    stacked = bool(row.get('stacked'))
                    row.update(
                        start=base_v, end=end_v, baseline=base_v, segment_delta=end_v - base_v,
                        value=(end_v - base_v) if stacked else end_v,
                        measurement_valid=True,
                        baseline_evidence='shared_zero_floor_rescue',
                        baseline_cap=('end_a', 'end_b')[near_i],
                        measurement_kind='segment_delta' if stacked else 'bar_value',
                        endpoint_status='measured_from_shared_zero_floor',
                        floor_distance_px=round(abs(near_px - zero_floor_px), 3),
                    )
                    updated_comps.add(id(comp))
            continue

        # Case B: Non-zero truncated linear or log value axis — ground >= 2 bars sharing the physical axis floor.
        if val_cal['kind'] == 'linear':
            cal_vals = [float(v) for v in (val_cal.get('values') or []) if isinstance(v, (int, float)) and math.isfinite(v)]
            if len(cal_vals) >= 2:
                vmin, vmax = min(cal_vals), max(cal_vals)
                vspan = vmax - vmin
                if vspan > 0 and (vmin + 0.05 * vspan) < 0.0 < (vmax - 0.05 * vspan):
                    continue

        floor_px = None
        cat_slot = (slots or {}).get(cat_axis_id) or {}
        cat_raw = (calibrations.get(cat_axis_id) or {}).get('raw') or {}
        if cat_slot.get('status') == 'bound' and isinstance(cat_slot.get('normal'), (int, float)) and cat_raw.get('side') == floor_side:
            floor_px = float(cat_slot['normal'])
        if floor_px is None and isinstance(plot_xyxy, (list, tuple)) and len(plot_xyxy) == 4:
            cand_edge = float(plot_xyxy[plot_idx])
            if math.isfinite(cand_edge):
                floor_px = cand_edge
        if floor_px is None:
            # Check physical axis spine along the category dimension at the floor extreme.
            dim_spines = [a for a in phys_axes if a.get('dimension') == cat_dim and isinstance(a.get('normal'), (int, float))]
            if dim_spines:
                chosen = min(dim_spines, key=lambda a: a['normal']) if floor_side in ('top', 'left') else max(dim_spines, key=lambda a: a['normal'])
                floor_px = float(chosen['normal'])
        if floor_px is None:
            continue

        floor_aligned = []
        for comp, row in entries:
            if row.get('measurement_valid') is True or row.get('endpoint_status') != 'bar_endpoint_roles_unresolved':
                continue
            ea, eb = row.get('end_a_mask_center'), row.get('end_b_mask_center')
            va, vb = row.get('end_a_value'), row.get('end_b_value')
            if ea is None or eb is None or not (isinstance(va, (int, float)) and isinstance(vb, (int, float))):
                continue
            pa, pb = float(ea[val_dim]), float(eb[val_dim])
            near_i = 0 if abs(pa - floor_px) <= abs(pb - floor_px) else 1
            near_px = pa if near_i == 0 else pb
            far_px = pb if near_i == 0 else pa
            if abs(near_px - floor_px) <= max_floor_dist_px and (far_px - near_px) * grow_sign >= min_bar_span_px:
                floor_aligned.append((comp, row, near_i, near_px, far_px))

        if len(floor_aligned) < 2:
            continue
        near_coords = np.asarray([x[3] for x in floor_aligned], dtype=np.float64)
        spans = [abs(x[4] - x[3]) for x in floor_aligned]
        if float(np.ptp(near_coords)) > max_base_spread_px or max(spans) < min_max_span_px:
            continue

        for comp, row, near_i, near_px, _far_px in floor_aligned:
            vals = [float(row['end_a_value']), float(row['end_b_value'])]
            base_v, end_v = vals[near_i], vals[1 - near_i]
            stacked = bool(row.get('stacked'))
            row.update(
                start=base_v, end=end_v, baseline=base_v, segment_delta=end_v - base_v,
                value=(end_v - base_v) if stacked else end_v,
                measurement_valid=True,
                baseline_evidence='shared_axis_floor_baseline',
                baseline_cap=('end_a', 'end_b')[near_i],
                measurement_kind='segment_delta' if stacked else 'bar_value',
                endpoint_status='measured_from_shared_axis_floor',
                floor_distance_px=round(abs(near_px - floor_px), 3),
            )
            updated_comps.add(id(comp))

    for comp in components:
        if id(comp) in updated_comps:
            rows = comp.get('rows', [])
            valid_cnt = sum(bool(r.get('measurement_valid')) for r in rows)
            comp['measurement_valid_count'] = valid_cnt
            comp['status'] = 'measured' if valid_cnt else 'held'


def _resolve_stacked_bar_chains(components, systems, calibrations, *, max_cap_gap_px=4.5, min_transverse_overlap=0.60):
    """Chain upper stacked bar segments whose near cap touches a verified segment's far cap (pure geometry)."""
    groups = {}
    for comp in components:
        if comp.get('kind') != 'bar' or not comp.get('coordinate_id'):
            continue
        for row in comp.get('rows', []):
            ori = row.get('orientation')
            if ori not in ('vertical', 'horizontal'):
                continue
            groups.setdefault((comp['coordinate_id'], ori), []).append((comp, row))

    updated_comps = set()
    for (coord_id, ori), entries in groups.items():
        if len(entries) < 2:
            continue
        horizontal = ori == 'horizontal'
        val_dim = 0 if horizontal else 1
        val_axis_id = systems.get(coord_id, {}).get('x_axis_id' if horizontal else 'y_axis_id')
        val_cal = calibrations.get(val_axis_id)
        if not val_cal or val_cal.get('status') != 'valid' or val_cal.get('kind') != 'linear':
            continue

        def _row_geom(row):
            rect = row.get('rect_px')
            ea, eb = row.get('end_a_mask_center'), row.get('end_b_mask_center')
            if rect is None or ea is None or eb is None:
                return None
            c_lo, c_hi = (float(rect[1]), float(rect[3])) if horizontal else (float(rect[0]), float(rect[2]))
            return c_lo, c_hi, float(ea[val_dim]), float(eb[val_dim])

        def _same_column(r1, g1, r2, g2):
            c1, c2 = r1.get('category_index'), r2.get('category_index')
            if c1 is not None and c2 is not None and c1 != c2:
                return False
            inter = min(g1[1], g2[1]) - max(g1[0], g2[0])
            min_span = min(g1[1] - g1[0], g2[1] - g2[0])
            return min_span > 0 and inter >= min_transverse_overlap * min_span

        geoms = [_row_geom(row) for _, row in entries]
        frontier = []
        for idx, (_comp, row) in enumerate(entries):
            if (geoms[idx] is not None
                    and row.get('measurement_valid') is True
                    and row.get('baseline_evidence') in ('unique_calibrated_zero_cap', 'shared_axis_floor_baseline', 'shared_zero_floor_rescue')
                    and row.get('baseline_cap') in ('end_a', 'end_b')):
                base_i = 0 if row['baseline_cap'] == 'end_a' else 1
                far_i = 1 - base_i
                base_px = geoms[idx][2 + base_i]
                far_px = geoms[idx][2 + far_i]
                grow_sign = 1.0 if far_px > base_px else -1.0
                frontier.append((idx, far_px, grow_sign))

        chained_bases = set()
        while frontier:
            next_frontier = []
            for base_idx, far_px, grow_sign in frontier:
                _b_comp, b_row = entries[base_idx]
                b_geom = geoms[base_idx]
                matches = []
                for cand_idx, (c_comp, c_row) in enumerate(entries):
                    if cand_idx == base_idx or geoms[cand_idx] is None:
                        continue
                    if (c_row.get('measurement_valid') is True
                            or c_row.get('endpoint_status') != 'bar_endpoint_roles_unresolved'):
                        continue
                    va, vb = c_row.get('end_a_value'), c_row.get('end_b_value')
                    if not (isinstance(va, (int, float)) and isinstance(vb, (int, float))):
                        continue
                    if not _same_column(b_row, b_geom, c_row, geoms[cand_idx]):
                        continue
                    p_a, p_b = geoms[cand_idx][2], geoms[cand_idx][3]
                    da, db = abs(p_a - far_px), abs(p_b - far_px)
                    near_i = 0 if da <= db else 1
                    gap = da if near_i == 0 else db
                    near_px = p_a if near_i == 0 else p_b
                    next_far_px = p_b if near_i == 0 else p_a
                    if gap <= max_cap_gap_px and (next_far_px - near_px) * grow_sign >= 2.0:
                        matches.append((cand_idx, near_i, gap, next_far_px))
                # Strict uniqueness: if two unresolved bars compete for the same cap, keep both held.
                if len(matches) != 1:
                    continue
                cand_idx, near_i, gap, next_far_px = matches[0]
                c_comp, c_row = entries[cand_idx]
                vals = [c_row['end_a_value'], c_row['end_b_value']]
                base_v, end_v = float(vals[near_i]), float(vals[1 - near_i])
                delta = end_v - base_v
                c_row.update(
                    start=base_v, end=end_v, baseline=base_v, segment_delta=delta,
                    value=delta, stacked=True, measurement_valid=True,
                    baseline_evidence='stacked_pixel_adjacent_cap',
                    baseline_cap=('end_a', 'end_b')[near_i],
                    measurement_kind='segment_delta',
                    endpoint_status='measured_from_stacked_chain',
                    stacked_parent_child_id=b_row.get('child_id'),
                    cap_gap_px=round(float(gap), 3),
                )
                chained_bases.add(base_idx)
                updated_comps.add(id(c_comp))
                next_frontier.append((cand_idx, next_far_px, grow_sign))
            frontier = next_frontier

        for b_idx in chained_bases:
            b_comp, b_row = entries[b_idx]
            if not b_row.get('stacked'):
                b_row.update(stacked=True, measurement_kind='segment_delta', value=b_row['segment_delta'])
                updated_comps.add(id(b_comp))

    for comp in components:
        if id(comp) in updated_comps:
            rows = comp.get('rows', [])
            valid_cnt = sum(bool(r.get('measurement_valid')) for r in rows)
            comp['measurement_valid_count'] = valid_cnt
            comp['status'] = 'measured' if valid_cnt else 'held'


def _attach_bar_endpoint_evidence(rows,children,component,system,calibrations,*,bar_tip_overrides=None):
    """Calibrate the two observed caps. Their native order carries no baseline/value role."""
    horizontal = component['orientation'] == 'horizontal'
    dimension = 0 if horizontal else 1
    value_cal = calibrations.get(system.get('x_axis_id' if horizontal else 'y_axis_id'))
    if rows and len(rows) != len(children):
        raise ValueError('bar_row_child_inventory_mismatch')
    for row, child in zip(rows, children):
        bbox = child.get('bbox')
        if bbox is None or row.get('rect_px') is None or list(bbox) != list(row['rect_px']):
            raise ValueError('bar_row_geometry_mismatch')
        ends = [child['end_a'], child['end_b']]
        row.update(child_id=child['child_id'], mask_keys=_child_mask_keys(child),
                   end_a_mask_center=ends[0], end_b_mask_center=ends[1],
                   end_a_value=None, end_b_value=None, baseline=None, start=None, end=None,
                   value=None, segment_delta=None, baseline_evidence='unresolved', measurement_valid=False,
                   coverage_status=child.get('coverage_status', 'measured'))
        if row['coverage_status'] == 'held':
            row['coverage_reason'] = child['coverage_reason']
        if row.get('category') is None and row.get('numeric_category_position') is None:
            row['category_status'] = 'unreadable'
        values = [map_pixel(value_cal, point[dimension]) if point is not None else None for point in ends]
        row['end_a_value'], row['end_b_value'] = values
        if child.get('method') == 'native_bar_body_endpoints':
            row['endpoint_method'] = child['method']
            row['endpoint_observation'] = child['endpoint_observation']
            if row['coverage_status'] == 'held':
                row.update(endpoint_span_px=None, endpoint_span_value=None, endpoint_status=row['coverage_reason'])
                continue
            row['endpoint_span_px'] = abs(ends[1][dimension]-ends[0][dimension]) if None not in ends else None
            row['endpoint_span_value'] = (abs(values[1]-values[0])
                                          if all(isinstance(v,(int,float)) for v in values) else None)
        if None in ends:
            row['endpoint_status'] = 'missing_endpoint_mask'
            continue
        tip = (bar_tip_overrides or {}).get(child['child_id'])
        if tip is not None and isinstance(tip.get('value'), (int, float)) and math.isfinite(tip['value']):
            val = float(tip['value'])
            row.update(
                start=0.0, end=val, baseline=0.0, segment_delta=val, value=val,
                measurement_valid=True,
                measurement_basis='bar_value_label_vlm',
                baseline_evidence='bar_value_label_observed',
                bar_tip_evidence=dict(tip),
                measurement_kind='bar_value',
                endpoint_status='measured_from_bar_value_label',
            )
            continue
        if not all(isinstance(v, (int, float)) for v in values):
            row['endpoint_status'] = 'uncalibrated_endpoint'
            continue
        # Only one measured cap at the calibrated zero can establish the two roles.
        slope = abs(value_cal['slope']) if value_cal['kind'] == 'linear' else None
        zero_ends = ([i for i, v in enumerate(values) if abs(v) <= 2.5 * slope]
                     if slope is not None else [])
        if len(zero_ends) == 0 and slope is not None:
            # Spine stroke thickness and stride-2 bar borders can sit 2.5-5.5 px from calibrated
            # zero on tall bars; accept only when the near cap is within 5.5 px and the far cap
            # is unambiguously away from zero (>= max(8 px, 4 * near)).
            near = 0 if abs(values[0]) <= abs(values[1]) else 1
            far = 1 - near
            if abs(values[near]) <= 5.5 * slope and abs(values[far]) >= max(8.0 * slope, 4.0 * abs(values[near])):
                zero_ends = [near]
        if len(zero_ends) != 1:
            row['endpoint_status'] = 'bar_endpoint_roles_unresolved'
            continue
        zero = zero_ends[0]
        base, end = values[zero], values[1 - zero]
        stacked = component.get('arrangement') in {'stacked', 'grouped_stacked'}
        row.update(start=base, end=end, baseline=base, segment_delta=end-base,
                   value=end-base if stacked else end, measurement_valid=True,
                   baseline_evidence='unique_calibrated_zero_cap', baseline_cap=('end_a', 'end_b')[zero],
                   measurement_kind='segment_delta' if stacked else 'bar_value',
                   endpoint_status='measured_from_raster')
