"""Component-local publication adapted from the current figure2data policy.

Completion describes the predicted inventory, not source-image coverage.
Identity contradictions and ambiguous scale annotations block only the
components they can affect; no GT is consulted.
"""
from copy import deepcopy
from scr.cv_measure.geometry.support import compact_support, support_overlap

from .contracts.masks import NO_LEGEND_SYMBOL, measurement_mask_keys


def physical_exclusions(scope):
    """Only removal from the observed view can truncate observed data.

    Predictions in right/bottom model padding have no source-image pixels.
    Keep them as model diagnostics, separate from actual inset/scope removal.
    Unknown/unstaged evidence remains conservative.
    """
    scope=scope or {};counts={};padding={}
    for stage in scope.get('stages') or [scope]:
        destination=padding if stage.get('method')=='padding_inverse.v1' else counts
        for key,value in stage.get('removed_support_pixels',{}).items():
            destination[key]=destination.get(key,0)+value
    return counts,padding


BAR_CATEGORY_OVERLAP_IOU = .1
BAR_CATEGORY_OVERLAP_MIN_SPAN = 2


def _bar_category_slots(component,systems):
    """Already measured category slots, including held rows; no label guessing."""
    system=systems.get(component.get('coordinate_id'),{});slots=set()
    for row in component.get('rows',[]):
        index=row.get('category_index');orientation=row.get('orientation')
        if type(index) is not int or orientation not in ('horizontal','vertical'):continue
        axis=system.get('y_axis_id' if orientation=='horizontal' else 'x_axis_id')
        if axis is not None:slots.add((axis,index))
    return slots


def publish(measurement, semantic, associations, *, scope, masks, axis_inventory, coordinate_evidence):
    """Publish one measurement. All four evidence inputs are mandatory.

    They are keyword-only and required because each one gates a blocking check
    (physical scope truncation, mask overlap, nested-frame conflict, axis-slot
    binding). A default would silently downgrade a gate. Omitting one (None) is
    a caller bug and raises; an empty-but-present value is a legitimate "this
    run has no such evidence" and every such gate is listed in
    gate_coverage.not_assessed of the published result.
    """
    from .contracts.bindings import Association, IDENTITY_FIELDS, allowed_identities
    from scr.cv_measure.api import semantic_issue_scopes, issues_for_component, component_coordinate_conflicts
    from .frame_scope import physical_frames, component_frame_conflicts
    result = deepcopy(measurement)
    declared = {c['component_id']:s['series_id'] for s in semantic['legend']['series'] for c in s['components']}
    entries = {e['entry_id']:e for e in semantic['legend']['entries']}
    allowed = {kind:{tuple(x[k] for k in IDENTITY_FIELDS) for x in allowed_identities(semantic,kind)}
               for kind in ('curve','scatter','bar')}
    by_target = {}
    for raw in associations:
        association=Association.model_validate(raw).model_dump()
        by_target.setdefault(association['target_id'],[]).append(association)
    issue_scopes=semantic_issue_scopes(semantic)
    coordinate_conflicts=component_coordinate_conflicts(associations,semantic)
    result['semantic_issues']=deepcopy(issue_scopes)
    result['coordinate_conflicts']=list(coordinate_conflicts.values())
    scoped,padding = physical_exclusions(scope)
    result['scope_audit']=dict(observed_view_removed_support_pixels=scoped,
        model_padding_removed_support_pixels=padding)
    masks={key:compact_support(mask) for key,mask in (masks or {}).items()}
    frames=physical_frames(axis_inventory or [])
    result['physical_frame_audit']=dict(method='nested_axis_mask_frames.v1',frames=frames,
        inventory_available=axis_inventory is not None,
        assessment='not_assessed' if not axis_inventory else 'assessed')
    gates=dict(scope=bool(scope),masks=bool(masks),axis_inventory=bool(axis_inventory),
        coordinate_evidence=bool(coordinate_evidence))
    result['gate_coverage']=dict(**gates,
        not_assessed=sorted(name for name,available in gates.items() if not available),
        method='presence_of_caller_evidence; an empty input means this run has no such evidence')
    if coordinate_evidence is None or axis_inventory is None:
        # Omitted evidence is a caller bug: the nested-frame gate would return
        # "no conflict" for every component, i.e. fail open. Empty-but-present
        # evidence is legitimate (a view with no axis Masks) and is recorded in
        # gate_coverage.not_assessed instead of being silently assumed.
        raise ValueError('frame_gate_requires_coordinate_evidence_and_axis_inventory')
    components = result.get('components',[])
    systems={system['coordinate_id']:system for system in semantic['coordinate']['systems']}
    bar_slots={id(component):_bar_category_slots(component,systems) for component in components if component.get('kind')=='bar'}
    for component in components:
        cid,sid = component.get('component_id'),component.get('series_id')
        reasons = list(component.get('release_reasons',[]))
        affected=issues_for_component(component,semantic,issue_scopes)
        if affected:
            component['semantic_issues']=affected
            reasons.extend(issue['code'] for issue in affected)
        conflict=coordinate_conflicts.get((cid,component.get('subseries_id')))
        if conflict:
            component['coordinate_conflict']=deepcopy(conflict)
            reasons.append('component_coordinate_conflict')
        reasons.extend(e['code'] for e in component.get('diagnostics',[]) if e.get('blocking',True))
        child_ids=component.get('child_ids',[])
        targets=component.get('target_ids',[])
        children=component.get('geometry',{}).get('children',[])
        if (not child_ids or len(set(child_ids))!=len(child_ids) or set(targets)!=set(child_ids)
                or [c['child_id'] for c in children]!=child_ids):
            reasons.append('visual_semantic_identity_unresolved')
        selected={}
        children_by_id={child['child_id']:child for child in children}
        for target in targets:
            matches=by_target.get(target,[])
            association=matches[0] if len(matches)==1 else None
            if (association is None or association['status']!='resolved'
                    or association['child_id'] not in child_ids
                    or any(association[k]!=component.get(k) for k in ('group_id','kind','series_id','component_id','subseries_id','coordinate_id'))
                    or tuple(association[k] for k in IDENTITY_FIELDS) not in allowed.get(component.get('kind'),set())):
                reasons.append('visual_semantic_identity_unresolved');continue
            entry=entries[association['entry_id']]
            if entry['text'] is None:reasons.append('legend_entry_text_unresolved')
            selected[target]=association
        for row in component.get('rows',[]):
            association=selected.get(row.get('target_id'))
            if (association is None or row.get('child_id')!=association['child_id']
                    or row.get('group_id')!=association['group_id']
                    or any(row.get(k)!=association[k] for k in IDENTITY_FIELDS)):
                reasons.append('row_child_identity_conflict')
            else:row['legend_text']=entries[association['entry_id']]['text']
            child=children_by_id.get(row.get('child_id'))
            if child is not None:
                row_keys=set(measurement_mask_keys(child))
                if set(row.get('mask_keys',[]))!=row_keys:reasons.append('row_child_mask_inventory_conflict')
        if cid is not None and declared.get(cid)!=sid:reasons.append('component_series_binding_conflict')
        # Keys belong to exact instance children; group names are opaque and may
        # contain dots, so a string-prefix test would truncate unrelated groups.
        keys = component.get('mask_keys',[])
        expected_keys={key for c in children for key in measurement_mask_keys(c)}
        if set(keys)!=expected_keys:reasons.append('component_child_mask_inventory_conflict')
        roi_keys = {c['mask_key'] for c in children if c.get('method') == 'native_bar_body_endpoints'}
        if any(scoped.get(key,0) for key in roi_keys):reasons.append('bar_coarse_roi_clipped')
        if any(scoped.get(key,0) for key in set(keys)-roi_keys):reasons.append('physical_scope_truncated_instance')
        frame_conflicts=component_frame_conflicts(component,masks.get(component.get('instance_id')),
            semantic,coordinate_evidence,frames)
        if frame_conflicts:
            component['physical_frame_conflicts']=frame_conflicts
            reasons.extend(conflict['code'] for conflict in frame_conflicts)
        required = {aid for aid,cal in component.get('calibrations',{}).items() if cal['required']}
        for annotation in semantic['coordinate'].get('unassigned_annotations',[]):
            candidates = set(annotation.get('candidate_axis_ids',[]))
            if not candidates or candidates & required:reasons.append('unassigned_axis_annotation')
        component['release_reasons'] = list(dict.fromkeys(reasons))
    for n,left in enumerate(components):
        a = masks.get(left.get('instance_id'))
        if a is None:continue
        for right in components[n+1:]:
            if left.get('kind')!=right.get('kind') or left.get('coordinate_id')!=right.get('coordinate_id'):continue
            b = masks.get(right.get('instance_id'))
            if b is None or a.shape!=b.shape:continue
            overlap_evidence = support_overlap(a,b)
            overlap = overlap_evidence['iou']
            if overlap>=.9:
                for current,peer in ((left,right),(right,left)):
                    current['release_reasons'].append('component_mask_identity_overlap')
                    current.setdefault('identity_conflicts',[]).append(dict(peer_instance_id=peer.get('instance_id'),mask_iou=overlap))
            if (left.get('kind')!='bar' or not left.get('series_id')
                    or left['series_id']!=right.get('series_id')):continue
            shared_categories=bar_slots[id(left)]&bar_slots[id(right)]
            intersection_bbox=overlap_evidence['intersection_bbox']
            if not shared_categories or intersection_bbox is None or overlap<=BAR_CATEGORY_OVERLAP_IOU:continue
            x0,y0,x1,y1=intersection_bbox
            if min(x1-x0,y1-y0)<BAR_CATEGORY_OVERLAP_MIN_SPAN:continue
            # Independent children may share a series/category, but materially
            # overlapping bodies cannot both establish distinct bar values.
            # Held peers participate: a prior hold does not resolve the overlap.
            for current,peer in ((left,right),(right,left)):
                code='bar_same_series_category_mask_overlap'
                current['release_reasons'].append(code)
                current.setdefault('identity_conflicts',[]).append(dict(code=code,
                    peer_instance_id=peer.get('instance_id'),peer_child_ids=peer.get('child_ids',[]),
                    series_id=current['series_id'],coordinate_id=current['coordinate_id'],
                    shared_categories=[dict(axis_id=axis,category_index=index) for axis,index in sorted(shared_categories)],
                    mask_iou=overlap,intersection_support_pixels=overlap_evidence['intersection'],
                    union_support_pixels=overlap_evidence['union'],intersection_bbox_xyxy=list(intersection_bbox),
                    intersection_span_pixels=dict(x=x1-x0,y=y1-y0),
                    iou_threshold=BAR_CATEGORY_OVERLAP_IOU,iou_comparison='>',
                    minimum_intersection_span_pixels=BAR_CATEGORY_OVERLAP_MIN_SPAN,
                    support_policy='nonzero_geometry; shared_single_pixel_boundary_excluded'))
    structural={'component_coordinate_conflict','visual_semantic_identity_unresolved','row_child_identity_conflict',
                'row_child_mask_inventory_conflict','component_series_binding_conflict','component_child_mask_inventory_conflict'}
    dual_axis_unassigned = any(
        it.get('note') == 'dual_axis_secondary_unassigned'
        for it in semantic['coordinate'].get('issues', [])
    )
    for component in components:
        # Keep all finite native-child measurements for independent GT scoring.
        # Clipping, overlap and uncertain text describe risk; none changes which
        # physical child supplied its measured coordinates.
        checks=list(component['release_reasons'])
        if dual_axis_unassigned:
            checks.append('dual_axis_secondary_unassigned')
        component['quality_warnings']=list(dict.fromkeys(component.get('quality_warnings',[])+
                                                        [r for r in checks if r not in structural]))
        component['release_reasons']=[r for r in checks if r in structural]
        reasons = component['release_reasons']
        rows = component.get('rows',[])
        for row in rows:row['released'] = bool(row.get('measurement_valid',False)) and not reasons
        count = sum(r['released'] for r in rows)
        if not count and not reasons:reasons.append(component.get('reason','no_publishable_measurements'))
        component.update(released_count=count,candidate_count=len(rows),
            status='released' if count else 'held',release_reasons=list(dict.fromkeys(reasons)),
            coverage_status='unknown',quality_assessment=dict(status='not_evaluated',
                scope='source_image_recovery',reason='no_ground_truth_coverage_evaluation'),
            prediction_inventory_status='complete' if count and count==len(rows) and not component.get('unmeasured_child_ids') else 'partial' if count else 'none')
    result['candidate_count'] = sum(c['candidate_count'] for c in components)
    result['released_count'] = sum(c['released_count'] for c in components)
    result['parents']=_parent_outcomes(result.get('parent_inventory',[]),components)
    observed = {c.get('component_id') for c in components if c.get('component_id')}
    legend_block = semantic['legend']
    legend_entries = legend_block.get('entries', [])
    legend_issues = legend_block.get('issues', [])
    single_series_no_legend = (
        not legend_block['complete']
        and len(legend_entries) == 1
        and legend_entries[0].get('text') is None
        and bool(legend_issues)
        and all(issue.get('note') == NO_LEGEND_SYMBOL for issue in legend_issues)
    )
    legend_complete = bool(legend_block['complete'] or single_series_no_legend)
    complete = bool(declared) and observed==set(declared) and all(c['prediction_inventory_status']=='complete' for c in components)
    complete &= semantic['chart_type']['complete'] and legend_complete and semantic['coordinate']['complete']
    result.update(status='complete' if complete else 'partial' if result['released_count'] else 'held',
        publication_policy='f2d-computable-child-estimates.v4',
        legend_completeness_policy='single_series_no_legend_exempt.v1' if single_series_no_legend else 'strict_semantic_legend_complete',
        missing_components=sorted(set(declared)-observed),
        coverage_status='unknown',quality_assessment=dict(status='not_evaluated',
            scope='source_image_recovery',reason='no_ground_truth_coverage_evaluation'),
        prediction_inventory_status='complete' if complete else 'partial' if result['released_count'] else 'none')
    result['reliability_summary'] = _compute_reliability_summary(result, components)
    return result


def _compute_reliability_summary(result, components):
    """M1: Zero-GT normalized chart uncertainty U_chart in [0, 1] invariant to child/point cardinality."""
    status = str(result.get('status') or 'held')
    cand_cnt = int(result.get('candidate_count') or 0)
    rel_cnt = int(result.get('released_count') or 0)
    is_held = 1.0 if (status == 'held' or rel_cnt <= 0) else 0.0
    is_partial = 1.0 if status == 'partial' else 0.0
    unreleased_row_frac = (1.0 - float(rel_cnt) / float(cand_cnt)) if cand_cnt > 0 else 1.0

    # Metrology axis uncertainty: fit residual + degrees-of-freedom penalty (<=2 ticks = 0 DoF, ignored slots).
    residuals, dofs = [], []
    seen_cals = set()
    for aid, cal in (result.get('calibrations') or {}).items():
        if isinstance(cal, dict) and cal.get('status') == 'valid' and cal.get('kind') in ('linear', 'log'):
            seen_cals.add(aid)
            r = cal.get('normalized_max_residual')
            if isinstance(r, (int, float)) and r >= 0:
                residuals.append(min(1.0, float(r) / 0.015))
            anc = int(cal.get('anchor_count') or 0)
            ign = int(cal.get('ignored_slot_count') or 0)
            dofs.append(min(1.0, (1.0 if anc <= 2 else (0.35 if anc == 3 else 0.0)) + min(0.5, 0.25 * ign)))

    req_total, req_valid = 0, 0
    parent_scores = []
    unique_warnings = set()
    for comp in components:
        for aid, cal in (comp.get('calibrations') or {}).items():
            if isinstance(cal, dict):
                req_total += 1
                if cal.get('status') == 'valid':
                    req_valid += 1
                    if aid not in seen_cals and cal.get('kind') in ('linear', 'log'):
                        seen_cals.add(aid)
                        r = cal.get('normalized_max_residual')
                        if isinstance(r, (int, float)) and r >= 0:
                            residuals.append(min(1.0, float(r) / 0.015))
                        anc = int(cal.get('anchor_count') or 0)
                        ign = int(cal.get('ignored_slot_count') or 0)
                        dofs.append(min(1.0, (1.0 if anc <= 2 else (0.35 if anc == 3 else 0.0)) + min(0.5, 0.25 * ign)))
        geom = comp.get('geometry') or {}
        score = geom.get('entry_score')
        if not isinstance(score, (int, float)):
            score = geom.get('confidence')
        if isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0:
            parent_scores.append(float(score))
        for w in comp.get('quality_warnings') or []:
            if isinstance(w, str):
                unique_warnings.add(w)

    mean_axis_resid = (sum(residuals) / len(residuals)) if residuals else 0.5
    mean_axis_dof = (sum(dofs) / len(dofs)) if dofs else 0.5
    cal_axis_frac = (float(req_valid) / float(req_total)) if req_total else 0.0
    mean_parent_conf = (sum(parent_scores) / len(parent_scores)) if parent_scores else 0.5
    unique_warn_rate = min(1.0, float(len(unique_warnings)) / float(len(components) + 1))

    uncertainty = (
        0.35 * is_held
        + 0.25 * is_partial
        + 0.12 * unreleased_row_frac
        + 0.08 * (1.0 - cal_axis_frac)
        + 0.08 * (0.5 * mean_axis_resid + 0.5 * mean_axis_dof)
        + 0.06 * (1.0 - mean_parent_conf)
        + 0.06 * unique_warn_rate
    )
    uncertainty = max(0.0, min(1.0, float(uncertainty)))
    return dict(
        formula='f2d-normalized-chart-uncertainty.v2',
        uncertainty=round(uncertainty, 6),
        confidence=round(1.0 - uncertainty, 6),
        components=dict(
            is_held=is_held,
            is_partial=is_partial,
            unreleased_row_fraction=round(unreleased_row_frac, 6),
            mean_axis_residual_norm=round(mean_axis_resid, 6),
            mean_axis_dof_penalty=round(mean_axis_dof, 6),
            calibrated_axis_fraction=round(cal_axis_frac, 6),
            mean_parent_confidence=round(mean_parent_conf, 6),
            unique_warning_rate=round(unique_warn_rate, 6),
            unique_warning_count=len(unique_warnings),
            component_count=len(components),
        ),
    )

def _parent_outcomes(inventory, components):
    parents=[]
    by_group={}
    for component in components:
        by_group.setdefault(component['group_id'],[]).append(component)
    for raw in inventory:
        parent=dict(raw,group_id=raw['parent_id'])
        outcomes=[]
        for item in by_group.get(parent['parent_id'],[]):
            for child in item['child_ids']:
                rows=[r for r in item['rows'] if r.get('child_id')==child]
                measured=sum(bool(r.get('released')) for r in rows)
                outcomes.append(dict(child_id=child,candidate_count=len(rows),measured_count=measured,
                    status='numeric' if measured else 'pixel_only' if item['geometry']['children'][0]['foreground_pixels'] else 'empty_mask',
                    reasons=item['release_reasons'],warnings=item.get('quality_warnings',[])))
        attempted=[c['child_id'] for c in outcomes]
        if sorted(attempted)!=sorted(parent['input_child_ids']) or len(set(attempted))!=len(attempted):
            raise ValueError('native_parent_child_inventory_changed_during_measurement')
        numeric=[c['child_id'] for c in outcomes if c['measured_count']]
        complete=bool(attempted) and all(c['measured_count'] and c['measured_count']==c['candidate_count'] for c in outcomes)
        parent.update(attempted_child_ids=attempted,numeric_child_ids=numeric,child_outcomes=outcomes,
                      candidate_count=sum(c['candidate_count'] for c in outcomes),
                      measured_count=sum(c['measured_count'] for c in outcomes),
                      status='complete' if complete else 'partial' if numeric else 'unmeasured' if attempted else 'empty')
        parents.append(parent)
    return parents
