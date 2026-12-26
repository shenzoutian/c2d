"""Post-inference geometry/count evaluation, with role-separated GT access.

No prediction is produced or repaired here. Arbitrary model/GT series IDs are
never compared. Native categorical coordinates are converted to category units for eligible mixed panels.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from .parent_quality import parent_quality, summarize_quality
from scr.route.datasets import dataset_role, load_inputs, public_manifest, read_evaluation_targets, sealed_target_index


VERSION = 'f2d-post-inference-evaluation.v1'


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        return None
    a, b, c, d = value
    return list(value) if 0 <= a < c <= 1 and 0 <= b < d <= 1 else None


def _iou(left, right):
    if left is None or right is None:
        return 0.
    overlap = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(0, min(left[3], right[3]) - max(left[1], right[1]))
    union = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1]) - overlap
    return overlap / union if union else 0.


def _matches(predicted, target, threshold):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not predicted or not target:
        return []
    matrix = np.array([[_iou(p, t) for t in target] for p in predicted])
    # First maximize the number above threshold, then their localization IoU.
    # A plain maximum-sum IoU assignment can discard a valid second match.
    objective = (matrix >= threshold) * (min(matrix.shape) + 1 + matrix)
    pi, ti = linear_sum_assignment(-objective)
    return [(int(p), int(t), float(matrix[p, t])) for p, t in zip(pi, ti) if matrix[p, t] >= threshold]


def _chart_types(view):
    body = view.get('chart_type', {})
    body = body.get('chart_type', body)
    if not body:
        body = view.get('semantic', {}).get('chart_type', {})
    if not body or not body.get('complete'):
        # An absent or explicitly incomplete family reading is unknown, not an
        # observed empty inventory: it leaves the family metric's denominator.
        return None
    # Only curve/scatter/bar are measured; other families are recorded verbatim
    # and are never renamed into a family this pipeline could have produced.
    return sorted(set(body.get('types', [])) | {v.lower() for v in body.get('other_types', [])})


def _whole_source_transform(view):
    """Accept identity or an explicitly invertible full-image letterbox transform."""
    import numpy as np
    inverse=np.asarray(view.get('crop_to_source'),dtype=float)
    if inverse.shape!=(3,3) or not np.isfinite(inverse).all():return False
    if np.allclose(inverse,np.eye(3)):return True
    forward=np.asarray(view.get('source_to_view'),dtype=float)
    content=view.get('content_box');shape=view.get('source_size_hw')
    if forward.shape!=(3,3) or not isinstance(content,list) or len(content)!=4 or not isinstance(shape,list) or len(shape)!=2:return False
    if not np.isfinite(forward).all() or not np.allclose(inverse@forward,np.eye(3)):return False
    if not np.allclose(forward[2],[0,0,1]) or not np.allclose(forward[[0,1],[1,0]],0) or np.any(forward[[0,1],[0,1]]<=0):return False
    h,w=shape;left,top,right,bottom=content
    return bool(np.allclose(forward@[-.5,-.5,1],[left-.5,top-.5,1])
                and np.allclose(forward@[w-.5,h-.5,1],[right-.5,bottom-.5,1]))


def _predicted_panels(prediction):
    result = []
    for number, entry in enumerate(prediction.get('views', [])):
        view = entry.get('view', {})
        crop = None
        shape, box = view.get('source_size_hw'), view.get('crop_bbox')
        if (isinstance(shape, list) and len(shape) == 2 and all(isinstance(v, int) and v > 0 for v in shape)
                and isinstance(box, list) and len(box) == 4):
            h, w = shape
            try:
                crop = _box([box[0] / w, box[1] / h, box[2] / w, box[3] / h])
            except (TypeError, ZeroDivisionError):
                pass
        branches=entry.get('branches',[])
        semantic_ids=set();has_semantic=False
        for branch in branches or [dict(branch='mask',semantic=entry.get('semantic'))]:
            semantic=branch.get('semantic')
            if not semantic:continue
            inventory=semantic.get('legend',{}).get('series') if branch.get('branch')=='mask' else semantic.get('series')
            if inventory is not None:
                has_semantic=True
                semantic_ids.update((branch.get('branch'),s['series_id']) for s in inventory)
        components = entry.get('measurement', {}).get('components', [])
        released_ids = {(item.get('branch','mask'),item.get('series_id')) for item in components
                        if item.get('series_id') is not None and any(row.get('released') is True for row in item.get('rows', []))}
        result.append(dict(view_id=entry.get('view_id', view.get('view_id', str(number))),
            whole_source=(view.get('view_origin')=='single_full_image' and isinstance(shape,list)
                and box==[0,0,shape[1],shape[0]] and _whole_source_transform(view)),
            detection_bbox=_box(view.get('detection_bbox')), crop_bbox=crop,
            parent_view_id=view.get('parent_view_id'), chart_types=_chart_types(entry),
            semantic_series_count=len(semantic_ids) if has_semantic else None,
            released_series_count=len(released_ids),
            predicted_visual_group_count=len({(c.get('branch','mask'),c.get('group_id')) for c in components if c.get('group_id') is not None}),
            status=entry.get('status')))
    ids = [p['view_id'] for p in result]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate_predicted_view_identity')
    return result


def _native_targets(documents):
    oracle, consumer = documents['oracle'], documents['consumer_view']
    parents = {r['region_id']: r.get('parent_region_id') for r in consumer['regions']}
    panels = []
    for panel in oracle['panels']:
        box = _box(panel.get('tight_bbox_norm'))
        if box is None:
            raise ValueError('native_GT_tight_bbox_invalid')
        panels.append(dict(region_id=panel['region_id'], parent_region_id=parents.get(panel['region_id']),
            bbox=box, chart_types=sorted({s['family'] for s in panel['series']}),
            series_count=len(panel['series'])))
    if len({p['region_id'] for p in panels}) != len(panels):
        raise ValueError('duplicate_GT_region_identity')
    return panels


def _calibration_quality(prediction, oracle, matches):
    """Independent oracle mapping check, not a series/value recovery metric.

    The oracle affine is bottom-left Matplotlib display coordinates; model
    pixels are top-left crop coordinates. Compare over the entire plot span,
    including offsets, with no correction to stored predictions.
    """
    import numpy as np
    panels={p['region_id']:p for p in oracle['panels']}
    views={v['view_id']:v for v in prediction.get('views',[])}
    total=sum(p.get('axis_scales',{}).get(d)=='linear' and not p.get('axis_categories',{}).get(d)
              for p in oracle['panels'] for d in ('x','y'))
    rows=[]
    for match in matches:
        panel=panels[match['target_region_id']];view=views[match['predicted_view_id']]
        measurements=[b['measurement'] for b in view.get('branches',[]) if b.get('measurement')]
        if not measurements:measurements=[view.get('measurement',{})]
        for measurement in measurements:
            for aid,cal in measurement.get('calibrations',{}).items():
                raw=cal.get('raw',{});dimension=raw.get('dimension')
                row=dict(view_id=view['view_id'],axis_id=aid,dimension=dimension,status='not_assessed',calibration_status=cal.get('status'))
                rows.append(row)
                if cal.get('status')!='valid' or cal.get('kind')!='linear':
                    row['reason']=cal.get('reason') or 'not_a_valid_linear_numeric_axis';continue
                if dimension not in ('x','y') or panel.get('axis_scales',{}).get(dimension)!='linear' or panel.get('axis_categories',{}).get(dimension):
                    row['reason']='oracle_axis_not_linear_numeric';continue
                if raw.get('side') not in ('left','bottom'):
                    row['reason']='secondary_axis_correspondence_not_established';continue
                affine=np.asarray(panel.get('data_to_pixel_affine'),dtype=float)
                transform=np.asarray(view.get('view',{}).get('crop_to_source'),dtype=float)
                if affine.shape!=(3,3) or transform.shape!=(3,3) or not np.allclose(transform[[0,1],[1,0]],0) or np.any(transform[[0,1],[0,1]]<=0) or not np.allclose(affine[[0,1],[1,0]],0):
                    row['reason']='unsupported_or_missing_coordinate_transform';continue
                idx=0 if dimension=='x' else 1
                limits=panel['axis_limits'][dimension];span=abs(limits[1]-limits[0])
                if span<=0 or affine[idx,idx]==0:row['reason']='degenerate_oracle_axis';continue
                truth=np.linspace(limits[0],limits[1],17)
                source_pixel=affine[idx,idx]*truth+affine[idx,2]
                if dimension=='y':source_pixel=oracle['image']['height']-source_pixel
                local_pixel=(source_pixel-transform[idx,2])/transform[idx,idx]
                observed=cal['slope']*local_pixel+cal['intercept']
                errors=(observed-truth)/span
                expected_sign=math.copysign(1,affine[idx,idx])*(1 if dimension=='x' else -1)
                row.update(status='evaluated',probe_count=17,rmse_fraction_axis_range=float(np.sqrt(np.mean(errors**2))),
                    max_abs_fraction_axis_range=float(np.max(np.abs(errors))),
                    direction_correct=bool(cal['slope']*expected_sign>0),
                    within_one_percent=bool(np.max(np.abs(errors))<=.01),
                    probes=[dict(local_pixel=float(p),oracle_value=float(t),predicted_value=float(o)) for p,t,o in zip(local_pixel,truth,observed)])
    assessed=[r for r in rows if r['status']=='evaluated']
    return dict(status='evaluated' if assessed else 'not_assessed',target_linear_numeric_axes=total,
        assessed_axes=len(assessed),direction_correct_axes=sum(r['direction_correct'] for r in assessed),
        within_one_percent_axes=sum(r['within_one_percent'] for r in assessed),
        assessed_fraction_all_GT=_ratio(len(assessed),total),
        mean_axis_rmse_fraction_range=_ratio(sum(r['rmse_fraction_axis_range'] for r in assessed),len(assessed)),
        axes=rows,definition='17 fixed probes across oracle linear axis limits; source top-left = (display x, image height - display y); crop translation inverted. Conditional calibration accuracy only, not series identity or data recovery; missing/held axes remain in all-GT denominator.')


def _native_category_centers(panel, dimension):
    """Read native category locations from oracle bar coordinates."""
    orientation = 'vertical' if dimension == 'x' else 'horizontal'
    return sorted({float(v) for series in panel['series']
                   if series['family'] == 'bar' and series.get('bar_orientation') == orientation
                   for v in series[dimension]})


def _category_unit_quality(prediction, oracle, matches):
    """Derive categorical x targets after inference, using only native oracle anchors."""
    import numpy as np
    from scr.cv_measure.calibration.numeric import map_pixel

    views = {v['view_id']: v for v in prediction.get('views', [])}
    matched = {m['target_region_id']: views[m['predicted_view_id']] for m in matches}
    panels = []
    for panel in oracle['panels']:
        categories = panel.get('axis_categories', {}).get('x')
        series = panel.get('series', [])
        continuous = [s for s in series if s['family'] in ('curve', 'scatter')]
        bars = [s for s in series if s['family'] == 'bar' and s.get('bar_orientation') == 'vertical']
        if not categories or not continuous or not bars:
            continue
        row = dict(region_id=panel['region_id'], status='not_assessed')
        panels.append(row)
        native = _native_category_centers(panel, 'x')
        affine = np.asarray(panel.get('data_to_pixel_affine'), dtype=float)
        if (len(native) != len(categories) or len(native) < 2 or not np.isfinite(native).all()
                or affine.shape != (3, 3) or not np.isfinite(affine).all()
                or affine[0, 0] == 0 or affine[0, 1] != 0):
            row['reason'] = 'oracle_category_centers_unresolved'
            continue
        native = np.asarray(native)
        index = np.arange(len(native))
        if affine[0, 0] < 0:
            index = index[::-1]
        source_x = affine[0, 0] * native + affine[0, 2]
        anchors = [dict(category=label, native_x=float(x), source_pixel_x=float(px), index=int(i))
                   for label, x, px, i in zip(categories, native, source_x, index)]
        row['anchors'] = sorted(anchors, key=lambda a: a['index'])
        # Preserve fractional locations and extend the nearest end segment.
        # Native x is often 1-based; using it directly shifts every target.
        converted = []
        for s in continuous:
            x = np.asarray(s['x'], dtype=float)
            left = np.searchsorted(native, x, side='right').clip(1, len(native) - 1) - 1
            unit_x = index[left] + (x-native[left]) * (index[left+1]-index[left]) / (native[left+1]-native[left])
            converted.append(dict(series_id=s.get('series_id'), family=s['family'], x=unit_x.tolist()))
        row['series_x_targets'] = converted
        labels = dict(zip(native, categories))
        row['bar_category_targets'] = [dict(series_id=b.get('series_id'), labels=[labels[x] for x in b['x']]) for b in bars]

        view = matched.get(panel['region_id'])
        if view is None:
            row['reason'] = 'unmatched_GT_panel'
            continue
        transform = np.asarray(view.get('view', {}).get('crop_to_source'), dtype=float)
        if (transform.shape != (3, 3) or not np.isfinite(transform).all()
                or transform[0, 0] <= 0 or transform[0, 1] != 0 or not np.allclose(transform[2], [0, 0, 1])):
            row['reason'] = 'unsupported_or_missing_coordinate_transform'
            continue
        local_x = (source_x - transform[0, 2]) / transform[0, 0]
        measurements = [b['measurement'] for b in view.get('branches', []) if b.get('measurement')]
        comparisons = []
        for measurement in measurements or [view.get('measurement', {})]:
            for component in measurement.get('components', []):
                if component.get('type') not in ('curve', 'scatter'):
                    continue
                for cal in component.get('calibrations', {}).values():
                    if not cal or cal.get('kind') != 'category_unit' or cal.get('status') != 'valid':
                        continue
                    raw = cal['raw']
                    if (raw['dimension'], raw['side']) != ('x', 'bottom'):
                        continue
                    values = [map_pixel(cal, float(px)) for px in local_x]
                    if any(v is None for v in values):
                        continue
                    comparisons.append(dict(component_id=component['component_id'], axis_id=cal['axis_id'],
                        predicted_indices_in_native_order=values, max_abs_category_units=float(np.max(np.abs(values - index)))))
        if comparisons:
            row.update(status='evaluated', comparisons=comparisons,
                       max_abs_category_units=max(c['max_abs_category_units'] for c in comparisons))
        else:
            row['reason'] = 'no_valid_mixed_category_x_calibration'
    assessed = [p for p in panels if p['status'] == 'evaluated']
    return dict(value_basis='category_index', origin='leftmost category = 0; adjacent categories differ by 1',
                target_panels=len(panels), assessed_panels=len(assessed), panels=panels)


def _native_sample(prediction, target, threshold, *, trace_dir=None):
    truth = _native_targets(target['documents'])
    prediction_errors = []
    try:
        predicted = _predicted_panels(prediction)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        # Invalid prediction evidence must not remove valid GT denominators.
        predicted = []
        prediction_errors.append(f'{type(exc).__name__}: {exc}')
    truth_boxes = [p['bbox'] for p in truth]
    routing = prediction.get('routing', {})
    detector_used = routing.get('detector_status') not in (None, 'skipped')
    detector_boxes = []
    receipt_status = 'not_applicable_bypassed'
    if detector_used:
        receipt_status = 'missing_receipt'
        receipt_path = Path(trace_dir) / 'panels' / 'crop_manifest.json' if trace_dir else None
        if receipt_path and receipt_path.is_file():
            try:
                receipt = json.loads(receipt_path.read_text(encoding='utf8'))
                if receipt['normalization']['source_sha256'] != prediction['source_sha256']:
                    raise ValueError('source_sha256_mismatch')
                boxes = [_box(item['bbox']) for item in receipt['detections']]
                if None in boxes:
                    raise ValueError('invalid_normalized_bbox')
                detector_boxes = boxes
                receipt_status = 'evaluated'
            except (ValueError, TypeError, KeyError, OSError) as exc:
                receipt_status = 'invalid_receipt'
                prediction_errors.append(f'detector_receipt: {exc}')
    detector_matches = _matches(detector_boxes, truth_boxes, threshold)
    detector_pairs = [dict(proposal_index=p, target_region_id=truth[t]['region_id'], iou=score)
                      for p, t, score in detector_matches]

    sources = {}
    for entry in prediction.get('views', []):
        view = entry.get('view', {})
        origin = view.get('view_origin', 'unattributed')
        source = view.get('panel_provenance', {}).get('method', origin)
        sources[entry.get('view_id', view.get('view_id'))] = source
    source_methods = [sources.get(panel['view_id'], 'unattributed') for panel in predicted]
    # The detector receipt is independent of the reconciled view box: a
    # supplemental Cartesian frame has no corresponding detector proposal.
    split_indices = [i for i, panel in enumerate(predicted) if detector_used
                     and panel['detection_bbox'] and source_methods[i] != 'unsplit_source_recovery']
    matches = [(split_indices[p], t, score) for p, t, score in
               _matches([predicted[i]['detection_bbox'] for i in split_indices], truth_boxes, threshold)]
    single_scope = False
    if len(predicted) == len(truth) == 1 and source_methods[0] in (
            'single_full_image', 'full_image_recovery', 'unsplit_source_recovery'):
        view = prediction['views'][0]['view']
        shape = view.get('source_size_hw')
        single_scope = (isinstance(shape, list) and len(shape) == 2
                        and view.get('crop_bbox') == [0, 0, shape[1], shape[0]]
                        and _whole_source_transform(view))
    if single_scope:
        matches = [(0, 0, None)]
    matched_indices = {p for p, _, _ in matches}
    panel_provenance = {method: dict(predicted=source_methods.count(method),
                            matched=sum(source_methods[p] == method for p in matched_indices))
                        for method in sorted(set(source_methods))}
    layout=prediction.get('layout_observation',{}).get('layout',{})
    expected_layout=('non_chart' if not truth else 'single' if len(truth)==1 else
                     'inset' if sum(p['parent_region_id'] is None for p in truth)==1 else 'subplot')
    layout_assessed=bool(layout.get('complete') and layout.get('layout_type')!='unknown')
    gt_to_pred = {truth[t]['region_id']: predicted[p]['view_id'] for p, t, _ in matches}
    matched = []
    for p, t, split_iou in matches:
        observed, expected = predicted[p], truth[t]
        expected_parent = expected['parent_region_id']
        expected_parent_view = gt_to_pred.get(expected_parent) if expected_parent is not None else None
        hierarchy_correct = (expected_parent is None or expected_parent_view is not None) and observed['parent_view_id'] == expected_parent_view
        # An unobserved family is unknown, not wrong: it leaves both numerator
        # and denominator of the family metric instead of scoring as a mismatch.
        family_observable = observed['chart_types'] is not None
        matched.append(dict(predicted_view_id=observed['view_id'], target_region_id=expected['region_id'],
            scope_method='whole_source_to_sole_GT_panel' if single_scope else 'reconciled_panel_IoU',
            panel_provenance=source_methods[p], split_iou=split_iou, crop_iou=_iou(observed['crop_bbox'], expected['bbox']) if observed['crop_bbox'] and not single_scope else None,
            target_chart_types=expected['chart_types'], predicted_chart_types=observed['chart_types'],
            chart_family_observable=family_observable,
            chart_family_exact=(observed['chart_types'] == expected['chart_types']) if family_observable else None,
            target_series_count=expected['series_count'], predicted_semantic_series_count=observed['semantic_series_count'],
            released_semantic_series_count=observed['released_series_count'],
            series_count_exact=observed['semantic_series_count'] == expected['series_count'],
            series_count_excess=max(0, (observed['semantic_series_count'] or 0) - expected['series_count']),
            released_series_count_capped=min(observed['released_series_count'], expected['series_count']),
            hierarchy_exact=bool(hierarchy_correct), status=observed['status']))
    counts = dict(target_panels=len(truth), predicted_panels=len(predicted), matched_panels=len(matches),
        detector_target_panels=len(truth) if detector_used else 0,
        detector_predicted_panels=len(detector_boxes), detector_matched_panels=len(detector_pairs),
        split_target_panels=len(truth) if detector_used else 0, split_predicted_panels=len(split_indices),
        split_matched_panels=sum(score is not None for _, _, score in matches),
        whole_source_matched_panels=int(single_scope),layout_assessed_samples=int(layout_assessed),
        layout_correct_samples=int(layout_assessed and layout['layout_type']==expected_layout),
        missed_panels=len(truth) - len(matches), extra_panels=len(predicted) - len(matches),
        chart_family_assessed_panels=sum(row['chart_family_observable'] for row in matched),
        chart_family_exact_panels=sum(row['chart_family_exact'] is True for row in matched),
        series_count_exact_panels=sum(row['series_count_exact'] for row in matched),
        hierarchy_exact_panels=sum(row['hierarchy_exact'] for row in matched),
        target_series_records=sum(p['series_count'] for p in truth),
        released_series_count_capped=sum(row['released_series_count_capped'] for row in matched))
    detection_sum = sum(pair['iou'] for pair in detector_pairs)
    crop_values = [row['crop_iou'] for row in matched if row['crop_iou'] is not None]
    return dict(status='evaluated', target_format='native-oracle', counts=counts,
        prediction_errors=prediction_errors,
        layout_quality=dict(expected=expected_layout,observed=layout.get('layout_type'),assessed=layout_assessed,
            correct=layout['layout_type']==expected_layout if layout_assessed else None),
        detector_assessment=receipt_status,
        detector_matching=dict(source='MatMM raw proposals before panel reconciliation',
            minimum_iou=threshold, matches=detector_pairs), panel_provenance=panel_provenance,
        metrics=dict(panel_precision=_ratio(counts['detector_matched_panels'],counts['detector_predicted_panels']),
            panel_recall=_ratio(counts['detector_matched_panels'],counts['detector_target_panels']),
            split_precision=_ratio(counts['split_matched_panels'], counts['split_predicted_panels']),
            split_recall=_ratio(counts['split_matched_panels'], counts['split_target_panels']),
            input_panel_scope_recall=_ratio(len(matches),len(truth)),
            detection_iou_matched_mean=_ratio(detection_sum, counts['detector_matched_panels']),
            detection_iou_all_GT_mean=_ratio(detection_sum, counts['detector_target_panels']),
            crop_iou_matched_mean=_ratio(sum(crop_values), len(crop_values)),
            chart_family_exact_assessed=_ratio(counts['chart_family_exact_panels'], counts['chart_family_assessed_panels']),
            chart_family_assessed_panels=counts['chart_family_assessed_panels'],
            series_count_exact_all_GT=_ratio(counts['series_count_exact_panels'], len(truth)),
            hierarchy_exact_all_GT=_ratio(counts['hierarchy_exact_panels'], len(truth)),
            released_series_count_fraction_capped=_ratio(counts['released_series_count_capped'], counts['target_series_records'])),
        matching=dict(method='whole_source_to_sole_GT_panel' if single_scope else 'maximum_cardinality_then_IoU', minimum_iou=None if single_scope else threshold,
            target_box='oracle.tight_bbox_norm_source_top_left', prediction_box='reconciled_panel_normalized_source_xyxy',
            crop_evaluation='same_panel_assignment_secondary_crop_bbox_IoU', matches=matched,
            unmatched_target_regions=[truth[t]['region_id'] for t in range(len(truth)) if t not in {q for _, q, _ in matches}],
            unmatched_predicted_views=[predicted[p]['view_id'] for p in range(len(predicted)) if p not in {q for q, _, _ in matches}]),
        count_policy='Count agreement/coverage only; no series identity correctness is implied. IDs never match across prediction and GT.',
        mask_quality=dict(status='not_evaluated', reason='amodal_GT_vs_visible_prediction_scope_requires_explicit_adapter'),
        numeric_quality=parent_quality(prediction,target['documents']['oracle'],matched,trace_dir=trace_dir,mask_asset=target.get('mask_asset')),
        calibration_quality=_calibration_quality(prediction,target['documents']['oracle'],matched),
        category_unit_quality=_category_unit_quality(prediction,target['documents']['oracle'],matched),
        visual_reference=dict(mask_asset=target.get('mask_asset'),
            semantics=target['documents']['oracle'].get('mask_semantics'),
            series=[{k:s.get(k) for k in ('family','label','mask_key')} for p in target['documents']['oracle']['panels'] for s in p['series']]))



def _aggregate(samples):
    evaluated = [s for s in samples if s['evaluation'].get('status') == 'evaluated']
    counts = Counter()
    for sample in evaluated:
        counts.update(sample['evaluation']['counts'])
    pairs = [pair for sample in evaluated for pair in sample['evaluation']['matching']['matches']]
    detector_iou_sum = sum(pair['iou'] for sample in evaluated
                           for pair in sample['evaluation']['detector_matching']['matches'])
    panel_provenance = defaultdict(Counter)
    for sample in evaluated:
        for method, row in sample['evaluation']['panel_provenance'].items():
            panel_provenance[method].update(row)
    crop_values = [p['crop_iou'] for p in pairs if p['crop_iou'] is not None]
    target_panels, matched_panels = counts['target_panels'], counts['matched_panels']
    calibration=[s['evaluation'].get('calibration_quality',{}) for s in evaluated]
    axes=[a for c in calibration for a in c.get('axes',[]) if a['status']=='evaluated']
    target_axes=sum(c.get('target_linear_numeric_axes',0) for c in calibration)
    category_panels = [p for s in evaluated for p in s['evaluation'].get('category_unit_quality', {}).get('panels', [])]
    assessed_categories = [p for p in category_panels if p['status'] == 'evaluated']
    verified_sources=sum(s['evaluation']['numeric_quality']['matched_at_5']>0 for s in evaluated)
    computable_sources=sum(s['released_count']>0 for s in samples)
    return dict(numeric_quality=summarize_quality([s['evaluation'].get('numeric_quality',{}) for s in evaluated]),expected_samples=len(samples), evaluated_samples=len(evaluated),
        evaluation_error_count=len(samples) - len(evaluated),
        panel_provenance={method:dict(total) for method,total in panel_provenance.items()},
        detector_receipt_status_counts=dict(Counter(s['evaluation']['detector_assessment'] for s in evaluated)),
        inference_status_counts=dict(Counter(s['prediction_status'] for s in samples)), counts=dict(counts),
        source_computable_count=computable_sources,source_computable_fraction=_ratio(computable_sources,len(samples)),
        source_publication_count=verified_sources,source_publication_fraction=_ratio(verified_sources,len(samples)),
        category_unit_quality=dict(target_panels=len(category_panels), assessed_panels=len(assessed_categories),
            max_abs_category_units=max((p['max_abs_category_units'] for p in assessed_categories), default=None)),
        calibration_quality=dict(target_linear_numeric_axes=target_axes,assessed_axes=len(axes),
            assessed_fraction_all_GT=_ratio(len(axes),target_axes),
            direction_correct_axes=sum(a['direction_correct'] for a in axes),
            within_one_percent_axes=sum(a['within_one_percent'] for a in axes),
            mean_axis_rmse_fraction_range=_ratio(sum(a['rmse_fraction_axis_range'] for a in axes),len(axes)),
            scope='linear primary axes only; conditional accuracy, all-GT availability'),
        metrics=dict(panel_precision=_ratio(counts['detector_matched_panels'], counts['detector_predicted_panels']),
            panel_recall=_ratio(counts['detector_matched_panels'], counts['detector_target_panels']),
            split_precision=_ratio(counts['split_matched_panels'], counts['split_predicted_panels']),
            split_recall=_ratio(counts['split_matched_panels'], counts['split_target_panels']),
            input_panel_scope_recall=_ratio(matched_panels,target_panels),
            layout_accuracy_assessed=_ratio(counts['layout_correct_samples'],counts['layout_assessed_samples']),
            detection_iou_all_GT_mean=_ratio(detector_iou_sum, counts['detector_target_panels']),
            detection_iou_matched_mean=_ratio(detector_iou_sum, counts['detector_matched_panels']),
            crop_iou_matched_mean=_ratio(sum(crop_values), len(crop_values)),
            chart_family_exact_assessed=_ratio(counts['chart_family_exact_panels'], counts['chart_family_assessed_panels']),
            chart_family_assessed_panels=counts['chart_family_assessed_panels'],
            series_count_exact_all_GT=_ratio(counts['series_count_exact_panels'], target_panels),
            hierarchy_exact_all_GT=_ratio(counts['hierarchy_exact_panels'], target_panels),
            released_series_count_fraction_capped=_ratio(counts['released_series_count_capped'], counts['target_series_records'])),
        denominator_policy='All GT panels of successfully loaded selected sources, including failed/held inference. Evaluation errors are explicit exclusions; never the full library.',
        series_count_policy='Count coverage upper bound, not identity or numerical accuracy')


def evaluate_run(records, *, panel_iou_threshold=.5, roles=None):
    """Evaluate finalized records after the batch has written every prediction.

    Each record supplies sample_id, role, dataset_path, prediction_path,
    trace_dir, image_path. Preflight reads *every* finalized prediction before
    any GT access; a missing/running prediction raises without reading targets.
    """
    if not math.isfinite(panel_iou_threshold) or not 0 < panel_iou_threshold <= 1:
        raise ValueError('invalid_panel_matching_threshold')
    records = list(records)
    predictions, seen, grouped = [], set(), defaultdict(list)
    for record in records:
        path = Path(record['dataset_path']).resolve()
        key = (str(path), record['sample_id'])
        if key in seen:
            raise ValueError('duplicate_evaluation_record')
        seen.add(key)
        if record['role'] != dataset_role(path, roles):
            raise ValueError('evaluation_dataset_role_mismatch')
        prediction_path = Path(record['prediction_path']).resolve()
        if not prediction_path.is_file():
            raise ValueError('predictions_not_finalized:' + str(prediction_path))
        prediction = json.loads(prediction_path.read_text(encoding='utf8'))
        if prediction.get('status') not in {'complete', 'partial', 'held', 'failed'}:
            raise ValueError('predictions_not_finalized:' + str(prediction_path))
        predictions.append(prediction_path)
        grouped[str(path)].append(record['sample_id'])
    # Catalog reads verify image integrity but do not access GT content.
    catalogs = {path: load_inputs(path, ids, roles=roles) for path, ids in grouped.items()}
    image_hashes = {(path, image['sample_id']): image['image_sha256'] for path, catalog in catalogs.items() for image in catalog['inputs']}
    if len(catalogs) == 1:
        from .chartinfo import archive_for, evaluate_archive
        archive = archive_for(next(iter(catalogs)))
        if archive is not None:
            return evaluate_archive(records, archive)
    sealed = {path:sealed_target_index(path) for path in catalogs if public_manifest(path).is_file()}
    samples = []
    for record, prediction_path in zip(records, predictions):
        prediction=json.loads(prediction_path.read_text(encoding='utf8'))
        path = str(Path(record['dataset_path']).resolve())
        expected_hash = image_hashes[(path, record['sample_id'])]
        errors = []
        image_path = Path(record['image_path'])
        if not image_path.is_file() or hashlib.sha256(image_path.read_bytes()).hexdigest() != expected_hash:
            errors.append('evaluation_input_image_hash_mismatch')
        if prediction.get('source_sha256') != expected_hash or prediction.get('source_unchanged') is False:
            errors.append('prediction_source_identity_unverified')
        usable = prediction if not errors else dict(prediction, views=[], candidate_count=0, released_count=0)
        sample = dict(sample_id=record['sample_id'], role=record['role'], dataset_path=path,
            prediction_path=str(Path(record['prediction_path']).resolve()), trace_dir=str(record['trace_dir']),
            source_image_sha256=expected_hash, prediction_status=prediction['status'],
            prediction_usable=not errors, input_errors=errors,
            candidate_count=usable.get('candidate_count', 0), released_count=usable.get('released_count', 0))
        try:
            target = read_evaluation_targets(path, record['sample_id'], roles=roles, sealed_index=sealed.get(path))
            if target.get('group'):
                sample['evaluation_group']=target['group']
            if record['role']=='partial_reference':
                from .starry_reference import evaluate_starry
                sample['evaluation']=evaluate_starry(usable,target['documents'])
            elif 'oracle' not in target['documents']:
                # Legacy figure2data-v2 sidecars have no native oracle regions and
                # no current adapter, so they are reported instead of scored.
                sample['evaluation'] = dict(status='unsupported_target',
                    reason='native_oracle_documents_required_for_evaluation',
                    available_documents=sorted(target['documents']))
            else:
                sample['evaluation'] = _native_sample(usable, target, panel_iou_threshold,
                    trace_dir=record['trace_dir'] if not errors else None)
            sample['target_document_sha256'] = target['document_sha256']
        except Exception as exc:
            sample['evaluation'] = dict(status='error', error=f'{type(exc).__name__}: {exc}')
        samples.append(sample)
    benchmark = [s for s in samples if s['role'] == 'benchmark']
    benchmark_catalog = next((c for c in catalogs.values() if c['role'] == 'benchmark'), None)
    partial=[s for s in samples if s['role']=='partial_reference']
    partial_section={}
    if partial:
        from .starry_reference import starry_summary
        partial_section['starry_subset']=starry_summary(partial)
    return dict(**partial_section,format=VERSION, phase='post_inference_only', samples=samples,
        datasets=[{k: v for k, v in catalog.items() if k != 'inputs'} for catalog in catalogs.values()],
        benchmark_subset=dict(scope='full_benchmark' if benchmark_catalog and benchmark_catalog['full_dataset_selected'] else 'selected_benchmark_subset_only',
            selected_count=len(benchmark), full_library_count=benchmark_catalog['total_samples'] if benchmark_catalog else None,
            summary=_aggregate(benchmark),by_layout={layout:_aggregate([s for s in benchmark if
                s['evaluation'].get('layout_quality',{}).get('expected')==layout]) for layout in ('single','inset','subplot')}) if benchmark else None,
        excluded_from_aggregates={role: [s['sample_id'] for s in samples if s['role'] == role]
                                  for role in ('showcase', 'historical')},
        limitations=['Panel matches use source geometry, never series IDs.',
            'Series counts do not establish semantic identity correctness.',
            'Parent-matched numeric accuracy is conditional on computable rows; native GT point coverage is reported separately. Amodal mask accuracy is not assessed.',
            'Showcase/historical are per-sample-only; benchmark subset is not a full-library result.'])


def vlm_task_truth(sample_dir, *, source_to_view):
    """Derived visible-slot reference, never a claim of manually certified OCR GT."""
    import json
    from pathlib import Path
    p=Path(sample_dir)
    sample=json.loads((p/'sample.json').read_text())
    oracle=json.loads((p/'oracle.json').read_text())
    semantic=json.loads((p/'tasks/semantic.json').read_text())
    registry=json.loads((p/'registry.json').read_text())
    by_id={a['axis_id']:a for a in semantic['axes']}
    axes=[];excluded=[]
    if sample['layout']=='single' and len(oracle['panels'])==1:
        panel=oracle['panels'][0]
        for reg in registry['regions'][0]['axes']:
            aid=reg['axis_id'];dim=reg['dimension'];a=by_id[aid]
            limits=panel['axis_limits'][dim];lo,hi=sorted(limits)
            candidates=a['tick_candidates'];values=[]
            for candidate in candidates:
                value=candidate.get('parsed_value')
                if not isinstance(value,(int,float)):
                    # Category slots come from native bar coordinates, not assumed 0/1-based ordinals.
                    cats=panel.get('axis_categories',{}).get(dim)
                    if cats and candidate['raw_text'] in cats:
                        positions=_native_category_centers(panel,dim)
                        if len(positions)==len(cats):value=positions[cats.index(candidate['raw_text'])]
                if not isinstance(value,(int,float)):
                    excluded.append(dict(axis_id=aid,reason='unlocated_tick_candidate',candidate=candidate));continue
                if lo-1e-8<=value<=hi+1e-8:values.append((value,candidate['raw_text']))
            # Order is screen position, not ascending numeric value for both axes.
            ascending=(limits[1]>limits[0]) if dim=='x' else (limits[1]<limits[0])
            values.sort(key=lambda row:row[0],reverse=not ascending)
            positions=None
            if a['scale'] in {'linear','categorical'}:
                affine=panel.get('data_to_pixel_affine')
                if affine:
                    idx=0 if dim=='x' else 1
                    raw=[affine[idx][idx]*v[0]+affine[idx][2] for v in values]
                    if dim=='y':raw=[oracle['image']['height']-v for v in raw]
                    positions=[p*source_to_view[idx][idx]+source_to_view[idx][2] for p in raw]
            axes.append(dict(axis_id=aid,dimension=dim,side=reg['side']['value'],pixel_positions=positions,
                tick_labels=[v[1] for v in values],values=[v[0] for v in values],
                scale_type='categorical' if panel.get('axis_categories',{}).get(dim) else a['scale'],
                title=a.get('title'),unit=a.get('unit'),multiplier=a.get('multiplier_text'),
                increasing_towards=('right' if limits[1]>limits[0] else 'left') if dim=='x' else ('up' if limits[1]>limits[0] else 'down'),
                original_candidates=len(candidates),excluded_candidates=len(candidates)-len(values),
                evidence='native_axis_limits_filter_and_screen_order',human_verified=False))
    return dict(layout=sample['layout'],family=sorted({s['family'] for p in oracle['panels'] for s in p['series']}),
        axes=axes,excluded=excluded,legend=[e['text'] for e in semantic.get('legend_entries',[])],
        scope='single_semantics_multilayout_routing',reference_status='derived_not_human_certified')


def _vlm_text(value):
    import unicodedata,re
    if not isinstance(value,str):return value
    sup=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺','0123456789-+')
    value=re.sub(r'10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)',lambda m:'10^'+m[1].translate(sup),value)
    if value.startswith('$') and value.endswith('$'):
        value=value[1:-1].replace('\\mathdefault','').replace('{','').replace('}','')
    return unicodedata.normalize('NFKC',value).replace('−','-').strip()


def score_vlm_tasks(responses,truth):
    layout=responses.get('layout',{}).get('layout',{})
    chart=responses.get('chart_type',{}).get('chart_type',{})
    coord=responses.get('coordinate',{}).get('coordinate',{})
    result=dict(layout_correct=layout.get('layout_type')==truth['layout'],
        unsafe_single=truth['layout']!='single' and layout.get('layout_type')=='single' and layout.get('complete') is True,
        layout_expected=truth['layout'],layout_observed=layout.get('layout_type'),axes=[],
        family_exact=None,family_expected=truth['family'],family_observed=sorted(set(chart.get('types',[])+chart.get('other_types',[]))),family_complete=chart.get('complete') is True,axis_exact_count=0,axis_count=len(truth['axes']))
    if truth['layout']!='single':return result
    result['family_exact']=bool(chart.get('complete') and sorted(set(chart.get('types',[])+chart.get('other_types',[])))==truth['family'])
    observed=coord.get('axes',[])
    for a in truth['axes']:
        match=[v for v in observed if v['dimension']==a['dimension'] and v['side']==a['side']]
        pred=match[0] if len(match)==1 else {}
        expect=a['tick_labels'];got=pred.get('tick_labels')
        exact=got is not None and [_vlm_text(v) for v in got]==[_vlm_text(v) for v in expect]
        order='left_to_right' if a['dimension']=='x' else 'top_to_bottom'
        row=dict(dimension=a['dimension'],side=a['side'],expected=expect,observed=got,
            exact=bool(exact and pred.get('tick_labels_order')==order),literal_exact=got==expect,
            order_correct=pred.get('tick_labels_order')==order,
            title_exact=bool(pred) and _vlm_text(pred.get('title'))==_vlm_text(a['title']),
            unit_exact=(_vlm_text(pred.get('unit_raw'))==_vlm_text(a['unit'])) if a.get('unit') is not None else None,
            scale_correct=pred.get('scale_type')==a['scale_type'],
            direction_correct=pred.get('increasing_towards')==a['increasing_towards'] if a['scale_type']!='categorical' else None,
            count_correct=isinstance(got,list) and len(got)==len(expect),
            claimed_complete=pred.get('sequence_complete') is True,
            false_complete=pred.get('sequence_complete') is True and not exact,
            reference_status=truth.get('reference_status','derived_not_human_certified'))
        row['ideal_geometry_calibration']=vlm_ideal_geometry_calibration(pred,a)
        result['axes'].append(row)
    result['axis_exact_count']=sum(a['exact'] for a in result['axes'])
    result['all_axes_exact']=len(observed)==len(truth['axes']) and result['axis_exact_count']==len(truth['axes'])
    return result


def summarize_vlm_tasks(results):
    from collections import Counter
    import math
    def rate(values):
        values=[bool(v) for v in values if v is not None];n=len(values);k=sum(values)
        if not n:return dict(correct=0,total=0,rate=None,wilson95=None)
        p=k/n;z=1.95996398454;den=1+z*z/n;mid=(p+z*z/(2*n))/den
        delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        return dict(correct=k,total=n,rate=p,wilson95=[max(0.,mid-delta),min(1.,mid+delta)])
    def group(items):
        axes=[a for r in items for a in r['score']['axes']]
        return dict(samples=len(items),layout=rate([r['score']['layout_correct'] for r in items]),
            family=rate([r['score']['family_exact'] for r in items]),
            axis_text_sequence=rate([a['exact'] for a in axes]),
            axis_title=rate([a['title_exact'] for a in axes]),axis_unit_on_explicit_reference=rate([a.get('unit_exact') for a in axes]),axis_scale=rate([a['scale_correct'] for a in axes]),
            axis_direction=rate([a['direction_correct'] for a in axes]),
            ideal_geometry_usable=rate([a.get('ideal_geometry_calibration',{}).get('usable') for a in axes]),
            all_axes_exact=rate([r['score'].get('all_axes_exact') for r in items]),
            wrong_but_claimed_complete=rate([a['false_complete'] for a in axes]),
            unsafe_single=rate([r['score']['unsafe_single'] for r in items if r['score']['layout_expected']!='single']),
            failed_requests=sum(len(r['errors']) for r in items),
            ideal_geometry_outcomes=dict(Counter((a.get('ideal_geometry_calibration',{}).get('reason') or ('usable' if a.get('ideal_geometry_calibration',{}).get('usable') else 'not_usable')) for a in axes)))
    families={}
    singles=[r for r in results if r['score']['layout_expected']=='single']
    for family in ('curve','scatter','bar'):
        relevant=[r for r in singles if family in r['score']['family_expected']]
        predicted=[r for r in singles if r['score']['family_complete'] and family in r['score']['family_observed']]
        families[family]=dict(recall=rate([r['score']['family_complete'] and family in r['score']['family_observed'] for r in relevant]),
            precision=rate([family in r['score']['family_expected'] for r in predicted]))
    import numpy as np
    latency={}
    for task in ('layout','chart_type','coordinate'):
        values=[r.get('timings',{}).get(task) for r in results];values=[v for v in values if v is not None]
        if values:latency[task]=dict(p50_seconds=float(np.median(values)),p90_seconds=float(np.percentile(values,90)),includes_server_queue=True)
    return dict(overall=group(results),family_precision_recall=families,latency=latency,by_family={f:group([r for r in singles if ('mixed' if len(r['score']['family_expected'])>1 else r['score']['family_expected'][0])==f]) for f in ('curve','scatter','bar','mixed')},by_split={s:group([r for r in results if r['split']==s]) for s in ('development','holdout')},
        layout_confusion=dict(Counter(r['score']['layout_expected']+' -> '+str(r['score']['layout_observed']) for r in results)),
        reference_status='derived_visible_slots_require_visual_audit',
        confidence_interval_note='Wilson intervals treat observations as independent; template correlation can make these optimistic',
        no_prompt_tuning=True,no_training=True)


def score_legend_pair(expected,a_receipt,b_receipt):
    def observed(receipt):return receipt.get('observation',{}).get('observed_text')
    def correct(receipt):
        ob=receipt.get('observation',{})
        return ob.get('status')=='readable' and ob.get('uniqueness')=='unique' and _vlm_text(ob.get('observed_text'))==_vlm_text(expected)
    return dict(expected=expected,a_text=observed(a_receipt),b_text=observed(b_receipt),a_correct=correct(a_receipt),b_correct=correct(b_receipt),
        a_error=a_receipt.get('error'),b_error=b_receipt.get('error'))


def vlm_ideal_geometry_calibration(pred,truth):
    """Use the production calibrator with oracle pixel slots, isolating VLM errors."""
    import numpy as np
    from scr.cv_measure.calibration.numeric import calibrate_axis
    if not truth.get('pixel_positions'):return dict(status='not_assessed',usable=None,reason='no_reference_pixel_slots')
    if not pred or pred.get('sequence_complete') is not True:return dict(status='held',usable=False,reason='missing_or_incomplete_transcription')
    cal=calibrate_axis(pred,dict(status='bound',positions=truth['pixel_positions']))
    if cal['status']!='valid':return dict(status='held',usable=False,reason=cal.get('reason'))
    if truth['scale_type']=='categorical':
        exact=[_vlm_text(v['text']) for v in cal.get('slots',[])]==[_vlm_text(v) for v in truth['tick_labels']]
        return dict(status='evaluated',usable=exact,category_slots_exact=exact)
    if cal.get('kind') not in {'linear','log'}:return dict(status='not_assessed',usable=None,reason='nonlinear_reference_not_certified')
    pixels=np.array(truth['pixel_positions']);expected=np.array(truth['values'])
    if len(expected)<2 or np.ptp(expected)<=0:return dict(status='not_assessed',usable=None,reason='degenerate_reference')
    observed=cal['slope']*pixels+cal['intercept']
    if cal['kind']=='log':expected=np.log10(expected)
    rmse=float(np.sqrt(np.mean((observed-expected)**2))/np.ptp(expected))
    same_sign=bool(np.sign(cal['slope'])==np.sign(expected[-1]-expected[0]))
    return dict(status='evaluated',usable=rmse<=.01 and same_sign,rmse_fraction_visible_tick_range=rmse,error_space='log10' if cal['kind']=='log' else 'linear',direction_correct=same_sign)
