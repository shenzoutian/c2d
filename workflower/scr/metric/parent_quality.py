"""Post-inference matching and GT scoring of native typed parents and their child rows."""
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment


def _text(value):
    return ' '.join(unicodedata.normalize('NFKC',value or '').casefold().split())


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _numeric(kind,row):
    fields=('start','end') if kind=='bar' else ('x','y')
    return all(_finite(row.get(f)) for f in fields)


def summarize_quality(items):
    items=list(items)
    keys=('rows','matched_at_2','matched_at_5','matched_at_10','gt_points','covered_gt_points',
          'identity_matched_rows','unverified_identity_rows')
    result={k:sum(i.get(k,0) for i in items) for k in keys}
    parents=[parent for item in items for parent in ([item] if 'parent_id' in item else item.get('parents',[]))]
    measurable=[p for p in parents if p['rows']>0]
    result.update(represented_parents=len(parents),parents_with_numeric_rows=len(measurable),
                  parents_with_verified_rows=sum(p['matched_at_5']>0 for p in measurable))
    for n in (2,5,10):
        result[f'precision_at_{n}']=result[f'matched_at_{n}']/result['rows'] if result['rows'] else None
        result[f'parent_macro_precision_at_{n}']=(sum(p[f'matched_at_{n}']/p['rows'] for p in measurable)
                                                 /len(measurable) if measurable else None)
    result['missing_fraction']=1-result['covered_gt_points']/result['gt_points'] if result['gt_points'] else None
    return result


def _match(errors,tolerance):
    """Maximum cardinality within tolerance, then minimum error, for discrete points."""
    ok=errors<=tolerance
    pi,gi=linear_sum_assignment(np.where(ok,errors,len(errors)+len(errors.T)+1))
    return pi[ok[pi,gi]],gi[ok[pi,gi]]


def _axis_values(panel,dimension,values):
    array=np.asarray(values,dtype=float)
    if panel.get('axis_scales',{}).get(dimension)=='log':
        with np.errstate(divide='ignore',invalid='ignore'):
            array=np.where(array>0,np.log10(array),np.nan)
    return array


def _span(panel,dim):
    return abs(np.diff(_axis_values(panel,dim,panel['axis_limits'][dim]))[0]) or 1.


def _bar_errors(panel,series,rows):
    dim='x' if series['bar_orientation']=='vertical' else 'y'
    val='y' if dim=='x' else 'x'
    cats=np.asarray(series[dim])
    values=np.asarray(series[val],dtype=float)
    base=np.zeros_like(values) if series.get('bar_base') is None else np.asarray(series['bar_base'])
    # Orientation and endpoint roles are semantic. In particular a signed or
    # floating segment can have its baseline above the designated endpoint.
    expected=_axis_values(panel,val,np.c_[base,base+values])
    observed=_axis_values(panel,val,[[r['start'],r['end']] for r in rows])
    errors=np.max(abs(observed[:,None,:]-expected),axis=2)/_span(panel,val)
    labels=panel.get('axis_categories',{}).get(dim)
    positions=sorted({v for s in panel['series'] if s['family']=='bar' and s['bar_orientation']==series['bar_orientation'] for v in s[dim]})
    if labels and len(positions)==len(labels):
        lookup=dict(zip(positions,map(_text,labels)))
        errors[np.array([_text(r.get('category')) for r in rows])[:,None]!=[lookup[v] for v in cats]]=np.inf
    elif labels:
        errors[:]=np.inf
    else:
        numeric=[r.get('numeric_category_position') for r in rows]
        compared=abs(_axis_values(panel,dim,numeric)[:,None]-_axis_values(panel,dim,cats))/_span(panel,dim)
        errors=np.maximum(errors,compared)
    return errors


def _score(panel,series,rows):
    kind=series['family']
    if kind=='bar':
        errors=_bar_errors(panel,series,rows)
    else:
        x=_axis_values(panel,'x',series['x'])
        y=_axis_values(panel,'y',series['y'])
        px=_axis_values(panel,'x',[r['x'] for r in rows])
        py=_axis_values(panel,'y',[r['y'] for r in rows])
        xspan,yspan=_span(panel,'x'),_span(panel,'y')
        if any(r.get('x_value_basis')=='category_index' for r in rows):
            centers=np.array(sorted({v for s in panel['series'] if s['family']=='bar' and s['bar_orientation']=='vertical' for v in s['x']}))
            if len(centers)<2 or not panel.get('axis_categories',{}).get('x'):return {},set()
            i=np.searchsorted(centers,x).clip(1,len(centers)-1)-1
            x=i+(x-centers[i])/(centers[i+1]-centers[i])
            if panel['data_to_pixel_affine'][0][0]<0:x=len(centers)-1-x
            xspan=len(centers)-1
        errors=np.maximum(abs(px[:,None]-x)/xspan,abs(py[:,None]-y)/yspan)
        errors=np.where(np.isfinite(errors),errors,np.inf)
        if kind=='curve':
            dx,dy=np.diff(x),np.diff(y)
            lowest=errors.min(axis=1)
            for k,(vx,vy) in enumerate(zip(px,py)):
                edges=(vx>=np.minimum(x[:-1],x[1:])) & (vx<=np.maximum(x[:-1],x[1:])) & (dx!=0)
                if np.any(edges):
                    vals=y[:-1][edges]+(vx-x[:-1][edges])*dy[edges]/dx[edges]
                    lowest[k]=np.min(abs(vals-vy))/yspan
            passed={n:np.flatnonzero(lowest<=n/100) for n in (2,5,10)}
            # A GT vertex counts once if an accepted observation is within the
            # 5% box in both coordinates. Unobserved gaps are not bridged.
            return passed,set(np.flatnonzero((errors[passed[5]]<=.05).any(axis=0)).tolist())
    matches={n:_match(errors,n/100) for n in (2,5,10)}
    return {n:pair[0] for n,pair in matches.items()},set(matches[5][1].tolist())


def _unique_assignment(scores):
    """Only positive edges common to all maximum-IoU one-to-one assignments."""
    row,col=linear_sum_assignment(-scores)
    optimum=scores[row,col].sum()
    accepted=[]
    for i,j in zip(row,col):
        if scores[i,j]<=0:continue
        other=scores.copy()
        other[i,j]=0.
        r,c=linear_sum_assignment(-other)
        if not math.isclose(other[r,c].sum(),optimum,rel_tol=1e-9,abs_tol=1e-12):
            accepted.append((int(i),int(j)))
    return accepted


def _bar_target_rectangles(series, assets, size):
    """Read source-pixel rectangles from independently rendered GT artist masks."""
    from cv2 import connectedComponentsWithStats
    targets = {}
    for ref in series:
        key = ref.get('mask_key')
        direction = ref.get('bar_orientation')
        if key not in assets or direction not in ('vertical', 'horizontal'):
            return {}
        mask = assets[key]
        if list(mask.shape) != size:
            return {}
        stats = connectedComponentsWithStats((mask > 0).astype(np.uint8))[2][1:]
        # Touching, clipped or nonrectangular silhouettes do not identify both
        # ends of every individual artist in this competing series.
        if len(stats) != len(ref.get('bar_bboxes_norm', [])) or not len(stats):
            return {}
        rectangles = []
        for x, y, w, h, area in stats:
            if area != w*h or min(w,h) < 2 or x <= 0 or y <= 0 or x+w >= size[1] or y+h >= size[0]:
                return {}
            rect = (x, x+w-1, y, y+h-1) if direction == 'vertical' else (y, y+h-1, x, x+w-1)
            rectangles.append(tuple(map(int, rect)))
        targets[ref['series_id']] = (direction, rectangles)
    return targets


def _bar_cap_matches(child, archive, targets, affine):
    """Match both observed ends of one child to opposite caps of one GT bar."""
    direction = child.get('orientation')
    if child.get('endpoint_observation', {}).get('competing_child_ids'):
        return {}
    if direction not in ('vertical', 'horizontal') or not all(child.get(k) for k in ('end_a_mask','end_b_mask')):
        return {}
    tangent = 0 if direction == 'vertical' else 1
    normal = 1 - tangent
    observed = []
    for key in ('end_a_mask', 'end_b_mask'):
        y, x = np.nonzero(archive[child[key]])
        if len(x) < 2:
            return {}
        coords = (x, y)
        if np.ptp(coords[normal]) != 0:
            return {}
        along = (coords[tangent] - affine[tangent, 2]) / affine[tangent, tangent]
        pos = (coords[normal][0] - affine[normal, 2]) / affine[normal, normal]
        observed.append((pos, along))
    observed.sort(key=lambda cap: cap[0])
    # One cell in each raster accounts for thresholding and sampling an edge.
    tolerance = 1 + 1 / affine[normal, normal]
    if observed[1][0] - observed[0][0] <= 2*tolerance:
        return {}
    found = {}
    for sid, (orientation, rectangles) in targets.items():
        if orientation != direction:
            continue
        for i, (low, high, first, last) in enumerate(rectangles):
            if last-first <= 2*tolerance:
                continue
            for (position, along), edge in zip(observed, (first, last)):
                inside = along[(along >= low-.5) & (along <= high+.5)]
                # A single incidental intersection or a short shared edge
                # cannot bind a whole series. Both tangential spans must agree.
                if (abs(position-edge) > tolerance or 2*len(inside) <= len(along)
                        or len(inside) < 2 or 2*(inside.max()-inside.min()) < high-low):
                    break
            else:
                found.setdefault(sid, []).append(i)
    return found


def _bar_mask_matches(archive, native, gids, series, assets, meta, affine):
    unresolved = {gid: (None, dict(method='unresolved', reason='native_bar_caps_not_comparable_to_filled_gt_mask'))
                  for gid in gids}
    if not np.allclose(affine[[0,1], [1,0]], 0) or min(affine[0,0], affine[1,1]) <= 0:
        return unresolved
    targets = _bar_target_rectangles(series, assets, meta.get('source_size_hw'))
    if not targets:
        return unresolved
    evidence = {}
    claims = {}
    for gid in gids:
        matches = {}
        for child in native.get(gid, {}).get('children', []):
            candidates = _bar_cap_matches(child, archive, targets, affine)
            if candidates:
                matches[child['child_id']] = candidates
        evidence[gid] = dict(method='unresolved', matched_child_cap_pairs=matches)
        possible = set.intersection(*(set(m) for m in matches.values())) if matches else set()
        if len(possible) == 1:
            claims[gid] = possible.pop()
        else:
            evidence[gid]['reason'] = 'missing_paired_cap_evidence' if not matches else 'conflicting_or_ambiguous_cap_pairs'
    counts = Counter(claims.values())
    refs = {s['series_id']: s for s in series}
    result = {}
    for gid, proof in evidence.items():
        sid = claims.get(gid)
        if sid is not None and counts[sid] == 1:
            proof.update(method='same_family_bar_paired_caps', gt_mask_key=refs[sid]['mask_key'])
            result[gid] = (refs[sid], proof)
        else:
            if sid is not None:
                proof['reason'] = 'multiple_parents_claim_same_bar_series'
            result[gid] = (None, proof)
    return result


def _mask_matches(view,trace_dir,assets,gids,series,kind):
    if not trace_dir or assets is None:return {}
    from cv2 import INTER_NEAREST, warpAffine
    from ISeg.ISeg_f2d.storage import Archive
    from scr.cv_measure.geometry.support import compact_support, support_overlap, union_support
    folder=Path(trace_dir)/'views'/view['view_id']/'mask'
    index_path=folder/'mask_index.json'
    meta=view.get('view',{})
    if not index_path.is_file() or 'source_to_view' not in meta:return {}
    index=json.loads(index_path.read_text())
    shape=tuple(index['shape'])
    affine=np.asarray(meta['source_to_view'],dtype=float)
    if affine.shape!=(3,3) or not np.allclose(affine[2],[0,0,1]) or list(shape)!=meta.get('view_size_hw'):
        return {}
    native={p['parent_id']:p for p in index['parents']}
    archive=Archive(folder/'masks',index)
    try:
        if kind == 'bar':
            return _bar_mask_matches(archive,native,gids,series,assets,meta,affine)
        predicted=[union_support((archive[c['geometry_mask']] for c in native[g]['children']),shape)
                   if g in native else None for g in gids]
    finally:archive.close()
    scores=np.zeros((len(gids),len(series)))
    for j,s in enumerate(series):
        if s.get('mask_key') not in assets:continue
        mask=assets[s['mask_key']]
        if list(mask.shape)!=meta.get('source_size_hw'):continue
        target=compact_support(warpAffine(mask.astype(np.uint8),affine[:2],(shape[1],shape[0]),flags=INTER_NEAREST))
        for i,p in enumerate(predicted):
            if p is not None:scores[i,j]=support_overlap(target,p)['iou']
    assigned=dict(_unique_assignment(scores))
    result={}
    for i,gid in enumerate(gids):
        proof=dict(method='unresolved',compared_iou={s['series_id']:float(scores[i,k]) for k,s in enumerate(series)})
        if i in assigned:
            j=assigned[i]
            proof.update(method='same_family_parent_mask_iou',iou=float(scores[i,j]),gt_mask_key=series[j]['mask_key'])
            result[gid]=(series[j],proof)
        else:
            proof['reason']='no_mask_overlap' if not scores[i].any() else 'tied_or_outcompeted_mask_assignment'
            result[gid]=(None,proof)
    return result


def _identity_matches(groups,labels,series,view,trace_dir,assets):
    result={}
    for kind in {cs[0]['kind'] for cs in groups.values()}:
        gids=[g for g,cs in groups.items() if cs[0]['kind']==kind]
        targets=[s for s in series if s['family']==kind]
        label_counts=Counter(labels[g] for g in gids)
        truth_counts=Counter(_text(s.get('label')) for s in targets)
        for g in gids:
            label=labels[g]
            if label and label_counts[label]==truth_counts[label]==1:
                ref=next(s for s in targets if _text(s.get('label'))==label)
                result[g]=(ref,dict(method='unique_family_legend'))
        used={s['series_id'] for s,_ in result.values() if s}
        remaining=[g for g in gids if g not in result]
        available=[s for s in targets if s['series_id'] not in used]
        if len(remaining)==len(available)==1:
            result[remaining[0]]=(available[0],dict(method='unique_remaining_family'))
        elif remaining and available:
            result.update(_mask_matches(view,trace_dir,assets,remaining,available,kind))
    return result


def parent_quality(prediction,oracle,matches,*,trace_dir=None,mask_asset=None):
    panels={p['region_id']:p for p in oracle['panels']}
    view_panels={m['predicted_view_id']:panels[m['target_region_id']] for m in matches}
    parents=[]
    covered_count=0
    handle=np.load(mask_asset['path'],allow_pickle=False) if mask_asset else nullcontext(None)
    with handle as assets:
        for view in prediction.get('views',[]):
            vid=view['view_id'];panel=view_panels.get(vid)
            series=(panel or {}).get('series',[])
            groups=defaultdict(list)
            for measurement in [b['measurement'] for b in view.get('branches',[]) if b.get('measurement')] or [view.get('measurement',{})]:
                for c in measurement.get('components',[]):
                    if c.get('group_id') and c.get('kind') in ('bar','curve','scatter'):
                        groups[c['group_id']].append(c)
            legends={e['entry_id']:_text(e.get('text')) for e in view.get('semantic',{}).get('legend',{}).get('entries',[])}
            labels={}
            for gid,comps in groups.items():
                seen={_text(r.get('legend_text')) for c in comps for r in c.get('rows',[]) if r.get('legend_text')}
                entry=comps[0].get('geometry',{}).get('entry_id')
                labels[gid]=next(iter(seen)) if len(seen)==1 else legends.get(entry,'') if not seen else ''
            identities=_identity_matches(groups,labels,series,view,trace_dir,assets)
            for gid,comps in groups.items():
                kind=comps[0]['kind']
                refs=[];rows=[];numeric_count=0;unoriented=0
                for c in comps:
                    for i,row in enumerate(c.get('rows',[])):
                        if not _numeric(kind,row):continue
                        numeric_count+=1
                        if kind=='bar' and row.get('endpoint_status')!='measured_from_raster':
                            unoriented+=1
                            continue
                        # Benchmark verification follows the native parent/child and GT.
                        # A provisional quality flag cannot veto an independently correct value.
                        child_id=row.get('child_id')
                        if child_id not in c.get('child_ids',[]) or row.get('group_id',gid)!=gid:
                            continue
                        refs.append(dict(child_id=child_id,row_index=i))
                        rows.append(row)
                ref,proof=identities.get(gid,(None,dict(method='unresolved')))
                record=dict(view_id=vid,parent_id=gid,kind=kind,entry_id=comps[0].get('geometry',{}).get('entry_id') or next(iter(comps[0].get('entry_ids',[])),None),
                    legend_text=labels[gid],gt_series_id=ref.get('series_id') if ref else None,gt_label=ref.get('label') if ref else None,
                    rows=numeric_count,child_ids=[v for c in comps for v in c.get('child_ids',[])],identity_evidence=proof,
                    legend_text_matches=bool(labels[gid] and labels[gid]==_text(ref.get('label'))) if ref else None,
                    unoriented_bar_rows=unoriented,identity_matched_rows=numeric_count if ref else 0,unverified_identity_rows=0 if ref else numeric_count,
                    reason=None if ref else ('unmatched_panel' if panel is None else 'unresolved_panel_family_legend_identity'))
                hits,covered=(_score(panel,ref,rows) if ref and rows and len(ref.get('x',[])) else ({},set()))
                for n in (2,5,10):record[f'matched_at_{n}']=len(hits.get(n,[]))
                record['verified_row_refs']=[refs[i] for i in hits.get(5,[])]
                record['precision_at_5']=record['matched_at_5']/numeric_count if numeric_count else None
                record['gt_points']=len(ref.get('x',[])) if ref else 0
                record['covered_gt_points']=len(covered)
                parents.append(record);covered_count+=len(covered)
    totals=summarize_quality(parents)
    total=sum(len(s.get('x',[])) for p in panels.values() for s in p['series'])
    totals.update(gt_points=total,missing_fraction=1-covered_count/total if total else None)
    return dict(totals,parents=parents,status='evaluated' if total else 'not_evaluated',
        definition='Denominator: all numeric rows. Parent identity uses panel, family, unique text or remaining singleton, then one-to-one parent mask IoU for curve/scatter or two observed caps of one child on opposite ends of one rendered GT bar with consistent, unique series ownership. Curve y at reported x, ordered bar baseline and endpoint with category, one-to-one scatter. Missing fraction uses all native GT vertices, including unextracted series; covered curve vertices must be within both 5% axis spans of an accepted row.')
