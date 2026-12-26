"""Post-extraction scoring for the published UB-PMC and CHART-Info test archives."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from scr.route.contracts.results import view_components as _view_components
from .chartinfo_reference import metric6b as reference

ARCHIVES = ('ICPR2022_CHARTINFO_UB_UNITEC_PMC_TEST_v2.1.zip', 'CHARTINFO_2024_Test.zip')


def archive_for(root):
    return next((Path(root)/n for n in ARCHIVES if (Path(root)/n).is_file()), None)


def assignments(similarity):
    if not similarity.size:
        return 0.
    row, col = linear_sum_assignment(similarity, maximize=True)
    return float(similarity[row,col].sum() / max(similarity.shape))


def projected(prediction, trace=None):
    """Keep view and parent identity as the series key, restore original pixels."""
    output = defaultdict(lambda: {'points': [], 'data': [], 'name': ''})
    classes, orientations = set(), set()
    for view in prediction.get('views', []):
        chart = view.get('chart_type',{}).get('chart_type',{})
        classes.update(chart.get('types',[]))
        classes.update(s.casefold() for s in chart.get('other_types',[]))
        matrix=np.asarray(view['view']['crop_to_source'])
        def point(px):
            x,y,_ = matrix @ [*px,1]
            return {'x':float(x),'y':float(y)}
        archive=Path(trace)/'views'/view['view_id']/'mask'/'measurement'/'geometry.json' if trace else None
        has_geometry=archive is not None and archive.is_file()
        if has_geometry:
            for parent in json.loads(archive.read_text())['instances']:
                kind=parent['kind']
                geometry=output[kind,view['view_id'],parent['group_id']]['points']
                for child in parent['children']:
                    if kind=='scatter' and child.get('center') is not None:
                        geometry.append(point(child['center']))
                    elif kind=='curve':
                        geometry.extend(point(p) for p in child.get('points',[]))
                    elif kind=='bar' and child.get('bbox') is not None:
                        a,b=point(child['bbox'][:2]),point(child['bbox'][2:])
                        geometry.append([a['x'],a['y'],b['x'],b['y']])
        for component in _view_components(view):
            kind=component['kind']
            group=output[kind,view['view_id'],component['group_id']]
            for row in component.get('rows',[]):
                if row.get('legend_text'):
                    group['name']=row['legend_text']
                if kind=='bar':
                    if row.get('orientation'):
                        orientations.add(row['orientation'])
                    rect=row.get('rect_px')
                    if rect and not has_geometry:
                        a,b=point(rect[:2]),point(rect[2:])
                        group['points'].append([a['x'],a['y'],b['x'],b['y']])
                    x=row.get('category')
                    if x is None:
                        x=row.get('numeric_category_position')
                    y=row.get('value')
                else:
                    if not has_geometry and row.get('pixel') is not None:
                        group['points'].append(point(row['pixel']))
                    x,y=row.get('x'),row.get('y')
                if isinstance(x,dict):
                    x=x.get('text')
                if row.get('measurement_valid') and isinstance(x,(str,int,float)) and isinstance(y,(int,float)) and math.isfinite(y):
                    group['data'].append(dict(x=x,y=y))
    if classes=={'bar'} and len(orientations)==1:
        label=next(iter(orientations))+' bar'
    elif classes=={'curve','scatter'}:
        label='scatter-line'
    elif len(classes)==1:
        label=next(iter(classes))
        if label=='curve':
            label='line'
    else:
        label='unknown'
    return output,label


def vis_score(kind, groups, gt, size):
    if kind=='line':
        lines=[g['points'] for g in groups if len(g['points'])>=2]
        truth=gt['lines']
        if not truth:
            raise ValueError('empty_reference_lines')
        return assignments(np.array([[reference.compare_continuous(line,t) for t in truth] for line in lines]))
    threshold=.05*min(size)
    if 'bar' in kind:
        truth=[[r['x0'],r['y0'],r['x0']+r['width'],r['y0']+r['height']] for r in gt['bars']]
        estimated=[p for g in groups for p in g['points']]
        if not truth:
            raise ValueError('empty_reference_bars')
        if not estimated:
            return 0.
        costs=(cdist(np.array(truth)[:,:2],np.array(estimated)[:,:2])+cdist(np.array(truth)[:,2:],np.array(estimated)[:,2:]))/2
    elif kind=='scatter':
        truth=[(p['x'],p['y']) for s in gt['scatter points'] for p in (s if isinstance(s,list) else [s])]
        estimated=[(p['x'],p['y']) for g in groups for p in g['points']]
        if not truth:
            raise ValueError('empty_reference_markers')
        if not estimated:
            return 0.
        costs=cdist(truth,estimated)
    else:
        return 0.
    return assignments(np.maximum(0.,1-costs/threshold))


def data_score(kind, groups, gt):
    if not gt or not any(s.get('data') for s in gt):
        raise ValueError('empty_reference_series')
    estimates=[dict(name=g['name'],data=g['data']) for g in groups if g['data']]
    if not estimates:
        return 0.
    gt=[dict(name=s.get('name') or '',data=s['data']) for s in gt]
    if all(not s['name'] for s in gt):
        estimates=[dict(s,name='') for s in estimates]
    # Numeric-looking category labels remain categorical for bar charts.
    if 'bar' in kind:
        for s in estimates+gt:
            s['data']=[dict(x=str(p['x']),y=p['y']) for p in s['data']]
        if not any(reference.check_discrete(s['data']) for s in gt):
            # Bar categories can look numeric. Select the published discrete
            # comparator explicitly while preserving its original label strings.
            similarity=np.array([[reference.compare_discrete(p['data'],g['data'],1,1) for g in gt] for p in estimates])
            names=np.array([[1-reference.norm_edit_dist(p['name'],g['name']) for g in gt] for p in estimates])
            return assignments(np.maximum(similarity/2,names*similarity))
    return reference.metric_6b(estimates,gt,kind.title())


def score_image(prediction, truth, tasks, size, trace=None):
    groups,label=projected(prediction,trace)
    kind=truth['task1']['output']['chart_type'].lower()
    family='curve' if kind=='line' else 'bar' if 'bar' in kind else kind
    selected=[g for (k,_,_),g in groups.items() if k==family]
    scores={}
    errors={}
    for task in tasks:
        if task not in ('6a','6b','7'):
            continue
        try:
            body=truth['task6']['output']
            with np.errstate(all='ignore'):
                value=(vis_score(kind,selected,body['visual elements'],size) if task=='6a' else
                       data_score(kind,selected,body['data series']))
            others=[g for (k,_,_),g in groups.items() if k!=family]
            if value and others:
                if task=='6a':
                    ref=body['visual elements']
                    ngt=(len(ref['lines']) if kind=='line' else len(ref['bars']) if family=='bar'
                         else sum(len(s) if isinstance(s,list) else 1 for s in ref['scatter points']))
                    def units(k,g):
                        return int(bool(g['points'])) if k=='curve' else len(g['points'])
                    own=sum(units(k,g) for (k,_,_),g in groups.items() if k==family)
                    total=sum(units(k,g) for (k,_,_),g in groups.items())
                else:
                    ngt=len(body['data series'])
                    own=sum(bool(g['data']) for g in selected)
                    total=own+sum(bool(g['data']) for g in others)
                value*=max(ngt,own)/max(ngt,total)
            if not math.isfinite(value):
                raise ValueError('undefined_metric')
            scores[task]=float(value)
        except (ValueError,TypeError,IndexError,KeyError,ZeroDivisionError,AssertionError,np.linalg.LinAlgError) as exc:
            errors[task]=f'{type(exc).__name__}: {exc}'
        except Exception as exc:
            if str(exc)!='Odd Case':
                raise
            errors[task]='unsupported_reference_scorer_type'
    return dict(gt_class=kind,predicted_class=label,tasks=sorted(tasks),scores=scores,errors=errors,
                tolerance=tolerance_counts(selected,kind,truth) if '7' in tasks else {})


def evaluate_archive(records, archive):
    samples={}
    with zipfile.ZipFile(archive) as z:
        paths={Path(n).stem:n for n in z.namelist() if n.endswith('.json') and '/annotations_JSON/' in n}
        images={Path(n).stem:n for n in z.namelist() if n.endswith('.jpg')}
        tasks=defaultdict(set)
        if archive.name==ARCHIVES[1]:
            mapping={'task_1.1':['1'],'task_1.4':['4'],'task_1.5':['5'],'task_1.6':['6a','6b'],'task_2':['7']}
            schedule=json.loads(z.read(next(n for n in z.namelist() if n.endswith('/charts_per_task.json'))))
            for key,names in mapping.items():
                for n in schedule[key]:
                    tasks[Path(n).stem].update(names)
        else:
            schedule={'split_1':['1'],'split_3':['4','5'],'split_4':['6a','6b'],'split_5':['7']}
            for sid,name in paths.items():
                tasks[sid].update(schedule.get(name.split('/')[-3],[]))
        for record in records:
            sid=record['sample_id']
            predicted=json.loads(Path(record['prediction_path']).read_text())
            digest=hashlib.sha256(z.read(images[sid])).hexdigest()
            if not record['source_unchanged'] or digest!=record['image_sha256'] or digest!=predicted.get('source_sha256'):
                if predicted.get('status')!='failed':
                    raise ValueError('chartinfo_prediction_source_mismatch:'+sid)
                predicted={'views':[]}
            with Image.open(record['original_image_path']) as image:
                truth=json.loads(z.read(paths[sid]))
                sample=score_image(predicted,truth,tasks[sid],image.size,record['trace_dir'])
                sample['scores'].update(axis_and_legend(predicted,truth,Path(record['trace_dir']),tasks[sid]))
            samples[sid]=sample
    metrics={}
    for task in ('4_image_only','5_image_only','6a','6b','7'):
        eligible=[s for s in samples.values() if task.split('_')[0] in s['tasks']]
        values=[s['scores'][task] for s in eligible if task in s['scores']]
        metrics[task]=dict(eligible=len(eligible),scored=len(values),undefined=len(eligible)-len(values),
                           mean=float(np.mean(values)) if values else None)
    classified=[s for s in samples.values() if '1' in s['tasks']]
    actual=Counter(s['gt_class'] for s in classified)
    pred=Counter(s['predicted_class'] for s in classified)
    tp=Counter(s['gt_class'] for s in classified if s['predicted_class']==s['gt_class'])
    metrics['classification_strict_macro_f1']={k:2*tp[k]/(actual[k]+pred[k]) for k in sorted(actual)}
    metrics['classification_strict_macro_f1_mean']=float(np.mean(list(metrics['classification_strict_macro_f1'].values()))) if actual else None
    return dict(format='f2d-chartinfo-evaluation.v1',archive=archive.name,sample_count=len(records),
                metrics=metrics,chartinfo_samples=samples)


def text_blocks(truth):
    return {b['id']:b['text'] for b in ((truth.get('task2') or {}).get('output') or {}).get('text_blocks',[])}


def label_key(text):
    from scr.cv_measure.calibration.numeric import number
    value=number(str(text))
    return ('number',value) if value is not None else ('text',' '.join(str(text).split()).casefold())


def axis_and_legend(prediction, truth, trace, tasks):
    from ISeg.ISeg_f2d.storage import Archive
    from scr.route.contracts.results import view_measurements as _view_measurements
    labels=text_blocks(truth)
    ticks=defaultdict(list)
    legends=[]
    for view in prediction.get('views',[]):
        matrix=np.asarray(view['view']['crop_to_source'])
        folder=trace/'views'/view['view_id']/'mask'
        if '4' in tasks:
            for measurement in _view_measurements(view):
                for i,c in enumerate(measurement.get('calibrations',{}).values()):
                    raw=c['raw']
                    audit=raw.get('tick_audit') or {}
                    geom = c['slot_evidence']
                    normal = geom.get('reference_normal', geom.get('spine_position'))
                    if normal is None:
                        continue
                    evidence_file=folder/f'axis-{i}-slots.json'
                    direct={}
                    if evidence_file.exists():
                        evidence=json.loads(evidence_file.read_text())
                        if evidence['axis_id']==raw['axis_id']:
                            direct=(evidence.get('anchor_selection') or {}).get('candidates',{})
                    for j,slot in enumerate(audit.get('slots',[])):
                        s=direct.get(f'slot_{j}',slot)
                        if s['status']!='anchor':
                            continue
                        pos=(s['position'],normal)
                        if raw['dimension']=='y':
                            pos=pos[::-1]
                        ticks[raw['dimension']].append((label_key(s['text']),(matrix @ [*pos,1])[:2]))
        index_file=folder/'mask_index.json'
        if '5' in tasks and index_file.is_file():
            index=json.loads(index_file.read_text())
            names={e['entry_id']:e.get('text') for e in (view.get('semantic') or {}).get('legend',{}).get('entries',[])}
            masks=Archive(folder/'masks',index)
            try:
                for e in index['entries']:
                    if 'symbol_mask' not in e:
                        continue
                    ys,xs=np.nonzero(masks[e['symbol_mask']])
                    if len(xs):
                        a=matrix @ [xs.min(),ys.min(),1]
                        b=matrix @ [xs.max()+1,ys.max()+1,1]
                        legends.append((names.get(e['entry_id']),(a[0],a[1],b[0],b[1])))
            finally:
                masks.close()
    scores={}
    if '4' in tasks:
        axes=((truth.get('task4') or {}).get('output') or {}).get('axes',{})
        values=[]
        for prefix in ('x','y'):
            actual=[s for key in (prefix+'-axis',prefix+'-axis-2') for s in axes.get(key,[]) if s.get('tick_pt') and s.get('id') in labels]
            if not actual:
                continue
            pts=np.array([[item['tick_pt']['x'],item['tick_pt']['y']] for item in actual],dtype=float)
            dim=int(np.argmax(np.ptp(pts,axis=0))) if len(pts)>1 else int(prefix=='y')
            pred=ticks['xy'[dim]]
            spacings=np.diff(np.unique(pts[:,dim]))
            if not len(spacings):
                continue
            step=np.median(spacings)
            sim=np.zeros((len(actual),len(pred)))
            for j,(text,p) in enumerate(pred):
                for i,entry in enumerate(actual):
                    if text==label_key(labels[entry['id']]):
                        sim[i,j]=np.clip(2-np.linalg.norm(p-pts[i])/(.1*step),0,1)
            ri,ci=linear_sum_assignment(sim,maximize=True)
            values.append(2*sim[ri,ci].sum()/(len(actual)+len(pred)))
        if values:
            scores['4_image_only']=float(np.mean(values))
    if '5' in tasks:
        ref=((truth.get('task5') or {}).get('output') or {}).get('legend_pairs',[])
        sim=np.zeros((len(ref),len(legends)))
        for i,entry in enumerate(ref):
            box=entry['bb'];x,y,w,h=[box[k] for k in ('x0','y0','width','height')]
            for j,(name,(l,t,r,b)) in enumerate(legends):
                if name is None or label_key(name)!=label_key(labels.get(entry['id'])):
                    continue
                inter=max(0,min(r,x+w)-max(l,x))*max(0,min(b,y+h)-max(t,y))
                union=max(0,r-l)*max(0,b-t)+w*h-inter
                sim[i,j]=inter/union if union else 0.
        scores['5_image_only']=1. if not ref and not legends else assignments(sim)
    return scores


def tolerance_counts(groups, kind, truth):
    """Use unique legend identity or the single remaining series, never value-based pairing."""
    from scr.cv_measure.calibration.numeric import number
    from .parent_quality import _match
    body=(truth.get('task6') or {}).get('output') or {}
    gt=body.get('data series') or []
    counts=dict(numeric_rows=sum(len(g['data']) for g in groups),gt_points=sum(len(s['data']) for s in gt),
                matches2=0,matches5=0,matches10=0,covered5=0)
    if not groups or not gt:
        return counts
    axes=((truth.get('task4') or {}).get('output') or {}).get('axes',{})
    text=text_blocks(truth)
    spans={}
    for dim in ('x','y'):
        values=[number(str(text.get(t['id']))) for t in axes.get(dim+'-axis',[]) if 'id' in t]
        values=[v for v in values if v is not None]
        if len(set(values))>1:
            spans[dim]=max(values)-min(values)
    def name(s):
        return str(s.get('name') or '').strip().casefold()
    pred_names=Counter(name(g) for g in groups)
    gt_names=Counter(name(g) for g in gt)
    pairs={i:next(j for j,g in enumerate(gt) if name(g)==name(p)) for i,p in enumerate(groups)
           if name(p) and pred_names[name(p)]==gt_names[name(p)]==1}
    left=set(range(len(groups)))-pairs.keys()
    right=set(range(len(gt)))-set(pairs.values())
    if len(left)==len(right)==1:
        pairs[left.pop()]=right.pop()
    for i,j in pairs.items():
        a,b=groups[i]['data'],gt[j]['data']
        if not a or not b or 'y' not in spans or any('y' not in r or 'x' not in r for r in b):
            continue
        try:
            py=np.array([float(r['y']) for r in a]);gy=np.array([float(r['y']) for r in b])
            err=np.abs(py[:,None]-gy)/spans['y']
            if 'bar' in kind or any(number(str(r['x'])) is None for r in b):
                equal=np.array([str(r['x']).strip() for r in a])[:,None]==[str(r['x']).strip() for r in b]
                err=np.where(equal,err,np.inf)
            elif 'x' in spans:
                px=np.array([float(r['x']) for r in a]);gx=np.array([float(r['x']) for r in b])
                err=np.maximum(err,np.abs(px[:,None]-gx)/spans['x'])
            else:
                continue
        except (TypeError,ValueError):
            continue
        if kind=='line' and 'x' in spans and all(number(str(r['x'])) is not None for r in a+b):
            order=np.argsort(gx); xx,yy=gx[order],gy[order]
            best=err.min(axis=1)
            inside=(px>=xx[0])&(px<=xx[-1])
            if len(set(xx))==len(xx):
                best[inside]=np.abs(py[inside]-np.interp(px[inside],xx,yy))/spans['y']
            for t in (2,5,10):
                counts['matches'+str(t)]+=int(np.count_nonzero(best<=t/100))
            counts['covered5']+=int(np.count_nonzero((err[best<=.05]<=.05).any(axis=0)))
        else:
            for t in (2,5,10):
                _,hits=_match(err,t/100)
                counts['matches'+str(t)]+=len(hits)
                if t==5:
                    counts['covered5']+=len(hits)
    return counts
