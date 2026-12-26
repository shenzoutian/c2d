"""Offline evidence reports with separate candidate and released reconstructions.

No model runtime is imported. Media and audit snapshots referenced by HTML are
local to the report directory; original source and prediction files stay read-only.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
from .contracts.results import (
    iter_result_components as _components,
    view_components as _view_components,
    view_measurements as _view_measurements,
)
from .contracts.semantic import TRACE_PREFIX
from .html_utils import csv_safe as _csv_safe, relative_url as _relative

PALETTE = [(239, 83, 80), (66, 133, 244), (46, 160, 90), (255, 152, 0), (144, 83, 195), (0, 150, 160)]
ROW_FIELDS = ('sample_id','role','group','view_id','branch','group_id','target_id','child_id','entry_id',
              'component_id','subseries_id','series_id','coordinate_id','legend_text','segment_index','kind','row_index',
              'released','measurement_valid','category','category_index','x','x_value_basis','y','value','start','end','baseline',
              'end_a_value','end_b_value','end_a_mask_center','end_b_mask_center','endpoint_status',
              'endpoint_method','endpoint_span_px','endpoint_span_value',
              'orientation','measurement_kind','baseline_evidence','category_binding_valid','segment_delta','mask_keys',
              'reason')
# Report row columns, deliberately wider than the binding contract's
# ROW_IDENTITY_FIELDS (which is the semantic identity the program can bind).
ROW_IDENTITY_FIELDS=('group_id','target_id','child_id','entry_id','component_id','subseries_id','series_id','coordinate_id','legend_text')
PANEL_FAMILY='cartesian'  # curve/scatter/bar are the only measurable families; no RGB family exists.


def _slug(value):
    value = str(value)
    return (re.sub(r'[^A-Za-z0-9_-]+','-',value).strip('-')[:60] or 'sample')+'-'+hashlib.sha256(value.encode()).hexdigest()[:10]


def _file_id(value):
    return value if re.fullmatch(r'[A-Za-z0-9_-]{1,100}',value) else _slug(value)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        rgba=image.convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA',image.size,'white'),rgba).convert('RGB')


def _placeholder(path, text):
    from PIL import Image,ImageDraw,ImageFont
    # Native default fonts are not guaranteed to contain Chinese glyphs. The
    # complete UTF-8 reason is also shown in the HTML caption and JSON receipt.
    clean=str(text).encode('ascii','replace').decode()
    import textwrap
    candidate=clean.startswith('CANDIDATE')
    heading='CANDIDATE / NOT VALIDATED' if candidate else 'RELEASED / NO PUBLISHED DATA' if clean.startswith('RELEASED') else 'EVIDENCE UNAVAILABLE'
    try:font=ImageFont.truetype('DejaVuSans.ttf',18);title_font=ImageFont.truetype('DejaVuSans-Bold.ttf',25)
    except OSError:font=ImageFont.load_default(size=18);title_font=ImageFont.load_default(size=25)
    lines=textwrap.wrap(clean[:1800],76)
    image=Image.new('RGB',(880,max(260,120+len(lines)*27)),'#f4f6f8');draw=ImageDraw.Draw(image)
    draw.text((28,28),heading,fill='#b42318' if candidate else '#344054',font=title_font)
    draw.multiline_text((28,82),'\n'.join(lines),fill='#344054',spacing=8,font=font)
    path.parent.mkdir(parents=True,exist_ok=True);image.save(path)
    return path


def _owned_directory(path, root):
    path=Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Report diagnostic output must remain inside run_dir')
    path.mkdir(parents=True,exist_ok=True)
    return path


def _snapshot(source, target):
    source,target=Path(source),Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    if source.resolve()!=target.resolve():shutil.copyfile(source,target)
    return target


def _reason_text(value):
    parts=[]
    def visit(item):
        if not isinstance(item,dict):return
        for key in ('error','reason','stage'):
            if item.get(key):parts.append(str(item[key]))
        parts.extend(str(v) for v in item.get('release_reasons',[]) if v)
        if item.get('status')=='held' and item.get('prediction_inventory_status')=='none':
            parts.append('empty_predicted_component_inventory')
        for error in item.get('crop_errors',[]):
            parts.append(str(error.get('message') or error.get('code') or error) if isinstance(error,dict) else str(error))
        for key in ('views','branches','components'):
            for child in item.get(key,[]):visit(child)
        visit(item.get('measurement'))
        for calibration in item.get('calibrations',{}).values():visit(calibration)
    visit(value)
    return '; '.join(dict.fromkeys(parts))


def _rows(record, result, *, with_native_evidence=False):
    rows=[]
    for view,component in _components(result):
        for number,row in enumerate(component.get('rows',[])):
            out={key:row.get(key) for key in ROW_FIELDS}
            out.update(sample_id=record['sample_id'],role=record['role'],group=record.get('group'),
                       view_id=view.get('view_id'),branch=component.get('branch','mask'),
                       kind=row.get('kind',component.get('kind',component.get('type'))),row_index=number,
                       released=row.get('released') is True,measurement_valid=row.get('measurement_valid') is True,
                       reason='; '.join(dict.fromkeys(filter(None,[_reason_text(row),_reason_text(component),row.get('coverage_reason'),row.get('endpoint_status') if not row.get('measurement_valid') else None]))))
            # A row can be more specific than an aggregated component. Explicit
            # null means unresolved and must not acquire the parent's identity.
            for key in ROW_IDENTITY_FIELDS:
                if key not in row:out[key]=component.get(key)
            if 'orientation' not in row:out['orientation']=component.get('orientation')
            if with_native_evidence:
                out.update(parent_id=component.get('group_id'),native_child_ids=component.get('child_ids',[]),
                           endpoint_status=row.get('endpoint_status'),numeric_category_position=row.get('numeric_category_position'))
            rows.append(out)
    return rows


def _write_csv(path, rows, fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for row in rows:writer.writerow({k:_csv_safe(v) for k,v in row.items()})


def _source_overlay(image_path, manifest, output):
    from PIL import ImageDraw
    image=_rgb(image_path);draw=ImageDraw.Draw(image);w,h=image.size
    for number,detection in enumerate(manifest.get('detections',[])):
        box=detection.get('bbox')
        if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(_finite(v) for v in box):continue
        x0,y0,x1,y1=box;box=(x0*w,y0*h,x1*w,y1*h)
        draw.rectangle(box,outline='#ff9800',width=2)
        draw.text((box[0]+2,box[1]+2),f'D{number}',fill='#b25900')
    for number,view in enumerate(manifest.get('views',[])):
        box=view.get('crop_bbox')
        if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(_finite(v) for v in box):continue
        draw.rectangle(box,outline='#00a1cc',width=2)
        draw.text((box[0]+2,max(0,box[3]-14)),('FULL SOURCE' if view.get('view_origin')=='single_full_image' else f'C{number}'),fill='#00627e')
    image.save(output)
    return output


def _mask_overlays(view, index_path, output_dir):
    import numpy as np
    from PIL import Image
    from ISeg.ISeg_f2d.storage import Archive
    index=_read(index_path)
    from .contracts.masks import validate_masks
    validate_masks(index)
    image=_rgb(view['view']['image_path'])
    if [image.height,image.width]!=index['shape']:raise ValueError('Mask overlay frame differs from view image')
    # Current scope records absolute root; fallback is this index's sibling masks.
    root=Path(index.get('mask_root',Path(index_path).parent/'masks'))
    if not root.is_absolute():root=Path(index_path).parent/root
    archive=Archive(root,index);base=np.asarray(image).astype(float)
    layers={'all':base.copy()}
    counts=dict(data=0,legend=0,coordinate=0,end_a=0,end_b=0)
    def paint(name,key,color):
        if name not in layers:
            layers[name]=base.copy()
        mask=archive[key].astype(float)/255.;alpha=(mask*.65)[...,None]
        for layer in ((name,) if name=='visible' else (name,'all')):layers[layer]=layers[layer]*(1-alpha)+np.array(color)*alpha
    try:
        for number,entry in enumerate(index['parents']):
            color=PALETTE[int(hashlib.sha256(entry['parent_id'].encode()).hexdigest()[:8],16)%len(PALETTE)]
            for child in entry['children']:
                paint('data',child['geometry_mask'],color);counts['data']+=1
                if child.get('visible_mask') != child['geometry_mask']:
                    paint('visible',child['visible_mask'],color)
                for endpoint,color2 in (('end_a',(0,205,145)),('end_b',(255,193,7))):
                    if endpoint+'_mask' in child:paint('data',child[endpoint+'_mask'],color2);counts[endpoint]+=1
        for entry in index['entries']:
            if 'symbol_mask' in entry:
                paint('legend',entry['symbol_mask'],(188,45,190));counts['legend']+=1
        paint('coordinate',index['axis_tick']['mask'],(0,170,220));counts['coordinate']+=1
    finally:archive.close()
    paths=[]
    for name,pixels in layers.items():
        path=output_dir/(name+'.png');Image.fromarray(np.rint(pixels).clip(0,255).astype(np.uint8)).save(path);paths.append((name,path))
    from PIL import ImageDraw
    if not any(entry.get('box') for entry in index['entries']):
        return paths,counts,index.get('provenance',{})
    boxes=image.copy();draw=ImageDraw.Draw(boxes)
    for entry in index['entries']:
        if entry.get('box'):
            draw.rectangle(entry['box'],outline=(230,85,30),width=2)
            draw.text(tuple(entry['box'][:2]),entry['entry_id'],fill=(230,85,30))
    path=output_dir/'entry-boxes.png';boxes.save(path);paths.append(('entry-boxes',path))
    return paths,counts,index.get('provenance',{})


def _snapshot_mask_archive(index_path,asset,slug):
    """Copy the current archive beside its report index for portable replay."""
    index=_read(index_path)
    source=Path(index.get('mask_root',Path(index_path).parent/'masks'))
    if not source.is_absolute():source=Path(index_path).parent/source
    source=source.resolve();destination=asset/(slug+'-masks')
    files={v['file'] for v in index['storage'].values()}
    files.update(e['visual']['file'] for e in index['entries'] if 'visual' in e)
    evidence = [index.get('diagnostics',{}).get('probability_archive'), index.get('native_export')]
    pinned = {spec['file']:spec['sha256'] for spec in evidence if spec}
    files.update(pinned)
    for relative in files:
        src=(source/relative).resolve();target=(destination/relative).resolve()
        if not src.is_relative_to(source) or not target.is_relative_to(destination.resolve()):raise ValueError('Archive path escapes root')
        if relative in pinned and hashlib.sha256(src.read_bytes()).hexdigest()!=pinned[relative]:
            raise ValueError('ISeg evidence SHA differs from receipt')
        _snapshot(src,target)
    index['mask_root']=destination.name
    path=asset/(slug+'-mask-index.json')
    path.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    return path


def _is_legend_report_format(value):
    from .legend_binding import FORMAT
    return value==FORMAT


def _snapshot_matching(trace,view_id,asset,slug):
    """Read-only report snapshot of the one current binding archive."""
    trace=Path(trace).resolve();mask_dir=(trace/'views'/view_id/'mask').resolve()
    if not mask_dir.is_relative_to(trace):raise ValueError('Matching view path escapes trace')
    receipt=mask_dir/'bindings.json'
    if not receipt.exists() and not (mask_dir/'legend_binding').exists():return None
    if not _is_legend_report_format(_read(receipt).get('format') if receipt.is_file() else None):
        raise ValueError('Unsupported binding receipt format; only the current legend binding archive is a report input')
    source=mask_dir/'legend_binding'
    if not receipt.is_file() or not source.is_dir():raise ValueError('Incomplete matching evidence archive')
    source=source.resolve();receipt=receipt.resolve()
    if not source.is_relative_to(trace) or not receipt.is_relative_to(trace):raise ValueError('Matching evidence escapes trace')
    destination=(asset/(slug+'-legend-binding')).resolve();top=asset/(slug+'-bindings.json')
    if not destination.is_relative_to(asset.resolve()):raise ValueError('Matching snapshot escapes asset')
    files=[]
    for path in sorted(source.rglob('*')):
        if not path.is_file():continue
        actual=path.resolve()
        if not actual.is_relative_to(source):raise ValueError('Matching file escapes archive')
        files.append((actual,destination/path.relative_to(source)))
    files.append((receipt,top))
    mapping={str(old):new for old,new in files}
    manifest=[]
    def rewrite(value,original,target,location=()):
        if isinstance(value,list):return [rewrite(v,original,target,location+(n,)) for n,v in enumerate(value)]
        if not isinstance(value,dict):return value
        result={}
        # Only image evidence owns filesystem paths. In particular, request
        # semantic Issue.path values are JSON Pointers and must stay verbatim.
        image_evidence=(location==('original_rgb',)
            or location==('symbol_evidence',)
            or (len(location)==2 and location[0]=='mask_evidence' and isinstance(location[1],int))
            or (len(location)==4 and location[0]=='items' and isinstance(location[1],int)
                and location[2]=='mask_evidence' and isinstance(location[3],int))
            or (len(location)==3 and location[0]=='legend_items' and isinstance(location[1],int)
                and location[2]=='symbol_evidence')
            or (len(location)==3 and location[0] in ('symbol_focus','symbol_highlight','target_highlight')
                and location[1] in ('images','source_images') and isinstance(location[2],int))
            or (len(location)==5 and location[0] in ('items','legend_items') and isinstance(location[1],int)
                and location[2] in ('symbol_focus','symbol_highlight','target_highlight')
                and location[3] in ('images','source_images') and isinstance(location[4],int)))
        for key,item in value.items():
            if image_evidence and key=='path' and isinstance(item,str):
                reference=Path(item);reference=(reference if reference.is_absolute() else original.parent/reference).resolve()
                if not reference.is_relative_to(source) or str(reference) not in mapping:
                    raise ValueError('Matching receipt path is not an archived evidence file')
                result[key]=Path(os.path.relpath(mapping[str(reference)],target.parent)).as_posix()
            else:result[key]=rewrite(item,original,target,location+(key,))
        return result
    # Validate all receipt references before publishing any copied files.
    prepared=[]
    for old,new in files:
        data=old.read_bytes()
        if old.suffix=='.json':data=(json.dumps(rewrite(json.loads(data),old,new),ensure_ascii=False,indent=2)+'\n').encode()
        prepared.append((old,new,data))
    destination.mkdir(parents=True,exist_ok=True)
    for old,new,data in prepared:
        new.parent.mkdir(parents=True,exist_ok=True);new.write_bytes(data)
        manifest.append(dict(file=Path(os.path.relpath(new,destination)).as_posix(),
                             source_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),snapshot_sha256=hashlib.sha256(data).hexdigest(),
                             paths_relocated=old.suffix=='.json'))
    (destination/'snapshot-manifest.json').write_text(json.dumps(dict(format='f2d-legend-report-snapshot.v1',
        policy='image bytes and image hashes preserved; receipt paths relative to each copied JSON',files=manifest),indent=2)+'\n')
    return top


def _series_plot_color(view, series_id):
    """One display color per semantic series, independent of child order/count."""
    semantic=view.get('semantic') or {}
    semantic=semantic.get('record',semantic)
    series=[s for s in semantic.get('legend',{}).get('series',[]) if s.get('series_id')==series_id]
    hints={c.get('color',{}).get('rgb_hint') for s in series for c in s.get('components',[])
           if isinstance(c.get('color'),dict)}
    hints={hint.upper() for hint in hints if isinstance(hint,str) and re.fullmatch(r'#[0-9A-Fa-f]{6}',hint)}
    if len(hints)==1:return dict(color=next(iter(hints)),source='semantic_series_symbol_rgb_hint')
    # Unknown color never acquires meaning from Matplotlib's per-child cycle.
    # This palette is only a stable display choice, not observed image color.
    identity=json.dumps([view.get('view_id'),series_id],ensure_ascii=False,separators=(',',':'))
    rgb=PALETTE[int(hashlib.sha256(identity.encode()).hexdigest()[:8],16)%len(PALETTE)]
    return dict(color='#'+''.join(f'{channel:02X}' for channel in rgb),
        source='stable_display_palette_not_semantic_color',
        reason='conflicting_semantic_color_hints' if hints else 'no_semantic_color_hint')


def _reconstruct(result, output, *, candidates=False):
    """Plot stored predictions only; the default remains strictly released-only."""
    groups=defaultdict(dict);series_colors={}
    for ordinal,(view,component) in enumerate(_components(result)):
        rows=[row for row in component.get('rows',[]) if candidates or row.get('released') is True]
        if not rows:continue
        for row in rows:
            effective=dict(component)
            for name in (*ROW_IDENTITY_FIELDS,'kind','orientation'):
                if name in row:effective[name]=row[name]
            if effective.get('coordinate_id')!=component.get('coordinate_id'):
                # An aggregate's calibration cannot be silently reassigned to a
                # row that explicitly belongs to a different/unknown coordinate.
                effective['calibrations']={}
            kind=effective.get('kind',effective.get('type'))
            color_key=(str(view.get('view_id','view')),effective.get('series_id'))
            if color_key not in series_colors:series_colors[color_key]=_series_plot_color(view,effective.get('series_id'))
            effective['_plot_color']=series_colors[color_key]['color']
            orientation=row.get('orientation',row.get('geometry',{}).get('orientation',effective.get('orientation','vertical')))
            # Same semantic subseries may have several physical parents/children;
            # those do not create extra grouped-bar offsets or erase row identity.
            identity=tuple(effective.get(k) for k in ('series_id','component_id','subseries_id'))
            if not any(identity):identity+=(ordinal,)
            identity+=(kind,orientation)
            key=(str(view.get('view_id','view')),str(effective.get('coordinate_id','')))
            if identity not in groups[key]:groups[key][identity]=(effective,[])
            groups[key][identity][1].append(row)
    groups={key:list(entries.values()) for key,entries in groups.items()}
    if not groups:
        label='CANDIDATE / NOT VALIDATED' if candidates else 'RELEASED'
        reason=_reason_text(result) or 'No stored numerical rows'
        return _placeholder(output,label+' — empty reconstruction. '+reason),dict(status='empty',
            released_rows_used=0,candidate_rows_used=0,plotted_rows=0,reason=reason,
            policy='candidate_not_validated' if candidates else 'released_only')
    # Import plotting only while writing an explicitly requested offline report.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    count=len(groups);cols=min(2,count);fig=Figure(figsize=(7*cols,4.5*math.ceil(count/cols)),layout='constrained');FigureCanvasAgg(fig)
    plotted=0;used=sum(len(rows) for entries in groups.values() for _,rows in entries);notes=[]
    for n,(key,entries) in enumerate(groups.items(),1):
        ax=fig.add_subplot(math.ceil(count/cols),cols,n);view_id,coordinate_key=key
        ax.set_title(view_id+' / '+PANEL_FAMILY+(' / '+coordinate_key if coordinate_key else ''));local=0
        bar_entries=[c for c,rows in entries if c.get('kind',c.get('type'))=='bar']
        bar_number=0;category_labels={'x':defaultdict(set),'y':defaultdict(set)};legend_seen=set()
        for ci,(component,rows) in enumerate(entries):
            kind=component.get('kind',component.get('type'));label=str(component.get('legend_text') or component.get('series_id') or component.get('component_id') or kind)
            # Each scatter child is a physical instance, not another legend
            # item. Keep full child identities in the audit and mask picker.
            legend_key=(component.get('series_id'),kind)
            if legend_key in legend_seen:label='_nolegend_'
            if kind in {'curve','scatter'}:
                values=[r for r in rows if _finite(r.get('x')) and _finite(r.get('y'))]
                if values:
                    # No interpolation or invented connectivity across held rows/gaps.
                    ax.scatter([r['x'] for r in values],[r['y'] for r in values],s=12 if kind=='curve' else 24,
                        label=label,color=component['_plot_color'])
                    local+=len(values)
                    legend_seen.add(legend_key)
                    for cal in component.get('calibrations',{}).values():
                        if cal and cal.get('kind')=='category_unit' and cal.get('status')=='valid':
                            for slot in cal['slots']:
                                category_labels['x'][slot['index']].add(slot['text'])
                    if kind=='curve':notes.append('Curve samples shown without interpolating gaps.')
            elif kind=='bar':
                # Endpoints are measured interval evidence, including held
                # candidates whose scalar/baseline interpretation is unknown.
                # Never invent category positions or a zero baseline.
                values=[r for r in rows if _finite(r.get('category_index'))
                        and _finite(r.get('start')) and _finite(r.get('end'))]
                positions=[r['category_index'] for r in values]
                labels=[str(r['category']) if r.get('category') is not None else 'unreadable category' for r in values]
                horizontal=component.get('orientation')=='horizontal'
                starts=[min(r['start'],r['end']) for r in values]
                sizes=[abs(r['end']-r['start']) for r in values]
                if len(values)!=len(rows):notes.append('Bars without measured endpoints and bound category slots are not drawn; no baseline or position inferred.')
                stacked=any(r.get('stacked') for r in values)
                bar_count=max(1,len(bar_entries));offset=0 if stacked else (bar_number-(bar_count-1)/2)*.7/bar_count
                bar_number+=1
                for position,label_text in zip(positions,labels):category_labels['y' if horizontal else 'x'][position].add(label_text)
                positions=[p+offset for p in positions]
                if values:
                    if horizontal:ax.barh(positions,sizes,left=starts,height=.7 if stacked else .7/bar_count,
                        label=label,color=component['_plot_color'])
                    else:ax.bar(positions,sizes,bottom=starts,width=.7 if stacked else .7/bar_count,
                        label=label,color=component['_plot_color'])
                    local+=len(values)
                    legend_seen.add(legend_key)
        for dimension,labels in category_labels.items():
            if labels:
                positions=sorted(labels);texts=[' | '.join(sorted(labels[p]))+(' (conflict)' if len(labels[p])>1 else '') for p in positions]
                if dimension=='x':ax.set_xticks(positions,texts,rotation=25)
                else:ax.set_yticks(positions,texts);ax.invert_yaxis()  # ordinal 0 is the top screen slot
        _apply_plot_axes(ax,entries,category_labels,notes)
        if local:ax.legend(fontsize=8);ax.grid(alpha=.15)
        if not local:
            import textwrap
            reason=_reason_text(result) or 'Stored rows lack finite coordinates or bound interval/category evidence.'
            ax.text(.5,.5,'No plottable values; no values inferred\n'+textwrap.fill(reason[:360],65),
                    ha='center',va='center',transform=ax.transAxes)
        plotted+=local
    fig.suptitle('CANDIDATE — NOT VALIDATED / NOT FOR USE' if candidates else 'Reconstruction from released measurements only',
                 fontsize=15,color='#b42318' if candidates else '#202a3a',fontweight='bold')
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=120);fig.clear()
    return output,dict(status='rendered' if plotted else 'empty',released_rows_used=0 if candidates else used,
        candidate_rows_used=used if candidates else 0,plotted_rows=plotted,
        policy='candidate_not_validated' if candidates else 'released_only',
        reason=None if plotted else (_reason_text(result) or 'Stored rows lack finite coordinates or bound interval/category evidence.'),
        notes=list(dict.fromkeys(notes)),
        series_colors=[dict(view_id=key[0],series_id=key[1],**value) for key,value in series_colors.items()])


def _apply_plot_axes(ax, entries, category_labels, notes):
    """Apply only recorded, valid coordinate calibrations; never infer from data."""
    per_dimension={'x':{},'y':{}}
    for component,_ in entries:
        for aid,calibration in component.get('calibrations',{}).items():
            if not isinstance(calibration,dict) or calibration.get('status')!='valid':continue
            dimension=calibration.get('raw',{}).get('dimension')
            if dimension in per_dimension:per_dimension[dimension][aid]=calibration
    for dimension,calibrations in per_dimension.items():
        if len(calibrations)!=1:
            if len(calibrations)>1:notes.append('Conflicting '+dimension+' axis calibrations; no display scale or direction guessed.')
            continue
        calibration=next(iter(calibrations.values()));raw=calibration.get('raw',{})
        if raw.get('title'):getattr(ax,'set_'+dimension+'label')(raw['title'])
        if category_labels[dimension]:continue
        if calibration.get('kind')=='log':getattr(ax,'set_'+dimension+'scale')('log')
        # No axis inversion is drawn: a valid calibration already follows the
        # axis's own declared value direction (v6 increasing_towards), and a
        # declaration that disagrees with the measured slope is held by
        # calibrate_axis('tick_text_or_axis_direction_conflict') before here.


def _details(label, value):
    """Render literal evidence, including rejected raw model text, without HTML execution."""
    text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2)
    return '<details><summary>'+html.escape(label)+'</summary><pre>'+html.escape(text)+'</pre></details>'


def _provider_summary(traces):
    fields=('task','attempt','request_sha256','request_order_sensitive_sha256','image_paths','image_sha256s','image_roles','image_canvas_groups',
            'http_status','finish_reason','decoder_conformance','status','error','raw_text','usage',
            'started_at','finished_at','elapsed_seconds','encoding_seconds','request_seconds','validation_seconds',
            'request_started_at','request_finished_at','timing_scope')
    return [{k:t[k] for k in fields if k in t} for t in traces if isinstance(t,dict)]



def _performance_summary(traces):
    """Sum recorded receipts only; absent timing/token evidence is never zero."""
    traces=[t for t in traces if isinstance(t,dict)]
    def statistic(values, *, integer=False):
        observed=[v for v in values if (type(v) is int if integer else _finite(v)) and v>=0]
        return dict(total=sum(observed) if values and len(observed)==len(values) else None,
            observed_sum=sum(observed) if observed else None,measured_count=len(observed),missing_count=len(values)-len(observed))
    def summarize(items):
        return dict(trace_count=len(items),accepted_count=sum(t.get('status')=='accepted' for t in items),
            failed_count=sum(t.get('status')=='failed' for t in items),
            http_response_count=sum(type(t.get('http_status')) is int for t in items),
            timings={key:statistic([t.get(key) for t in items]) for key in
                ('elapsed_seconds','encoding_seconds','request_seconds','validation_seconds')},
            tokens={key:statistic([(t['usage'] if isinstance(t.get('usage'),dict) else {}).get(key) for t in items],integer=True) for key in
                ('prompt_tokens','completion_tokens','total_tokens')})
    groups=defaultdict(list)
    for trace in traces:groups[str(trace.get('task','unknown'))].append(trace)
    return dict(scope='recorded_client_calls_including_failures; cached observations have no additional HTTP call',
        timing_note='Client request time includes server work and download; it does not isolate model inference. Stage durations may be nested and must not be summed as wall time.',
        **summarize(traces),by_task={task:summarize(items) for task,items in sorted(groups.items())})


def _quality_assessment(result):
    # Publication never sees GT. Historical complete/partial coverage fields
    # describe predicted inventory and must not become source coverage claims.
    return dict(coverage_status='unknown',quality_assessment=dict(status='not_evaluated',
        scope='source_image_recovery',reason='execution_and_publication_do_not_evaluate_source_coverage'),
        prediction_inventory_status=result.get('prediction_inventory_status'))


def _symbol_observation_audit(item, traces):
    """Trace independent visual reading through cached origin and fixed binding text."""
    receipt=item.get('symbol_observation')
    if not isinstance(receipt,dict):return None
    focus=item.get('symbol_focus',{});observation=receipt.get('observation',{})
    sources=[e.get('file_sha256') for e in focus.get('source_images',[])]
    contexts=[e.get('file_sha256') for e in focus.get('images',[])]
    context_paths=[str(Path(e['path']).resolve()) for e in focus.get('images',[])]
    highlight=item.get('symbol_highlight')
    highlight_images=highlight.get('images',[]) if isinstance(highlight,dict) else []
    highlights=[e.get('file_sha256') for e in highlight_images]
    highlight_paths=[str(Path(e['path']).resolve()) for e in highlight_images]
    highlight_ok=(bool(highlights) and receipt.get('highlight_file_sha256s')==highlights
                  if highlight is not None else not receipt.get('highlight_file_sha256s'))
    all_hashes=contexts+highlights;all_paths=context_paths+highlight_paths
    expected_roles=['symbol_context_rgb','symbol_context_mask']+(['symbol_context_highlight'] if highlight is not None else [])
    source_ok=bool(sources) and receipt.get('source_file_sha256s')==sources
    context_ok=bool(contexts) and receipt.get('context_file_sha256s')==contexts
    origins=[t for t in traces if isinstance(t,dict) and t.get('task')==TRACE_PREFIX+'_symbol_observation'
             and t.get('request_sha256')==receipt.get('request_sha256') and receipt.get('request_sha256')]
    proved=[t for t in origins if source_ok and context_ok and highlight_ok and t.get('image_sha256s')==all_hashes
            and isinstance(t.get('http_status'),int)
            and (t.get('image_roles')==expected_roles or highlight is None and t.get('image_roles') is None)
            and (receipt.get('cache_hit') is True or [str(Path(p).resolve()) for p in t.get('image_paths',[])]==all_paths)]
    binding=item.get('binding') or {};frozen=observation.get('observed_text')
    preserved=('observed_text' in binding and 'observed_text' in observation and binding['observed_text']==frozen)
    return dict(receipt=receipt,observation_status=observation.get('status'),frozen_observed_text=frozen,
        binding_status=binding.get('status'),binding_observed_text=binding.get('observed_text'),
        binding_text_matches_frozen=preserved,
        text_comparison='observation_unavailable' if 'observed_text' not in observation else 'preserved' if preserved else 'missing_or_changed',
        source_hashes_match=source_ok,context_hashes_match=context_ok,highlight_hashes_match=highlight_ok,
        highlight_present=highlight is not None,expected_image_roles=expected_roles,cache_hit=receipt.get('cache_hit'),
        origin_transport='http_response_verified' if proved else 'unconfirmed_in_this_sample',
        origin_requests=_provider_summary(origins))


def _legend_binding_panels(receipt, original_receipt, traces, root, img, view=None):
    """Show one legend observation, structural child inheritance, then CV gates."""
    from .contracts.masks import NO_LEGEND_SYMBOL
    copied=_read(receipt);original=_read(original_receipt);panels=[];audit=[]
    if not _is_legend_report_format(copied.get('format')):
        raise ValueError('Expected current legend binding report evidence')
    originals={item['predicted_entry_id']:item for item in original.get('legend_items',[])}
    legends={item['predicted_entry_id']:item for item in copied.get('legend_items',[])}
    if len(legends)!=len(copied.get('legend_items',[])) or len(originals)!=len(original.get('legend_items',[])):
        raise ValueError('Duplicate predicted legend entry in report evidence')
    children=defaultdict(list)
    associated=defaultdict(list)
    for item in copied.get('items',[]):
        associated[item['predicted_entry_id']].append(item['target_id'])
        if item.get('child_id') is not None:children[item['predicted_entry_id']].append(item['target_id'])
    def show(evidence,caption):
        path=(receipt.parent/evidence['path']).resolve()
        if not path.is_relative_to(Path(root).resolve()):raise ValueError('Binding image outside report')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=evidence['file_sha256']:
            raise ValueError('Binding image file SHA differs from receipt')
        return img(path,caption+' · SHA-256 '+evidence['file_sha256'])
    if copied.get('original_rgb'):
        panels.append('<h4>ISeg source RGB and predicted structure</h4>'+show(copied['original_rgb'],
            'Original RGB · shared coordinate space for ISeg masks and axis reading'))
    for predicted,entry in legends.items():
        old=originals[predicted];observation=_symbol_observation_audit(old,traces)
        proved=bool(observation and observation['origin_transport']=='http_response_verified'
                    and observation['expected_image_roles']==['symbol_context_rgb','symbol_context_mask','symbol_context_highlight']
                    and len(old.get('symbol_focus',{}).get('images',[]))==2
                    and len(old.get('symbol_highlight',{}).get('images',[]))==1)
        cached=bool(proved and observation['cache_hit'])
        inputs=entry.get('symbol_focus',{}).get('images',[])+entry.get('symbol_highlight',{}).get('images',[])
        state=('CACHED LEGEND OBSERVATION / verified origin bytes' if cached else
            'ACTUALLY SENT TO LEGEND OBSERVATION / three image bytes' if proved else
            'PREPARED ONLY / no verified three-image HTTP receipt' if inputs else
            'ISeg-V2 provides no legend symbol' if entry.get('error')==NO_LEGEND_SYMBOL else
            'NO LEGEND CONTEXT PREPARED / empty symbol or earlier failure')
        gallery=''
        if entry.get('symbol_evidence'):
            gallery+=show(entry['symbol_evidence'],str(predicted)+' · full-canvas symbol · LOCAL ISeg EVIDENCE / NOT SENT TO LEGEND OBSERVATION')
        for key in ('symbol_focus','symbol_highlight'):
            for image in entry.get(key,{}).get('images',[]):
                gallery+=show(image,str(predicted)+' · '+image['role']+' · '+state+
                    (' · DERIVED ATTENTION HINT / NOT measurement Mask' if key=='symbol_highlight' else ' · NATIVE CONTEXT / no resize'))
        binding=entry.get('binding') or {}
        inherited=children.get(predicted,[])
        row=dict(record_kind='legend',predicted_entry_id=predicted,
            transmission='http_response_verified' if proved else 'unconfirmed' if inputs else 'not_prepared',
            roles=[image['role'] for image in inputs],
            expected_roles=[] if entry.get('error')==NO_LEGEND_SYMBOL else ['symbol_context_rgb','symbol_context_mask','symbol_context_highlight'],
            native_series_id=predicted,observation=observation,binding=binding,error=entry.get('error'),
            inherited_target_ids=inherited,inherited_child_count=len(inherited),associated_target_ids=associated.get(predicted,[]),
            semantic_series_known=binding.get('status')=='resolved' and binding.get('series_id') is not None)
        audit.append(row)
        warning=''
        if observation and observation['text_comparison']=='missing_or_changed':
            warning='<p class="reason">Frozen legend text differs from the program binding; evidence retained without correction.</p>'
        explanation = ('ISeg supplies the series identity and its children. The native output has no legend symbol for reading the printed label.'
                       if entry.get('error') == NO_LEGEND_SYMBOL else
                       'The VLM observes the highlighted legend symbol and adjacent text. Child geometry follows the ISeg series.')
        panels.append('<details class="legend"><summary>'+html.escape(str(predicted)+' · '+state+
            ' · inherited by '+str(len(inherited))+' child targets')+'</summary><p>'+explanation+'</p><div class="gallery">'+gallery+'</div>'+warning+
            _details('Legend text → semantic series; one observation shared by child targets',row)+'</details>')
    components=list(_view_components(view))
    for item in copied.get('items',[]):
        target=item['target_id'];predicted=item['predicted_entry_id'];binding=item.get('binding') or {}
        nested=binding.get('legend_binding') or {};legend=(legends.get(predicted) or {}).get('binding') or {}
        series=legend.get('series_id') if legend.get('status')=='resolved' else None
        known=series is not None
        inheritance=dict(source_predicted_entry_id=predicted,native_series_id=predicted,
            native_parent_id=item.get('group_id'),native_child_id=item.get('child_id'),legend_series_id=series,
            child_series_id=nested.get('series_id'),
            series_identity_known=known,series_identity_preserved=known and nested==legend,
            nested_legend_binding_matches_source=bool(legend) and nested==legend,
            child_binding_status=binding.get('status'),component_id=binding.get('component_id'),
            coordinate_id=binding.get('coordinate_id'),subseries_id=binding.get('subseries_id'),
            reason=binding.get('reason'))
        gates=[]
        for component in components:
            target_ids=component.get('target_ids',[])
            if component.get('target_id')!=target and target not in target_ids:continue
            all_rows=component.get('rows',[])
            rows=[row for row in all_rows if row.get('target_id')==target]
            gates.append(dict(status=component.get('status'),reason=_reason_text(component),
                component_target_ids=target_ids,component_candidate_rows=len(all_rows),
                candidate_rows=len(rows),released_rows=sum(row.get('released') is True for row in rows),
                measurement_valid_rows=sum(row.get('measurement_valid') is True for row in rows),
                identities={key:component.get(key) for key in ROW_IDENTITY_FIELDS},
                release_reasons=component.get('release_reasons',[])))
        measured_series = {gate['identities']['series_id'] for gate in gates if gate['identities']['series_id']}
        measurement_id = next(iter(measured_series)) if len(measured_series) == 1 else None
        inheritance.update(measurement_series_id=measurement_id,
            measurement_series_matches_legend=(measurement_id == series if measurement_id and series else None))
        row=dict(record_kind='instance',target_id=target,group_id=item.get('group_id'),child_id=item.get('child_id'),
            kind=item.get('kind'),predicted_entry_id=predicted,transmission='not_sent_to_vlm',
            roles=[e['role'] for e in item.get('mask_evidence',[])],
            structural_assignment='ISeg predicted parent/entry association; not an extra VLM decision',
            program_inheritance=inheritance,binding=binding,error=item.get('error'),
            cv_measurement_gates=gates,cv_gate_status='recorded' if gates else 'not_recorded')
        audit.append(row)
        seen_keys=set()
        gallery=''
        for evidence in item.get('mask_evidence',[]):
            key=evidence.get('mask_key')
            if key is not None and key in seen_keys:
                continue
            seen_keys.add(key)
            gallery+=show(evidence,str(target)+' · '+evidence['role']+' · LOCAL MASK EVIDENCE / NOT SENT TO VLM')
        label=('SERIES KNOWN: '+str(series)+'; component / coordinate / measurement gates remain separate'
               if known else 'ISeg series '+str(predicted)+' · legend text unobserved')
        warning=''
        if known and not inheritance['series_identity_preserved']:
            warning='<p class="reason">Known legend series was not preserved in this child binding.</p>'
        if not inheritance['nested_legend_binding_matches_source']:
            warning+='<p class="reason">Child legend receipt is missing or differs from its entry receipt.</p>'
        panels.append('<details class="instance"><summary>'+html.escape(str(target)+' · '+label)+'</summary>'+
            '<p>ISeg assigns the native series and child IDs. Legend text and CV measurement identities are recorded separately.</p>'+warning+'<div class="gallery">'+gallery+'</div>'+
            _details('Structural assignment, inherited series and CV publication gates',row)+'</details>')
    return ''.join(panels),audit


def _axis_panels(view):
    measurements=_view_measurements(view)
    out=[];audits=[]
    for measurement in measurements:
        calibrations=measurement.get('calibrations',{})
        for aid,calibration in calibrations.items():
            raw=calibration.get('raw',{});slots=calibration.get('slot_evidence',{})
            record=dict(axis_id=aid,visible_tick_text=raw.get('tick_labels'),
                declared_label_order=raw.get('tick_labels_order'),
                declared_value_direction=raw.get('increasing_towards'),
                sequence_complete=raw.get('sequence_complete'),label_slot_positions=slots.get('positions'),
                all_tick_positions=slots.get('all_tick_positions'),tick_stub_lengths=slots.get('tick_stub_lengths'),
                slot_policy=slots.get('label_slot_policy'),slot_status=slots.get('status'),
                calibration_status=calibration.get('status'),reason=calibration.get('reason'),
                slope=calibration.get('slope'),intercept=calibration.get('intercept'),
                direction_evidence=calibration.get('direction_evidence'),axis_direction=calibration.get('axis_direction'),
                evidence_kind='derived_from_predicted_whole_axis_tick_mask')
            audit=raw.get('tick_audit')
            if audit:
                record.update(original_tick_labels=audit['original_labels'],
                              reviewed_slot_labels=[s['text'] for s in audit['slots']],
                              reviewed_slots=audit['slots'],review_status=audit['status'],
                              missing_source_indices=audit['missing_source_indices'],
                              category_unit=raw.get('category_unit',False))
            audits.append(record);out.append(_details('Axis '+str(aid)+' · semantic text / derived slots / calibration',record))
        if measurement.get('coordinate_evidence'):
            out.append(_details('Complete derived axis/tick inventory',measurement['coordinate_evidence']))
    if not out:out=['<p class="reason">Axis calibration not reached or unavailable; no slots or values inferred.</p>']
    return ''.join(out),audits


def _stage_table(result):
    """Actual timed calls, including failures; absence never means success."""
    stages=('input_normalization','vlm_layout','single_full_image_view','crop_detect_normalize','iseg','mask_scope','vlm_chart_type','vlm_coordinate',
            'legend_observation','host_graph','identity_validation','cv_geometry','cv_measurement','publication')
    rows=[]
    for stage in stages:
        calls=[t for t in result.get('stage_timings',[]) if t.get('stage')==stage]
        status=', '.join(sorted({str(t.get('status','unknown')) for t in calls})) if calls else 'not_reached'
        if stage=='crop_detect_normalize' and result.get('routing',{}).get('detector_status')=='skipped':status='skipped · layout route; no MatMM'
        seconds=f"{sum(t.get('elapsed_seconds',0) for t in calls):.3f}" if calls else '—'
        rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (stage,status,len(calls),seconds))+'</tr>')
    return '<h3>阶段执行回执</h3><p>ok 仅表示调用完成；是否放行另见标定与发布结果。嵌套计时不可相加。not_reached 表示没有调用回执。</p><table><tr><th>阶段</th><th>调用状态</th><th>次数</th><th>秒</th></tr>'+''.join(rows)+'</table>'


def _instance_gallery(index_path, asset, slug, root):
    """Export byte-preserving child masks, with selectable native identities."""
    from PIL import Image
    from ISeg.ISeg_f2d.storage import Archive
    index=_read(index_path)
    mask_root=Path(index.get('mask_root',Path(index_path).parent/'masks'))
    if not mask_root.is_absolute():mask_root=Path(index_path).parent/mask_root
    archive=Archive(mask_root,index)
    destination=_owned_directory(asset/(slug+'-instances'),root)
    options=[]
    try:
        for parent in index['parents']:
            for child in parent['children']:
                number=len(options)
                urls={}
                for kind in ('geometry','visible'):
                    key=child.get(kind+'_mask')
                    if kind == 'visible' and key == child['geometry_mask']:
                        continue
                    if key is not None:
                        path=destination/f'{number:05d}-{kind}.png'
                        Image.fromarray(archive[key]).save(path)
                        urls[kind]=_relative(path,root)
                info=dict(kind=parent['kind'],parent_id=parent['parent_id'],**child)
                label=parent['kind']+' | '+child['child_id']
                options.append('<option data-geometry="'+html.escape(urls.get('geometry',''),quote=True)+
                    '" data-visible="'+html.escape(urls.get('visible',''),quote=True)+'" data-info="'+
                    html.escape(json.dumps(info,ensure_ascii=False),quote=True)+'">'+html.escape(label)+'</option>')
    finally:archive.close()
    entry_rows=''.join('<tr>'+''.join('<td>'+html.escape(str(e.get(k)))+'</td>' for k in
        ('entry_id','entry_score','class_probabilities','appearance','symbol_status'))+'</tr>' for e in index['entries'])
    out='<h4>原生系列与类别概率</h4><div class="scroll"><table><tr><th>Entry</th><th>Existence</th><th>Class probabilities</th><th>Appearance</th><th>Legend symbol</th></tr>'+entry_rows+'</table></div>'
    if not options:return out+'<p>没有公开预测 child；不生成占位实例。</p>'
    return out+'<div class="instance-viewer"><h4>逐 child 掩码与筛选分数</h4><select class="instance-select">'+''.join(options)+\
        '</select><pre class="instance-info"></pre><div class="gallery"><figure><img class="instance-geometry" loading="lazy"><figcaption>Geometry · 原生掩码（柱为端界）</figcaption></figure><figure><img class="instance-visible" loading="lazy"><figcaption>Visible · 独立可见支撑</figcaption></figure></div></div>'


def _gt_gallery(reference, image_path, asset, root, img):
    """Native artist-alpha references only; no invented visible/axis/entry GT."""
    import numpy as np
    from PIL import Image
    from .contracts.digest import sha256_file
    mask_asset=reference.get('mask_asset')
    if not mask_asset:return '<p>没有原生 GT 掩码档案；不生成替代 GT。</p>'
    source=Path(mask_asset['path'])
    if sha256_file(source)!=mask_asset['sha256']:raise ValueError('GT_mask_reference_hash_mismatch')
    base=np.asarray(_rgb(image_path)).astype(float)
    layers={}
    with np.load(source,allow_pickle=False) as masks:
        for i,series in enumerate(reference['series']):
            key=series.get('mask_key');family=series.get('family')
            if not key:continue
            mask=masks[key]
            if mask.shape!=base.shape[:2] or mask.dtype!=np.uint8:raise ValueError('GT_mask_shape_or_dtype_mismatch')
            pixels=layers.setdefault(family,base.copy())
            alpha=(mask.astype(float)/255*.7)[...,None]
            pixels[:]=pixels*(1-alpha)+np.asarray(PALETTE[i%len(PALETTE)])*alpha
    out='<h3>原生 GT 视觉对照（全原图坐标）</h3><p>这些是独立 artist 的 amodal alpha；遮挡、线宽、点标记与预测 geometry/visible 的含义不同，颜色不表示实例匹配。没有可靠的 axis/entry GT，因此不报告它们的 Mask F1。</p><div class="gallery">'
    for family,pixels in layers.items():
        path=asset/('gt-'+str(family)+'.png')
        Image.fromarray(np.rint(pixels).clip(0,255).astype(np.uint8)).save(path)
        out+=img(path,'GT '+str(family)+' · isolated amodal artist alpha')
    return out+'</div>'


def _metric_rows(evaluation):
    """Compact scalar summary only: never embed row inventories or schema trees."""
    rows=[]
    def visit(value,prefix='',depth=0):
        if not isinstance(value,dict) or depth>3:return
        for key,item in value.items():
            name=(prefix+'.'+str(key)).strip('.')
            if key.lower() in {'gt','ground_truth','records','rows','predictions','schema','state_dict'}:continue
            if item is None or isinstance(item,(str,bool,int,float)):
                if len(str(item))<240:rows.append((name,item))
            elif isinstance(item,dict):visit(item,name,depth+1)
    visit(evaluation)
    return rows[:80]


def _evaluation_overview(evaluation):
    summary=(evaluation.get('benchmark_subset') or {}).get('summary',{})
    if not summary:return '<p>无可用的 benchmark 评价汇总。</p>'
    counts=summary.get('counts',{});cal=summary.get('calibration_quality',{})
    def fraction(n,d):return f'{n}/{d} ({100*n/d:.2f}%)' if d else '—（无有效分母）'
    rows=[('输入面板范围覆盖',fraction(counts.get('matched_panels',0),counts.get('target_panels',0)),'检测框匹配或 single 整图对应唯一 GT 面板；不代表检测成绩'),
          ('检测面板召回',fraction(counts.get('detector_matched_panels',0),counts.get('detector_target_panels',0)),'仅实际运行检测的样本；整图直通不计入'),
          ('检测面板精确率',fraction(counts.get('detector_matched_panels',0),counts.get('detector_predicted_panels',0)),'框 IoU ≥ 0.5；整图直通无检测成绩'),
          ('布局分类正确',fraction(counts.get('layout_correct_samples',0),counts.get('layout_assessed_samples',0)),'独立布局观察对照原生 GT 面板结构'),
          ('图像家族判断',fraction(counts.get('chart_family_exact_panels',0),counts.get('chart_family_assessed_panels',0)),'仅已匹配且家族观察完整的面板'),
          ('系列数量完全一致',fraction(counts.get('series_count_exact_panels',0),counts.get('target_panels',0)),'数量一致不代表身份正确'),
          ('有 GT 验证行的样本',fraction(summary.get('source_publication_count',0),summary.get('expected_samples',0)),'该图至少有一行满足 5% GT 容差'),
          ('可评价线性数值轴',fraction(cal.get('assessed_axes',0),cal.get('target_linear_numeric_axes',0)),'held/未到达仍留在 GT 分母；分类轴及次轴不评'),
          ('已评价轴方向正确',fraction(cal.get('direction_correct_axes',0),cal.get('assessed_axes',0)),'对照独立 oracle 变换'),
          ('已评价轴最大误差 ≤ 1% 量程',fraction(cal.get('within_one_percent_axes',0),cal.get('assessed_axes',0)),'每轴固定 17 个探针，覆盖整个 GT 量程')]
    unit=summary.get('category_unit_quality',{})
    if unit.get('target_panels'):
        rows.append(('混合图类别单位 X 轴',fraction(unit['assessed_panels'],unit['target_panels']),'GT 按从左到右的类别位置编号，相邻类别相距一个单位'))
        error=unit.get('max_abs_category_units')
        rows.append(('类别中心最大绝对误差',f'{error:.4f}' if error is not None else '—','以类别间距为单位，在 GT 类别中心检查已标定的曲线和散点 X 轴'))
    rmse=cal.get('mean_axis_rmse_fraction_range')
    rows.append(('标定 RMSE / 轴量程（轴宏平均）',f'{100*rmse:.4f}%' if rmse is not None else '—','仅已评价轴；不是系列数据恢复误差'))
    rows.append(('系列级数值 / 实例 Mask 质量','未评价','未建立独立系列身份对应；GT amodal 与预测 visible 定义不同'))
    return '<h2>F2D · 选中样本的 GT 事后指标</h2><table><tr><th>指标</th><th>结果</th><th>分母 / 含义</th></tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'


def coverage_rows(records, calibration_audit, *, evaluation=None):
    """Fixed-denominator coverage over every selected sample, never a subset.

    Counts are execution facts about this run. Percentages use the whole run as
    the denominator, so a released subset can never read as full recovery.
    """
    total=len(records)
    def cell(count):return f'{count}/{total} ({(100.*count/total if total else 0):.2f}%)'
    def tally(key):
        counts={}
        for record in records:counts[record.get(key)]=counts.get(record.get(key),0)+1
        return counts
    roles=tally('role');statuses=tally('status')
    rows=[('Selected samples',str(total),''),('Datasets / roles',str(len(roles)),', '.join(f'{k}: {v}' for k,v in sorted(roles.items())))]
    for status in ('complete','partial','held','failed'):
        rows.append((f'Execution status {status}',cell(statuses.get(status,0)),'execution status is not a quality result'))
    released=[r for r in records if (r.get('released_count') or 0)>0]
    rows.append(('Samples with at least one released row',cell(len(released)),'released rows are gated predictions, not verified recovery'))
    rows.append(('Candidate rows total',str(sum(r.get('candidate_count') or 0 for r in records)),''))
    rows.append(('Released rows total',str(sum(r.get('released_count') or 0 for r in records)),''))
    calibration_counts={}
    for entry in calibration_audit:
        key=(entry.get('calibration_status'),entry.get('reason'))
        calibration_counts[key]=calibration_counts.get(key,0)+1
    for (status,reason),count in sorted(calibration_counts.items(),key=lambda kv:-kv[1]):
        rows.append((f'Axis calibration {status}'+(f' · {reason}' if reason else ''),str(count),'axes are counted per view measurement'))
    inverted=[e for e in calibration_audit if (e.get('axis_direction') or {}).get('opposes_screen_reading_convention')]
    rows.append(('Axes measured against the usual reading convention',str(len(inverted)),
        'sign rests on the observation; the run opted in via measure.allow_declared_inverted_axes' if inverted else 'none in this run'))
    return rows


def limitation_notes(records, calibration_audit, evaluation):
    """Explicit scope statements. A complete execution says nothing about accuracy."""
    notes=['Source-image recovery coverage is UNKNOWN: no independent coverage evaluation was performed for this run.',
           'Execution status reports processing gates only (complete/partial/held/failed are not accuracy or quality scores).',
           'ISeg quality metadata is recorded by the model, not validated by F2D; published Mask support is prediction evidence.']
    reasons={e.get('reason') for e in calibration_audit if e.get('reason')}
    if any((entry.get('axis_direction') or {}).get('advisory_conflict') for entry in calibration_audit) or \
       any((entry.get('direction_evidence') or {}).get('advisory_conflict') for entry in calibration_audit):
        notes.append('At least one axis was measured from the printed tick labels while the model declared the opposite value '
                     'direction; the sign follows the printed labels because live runs showed the declaration tracking the '
                     'reading direction, and the disagreement is recorded with the axis.')
    if 'declared_inverted_axis_requires_opt_in' in reasons:
        notes.append('At least one axis grows against the usual reading convention and was held because this run did not opt in '
                     '(measure.allow_declared_inverted_axes); the declaration and a reversed transcription are indistinguishable.')
    if any(e.get('reason')=='axis_value_direction_not_observed' for e in calibration_audit):
        notes.append('At least one axis carried no readable value direction, so its sign was not assumed.')
    if not any(str(r.get('role'))=='benchmark' for r in records):
        notes.append('No sample in this run declares the benchmark role, so no ground-truth evaluation was written; the report contains no GT comparison.')
    elif not evaluation or not any(s.get('evaluation',{}).get('status')=='evaluated' for s in evaluation.get('samples',[])):
        notes.append('The ground-truth evaluation is absent or failed for this run; see the evaluation audit for the recorded error.')
    notes.append('Legend context images are derived symbol-Mask context with fixed padding, not a certified legend ROI.')
    return notes


def write_report(run_dir, records, evaluation):
    """Return report.html; records use sample_id/role/group and three file paths.

    trace_dir is the sample's Pipeline output directory inside run_dir. A missing
    prediction is rendered as a failed sample; one bad archive does not erase
    other evidence. Known dataset roles receive two prediction-only plots; an
    empty/blocked pipeline stays visibly empty rather than receiving GT values.
    """
    root=Path(run_dir).resolve();root.mkdir(parents=True,exist_ok=True)
    records=list(records);ids=[str(r['sample_id']) for r in records]
    if len(ids)!=len(set(ids)):raise ValueError('Report sample IDs must be unique')
    if isinstance(evaluation,(str,Path)):
        evaluation_path=Path(evaluation)
        evaluation=_read(evaluation_path if evaluation_path.is_absolute() else root/evaluation_path)
    evaluation=evaluation or {}
    if evaluation.get('format')=='f2d-chartinfo-evaluation.v1':
        from .chartinfo_report import write_chartinfo_report
        return write_chartinfo_report(root,records,evaluation)
    if records and all(r['role']=='partial_reference' for r in records):
        from .starry_report import write_starry_report
        return write_starry_report(root,records,evaluation)
    manifest_path=root/'run_manifest.json'
    if records and all(r['role']=='benchmark' for r in records) and manifest_path.exists() and _read(manifest_path).get('command')=='batch':
        from .benchmark_report import write_benchmark_report
        return write_benchmark_report(root,records,evaluation)
    assets=_owned_directory(root/'report_assets',root);cards=[];summary=[];all_rows=[];all_provider_traces=[];all_axis_audit=[];contact=[];html_escape=lambda x:html.escape(str(x),quote=True)
    evaluated={s['sample_id']:s for s in evaluation.get('samples',[])}
    selection_path=root/'selection-audit.json'
    selection_info={s['sample_id']:s for s in _read(selection_path).get('samples',[])} if selection_path.is_file() else {}
    def img(path,caption):return '<figure><img loading="lazy" src="'+_relative(path,root)+'" alt="'+html_escape(caption)+'"><figcaption>'+html_escape(caption)+'</figcaption></figure>'
    for record in records:
        sid=str(record['sample_id']);role=str(record['role']);slug=_slug(sid);asset=_owned_directory(assets/slug,root)
        trace=Path(record['trace_dir']);trace=trace if trace.is_absolute() else root/trace
        diagnostics=_owned_directory(trace/'diagnostics',root)
        prediction=Path(record['prediction_path']);prediction=prediction if prediction.is_absolute() else root/prediction
        if prediction.is_dir():prediction=prediction/'result.json'
        errors=[];links=[];stage_panels={n:[] for n in range(1,7)};provider_traces=[];legend_audit=[];inheritance_audit=[];axis_audit=[]
        try:result=_read(prediction)
        except Exception as exc:result=dict(status='failed',views=[],error=f'Prediction unavailable: {type(exc).__name__}: {exc}')
        image_path=Path(record['image_path']);image_path=image_path if image_path.is_absolute() else root/image_path
        try:
            original=asset/'original.png';_rgb(image_path).save(original)
        except Exception as exc:
            errors.append(f'Input image unavailable: {exc}');original=_placeholder(asset/'original.png',errors[-1])
        contact.append('<button type="button" data-sample="'+str(len(contact))+'"><img loading="lazy" src="'+_relative(original,root)+'"><span>'+html_escape(sid)+' · '+html_escape(result.get('status','unknown'))+'</span></button>')
        for path in (prediction,trace/'layout_observation.json',trace/'crop_manifest.json',trace/'provider_traces.json'):
            if path.is_file():
                copy=_snapshot(path,asset/path.name);links.append('<a href="'+_relative(copy,root)+'">'+html_escape(path.name)+'</a>')
        try:
            if (trace/'provider_traces.json').is_file():provider_traces=_read(trace/'provider_traces.json')
            if not isinstance(provider_traces,list):raise ValueError('Provider traces must be a list')
        except Exception as exc:errors.append(f'Provider receipts unavailable: {exc}');provider_traces=[]
        all_provider_traces.extend(provider_traces)
        performance=_performance_summary(provider_traces)
        stage_panels[3].append(_details('HTTP timings and token usage by task (missing evidence remains null)',performance))
        stage_panels[3].append(_details(
            'All raw responses / transport and decoder status (rejections retained)',_provider_summary(provider_traces)))
        manifest={}
        try:
            if (trace/'crop_manifest.json').is_file():manifest=_read(trace/'crop_manifest.json')
            else:manifest={'views':[v.get('view',{}) for v in result.get('views',[])]}
            overlay=_source_overlay(original,manifest,diagnostics/'source-boxes.png')
            if not manifest.get('detections') and not manifest.get('views') and not result.get('routing'):errors.append('No detection/crop boxes available')
        except Exception as exc:errors.append(f'Box overlay failed: {exc}');overlay=_placeholder(diagnostics/'source-boxes.png',errors[-1])
        galleries={n:'' for n in range(1,7)}
        overlay_caption=('Full-source view boundary with the recorded source-to-view transform.' if result.get('routing',{}).get('decision')=='single_full_image' else
            'Layout held: no detector or materialized view.' if result.get('routing') else 'Derived detection overlay: orange detection boxes; cyan crop boxes. Not a model input.')
        galleries[1]=img(original,'Input preview (explicit alpha composited on white)')+img(_snapshot(overlay,asset/'source-boxes.png'),overlay_caption)
        provenance=list(result.get('model_quality',[]));view_summaries=[];recall_diagnostics=[]
        stage_panels[1].append(_details('Detector candidates and filtering diagnostics (not measured data)',manifest))
        if result.get('routing'):
            stage_panels[1].append(_details('Layout observation and routing decision · no bounding boxes inferred',dict(observation=result.get('layout_observation'),routing=result['routing'])))
        for view in result.get('views',[]):
            vid=str(view.get('view_id','view'));view_diag=_owned_directory(diagnostics/_slug(vid),root)
            crop_path=view.get('view',{}).get('image_path')
            if crop_path:
                try:
                    crop=Path(crop_path);crop=crop if crop.is_absolute() else trace/crop
                    galleries[1]+=img(_snapshot(crop,asset/(_slug(vid)+'-crop'+crop.suffix)),vid+(' · Whole-image model input, unchanged extent' if view.get('view',{}).get('view_origin')=='single_full_image' else ' · Actual crop bytes'))
                except Exception as exc:errors.append(f'{vid}: Crop unavailable: {exc}')
            semantic=view.get('semantic')
            semantic_path=trace/'views'/vid/'mask'/'semantic.json'
            if semantic_path.is_file():
                semantic=_read(semantic_path);snapshot=_snapshot(semantic_path,asset/(_slug(vid)+'-semantic.json'))
                links.append('<a href="'+_relative(snapshot,root)+'">'+html_escape(vid+' semantic.json')+'</a>')
            stage_panels[3].append('<h4>'+html_escape(vid)+' · Host semantic result</h4>'+_details(
                'Committed semantic (or unavailable after validation failure)',semantic)+_details(
                'View status and failures',{k:view[k] for k in ('status','reason','error','chart_type') if k in view})+_details(
                'View stage timings (nested stages are not additive)',view.get('stage_timings',[])))
            try:
                bindings=_snapshot_matching(trace,vid,asset,_slug(vid))
                if bindings:
                    links.append('<a href="'+_relative(bindings,root)+'">'+html_escape(vid+' bindings.json')+'</a>')
                    document=_read(bindings)
                    panels,receipts=_legend_binding_panels(bindings,trace/'views'/vid/'mask'/'bindings.json',provider_traces,root,img,view)
                    legend_audit.extend(dict(view_id=vid,**r) for r in receipts if r['record_kind']=='legend')
                    inheritance_audit.extend(dict(view_id=vid,**r) for r in receipts if r['record_kind']=='instance')
                    heading='Legend-only observation and program inheritance'
                    explanation='HTTP receipts identify actual legend inputs; child geometry and visible Masks remain local CV evidence.'
                    stage_panels[2].append('<h4>'+html_escape(vid+' · '+heading)+'</h4><p>Native grayscale PNGs are byte-preserving copies; brightness is Mask support. '+explanation+'</p>'+panels+
                                        _details('Complete identity binding receipt',document))
                else:stage_panels[2].append('<h4>'+html_escape(vid)+' · Legend observation</h4><p class="reason">No archived legend binding evidence.</p>')
            except Exception as exc:errors.append(f'{vid}: Binding evidence snapshot failed: {exc}')
            overlay = trace/'views'/vid/'mask'/'coordinate_overlay.png'
            for filename, label in [('tick-original.png','独立 tick 原始预测'),('tick-extended.png','独立 tick 定向延长')]:
                layer = overlay.parent/filename
                if layer.is_file():
                    stage_panels[4].append(img(_snapshot(layer,asset/(_slug(vid)+'-'+filename)), vid+' · '+label))
            if overlay.is_file():
                stage_panels[4].append(img(_snapshot(overlay,asset/(_slug(vid)+'-coordinate-overlay.png')),
                    vid+' · 坐标读取输入：青色轴掩码、粉色 x 轴槽、蓝色 y 轴槽'))
            for sheet in sorted(overlay.parent.glob('axis-*-crops.png')):
                stage_panels[4].append(img(_snapshot(sheet,asset/(_slug(vid)+'-'+sheet.name)),
                    vid+' · '+sheet.stem+' · 逐槽审核输入，每格左侧为原图局部，右侧标出该槽'))
            panels,calibrations=_axis_panels(view);axis_audit.extend(dict(view_id=vid,**r) for r in calibrations)
            all_axis_audit.extend(dict(sample_id=sid,view_id=vid,**r) for r in calibrations)
            stage_panels[4].append('<h4>'+html_escape(vid)+'</h4>'+panels)
            index_path=view.get('mask_index') or next((b.get('mask_index') for b in view.get('branches',[]) if b.get('mask_index')),None)
            if not index_path:
                candidates=[trace/'views'/vid/'mask'/'mask_index.json',trace/'views'/vid/'mask'/'raw_masks'/'inference.json']
                index_path=next((p for p in candidates if p.resolve().is_relative_to(trace.resolve()) and p.is_file()),None)
            try:
                if not index_path:raise ValueError(_reason_text(view) or 'No ISeg Mask archive for this view')
                index_path=Path(index_path)
                if not index_path.is_absolute():index_path=trace/index_path
                outputs,counts,quality=_mask_overlays(view,index_path,view_diag)
                provenance.append(dict(view_id=vid,**quality));view_summaries.append(dict(view_id=vid,counts=counts,status='rendered'))
                for name,path in outputs:galleries[2]+=img(_snapshot(path,asset/(_slug(vid)+'-'+name+'.png')),vid+' · Derived '+name+' Mask overlay — visualization only, NOT sent to VLM')
                snapshot=_snapshot_mask_archive(index_path,asset,_slug(vid))
                stage_panels[2].append(_instance_gallery(index_path,asset,_slug(vid),root))
                local=_read(snapshot)
                native=local.get('native_export')
                if native:
                    native_path=snapshot.parent/local['mask_root']/native['file']
                    links.append('<a href="'+_relative(native_path,root)+'">'+html_escape(vid+' ISeg native prediction (before view exclusions)')+'</a>')
                diagnostic=local.get('diagnostics')
                if diagnostic is not None:
                    recall_diagnostics.append(dict(view_id=vid,evidence=diagnostic))
                    stage_panels[2].append(_details('ISeg selection / probability / Mask consistency diagnostics — NOT recovered measurements',diagnostic))
                    probability=diagnostic.get('probability_archive',{})
                    if probability.get('file'):
                        probability_path=snapshot.parent/local['mask_root']/probability['file']
                        links.append('<a href="'+_relative(probability_path,root)+'">'+html_escape(vid+' diagnostic probability grids (model canvas; NOT measurement Mask)')+'</a>')
                links.append('<a href="'+_relative(snapshot,root)+'">'+html_escape(vid+' mask index')+'</a>')
            except Exception as exc:
                reason=f'{vid}: {type(exc).__name__}: {exc}';errors.append(reason)
                path=_placeholder(view_diag/'unavailable.png',reason);galleries[2]+=img(_snapshot(path,asset/(_slug(vid)+'-unavailable.png')),reason)
                view_summaries.append(dict(view_id=vid,status='unavailable',reason=reason))
        if not result.get('views'):
            reason=_reason_text(result) or 'No views produced';errors.append(reason)
            path=_placeholder(diagnostics/'no-views.png',reason);galleries[1]+=img(_snapshot(path,asset/'no-views.png'),reason)
            stage_panels[2].append('<p class="reason">No view reached legend binding.</p>')
            stage_panels[4].append('<p class="reason">No view reached axis calibration.</p>')
        reconstruction=None;candidate_reconstruction=None
        if role in {'benchmark','showcase','historical'}:
            try:
                path,info=_reconstruct(result,root/'reconstruction'/(_file_id(sid)+'-candidate.png'),candidates=True)
                candidate_reconstruction=dict(path=str(path.relative_to(root)),**info)
                galleries[5]+=img(path,'CANDIDATE — NOT VALIDATED / NOT FOR USE · stored candidate values only, no GT')
            except Exception as exc:
                reason=f'Candidate reconstruction unavailable: {exc}';errors.append(reason)
                path=_placeholder(root/'reconstruction'/(_file_id(sid)+'-candidate.png'),'CANDIDATE / NOT VALIDATED: '+reason)
                galleries[5]+=img(path,reason);candidate_reconstruction=dict(status='failed',reason=reason,path=str(path.relative_to(root)))
            try:
                path,info=_reconstruct(result,root/'reconstruction'/(_file_id(sid)+'.png'));reconstruction=dict(path=str(path.relative_to(root)),**info)
                galleries[6]+=img(path,'RELEASED reconstruction · rows explicitly passed publication gates only')
            except Exception as exc:
                reason=f'Reconstruction unavailable: {exc}';errors.append(reason)
                path=_placeholder(root/'reconstruction'/(_file_id(sid)+'.png'),reason);galleries[6]+=img(path,reason)
                reconstruction=dict(status='failed',reason=reason,path=str(path.relative_to(root)))
        rows=_rows(record,result);all_rows.extend(rows);released=sum(r['released'] for r in rows)
        if any(type(result.get(k)) is int and result[k]!=n for k,n in (('candidate_count',len(rows)),('released_count',released))):
            errors.append('Pipeline summary counts disagree with stored rows; report counts use the stored rows')
        reasons='; '.join(dict.fromkeys(filter(None,[_reason_text(result),*errors])))
        item=dict(sample_id=sid,role=role,group=record.get('group'),status=result.get('status','unknown'),
                  candidate_count=len(rows),released_count=released,reported_candidate_count=result.get('candidate_count'),
                  reported_released_count=result.get('released_count'),reason=reasons,views=view_summaries,
                  model_quality=provenance,reconstruction=reconstruction,candidate_reconstruction=candidate_reconstruction,
                  legend_transmissions=legend_audit,instance_inheritance=inheritance_audit,axis_calibrations=axis_audit,
                  stage_timings=result.get('stage_timings',[]),view_stage_timings=[dict(view_id=v.get('view_id'),
                    stages=v.get('stage_timings',[])) for v in result.get('views',[])],
                  elapsed_seconds=record.get('elapsed_seconds'),performance=performance,diagnostic_recall=recall_diagnostics,
                  **_quality_assessment(result))
        summary.append(item)
        quality=[];seen=set()
        for p in provenance:
            identity=(p.get('checkpoint_sha256'),p.get('view_id'),p.get('quality_status'))
            if identity in seen:continue
            seen.add(identity)
            quality.append(' / '.join([str(p.get('view_id','model')),str(p.get('backend','ISeg')),str(p.get('architecture','architecture not recorded')),
                'quality status: '+str(p.get('quality_status','unknown')),'checkpoint SHA-256: '+str(p.get('checkpoint_sha256','not recorded'))]))
        body='<h2>'+html_escape(sid)+'</h2><p>'+html_escape(f'{role} · {record.get("group","")} · execution {item["status"]} · source coverage unknown · candidates {len(rows)} · released {released}')+'</p>'
        if sid in selection_info:
            selected=selection_info[sid]
            body+='<p>推理前选样分类（仅用于报告）：'+html_escape(' / '.join(str(selected.get(k)) for k in ('layout','chart_family','chart_subtype','subgroup','complexity_tier')))+' · GT series count '+html_escape(selected.get('series_count'))+'</p>'
        short_reason=reasons[:1600]+(' … See trace for full details.' if len(reasons)>1600 else '')
        body+='<p class="reason">'+html_escape(short_reason or 'No blocking reason reported')+'</p>'
        body+='<p class="quality">'+html_escape(' | '.join(quality) or 'No ISeg model quality metadata recorded')+'</p>'
        body+='<p>'+' · '.join(links)+'</p>'
        body+=_stage_table(result)
        sample_eval=evaluated.get(sid,{}).get('evaluation',{})
        if sample_eval:
            body+='<h3>F2D · 本样本 GT 事后指标</h3><table>'+''.join('<tr><td>'+html_escape(k)+'</td><td>'+html_escape(v)+'</td></tr>' for k,v in _metric_rows(sample_eval))+'</table>'+_details('完整逐样本评价（匹配及未匹配项）',sample_eval)
            try:body+=_gt_gallery(sample_eval.get('visual_reference',{}),image_path,asset,root,img)
            except Exception as exc:
                errors.append('GT reference: '+str(exc))
                body+='<p class="reason">GT reference unavailable: '+html_escape(exc)+'</p>'
        body+=_details('Execution, predicted inventory and source quality are separate',dict(
            execution_status=item['status'],**_quality_assessment(result)))
        body+=_details('Sample stage timings (measured wall time; no missing phase inferred)',dict(
            sample_elapsed_seconds=item['elapsed_seconds'],stage_timings=item['stage_timings']))
        titles=('Source, layout routing and actual model input','ISeg structure, legend-only inputs and child inheritance',
                'Raw VLM output and Host semantic/binding result','Axis slots and numerical calibration',
                'CANDIDATE reconstruction — NOT VALIDATED / NOT FOR USE','RELEASED reconstruction')
        for number,title in enumerate(titles,1):
            body+='<h3>'+str(number)+' · '+html_escape(title)+'</h3>'
            body+='<div class="gallery">'+galleries[number]+'</div>'+''.join(stage_panels[number])
        cards.append('<section class="sample-card" id="sample-'+str(len(cards))+'">'+body+'</section>')
        (diagnostics/'report-diagnostics.json').write_text(json.dumps(item,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    _write_csv(root/'candidates.csv',all_rows,ROW_FIELDS)
    _write_csv(root/'released.csv',[row for row in all_rows if row['released']],ROW_FIELDS)
    _write_csv(root/'summary.csv',summary,('sample_id','role','group','status','coverage_status','prediction_inventory_status','candidate_count','released_count','elapsed_seconds','reason'))
    run_manifest=_read(root/'run_manifest.json') if (root/'run_manifest.json').is_file() else {}
    initialization=dict(elapsed_seconds=run_manifest.get('model_initialization_seconds'),
        stages=run_manifest.get('initialization_timings',[]),scope=run_manifest.get('initialization_timing_scope',
            'not_recorded; external VLM server startup cannot be inferred'))
    aggregate_performance=_performance_summary(all_provider_traces)
    (root/'report-summary.json').write_text(json.dumps(dict(format='f2d-review-report.v1',samples=summary,
        initialization=initialization,performance=aggregate_performance,**_quality_assessment({})),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (assets/'evaluation.json').write_text(json.dumps(evaluation,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    metric_rows=''.join('<tr><td>'+html_escape(k)+'</td><td>'+html_escape(v)+'</td></tr>' for k,v in _metric_rows(evaluation))
    summary_rows=''.join('<tr>'+''.join('<td>'+html_escape(item[k])+'</td>' for k in ('sample_id','role','group','status','coverage_status','candidate_count','released_count'))+'</tr>' for item in summary)
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>F2D run review</title>
<style>body{font:15px/1.6 system-ui,sans-serif;color:#202a3a;background:#f5f7fa;margin:0}main{max-width:1500px;margin:auto;padding:32px}h1,h2{line-height:1.3}section{background:white;border:1px solid #dce2ea;border-radius:12px;padding:24px;margin:28px 0}table{border-collapse:collapse;width:100%;background:white}td,th{border:1px solid #dce2ea;padding:8px;text-align:left;overflow-wrap:anywhere}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}figure{margin:0;border:1px solid #e0e5ed;background:#fafbfd;padding:10px}img{display:block;width:100%;height:auto;max-height:650px;object-fit:contain}figcaption{font-size:13px;color:#536174;margin-top:8px;overflow-wrap:anywhere}.reason{color:#8b3e1e;overflow-wrap:anywhere}.quality{font:12px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}a{color:#1765b6}p{max-width:1300px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:560px;overflow:auto;padding:14px;background:#f3f5f7}details{margin:14px 0;border:1px solid #dce2ea;padding:12px}summary{cursor:pointer;font-weight:600}h3{margin-top:28px}</style><main><h1>F2D run review</h1>
<p>Actual predictions and archived Masks. Native transmitted images, locally prepared images, and derived overlays are explicitly distinguished. Candidate reconstruction is NOT VALIDATED and is separate from released reconstruction. Both use stored prediction rows only, never GT; absent finite values remain empty. Curve samples are points without invented links across gaps. Execution complete means the predicted inventory passed processing gates. Source-image recovery coverage remains UNKNOWN without an independent coverage evaluation; a small released subset does not establish full recovery.</p>
<p>ISeg supplies each series and its child identities. The V2 model exposes no legend-symbol mask, so the printed series label remains unobserved. CV measures children with registered masks and a resolved coordinate system.</p>
<p><a href="summary.csv">Summary CSV</a> · <a href="candidates.csv">Candidate rows CSV</a> · <a href="released.csv">Released rows CSV</a> · <a href="report-summary.json">Report audit</a> · <a href="report_assets/evaluation.json">Evaluation audit</a></p>'''
    coverage=coverage_rows(records,all_axis_audit,evaluation=evaluation)
    coverage_rows_html=''.join('<tr><td>'+html_escape(name)+'</td><td>'+html_escape(value)+
        '</td><td>'+html_escape(note)+'</td></tr>' for name,value,note in coverage)
    document+='<h2>Coverage of this run (fixed denominator: every selected sample)</h2>'
    document+='<table><tr><th>Quantity</th><th>Count over the whole run</th><th>Reading</th></tr>'+coverage_rows_html+'</table>'
    links=['<a href="run_manifest.json">Run manifest</a>'] if (root/'run_manifest.json').is_file() else []
    if (root/'prediction_manifest.jsonl').is_file():links.append('<a href="prediction_manifest.jsonl">Per-sample manifest</a>')
    for name,label in [('acceptance.json','验收范围与代码回执'),('verification.txt','工程测试回执'),('vlm-service-receipt.json','VLM 服务回执'),('report-validation.json','报告资源检查')]:
        if (root/name).is_file():links.append('<a href="'+name+'">'+label+'</a>')
    if links:document+='<p>'+' · '.join(links)+'</p>'
    document+=_details('Limitations and scope of this report',{'notes':limitation_notes(records,all_axis_audit,evaluation),
        'coverage_status':'unknown','quality_assessment':_quality_assessment({})})
    document+=_evaluation_overview(evaluation)
    document+='<details><summary>Per-sample review · 完整状态表</summary><table><tr><th>Sample</th><th>Role</th><th>Group</th><th>Execution status</th><th>Source coverage</th><th>Candidates</th><th>Released</th></tr>'+summary_rows+'</table></details>'
    document+=_details('Local module initialization (external VLM startup excluded)',initialization)
    document+=_details('Recorded HTTP timing and token totals',aggregate_performance)
    if metric_rows:document+='<details><summary>Evaluation summary · 完整标量指标</summary><table>'+metric_rows+'</table></details>'
    selection_path=root/'selection-audit.json'
    if selection_path.is_file():document+=_details('固定选样与类型覆盖（推理前确定）',_read(selection_path))
    document+='<h2>样本总览</h2><div class="contact">'+''.join(contact)+'</div><div class="controls"><label>样本 <select id="sample-select">'+''.join('<option value="'+str(i)+'">'+html_escape(s['sample_id'])+' · '+html_escape(s['status'])+'</option>' for i,s in enumerate(summary))+'</select></label><label><input type="checkbox" id="show-all"> 展开所有样本</label></div>'
    document+=''.join(cards)+'''</main><style>.contact{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}.contact button{cursor:pointer;background:white;border:1px solid #dce2ea;border-radius:8px;padding:8px;font-size:11px}.controls{position:sticky;top:0;background:#eaf0f7;padding:16px;z-index:2;display:flex;gap:20px}select{max-width:100%;padding:7px}.scroll{overflow:auto}.instance-info{max-height:180px}.instance-geometry,.instance-visible{background:#141b22}.sample-card[hidden]{display:none}@media(max-width:800px){.contact{grid-template-columns:repeat(2,1fr)}main{padding:12px}}</style><script>
const picker=document.getElementById('sample-select'),all=document.getElementById('show-all');
function instance(v){const s=v.querySelector('select'),o=s.selectedOptions[0];if(!o)return;v.querySelector('.instance-info').textContent=JSON.stringify(JSON.parse(o.dataset.info),null,2);for(const k of ['geometry','visible']){const im=v.querySelector('.instance-'+k);im.parentElement.hidden=!o.dataset[k];if(o.dataset[k])im.src=o.dataset[k];else im.removeAttribute('src');}}
function show(){document.querySelectorAll('.sample-card').forEach((c,i)=>{c.hidden=!all.checked&&i!==Number(picker.value);if(!c.hidden)c.querySelectorAll('.instance-viewer').forEach(instance);});}
document.querySelectorAll('.instance-select').forEach(s=>s.onchange=()=>instance(s.closest('.instance-viewer')));
document.querySelectorAll('[data-sample]').forEach(b=>b.onclick=()=>{picker.value=b.dataset.sample;show();document.querySelector('.controls').scrollIntoView();});picker.onchange=show;all.onchange=show;show();
</script></html>'''
    path=root/'report.html';path.write_text(document,encoding='utf8');return path

def records_from_run(run_dir):
    """Recover report inputs from a finished run directory, in either layout.

    A batch run declares its samples in prediction_manifest.jsonl. An extract
    run holds one sample directory per invocation; its role stays 'unassigned'
    because no dataset catalogue was consulted, so it can never be mistaken for
    a benchmark sample with ground truth.
    """
    root=Path(run_dir).resolve()
    manifest=root/'prediction_manifest.jsonl'
    if manifest.is_file():
        return [json.loads(line) for line in manifest.read_text(encoding='utf8').splitlines() if line.strip()]
    records=[]
    for child in sorted((p for p in root.iterdir() if p.is_dir()),key=lambda p:p.name):
        result_path=child/'result.json'
        if not result_path.is_file():continue
        result=_read(result_path)
        trace=child/'extraction' if (child/'extraction').is_dir() else child
        records.append(dict(sample_id=child.name,role='unassigned',group=None,
            image_path=result.get('source'),prediction_path=str(result_path),trace_dir=str(trace),
            status=result.get('status','failed'),candidate_count=result.get('candidate_count',0),
            released_count=result.get('released_count',0),source_unchanged=result.get('source_unchanged'),
            stage_timings=result.get('stage_timings',[]),
            elapsed_seconds=sum(t.get('elapsed_seconds',0) for t in result.get('stage_timings',[]) if isinstance(t,dict)),
            coverage_status=result.get('coverage_status'),quality_assessment=result.get('quality_assessment')))
    return records


def run_report(run_dir, *, output=None):
    """Render report.html for an existing run directory; no model is loaded."""
    root=Path(run_dir).resolve()
    records=records_from_run(root)
    if not records:raise ValueError('no_reportable_samples_in_run_directory')
    evaluation_path=root/'evaluation'/'evaluation.json'
    evaluation=_read(evaluation_path) if evaluation_path.is_file() else {}
    return write_report(output or root,records,evaluation)
