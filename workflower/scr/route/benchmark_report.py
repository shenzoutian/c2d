"""File-based full-benchmark report; measurements and GT decisions remain in their producing modules."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from ISeg.ISeg_f2d.storage import Archive
from scr.metric.parent_quality import summarize_quality
from .contracts.results import view_components as _view_components, view_measurements as _view_measurements
from .html_utils import (
    REPORT_STYLE as STYLE,
    csv_safe as _csv_safe,
    fmt_cell as _fmt,
    html_figure as _figure,
    html_link as _link,
    html_table as _table,
    relative_url as _relative,
)
from .io import save_json
from .reporting import ROW_FIELDS, _file_id, _finite, _rgb, _rows


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _mask_assets(index_file, target):
    """Retain native gray coverage and the exact child IDs of each typed parent."""
    index = _read(index_file)
    target.mkdir(parents=True, exist_ok=True)
    archive = Archive(index_file.parent/'masks', index)
    def png(name, raster):
        path = target/name
        Image.fromarray(raster).save(path, compress_level=3)
        return path
    try:
        axis = index['axis_tick']
        output = dict(axis=png('axis-tick.png',archive[axis['mask']]) if axis.get('mask') else None,
                      legends=[],parents=[])
        if axis.get('postprocess') and axis.get('parts',{}).get('tick'):
            output['ticks']=png('ticks-extended.png',archive[axis['parts']['tick']])
        legend_union = np.zeros(archive.shape, np.uint8)
        for entry in index['entries']:
            if 'symbol_mask' not in entry:
                continue
            symbol = archive[entry['symbol_mask']]
            np.maximum(legend_union, symbol, out=legend_union)
            sid = entry['entry_id']
            output['legends'].append(dict(entry_id=sid, path=png('legend-'+_file_id(sid)+'.png', symbol)))
        output['legend'] = png('legend.png', legend_union) if output['legends'] else None
        for parent in index['parents']:
            group = np.zeros(archive.shape, np.uint8)
            for child in parent['children']:
                np.maximum(group, archive[child['geometry_mask']], out=group)
            pid = parent['parent_id']
            output['parents'].append(dict(parent_id=pid, entry_id=parent['entry_id'], kind=parent['kind'],
                child_ids=[c['child_id'] for c in parent['children']],
                path=png('parent-'+_file_id(pid)+'.png', group)))
        return output
    finally:
        archive.close()


def _html_masks(root, folder, dest, view, counts):
    vid = str(view['view_id'])
    index = folder/'mask_index.json'
    if not index.is_file():
        if view.get('mask_index'):
            raise FileNotFoundError(index)
        return f'<h4>{escape(vid)}</h4><p>该视图没有归档分割结果。</p>'
    inventory = _mask_assets(index, dest)
    fig = lambda path, text: _figure(path,root,text)
    parts = []
    crop = view.get('view',{}).get('image_path')
    if crop and Path(crop).is_file() and Path(crop).resolve().is_relative_to(root):
        parts.append(fig(Path(crop),'面板输入'))
    if inventory['axis']:
        parts.append(fig(inventory['axis'],'axis-tick · 轴线与刻度'))
    else:
        parts.append('<p>该面板没有轴刻度预测。</p>')
    if inventory.get('ticks'):
        parts.append(fig(inventory['ticks'],'独立延长刻度'))
    if inventory['legend']:
        parts.append(fig(inventory['legend'],'legend · 全部符号'))
    else:
        parts.append('<p>此视图没有图例符号观测。</p>')
    receipts = {p['parent_id']:p for m in _view_measurements(view) for p in m.get('parents',[])}
    row_counts = {}
    for comp in _view_components(view):
        for cid in comp.get('child_ids',[]):
            rows = [r for r in comp.get('rows',[]) if r.get('child_id')==cid]
            row_counts[comp['group_id'],cid] = (len(rows),sum(r.get('measurement_valid') is True for r in rows))
    parent_rows=[]
    for parent in inventory['parents']:
        children=parent['child_ids']
        pid=parent['parent_id']
        receipt=receipts.get(pid)
        if receipt is not None:
            if sorted(receipt['input_child_ids'])!=sorted(children):
                raise ValueError('measurement_parent_inventory_differs_from_mask:'+pid)
            present=[(c['candidate_count'],c['measured_count']) for c in receipt['child_outcomes']]
            status=receipt['status']
        else:
            present=[row_counts[pid,c] for c in children if (pid,c) in row_counts]
            complete=children and len(present)==len(children) and all(n>0 and n==m for n,m in present)
            status='complete' if complete else 'partial' if any(m for n,m in present) else 'unmeasured' if children else 'empty'
        counts['parents']+=1
        counts['parents_'+status]+=1
        counts['input_children']+=len(children)
        counts['output_children']+=len(present)
        counts['children_with_rows']+=sum(n>0 for n,_ in present)
        counts['children_with_numeric_rows']+=sum(n>0 for _,n in present)
        parts.append(fig(parent['path'],f"{parent['parent_id']} · {parent['kind']} · {len(children)} 个子实例"))
        parent_rows.append([parent['parent_id'], parent['entry_id'],status, ', '.join(children) or '—', len(children),
                            len(present), sum(n>0 for n,_ in present),sum(n>0 for _,n in present)])
    legend_figures=''.join(fig(item['path'],item['entry_id']) for item in inventory['legends'])
    axes=[]
    for measurement in _view_measurements(view):
        for axis_id,calibration in measurement.get('calibrations',{}).items():
            raw=calibration.get('raw',{})
            audit=raw.get('tick_audit') or {}
            selected = [f"slot_{i} · {s['position']:g} px → {s['text']} ({s['confidence']})"
                        for i,s in enumerate(audit.get('slots',[])) if s.get('confidence') and s['status']=='anchor']
            axes.append([axis_id, raw.get('side'), calibration.get('status'),calibration.get('reason') or '—',
                         audit.get('original_labels'), [s.get('text') for s in audit.get('slots',[])],
                         '，'.join(selected) or '—', audit.get('missing_source_indices')])
    return (f'<h4>{escape(vid)} · 分割与子实例流转</h4><div class="mask-subplots">' + ''.join(parts)+'</div>'
            +_table(['父实例','图例入口','CV 测量状态','原生 child ID','输入子实例','测量回执','有候选行','有数值行'],parent_rows)
            +(_table(['轴','位置','标定状态','原因','原图刻度','审核后刻度','数值锚点与配对置信度','缺失标签索引'],axes) if axes else '')
            +('<details><summary>逐图例符号掩码</summary><div class="mask-subplots">'+legend_figures+'</div></details>' if legend_figures else ''))


def _original_png(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if source.suffix.lower() == '.png':
        shutil.copyfile(source,target)
    else:
        _rgb(source).save(target)


def _subset_title(group):
    if isinstance(group,dict):
        return ' / '.join(str(group[k]) for k in ('primary_group','subgroup','complexity_tier') if group.get(k)) or '—'
    return str(group) if group else '—'


def _section(anchor,title,body):
    return f'<section id="{anchor}"><h2>{escape(title)}</h2>{body}</section>'


AUDIT_START='<!-- begin benchmark run audit -->'
AUDIT_END='<!-- end benchmark run audit -->'


def _audit_details(root):
    path=root/'evaluation/run_audit.json'
    if not path.is_file():
        return ''
    audit=_read(path)
    counts=audit['native_to_measurement']
    links=_link(path,root,'完整验收回执')
    inventory=root/audit['parent_child_audit']
    if inventory.is_file():
        links+=' · '+_link(inventory,root,'逐父子身份核对记录')
    summary=(f'<p>验收结果 {_fmt(audit["status"])} · 原生父实例 {counts.get("parents",0)} · 输入子实例 {counts.get("input_children",0)}'
             +f' · 有测量回执 {counts.get("attempted_children",0)} · 有可计算行 {counts.get("numeric_children",0)} · {links}</p>')
    results=audit.get('development_comparison')
    if not results:
        csv=audit.get('csv',{})
        return ('<div id="run-audit"><h3>全量验收</h3>'+summary
                +f'<p>核对样本 {_fmt(audit.get("samples"))} · 候选行 {_fmt(csv.get("candidates_rows"))} · '
                +f'GT 5% 发布行 {_fmt(csv.get("released_rows"))}</p></div>')
    groups=results['groups']
    labels={'development_12':'已用于修复的 12 张','other_488':'其余 488 张'}
    group_rows=[[labels[key],g['samples'],g['rows'],g['matched_at_5'],_pct(g['precision_at_5']),
                 _pct(g['parent_macro_precision_at_5']),g['parents_with_numeric_rows'],
                 _coverage(g),_pct(g['missing_fraction'])] for key,g in groups.items()]
    comparisons=[]
    for item in results['per_sample']:
        rates=[f"{item[step]['matched_at_5']} / {item[step]['rows']}" for step in ('before','same_mask_replay','current')]
        comparisons.append([item['sample_id'],rates[0],rates[1],item['same_mask_replay']['replay_status'],rates[2]])
    return ('<div id="run-audit"><h3>全量验收与上次 12 张复核</h3>'+summary
            +_table(['样本分组','样本数','可计算行','GT 5% 发布行','5% 行加权精度','5% 父实例等权精度','有数值行的父实例数','GT 数据行覆盖率','GT 缺失比例'],group_rows)
            +'<details><summary>12 张样本逐图对比 · GT 5% 命中数 / 可计算行数</summary>'
            +'<p>同掩码回放复用此前归档的分割与语义。旧链路未产生面板时，回放条件记录为 no_baseline_view_or_mask。</p>'
            +_table(['样本','修复前','同掩码回放','回放条件','本轮全链路'],comparisons)+'</details></div>')


def refresh_audit_details(root):
    """Update the existing sample diagnostics in place after the audit JSON is written."""
    page=Path(root)/'report.html'
    html=page.read_text(encoding='utf8')
    if html.count(AUDIT_START)!=1 or html.count(AUDIT_END)!=1:
        raise ValueError('missing_or_duplicate_sample_diagnostics_audit_slot')
    head,_,rest=html.partition(AUDIT_START)
    _,_,tail=rest.partition(AUDIT_END)
    dest=page.with_suffix('.html.audit.tmp')
    dest.write_text(head+AUDIT_START+_audit_details(page.parent)+AUDIT_END+tail,encoding='utf8')
    dest.replace(page)


def _gt_hold_reason(row,parent,assessed,native_ids):
    if not assessed:
        return 'GT_unavailable'
    kind=row['kind']
    if kind == 'bar':
        if row['endpoint_status'] == 'missing_endpoint_mask':
            return 'missing_bar_endpoint_mask'
        if row['endpoint_status'] == 'bar_endpoint_roles_unresolved':
            return 'bar_endpoint_roles_unresolved'
    fields=('start','end') if kind=='bar' else ('x','y')
    missing=[f for f in fields if not _finite(row[f])]
    if missing:
        return 'missing_numeric_'+'_and_'.join(missing)
    if kind=='bar' and row['endpoint_status']!='measured_from_raster':
        return 'bar_endpoint_roles_unverified'
    if row['child_id'] not in native_ids or row['parent_id']!=row['group_id']:
        return 'native_parent_child_identity_mismatch'
    if not parent:
        return 'parent_missing_from_GT_evaluation'
    if not parent.get('gt_series_id'):
        return parent.get('identity_evidence',{}).get('reason') or parent.get('reason') or 'unresolved_parent_identity'
    if parent.get('gt_points')==0:
        return 'GT_parent_has_no_data_rows'
    if kind=='bar' and not row['category'] and not _finite(row['numeric_category_position']):
        return 'bar_category_or_numeric_position_unavailable'
    if kind=='curve':
        return 'no_curve_match_within_GT_5pct'
    return f'no_one_to_one_{kind}_match_within_GT_5pct'


def _export_rows(rec, result, quality, candidates, released):
    accepted = {}
    parents = {}
    held_reasons=Counter()
    for parent in quality.get('parents', []):
        ids = (parent['view_id'], parent['parent_id'])
        parents[ids] = parent
        for ref in parent['verified_row_refs']:
            key = (*ids, ref['child_id'], ref['row_index'])
            if key in accepted:
                raise ValueError(f'duplicate verified row in {rec["sample_id"]}: {key!r}')
            accepted[key] = parent['gt_series_id']
    seen = set()
    for row in _rows(rec, result, with_native_evidence=True):
        parent_id = row['parent_id']
        key = (row['view_id'], parent_id, row['child_id'], row['row_index'])
        parent=parents.get(key[:2],{})
        assessed=quality.get('status','evaluated' if isinstance(quality.get('rows'),int) else '')=='evaluated'
        verdict='verified' if key in accepted else 'held' if assessed else 'unassessed'
        native_ids=row.pop('native_child_ids')
        reason=None if key in accepted else _gt_hold_reason(row,parent,assessed,native_ids)
        if reason is not None:
            held_reasons[reason]+=1
        row.update(gt_series_id=parent.get('gt_series_id'),gt_label=parent.get('gt_label'),released=key in accepted,
                   gt_verdict=verdict,gt_reason=reason,gt_identity_method=parent.get('identity_evidence',{}).get('method'),
                   gt_legend_text_matches=parent.get('legend_text_matches'))
        entry = {name: _csv_safe(value) for name,value in row.items()}
        candidates.writerow(entry)
        if row['released']:
            if key in seen:
                raise ValueError(f'duplicate measured row in {rec["sample_id"]}: {key!r}')
            seen.add(key)
            released.writerow(entry)
    if seen != accepted.keys() or len(seen) != quality.get('matched_at_5', 0):
        raise ValueError(f'GT release count or row identity mismatch in {rec["sample_id"]}')
    return held_reasons


def write_benchmark_report(root, records, evaluation):
    """Render the native benchmark layout while reading one full prediction at a time."""
    (root/'showcase').mkdir(exist_ok=True)
    directory = root/'reconstruction'
    directory.mkdir(exist_ok=True)
    targets = [directory/'candidates.csv', directory/'released.csv']
    with ExitStack() as stack:
        writers = []
        for target in targets:
            stream = stack.enter_context(target.with_suffix('.csv.tmp').open('w', encoding='utf-8-sig', newline=''))
            writer = csv.DictWriter(stream, fieldnames=(*ROW_FIELDS,'parent_id','endpoint_status','numeric_category_position',
                'gt_series_id','gt_label','gt_identity_method','gt_legend_text_matches','gt_verdict','gt_reason'))
            writer.writeheader()
            writers.append(writer)
        report = _render(root, records, evaluation, *writers)
    for target in targets:
        target.with_suffix('.csv.tmp').replace(target)
    return report


def _render(root, records, evaluation, candidate_writer, release_writer):
    samples={s['sample_id']:s for s in evaluation.get('samples',[])}
    manifest=_read(root/'run_manifest.json')
    cfg=manifest.get('config',{})
    cards=[]; partitions=defaultdict(list); layouts=defaultdict(list); families=defaultdict(list)
    stages=defaultdict(list); first_errors=Counter(); statuses=Counter()
    mask_counts=Counter(); inspected=[]; errors=[]; held_reasons=Counter()
    for rec in records:
        sid=rec['sample_id']; key=_file_id(sid)
        path=root/rec['prediction_path']; trace=root/rec['trace_dir']
        result=_read(path)
        sample=samples.get(sid,{}).get('evaluation',{})
        status=result.get('status','unknown')
        statuses[status]+=1
        original=root/'report_assets'/'benchmark_originals'/(key+'.png')
        source=root/rec['image_path']
        if not source.is_file() and rec.get('original_image_path'):
            source=Path(rec['original_image_path'])
        original_display='<p>原始图像未归档。</p>'
        try:
            _original_png(source,original)
            original_display=_figure(original,root,'原始输入图')
        except (ValueError,OSError) as exc:
            errors.append(dict(sample_id=sid,asset='original',error=str(exc)))
        quality=sample.get('numeric_quality',{})
        group_info=samples.get(sid,{}).get('evaluation_group') or rec.get('group')
        reasons=_export_rows(dict(rec,group=group_info), result, quality, candidate_writer, release_writer)
        held_reasons.update(reasons)
        routing=result.get('routing',{})
        origins=Counter(v.get('view',{}).get('panel_provenance',{}).get('method') or v.get('view',{}).get('view_origin','unknown')
                        for v in result.get('views',[]))
        data=dict(sample_id=sid,execution=status,layout=sample.get('layout_quality',{}).get('expected'),
                  group=group_info,candidates=result.get('candidate_count',0),
                  route=routing.get('decision'),panel_origins=origins,origin_matches=sample.get('panel_provenance',{}),
                  quality=quality,counts=sample.get('counts',{}))
        masks=[]; count=Counter()
        for view in result.get('views',[]):
            vid=str(view['view_id'])
            folder=trace/'views'/vid/'mask'
            try:
                masks.append(_html_masks(root,folder,root/'report_assets'/'masks'/key/_file_id(vid),view,count))
            except (ValueError,KeyError,OSError) as exc:
                errors.append(dict(sample_id=sid, view_id=vid,error=str(exc)))
                masks.append(f'<p>掩码读取失败 · {escape(str(exc))}</p>')
        mask_counts.update(count)
        data['instance_counts']=count
        timings=result.get('stage_timings',[])
        for item in timings: stages[item['stage']].append(item)
        failed=next((t['stage'] for t in timings if t.get('status') in ('error','failed')),None)
        if failed or result.get('error') or status=='failed':
            first_errors[failed or result.get('error') or status]+=1
        group=_subset_title(group_info)
        partitions[group].append(data); layouts[data['layout'] or 'unknown'].append(data)
        fams=sorted({s['family'] for s in sample.get('visual_reference',{}).get('series',[]) if s.get('family')})
        families[' + '.join(fams) or 'unknown'].append(data)
        audit=root/'evaluation'/'samples'/(key+'.json')
        save_json(audit, sample)
        links=[_link(audit,root,'本图 GT 评估'), _link(path,root,'预测与测量行')]
        detail=_sample_quality(quality)
        if reasons:
            detail+=('<details><summary>本图未通过 GT 验证的候选行</summary>'
                     +_table(['原因','候选行数'],reasons.most_common())+'</details>')
        if not masks:
            masks.append('<p>'+escape(str(result.get('error') or result.get('reason') or '未产生面板'))+'</p>')
        card=(f'<details class="sample" id="{escape(key)}"><summary>{escape(sid)} · {escape(group)} · '
              f'{escape(status)} · GT 发布 {_fmt(quality.get("matched_at_5"))} 行 / 候选 {data["candidates"]} 行</summary>'
              +'<div class="original">'+original_display+'</div>'
              +f'<p>GT 布局 {_fmt(data["layout"])} · VLM 布局 {_fmt(sample.get("layout_quality",{}).get("observed"))} · '
              +f'路由 {_fmt(data["route"])} · 面板来源 {_fmt(dict(origins))} · 匹配面板 {_fmt(data["counts"].get("matched_panels"))} / GT {_fmt(data["counts"].get("target_panels"))} · '
              +' · '.join(links)+'</p>'+detail+''.join(masks)+'</details>')
        cards.append(card)
        inspected.append(data)
    summary=evaluation.get('benchmark_subset') or {}
    stats=summary.get('summary',{})
    stage_stats={k:dict(calls=len(v),status_counts=dict(Counter(t.get('status') for t in v)),
                        elapsed_seconds=sum(float(t.get('elapsed_seconds') or 0) for t in v))
                 for k,v in stages.items()}
    evaldir=root/'evaluation'
    save_json(evaldir/'stage_metrics.json',dict(stages=stage_stats,instances=dict(mask_counts)))
    save_json(evaldir/'failure_distribution.json',dict(execution_status=dict(statuses),first_error_stage=dict(first_errors),
                                                       candidate_GT_hold_reasons=dict(held_reasons),report_asset_errors=errors))
    total=len(records)
    date=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    model=cfg.get('vlm',{}); weights=cfg.get('iseg',{})
    database=Path(cfg.get('datasets',{}).get('benchmark') or next((r['dataset_path'] for r in records if r.get('dataset_path')), 'benchmark')).name
    overview=(f'<p class="meta">run_id <code>{escape(root.name)}</code> · 数据集 <code>{escape(database)}</code>'
              f' · 生成时间 <code>{date}</code></p><p>预期样本 {manifest.get("selected_count",total)} · 预测文件 {total}'
              f' · GT 已评估 {_fmt(stats.get("evaluated_samples"))} · {_fmt(dict(statuses))}</p><h3>运行模型版本</h3>'
              f'<p class="meta">VLM <code>{_fmt(model.get("model"))}</code> · 服务 <code>{_fmt(model.get("base_url"))}</code>'
              f' · ISeg <code>{_fmt(weights.get("sha256"))}</code></p>')
    rendered=sum((r.get('source') or {}).get('rendered_synthetic') is True for r in records)
    if rendered:
        overview+=f'<p>本批次 {rendered}/{total} 张为基准库生成的渲染图。数值精度和缺失率的适用范围为本次所选图像与原生 GT。</p>'
    sections=[_section('run-overview','运行概览',overview),
              _section('benchmark-partitions',f'唯一基准：{database} 原始数据划分',_group_table(partitions)),
              _section('quality-views','候选质量、发布质量与发布覆盖率',_quality_views(inspected)
                       +'<p>'+_link(root/'reconstruction'/'candidates.csv',root,'下载全部候选行')+' · '
                       +_link(root/'reconstruction'/'released.csv',root,'下载 GT 5% 发布行')+'</p>'),
              _section('summary-metrics','候选质量汇总指标',_metric_cards(stats,inspected)),
              _section('stage-metrics','Stage Metrics Overview',_table(['阶段','调用数','状态分布','累计耗时（秒）'],
                  [[k,v['calls'],v['status_counts'],v['elapsed_seconds']] for k,v in stage_stats.items()])),
              _section('failure-distribution','运行状态与首个异常阶段',
                  _table(['执行状态','样本数'],statuses.items())+_table(['首个异常阶段','样本数'],first_errors.items())
                  +_table(['候选行未通过 GT 验证的原因','候选行数'],held_reasons.most_common())
                  +(_table(['样本','缺失材料','读取异常'],[[r['sample_id'],r.get('view_id') or r.get('asset'),r['error']] for r in errors]) if errors else '')),
              _section('by-chart-type','按图类型分组的指标','<h3>按 GT 布局</h3>'+_group_table(layouts)
                       +_layout_routing_table(layouts)
                       +'<h3>按 GT 图表家族</h3>'+_group_table(families)),
              _section('element-recognition','元素识别',_table(['项目','数量'],[
                  ['预测父实例',mask_counts['parents']],['输入子实例',mask_counts['input_children']],
                  ['全部子实例均有完整数值的父实例',mask_counts['parents_complete']],['部分测量的父实例',mask_counts['parents_partial']],
                  ['有子实例而无数值的父实例',mask_counts['parents_unmeasured']],['零子实例的父实例',mask_counts['parents_empty']],
                  ['返回测量回执的子实例',mask_counts['output_children']],['产生候选行的子实例',mask_counts['children_with_rows']],
                  ['有可用数值的子实例',mask_counts['children_with_numeric_rows']]])),
              _section('benchmark-samples','基准样本：原图与单样本结果（不重绘）',
                       '<p>展开样本查看各面板的独立掩码。父实例图为该父实例全部原生子实例几何掩码的逐像素最大值，灰度保留原始强度。点击图像可查看实际像素。</p>'+''.join(cards)),
              _section('showcase-only','独立展示库：0 张，排除于所有汇总',f'<p>本轮运行范围为 {escape(database)}。</p>'),
              _section('sample-diagnostics','样本诊断（候选证据与重建，不代表已发布）',
                       _table(['样本','布局','输入父实例','空父实例','部分测量的父实例','输入子实例','子实例测量回执','GT 发布行'],[
                            [item['sample_id'],item['layout'],item['instance_counts']['parents'],
                             item['instance_counts']['parents_empty'],item['instance_counts']['parents_partial'],
                             item['instance_counts']['input_children'],item['instance_counts']['output_children'],
                             item['quality'].get('matched_at_5')] for item in inspected])+AUDIT_START+_audit_details(root)+AUDIT_END),
              _section('metric-reference','指标说明',_definitions()+'<p>'+_link(root/'run_manifest.json',root,'运行清单')
                       +' · '+_link(evaldir/'evaluation.json',root,'完整 GT 评估')+' · '+_link(evaldir/'stage_metrics.json',root,'阶段结果')
                       +' · '+_link(evaldir/'failure_distribution.json',root,'异常分布')+'</p>')]
    target=root/'report.html'
    doc=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>F2D 运行报告 — {escape(root.name)}</title><style>{STYLE}</style><main><h1>F2D 运行报告</h1>'+''.join(sections)+'</main></html>'
    tmp=target.with_suffix('.html.tmp');tmp.write_text(doc,encoding='utf-8');tmp.replace(target)
    return target


def _ratio(num, denom):
    return None if not denom else num/denom


def _pct(value):
    return 'N/A' if value is None else f'{value:.2%}'


def _coverage(quality):
    covered=quality.get('covered_gt_points')
    total=quality.get('gt_points')
    return f'{covered}/{total} ({_pct(_ratio(covered,total))})' if covered is not None and total is not None else 'N/A'


def _summary_quality(items):
    observed=[s['quality'] for s in items if isinstance(s['quality'].get('rows'),int)]
    totals=summarize_quality(observed)
    totals['assessed']=sum(q.get('status','evaluated')=='evaluated' for q in observed)
    totals['published_samples']=sum(q['matched_at_5']>0 for q in observed)
    return totals


def _group_table(groups):
    rows=[]
    for group,items in sorted(groups.items()):
        totals=_summary_quality(items)
        source_count=len(items)
        rows.append([group,source_count,sum(s['candidates'] for s in items),totals['rows'],
                     totals['matched_at_5'],_pct(totals['precision_at_2']),_pct(totals['precision_at_5']),
                     _pct(totals['parent_macro_precision_at_5']),totals['parents_with_numeric_rows'],_pct(totals['precision_at_10']),
                     _coverage(totals),_pct(totals['missing_fraction']),
                     f"{totals['published_samples']}/{source_count}"])
    return _table(['分组','样本','候选行','数值行','GT 发布行','2% 精度','5% 行加权精度','5% 父实例等权精度',
                   '有数值行的父实例数','10% 精度','GT 数据行覆盖率','GT 缺失比例','有发布数据的样本'],rows)


def _layout_routing_table(layouts):
    rows=[]
    origin_rows=[]
    for layout,items in sorted(layouts.items()):
        counts=Counter()
        origins=Counter()
        matches=defaultdict(Counter)
        for sample in items:
            counts.update(sample['counts'])
            origins.update(sample['panel_origins'])
            for method, values in sample['origin_matches'].items():
                matches[method].update(values)
        assessed=counts['layout_assessed_samples']
        correct=counts['layout_correct_samples']
        routes=Counter(s['route'] or 'unknown' for s in items)
        rows.append([layout,f'{correct}/{assessed}',_pct(_ratio(correct,assessed)),dict(routes),dict(origins),
                     counts['target_panels'],counts['predicted_panels'],counts['matched_panels'],
                     _pct(_ratio(counts['matched_panels'],counts['target_panels'])),
                     _pct(_ratio(counts['detector_matched_panels'],counts['detector_predicted_panels'])),
                     _pct(_ratio(counts['detector_matched_panels'],counts['detector_target_panels'])),
                     _pct(_ratio(counts['split_matched_panels'],counts['split_predicted_panels'])),
                     _pct(_ratio(counts['split_matched_panels'],counts['split_target_panels']))])
        for method,counts_by_origin in sorted(matches.items()):
            origin_rows.append([layout,method,counts_by_origin['predicted'],counts_by_origin['matched'],
                                _pct(_ratio(counts_by_origin['matched'],counts_by_origin['predicted']))])
    return (_table(['布局','正确/已判断','布局准确率','实际路由（图数）','面板来源（面板数）','GT 面板','输入面板','匹配面板',
                   '面板覆盖（含单图）','原始 YOLO 提案精确率','原始 YOLO 提案召回率',
                   '最终切分精确率（含回退）','最终切分召回率（含回退）'],rows)
            +_table(['GT 布局','实际面板来源','预测面板','匹配 GT 面板','匹配比例'],origin_rows))


def _metric_cards(stats,items):
    q=_summary_quality(items)
    metrics=stats.get('metrics',{})
    scored=[s for s in items if s['quality'].get('status')=='evaluated']
    linked=[p for s in scored for p in s['quality'].get('parents',[]) if p.get('gt_series_id') is not None]
    text_match=sum(p.get('legend_text_matches') is True for p in linked)
    pairs=[(f'Acc @ {pct}%',_ratio(q[f'matched_at_{pct}'],q['rows'])) for pct in (2,5,10)]
    pairs+=[('图布局准确率',metrics.get('layout_accuracy_assessed')),('图类型准确率',metrics.get('chart_family_exact_assessed')),
            ('图例文字准确率（已匹配父实例）',_ratio(text_match,len(linked)))]
    return '<div class="cards6">'+''.join(f'<div class="card6">{escape(name)}<strong>{_pct(value)}</strong></div>' for name,value in pairs)+'</div>'


def _quality_views(items):
    totals=_summary_quality(items)
    return _table(['指标','结果'],[['样本数',len(items)],['GT 数值评估样本',totals['assessed']],
                  ['数值候选',totals['rows']],['满足 5% 误差标准的行',totals['matched_at_5']],
                  ['5% 行加权精度',_pct(totals['precision_at_5'])],
                  ['5% 父实例等权精度',_pct(totals['parent_macro_precision_at_5'])],
                  ['有数值行的父实例数',totals['parents_with_numeric_rows']],
                  ['至少有一行通过 GT 验证的样本',f"{totals['published_samples']}/{len(items)}"],
                  ['GT 数据行覆盖率',_coverage(totals)]])


def _sample_quality(quality):
    parents=quality.get('parents',[])
    if not isinstance(quality.get('rows'),int):
        return '<p>GT 数值评估不可用 · '+escape(str(quality.get('reason','缺少回执')))+'</p>'
    return ('<p>数值候选 '+str(quality['rows'])+' · GT 发布 '+str(quality.get('matched_at_5',0))
            +' · GT 数据行覆盖率 '+_coverage(quality)+' · GT 缺失比例 '+_pct(quality.get('missing_fraction'))+'</p>'
            +_table(['视图','父实例','类型','图例','GT 系列','GT 匹配依据','图例文字一致','候选数值','Acc @ 2%','Acc @ 5%','Acc @ 10%','GT 身份未确认原因'],
                    [[p.get('view_id'),p.get('parent_id'),p.get('kind'),p.get('legend_text'),p.get('gt_label'),p.get('identity_evidence',{}).get('method'),
                      p.get('legend_text_matches'),p.get('rows'),*[_pct(_ratio(p.get(f'matched_at_{k}',0),p.get('rows'))) for k in (2,5,10)],
                      p.get('identity_evidence',{}).get('reason') or p.get('reason') or '—']
                     for p in parents]))


def _definitions():
    return _table(['指标','定义'],[
        ['数值候选','在对应面板内按父实例归组的可计算数据行。单个子实例可以产生多行。'],
        ['Acc @ 2% / 5% / 10%','误差在阈值内的行数除以全部数值候选数。GT 在同一面板和类型内先用唯一图例文字配对，再用剩余唯一系列，最后用父实例掩码 IoU 一对一配对。'],
        ['家族数值误差','curve 比较给定 x 处的 y，scatter 一对一比较 x/y，bar 同时检查类别或位置、有方向的基线及端点。容差按 GT 轴跨度归一化，对数轴按对数坐标计算。'],
        ['GT 发布行','误差在 5% 容差内的测量行，保留原始父、子与行身份。'],
        ['5% 父实例等权精度','先算每个父实例的 GT 命中行数 / 数值候选行数，再对所有有数值行的预测父实例取算术平均。未能对应 GT 的数值行计入分母。'],
        ['GT 数据行覆盖率','5% 容差下被覆盖的原生 GT 数据行数除以全部原生 GT 数据行数，包括未提取系列。每个曲线顶点、散点或柱体至多计一次。缺失比例为 1 减覆盖率。'],
        ['图例文字准确率','图例文字与 GT 一致的父实例数除以已对应 GT 系列的父实例数。'],
        ['最终切分','面板来源区分 YOLO 提案（yolo_proposal）、图框支持的 YOLO 提案（yolo_frame_confirmed）及单独从图框恢复（cartesian_frame_fallback）。'],
        ['N/A','该项缺少评估或分母为零。']])
