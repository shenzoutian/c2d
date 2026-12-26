"""Render post-inference comparisons against the reviewed Starry series."""
from collections import Counter
from contextlib import ExitStack
import csv
from html import escape
from pathlib import Path

from .benchmark_report import _html_masks, _original_png, _read
from .html_utils import REPORT_STYLE as STYLE, csv_safe as _csv_safe, html_figure as _figure, html_link as _link, html_table as _table
from .io import save_json
from .reporting import _file_id, _rows


POINT_FIELDS = ('sample_id', 'target_id', 'series_id', 'reference_index', 'label', 'prop_x', 'prop_y',
                'source_unit_x', 'source_unit_y', 'source_x', 'source_y', 'unit_x', 'unit_y', 'ref_x', 'ref_y',
                'view_id', 'parent_id', 'component_id', 'child_id', 'row_index', 'pred_x', 'pred_y',
                'raw_x', 'raw_y', 'normalized_max_error', 'verdict', 'series_reason')
PREDICTION_FIELDS = ('sample_id', 'view_id', 'parent_id', 'entry_id', 'component_id', 'child_id',
                     'row_index', 'legend_text', 'kind', 'measurement_valid', 'x', 'y', 'category',
                     'start', 'end', 'reason', 'matched_target_id', 'matched_series_id', 'matched_reference_index')


REASONS = {
    'exact_reviewed_label': '与审核过的完整标签相同',
    'exact_reviewed_label_head': '与审核标签的首段名称相同',
    'unique_reviewed_condition_label': '与唯一的审核实验条件标签相同',
    'source_name_confirmed_in_reviewed_label': '与审核文本已确认的来源样品名相同',
    'reference_identity_or_units_not_reviewed': '参考身份、单位或物理量缺少确认',
    'indistinguishable_panel_or_axes': '面板或轴系有多种可能',
    'axis_quantity_or_display_unit_not_identified': '未确认两轴的物理量和显示单位',
    'no_predicted_xy_parent': '对应轴系内无曲线或散点父实例',
    'no_unique_reviewed_legend_match': '图例未能唯一对应审核标签',
    'no_numeric_rows': '父实例已配对，但没有二维数值行',
    'zero_reference_span': '参考坐标跨度为零',
    'assessed': '已完成数值比对',
    'paired': '已配对',
    'no_verified_reference_identity': '无已确认的登记系列身份',
}


def _writer(stack, directory, name, columns):
    stream = stack.enter_context((directory/(name+'.csv.tmp')).open('w', encoding='utf-8-sig', newline=''))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    return writer


def _write(writer, row):
    writer.writerow({k: _csv_safe(row.get(k)) for k in writer.fieldnames})


def _fraction(n, d):
    return f'{n:,} / {d:,}（{n/d:.2%}）' if d else '—（分母为 0）'


def _quality_table(counts):
    return _table(['容差', '一对一恢复点 / 库内参考点', '数值邻近行 / 可评估预测行', '仅按轴系的邻近参考点 / 库内参考点'],
        [(f'{n}%', _fraction(counts[f'covered_at_{n}'], counts['reference_points']),
          _fraction(counts[f'supported_rows_at_{n}'], counts['assessed_rows']),
          _fraction(counts[f'envelope_covered_at_{n}'], counts['reference_points'])) for n in (2, 5, 10)])


def _point_rows(sample_id, series):
    matches = {p['reference_index']:p for p in series['point_matches']}
    expected = series['reference_points']
    columns = [series[k] for k in ('source_x','source_y','reference_x','reference_y')]
    if len(matches) != len(series['point_matches']) or any(i < 0 or i >= expected for i in matches):
        raise ValueError('duplicate_or_unknown_reference_point:'+series['series_id'])
    if any(len(values) != expected for values in columns):
        raise ValueError('partial_reference_point_array_length_mismatch:'+series['series_id'])
    for i, (sx, sy, rx, ry) in enumerate(zip(*columns)):
        p = matches.get(i)
        row = {k: series.get(k) for k in ('target_id','series_id','label','prop_x','prop_y',
                                              'source_unit_x','source_unit_y','unit_x','unit_y','view_id','parent_id')}
        row.update(sample_id=sample_id, reference_index=i, source_x=sx, source_y=sy, ref_x=rx, ref_y=ry,
                   series_reason=series.get('reason'), verdict=('unbound_reference' if not series.get('parent_id') else
                        'not_matched_at_5pct' if series['scorable_series'] else 'bound_but_not_assessable'))
        if p is not None:
            for key in ('view_id','parent_id','component_id','child_id','row_index','pred_x','pred_y','raw_x','raw_y'):
                row[key] = p[key]
            row.update(verdict='matched_5pct',normalized_max_error=p['error'])
        yield row


def _comparison_plot(root, sid, series):
    """Plot sampled points without imposing continuity on the digitized source order."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if not series['point_matches']:
        return ''
    fig = Figure(figsize=(5.2,3.4),layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.scatter(series['reference_x'],series['reference_y'],s=17,facecolor='none',edgecolor='#333333',
               linewidth=.8,label='Starrydata reference')
    points=series['point_matches']
    ax.scatter([p['pred_x'] for p in points],[p['pred_y'] for p in points],s=14,marker='+',
               c='#ba4523',linewidth=.9,label='F2D matched points (5%)')
    ax.set_xlabel(str(series['prop_x'])+' ['+str(series['unit_x'])+']')
    ax.set_ylabel(str(series['prop_y'])+' ['+str(series['unit_y'])+']')
    ax.legend(fontsize=8);ax.grid(alpha=.18)
    name=_file_id(series['target_id']+'--'+series['series_id'])+'.png'
    path=root/'report_assets'/'comparison'/sid/name
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=115)
    return _figure(path,root,series['series_id']+' · 空心圆为参考点，加号为配对成功的 F2D 点')


def _row_key(row):
    return tuple(row[k] for k in ('view_id','parent_id','component_id','child_id','row_index'))


def _card(root, record, prediction, sample, points_writer, matches_writer, candidates_writer, counts, observation):
    sid = record['sample_id']
    key = _file_id(sid)
    original=root/'report_assets'/'originals'/(key+'.png')
    _original_png(root/record['image_path'],original)
    assessment_path=root/'evaluation'/'samples'/(key+'.json')
    save_json(assessment_path,sample)
    score=sample.get('counts',{})
    assigned={}
    series_rows=[];plots=[]
    for s in sample.get('series',[]):
        for row in _point_rows(sid,s):
            _write(points_writer,row)
            counts['references']+=1
            if row['verdict']=='matched_5pct':
                identity=_row_key(row)
                if identity in assigned:
                    raise ValueError(f'prediction_row_assigned_to_multiple_reference_points:{sid}:{identity}')
                assigned[identity]=(s['target_id'],s['series_id'],row['reference_index'])
                counts['matches']+=1
                _write(matches_writer,row)
        reason=s.get('reason') or '—'
        series_rows.append((s['target_id'],s['series_id'],s['label'],s['prop_y'],s.get('view_id'),s.get('parent_id'),
                            REASONS.get(s.get('identity_evidence'),s.get('identity_evidence')),s['reference_points'],
                            len(s['point_matches']),REASONS.get(reason,reason)))
        plots.append(_comparison_plot(root,key,s))
    if len(assigned)!=score.get('covered_at_5',0):
        raise ValueError('sample_reference_match_count_mismatch:'+sid)
    for row in _rows(record,prediction,with_native_evidence=True):
        identity=_row_key(row)
        match=assigned.pop(identity,None)
        if match:
            row['matched_target_id'],row['matched_series_id'],row['matched_reference_index']=match
        _write(candidates_writer,row)
        counts['candidates']+=1
    if assigned:
        raise ValueError('matched_reference_without_stored_prediction_row:'+sid)
    masks=[]
    trace=root/record['trace_dir']
    evidence_links=[]
    sources=[(root/'diagnostics/intermediate_inventory'/(sid+'.json'),'本图全部产物与 SHA-256'),
             (trace/'crop_manifest.json','面板切分'),(trace/'provider_traces.json','VLM 请求与响应')]
    for view in prediction['views']:
        vid=view['view_id']
        folder=trace/'views'/vid/'mask'
        for filename,title in [('mask_index.json','Mask 索引'),('coordinate_original.json','原图刻度'),
                               ('coordinate_observation.json','掩码审核刻度'),('bindings.json','身份绑定'),
                               ('measurement/measurement.json','CV 测量')]:
            sources.append((folder/filename,vid+' '+title))
    for path,label in sources:
        if path.is_file():
            evidence_links.append(_link(path,root,label))
    evidence='<details><summary>逐阶段中间产物</summary><p>'+' · '.join(evidence_links)+'</p></details>' if evidence_links else ''
    for view in prediction['views']:
        vid=view['view_id']
        masks.append(_html_masks(root,trace/'views'/vid/'mask',root/'report_assets'/'masks'/key/_file_id(vid),view,counts))
    publications='、'.join(str(t.get('figure_name') or t['target_id']) for t in sample.get('targets',[])) or '无登记目标'
    target_table=_table(['登记目标','论文 DOI','图号','面板标记','本库审核范围'],
         [(t['target_id'],t.get('doi'),t.get('figure_name'),t.get('panel_letter'),t.get('reference_scope'))
          for t in sample.get('targets',[])])
    parent_table=_table(['视图','父实例','家族','图例文字','数值行','登记系列','对照状态'],
         [(p['view_id'],p['parent_id'],p.get('kind'),p.get('legend_text'),p['numeric_rows'],p.get('reference_series_id'),REASONS.get(p.get('reason'),p.get('reason')))
          for p in sample.get('parents',[])])
    comparison=(f"{score['covered_at_5']} / {score['reference_points']} 个参考点恢复"
                if score else '评估失败 · '+str(sample.get('error') or sample.get('status','未知')))
    return (f'<details class="sample" id="{key}"><summary>{escape(publications)} · {escape(comparison)} · {escape(sid[:12])}</summary>'
            +f'<p>图像 SHA-256 <code>{escape(sid)}</code> · 执行状态 {escape(str(prediction["status"]))}</p>'
            +'<div class="original">'+_figure(original,root,'原始出版图像')+'</div>'
            +(f'<p>实图与掩码复核 · {escape(observation)}</p>' if observation else '')+target_table
            +_table(['登记目标','参考系列','审核标签','Y 物理量','视图','配对父实例','身份依据','参考点','5% 恢复点','原因'],series_rows)
            +'<div class="mask-subplots">'+''.join(plots)+'</div>'+parent_table
            +'<p>'+_link(assessment_path,root,'本图参考点与配对证据')+' · '
            +_link(root/record['prediction_path'],root,'原始预测与子实例行')+'</p>'
            +evidence+''.join(masks)+'</details>')


def write_starry_report(root, records, evaluation):
    root=Path(root)
    samples={s['sample_id']:s['evaluation'] for s in evaluation['samples']}
    subset=evaluation['starry_subset']
    summary=Counter(subset['summary'])
    if set(samples)!=set(r['sample_id'] for r in records):
        raise ValueError('starry_report_sample_inventory_mismatch')
    export=root/'reconstruction'
    export.mkdir(exist_ok=True)
    cards=[];counts=Counter();series_reasons=Counter()
    layout_counts={};stage_counts={}
    exports=(('reference_points',POINT_FIELDS),('matched_points_5pct',POINT_FIELDS),('candidates',PREDICTION_FIELDS))
    review_path=root/'_job/visual-review.json'
    observations={v['sample_id']:v['finding'] for v in _read(review_path)} if review_path.is_file() else {}
    with ExitStack() as stack:
        writers=[_writer(stack,export,name,fields) for name,fields in exports]
        for r in records:
            sample=samples[r['sample_id']]
            pred=_read(root/r['prediction_path'])
            layout=pred.get('routing',{}).get('layout_type') or 'unknown'
            subtotal=layout_counts.setdefault(layout,Counter())
            subtotal.update(sample.get('counts',{}))
            for t in r.get('stage_timings',[]):
                stage=stage_counts.setdefault(t['stage'],Counter())
                stage['calls']+=1
                stage['errors']+=int(t.get('status') in ('failed','error'))
                stage['seconds']+=t.get('elapsed_seconds') or 0
            cards.append(_card(root,r,pred,sample,*writers,counts,observations.get(r['sample_id'])))
            series_reasons.update(s.get('reason') or 'paired' for s in sample.get('series',[]))
    if (counts['references']!=summary['reference_points'] or counts['matches']!=summary['covered_at_5']
            or counts['candidates']!=sum(r['candidate_count'] for r in records)):
        raise ValueError('starry_report_export_inventory_mismatch')
    for name,_ in exports:
        (export/(name+'.csv.tmp')).replace(export/(name+'.csv'))
    links=' · '.join(_link(p,root,label) for p,label in [
        (export/'reference_points.csv','全部登记点及恢复状态 CSV'),
        (export/'matched_points_5pct.csv','5% 匹配点对 CSV'),
        (export/'candidates.csv','全部预测候选 CSV'),(root/'evaluation/evaluation.json','完整评价 JSON')])
    if observations:
        links+=' · '+_link(review_path,root,'实图复核记录')
        montage=review_path.with_suffix('.jpg')
        if montage.is_file():
            links+=' · '+_link(montage,root,'三幅实图与掩码对照')
    groups=_table(['登记 Y 物理量','参考系列','原始点','确认轴系的系列','可评估系列','5% 恢复点 / 原始点','5% 轴系内邻近点 / 原始点'],
        [(prop,s['reference_series'],s['reference_points'],s['axis_eligible_series'],s['scorable_series'],
          _fraction(s['covered_at_5'],s['reference_points']),_fraction(s['envelope_covered_at_5'],s['reference_points']))
         for prop,s in sorted(subset.get('by_property_y',{}).items())])
    img_recovered=summary['images_with_covered_points']
    titles=(f'<p>出版图像 {len(records)} 张 · 登记目标 {summary["targets"]} 个 · 参考系列 {summary["reference_series"]} 条 · '
            +f'有 5% 匹配点的图像 {img_recovered} 张 · 评估错误 {summary["evaluation_errors"]} 张</p>')
    count_table=_table(['提取与配对','数量'],[
        ('已提取数值的图像',summary['images_with_numeric_rows']),('预测父实例',summary['parents']),('得到数值的父实例',summary['numeric_parents']),('提取数值行',summary['numeric_rows']),
        ('两轴物理量均能识别的参考系列',summary['quantity_identified_series']),
        ('两轴物理量和显示单位均能确认的参考系列',summary['unit_identified_series']),
        ('可唯一定位轴系的参考系列',summary['axis_eligible_series']),('确认预测身份的参考系列',summary['identity_paired_series']),
        ('可进行数值比对的参考系列',summary['scorable_series']),('可评估预测行',summary['assessed_rows'])])
    reasons=_table(['参考系列状态或未恢复原因','系列数'],[(REASONS.get(k,k),n) for k,n in series_reasons.most_common()])
    inventory_path=root/'_job/source-inventory.json'
    inventory=''
    if inventory_path.is_file():
        inv=_read(inventory_path)
        inventory=(f'<p>全库含 {inv["papers"]} 篇论文的 {inv["images"]} 张图，'
                   +f'{inv["targets"]} 个登记目标，{inv["series"]} 条参考系列，{inv["points"]:,} 个数字化原始点。'
                   +_link(inventory_path,root,'数据库核验清单')+'</p>')
    ranked=sorted((sid for sid,s in samples.items() if 'counts' in s),key=lambda sid:samples[sid]['counts']['covered_at_5'],reverse=True)
    examples=[]
    for label,subset_ids in [('恢复点最多', [i for i in ranked if samples[i]['counts']['covered_at_5']]),
                             ('零恢复且有登记点', [i for i in ranked if not samples[i]['counts']['covered_at_5']
                                                 and samples[i]['counts']['reference_points']])]:
        if subset_ids:
            sid=subset_ids[0]
            tag=', '.join(t['target_id'] for t in samples[sid]['targets']) or sid[:12]
            examples.append(f'<a href="#{_file_id(sid)}">{label} · {escape(tag)}</a>')
    navigation='<p>'+' · '.join(examples)+'</p>' if examples else ''
    artifacts=[(root/'diagnostics/intermediate_inventory.json','全部中间产物索引'),
               (root/'_job/extraction-audit.json','父子实例与输入完整性核对'),(root/'run_manifest.json','运行清单'),
               (root/'_job/model-provenance.json','模型版本、权重与设备')]
    links+=''.join(' · '+_link(path,root,label) for path,label in artifacts if path.is_file())
    operational='<h2>按 VLM 识别布局汇总</h2>'+_table(
        ['预测布局','图数','有数值的图','二维或柱体数值行','登记参考点','5% 身份确认恢复点 / 登记参考点'],
        [(k,c['images'],c['images_with_numeric_rows'],c['numeric_rows'],c['reference_points'],
          _fraction(c['covered_at_5'],c['reference_points'])) for k,c in sorted(layout_counts.items())])
    operational+='<h2>各阶段运行记录</h2>'+_table(['阶段','调用数','错误回执','累计秒数'],
        [(k,v['calls'],v['errors'],round(v['seconds'],1)) for k,v in stage_counts.items()])
    audit_path=root/'_job/extraction-audit.json'
    if audit_path.is_file():
        audit=_read(audit_path); totals=audit['counts']
        operational+='<h2>子实例测量与轴标定</h2>'+_table(
            ['视图','含 Mask 的视图','输入并尝试的子实例','有数值的子实例','有效标定 / 已观测轴'],
            [(totals['views'],totals['mask_views'],totals['attempted_children'],totals.get('numeric_children',0),
              _fraction(totals.get('valid_axes',0),totals['axes']))])
        operational+=_table(['轴标定状态原因','轴数'],list(audit['axis_failure_reasons'].items()))
    body=('<h1>Starrydata 科研图像 · 原始数据恢复报告</h1>'+titles+inventory
        +f'<p>输入数据集 <code>{escape(Path(records[0]["dataset_path"]).name)}</code> · 批次 <code>{escape(root.name)}</code></p>'
        +'<p>'+links+'</p><p>点表的 <code>source_x/y</code> 保留来源数值，<code>ref_x/y</code> 为出版图显示单位下的参考值。'
        +'<code>pred_x/y</code> 为同一显示单位下的预测，<code>raw_x/y</code> 为反算回来源单位的预测。'
        +'<code>reference_index</code> 从零起计；父、子和行号可追溯到候选 CSV。</p><h2>原始点恢复</h2>'+_quality_table(summary)
        +'<p>第一列比率按库内登记参考点计算，每对通过的点保留一个预测子实例行和一个原始点序号。'
        +'第二列比率按已确认系列且可评估的预测行计算；同一参考点附近可能有多个预测行。'
        +'最后一列统计在兼容轴系内有邻近实测值的参考点，系列身份仍可有歧义。</p>'
        +'<p>坐标误差分别除以该参考系列 X、Y 显示值的采样跨度，取两轴较大值判定容差。'
        +'原始数据来自出版图数字化，点的记录顺序不能确定轨迹是否连续。对照图保留独立点。库内审核确认图与系列的对应；逐点像素精度缺少独立认证。'
        +'未登记的可见内容保留为预测候选，整图精度与全部可见系列的召回率无法由本库估算。</p>'
        +'<h2>提取与系列配对</h2>'+count_table+reasons+'<h2>按物理量比较</h2>'+groups
        +operational+'<h2>逐图数据与掩码</h2>'+navigation+''.join(cards)
        +'<script>function openSample(){const e=document.getElementById(location.hash.slice(1));'
        +'if(e instanceof HTMLDetailsElement)e.open=true;}addEventListener("hashchange",openSample);openSample();</script>')
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Starrydata 原始数据恢复</title><style>'+STYLE+'</style><main>'+body+'</main></html>'
    path=root/'report.html'
    tmp=path.with_suffix('.html.tmp')
    tmp.write_text(html,encoding='utf-8');tmp.replace(path)
    return path
