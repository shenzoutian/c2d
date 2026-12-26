"""Public CHART benchmark overview and per-image evidence, paged for large test sets."""
from collections import Counter,defaultdict
from html import escape
from pathlib import Path
import csv
import json

from .benchmark_report import _html_masks
from .html_utils import REPORT_STYLE as STYLE, csv_safe as _csv_safe, html_figure as _figure, html_link as _link, html_table as _table
from .io import save_json
from .reporting import ROW_FIELDS, _file_id, _rows


def write_chartinfo_report(root,records,evaluation):
    directory=root/'reconstruction'
    directory.mkdir(exist_ok=True)
    archive=directory/'candidates.csv'
    with archive.with_suffix('.csv.tmp').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=(*ROW_FIELDS,'parent_id','native_child_ids')
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        path=_write_pages(root,records,evaluation,writer)
    archive.with_suffix('.csv.tmp').replace(archive)
    return path


def _write_pages(root,records,evaluation,writer):
    samples=evaluation['chartinfo_samples']
    details=root/'samples'
    details.mkdir(exist_ok=True)
    table=[]
    row_totals=Counter()
    layouts=defaultdict(Counter)
    kinds=defaultdict(lambda:defaultdict(list))
    for r in records:
        sid=r['sample_id']
        sample=samples[sid]
        result=json.loads(Path(r['prediction_path']).read_text())
        for row in _rows(r,result,with_native_evidence=True):
            writer.writerow({k:_csv_safe(v) for k,v in row.items()})
        route=(result.get('routing') or {}).get('layout_type') or 'unknown'
        layouts[route].update(images=1,candidates=r['candidate_count'],numeric=r['released_count'])
        row_totals.update(sample['tolerance'])
        for metric,score in sample['scores'].items():
            kinds[sample['gt_class']][metric].append(score)
        key=_file_id(sid)
        page=details/(key+'.html')
        cards=[_figure(Path(r['image_path']),root,'原图'),_link(Path(r['prediction_path']),root,'预测、语义及 CV 测量')]
        for v in result.get('views',[]):
            folder=Path(r['trace_dir'])/'views'/v['view_id']/'mask'
            cards.append(_html_masks(root,folder,root/'report_assets'/'masks'/key/v['view_id'],v,Counter()))
        scores=_table(['指标','图像得分'],sample['scores'].items())
        page.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><base href="../"><style>'+STYLE+
                        '</style><main><a href="report.html">返回总览</a><h1>'+escape(sid)+'</h1>'+scores+
                        '<pre>'+escape(json.dumps(sample,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards)+'</main></html>')
        table.append('<tr><td>'+_link(page,root,sid)+'</td><td>'+escape(sample['gt_class'])+'</td><td>'+escape(route)+
                     '</td><td>'+escape(r['status'])+'</td><td>'+str(r['candidate_count'])+'</td><td>'+str(r['released_count'])+'</td></tr>')
    metrics=evaluation['metrics']
    title=escape(evaluation['archive'])
    rows=[(k,v['eligible'],v['scored'],v['undefined'],v['mean']) for k,v in metrics.items() if isinstance(v,dict) and 'eligible' in v]
    def ratio(n,d):
        return f'{n}/{d} ({n/d:.2%})' if d else 'N/A'
    summary=_table(['指标','官方清单图数','有定义得分','未定义','逐图均值'],rows)
    layout_table=_table(['预测布局','图数','候选行','可计算数值行'],[(k,c['images'],c['candidates'],c['numeric']) for k,c in sorted(layouts.items())])
    tolerance=_table(['Task 7 补充诊断','分子 / 分母'],[(f'{n}% 刻度跨度内的可测行',ratio(row_totals['matches'+str(n)],row_totals['numeric_rows'])) for n in (2,5,10)]+[
        ('5% 参考点缺失率',ratio(row_totals['gt_points']-row_totals['covered5'],row_totals['gt_points']))])
    by_kind=_table(['GT 图型','指标','有效图数','逐图均值'],[(k,m,len(vals),sum(vals)/len(vals)) for k,ms in sorted(kinds.items()) for m,vals in sorted(ms.items())])
    doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>{STYLE}</style><main><h1>{title} · F2D 全链路报告</h1>
<p>{len(records)} 张输入。全程仅输入原图，预测完成后读取官方 GT。两个年份分别按各自发布的任务清单评分。</p>
<h2>CHART 指标</h2>{summary}<p>6a 按官网像素距离规则，点与柱的配对容差为短边 5%，柱取两个对应框角的平均距离，线按像素曲线相似度匹配。6b 和 7 使用 Adobe 发布的 Metric6b，默认参数为 1、2、1。空预测记零，参考评分器未定义的图单列。6a、6b 的输入均为 F2D 自主提取，7 为官方纯图输入任务。</p>
<p>4_image_only 与 5_image_only 属于无 GT 文本 ID 的适配分数。4 以可见文字与像素位置配对，按轴内相邻刻度中位距的 10% 至 20% 线性计分，包含选锚前的直接读数。5 按标签和符号框 IoU 做一对一匹配。文本检测、全文 OCR 及文字角色任务 2、3 缺少所需输出。分类严格宏 F1 为 {metrics['classification_strict_macro_f1_mean']}，未使用官方模糊类别豁免。</p>
<p><a href="https://chartinfo.github.io/tasks_2022.html">竞赛任务说明</a> · <a href="https://chartinfo.github.io/metrics/metric.pdf">数值指标定义</a> · <a href="https://github.com/adobe-research/CHART-Synthetic/tree/f64f98c099010d47d944b9bdf408b8e3e47316eb">参考实现</a> · <a href="evaluation/evaluation.json">逐图评分及未定义原因</a></p>
<h2>F2D 数值恢复</h2>{tolerance}<a href="reconstruction/candidates.csv">全批候选测量行与父子身份 CSV</a><p>按 GT 印刷刻度跨度归一，父系列优先按唯一同名、其次按唯一同类余项匹配。分母为对应图型父实例的可测行及库内参考点。按图内可读刻度估算的跨度与合成库已知原生轴范围可能不同。</p>
<h2>按 GT 图型汇总</h2>{by_kind}<h2>分割与测量</h2>{layout_table}<h2>逐图分析</h2><table><tr><th>样本</th><th>GT 图型</th><th>预测布局</th><th>执行状态</th><th>候选行</th><th>可计算行</th></tr>{''.join(table)}</table></main></html>'''
    path=root/'report.html'
    tmp=path.with_suffix('.html.tmp')
    tmp.write_text(doc);tmp.replace(path)
    return path
