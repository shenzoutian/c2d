"""Isolated production VLM observations. Ground truth is never sent to inference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import defaultdict
import hashlib,json,time,html
from .io import save_json,sha256


def select_samples(root,count):
    buckets=defaultdict(list)
    for path in sorted((root/'samples').glob('*/sample.json')):
        row=json.loads(path.read_text())
        key=(row['layout'],row['chart_family'],row.get('complexity_tier'),row.get('chart_subtype'))
        buckets[key].append(path.parent)
    # Deterministic round-robin ensures rare strata are not displaced by basic curves.
    for key in buckets:buckets[key].sort(key=lambda p:hashlib.sha256(('vlm-eval-v1:'+p.name).encode()).hexdigest())
    selected=[]
    quotas=[('single','curve',24),('single','scatter',24),('single','bar',24),('single','mixed',20),('inset',None,4),('subplot',None,4)]
    for layout,family,weight in quotas:
        keys=sorted([k for k in buckets if k[0]==layout and (family is None or k[1]==family)],key=str)
        target=round(count*weight/100);chosen=0
        while chosen<target and any(buckets[k] for k in keys):
            for key in keys:
                if buckets[key] and chosen<target and len(selected)<count:
                    selected.append(buckets[key].pop());chosen+=1
    keys=sorted(buckets,key=str)
    while len(selected)<count and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(selected)<count:selected.append(buckets[key].pop())
    return selected


def run_vlm_benchmark(config,output,*,count=100,workers=3):
    from .assembly import build_vlm
    from .input_view import normalize_source
    from scr.metric.end_to_end import vlm_task_truth,score_vlm_tasks,summarize_vlm_tasks
    if not 1<=count<=500 or not 1<=workers<=4:raise ValueError('invalid_evaluation_budget')
    root=Path(config.datasets.development or config.datasets.benchmark);output=Path(output)
    selected=select_samples(root,count)
    if not selected:
        raise ValueError('no_development_samples_for_vlm_evaluation:'+str(root))
    save_json(output/'config.json',config.model_dump())
    inventory=[]
    for i,path in enumerate(selected):
        sample=json.loads((path/'sample.json').read_text())
        # Development/holdout is grouped by layout, subtype and pattern, not by random images.
        group=json.dumps([sample['layout'],sample['chart_family'],sample.get('chart_subtype'),sample.get('data_patterns')],sort_keys=True)
        split='development' if int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%5==0 else 'holdout'
        inventory.append(dict(sample_id=path.name,source=str(path),input_sha256=sha256(path/'image.png'),split=split,group=group))
    save_json(output/'selection.json',dict(seed='vlm-eval-v1',samples=inventory,policy='24_curve_24_scatter_24_bar_20_mixed_8_layout_controls_with_subtype_round_robin',prompt_tuning=False))
    def worker(i,item):
        folder=output/'samples'/item['sample_id'];folder.mkdir(parents=True)
        original=Path(item['source'])/'image.png'
        norm=normalize_source(original,folder/'input');save_json(folder/'normalization.json',norm)
        vlm=build_vlm(config,folder);responses={};errors={};timings={}
        # All tasks run regardless of layout decision; single-only scoring below.
        image_id=f'image-{i:06d}.png'
        for task in ('layout','chart_type','coordinate'):
            t=time.monotonic()
            try:
                context={'chart_type':responses['chart_type']['chart_type']} if task=='coordinate' and 'chart_type' in responses else None
                responses[task]=vlm.infer_task(task,norm['image_path'],images_id=image_id,
                    image_son_id=None if task=='layout' else 'p000',context=context)
            except Exception as exc:errors[task]=f'{type(exc).__name__}: {exc}'
            timings[task]=time.monotonic()-t
            save_json(folder/'responses.json',dict(responses=responses,errors=errors,timings=timings))
            save_json(folder/'provider_traces.json',vlm.client.response_traces)
        # Load labels only after all model observations have been persisted.
        truth=vlm_task_truth(Path(item['source']), source_to_view=norm['source_to_view'])
        save_json(folder/'truth.json',truth)
        score=score_vlm_tasks(responses,truth)
        result=dict(**item,score=score,errors=errors,timings=timings,source_unchanged=sha256(original)==item['input_sha256'])
        save_json(folder/'score.json',result)
        print(json.dumps(dict(sample=item['sample_id'],errors=errors,layout=score['layout_correct'],axes=score.get('axis_exact_count')),ensure_ascii=False),flush=True)
        return result
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,i,item) for i,item in enumerate(inventory)]
        for f in as_completed(futures):
            results.append(f.result());save_json(output/'progress.json',dict(completed=len(results),total=len(inventory)))
    results.sort(key=lambda r:r['sample_id']);summary=summarize_vlm_tasks(results)
    save_json(output/'scores.json',results);save_json(output/'summary.json',summary)
    render_report(output,results,summary)
    return dict(status='complete' if not any(r['errors'] for r in results) else 'partial',sample_count=len(results),summary=summary,report=str(output/'report.html'))


def render_report(root,results,summary):
    esc=lambda x:html.escape(str(x))
    cards=[]
    for r in results:
        sid=r['sample_id'];s=r['score'];axes=s.get('axes',[])
        rows=''.join('<tr><td>'+esc(a['dimension']+'/'+a['side'])+'</td><td>'+esc(a['expected'])+'</td><td>'+esc(a.get('observed'))+'</td><td>'+esc(a['exact'])+'</td></tr>' for a in axes)
        cards.append(f'<details><summary>{sid} · {r["split"]} · 布局 {s["layout_correct"]} · 类型 {s.get("family_exact")} · 刻度 {s.get("axis_exact_count",0)}/{len(axes)}</summary><div class="pair"><img loading="lazy" src="samples/{sid}/input/normalized.png"><div><table><tr><th>轴</th><th>参考可见刻度</th><th>模型抄写</th><th>一致</th></tr>{rows}</table><pre>{esc(r["errors"])}</pre><a href="samples/{sid}/responses.json">原始回答</a> · <a href="samples/{sid}/truth.json">真值依据</a></div></div></details>')
    def fmt(metric):
        if not metric or metric.get('rate') is None:return '未评估'
        return f"{metric['correct']}/{metric['total']}（{metric['rate']:.1%}）"
    overall=summary['overall']
    names={'layout':'布局正确','family':'类型集合全对','axis_text_sequence':'整轴刻度顺序全对','all_axes_exact':'整图所有轴全对','ideal_geometry_usable':'理想刻度位置＋当前 CV 策略下可用','wrong_but_claimed_complete':'刻度错误却声明完整','unsafe_single':'多图误放行为 single'}
    overview=''.join('<tr><td>'+name+'</td><td>'+fmt(overall.get(key))+'</td></tr>' for key,name in names.items())
    breakdown=''.join('<tr><td>'+family+'</td><td>'+str(values['samples'])+'</td><td>'+fmt(values['family'])+'</td><td>'+fmt(values['axis_text_sequence'])+'</td></tr>' for family,values in summary.get('by_family',{}).items())
    related=''
    links=root/'related_studies.json'
    if links.is_file():
        related=' · '.join('<a href="'+esc(v['path'])+'">'+esc(v['label'])+'</a>' for v in json.loads(links.read_text()))
    audit_path=root/'axis-reference-review.json'
    audit_count=len(json.loads(audit_path.read_text())) if audit_path.is_file() else 0
    reference_note=('压力图采用原生渲染器导出的实际可见文字与像素位置，成绩独立列出，不进入 100 张基准总分。' if summary.get('scope')=='four_controlled_synthetic_cases_not_dataset_accuracy' else '刻度参考来自原生轴范围/类别位置和候选文字，已视觉抽查 '+str(audit_count)+' 张，未经逐字人工认证；争议结果需看图复核。多面板只计布局成绩。')
    page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VLM 专项评测</title><style>body{font:15px system-ui;margin:30px;color:#234;background:#f4f6f8}details{background:white;padding:16px;margin:12px 0}summary{cursor:pointer;font-weight:bold}.pair{display:grid;grid-template-columns:42% 58%;gap:12px}img{width:100%}td,th{border:1px solid #ccd;padding:8px;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;background:white}pre{white-space:pre-wrap}.tables{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media(max-width:900px){.pair,.tables{grid-template-columns:1fr}body{margin:12px}}</style><h1>VLM 场景能力评测</h1><p>'+str(len(results))+' 张样本 · 逐图保留输入画布与刻度参考 · 当前固定提示词 · 每任务单次调用 · 不依赖 ISeg 成败</p><p>'+related+'</p><div class="tables"><table><tr><th>指标</th><th>实测</th></tr>'+overview+'</table><table><tr><th>样本类型</th><th>张数</th><th>类型全对</th><th>刻度顺序全对</th></tr>'+breakdown+'</table></div><p>'+reference_note+'该结果是当前部署条件下的能力测量，不是绝对能力上限。</p><details><summary>统计口径、开发/保留集与置信区间</summary><pre>'+esc(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></details><h2>逐图对照（点击展开）</h2>'+''.join(cards)
    (root/'report.html').write_text(page)


def run_legend_ab(config,output,review_path,baseline,*,wide_context=False):
    """Paired symbol-input study; baseline failures remain in the denominator."""
    import numpy as np
    from PIL import Image
    from ISeg.ISeg_f2d.storage import Archive
    from scr.vlm.focus import create_symbol_focus
    from scr.vlm.highlight import create_symbol_highlight
    from scr.metric.end_to_end import score_legend_pair
    from .assembly import build_vlm
    baseline=Path(baseline);output=Path(output)
    baseline_config=json.loads((baseline/'config.json').read_text())
    if baseline_config['vlm']['model']!=config.vlm.model:raise ValueError('paired_evaluation_requires_same_model')
    review=json.loads(Path(review_path).read_text())
    if not all(r.get('mask_reviewed') and r.get('screen_text_reviewed') for r in review):raise ValueError('symbol_review_required')
    vlm=build_vlm(config,output);results=[]
    for ordinal,r in enumerate(review):
        sid=r['sample_id'];folder=output/f'case-{ordinal:03d}';folder.mkdir()
        trace=baseline/'diagnostics'/'processing_trace'/sid/'views'/'p000'/'mask'
        idx=json.loads((trace/'mask_index.json').read_text())
        if idx.get('provenance',{}).get('image_sha256')!=sha256(r['input']):raise ValueError('paired_evaluation_input_mismatch')
        obs=json.loads((trace/'legend_binding'/'observations.json').read_text())
        inventory={item['predicted_entry_id']:item['symbol_observation'] for item in obs['legend_items']}
        archive=Archive(trace/'masks',idx)
        target=np.asarray(Image.open(r['mask']))>0
        peers=[np.asarray(Image.open(v['mask']))>0 for v in review if v['sample_id']==sid]
        matches=[]
        for entry in idx['entries']:
            if 'symbol_mask' not in entry:
                continue
            mask=archive[entry['symbol_mask']]>0
            coverage=float((mask&target).sum()/max(1,target.sum()))
            competing=sum(float((mask&p).sum()/max(1,p.sum()))>.2 for p in peers)
            if coverage>.2 and competing==1:
                iou=float((mask&target).sum()/max(1,(mask|target).sum()))
                matches.append((iou,entry['entry_id']))
        archive.close()
        if len(matches)==1:
            eid=matches[0][1];a=inventory[eid]
        else:eid=None;a=dict(error='missing_or_ambiguous_predicted_symbol_match')
        # Same model, prompts, padding and highlight; only symbol support changes.
        focus=create_symbol_focus(r['input'],r['mask'],folder/'focus')
        highlight=create_symbol_highlight(focus,folder/'highlight')
        if wide_context:
            b=observe_wide_legend(vlm,r['input'],r['mask'],focus,folder/'wide')
        else:
            b=vlm.observe_legend_symbol(focus=focus,highlight=highlight)
        result=dict(**r,matched_a_entry=eid,matching_rule='coverage_gt_gt_0.2_and_only_one_target_and_one_prediction',
            a=a,b=b,score=score_legend_pair(r['expected_text'],a,b),focus=focus,highlight=highlight)
        results.append(result);save_json(folder/'result.json',result)
        save_json(output/'provider_traces.json',vlm.client.response_traces)
        print(json.dumps(dict(case=ordinal,score=result['score']),ensure_ascii=False),flush=True)
    n=len(results);summary=dict(condition='C_full_width_same_height_strip' if wide_context else 'B_reviewed_symbol_production_padding',total=n,a_correct=sum(r['score']['a_correct'] for r in results),b_correct=sum(r['score']['b_correct'] for r in results),
        a_matching_available=sum(r['matched_a_entry'] is not None for r in results),
        improved=sum(not r['score']['a_correct'] and r['score']['b_correct'] for r in results),
        regressed=sum(r['score']['a_correct'] and not r['score']['b_correct'] for r in results),
        limitations=['23 symbols from 10 previously tested samples; diagnostic subset, not held-out generalization',
        'B uses assistant visually reviewed RGB-derived support, not native artist-alpha GT or human-certified masks',
        'A is an existing all_test_2 observation; missing and ambiguous matches count as failures',
        'Symbol color/shape has no independently certified reference and is not quantitatively scored'])
    save_json(output/'scores.json',results);save_json(output/'summary.json',summary)
    esc=lambda x:html.escape(str(x))
    cards=[]
    for i,r in enumerate(results):
        image=Path(r['focus']['images'][0]['path']).relative_to(output).as_posix();highlight=Path(r['highlight']['images'][0]['path']).relative_to(output).as_posix()
        if wide_context:image=f'case-{i:03d}/wide/rgb.png';highlight=f'case-{i:03d}/wide/highlight.png'
        cards.append(f'<section><h3>{r["sample_id"]} · {esc(r["expected_text"])}</h3><img src="{image}"><img src="{highlight}"><pre>{esc(json.dumps(r["score"],ensure_ascii=False,indent=2))}</pre></section>')
    (output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>图例 A/B</title><style>body{font:16px system-ui;margin:30px;background:#eef2f5}section{padding:16px;margin:12px;background:white}img{max-width:48%;vertical-align:top}pre{white-space:pre-wrap}</style><h1>图例输入 A/B 对照</h1><pre>'+esc(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards))
    return dict(status='complete',summary=summary,report=str(output/'report.html'))


def rescore_run(root):
    from scr.metric.end_to_end import vlm_task_truth,score_vlm_tasks,summarize_vlm_tasks
    root=Path(root)
    if not (root/'selection.json').is_file():
        results=json.loads((root/'scores.json').read_text())
        for r in results:
            folder=root/'samples'/r['sample_id']
            truth=json.loads((folder/'truth.json').read_text())
            responses=json.loads((folder/'responses.json').read_text())['responses']
            r['score']=score_vlm_tasks(responses,truth);save_json(folder/'score.json',r)
        summary=summarize_vlm_tasks(results);summary['scope']='four_controlled_synthetic_cases_not_dataset_accuracy'
        save_json(root/'scores.json',results);save_json(root/'summary.json',summary);render_report(root,results,summary)
        return summary
    inventory=json.loads((root/'selection.json').read_text())['samples'];results=[]
    for item in inventory:
        folder=root/'samples'/item['sample_id'];r=json.loads((folder/'score.json').read_text())
        responses=json.loads((folder/'responses.json').read_text())['responses']
        normalization=json.loads((folder/'normalization.json').read_text())
        truth=vlm_task_truth(Path(item['source']), source_to_view=normalization['source_to_view'])
        save_json(folder/'truth.json',truth)
        r['score']=score_vlm_tasks(responses,truth);save_json(folder/'score.json',r);results.append(r)
    results.sort(key=lambda r:r['sample_id']);summary=summarize_vlm_tasks(results)
    save_json(root/'scores.json',results);save_json(root/'summary.json',summary);render_report(root,results,summary)
    result_path=root/'result.json'
    if result_path.is_file():
        receipt=json.loads(result_path.read_text());receipt['summary']=summary;save_json(result_path,receipt)
    return summary


def observe_wide_legend(vlm,image_path,mask_path,focus,output):
    """Explicit experimental input condition; does not alter production focus validation."""
    import numpy as np
    from PIL import Image
    from scr.vlm.highlight import _external_ring,COLORS
    from scr.vlm.messages import system_prompt
    from scr.route.contracts.bindings import SymbolObservationResponse
    output=Path(output);output.mkdir()
    rgb=Image.open(image_path).convert('RGB');mask=Image.open(mask_path).convert('L')
    _,top,_,bottom=focus['crop_bbox'];box=(0,top,rgb.width,bottom)
    rgb=rgb.crop(box);mask=mask.crop(box);support=np.asarray(mask)>0
    ring,_=_external_ring(support,support);pixels=np.array(rgb);pixels[ring]=COLORS['L']
    rgb.save(output/'rgb.png');mask.save(output/'mask.png');Image.fromarray(pixels).save(output/'highlight.png')
    save_json(output/'condition.json',dict(condition='C_full_width_same_height_strip',crop_bbox=list(box),
        changed='horizontal_context_only',prompt_changed=False,production_focus_changed=False))
    def check(payload):return SymbolObservationResponse.model_validate(payload)
    response=vlm.client.complete_json(output/'rgb.png',additional_image_paths=[output/'mask.png',output/'highlight.png'],
        image_roles=['symbol_context_rgb','symbol_context_mask','symbol_context_highlight'],image_canvas_groups=[0,0,0],
        system_prompt=system_prompt(vlm.release),user_prompt=vlm.release.prompts['symbol_observation'],model=vlm.model,
        response_schema=SymbolObservationResponse.model_json_schema(),response_schema_name='f2d_vlm_symbol_observation',
        response_validator=check,max_tokens=768,training_message_format=True)
    if response.get('status')!='ok':return dict(error=str(response.get('error')))
    payload={k:v for k,v in response.items() if k not in {'status','provenance'}}
    return dict(observation=check(payload).observation.model_dump(),experimental=True)


def run_vlm_stress(config,output):
    """Small controlled stress set; actual VLM inference, not production quality data."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .assembly import build_vlm
    from scr.metric.end_to_end import score_vlm_tasks,summarize_vlm_tasks
    output=Path(output);results=[]
    cases=['inverted_xy','scientific_multiplier','log_xy','dense_multiline_categories']
    for i,name in enumerate(cases):
        folder=output/'samples'/name;folder.mkdir(parents=True);(folder/'input').mkdir()
        fig,ax=plt.subplots(figsize=(10.24,10.24),dpi=100)
        fig.subplots_adjust(left=.15,right=.94,bottom=.23,top=.90)
        x=np.linspace(0,10,100);y=np.sin(x)*.2+x*.1
        family='curve'
        if name=='inverted_xy':
            ax.plot(x,y,label='Response');ax.invert_xaxis();ax.invert_yaxis()
        elif name=='scientific_multiplier':
            ax.plot(x*1e6,y*1e-6,label='Response');ax.ticklabel_format(style='sci',axis='both',scilimits=(0,0),useMathText=True)
        elif name=='log_xy':
            x=np.logspace(-3,3,100);ax.loglog(x,np.sqrt(x),label='Response')
        else:
            family='bar';x=np.arange(18);ax.bar(x,1+np.sin(x)*.4,label='Measurements')
            ax.set_xticks(x,[f'Sample {j+1}\nCondition {chr(65+j%6)}' for j in x],rotation=75,fontsize=8)
            ax.set_yticks(np.arange(0,1.61,.1))
        ax.set_xlabel('Applied input (a.u.)');ax.set_ylabel('Response (a.u.)');ax.set_title('Controlled axis reading test')
        ax.legend();fig.canvas.draw();renderer=fig.canvas.get_renderer();axes=[]
        for dim,axis in [('x',ax.xaxis),('y',ax.yaxis)]:
            limits=ax.get_xlim() if dim=='x' else ax.get_ylim();lo,hi=sorted(limits);slots=[]
            for tick in axis.get_major_ticks():
                value=float(tick.get_loc());label=tick.label1
                if not label.get_visible() or not label.get_text() or not lo-1e-10<=value<=hi+1e-10:continue
                box=label.get_window_extent(renderer)
                if box.x1<=0 or box.x0>=1024 or box.y1<=0 or box.y0>=1024:continue
                point=ax.transData.transform((value,ax.get_ylim()[0]) if dim=='x' else (ax.get_xlim()[0],value))
                pixel=float(point[0] if dim=='x' else 1024-point[1]);slots.append((pixel,label.get_text(),value))
            slots.sort();scale='categorical' if name=='dense_multiline_categories' and dim=='x' else axis.get_scale()
            axes.append(dict(axis_id=dim,dimension=dim,side='bottom' if dim=='x' else 'left',
                tick_labels=[v[1] for v in slots],values=[v[2] for v in slots],pixel_positions=[v[0] for v in slots],
                scale_type=scale,title=axis.get_label_text(),unit=None,multiplier=axis.get_offset_text().get_text(),
                increasing_towards=('right' if limits[1]>limits[0] else 'left') if dim=='x' else ('up' if limits[1]>limits[0] else 'down'),
                reference_status='native_visible_artist_text_and_screen_positions'))
        path=folder/'input'/'normalized.png';fig.savefig(path,dpi=100);plt.close(fig)
        truth=dict(layout='single',family=[family],axes=axes,reference_status='native_renderer_visible_artists',scope='synthetic_stress_only')
        save_json(folder/'truth.json',truth)
        vlm=build_vlm(config,folder);responses={};errors={};timings={}
        for task in ('layout','chart_type','coordinate'):
            started=time.monotonic()
            try:
                context={'chart_type':responses['chart_type']['chart_type']} if task=='coordinate' and 'chart_type' in responses else None
                responses[task]=vlm.infer_task(task,path,images_id=f'image-{i:06d}.png',image_son_id=None if task=='layout' else 'p000',context=context)
            except Exception as exc:errors[task]=str(exc)
            timings[task]=time.monotonic()-started
        save_json(folder/'responses.json',dict(responses=responses,errors=errors,timings=timings));save_json(folder/'provider_traces.json',vlm.client.response_traces)
        row=dict(sample_id=name,split='synthetic_stress',score=score_vlm_tasks(responses,truth),errors=errors,timings=timings)
        results.append(row);save_json(folder/'score.json',row);print(json.dumps(row,ensure_ascii=False),flush=True)
    summary=summarize_vlm_tasks(results);summary['scope']='four_controlled_synthetic_cases_not_dataset_accuracy'
    save_json(output/'scores.json',results);save_json(output/'summary.json',summary);render_report(output,results,summary)
    return dict(status='complete' if not any(r['errors'] for r in results) else 'partial',summary=summary,report=str(output/'report.html'))
