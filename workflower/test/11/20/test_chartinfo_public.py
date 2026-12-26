import numpy as np
import pytest

from scr.metric.chartinfo import assignments, data_score, projected, vis_score, axis_and_legend


def test_pixel_geometries_follow_source_canvas_and_parent_identity():
    view=dict(view_id='p000',view=dict(crop_to_source=[[2,0,11],[0,3,10],[0,0,1]]),
              chart_type=dict(chart_type=dict(types=['scatter'],other_types=[])),
              measurement=dict(components=[dict(group_id='p',kind='scatter',rows=[
                  dict(pixel=[2,4],x=4,y=6,measurement_valid=True,legend_text='A')])]))
    groups,label=projected(dict(views=[view]))
    assert label=='scatter'
    assert groups['scatter','p000','p']==dict(points=[dict(x=15,y=22)],data=[dict(x=4,y=6)],name='A')


def test_official_threshold_and_false_positive_denominator():
    gt=dict(bars=[dict(x0=1,y0=2,width=3,height=4)])
    assert vis_score('vertical bar',[dict(points=[[1,2,4,6]])],gt,(100,100))==1
    assert vis_score('vertical bar',[dict(points=[[2,2,5,6]])],gt,(100,100))==pytest.approx(.8)
    assert assignments(np.array([[1.,0.]]))==.5


@pytest.mark.parametrize('kind,data',[('line',[dict(x=0,y=1),dict(x=1,y=2)]),
                    ('scatter',[dict(x=0,y=0),dict(x=1,y=0),dict(x=0,y=1)]),
                    ('vertical bar',[dict(x='A',y=1),dict(x='B',y=3)])])
def test_published_6b_on_identity_and_abstention(kind,data):
    assert data_score(kind,[dict(name='S',data=data)],[dict(name='S',data=data)])==pytest.approx(1)
    assert data_score(kind,[],[dict(name='S',data=data)])==0


def test_absent_legend_empty_prediction_and_missed_tick_pairs(tmp_path):
    gt=dict(task4=dict(output={'axes':{'x-axis':[dict(id=0,tick_pt=dict(x=4,y=10)),dict(id=1,tick_pt=dict(x=9,y=10))]}}),
            task2=dict(output={'text_blocks':[{'id':0,'text':'1'},{'id':1,'text':'2'}]}))
    assert axis_and_legend({},gt,tmp_path,{'4','5'})=={'4_image_only':0.,'5_image_only':1.}


def test_final_evaluator_and_html_use_official_task_list(tmp_path):
    import hashlib
    import json
    from pathlib import Path
    from zipfile import ZipFile
    from PIL import Image
    from scr.metric.chartinfo import ARCHIVES,evaluate_archive
    from scr.route.reporting import write_report

    root=tmp_path
    image=root/'chart.jpg'
    Image.new('RGB',(40,40),'white').save(image)
    truth=dict(task1={'output':{'chart_type':'line'}},task6={'output':{
        'visual elements':{'lines':[[{'x':0,'y':1},{'x':1,'y':2}]]},
        'data series':[{'name':'A','data':[{'x':0,'y':1},{'x':1,'y':2}]}]}})
    archive=root/ARCHIVES[1]
    with ZipFile(archive,'w') as z:
        z.write(image,'set/images/chart.jpg')
        z.writestr('set/annotations_JSON/chart.json',json.dumps(truth))
        z.writestr('set/charts_per_task.json',json.dumps({'task_1.1':['chart.jpg'],'task_1.4':[],
                    'task_1.5':[],'task_1.6':['chart.jpg'],'task_2':['chart.jpg']}))
    digest=hashlib.sha256(image.read_bytes()).hexdigest()
    p=root/'prediction.json';p.write_text(json.dumps(dict(source_sha256=digest,views=[])))
    row=dict(sample_id='chart',image_path=str(image),original_image_path=str(image),status='held',role='historical',
             image_sha256=digest,prediction_path=str(p),source_unchanged=True,trace_dir=str(root),released_count=0,candidate_count=0)
    result=evaluate_archive([row],archive)
    assert result['metrics']['7']==dict(eligible=1,scored=1,undefined=0,mean=0.)
    assert result['chartinfo_samples']['chart']['tolerance']['gt_points']==2
    path=write_report(root,[row],result)
    assert 'samples/chart.html' in path.read_text() and (root/'samples/chart.html').exists()
