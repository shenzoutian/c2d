"""Offline report checks with real small NPZ archives and released-only plotting."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

import numpy as np
from PIL import Image
import pytest

from ISeg.ISeg_f2d.storage import Writer
from scr.route.reporting import write_report, _reconstruct


def fixture(root, role='showcase', sid='sample-1'):
    trace=root/'traces'/sid;trace.mkdir(parents=True)
    image=root/'inputs'/(sid+'.png');image.parent.mkdir(exist_ok=True)
    Image.new('RGB',(48,40),'white').save(image)
    masks=trace/'views/p000/mask/masks';writer=Writer(masks,'p000')
    point=np.zeros((40,48),np.uint8);point[20,20]=64;point[20,21]=192
    legend=np.zeros_like(point);legend[4:7,30:38]=255
    axis=np.zeros_like(point);axis[30,8:40]=255
    for key,value,family in [('point',point,'data'),('legend',legend,'legend'),('axis',axis,'coordinate')]:writer.add(key,value,family)
    storage=writer.storage;writer.close()
    index=dict(format='iseg-f2d-mask.v2',sample_id='p000',shape=[40,48],coordinate_space='view_pixels',
        visual_interface='rgb_shape_v1',children_status='computed',parent_semantics='predicted_legend_entry_and_type',
        mask_root=str(masks),parents=[dict(parent_id='g',entry_id='e',kind='scatter',children=[dict(child_id='c',geometry_mask='point',visible_mask='point')])],
        entries=[dict(entry_id='e',box=[30,4,38,7],symbol_mask='legend')],
        axis_tick=dict(status='computed',semantics='whole_axis_tick_geometry',shape=[40,48],mask='axis'),storage=storage,
        provenance=dict(backend='iseg',architecture='internal_legend_v1',checkpoint_sha256='a'*64,quality_status='not_validated_by_F2D'))
    index_path=trace/'views/p000/mask/mask_index.json';index_path.write_text(json.dumps(index))
    rows=[dict(x=1.,y=2.,released=True,measurement_valid=True),dict(x=999.,y=888.,released=False,measurement_valid=True)]
    comp=dict(component_id='c',series_id='s',kind='scatter',branch='mask',coordinate_id='xy',rows=rows)
    view=dict(view_id='p000',view=dict(image_path=str(image),crop_bbox=[0,0,48,40]),status='partial',mask_index=str(index_path),measurement=dict(components=[comp]))
    result=dict(format='f2d-result.v1',status='partial',views=[view],candidate_count=2,released_count=1,
        model_quality=[dict(view_id='p000',**index['provenance'])])
    prediction=trace/'result.json';prediction.write_text(json.dumps(result))
    (trace/'crop_manifest.json').write_text(json.dumps(dict(detections=[dict(bbox=[.1,.1,.9,.9])],views=[dict(crop_bbox=[0,0,48,40])])))
    (trace/'provider_traces.json').write_text('[]')
    return dict(sample_id=sid,role=role,group='real-chart',image_path=str(image),prediction_path=str(prediction),trace_dir=str(trace)),result,masks


def test_report_reads_real_masks_counts_rows_and_copies_portable_assets(tmp_path):
    record,result,masks=fixture(tmp_path)
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in masks.rglob('*.npz')}
    report=write_report(tmp_path,[record],{'benchmark':{'count':1,'iou':.5},'gt':{'never_draw':12345}})
    assert report==tmp_path/'report.html'
    text=report.read_text()
    assert str(tmp_path) not in text and 'quality status: not_validated_by_F2D' in text and 'a'*64 in text
    for ref in re.findall(r'(?:src|href)="([^"]+)"',text):
        assert not ref.startswith(('/', 'http:','https:','file:'))
        assert (tmp_path/unquote(ref)).is_file()
    audit=json.loads((tmp_path/'report-summary.json').read_text())['samples'][0]
    assert audit['candidate_count']==2 and audit['released_count']==1
    assert audit['views'][0]['counts']==dict(data=1,legend=1,coordinate=1,end_a=0,end_b=0)
    assert (tmp_path/'reconstruction/sample-1.png').is_file()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in before.items())
    images=list((Path(record['trace_dir'])/'diagnostics').rglob('all.png'))
    assert images and np.any(np.asarray(Image.open(images[0]))!=255)
    with (tmp_path/'candidates.csv').open(encoding='utf-8-sig') as f:candidates=list(csv.DictReader(f))
    with (tmp_path/'released.csv').open(encoding='utf-8-sig') as f:released=list(csv.DictReader(f))
    assert len(candidates)==2 and len(released)==1 and released[0]['x']=='1.0'
    assert 'never_draw' not in text


def test_reconstruction_only_plots_explicitly_released_rows(tmp_path,monkeypatch):
    from matplotlib.axes import Axes
    _,result,_=fixture(tmp_path)
    seen=[];original=Axes.scatter
    def capture(self,x,y,*args,**kwargs):
        seen.append((list(x),list(y)));return original(self,x,y,*args,**kwargs)
    monkeypatch.setattr(Axes,'scatter',capture)
    _,audit=_reconstruct(result,tmp_path/'reconstruction.png')
    assert seen==[([1.],[2.])] and audit['released_rows_used']==audit['plotted_rows']==1


def test_benchmark_has_separate_prediction_only_candidate_and_released_plots(tmp_path):
    record,_,_=fixture(tmp_path,role='benchmark')
    write_report(tmp_path,[record],{})
    audit=json.loads((tmp_path/'report-summary.json').read_text())['samples'][0]
    assert audit['candidate_reconstruction']['candidate_rows_used']==2
    assert audit['reconstruction']['released_rows_used']==1
    assert (tmp_path/'reconstruction/sample-1-candidate.png').is_file()
    assert (tmp_path/'reconstruction/sample-1.png').is_file()
    assert 'NOT VALIDATED' in (tmp_path/'report.html').read_text()


def test_failed_missing_inputs_and_historical_empty_rows_are_visible(tmp_path):
    record=dict(sample_id='missing',role='historical',group='g',image_path=str(tmp_path/'gone.png'),
                prediction_path=str(tmp_path/'gone.json'),trace_dir=str(tmp_path/'trace'))
    path=write_report(tmp_path,[record],{})
    text=path.read_text();audit=json.loads((tmp_path/'report-summary.json').read_text())['samples'][0]
    assert 'Prediction unavailable' in text and 'Input image unavailable' in text
    assert audit['candidate_count']==audit['released_count']==0 and audit['reconstruction']['status']=='empty'
    assert (tmp_path/'reconstruction/missing.png').is_file()


def test_missing_mask_is_placeholder_and_does_not_erase_released_rows(tmp_path):
    record,result,_=fixture(tmp_path)
    index=Path(result['views'][0]['mask_index']);value=json.loads(index.read_text());value['storage']['point']['file']='missing.npz';index.write_text(json.dumps(value))
    write_report(tmp_path,[record],{})
    audit=json.loads((tmp_path/'report-summary.json').read_text())['samples'][0]
    assert audit['views'][0]['status']=='unavailable' and audit['released_count']==1


def test_html_escapes_sample_metadata_and_confines_writes(tmp_path):
    record,_,_=fixture(tmp_path)
    record['sample_id']='<script>alert(1)</script>';record['group']='<unsafe>'
    report=write_report(tmp_path,[record],{})
    assert '<script>alert(1)</script>' not in report.read_text() and '&lt;script&gt;' in report.read_text()
    record['trace_dir']=str(tmp_path.parent/'outside-report')
    with pytest.raises(ValueError,match='inside run_dir'):write_report(tmp_path,[record],{})


def test_import_does_not_load_torch_matplotlib_or_models():
    result=subprocess.run([sys.executable,'-c',"import sys; import scr.route.reporting; assert 'torch' not in sys.modules; assert 'matplotlib' not in sys.modules"],cwd=Path(__file__).resolve().parents[3],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_reconstruction_draws_only_measurable_cartesian_families(tmp_path):
    """pie/donut/box have no measurement path, so they cannot reach a panel."""
    result=dict(views=[dict(view_id='v',measurement=dict(components=[
        dict(kind='pie',series_id='a',rows=[dict(fraction=.25,label='A',released=True)]),
        dict(kind='box',series_id='b',rows=[dict(whisker_low=0,q1=1,median=2,q3=3,whisker_high=4,category='B',released=True)])]))])
    _,audit=_reconstruct(result,tmp_path/'unmeasurable.png')
    assert audit['plotted_rows']==0 and audit['status']=='empty'
