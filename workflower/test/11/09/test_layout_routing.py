"""Routing protocol tests; synthetic images are not model quality evidence."""
from types import SimpleNamespace

import pytest
from PIL import Image

from scr.route.pipeline import Pipeline
from scr.route.contracts.semantic import Layout,VERSION
from scr.metric.end_to_end import _native_sample


class LayoutVLM:
    def __init__(self,kind='single',complete=True):
        self.kind=kind;self.complete=complete;self.calls=[]
        self.client=SimpleNamespace(response_traces=[])

    def infer_task(self,task,image,**kwargs):
        self.calls.append((task,str(image),kwargs))
        assert task=='layout'
        return dict(schema_version=VERSION,images_id=kwargs['images_id'],image_son_id=None,
            layout=dict(layout_type=self.kind,complete=self.complete,issues=[]))


def test_single_keeps_source_pixels_and_never_calls_detector_or_crop(tmp_path,monkeypatch):
    import scr.cv_crop
    monkeypatch.setattr(scr.cv_crop,'crop_panels',lambda *a,**kw:pytest.fail('single must not crop'))
    monkeypatch.setattr(scr.cv_crop.MatMMYOLODetector,'detect',lambda *a,**kw:pytest.fail('single must not detect'))
    source=tmp_path/'source.png';image=Image.new('RGB',(91,57),'black');image.putpixel((90,56),(1,2,3));image.save(source)
    original=source.read_bytes();vlm=LayoutVLM();pipeline=Pipeline(vlm=vlm,predictor=None)
    seen=[]
    def consume(view,*args):
        seen.append(view)
        return dict(view_id=view['view_id'],view=view,status='complete',measurement=dict(candidate_count=0,released_count=0))
    monkeypatch.setattr(pipeline,'_view',consume)
    result=pipeline.run(source,tmp_path/'run');view=seen[0]
    assert result['status']=='complete' and result['routing']['decision']=='single_full_image'
    assert view['crop_bbox']==[0,0,91,57] and view['source_size_hw']==[57,91]
    assert Image.open(view['image_path']).tobytes()==image.tobytes()
    assert Image.open(vlm.calls[0][1]).size==image.size
    assert Image.open(view['valid_mask_path']).getextrema()==(255,255)
    assert Image.open(view['excluded_mask_path']).getextrema()==(0,0)
    assert source.read_bytes()==original and 'detection_bbox' not in view
    assert view['image_son_id']==view['view_id']=='p000'
    assert vlm.calls[0][2]==dict(images_id='source.png',image_son_id=None)


@pytest.mark.parametrize('kind,complete',[('single',False),('unknown',False),('non_chart',True)])
def test_uncertain_layout_preserves_observation_and_attempts_measurement(tmp_path,monkeypatch,kind,complete):
    source=tmp_path/'source.png';Image.new('RGB',(20,20)).save(source)
    vlm=LayoutVLM(kind,complete);pipeline=Pipeline(vlm=vlm,predictor=None)
    monkeypatch.setattr(pipeline,'_view',lambda v,*a:dict(view_id=v['view_id'],view=v,status='held'))
    result=pipeline.run(source,tmp_path/'run')
    assert len(result['views'])==1 and result['layout_observation']['layout']['complete']==complete
    assert result['routing']['detector_status']=='skipped'


@pytest.mark.parametrize('kind',['inset','subplot'])
def test_multi_panel_detector_receipt_scope_transform_and_independent_execution(tmp_path,monkeypatch,kind):
    import numpy as np
    from scr.cv_crop import PanelDetection
    from PIL import ImageDraw
    source=tmp_path/'source.png'
    im=Image.new('RGB',(320,200),'white')
    draw=ImageDraw.Draw(im)
    boxes=([(8,8,312,192),(60,60,180,150)] if kind=='inset'
           else [(8,10,145,190),(175,10,312,190)])
    for box in boxes:draw.rectangle(box,outline='black')
    im.save(source)
    class Detector:
        calls=0
        def detect(self,path):
            self.calls+=1
            return [PanelDetection((x/320,y/200,z/320,q/200),.15) for x,y,z,q in boxes]
    detector=Detector()
    pipeline=Pipeline(vlm=LayoutVLM(kind),predictor=None,detector_factory=lambda:detector)
    def consume(view,*args):
        if view['view_id']=='p000':raise ValueError('first_view_failed')
        return dict(view_id=view['view_id'],view=view,status='complete',measurement=dict(released_count=1,candidate_count=1))
    monkeypatch.setattr(pipeline,'_view',consume)
    result=pipeline.run(source,tmp_path/'result')
    assert detector.calls==1 and result['routing']['split_resolved'] and result['status']=='partial'
    main,second=(v['view'] for v in result['views'])
    assert main['image_son_id']=='p000' and second['image_son_id']=='p001'
    x0,y0,x1,y1=second['crop_bbox']
    assert Image.open(second['image_path']).size==(x1-x0,y1-y0)
    assert second['view_size_hw']==[y1-y0,x1-x0]
    assert second['source_to_view']==[[1,0,-x0],[0,1,-y0],[0,0,1]]
    assert np.allclose(np.asarray(second['crop_to_source'])@second['source_to_view'],np.eye(3))
    if kind=='inset':
        assert second['parent_view_id']=='p000'
        x,y,_=np.asarray(main['source_to_view'])@[100,90,1]
        assert Image.open(main['valid_mask_path']).getpixel((round(x),round(y)))==0
    else:assert second['parent_view_id'] is None


def test_unknown_cannot_be_confirmed_and_layout_cannot_localize():
    with pytest.raises(ValueError):Layout(layout_type='unknown',complete=True)
    with pytest.raises(ValueError):Layout(layout_type='single',complete=True,bbox=[0,0,1,1])


def test_shared_assembly_does_not_load_or_verify_matmm(tmp_path,monkeypatch):
    from scr.route import assembly
    from scr.route.config import load_config
    import ISeg.ISeg_f2d
    import scr.vlm.runtime
    import scr.vlm.client
    monkeypatch.setattr(assembly,'build_yolo_detector',lambda *a, **kw:pytest.fail('MatMM initialized'))
    monkeypatch.setattr(ISeg.ISeg_f2d,'ISegPredictor',lambda *a,**kw:object())
    monkeypatch.setattr(scr.vlm.runtime,'VLMRuntime',lambda *a,**kw:object())
    monkeypatch.setattr(scr.vlm.client,'VLMHTTPClient',lambda *a,**kw:object())
    config=load_config();config.crop.weights='/nonexistent/unneeded-detector.pt'
    pipeline=assembly.build_pipeline(config,tmp_path)
    assert isinstance(pipeline,Pipeline)
    assert 'crop_detector' not in [t['stage'] for t in pipeline.initialization_timings]


def target(panels=1):
    return dict(documents=dict(oracle=dict(panels=[dict(region_id=f'g{i}',tight_bbox_norm=[.1,.1,.9,.9],
        series=[dict(family='curve')]) for i in range(panels)]),consumer_view=dict(regions=[
            dict(region_id=f'g{i}',parent_region_id=None) for i in range(panels)])))


def prediction():
    return dict(routing=dict(decision='single_full_image',detector_status='skipped'),
        layout_observation=dict(layout=dict(layout_type='single',complete=True)),views=[dict(view_id='p000',
        view=dict(view_id='p000',view_origin='single_full_image',source_size_hw=[100,100],crop_bbox=[0,0,100,100],
            crop_to_source=[[1,0,0],[0,1,0],[0,0,1]]),chart_type=dict(types=['curve'],other_types=[],complete=True))])


def test_whole_source_correspondence_is_not_detector_precision():
    result=_native_sample(prediction(),target(),.5)
    assert result['counts']['matched_panels']==1
    assert result['metrics']['panel_recall'] is None and result['metrics']['panel_precision'] is None
    assert result['metrics']['input_panel_scope_recall']==1
    assert result['matching']['matches'][0]['split_iou'] is None
    assert result['detector_matching']['matches'] == []
    assert result['layout_quality']['correct']


def test_wrong_single_prediction_cannot_match_multi_panel_gt():
    result=_native_sample(prediction(),target(2),.5)
    assert result['counts']['matched_panels']==0
    assert result['layout_quality']['correct'] is False
