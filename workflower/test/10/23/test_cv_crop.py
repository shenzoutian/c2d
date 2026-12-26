"""Current crop contracts: true pixels, separate geometry and explicit failure."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from scr.cv_crop import (PanelDetection, MatMMYOLODetector, ContentAwareRefiner,
                         normalize_image, crop_panels)
from scr.cv_crop.panels import select_detections


def make_image(path, size=(200,100), mode='RGB', color='white'):
    Image.new(mode,size,color).save(path)
    return path


def test_import_does_not_initialize_torch_or_detector():
    import subprocess,sys
    result=subprocess.run([sys.executable,'-c',
        'import sys;import scr.cv_crop;assert "torch" not in sys.modules;assert "ultralytics" not in sys.modules'],cwd=Path(__file__).resolve().parents[3],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_rgba_and_smask_composite_on_white_without_changing_black_science(tmp_path):
    source=make_image(tmp_path/'alpha.png',(2,1),'RGBA',(0,0,0,0))
    im=Image.open(source);im.putpixel((1,0),(0,0,0,255));im.save(source)
    before=source.read_bytes()
    receipt=normalize_image(source,tmp_path/'normalized.png')
    assert np.asarray(Image.open(receipt['image_path'])).tolist()==[[[255,255,255],[0,0,0]]]
    assert source.read_bytes()==before and receipt['alpha_applied']
    black=make_image(tmp_path/'black.png',(2,1),color='black')
    out=normalize_image(black,tmp_path/'black-normalized.png')
    assert np.array(Image.open(out['image_path'])).max()==0
    mask=Image.new('L',(2,1),0);mask.putpixel((1,0),128);mask.save(tmp_path/'smask.png')
    out=normalize_image(black,tmp_path/'smask-normalized.png',tmp_path/'smask.png')
    assert np.asarray(Image.open(out['image_path'])).tolist()==[[[255,255,255],[127,127,127]]]


def test_alpha_and_declared_softmask_multiply_not_replace(tmp_path):
    source=make_image(tmp_path/'alpha.png',(1,1),'RGBA',(0,0,0,128))
    mask=make_image(tmp_path/'mask.png',(1,1),'L',128)
    normalize_image(source,tmp_path/'out.png',mask)
    assert Image.open(tmp_path/'out.png').getpixel((0,0))==(191,191,191)


def test_normalization_rejects_wrong_mask_and_existing_dest(tmp_path):
    source=make_image(tmp_path/'source.png')
    mask=make_image(tmp_path/'mask.png',(2,2),'L',255)
    with pytest.raises(ValueError,match='matching_grayscale'):normalize_image(source,tmp_path/'out.png',mask)
    with pytest.raises(ValueError,match='new'):normalize_image(source,source)
    assert not (tmp_path/'out.png').exists()


def test_matmm_adapter_lazy_pinned_local_weights_and_validated_predictions(tmp_path):
    weights=tmp_path/'model.pt';weights.write_bytes(b'fixture')
    calls=[]
    result=SimpleNamespace(orig_shape=(100,200),names={0:'A',1:'single',2:'alien'},
        boxes=SimpleNamespace(xyxy=np.array([[10,20,90,80],[100,10,190,90],[0,0,20,20]]),
                              conf=np.array([.9,.8,.9]),cls=np.array([0,1,2])))
    class Fake:
        def predict(self,**kw):calls.append(kw);return [result]
    loads=[]
    detector=MatMMYOLODetector(weights,weights_sha256=hashlib.sha256(b'fixture').hexdigest(),model_factory=lambda p:loads.append(p) or Fake())
    assert loads==[]
    detections=detector.detect(tmp_path/'input.png')
    assert len(detections)==2 and detections[0].bbox==(.05,.2,.45,.8)
    assert detections[0].label=='A' and detections[1].label is None
    assert calls[0]['device']=='cpu' and len(detector.receipt['rejected'])==1
    detector.detect(tmp_path/'input.png');assert len(loads)==1
    bad=MatMMYOLODetector(weights,weights_sha256='bad',model_factory=lambda p:pytest.fail('must verify first'))
    with pytest.raises(RuntimeError,match='sha256'):bad.detect('anything')


def test_nms_preserves_insets_and_reading_order_and_reports_filtering():
    raw=[PanelDetection((.6,.1,.9,.9),.8,'B'), PanelDetection((.1,.12,.4,.9),.9,'A'),
         PanelDetection((.11,.12,.4,.9),.7,'A'),PanelDetection((.2,.2,.3,.3),.95,None,'inset',1),
         PanelDetection((.01,.01,.05,.05),.1)]
    kept,audit=select_detections(raw)
    assert kept==[1,3,0]
    assert {x['reason'] for x in audit}=={'duplicate','below_confidence'}
    with pytest.raises(ValueError,match='parent'):
        select_detections([PanelDetection((0,0,1,1),.1),PanelDetection((.2,.2,.3,.3),.9,None,'inset',0)])


def test_content_expands_title_but_preserves_detector_and_neighbour(tmp_path):
    image=Image.new('RGB',(400,200),'white');draw=ImageDraw.Draw(image)
    draw.rectangle((65,48,85,53),fill='black')  # sparse title above first detection
    draw.rectangle((170,85,177,100),fill='black')  # own right-side context
    draw.rectangle((230,90,250,100),fill='black') # neighbour data
    detections=[PanelDetection((.1,.3,.4,.8),.9,'A'),PanelDetection((.55,.3,.9,.8),.9,'B')]
    before=[d.bbox for d in detections]
    regions=ContentAwareRefiner().refine(image,detections)
    assert regions[0]['crop_bbox'][1]<=48
    assert regions[0]['crop_bbox'][2]<220
    assert [d.bbox for d in detections]==before
    assert regions[1]['crop_bbox'][0]>=190


def test_sparse_noise_does_not_expand_and_dense_boundary_is_ambiguous():
    image=Image.new('RGB',(200,100),'white');image.putpixel((35,40),(0,0,0))
    detection=PanelDetection((.2,.2,.8,.8),.9)
    result=ContentAwareRefiner().refine(image,[detection])[0]
    assert result['crop_bbox']==[40,20,160,80]
    ImageDraw.Draw(image).line((20,25,20,70),fill='black')
    result=ContentAwareRefiner().refine(image,[detection])[0]
    assert result['crop_bbox'][0]==40 and result['status']=='ambiguous'


def test_diagonal_neighbour_cannot_be_entered_by_corner_expansion():
    image=Image.new('RGB',(400,200),'white');d=ImageDraw.Draw(image)
    d.rectangle((168,70,176,90),fill='black');d.rectangle((130,113,150,120),fill='black')
    detections=[PanelDetection((.1,.1,.4,.55),.9),PanelDetection((.43,.56,.9,.95),.9)]
    result=ContentAwareRefiner(max_expansion_fraction=.2).refine(image,detections)[0]['crop_bbox']
    from scr.cv_crop.types import overlap_area,pixel_box
    assert overlap_area(result,pixel_box(detections[1].bbox,image.size))==0


def test_independent_inset_pixels_transforms_and_parent_valid_mask(tmp_path):
    source=make_image(tmp_path/'source.png',(100,100));im=Image.open(source)
    ImageDraw.Draw(im).rectangle((40,40,59,59),fill='red');im.save(source)
    class Detector:
        name='fixture'
        def detect(self,path):return [PanelDetection((.1,.1,.9,.9),.9,'A'),PanelDetection((.4,.4,.6,.6),.9,None,'inset',0)]
    result=crop_panels(source,tmp_path/'out',Detector(),refine=False)
    assert result['status']=='complete'
    parent,child=result['views']
    assert child['parent_view_id']==parent['view_id']
    assert Image.open(child['image_path']).getpixel((0,0))==(255,0,0)
    assert Image.open(parent['image_path']).getpixel((30,30))==(255,255,255)
    assert Image.open(parent['raw_image_path']).getpixel((30,30))==(255,0,0)
    assert parent['image_sha256']==hashlib.sha256(Path(parent['image_path']).read_bytes()).hexdigest()
    assert parent['decoded_rgb_sha256']==hashlib.sha256(np.asarray(Image.open(parent['image_path'])).tobytes()).hexdigest()
    assert Image.open(parent['valid_mask_path']).getpixel((30,30))==0
    assert child['crop_to_source']==[[1,0,40],[0,1,40],[0,0,1]]
    assert parent['detection_bbox']==[.1,.1,.9,.9]
    assert json.loads((tmp_path/'out/crop_manifest.json').read_text())['views']==result['views']


def test_multilevel_insets_keep_stable_tree_order_and_mask_actual_child_crop(tmp_path):
    source=make_image(tmp_path/'source.png',(100,100),color='blue')
    image=Image.open(source)
    ImageDraw.Draw(image).rectangle((20,20,79,79),fill='red')
    ImageDraw.Draw(image).rectangle((35,35,54,54),fill='green')
    image.save(source)
    # Original detector indices need not already be in parent-before-child order.
    raw=[PanelDetection((.35,.35,.55,.55),.9,None,'inset',2),
         PanelDetection((.1,.1,.9,.9),.9,'A'),
         PanelDetection((.25,.25,.75,.75),.9,None,'inset',1)]
    assert select_detections(raw)[0]==[1,2,0]
    class ExpandedChildren:
        def refine(self,image,detections):
            return [dict(crop_bbox=box,status='expanded',reasons=['fixture_context'])
                    for box in ([10,10,90,90],[20,20,80,80],[33,33,57,57])]
    result=crop_panels(source,tmp_path/'out',SimpleNamespace(detect=lambda path:raw),refiner=ExpandedChildren())
    assert result['status']=='complete',result['errors']
    parent,child,grandchild=result['views']
    assert [v['detection_index'] for v in result['views']]==[1,2,0]
    assert parent['children']==[child['view_id']] and child['children']==[grandchild['view_id']]
    assert child['parent_view_id']==parent['view_id'] and grandchild['parent_view_id']==child['view_id']
    assert Image.open(parent['image_path']).getpixel((11,11))==(255,255,255)
    assert Image.open(parent['raw_image_path']).getpixel((11,11))==(255,0,0)
    assert Image.open(child['image_path']).getpixel((14,14))==(255,255,255)
    assert Image.open(child['image_path']).getpixel((1,1))==(255,0,0)
    assert Image.open(grandchild['image_path']).getpixel((3,3))==(0,128,0)
    assert grandchild['crop_to_source']==[[1,0,33],[0,1,33],[0,0,1]]
    assert parent['valid_area_px']==80*80-60*60
    assert child['valid_area_px']==60*60-24*24


def test_inset_cycles_are_rejected_before_geometric_validation():
    with pytest.raises(ValueError,match='inset_parent_cycle'):
        select_detections([PanelDetection((.1,.1,.9,.9),.9,None,'inset',1),
                           PanelDetection((.2,.2,.8,.8),.9,None,'inset',0)])
    with pytest.raises(ValueError,match='inset_parent_cycle'):
        select_detections([PanelDetection((.1,.1,.9,.9),.9,None,'inset',0)])


def test_empty_detector_never_falls_back_to_whole_image(tmp_path):
    source=make_image(tmp_path/'source.png')
    result=crop_panels(source,tmp_path/'out',SimpleNamespace(detect=lambda p:[]))
    assert result['status']=='failed' and result['views']==[]
    assert result['errors'][0]['code']=='no_panels_detected'


def test_failed_detector_is_recorded_without_false_success(tmp_path):
    source=make_image(tmp_path/'source.png')
    def fail(p):raise RuntimeError('detector offline')
    result=crop_panels(source,tmp_path/'out',SimpleNamespace(detect=fail))
    assert result['status']=='failed' and 'detector offline' in result['errors'][0]['message']
    assert (tmp_path/'out/crop_manifest.json').is_file()








def test_crop_stage_consumes_the_declared_hierarchy_and_invents_none(tmp_path):
    """The detector owns kind/parent_index; cropping only relays the declaration."""
    source=make_image(tmp_path/'source.png',(200,200))
    detector=SimpleNamespace(detect=lambda p:[PanelDetection((.1,.1,.9,.9),.9,'A'),
                                            PanelDetection((.5,.2,.8,.5),.8,'B')])
    result=crop_panels(source,tmp_path/'out',detector)
    assert len(result['views'])==2
    assert all(v['parent_view_id'] is None for v in result['views'])
    assert result['hierarchy']==dict(method='detector_declared_nesting_v1',
        panels=[dict(index=0,kind='main',parent_index=None),dict(index=1,kind='main',parent_index=None)])


def test_filtered_low_confidence_panel_leaves_no_hierarchy_artefact(tmp_path):
    source=make_image(tmp_path/'source.png')
    detector=SimpleNamespace(detect=lambda p:[PanelDetection((.1,.1,.9,.9),.9,'A'),
                                            PanelDetection((.5,.2,.8,.5),.1,'B')])
    result=crop_panels(source,tmp_path/'out',detector)
    assert result['hierarchy']['panels']==[dict(index=0,kind='main',parent_index=None)]
    assert len(result['views'])==1
    assert len(result['detections'])==2  # rejected detector evidence is still retained
