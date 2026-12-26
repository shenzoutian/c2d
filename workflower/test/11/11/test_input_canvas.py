import numpy as np
import pytest
from PIL import Image
from scr.route.input_view import normalize_source,whole_image_view

@pytest.mark.parametrize(('size','canvas_size'),[
    ((600,450),(600,450)), ((800,600),(800,600)), ((600,800),(600,800)),
    ((1024,1024),(1024,1024)), ((2048,1024),(1024,512)), ((101,17),(101,32)),
    ((7,13),(32,32)), ((135,4321),(32,1024)), ((9999,31),(1024,32)),
])
def test_native_pixels_size_bound_and_inverse_transform(tmp_path,size,canvas_size):
    source=tmp_path/'source.png';Image.new('RGB',size,'black').save(source)
    before=source.read_bytes(); n=normalize_source(source,tmp_path/'input');v=whole_image_view(n,tmp_path/'input')['views'][0]
    a=np.asarray(Image.open(v['image_path']));valid=np.asarray(Image.open(v['valid_mask_path']));excluded=np.asarray(Image.open(v['excluded_mask_path']))
    assert a.shape==(canvas_size[1],canvas_size[0],3)
    assert v['view_size_hw']==list(a.shape[:2])
    assert np.all(a[valid==0]==255) and np.all(a[valid>0]==0)
    assert np.all(valid.astype(int)+excluded==255)
    assert v['valid_area_px']==np.count_nonzero(valid)
    forward=np.asarray(v['source_to_view']);inverse=np.asarray(v['crop_to_source'])
    np.testing.assert_allclose(inverse@forward,np.eye(3),atol=1e-12)
    left,top,right,bottom=n['content_box']
    np.testing.assert_allclose(forward@[-.5,-.5,1],[left-.5,top-.5,1])
    np.testing.assert_allclose(forward@[size[0]-.5,size[1]-.5,1],[right-.5,bottom-.5,1])
    from scr.metric.end_to_end import _whole_source_transform
    assert _whole_source_transform(v)
    broken=dict(v,crop_to_source=[[1,0,99],[0,1,0],[0,0,1]])
    assert not _whole_source_transform(broken)
    assert source.read_bytes()==before
    if max(size)<=1024:
        assert a[top:bottom,left:right].tobytes()==Image.open(source).tobytes()
        assert forward[0,0]==forward[1,1]==1.


@pytest.mark.parametrize(('crop_size','canvas_size'), [((600,450),(600,450)), ((1537,901),(1024,600)), ((13,50),(32,50))])
def test_panel_uses_actual_grid_and_transforms_excluded_areas(tmp_path,crop_size,canvas_size):
    from scr.route.input_view import panel_model_view
    width,height=crop_size
    rgb=np.zeros((height,width,3),dtype=np.uint8)
    rgb[...,1]=np.arange(width)%251
    valid=np.full((height,width),255,dtype=np.uint8)
    valid[height//4:height//2,width//4:width//2]=0
    rgb[valid==0]=255
    path=tmp_path/'crop.png'; Image.fromarray(rgb).save(path)
    valid_path=tmp_path/'valid.png'; Image.fromarray(valid).save(valid_path)
    x0,y0=105,79
    view=dict(view_id='p003',image_path=str(path),valid_mask_path=str(valid_path),
              source_to_view=[[1,0,-x0],[0,1,-y0],[0,0,1]],
              crop_to_source=[[1,0,x0],[0,1,y0],[0,0,1]])
    result=panel_model_view(view,tmp_path/'model')
    assert result['view_size_hw']==list(canvas_size[::-1])
    mask=np.asarray(Image.open(result['valid_mask_path']))
    output=np.asarray(Image.open(result['image_path']))
    assert result['valid_area_px']==np.count_nonzero(mask)
    np.testing.assert_array_equal(np.asarray(Image.open(result['excluded_mask_path'])),255-mask)
    assert np.all(output[mask==0]==255)
    forward=np.asarray(result['source_to_view']); inverse=np.asarray(result['crop_to_source'])
    np.testing.assert_allclose(forward@inverse,np.eye(3),atol=1.e-12)
    left,top,right,bottom=result['content_box']
    np.testing.assert_allclose(forward@[x0-.5,y0-.5,1],[left-.5,top-.5,1])
    center=forward@[x0+width*.375,y0+height*.375,1]
    assert mask[round(center[1]),round(center[0])]==0
    if max(crop_size)<=1024:
        np.testing.assert_array_equal(output[top:bottom,left:right],rgb)
        np.testing.assert_array_equal(mask[top:bottom,left:right],valid)
