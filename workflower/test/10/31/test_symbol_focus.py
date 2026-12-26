"""Native symbol context evidence; CPU only, no model or service requests."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from scr.vlm.focus import create_symbol_focus,validate_symbol_focus


def inputs(tmp_path,shape=(120,600),support=(290,50,295,53)):
    height,width=shape
    y,x=np.indices(shape)
    rgb=np.stack((x%256,y%256,(x+y)%256),axis=-1).astype('uint8')
    mask=np.zeros(shape,dtype='uint8')
    left,top,right,bottom=support
    mask[top:bottom,left:right]=1
    mask[top,left]=127;mask[bottom-1,right-1]=255
    image_path=tmp_path/'original.png';symbol_path=tmp_path/'symbol.png'
    Image.fromarray(rgb).save(image_path);Image.fromarray(mask).save(symbol_path)
    return image_path,symbol_path,rgb,mask


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def update_image_receipt(item):
    with Image.open(item['path']) as image:
        item.update(shape=[image.height,image.width],mode=image.mode,
            pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),file_sha256=digest(item['path']))


def test_focus_exact_pixels_shared_transform_gray_values_and_source_immutability(tmp_path):
    image_path,symbol_path,rgb,mask=inputs(tmp_path)
    before=[digest(image_path),digest(symbol_path)]
    result=create_symbol_focus(image_path,symbol_path,tmp_path/'focus')
    assert result['crop_bbox']==[70,34,515,69]
    assert result['source_shape']==[120,600]
    assert result['symbol_support_bbox']==[290,50,295,53]
    assert result['support_pixels']==15
    assert result['padding_px']=={'x':220,'y':16}
    assert result['source_to_focus']==[[1,0,-70],[0,1,-34],[0,0,1]]
    assert np.array_equal(np.asarray(result['source_to_focus'])@np.asarray(result['focus_to_source']),np.eye(3))
    paths=validate_symbol_focus(result,image_path,symbol_path)
    assert paths==[Path(item['path']) for item in result['images']]
    for path,source,mode in zip(paths,(rgb,mask),('RGB','L')):
        with Image.open(path) as image:
            assert image.format=='PNG' and image.mode==mode
            assert np.array_equal(np.asarray(image),source[34:69,70:515])
    with Image.open(paths[1]) as cropped:assert set(np.asarray(cropped).ravel())=={0,1,127,255}
    assert [digest(image_path),digest(symbol_path)]==before


@pytest.mark.parametrize('shape,support,bbox,padding',[
    ((25,120),(0,0,5,3),[0,0,120,19],{'x':220,'y':16}),
    ((200,800),(350,80,385,90),[70,60,665,110],{'x':280,'y':20}),
])
def test_focus_padding_uses_support_extent_and_clips_only_to_canvas(tmp_path,shape,support,bbox,padding):
    image,symbol,_,_=inputs(tmp_path,shape,support)
    result=create_symbol_focus(image,symbol,tmp_path/'focus')
    assert result['crop_bbox']==bbox and result['padding_px']==padding
    validate_symbol_focus(result,image,symbol)


@pytest.mark.parametrize('fault',['empty','mask_rgb','mask_1bit','image_rgba','canvas_shape'])
def test_focus_rejects_empty_support_or_non_native_inputs_without_output(tmp_path,fault):
    image,symbol,_,_=inputs(tmp_path)
    if fault=='empty':Image.new('L',(600,120),0).save(symbol)
    elif fault=='mask_rgb':Image.open(symbol).convert('RGB').save(symbol)
    elif fault=='mask_1bit':Image.open(symbol).convert('1').save(symbol)
    elif fault=='image_rgba':Image.open(image).convert('RGBA').save(image)
    else:Image.new('L',(120,600),255).save(symbol)
    with pytest.raises(ValueError):create_symbol_focus(image,symbol,tmp_path/'focus')
    assert not (tmp_path/'focus').exists()


@pytest.mark.parametrize('field,value',[
    ('crop_bbox',[69,34,514,69]),('source_shape',[121,600]),
    ('source_to_focus',[[1,0,0],[0,1,0],[0,0,1]]),
    ('focus_to_source',[[1,0,70],[0,1,35],[0,0,1]]),
    ('padding_px',{'x':221,'y':16}),('support_pixels',14),
])
def test_focus_validation_recomputes_geometry_not_just_declared_hashes(tmp_path,field,value):
    image,symbol,_,_=inputs(tmp_path)
    result=create_symbol_focus(image,symbol,tmp_path/'focus')
    result[field]=value
    with pytest.raises(ValueError,match='support, shared crop, or inverse transforms'):
        validate_symbol_focus(result,image,symbol)


@pytest.mark.parametrize('tamper',['pixel','resize','file_hash','source_pixel','source_file','roles'])
def test_focus_rejects_source_or_derived_drift_even_with_rehashed_fake_crop(tmp_path,tamper):
    image,symbol,_,_=inputs(tmp_path)
    result=create_symbol_focus(image,symbol,tmp_path/'focus')
    item=result['images'][1]
    if tamper in {'pixel','resize'}:
        with Image.open(item['path']) as opened:changed=opened.copy()
        if tamper=='pixel':changed.putpixel((0,0),93)
        else:changed=changed.resize((changed.width+1,changed.height),Image.Resampling.NEAREST)
        changed.save(item['path']);update_image_receipt(item)
    elif tamper=='file_hash':item['file_sha256']='0'*64
    elif tamper=='source_pixel':result['source_images'][0]['pixel_sha256']='0'*64
    elif tamper=='source_file':
        with Image.open(image) as opened:changed=opened.copy()
        changed.save(image,compress_level=0)
    else:result['images'].reverse()
    with pytest.raises(ValueError):validate_symbol_focus(result,image,symbol)


def test_focus_refuses_overwriting_sources_or_prior_derivatives(tmp_path):
    image,symbol,_,_=inputs(tmp_path)
    destination=tmp_path/'focus';destination.mkdir()
    source=destination/'symbol-context-rgb.png';source.write_bytes(image.read_bytes())
    before=digest(source)
    with pytest.raises(ValueError,match='overwrite source'):create_symbol_focus(source,symbol,destination)
    assert digest(source)==before
    result=create_symbol_focus(image,symbol,tmp_path/'fresh')
    before=[digest(item['path']) for item in result['images']]
    with pytest.raises(FileExistsError):create_symbol_focus(image,symbol,tmp_path/'fresh')
    assert [digest(item['path']) for item in result['images']]==before
