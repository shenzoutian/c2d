"""Traceable native crops derived only from predicted symbol-mask support.

This improves the visibility of small symbols without changing model evidence.
It does not infer or certify a legend/text region, bind an identity, or certify
mask quality. Scattered support may expand the exact crop to the whole canvas;
the runtime rejects that context without removing any predicted Mask pixels.
"""
from io import BytesIO
from pathlib import Path
import hashlib

from PIL import Image


FORMAT='f2d-symbol-focus.v1'
METHOD='nonzero_symbol_shared_native_crop'
ROLES=('symbol_context_rgb','symbol_context_mask')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path,mode,*,png=False):
    path=Path(path).resolve()
    data=path.read_bytes()
    with Image.open(BytesIO(data)) as opened:
        if opened.mode!=mode:
            raise ValueError(f'Symbol focus requires native {mode} image: {path}')
        if png and opened.format!='PNG':
            raise ValueError('Symbol focus derivatives must be actual PNG files')
        image=opened.copy()
    return image,dict(path=str(path),shape=[image.height,image.width],mode=mode,
        file_sha256=_sha(data),pixel_sha256=_sha(image.tobytes()))


def _sources(image_path,symbol_path):
    rgb,rgb_receipt=_read(image_path,'RGB')
    mask,mask_receipt=_read(symbol_path,'L')
    if rgb.size!=mask.size:
        raise ValueError('Symbol focus requires the same original RGB/mask canvas shape')
    return rgb,mask,[dict(role='original_rgb',**rgb_receipt),dict(role='symbol',**mask_receipt)]


def _geometry(mask):
    support=mask.getbbox()
    if support is None:
        raise ValueError('Symbol focus requires nonempty symbol-mask support')
    left,top,right,bottom=support
    padding_x=max(220,8*(right-left))
    padding_y=max(16,2*(bottom-top))
    x0,y0=max(0,left-padding_x),max(0,top-padding_y)
    x1,y1=min(mask.width,right+padding_x),min(mask.height,bottom+padding_y)
    return dict(source_shape=[mask.height,mask.width],symbol_support_bbox=list(support),
        support_pixels=sum(mask.histogram()[1:]),padding_px=dict(x=padding_x,y=padding_y),
        crop_bbox=[x0,y0,x1,y1],
        source_to_focus=[[1,0,-x0],[0,1,-y0],[0,0,1]],
        focus_to_source=[[1,0,x0],[0,1,y0],[0,0,1]])


def create_symbol_focus(image_path,symbol_path,output):
    """Write an RGB/L crop pair, preserving every included source pixel.

    crop_bbox uses exclusive right/bottom coordinates on the original canvas.
    Every nonzero uint8 mask value counts as support; its value is not binarized.
    The output directory may exist, but derivative files are never overwritten.
    """
    rgb,mask,sources=_sources(image_path,symbol_path)
    geometry=_geometry(mask)
    directory=Path(output).resolve()
    paths=[directory/'symbol-context-rgb.png',directory/'symbol-context-mask.png']
    source_paths={Path(item['path']) for item in sources}
    if any(path.resolve() in source_paths for path in paths):
        raise ValueError('Symbol focus must not overwrite source images')
    if any(path.exists() for path in paths):
        raise FileExistsError('Symbol focus derivative already exists')
    directory.mkdir(parents=True,exist_ok=True)
    images=[]
    for role,path,source in zip(ROLES,paths,(rgb,mask)):
        crop=source.crop(tuple(geometry['crop_bbox']))
        payload=BytesIO();crop.save(payload,format='PNG')
        data=payload.getvalue()
        with path.open('xb') as stream:stream.write(data)
        images.append(dict(role=role,path=str(path),shape=[crop.height,crop.width],mode=crop.mode,
            file_sha256=_sha(data),pixel_sha256=_sha(crop.tobytes())))
    return dict(format=FORMAT,method=METHOD,**geometry,source_images=sources,images=images)


def validate_symbol_focus(focus,image_path,symbol_path):
    """Recompute support/crop/transforms and verify the exact source-derived PNGs.

    Hashes alone are insufficient: derivative pixels must equal the native crop.
    Validation never repairs metadata, rewrites pixels, or consults predicted boxes.
    """
    if not isinstance(focus,dict) or focus.get('format')!=FORMAT or focus.get('method')!=METHOD:
        raise ValueError('Unsupported symbol-focus method or format')
    rgb,mask,sources=_sources(image_path,symbol_path)
    expected=_geometry(mask)
    if any(focus.get(key)!=value for key,value in expected.items()):
        raise ValueError('Symbol-focus support, shared crop, or inverse transforms changed')
    if focus.get('source_images')!=sources:
        raise ValueError('Symbol-focus source file/pixel identity changed')
    images=focus.get('images')
    if (not isinstance(images,list) or len(images)!=2 or any(not isinstance(item,dict) for item in images)
            or [item.get('role') for item in images]!=list(ROLES)):
        raise ValueError('Symbol focus requires ordered RGB/mask image roles')
    paths=[]
    for item,source,mode in zip(images,(rgb,mask),('RGB','L')):
        if not isinstance(item.get('path'),str):raise ValueError('Symbol-focus image path is required')
        path=Path(item['path']).resolve()
        if path in {Path(s['path']) for s in sources}:
            raise ValueError('Symbol-focus derivatives must be separate from source images')
        image,receipt=_read(path,mode,png=True)
        if item!={'role':item['role'],**receipt}:
            raise ValueError('Symbol-focus derivative file/pixel identity changed')
        native=source.crop(tuple(expected['crop_bbox']))
        if image.size!=native.size or image.tobytes()!=native.tobytes():
            raise ValueError('Symbol-focus pixels are not the exact native shared crop')
        paths.append(path)
    return paths
