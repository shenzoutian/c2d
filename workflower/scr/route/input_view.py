"""Build whole-image and panel views on a common pixel grid for VLM, ISeg and CV."""
from pathlib import Path
from ISeg.ISeg_f2d.canvas import MAX_VIEW_SIDE, model_canvas as _model_canvas

GEOMETRY_POLICY = 'native_pixels_with_long_edge_limit'


def normalize_source(source, directory, soft_mask=None):
    from scr.cv_crop.normalization import normalize_image
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    import hashlib
    from PIL import Image
    from .contracts.digest import sha256_file
    record=normalize_image(source,directory/'source_rgb.png',soft_mask)
    with Image.open(record['image_path']) as opened:
        rgb=opened.convert('RGB')
    canvas,content,forward,inverse=_model_canvas(rgb)
    path=directory/'normalized.png';canvas.save(path)
    record.update(image_path=str(path),image_sha256=sha256_file(path),
        decoded_rgb_sha256=hashlib.sha256(canvas.tobytes()).hexdigest(),
        source_size=list(rgb.size),size=list(canvas.size),geometry_changed=rgb.size!=canvas.size,
        geometry_policy=GEOMETRY_POLICY,content_box=content,
        source_to_view=forward,view_to_source=inverse)
    return record


def whole_image_view(normalization, directory):
    from PIL import Image
    directory=Path(directory)
    width,height=normalization['size']
    valid=directory/'p000.valid.png';excluded=directory/'p000.excluded.png'
    from PIL import ImageChops
    support=Image.new('L',(width,height),0)
    support.paste(255,tuple(normalization['content_box']))
    support.save(valid);ImageChops.invert(support).save(excluded)
    source_width,source_height=normalization['source_size']
    image=normalization['image_path'];digest=normalization['image_sha256']
    pixels=normalization['decoded_rgb_sha256']
    view=dict(view_id='p000',image_son_id='p000',status='ready',view_origin='single_full_image',
        image_path=image,raw_image_path=image,image_sha256=digest,raw_image_sha256=digest,
        decoded_rgb_sha256=pixels,raw_decoded_rgb_sha256=pixels,
        source_uid=normalization['source_sha256'][:20],source_size_hw=[source_height,source_width],
        crop_bbox=[0,0,source_width,source_height],source_box_px=[0,0,source_width,source_height],
        view_size_hw=[height,width],content_box=normalization['content_box'],geometry_policy=GEOMETRY_POLICY,
        source_to_view=normalization['source_to_view'],crop_to_source=normalization['view_to_source'],
        analysis_policy='full_image_without_detection_or_crop',kind='main',parent_view_id=None,children=[],
        valid_mask_path=str(valid),excluded_mask_path=str(excluded),valid_area_px=sum(support.histogram()[1:]))
    return dict(format='f2d-input-view.v1',status='complete',source=normalization['source'],
        normalization=normalization,views=[view],detections=[],crop_applied=False,
        detector=dict(status='skipped',reason='confirmed_single_layout'),
        hierarchy=dict(method='vlm_single_whole_source',panels=[dict(view_id='p000',kind='main',parent_view_id=None)]))

def panel_model_view(view, directory):
    """Register a scoped panel on the model canvas and compose back to original source pixels."""
    import hashlib
    import numpy as np
    from PIL import Image, ImageChops
    from .contracts.digest import sha256_file
    directory=Path(directory);directory.mkdir(exist_ok=True)
    vid=view['view_id']
    with Image.open(view['image_path']) as image:
        rgb,box,forward,inverse=_model_canvas(image.convert('RGB'))
    l,t,r,b=box
    mask=Image.new('L',rgb.size,0)
    with Image.open(view['valid_mask_path']) as valid:
        content_size=(r-l,b-t)
        mask.paste(valid if valid.size==content_size else valid.resize(content_size,Image.Resampling.NEAREST),(l,t))
    # LANCZOS can bleed a neighbour into excluded raster cells.
    rgb=Image.composite(rgb,Image.new('RGB',rgb.size,'white'),mask)
    path=directory/(vid+'.png');rgb.save(path)
    valid_path=directory/(vid+'.valid.png');mask.save(valid_path)
    excluded=directory/(vid+'.excluded.png');ImageChops.invert(mask).save(excluded)
    return dict(view,view_origin='panel_crop',image_path=str(path),image_sha256=sha256_file(path),
        decoded_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        source_to_view=(np.asarray(forward)@view['source_to_view']).tolist(),
        crop_to_source=(np.asarray(view['crop_to_source'])@inverse).tolist(),view_size_hw=[rgb.height,rgb.width],
        geometry_policy=GEOMETRY_POLICY,
        valid_mask_path=str(valid_path),excluded_mask_path=str(excluded),content_box=box,
        valid_area_px=sum(mask.histogram()[1:]))
