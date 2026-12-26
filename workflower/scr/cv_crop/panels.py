"""Panel filtering, hierarchy-preserving ordering and independent source crops."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from .types import PanelDetection, pixel_box, iou
from .normalization import normalize_image, sha256_file
from .refiners import ContentAwareRefiner


def _save_json(path, value):
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def select_detections(raw, min_confidence=.5, duplicate_iou=.85):
    if not 0<=min_confidence<=1 or not 0<duplicate_iou<=1:
        raise ValueError('invalid_panel_filter_threshold')
    if not all(isinstance(d,PanelDetection) for d in raw):
        raise TypeError('detector_must_return_PanelDetection')
    kept=[];audit=[]
    for index,d in sorted(enumerate(raw),key=lambda p:(-p[1].confidence,p[0])):
        if d.confidence<min_confidence:
            audit.append(dict(index=index,reason='below_confidence',confidence=d.confidence,
                              threshold=min_confidence));continue
        duplicate=next((i for i in kept if raw[i].kind==d.kind and raw[i].parent_index==d.parent_index and iou(d.bbox,raw[i].bbox)>=duplicate_iou),None)
        if duplicate is not None:
            audit.append(dict(index=index,reason='duplicate',retained_index=duplicate,
                              overlap_iou=iou(d.bbox,raw[duplicate].bbox),threshold=duplicate_iou));continue
        kept.append(index)
    kept_set=set(kept)
    for index in kept:
        d=raw[index]
        if d.kind=='inset':
            if d.parent_index not in kept_set:
                raise ValueError('inset_parent_missing_or_invalid:'+str(index))
    # Check the declared graph before geometry so even a cyclic graph with
    # coincident boxes has an explicit cycle failure. Parents may be insets.
    finished=set()
    for index in kept:
        path=set();current=index
        while current is not None and current not in finished:
            if current in path:
                raise ValueError('inset_parent_cycle:'+str(current))
            path.add(current)
            current=raw[current].parent_index
        finished.update(path)
    for index in kept:
        d=raw[index]
        if d.kind=='inset':
            a,b,c,e=d.bbox;x,y,z,q=raw[d.parent_index].bbox
            if not (x<=a<c<=z and y<=b<e<=q and (c-a)*(e-b)<(z-x)*(q-y)):
                raise ValueError('inset_not_inside_parent:'+str(index))
    def reading(indices):
        rows=[]
        for i in sorted(indices,key=lambda i:(raw[i].bbox[1],raw[i].bbox[0],i)):
            b=raw[i].bbox
            if rows:
                first=raw[rows[-1][0]].bbox
                same=abs(first[1]-b[1])<=.25*min(first[3]-first[1],b[3]-b[1])
            else:same=False
            if same:rows[-1].append(i)
            else:rows.append([i])
        return [i for row in rows for i in sorted(row,key=lambda i:(raw[i].bbox[0],i))]
    children={i:reading([j for j in kept if raw[j].parent_index==i]) for i in kept}
    ordered=[]
    pending=list(reversed(reading([i for i in kept if raw[i].kind=='main'])))
    while pending:
        index=pending.pop()
        ordered.append(index)
        pending.extend(reversed(children[index]))
    return ordered,audit


def crop_panels(source, output_dir, detector, *, min_confidence=.5, duplicate_iou=.85,
                refine=True, soft_mask=None, refiner=None, layout=None, analysis_artifacts=True):
    """Create an auditable crop set. Empty/failed detections never imply whole-image fallback.

    Each view contains normalized detection_bbox, pixel crop_bbox, source↔view
    homogeneous transforms and an independent image crop. Insets are cropped
    from the same normalized source, while parent valid masks exclude them. raw_image_path preserves the unmodified
    crop; image_path whites excluded child pixels before VLM/ISeg consumption.
    """
    from PIL import Image
    import numpy as np
    source=Path(source).resolve();root=Path(output_dir).resolve()
    root.mkdir(parents=True,exist_ok=False)
    result=dict(format='f2d-panel-crops.v1',status='failed',source=str(source),views=[],errors=[],diagnostics=[])
    try:
        normalization=normalize_image(source,root/'normalized.png',soft_mask)
        result['normalization']=normalization
        result['source_uid']=normalization['source_sha256'][:20]
        raw=list(detector.detect(root/'normalized.png'))
        result['detector']=dict(name=getattr(detector,'name',type(detector).__name__),
                                version=getattr(detector,'version',None),receipt=deepcopy(getattr(detector,'receipt',{})))
        result['detections']=[asdict(d) for d in raw]
        proposal_sources=None
        if layout in ('inset','subplot'):
            from .layout import multi_panel_candidates
            with Image.open(root/'normalized.png') as image:
                raw,proposal_sources,frames=multi_panel_candidates(raw,image,layout)
            result['layout_proposals']=dict(layout=layout,frames=frames,views=proposal_sources,
                reconciled=[asdict(d) for d in raw],method='yolo_with_cartesian_frame_recovery')
            min_confidence=0.
        parent_changes = []
        reconcile = getattr(detector, 'reconcile_confidence_parents', None)
        if proposal_sources is None and reconcile is not None:
            raw, parent_changes = reconcile(raw, min_confidence)
            result['parent_reconciliation'] = dict(min_confidence=min_confidence, changes=parent_changes)
        selected,audit=select_detections(raw,min_confidence,duplicate_iou)
        model_id = getattr(detector, 'model_id', 'yolo')
        reasons = {item['index']: item for item in audit}
        raw_indices = {c['detection_index']:c['raw_index'] for c in result['detector']['receipt'].get('candidates', []) if c['accepted']}
        if proposal_sources is not None:
            raw_indices={i:raw_indices.get(source['yolo_index']) for i,source in enumerate(proposal_sources)}
        candidates = []
        for i, detection in enumerate(raw):
            decision = reasons.get(i, {})
            candidates.append(dict(index=i, detector_raw_index=raw_indices.get(i),
                bbox=list(detection.bbox),confidence=detection.confidence,kind=detection.kind,
                selected=i in selected, reject_reason=decision.get('reason'),
                confidence_threshold=min_confidence,duplicate_iou_threshold=duplicate_iou,
                retained_index=decision.get('retained_index'), overlap_iou=decision.get('overlap_iou')))
        result['filtering']=dict(min_confidence=min_confidence,duplicate_iou=duplicate_iou,decisions=audit,
            candidates=candidates,selected_indices=selected,
            scope=f'validated_{model_id}_candidates_after_YOLO_internal_filters' if model_id != 'matmm' else 'validated_MatMM_candidates_after_YOLO_internal_filters')
        # Hierarchy is already declared by the detector (kind/parent_index); the
        # crop stage consumes it and never re-infers it from box containment.
        method = f'{model_id}_surviving_containment_v1' if parent_changes else 'detector_declared_nesting_v1'
        result['hierarchy']=dict(method=method,
            panels=[dict(index=i,kind=raw[i].kind,parent_index=raw[i].parent_index) for i in selected])
        if not selected:
            result['errors'].append(dict(code='no_panels_detected'))
            return result
        with Image.open(root/'normalized.png') as im:rgb=im.convert('RGB')
        w,h=rgb.size;result['source_size']=[w,h]
        detections=[raw[i] for i in selected]
        regions=(refiner or ContentAwareRefiner()).refine(rgb,detections) if refine else [dict(crop_bbox=list(pixel_box(d.bbox,(w,h))),status='unchanged',reasons=['refinement_disabled']) for d in detections]
        if len(regions)!=len(selected):raise ValueError('refiner_count_mismatch')
        identities={i:f'p{position:03d}' for position,i in enumerate(selected)}
        regions_by_index=dict(zip(selected,regions))
        # Validate every refined child box before using it in an ancestor mask.
        for index in selected:
            box=regions_by_index[index]['crop_bbox'];x0,y0,x1,y1=box
            original=pixel_box(raw[index].bbox,(w,h))
            if any(not isinstance(v,int) for v in box) or not (0<=x0<=original[0]<original[2]<=x1<=w and 0<=y0<=original[1]<original[3]<=y1<=h):
                raise ValueError('invalid_refinement_box')
        for position,index in enumerate(selected):
            detection=raw[index];region=regions[position];box=region['crop_bbox']
            x0,y0,x1,y1=box
            original=pixel_box(detection.bbox,(w,h))
            view_id=identities[index]
            image_path=root/(view_id+'.png')
            raw_image_path=root/(view_id+'.raw.png')
            raw_crop=rgb.crop(tuple(box));raw_crop.save(raw_image_path)
            valid=np.full((y1-y0,x1-x0),255,dtype=np.uint8)
            children=[]
            for child_index in selected:
                child=raw[child_index]
                if child.parent_index!=index:continue
                # Exclude the child's actual crop, including any acquired
                # context. Clip to this parent view; never enlarge its scope.
                a,b,c,d=regions_by_index[child_index]['crop_bbox']
                left,top,right,bottom=max(a,x0),max(b,y0),min(c,x1),min(d,y1)
                if left<right and top<bottom:
                    valid[top-y0:bottom-y0,left-x0:right-x0]=0
                children.append(identities[child_index])
            analysis_fields = {}
            if analysis_artifacts:
                analysis=np.array(raw_crop)
                analysis[valid==0]=255
                Image.fromarray(analysis).save(image_path)
                valid_path=root/(view_id+'.valid.png');Image.fromarray(valid).save(valid_path)
                excluded_path=root/(view_id+'.excluded.png');Image.fromarray(255-valid).save(excluded_path)
                analysis_fields = dict(
                    image_path=str(image_path), image_sha256=sha256_file(image_path),
                    decoded_rgb_sha256=hashlib.sha256(analysis.tobytes()).hexdigest(),
                    analysis_policy='white_excluded_children_preserve_legend',
                    valid_mask_path=str(valid_path), excluded_mask_path=str(excluded_path))
            result['views'].append(dict(panel_provenance=(proposal_sources[index] if proposal_sources is not None else dict(method='yolo_proposal',yolo_index=index)),
                view_id=view_id,image_son_id=view_id,status='ready' if valid.any() else 'empty_scope',
                raw_image_path=str(raw_image_path),raw_image_sha256=sha256_file(raw_image_path),
                raw_decoded_rgb_sha256=hashlib.sha256(raw_crop.tobytes()).hexdigest(),
                source_uid=result['source_uid'],source_size_hw=[h,w],
                detection_index=index,detection_bbox=list(detection.bbox),
                detection_bbox_px=list(original),crop_bbox=list(box),source_box_px=list(box),
                label=detection.label,confidence=detection.confidence,kind=detection.kind,
                parent_view_id=identities.get(detection.parent_index),children=children,
                source_to_view=[[1,0,-x0],[0,1,-y0],[0,0,1]],
                crop_to_source=[[1,0,x0],[0,1,y0],[0,0,1]],
                valid_area_px=int(np.count_nonzero(valid)),refinement=region,**analysis_fields))
        result['status']='complete'
    except Exception as exc:
        result['errors'].append(dict(code='panel_processing_failed',type=type(exc).__name__,message=str(exc)))
        result['status']='partial' if result['views'] else 'failed'
    finally:
        if analysis_artifacts:
            _save_json(root/'crop_manifest.json',result)
    return result
