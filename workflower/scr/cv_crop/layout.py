"""Reconcile raw MatMM proposals with visible Cartesian frames in multi-panel layouts."""
import cv2
import numpy as np

from .types import PanelDetection, iou, overlap_area


def cartesian_frames(image):
    """Locate a left/bottom spine pair joined at the ends of two long dark strokes."""
    rgb=np.asarray(image.convert('RGB'), dtype=np.int16)
    h,w=rgb.shape[:2]
    ink=((rgb.max(axis=2)<170)&(rgb.max(axis=2)-rgb.min(axis=2)<30)).astype(np.uint8)
    def strokes(vertical):
        length=max(14,round((h if vertical else w)*.10))
        bridged=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,1) if vertical else (1,3), np.uint8))
        kernel=np.ones((length,1) if vertical else (1,length), np.uint8)
        opened=cv2.morphologyEx(bridged,cv2.MORPH_OPEN,kernel)
        _,_,stats,_=cv2.connectedComponentsWithStats(opened, connectivity=8)
        return [(x,y,ww,hh) for x,y,ww,hh,_ in stats[1:]
                if (ww if vertical else hh)<=max(4,length//8)]
    vertical,horizontal=strokes(True),strokes(False)
    tolerance=max(6,round(min(h,w)*.015))
    frames=[]
    for x,y,ww,hh in vertical:
        for a,b,bw,bh in horizontal:
            if abs(x-a)>tolerance or abs(y+hh-b)>tolerance:
                continue
            # A perpendicular meeting at the bottom left establishes a plotting
            # rectangle. This also supports charts with hidden top/right spines.
            frame=(x/w,y/h,min(1.,(a+bw)/w),min(1.,(b+bh)/h))
            if not any(iou(frame,f)>.85 for f in frames):
                frames.append(frame)
    return frames


def _area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def _contains(outer,inner):
    return overlap_area(outer,inner)>=.97*_area(inner) and _area(inner)<.75*_area(outer)


def _bar_frame_indices(image, frames):
    """Repeated, filled rectangles on a common baseline can also have two black spines."""
    pixels=np.asarray(image.convert('RGB'),dtype=np.int16)
    h,w=pixels.shape[:2]
    fills=[]
    for i,box in enumerate(frames):
        x,y,r,b=np.rint(np.asarray(box)*[w,h,w,h]).astype(int)
        if min(b-y,r-x)<12 or min(x,y)<3 or r+3>=w or b+3>=h:
            continue
        body=pixels[y+3:b-3,x+3:r-3]
        color=np.median(body,axis=(0,1))
        if (np.abs(body-color).max(axis=2)<=5).mean()<.95:
            continue
        outside=np.concatenate((pixels[y-3,x:r],pixels[b+2,x:r],pixels[y:b,x-3],pixels[y:b,r+2]))
        if np.max(np.abs(np.median(outside,axis=0)-color))<32:
            continue
        fills.append((i,(x,y,r,b)))
    rejected=set()
    for k,(i,(x,y,r,b)) in enumerate(fills):
        for j,(x2,y2,r2,b2) in fills[k+1:]:
            vertical=(r<=x2 or r2<=x) and min(abs(b-b2),abs(y-y2))<=2 and abs((r-x)-(r2-x2))<=3
            horizontal=(b<=y2 or b2<=y) and min(abs(x-x2),abs(r-r2))<=2 and abs((b-y)-(b2-y2))<=3
            if vertical or horizontal:
                rejected.update((i,j))
    return rejected


def multi_panel_candidates(raw, image, layout):
    frames=sorted(cartesian_frames(image), key=_area, reverse=True)
    if layout=='inset':
        # An inset has one enclosing main plot. Keep enclosed frames, not
        # alternative main-plot proposals and page-margin slivers.
        frames=[f for f in frames if f==frames[0] or _contains(frames[0],f)] if frames else []
        filled_bars=_bar_frame_indices(image,frames[1:]) if len(frames)>2 else set()
        frames=frames[:1]+[frame for i,frame in enumerate(frames[1:]) if i not in filled_bars]
    else:
        frames=[f for f in frames if not any(_contains(g,f) for g in frames)]
    ranked=sorted(range(len(raw)),key=lambda j:raw[j].confidence,reverse=True)
    observations=[]; evidence=[]; used=set()
    def add(box,method,j=None):
        source=raw[j] if j is not None else None
        observations.append(PanelDetection(tuple(box),source.confidence if source else 0.,source.label if source else None))
        evidence.append(dict(method=method,yolo_index=j))
        if j is not None:used.add(j)
    for frame in frames:
        # MatMM boxes include titles and labels and so generally enclose more
        # than the spine rectangle. Reject candidates swallowing adjacent panels.
        matches=[j for j in ranked if j not in used and overlap_area(frame,raw[j].bbox)>=.8*_area(frame)
                 and .78*_area(frame)<=_area(raw[j].bbox)<=2.8*_area(frame)
                 and not any(g!=frame and not _contains(frame,g) and overlap_area(g,raw[j].bbox)>.5*_area(g) for g in frames)]
        if matches:
            j=max(matches,key=lambda j:iou(raw[j].bbox,frame)*raw[j].confidence**.25)
            add(raw[j].bbox,'yolo_frame_confirmed',j)
        else:
            # Reserve room for labels beside the visible spines.
            x,y,z,q=frame
            h,w=image.height,image.width
            left,minory=min((z-x)*.22,55/w),min((q-y)*.14,25/h)
            box=(max(0.,x-left),max(0.,y-minory),min(1.,z+min(left*.35,18/w)),min(1.,q+min((q-y)*.28,48/h)))
            add(box,'cartesian_frame_fallback')
    # When cartesian_frames misses the outer main spines and only finds an inset
    # frame, observations[0] is actually the inset. Recover the enclosing main
    # plot before filtering inset proposals so the main chart is never evicted.
    if layout=='inset' and observations:
        enclosing=next((j for j in ranked if j not in used
                        and _area(raw[j].bbox)>=max(.45,1.35*_area(observations[0].bbox))
                        and all(overlap_area(raw[j].bbox,o.bbox)>=.85*_area(o.bbox) for o in observations)),None)
        if enclosing is not None:
            source=raw[enclosing]
            observations.insert(0,PanelDetection(tuple(source.bbox),source.confidence,source.label))
            evidence.insert(0,dict(method='yolo_enclosing_main',yolo_index=enclosing))
            used.add(enclosing)
        elif _area(observations[0].bbox)<.45:
            observations.insert(0,PanelDetection((0.,0.,1.,1.),0.,None))
            evidence.insert(0,dict(method='unsplit_enclosing_main_recovery',yolo_index=None))
    # Supplement frames in charts where one or both reference spines are
    # missing. Confidence ranks overlapping alternatives; it never has to
    # clear the standalone crop command's display threshold.
    for j in ranked:
        box=raw[j].bbox
        if j in used or min(box[2]-box[0],box[3]-box[1])<.07:continue
        if any(iou(box,o.bbox)>.4 for o in observations):continue
        if layout=='subplot' and any(overlap_area(box,o.bbox)>.30*min(_area(box),_area(o.bbox)) for o in observations):continue
        if layout=='inset' and observations:
            strict_in=_contains(observations[0].bbox,box)
            relaxed_in=(raw[j].confidence>=.05 and _area(box)<.65*_area(observations[0].bbox)
                        and overlap_area(observations[0].bbox,box)>=.80*_area(box))
            if not (strict_in or relaxed_in) or any(overlap_area(box,o.bbox)>.4*min(_area(box),_area(o.bbox)) for o in observations[1:]):continue
        add(box,'yolo_proposal',j)
    if not observations:
        add((0.,0.,1.,1.),'unsplit_source_recovery')
    if layout=='inset' and len(observations)>1:
        # Expanded inset context can touch the outer crop. The parent is the
        # union of its main region and all selected inset crops.
        from dataclasses import replace
        boxes=[o.bbox for o in observations]
        observations[0]=replace(observations[0],bbox=(min(b[0] for b in boxes),min(b[1] for b in boxes),
            max(b[2] for b in boxes),max(b[3] for b in boxes)))
        for i in range(1,len(observations)):
            observations[i]=replace(observations[i],kind='inset',parent_index=0)
    return observations,evidence,frames
