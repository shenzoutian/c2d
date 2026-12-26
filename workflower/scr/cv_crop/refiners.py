"""Content-aware expansion inside neighbour-safe cells; detector boxes stay frozen.

Independent F2D implementation of the design described by MatLens. Connected
component analysis uses scipy's native labelling instead of Python pixel DFS.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from .types import pixel_box, overlap_area


@dataclass(frozen=True)
class ContentAwareRefiner:
    max_expansion_fraction: float = .10
    contrast: float = 32
    min_content_pixels: int = 8
    padding: int = 2
    max_ink_fraction: float = .35

    def __post_init__(self):
        if not math.isfinite(self.max_expansion_fraction) or not 0 <= self.max_expansion_fraction <= 1:
            raise ValueError('invalid_expansion_fraction')
        if not 0 < self.contrast <= 255 or self.min_content_pixels < 1 or self.padding < 0:
            raise ValueError('invalid_content_refiner_parameters')
        if not 0 < self.max_ink_fraction < 1:
            raise ValueError('invalid_max_ink_fraction')

    def refine(self, image, detections):
        import numpy as np
        from PIL import Image
        if isinstance(image, (str, bytes)) or hasattr(image, '__fspath__'):
            with Image.open(image) as opened:
                rgb = np.array(opened.convert('RGB'))
        else:
            rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('refinement_requires_rgb')
        h, w = rgb.shape[:2]
        boxes = [pixel_box(d.bbox, (w,h)) for d in detections]
        results = []
        for index, detection in enumerate(detections):
            original = boxes[index]
            if detection.kind == 'inset':
                results.append(dict(crop_bbox=list(original), status='unchanged', reasons=['inset_boundary_preserved']))
                continue
            neighbours = [b for j,b in enumerate(boxes) if j != index and detections[j].kind == 'main']
            if any(overlap_area(original, b) for b in neighbours):
                results.append(dict(crop_bbox=list(original), status='ambiguous', reasons=['detector_boxes_overlap']))
                continue
            x0,y0,x1,y1 = original
            dx,dy = math.ceil(w*self.max_expansion_fraction), math.ceil(h*self.max_expansion_fraction)
            safe = [max(0,x0-dx), max(0,y0-dy), min(w,x1+dx), min(h,y1+dy)]
            for a,b,c,d in neighbours:
                # Any projected overlap constrains the shared boundary. This
                # includes misaligned panels, not just row/column neighbours.
                if min(y1,d)>max(y0,b):
                    if c<=x0:safe[0]=max(safe[0],math.ceil((c+x0)/2))
                    if a>=x1:safe[2]=min(safe[2],math.floor((a+x1)/2))
                if min(x1,c)>max(x0,a):
                    if d<=y0:safe[1]=max(safe[1],math.ceil((d+y0)/2))
                    if b>=y1:safe[3]=min(safe[3],math.floor((b+y1)/2))
            strips = [rgb[y0:y1,safe[0]:x0],rgb[safe[1]:y0,x0:x1],
                      rgb[y0:y1,x1:safe[2]],rgb[y1:safe[3],x0:x1]]
            crop = list(original); reasons=[]
            for side, strip in enumerate(strips):
                if strip.size == 0:continue
                extent, reason = self._extent(strip, side, safe[side] not in (0,w if side in (0,2) else h))
                if reason:
                    reasons.append(('left','top','right','bottom')[side]+'_'+reason)
                if extent is None:continue
                lo,hi=extent
                if side==0:crop[0]=max(safe[0],safe[0]+lo-self.padding)
                elif side==1:crop[1]=max(safe[1],safe[1]+lo-self.padding)
                elif side==2:crop[2]=min(safe[2],x1+hi+self.padding)
                else:crop[3]=min(safe[3],y1+hi+self.padding)
            # Corner expansion can encounter diagonal neighbours. Retain safe
            # sides and roll back just the sides that caused the intersection.
            for other in neighbours:
                if not overlap_area(crop,other):continue
                sides=[]
                if other[2]<=x0:sides.append(0)
                if other[3]<=y0:sides.append(1)
                if other[0]>=x1:sides.append(2)
                if other[1]>=y1:sides.append(3)
                for side in sides:
                    crop[side]=original[side]
                    reasons.append(('left','top','right','bottom')[side]+'_neighbour_blocked')
            assert all(overlap_area(crop,b)==0 for b in neighbours)
            ambiguous=any('ambiguous' in r or 'blocked' in r for r in reasons)
            results.append(dict(crop_bbox=crop, safe_bbox=safe,
                                status='ambiguous' if ambiguous else 'expanded' if tuple(crop)!=original else 'unchanged',
                                reasons=list(dict.fromkeys(reasons))))
        return results

    def _extent(self, strip, side, internal_edge):
        import numpy as np
        from scipy.ndimage import binary_closing, label, find_objects
        signed=strip.astype(np.int16)
        background=np.median(signed.reshape(-1,3),axis=0)
        ink=np.max(np.abs(signed-background),axis=2)>=self.contrast
        vertical=side in (0,2)
        counts=ink.sum(axis=0 if vertical else 1)
        positions=np.flatnonzero(counts>=2)
        if not len(positions):return None,None
        outer=int(positions[0]) if side in (0,1) else int(positions[-1])
        edge=0 if side in (0,1) else len(counts)-1
        if internal_edge and abs(outer-edge)<=1:return None,'margin_ambiguous'
        if ink.mean()>self.max_ink_fraction:return None,'dense_margin_ambiguous'
        # Close tiny inter-glyph gaps for text. Raw ink count, rather than the
        # dilated area, determines whether a group contains enough evidence.
        joined=binary_closing(ink,structure=np.ones((3,3),dtype=bool))|ink
        groups,count=label(joined,structure=np.ones((3,3),dtype=bool))
        accepted=[]
        for component,sl in enumerate(find_objects(groups),start=1):
            if sl is None:continue
            ys,xs=sl;area=int((ink[sl] & (groups[sl]==component)).sum())
            if area<self.min_content_pixels:continue
            hh,ww=ys.stop-ys.start,xs.stop-xs.start
            if (ww<=2 and hh>=strip.shape[0]*.5) or (hh<=2 and ww>=strip.shape[1]*.5):continue
            along=xs if vertical else ys
            distance=(len(counts)-along.stop) if side in (0,1) else along.start
            if distance>max(4,len(counts)*.65):continue
            accepted.append((along.start,along.stop))
        if not accepted:return None,None
        return (min(a for a,b in accepted),max(b for a,b in accepted)),'content'
