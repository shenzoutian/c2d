"""Exact nonzero Mask support in its native-canvas bounding rectangle.

Only the cropped boolean pixels are retained. No source RGB, resizing, support
threshold, or geometry cleanup enters this publication evidence representation.
"""
from dataclasses import dataclass
from typing import Iterable
import numpy as np


@dataclass(frozen=True)
class SupportMask:
    shape: tuple[int,int]
    bbox: tuple[int,int,int,int]
    pixels: np.ndarray
    area: int


def compact_support(mask):
    """Own a minimal crop, never a view that retains the full raster buffer."""
    if isinstance(mask,SupportMask):return mask
    array=np.asarray(mask)
    if array.ndim!=2:raise ValueError('support_requires_2d_mask')
    support=array>0
    rows=np.flatnonzero(np.any(support,axis=1))
    if not rows.size:
        pixels=np.zeros((0,0),dtype=bool);bbox=(0,0,0,0)
    else:
        columns=np.flatnonzero(np.any(support,axis=0))
        x0,x1=int(columns[0]),int(columns[-1])+1
        y0,y1=int(rows[0]),int(rows[-1])+1
        pixels=support[y0:y1,x0:x1].copy();bbox=(x0,y0,x1,y1)
    pixels.flags.writeable=False
    return SupportMask(tuple(array.shape),bbox,pixels,int(np.count_nonzero(pixels)))


def union_support(masks: Iterable,shape):
    """Combine child support in ROI space without a native-canvas accumulator."""
    shape=tuple(shape);result=None
    for mask in masks:
        current=compact_support(mask)
        if current.shape!=shape:raise ValueError('support_canvas_mismatch')
        if not current.area:continue
        if result is None:
            result=current;continue
        ax0,ay0,ax1,ay1=result.bbox;bx0,by0,bx1,by1=current.bbox
        x0,y0,x1,y1=min(ax0,bx0),min(ay0,by0),max(ax1,bx1),max(ay1,by1)
        pixels=np.zeros((y1-y0,x1-x0),dtype=bool)
        pixels[ay0-y0:ay1-y0,ax0-x0:ax1-x0]|=result.pixels
        pixels[by0-y0:by1-y0,bx0-x0:bx1-x0]|=current.pixels
        pixels.flags.writeable=False
        result=SupportMask(shape,(x0,y0,x1,y1),pixels,int(np.count_nonzero(pixels)))
    if result is not None:return result
    pixels=np.zeros((0,0),dtype=bool);pixels.flags.writeable=False
    return SupportMask(shape,(0,0,0,0),pixels,0)


def support_coordinates(mask):
    """Return native-canvas (y,x) coordinates, preserving exact frame counts."""
    support=compact_support(mask);y,x=np.nonzero(support.pixels)
    return y+support.bbox[1],x+support.bbox[0]


def support_overlap(left,right):
    """Return exact intersection, union, IoU and intersection bounding extent."""
    left,right=compact_support(left),compact_support(right)
    if left.shape!=right.shape:raise ValueError('support_canvas_mismatch')
    ax0,ay0,ax1,ay1=left.bbox;bx0,by0,bx1,by1=right.bbox
    x0,y0,x1,y1=max(ax0,bx0),max(ay0,by0),min(ax1,bx1),min(ay1,by1)
    intersection=0;intersection_bbox=None
    if left.area and right.area and x0<x1 and y0<y1:
        overlap=(left.pixels[y0-ay0:y1-ay0,x0-ax0:x1-ax0]
            &right.pixels[y0-by0:y1-by0,x0-bx0:x1-bx0])
        intersection=int(np.count_nonzero(overlap))
        if intersection:
            ys=np.flatnonzero(np.any(overlap,axis=1));xs=np.flatnonzero(np.any(overlap,axis=0))
            intersection_bbox=(x0+int(xs[0]),y0+int(ys[0]),x0+int(xs[-1])+1,y0+int(ys[-1])+1)
    union=left.area+right.area-intersection
    return dict(intersection=intersection,union=union,iou=float(intersection/union) if union else 0.,
        intersection_bbox=intersection_bbox)
