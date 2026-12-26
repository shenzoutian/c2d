"""Publication evidence for nested physical frames, derived only from axis Masks.

A frame requires two parallel spines with matching spans and a perpendicular
spine closing one end. Multiple semantic axes on one rectangle are one frame.
This does not crop Masks, localize VLM text, or assign an inset coordinate system.
"""
from itertools import combinations
from scr.cv_measure.geometry.support import support_coordinates


CLOSURE_TOLERANCE_PX = 2.0


def physical_frames(inventory):
    """Frames whose closure holds within one fixed pixel tolerance."""
    tolerance=CLOSURE_TOLERANCE_PX
    frames=[]
    for dimension in ('x','y'):
        parallel=[axis for axis in inventory if axis['dimension']==dimension]
        perpendicular=[axis for axis in inventory if axis['dimension']!=dimension]
        for a,b in combinations(parallel,2):
            if any(abs(a['span'][i]-b['span'][i])>tolerance for i in (0,1)):continue
            low,high=sorted((a['normal'],b['normal']))
            start,end=[(a['span'][i]+b['span'][i])/2 for i in (0,1)]
            if min(high-low,end-start)<=2*tolerance:continue
            closing=[axis for axis in perpendicular
                     if min(abs(axis['normal']-start),abs(axis['normal']-end))<=tolerance
                     and abs(axis['span'][0]-low)<=tolerance and abs(axis['span'][1]-high)<=tolerance]
            if not closing:continue
            bbox=[start,low,end,high] if dimension=='x' else [low,start,high,end]
            ids={axis['physical_axis_id'] for axis in [a,b,*closing]}
            existing=next((frame for frame in frames if all(abs(x-y)<=tolerance for x,y in zip(frame['bbox'],bbox))),None)
            if existing is None:
                frames.append(dict(bbox=bbox,physical_axis_ids=sorted(ids),method='three_sides_closed_axis_mask.v1',
                                   closure_tolerance_px=tolerance))
            else:existing['physical_axis_ids']=sorted(set(existing['physical_axis_ids'])|ids)
    frames.sort(key=lambda frame:tuple(frame['bbox']))
    for number,frame in enumerate(frames):frame['frame_id']=f'frame-{number}'
    return frames


def _nested(outer,inner,tolerance):
    a,b=outer['bbox'],inner['bbox']
    return b[0]>a[0]+tolerance and b[1]>a[1]+tolerance and b[2]<a[2]-tolerance and b[3]<a[3]-tolerance


def _inside(x,y,bbox,margin):
    left,top,right,bottom=bbox
    return (x>left+margin)&(x<right-margin)&(y>top+margin)&(y<bottom-margin)


def component_frame_conflicts(component,mask,semantic,slots,frames):
    """Hold ambiguous geometry in an independent nested frame without editing it."""
    system=next((value for value in semantic['coordinate']['systems']
                 if value['coordinate_id']==component.get('coordinate_id')),None)
    if system is None or mask is None:return []
    assigned_slots=[slots.get(system[key],{}) for key in ('x_axis_id','y_axis_id')]
    if any(slot.get('status')!='bound' for slot in assigned_slots):return []
    axis_ids={slot.get('physical_axis_id') for slot in assigned_slots}
    assigned=[frame for frame in frames if axis_ids<=set(frame['physical_axis_ids'])]
    if len(assigned)!=1:return []
    assigned=assigned[0];y,x=support_coordinates(mask)
    if not len(x):return []
    conflicts=[]
    for other in frames:
        if other['frame_id']==assigned['frame_id']:continue
        tolerance=max(assigned['closure_tolerance_px'],other['closure_tolerance_px'])
        if _nested(assigned,other,tolerance):outer,inner=assigned,other
        elif _nested(other,assigned,tolerance):outer,inner=other,assigned
        else:continue
        inside=_inside(x,y,inner['bbox'],tolerance)
        # Exclude the spine tolerance band from both decisions. Fractional
        # nonzero geometry is support, never a probability to re-threshold.
        outside=~_inside(x,y,inner['bbox'],-tolerance)
        outside &= _inside(x,y,outer['bbox'],tolerance)
        inner_count,outer_count=int(inside.sum()),int(outside.sum())
        if assigned is outer and inner_count:
            reason='component_geometry_crosses_independent_frames' if outer_count else 'component_geometry_inside_unassigned_frame'
        elif assigned is inner and outer_count:
            reason='component_geometry_crosses_independent_frames' if inner_count else 'component_geometry_outside_assigned_frame'
        else:continue
        conflicts.append(dict(code=reason,assigned_frame_id=assigned['frame_id'],
            assigned_physical_axis_ids=sorted(axis_ids),outer_frame=outer,inner_frame=inner,
            geometry_support_pixels=len(x),inner_interior_support_pixels=inner_count,
            outer_exclusive_support_pixels=outer_count,
            boundary_or_outside_outer_support_pixels=len(x)-inner_count-outer_count,
            support_policy='nonzero_geometry; spine_tolerance_band_excluded',
            closure_tolerance_px=tolerance))
    return conflicts
