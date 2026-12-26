"""Locate collinear short marks in the original, scoped tick raster."""
import cv2
import numpy as np


def short_tick_sides(mask, plot_xyxy):
    """The predicted plot selects an edge neighbourhood, never a measured position."""
    h, w = mask.shape
    box = np.asarray(plot_xyxy, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('invalid_short_tick_plot_box')
    left, top, right, bottom = box
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError('invalid_short_tick_plot_box')
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype('uint8'), 8)
    sides = {}
    # Use original stroke widths, never the Host's visual extension.
    max_length = max(6, round(min(w, h) * .04))
    for side, vertical, edge, opposite in (
            ('left', True, left, right-1), ('right', True, right-1, left),
            ('top', False, top, bottom-1), ('bottom', False, bottom-1, top)):
        start, end = (top, bottom) if vertical else (left, right)
        band = min(max_length, abs(opposite-edge)/3)
        strokes = []
        for i in range(1, count):
            x, y, width, height, pixels = map(int, stats[i])
            normal, along, length, thickness = (x,y,width,height) if vertical else (y,x,height,width)
            if not (1 <= thickness < length <= max_length and length >= 2*thickness-1):
                continue
            if not (start-1 <= along + (thickness-1)/2 <= end):
                continue
            last = normal + length - 1
            if normal > edge + band or last < edge - band:
                continue
            strokes.append((normal, last, along, thickness, i, [x,y,x+width,y+height], pixels))
        if len(strokes) < 2:
            continue
        low, high = max(s[0] for s in strokes), min(s[1] for s in strokes)
        if low > high:
            continue  # Competing parallel rows cannot identify one axis.
        strokes.sort(key=lambda s: s[2])
        if any(a[2]+a[3] >= b[2] for a,b in zip(strokes, strokes[1:])):
            continue
        # Select an actually occupied cross-section common to every component.
        plane = labels if vertical else labels.T
        for reference in sorted(range(low,high+1), key=lambda v: abs(v-edge)):
            marks = []
            for _, _, along, thick, i, bbox, pixels in strokes:
                observed = np.flatnonzero(plane[along:along+thick,reference] == i)
                if not observed.size:
                    break
                marks.append(dict(position=float(along+observed.mean()), bbox=bbox, pixels=pixels))
            if len(marks) == len(strokes):
                sides[side] = dict(reference_normal=reference, normal_interval=[low,high],
                                   positions=[m['position'] for m in marks], components=marks,
                                   plot_edge=float(edge), opposite_edge=float(opposite))
                break
    return sides
