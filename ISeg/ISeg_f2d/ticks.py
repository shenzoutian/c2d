"""Directional extension of independent tick predictions on the view canvas."""
import cv2
import numpy as np

TICK_EXTENSION_PX = 4


def extend_tick_part(ticks):
    extended = ticks.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats((ticks > 0).astype(np.uint8))
    radius = TICK_EXTENSION_PX
    if not radius:
        return extended
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 2:
            continue
        rows, cols = np.nonzero(labels[y:y+h, x:x+w] == i)
        values, vectors = np.linalg.eigh(np.cov(cols, rows))
        if np.isclose(values[0], values[1]):
            continue
        dx, dy = np.rint(radius * vectors[:, 1]).astype(int)
        size = 2 * radius + 1
        kernel = np.zeros((size, size), np.uint8)
        cv2.line(kernel, (radius-dx, radius-dy), (radius+dx, radius+dy), 1)
        left, top = max(0, x-radius), max(0, y-radius)
        region = np.s_[top:y+h+radius, left:x+w+radius]
        stroke = (labels[region] == i).astype(np.uint8) * 255
        np.maximum(extended[region], cv2.dilate(stroke, kernel), out=extended[region])
    return extended
