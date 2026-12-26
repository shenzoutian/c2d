"""Mask coverage decoding from current ISeg, without neural or GT inputs."""
import numpy as np

def centroid(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    w = mask[y,x].astype(float)
    return [float(np.dot(x,w)/w.sum()), float(np.dot(y,w)/w.sum())]

def support_bbox(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    return [float(x.min()), float(y.min()), float(x.max()+1), float(y.max()+1)]
