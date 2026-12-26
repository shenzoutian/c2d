"""MatMM panel crops and explicit transparency handling.

Importing this package does not import torch, cv2 or ultralytics.
"""
from .types import PanelDetection
from .detectors import MatMMYOLODetector, PanelDetectorError
from .normalization import normalize_image
from .panels import crop_panels, select_detections
from .refiners import ContentAwareRefiner

__all__ = ['PanelDetection','MatMMYOLODetector','PanelDetectorError','normalize_image',
           'crop_panels','select_detections','ContentAwareRefiner']
