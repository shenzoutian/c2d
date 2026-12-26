"""Lazy MatMM YOLO inference; explicit local weights and CPU by default.

MatMM emits twenty layout letters plus 'single' and 'common'. Those classes name
figure layouts; none of them carries a parent, so hierarchy is never read from a
class. The detector is the single authority that turns its own geometry into
kind/parent_index, before any crop exists, so a nested detection can never be
silently consumed as an independent panel.
"""
from __future__ import annotations
import math
from dataclasses import replace
from pathlib import Path
from collections.abc import Mapping, Sequence
from .types import PanelDetection
from .normalization import sha256_file


# The complete class table of the pinned MatMM checkpoint. A class outside it is
# rejected rather than mapped onto a guessed layout.
MATMM_CLASSES = frozenset((*'ABCDEFGHIJKLMNOPQRST', 'single', 'common'))


class PanelDetectorError(RuntimeError):
    pass


def _contains(outer, inner):
    """Strict normalized-box containment; touching edges are not nesting."""
    a, b, c, e = outer.bbox
    x, y, z, q = inner.bbox
    return a < x and b < y and z < c and q < e


def _area(detection):
    return (detection.bbox[2]-detection.bbox[0])*(detection.bbox[3]-detection.bbox[1])


def _smallest_container(detections, index, eligible, areas):
    containers = [j for j in eligible if j != index and _contains(detections[j], detections[index])]
    if not containers:
        return None
    smallest = min(areas[j] for j in containers)
    parents = [j for j in containers if areas[j] == smallest]
    if len(parents) != 1:
        raise PanelDetectorError('ambiguous_inset_parent:'+str(index))
    return parents[0]


def resolve_hierarchy(detections):
    """Declare insets from detector geometry instead of deferring the question.

    A detection strictly inside another one is an inset of its smallest valid
    container; anything else stays an independent main panel. Equal-area
    containers are ambiguous and fail loudly, and input order is preserved so
    parent_index keeps addressing this exact list.
    """
    areas = [_area(detection) for detection in detections]
    resolved = []
    for index, detection in enumerate(detections):
        parent = _smallest_container(detections, index, range(len(detections)), areas)
        if parent is None:
            resolved.append(detection)
            continue
        if areas[parent] <= areas[index]:
            raise PanelDetectorError('inset_parent_not_larger:'+str(index))
        resolved.append(replace(detection, kind='inset', parent_index=parent))
    return resolved


class YOLOPanelDetector:
    """Shared inference and nesting for YOLO models with model-specific panel classes."""

    @staticmethod
    def reconcile_confidence_parents(detections, min_confidence):
        """Reconsider only geometry-derived edges whose parent fails the score gate."""
        eligible = [i for i, d in enumerate(detections) if d.confidence >= min_confidence]
        areas = [_area(d) for d in detections]
        resolved = list(detections)
        changes = []
        for i in eligible:
            original = detections[i]
            old = original.parent_index
            if old is None or detections[old].confidence >= min_confidence:
                continue
            parent = _smallest_container(detections, i, eligible, areas)
            kind = 'main' if parent is None else 'inset'
            resolved[i] = replace(original, parent_index=parent, kind=kind)
            changes.append(dict(index=i, old_parent=old, old_parent_confidence=detections[old].confidence,
                                new_parent=parent, kind=kind, reason='parent_below_confidence'))
        return resolved, changes

    def __init__(self, weights, *, device='cpu', inference_confidence=.01,
                 weights_sha256=None, model_factory=None):
        if not math.isfinite(inference_confidence) or not 0 < inference_confidence <= 1:
            raise ValueError('invalid_detector_confidence')
        self.weights = Path(weights).expanduser().resolve()
        self.device = device
        self.inference_confidence = inference_confidence
        self.expected_sha256 = weights_sha256
        self.model_factory = model_factory
        self._model = None
        self.receipt = {}

    def _load(self):
        if self._model is None:
            if not self.weights.is_file():
                raise PanelDetectorError(f'{self.model_id}_weights_missing:' + str(self.weights))
            actual = sha256_file(self.weights)
            if self.expected_sha256 is not None and actual != self.expected_sha256:
                raise PanelDetectorError(f'{self.model_id}_weights_sha256_mismatch')
            factory = self.model_factory
            if factory is None:
                try:
                    from ultralytics import YOLO
                except ImportError as exc:
                    raise PanelDetectorError(f'{self.model_id}_requires_ultralytics_in_f2d_env') from exc
                factory = YOLO
            self._model = factory(str(self.weights))
            self.receipt = dict(backend=self.name, adapter_version=self.version,
                                weights=str(self.weights), weights_sha256=actual, device=str(self.device))
        return self._model

    def detect(self, image_path):
        model = self._load()
        try:
            predictions = list(model.predict(source=str(image_path), device=self.device,
                                             conf=self.inference_confidence, verbose=False))
        except Exception as exc:
            raise PanelDetectorError(f'{self.model_id}_inference_failed:' + str(exc)) from exc
        if len(predictions) != 1:
            raise PanelDetectorError(f'{self.model_id}_requires_exactly_one_image_result')
        item = predictions[0]
        h, w = item.orig_shape
        if not h > 0 or not w > 0:
            raise PanelDetectorError(f'{self.model_id}_invalid_image_shape')
        names = getattr(item, 'names', None)
        if names is None:
            names = getattr(model, 'names', None)
        xyxy, scores, classes = item.boxes.xyxy.tolist(), item.boxes.conf.tolist(), item.boxes.cls.tolist()
        if len(xyxy) != len(scores) or len(scores) != len(classes):
            raise PanelDetectorError(f'{self.model_id}_prediction_tensor_lengths_differ')
        detections, rejected, candidates = [], [], []
        def finite_or_text(value):
            try:
                number = float(value)
                return number if math.isfinite(number) else str(number)
            except (TypeError, ValueError):
                return str(value)
        for index, (box, score, class_id) in enumerate(zip(xyxy, scores, classes)):
            candidate = dict(raw_index=index, bbox_px=[finite_or_text(v) for v in box],
                score=finite_or_text(score), class_id=finite_or_text(class_id),
                accepted=False, detection_index=None, reject_reason=None)
            try:
                cid = float(class_id)
                if not math.isfinite(cid) or not cid.is_integer() or cid < 0:
                    raise ValueError('invalid_class_id')
                cid = int(cid)
                name = names.get(cid, names.get(str(cid))) if isinstance(names, Mapping) else names[cid] if isinstance(names, Sequence) and not isinstance(names, str) else None
                candidate['class_name'] = str(name) if name is not None else None
                label = self.panel_label(name)
                if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
                    raise ValueError('nonfinite_bbox')
                normalized = tuple(max(0., min(1., float(v)/extent)) for v, extent in zip(box, (w,h,w,h)))
                detections.append(PanelDetection(normalized, float(score), label))
                candidate.update(accepted=True, detection_index=len(detections)-1, normalized_bbox=list(normalized),
                                 clipping_applied=any(not 0 <= float(v) <= extent for v,extent in zip(box, (w,h,w,h))))
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                rejected.append(dict(index=index, reason=str(exc)))
                candidate['reject_reason'] = str(exc)
            candidates.append(candidate)
        speed = getattr(item, 'speed', None)
        timing = {str(k):float(v) for k,v in speed.items() if isinstance(v,(int,float)) and math.isfinite(v)} if isinstance(speed, Mapping) else None
        resolved = resolve_hierarchy(detections)
        self.receipt.update(raw_count=len(xyxy), accepted_count=len(resolved), nested_insets=sum(d.kind=='inset' for d in resolved),
            hierarchy_method='detector_declared_nesting_v1', rejected=rejected,
            inference_confidence=self.inference_confidence, candidate_scope='YOLO_predict_results_after_internal_confidence_and_NMS',
            pre_yolo_filter_candidates_available=False, source_shape_hw=[int(h),int(w)],
            candidates=candidates, detector_reported_speed_ms=timing)
        return resolved


class MatMMYOLODetector(YOLOPanelDetector):
    name = 'matmm-yolo'
    model_id = 'matmm'
    version = 'f2d-matmm-adapter.v1'

    @staticmethod
    def panel_label(name):
        if name not in MATMM_CLASSES:
            raise ValueError('unknown_matmm_class')
        return None if name in {'single','common'} else name
