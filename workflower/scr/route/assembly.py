"""Single model-assembly authority for every F2D command line."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import os
import time

from .io import save_json, sha256


@contextmanager
def _initialization_stage(timings, output, stage):
    started=time.monotonic()
    receipt=dict(stage=stage,status='running',started_at=datetime.now(timezone.utc).isoformat())
    timings.append(receipt)
    try:
        yield
        receipt['status']='complete'
    except Exception as exc:
        receipt.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        receipt.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        save_json(Path(output)/'initialization_timings.json',dict(
            format='f2d-initialization-timings.v1',scope='local_pipeline_construction_excludes_external_VLM_server_startup',
            stages=timings))


def build_yolo_detector(crop, output, detector_type, *, timings=None):
    from .config import resolve
    timings = [] if timings is None else timings
    with _initialization_stage(timings,output,'crop_detector'):
        # The pin is checked here before the heavy ultralytics/torch import and
        # again by the detector at load, from the same configured value.
        if sha256(resolve(crop.weights))!=crop.sha256:
            raise ValueError(f'{detector_type.name} checkpoint hash mismatch')
        # Keep optional library settings inside this run, with telemetry disabled.
        os.environ['YOLO_CONFIG_DIR']=str(Path(output)/'detector-settings')
        os.environ['YOLO_AUTOINSTALL']='false'
        return detector_type(resolve(crop.weights),device=crop.device,
                                 weights_sha256=crop.sha256)


def build_detector(config, output, *, timings=None):
    """Detection-only construction; the crop command needs no VLM or ISeg."""
    timings=[] if timings is None else timings
    with _initialization_stage(timings,output,'module_imports'):
        from scr.cv_crop import MatMMYOLODetector
    return build_yolo_detector(config.crop,output,MatMMYOLODetector,timings=timings)


def build_vlm(config, output, *, timings=None):
    """Shared assembly for pipeline and isolated VLM capability evaluation."""
    from scr.vlm.runtime import VLMRuntime
    from scr.vlm.client import VLMHTTPClient
    timings=[] if timings is None else timings
    with _initialization_stage(timings,output,'vlm_client_and_release'):
        client=VLMHTTPClient(base_url=config.vlm.base_url,
            api_key=os.getenv(config.vlm.api_key_env,'EMPTY'),timeout=config.vlm.timeout,
            repetition_penalty=config.vlm.repetition_penalty,
            retry_on_loop_or_timeout=config.vlm.retry_on_loop_or_timeout)
        return VLMRuntime(client,model=config.vlm.model)


def build_pipeline(config, output):
    """The only VLM/ISeg assembly path; shared by extract and batch."""
    timings=[]
    with _initialization_stage(timings,output,'module_imports'):
        from .config import resolve
        from scr.cv_crop import MatMMYOLODetector
        from ISeg.ISeg_f2d import ISegPredictor
        from .pipeline import Pipeline
    vlm=build_vlm(config,output,timings=timings)
    with _initialization_stage(timings,output,'iseg_predictor'):
        predictor=ISegPredictor(resolve(config.iseg.checkpoint),expected_sha256=config.iseg.sha256,
            device=config.iseg.device,child_threshold=config.iseg.child_threshold,
            support_threshold=config.iseg.support_threshold)
    with _initialization_stage(timings,output,'pipeline_assembly'):
        pipeline=Pipeline(vlm=vlm,predictor=predictor,
            detector_factory=lambda:build_yolo_detector(config.crop,output,MatMMYOLODetector,timings=timings),
            crop_options=dict(min_confidence=config.crop.confidence,
                duplicate_iou=config.crop.duplicate_iou, refine=config.crop.content_aware),
            measure_options=dict(
                allow_declared_inverted_axes=config.measure.allow_declared_inverted_axes,
                fast_tick_audit=config.measure.fast_tick_audit,
                enable_bar_tip_fallback=config.measure.enable_bar_tip_fallback,
                upscale_small_vlm_read=config.measure.upscale_small_vlm_read,
                max_vlm_workers=config.vlm.max_concurrency,
            ))
    pipeline.initialization_timings=timings
    return pipeline
