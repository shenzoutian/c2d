"""Versioned application config. Paths are relative to F2D, independent of cwd.

Every run value is required. configs/default.json is the single source, so a
missing, empty or placeholder value fails at load time instead of degrading
into an unverified default (an unconfigured checkpoint could never pass the
assembly-time hash gate anyway).
"""
from pathlib import Path
from typing import Literal
import json
from pydantic import BaseModel, ConfigDict, Field, StrictBool

PROJECT = Path(__file__).resolve().parents[2]
SHA256 = r'^[0-9a-f]{64}$'


class CropConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    weights: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256)
    confidence: float = Field(gt=0,le=1)
    duplicate_iou: float = Field(gt=0,le=1)
    content_aware: bool
    device: str = Field(min_length=1)


class VLMConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)
    timeout: float = Field(gt=0)
    max_concurrency: int = Field(default=1, ge=1, le=8)
    repetition_penalty: float | None = Field(default=1.05, ge=1.0, le=1.5)
    retry_on_loop_or_timeout: StrictBool = True


class SegmentationConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    checkpoint: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256)
    device: str = Field(min_length=1)
    child_threshold: float = Field(gt=0,lt=1)
    support_threshold: float = Field(gt=0,lt=1)


class MeasureConfig(BaseModel):
    """Measurement policy. A reversed transcription and a genuinely inverted
    axis look identical, so an axis whose values grow against the usual reading
    convention is held unless the run opts in; the value is never defaulted."""
    model_config = ConfigDict(extra='forbid')
    allow_declared_inverted_axes: StrictBool
    fast_tick_audit: StrictBool = False
    enable_bar_tip_fallback: StrictBool = False
    upscale_small_vlm_read: StrictBool = False


class DatasetConfig(BaseModel):
    """The host catalogue this run declares: which path holds which role.

    A dataset is the benchmark because the run says so, never because a module
    compares it against a path compiled into code.
    """
    model_config = ConfigDict(extra='forbid')
    benchmark: str = Field(min_length=1)
    showcase: str | None = Field(min_length=1)
    development: str | None = Field(default=None,min_length=1,exclude_if=lambda path:path is None)
    partial_reference: str | None = Field(default=None,min_length=1,exclude_if=lambda path:path is None)

    def roles(self):
        roles = dict(benchmark=str(resolve(self.benchmark)))
        if self.showcase:
            roles['showcase'] = str(resolve(self.showcase))
        if self.partial_reference:
            roles['partial_reference'] = str(resolve(self.partial_reference))
        return roles


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    format: Literal['f2d-runtime.v2'] = 'f2d-runtime.v2'
    crop: CropConfig
    vlm: VLMConfig
    iseg: SegmentationConfig
    measure: MeasureConfig
    datasets: DatasetConfig


def resolve(path):
    return (PROJECT/Path(path)).resolve()


def load_config(path=None):
    path = Path(path) if path else PROJECT/'configs/default.json'
    config = RuntimeConfig.model_validate(json.loads(path.read_text()))
    if config.format != 'f2d-runtime.v2':
        raise ValueError('Unsupported runtime configuration')
    return config
