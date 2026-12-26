"""Load a pinned ISeg Route-C checkpoint and predict masks on the input view's pixel grid."""
from pathlib import Path
import os
import re
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
from PIL import Image

from .contract import MIN_INPUT_SIDE
from .route_c_export import ROUTE_C_WEIGHT_FORMAT, restore_route_c_state
from .storage import save, sha


def prepare_image(path):
    """Return native RGB as float32 CHW in [0, 1]. Route-C handles backbone padding internally."""
    import torch

    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            raise ValueError("Normalize EXIF orientation in cv_crop first")
        if min(image.size) < MIN_INPUT_SIDE:
            raise ValueError(f"ISeg requires at least {MIN_INPUT_SIDE} pixels per side")
        if "A" in image.getbands() or "transparency" in image.info:
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA"))
        rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    identity = [1, 0, 0, 0, 1, 0]
    transform = dict(
        view_size_hw=[h, w],
        model_size_hw=[h, w],
        padding_ltrb=[0, 0, 0, 0],
        view_to_model=identity,
        model_to_view=identity.copy(),
        method="iseg_native_rgb.v1",
    )
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255), transform


def load_checkpoint(checkpoint, *, expected_sha256):
    """Read a SHA-256-verified Route-C weights record."""
    import torch

    path = Path(checkpoint).resolve(strict=True)
    if sha(path) != expected_sha256:
        raise ValueError("ISeg checkpoint SHA-256 mismatch")
    with torch.serialization.safe_globals(
        [np.ndarray, np.dtype, np._core.multiarray._reconstruct, np.dtypes.UInt32DType]
    ):
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state.get("format") != ROUTE_C_WEIGHT_FORMAT:
        raise ValueError(f"Expected an ISeg Route-C checkpoint ({ROUTE_C_WEIGHT_FORMAT})")
    return state


def _load_model(checkpoint, expected_sha256, device):
    path = Path(checkpoint).resolve(strict=True)
    state = load_checkpoint(path, expected_sha256=expected_sha256)
    return restore_route_c_state(state, path, expected_sha256, device)


class ISegPredictor:
    def __init__(self, checkpoint, *, expected_sha256, device="cpu", child_threshold=0.5, support_threshold=0.5):
        import torch

        if not (0 < child_threshold < 1 and 0 < support_threshold < 1):
            raise ValueError("ISeg child and support thresholds must be between zero and one")
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("ISeg inference requires a CPU or CUDA device")
        self.model, self.metadata = _load_model(checkpoint, expected_sha256, self.device)
        self.child_threshold = child_threshold
        self.support_threshold = support_threshold
        # ISegRouteC installs a Qwen merger hook during the forward pass.
        self._forward_lock = Lock()

    def predict(self, image_path, output_dir, *, sample_id=None):
        import torch
        from .export import export_prediction

        image_path = Path(image_path)
        sample_id = image_path.stem if sample_id is None else sample_id
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", sample_id) or sample_id in (".", ".."):
            raise ValueError("Invalid ISeg sample ID")
        target = Path(output_dir).absolute()
        if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
            raise FileExistsError("New or empty prediction directory required")
        image, transform = prepare_image(image_path)
        source_sha256 = sha(image_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as tmp:
            staging = Path(tmp)
            with self._forward_lock, torch.inference_mode():
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    prediction = self.model(image.to(self.device))
                if list(prediction["size"]) != transform["view_size_hw"]:
                    raise ValueError("ISeg model output canvas differs from input view")
                index = export_prediction(
                    prediction,
                    staging,
                    sample_id,
                    child_threshold=self.child_threshold,
                    support_threshold=self.support_threshold,
                    rgb_np=image.permute(1, 2, 0).numpy(),
                )
            if index["shape"] != transform["view_size_hw"]:
                raise ValueError("ISeg mask canvas differs from input view")
            index.update(
                coordinate_space="view_pixels",
                transform=transform,
                mask_root=str(target),
                visual_canvas_shape=transform["view_size_hw"],
                physical_scope=dict(method="native_view_pixels.v1", raw_root=str(target), removed_support_pixels={}),
            )
            index["provenance"] = dict(
                self.metadata,
                image_sha256=source_sha256,
                execution=dict(device=str(self.device), autocast_dtype="bfloat16", inference_mode=True),
                thresholds=dict(
                    entry=self.model.config.entry_threshold,
                    type=self.model.config.type_threshold,
                    child=self.child_threshold,
                    support=self.support_threshold,
                    axis=self.support_threshold,
                ),
                score_mode="native_public_existence",
            )
            save(staging / "annotations" / f"{sample_id}.json", index)
            save(staging / "inference.json", index)
            os.replace(staging, target)
        return index
