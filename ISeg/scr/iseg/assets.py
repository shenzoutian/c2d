"""Locate the deployed model assets independently of the Python installation."""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DINOV3_WEIGHTS_REL = Path("backbone-weight/dinov3-convnext-large-pretrain-lvd1689m/model.safetensors")
DINOV3_SHA256 = "8bab82eaa133954d0557bebf70416e0b667fa417a19ea47b697683b34190633d"


def asset_root(checkpoint=None) -> Path:
    """Use the configured deployment, a source checkout, or the checkpoint's F2D layout."""
    explicit = os.environ.get("ISEG_ASSET_ROOT")
    if explicit:
        candidates = [Path(explicit)]
    else:
        candidates = [PACKAGE_ROOT]
        if checkpoint is not None:
            for parent in Path(checkpoint).resolve().parents:
                candidates.extend((parent, parent / "ISeg"))
    for candidate in candidates:
        if (candidate / "backbone-weight").is_dir():
            return candidate.resolve()
    raise FileNotFoundError("ISeg backbone-weight directory not found. Set ISEG_ASSET_ROOT to the deployed ISeg directory.")
