"""Strict offline loading using the validated timm ConvNeXt-Large DINOv3 mapping."""
import re
from pathlib import Path

from safetensors.torch import load_file
import timm
from torch import nn

from ..assets import DINOV3_SHA256, DINOV3_WEIGHTS_REL, asset_root
from ..utils import sha


class LargeBackbone(nn.Module):
    channels = (192, 384, 768, 1536)
    strides = (4, 8, 16, 32)

    def __init__(
        self,
        *,
        assets: Path | None = None,
        backbone_path: Path | str | None = None,
        backbone_sha256: str = DINOV3_SHA256,
        gradient_checkpointing: bool = True,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.network = timm.create_model("convnext_large.dinov3_lvd1689m", pretrained=False, num_classes=0)
        self.network.set_grad_checkpointing(bool(gradient_checkpointing))
        if load_pretrained:
            if backbone_path is None:
                root = asset_root() if assets is None else Path(assets)
                path = root / DINOV3_WEIGHTS_REL
            else:
                path = Path(backbone_path)
            if sha(path) != backbone_sha256:
                raise ValueError("Backbone SHA-256 mismatch")
            source = load_file(str(path), device="cpu")
            target = self.network.state_dict()
            mapped = {}
            for key, value in source.items():
                if key.startswith("layer_norm."):
                    name = key.replace("layer_norm.", "head.norm.", 1)
                elif key.startswith("stages.0.downsample_layers."):
                    name = key.replace("stages.0.downsample_layers.", "stem.", 1)
                else:
                    name = re.sub(r"^stages\.(\d+)\.downsample_layers\.", r"stages.\1.downsample.", key)
                    name = re.sub(r"^stages\.(\d+)\.layers\.(\d+)\.", r"stages.\1.blocks.\2.", name)
                    name = (
                        name.replace(".depthwise_conv.", ".conv_dw.")
                        .replace(".layer_norm.", ".norm.")
                        .replace(".pointwise_conv1.", ".mlp.fc1.")
                        .replace(".pointwise_conv2.", ".mlp.fc2.")
                    )
                if name in mapped or name not in target or value.shape != target[name].shape:
                    raise ValueError(f"Incompatible backbone tensor: {key} -> {name}")
                mapped[name] = value
            self.network.load_state_dict(mapped, strict=True)

    def forward_c1(self, image):
        """Run only stem + stage 0 (C1, stride 4) when deeper stages are unused."""
        return self.network.stages[0](self.network.stem(image))

    def forward(self, image):
        x = self.network.stem(image)
        result = []
        for index, stage in enumerate(self.network.stages):
            x = stage(x)
            result.append(self.network.head.norm(x) if index == 3 else x)
        return result
