"""Read native RGB and typed, parent-linked targets from the ISeg-V1 release."""

import base64
import hashlib
import io
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

KINDS = ("curve", "scatter", "bar")


def mask_array(field, size):
    """Decode one tight, row-major, big-endian bit map to its native canvas."""
    x0, y0, x1, y1 = field["xyxy"]
    h, w = size
    if not (0 <= x0 <= x1 <= w and 0 <= y0 <= y1 <= h):
        raise ValueError(f"Mask outside {size}: {field['xyxy']}")
    array = np.zeros((h, w), dtype=bool)
    count = (y1 - y0) * (x1 - x0)
    if count == 0:
        if field["bits"]:
            raise ValueError("Empty mask includes an unexpected payload")
        return array
    raw = zlib.decompress(base64.b64decode(field["bits"], validate=True))
    if len(raw) != (count + 7) // 8:
        raise ValueError("Mask payload length does not match its crop")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), count=count, bitorder="big")
    array[y0:y1, x0:x1] = bits.reshape(y1 - y0, x1 - x0)
    return array


def read_sample(root, row, *, verify_assets=False):
    annotation = (root / row["annotation"]).read_bytes()
    image_source = root / row["image"]
    if verify_assets:
        image_bytes = image_source.read_bytes()
        if (hashlib.sha256(annotation).hexdigest() != row["annotation_sha256"]
                or hashlib.sha256(image_bytes).hexdigest() != row["image_sha256"]):
            raise ValueError(f"Image or annotation differs from the release for {row['id']}")
        image_source = io.BytesIO(image_bytes)
    target = json.loads(annotation)
    with Image.open(image_source) as image:
        pixels = np.array(image.convert("RGB"))
    size = pixels.shape[:2]
    if "id" in target and target["id"] != row["id"]:
        raise ValueError("Image and annotation IDs differ")
    mapping = {p["id"]: p["kind"] for p in target["parents"]}
    if len(mapping) != len(target["parents"]) or set(mapping.values()) - set(KINDS):
        raise ValueError("Invalid typed series inventory")
    for child in target["children"]:
        if mapping.get(child["parent_id"]) != child["kind"]:
            raise ValueError("Child refers to an absent or incorrectly typed series")
    if "height" in target and (target["height"], target["width"]) != size:
        raise ValueError("Image and annotation dimensions differ")
    target["size"] = size
    from .bar_endpoint_targets import attach_bar_endpoints
    attach_bar_endpoints(target, pixels)
    rgb = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
    return rgb, target


class ISegV1Dataset(Dataset):
    def __init__(self, root, split="train", *, direct_parent=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.root = Path(root)
        with (self.root / f"{split}.jsonl").open() as handle:
            self.rows = [json.loads(line) for line in handle]
        if not self.rows or any(row["split"] != split for row in self.rows):
            raise ValueError("Invalid or empty split manifest")
        self.parent_commands = None
        if direct_parent:
            from .iseg_commands import ParentCommandStore
            self.parent_commands = ParentCommandStore(self.root, split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rgb, target = read_sample(self.root, self.rows[index])
        if self.parent_commands is not None:
            self.parent_commands.attach(target)
        return rgb, target
