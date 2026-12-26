"""Shared lossless hashing, atomic JSON serialization, and compact bitmask packing for ISeg."""
import base64
import hashlib
import json
import os
from pathlib import Path
import zlib

import numpy as np


def sha(path: str | Path) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, obj) -> None:
    """Atomically write strict JSON with fsync and rename."""
    dest = Path(path)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, dest)


def pack_pixels(mask: np.ndarray, origin: tuple[int, int] = (0, 0)) -> dict:
    """Pack observed boolean pixels from a full canvas or a registered child crop."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return {"xyxy": [0, 0, 0, 0], "bits": ""}
    l, r = int(xs.min()), int(xs.max() + 1)
    t, b = int(ys.min()), int(ys.max() + 1)
    data = np.packbits(mask[t:b, l:r].ravel())
    return {
        "xyxy": [l + origin[0], t + origin[1], r + origin[0], b + origin[1]],
        "bits": base64.b64encode(zlib.compress(data)).decode("ascii"),
    }


def pack(logits, threshold: float, support=None, *, key: str | None = None, field_observer=None) -> dict:
    """Threshold a logit field onto compact bitmask JSON while optionally observing probabilities."""
    probability = logits.sigmoid()
    pixels = probability >= threshold
    if support is not None:
        pixels &= support
    if field_observer is not None:
        field_observer(key, probability if support is None else probability.masked_fill(~support, 0), threshold)
    return pack_pixels(pixels.cpu().numpy())
