"""Lossless cropped-raster NPZ storage with explicit canvas offsets."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import re
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"))+"\n")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


class Writer:
    def __init__(self, root, sid):
        if not isinstance(sid,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+",sid) or sid in (".",".."):
            raise ValueError("Unsafe sample ID")
        self.root = Path(root)
        self.sid = sid
        self.files = {}
        self.storage = {}

    def add(self, key, array, family="data"):
        if not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9_.:-]+',key) or key in ('.','..') or key in self.storage:
            raise ValueError('Unsafe or duplicate mask key')
        if not isinstance(family,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',family):raise ValueError('Unsafe family')
        if not isinstance(array,np.ndarray) or array.dtype!=np.uint8 or array.ndim!=2:raise ValueError('uint8 raster required')
        relative = f"masks/{family}/{self.sid}.npz"
        if family not in self.files:
            p = self.root/relative
            p.parent.mkdir(parents=True, exist_ok=True)
            self.files[family] = zipfile.ZipFile(
                p, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4)
        y, x = np.nonzero(array)
        if len(x):
            x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)
        else:
            x0 = y0 = x1 = y1 = 0
        crop = np.ascontiguousarray(array[y0:y1, x0:x1], dtype=np.uint8)
        buf = io.BytesIO()
        np.save(buf, crop, allow_pickle=False)
        self.files[family].writestr(key+".npy", buf.getvalue())
        self.storage[key] = {"file": relative, "array": key,
                             "offset_xy": [x0, y0], "shape": list(crop.shape)}
        return key

    def close(self):
        for z in self.files.values():
            z.close()


class Archive:
    """Read each sparse uint8 raster in the original view coordinate system."""

    def __init__(self, root, index, masks=None):
        self.root = Path(root).resolve()
        self.index = index
        self.masks = masks
        shape = index.get('shape')
        if (not isinstance(shape, (list, tuple)) or len(shape) != 2
                or any(type(v) is not int or v <= 0 for v in shape)):
            raise ValueError('invalid_mask_canvas')
        self.shape = tuple(shape)
        self.handles = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __getitem__(self, key):
        if self.masks is not None:
            value = np.asarray(self.masks[key])
            if value.dtype != np.uint8 or value.shape != self.shape:
                raise ValueError('measurement_requires_uint8_canvas_mask')
            return value
        entry = self.index['storage'][key]
        relative = Path(entry['file'])
        path = (self.root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self.root):
            raise ValueError('Storage path escapes archive')
        name = entry['array']
        if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]+', name)
                or name in ('.', '..')):
            raise ValueError('Invalid array key')
        crop_shape, offset = entry['shape'], entry['offset_xy']
        if len(crop_shape) != 2 or any(type(v) is not int or v < 0 for v in crop_shape):
            raise ValueError('Invalid crop shape')
        if len(offset) != 2 or any(type(v) is not int or v < 0 for v in offset):
            raise ValueError('Invalid offset')
        x, y = offset
        h, w = crop_shape
        if x+w > self.shape[1] or y+h > self.shape[0]:
            raise ValueError('Crop outside canvas')
        if path not in self.handles:
            self.handles[path] = np.load(path, allow_pickle=False)
        crop = self.handles[path][name]
        if crop.dtype != np.uint8 or list(crop.shape) != crop_shape:
            raise ValueError('Invalid stored array')
        result = np.zeros(self.shape, np.uint8)
        result[y:y+h, x:x+w] = crop
        return result

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
