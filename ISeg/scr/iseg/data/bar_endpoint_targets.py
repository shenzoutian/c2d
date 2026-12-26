"""Child-local two-end bar endpoint target validation and attachment for ISeg strong datasets."""
import base64
import zlib

import numpy as np


def _runs(values) -> list[list[int]]:
    values = np.unique(np.asarray(values, dtype=int))
    if not len(values):
        return []
    return [
        [int(group[0]), int(group[-1])]
        for group in np.split(values, np.where(np.diff(values) != 1)[0] + 1)
    ]


def _crop(field: dict, size: tuple[int, int]):
    """Decode only the native annotated rectangle, without resampling."""
    h, w = size
    x0, y0, x1, y1 = field["xyxy"]
    if not (0 <= x0 <= x1 <= w and 0 <= y0 <= y1 <= h):
        raise ValueError(f"Mask outside panel: {field['xyxy']}")
    n = (x1 - x0) * (y1 - y0)
    if n == 0:
        if field["bits"]:
            raise ValueError("Empty mask has data")
        return (slice(y0, y1), slice(x0, x1)), np.empty((y1 - y0, x1 - x0), dtype=bool)
    raw = zlib.decompress(base64.b64decode(field["bits"], validate=True))
    if len(raw) != (n + 7) // 8:
        raise ValueError("Incorrect mask byte count")
    mask = np.unpackbits(np.frombuffer(raw, np.uint8), count=n)
    return (slice(y0, y1), slice(x0, x1)), mask.reshape(y1 - y0, x1 - x0).view(bool)


def _observed_spans(line, orientation, boundary, pixels):
    """Use only source-owned painted pixels with contrast across the face."""
    slices, mask = boundary
    if orientation == "vertical":
        n, start, stop = line[1], line[0], line[2]
    else:
        n, start, stop = line[0], line[1], line[3]
        slices, mask, pixels = slices[::-1], mask.T, pixels.transpose(1, 0, 2)
    across, along = slices
    first, last = max(start, along.start), min(stop + 1, along.stop)
    if n < across.start or n >= across.stop or first >= last:
        return []
    owned = mask[n - across.start, first - along.start : last - along.start]
    normal = pixels[max(0, n - 1) : n + 2, first:last].astype(np.int16)
    contrast = np.ptp(normal, axis=0).max(axis=1) > 2
    return _runs((np.flatnonzero(owned & contrast) + first).tolist())


def _end_from_spans(spans, line, normal, edge_ids):
    n = line[normal]
    segments = [[lo, n, hi, n] if normal else [n, lo, n, hi] for lo, hi in spans]
    point = None
    if spans:
        lo, hi = max(spans, key=lambda s: s[1] - s[0])
        mid = (lo + hi) // 2
        point = [mid, n] if normal else [n, mid]
    return {
        "status": "visible" if segments else "unobservable",
        "visible_intervals": segments,
        "point_xy": point,
        "edge_ids": edge_ids,
    }


def _check_end(end, line, normal):
    status = end["status"]
    segments, point = end["visible_intervals"], end["point_xy"]
    if status not in ("visible", "unobservable", "unknown"):
        raise ValueError("Unknown bar endpoint visibility status")
    if status != "visible":
        if segments or point is not None:
            raise ValueError("Unobservable or unknown bar end has coordinates")
        return
    if (
        not segments
        or point is None
        or len(point) != 2
        or point[normal] != line[normal]
    ):
        raise ValueError("Visible bar end requires a point on its face")
    on_face = False
    t = 1 - normal
    for segment in segments:
        if (
            len(segment) != 4
            or segment[normal] != line[normal]
            or segment[normal + 2] != line[normal]
            or not line[t] <= segment[t] <= segment[t + 2] <= line[t + 2]
        ):
            raise ValueError("Visible endpoint interval is outside the child face")
        on_face |= segment[t] <= point[t] <= segment[t + 2]
    if not on_face:
        raise ValueError("Bar endpoint point is outside its visible intervals")


def attach_bar_endpoints(target, rgb):
    """Attach GT bar endpoints on the source canvas before any resizing or padding."""
    size = tuple(target["size"])
    parents = {p["id"]: p["kind"] for p in target.get("parents", [])}
    edge_ids = {e["id"] for e in target.get("bar_edges", [])}
    child_ids = set()
    for child in target.get("children", []):
        if child["kind"] != "bar":
            continue
        if child["id"] in child_ids or parents.get(child["parent_id"]) != "bar":
            raise ValueError("Duplicate or unbound bar child in endpoint GT")
        child_ids.add(child["id"])
        normal = {"vertical": 1, "horizontal": 0}[child["orientation"]]
        lines = child["ends_xyxy"]
        if len(lines) != 2 or any(len(line) != 4 for line in lines):
            raise ValueError("Expected two faces for a bar")
        coincident = lines[0][normal] == lines[1][normal]
        explicit = child.get("endpoints")
        native = child.get("end_visible_intervals")
        refs = child.get("edge_refs", [[], []])
        if (
            len(refs) != 2
            or (explicit is not None and len(explicit) != 2)
            or (native is not None and len(native) != 2)
        ):
            raise ValueError("Expected two endpoint records per bar")
        dense_boundary = (
            explicit is None
            and native is None
            and target.get("source_kind") == "synthetic_dense"
            and "body_mask" in child
            and "boundary_mask" in child
        )
        if dense_boundary:
            boundary = _crop(child["boundary_mask"], size)
        result = []
        for i, line in enumerate(lines):
            if (
                line[normal] != line[normal + 2]
                or not (
                    0 <= line[0] <= line[2] < size[1]
                    and 0 <= line[1] <= line[3] < size[0]
                )
            ):
                raise ValueError("Invalid native coordinates of a bar face")
            if not set(refs[i]) <= edge_ids:
                raise ValueError("Bar face references an unknown edge")
            if coincident:
                result.append(_end_from_spans([], line, normal, refs[i]))
                continue
            if native is not None:
                end = _end_from_spans(native[i], line, normal, refs[i])
                if explicit is not None and (
                    explicit[i]["status"] != end["status"]
                    or explicit[i]["visible_intervals"] != end["visible_intervals"]
                ):
                    raise ValueError(
                        "Endpoint supervision disagrees with the child-owned native intervals"
                    )
            elif dense_boundary:
                spans = _observed_spans(line, child["orientation"], boundary, rgb)
                end = _end_from_spans(spans, line, normal, refs[i])
            else:
                end = {
                    "status": "unknown",
                    "point_xy": None,
                    "visible_intervals": [],
                    "edge_ids": refs[i],
                }
            if explicit is not None:
                end = explicit[i]
                if "edge_refs" in child and end.get("edge_ids", refs[i]) != refs[i]:
                    raise ValueError("Bar endpoint face identity mismatch")
            _check_end(end, line, normal)
            result.append(end)
        child["endpoints"] = result
