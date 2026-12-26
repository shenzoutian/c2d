"""Convert a native ISeg Route-C prediction into the mask archive consumed by F2D."""
from pathlib import Path

import numpy as np

from ISeg.scr.iseg.data.iseg_v1 import KINDS, mask_array
from ISeg.scr.iseg.model.iseg_route_c import ROUTE_C_ARCHITECTURE
from .contract import AXIS_SEMANTICS, FORMAT, NO_LEGEND_SYMBOL
from .diagnostics import ExportDiagnostics
from .route_c_export import ROUTE_C_LEGEND_SYMBOL_SOURCE, route_c_native_predictions, route_c_selection
from .storage import Writer, save, sha
from .ticks import TICK_EXTENSION_PX, extend_tick_part


def _raster(field, size):
    return mask_array(field, size).astype(np.uint8) * 255


def _write_axis(native, size, threshold, writer):
    spine = _raster(native["axis_mask"], size)
    tick = _raster(native["tick_mask"], size)
    tick_field = extend_tick_part(tick)

    def store(key, mask):
        return writer.add("axis_tick." + key, mask, "axis-tick")

    record = dict(
        status="computed",
        semantics=AXIS_SEMANTICS,
        threshold=threshold,
        shape=list(size),
        plot_xyxy=native["plot_xyxy"],
        mask=store("geometry", np.maximum(spine, tick_field)),
        parts=dict(spine=store("spine", spine), tick=store("tick", tick_field)),
        postprocess=dict(
            method="principal_axis_tick_extension.v1",
            pixels_each_end=TICK_EXTENSION_PX,
            original_tick_key=store("tick.original", tick),
            native_union_key=store("native_union", _raster(native["axis_tick_mask"], size)),
            combined="spine_union_extended_tick",
        ),
    )
    if native.get("gutter_tick_sides"):
        record["gutter_tick_sides"] = native["gutter_tick_sides"]
    return record


def _rasterize_subpixel_cap(size, point_xy, orientation):
    """Rasterize one subpixel bar cap into uint8 coverage so centroid() recovers exact subpixel coordinate."""
    h, w = size
    cap = np.zeros(size, dtype=np.uint8)
    px, py = float(point_xy[0]), float(point_xy[1])
    if orientation == "vertical":
        ix = int(np.clip(round(px), 0, w - 1))
        val = float(np.clip(py, 0.0, max(0.0, h - 1.0)))
        lo = int(np.floor(val))
        frac = val - lo
        if lo + 1 < h and frac > 1.0 / 255.0:
            w1 = max(1, min(254, int(round(frac * 255.0))))
            cap[lo, ix] = 255 - w1
            cap[lo + 1, ix] = w1
        else:
            cap[int(np.clip(round(val), 0, h - 1)), ix] = 255
    else:
        iy = int(np.clip(round(py), 0, h - 1))
        val = float(np.clip(px, 0.0, max(0.0, w - 1.0)))
        lo = int(np.floor(val))
        frac = val - lo
        if lo + 1 < w and frac > 1.0 / 255.0:
            w1 = max(1, min(254, int(round(frac * 255.0))))
            cap[iy, lo] = 255 - w1
            cap[iy, lo + 1] = w1
        else:
            cap[iy, int(np.clip(round(val), 0, w - 1))] = 255
    return cap


def _write_instances(native, size, writer, diagnostics):
    entries, parents = [], {}
    for series in native["parents"]:
        sid, kind = series["id"], series["kind"]
        if sid in parents or kind not in KINDS:
            raise ValueError(f"Invalid native series: {sid}, {kind}")
        slot = int(sid.removeprefix("series-"))
        if slot < 0 or sid != f"series-{slot}":
            raise ValueError(f"Invalid native series ID: {sid}")
        entry_record = dict(
            entry_id=sid,
            entry_index=slot,
            entry_score=series["confidence"],
            appearance=series["appearance"],
            class_probabilities=series["class_probabilities"],
        )
        if series.get("symbol_mask") is not None:
            sym = _raster(series["symbol_mask"], size)
            sym_key = writer.add(sid + ".symbol", sym, "legend")
            entry_record.update(
                symbol_status="computed",
                symbol_source=ROUTE_C_LEGEND_SYMBOL_SOURCE,
                symbol_mask=sym_key,
            )
            if "legend_match" in series:
                entry_record["legend_match"] = series["legend_match"]
        else:
            entry_record.update(symbol_status="unavailable", symbol_source=NO_LEGEND_SYMBOL)
        entries.append(entry_record)
        parents[sid] = dict(
            parent_id=sid,
            entry_id=sid,
            entry_index=slot,
            kind=kind,
            entry_score=series["confidence"],
            type_score=series["type_confidence"],
            children=[],
        )

    child_ids = set()
    for instance in native["children"]:
        cid, kind, sid = instance["id"], instance["kind"], instance["parent_id"]
        if cid in child_ids or sid not in parents or parents[sid]["kind"] != kind:
            raise ValueError(f"Invalid native child or parent membership: {cid}, {sid}, {kind}")
        child_ids.add(cid)
        child = dict(
            child_id=cid,
            presence_score=instance["confidence"],
            parent_confidence=instance["parent_confidence"],
        )
        if kind == "bar":
            geometry = _raster(instance["boundary_mask"], size)
            key = writer.add(cid + ".boundary", geometry)
            if len(instance["ends_xyxy"]) != 2 or "endpoints" not in instance:
                raise ValueError(f"Expected two native learned endpoints on bar child: {cid}")
            child.update(
                geometry_mask=key,
                visible_mask=key,
                geometry_semantics="native_bar_cap_boundary",
                visible_semantics="same_native_cap_boundary",
                orientation=instance["orientation"],
                ends_xyxy=instance["ends_xyxy"],
                edge_refs=instance["edge_refs"],
                series_group_id=instance["series_group_id"],
                segment_id=instance["segment_id"],
                endpoints=instance["endpoints"],
                span_px=instance["span_px"],
                endpoint_semantics=instance["endpoint_source"],
                ends_xyxy_semantics="native_learned_cap_segments",
            )
            caps = [
                _rasterize_subpixel_cap(size, end["point_xy"], instance["orientation"])
                if end["visible"]
                else np.zeros(size, dtype=np.uint8)
                for end in instance["endpoints"]
            ]
            diagnostics.child(cid, sid, kind, geometry, geometry)
            for role, cap in zip(("end_a", "end_b"), caps, strict=True):
                child[role + "_mask"] = writer.add(cid + "." + role, cap)
        else:
            geometry = _raster(instance["geometry_mask"], size)
            visible = _raster(instance["visible_mask"], size)
            child.update(
                geometry_mask=writer.add(cid + ".geometry", geometry),
                visible_mask=writer.add(cid + ".visible", visible, "pixel"),
            )
            if kind == "scatter":
                child["center_xy"] = instance["center_xy"]
            diagnostics.child(cid, sid, kind, geometry, visible)
        parents[sid]["children"].append(child)
    return entries, list(parents.values())


def export_prediction(
    prediction,
    output_dir: Path,
    sample_id: str,
    *,
    child_threshold: float,
    support_threshold: float,
    rgb_np=None,
) -> dict:
    """Write one native Route-C export and lossless, registered F2D rasters from the same forward pass."""
    if prediction.get("architecture") != ROUTE_C_ARCHITECTURE:
        raise ValueError(f"Expected Route-C prediction ({ROUTE_C_ARCHITECTURE})")
    root = Path(output_dir)
    size = tuple(prediction["size"])
    writer = Writer(root, sample_id)
    diagnostics = ExportDiagnostics(root, sample_id, size)

    def observe(key, probability, threshold):
        diagnostics.field(key, probability, semantics="native_mask_probability_on_public_support", threshold=threshold)

    native = route_c_native_predictions(
        prediction,
        sample_id,
        child_threshold=child_threshold,
        mask_threshold=support_threshold,
        field_observer=observe,
        rgb_np=rgb_np,
    )
    selection = route_c_selection(prediction, native, child_threshold)
    try:
        axis = _write_axis(native, size, support_threshold, writer)
        entries, parents = _write_instances(native, size, writer, diagnostics)
    finally:
        writer.close()

    native_file = "native-prediction.json"
    save(root / native_file, native)
    evidence = diagnostics.finish()
    evidence.update(selection)
    return dict(
        format=FORMAT,
        sample_id=sample_id,
        shape=list(size),
        input="original_rgb",
        coordinate_space="view_pixels",
        model_architecture=prediction["architecture"],
        parent_semantics="native_series_with_typed_membership",
        children_status="computed",
        child_threshold=child_threshold,
        support_threshold=support_threshold,
        entries=entries,
        parents=parents,
        axis_tick=axis,
        storage=writer.storage,
        diagnostics=evidence,
        native_export=dict(
            file=native_file,
            sha256=sha(root / native_file),
            schema=native["schema"],
            coordinate_space="view_pixels",
            scope="before_view_exclusions",
        ),
    )
