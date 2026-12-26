"""Coordinate-task RGB view made from the scoped, registered axis prediction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from copy import deepcopy
import math

import numpy as np
from PIL import Image, ImageDraw

from scr.cv_measure.axis.whole import bind_axes
from scr.cv_measure.calibration.numeric import (
    GROWING,
    annotation_transform,
    calibrate_axis,
    map_pixel,
    number,
    opposes_reading_convention,
)
from .io import save_json, sha256
from .tick_recheck import apply_readings, recheck_slots, recover_numeric_anchors_ransac, select_numeric_anchors


def _review_mask(geometry, folder):
    ticks = geometry.get('_tick_mask')
    receipt = geometry.get('mask_index', {}).get('axis_tick', {}).get('postprocess')
    if ticks is not None and receipt:
        Image.fromarray(geometry['_original_tick_mask']).save(folder/'tick-original.png')
        Image.fromarray(ticks).save(folder/'tick-extended.png')
    return ticks if ticks is not None else geometry['_coordinate_mask'], receipt


def coordinate_view(image_path, geometry, folder, *, review=None):
    mask = geometry['_coordinate_mask']
    visual_mask, extension = review if review is not None else _review_mask(geometry, Path(folder))
    with Image.open(image_path) as image:
        rgb = np.array(image.convert('RGB'))
    if rgb.shape[:2] != mask.shape:
        raise ValueError('coordinate_overlay_canvas_mismatch')
    support = visual_mask > 0
    rgb[support] = (rgb[support].astype(float) * .35 + np.array([0, 220, 220]) * .65).astype(np.uint8)
    overlay = Image.fromarray(rgb)
    draw = ImageDraw.Draw(overlay)
    lines = {}
    for dim, sides in [('x', ('top', 'bottom')), ('y', ('left', 'right'))]:
        for side in sides:
            axis = dict(axis_id=side, dimension=dim, side=side)
            evidence = bind_axes(mask, [axis], geometry['axes'],for_tick_review=True,
                                 tick_mask=geometry.get('_tick_mask'), short_tick_sides=geometry.get('short_tick_sides'),
                                 gutter_tick_sides=geometry.get('gutter_tick_sides'),
                                 plot_xyxy=geometry.get('plot_xyxy'))[side]
            line = evidence.get('physical_axis_id') or (f'ticks-{side}' if 'reference_normal' in evidence else None)
            if line is None or line in lines:
                continue
            positions = evidence['positions']
            normal = evidence.get('reference_normal', evidence.get('spine_position'))
            lines[line] = dict(dimension=dim, normal=normal, positions=positions,
                               localization=evidence.get('tick_localization'))
            for position in positions:
                x, y = (position, normal) if dim == 'x' else (normal, position)
                x, y = round(x), round(y)
                draw.ellipse((x-3, y-3, x+3, y+3), outline='#ff4080' if dim == 'x' else '#1677ff', width=2)
    path = Path(folder)/'coordinate_overlay.png'
    overlay.save(path)
    save_json(path.with_suffix('.json'), dict(source_sha256=sha256(image_path), overlay_sha256=sha256(path),
        mask_key=geometry.get('tick_part_key',geometry['coordinate_mask_key']),
        support_pixels=int(np.count_nonzero(visual_mask)), tick_extension=extension, lines=lines,
        scope='all_predicted_tick_slots_before_vlm_review', missing_source_tick_count=None))
    return path, lines


def _mark_slots(overlay, axis, evidence, destination):
    with Image.open(overlay) as im:
        marked = im.convert('RGB')
    draw = ImageDraw.Draw(marked)
    for i, position in enumerate(evidence['positions']):
        normal = evidence.get('reference_normal', evidence.get('spine_position'))
        x,y = (position, normal) if axis['dimension']=='x' else (normal, position)
        x,y = round(x),round(y)
        src_tag = evidence.get('tick_slot_sources', [])[i:i+1]
        if src_tag and src_tag[0] not in ('extended_independent_tick_mask', 'original_short_tick'):
            # The unlabelled full-canvas overlay only contains independent
            # candidates. Mark extra spine/WP1-gutter candidates for this declared axis.
            draw.ellipse((x-3,y-3,x+3,y+3),outline='#ff4080' if axis['dimension']=='x' else '#1677ff',width=2)
        # IDs sit on the plot side of the spine, away from the printed label.
        offset = 8 if axis['side'] in ('left','top') else -20
        dx,dy = (0,offset) if axis['dimension']=='x' else (offset,0)
        box = draw.textbbox((0,0), str(i))
        tx=max(0,min(x+dx,marked.width-box[2]-1))
        ty=max(0,min(y+dy,marked.height-box[3]-1))
        draw.text((tx,ty),str(i), fill='#ad0052',stroke_width=1,stroke_fill='white')
    marked.save(destination)


def prepare_vlm_read_image(image_path, destination, *, min_short_side: int = 320, max_long_side: int = 1024):
    """Upscale tiny panels (e.g. insets) strictly for VLM OCR reading while keeping native geometry coordinates."""
    with Image.open(image_path) as image:
        rgb = image.convert('RGB')
        w, h = rgb.size
        short_side, long_side = min(w, h), max(w, h)
        if short_side <= 0 or short_side >= min_short_side:
            return image_path, dict(applied=False, scale=1.0, original_wh=[w, h])
        scale = min(2.0, float(min_short_side) / float(short_side), float(max_long_side) / float(long_side))
        if scale <= 1.05:
            return image_path, dict(applied=False, scale=1.0, original_wh=[w, h])
        nw, nh = max(w + 1, int(round(w * scale))), max(h + 1, int(round(h * scale)))
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        rgb.resize((nw, nh), Image.Resampling.LANCZOS).save(dest)
    return dest, dict(
        applied=True,
        scale=round(float(nw) / float(w), 4),
        original_wh=[w, h],
        upscaled_wh=[nw, nh],
        path=str(dest),
    )


def _slot_crops(source, mask, axis, evidence, destination, *, independent_ids=None, upscale: int = 1):
    """Show one numbered, registered reading target per tile."""
    with Image.open(source) as image:
        raw=image.convert('RGB')
    vertical=axis['dimension']=='y'
    outside_before=axis['side'] in ('left','top')
    crop_w,crop_h=(116,42) if vertical else (100,94)
    tile_w,tile_h=crop_w+8,crop_h+23
    positions=evidence['positions']
    ids=list(range(len(positions))) if independent_ids is None else independent_ids
    columns=max(1,min(4,len(ids)))
    sheet=Image.new('RGB',(tile_w*columns,tile_h*max(1,(len(ids)+columns-1)//columns)),'#e8eef0')
    draw=ImageDraw.Draw(sheet)
    boxes=[]
    for card,i in enumerate(ids):
        position=positions[i]
        normal=round(evidence.get('reference_normal', evidence.get('spine_position')))
        x,y=(normal,round(position)) if vertical else (round(position),normal)
        # Outside the axis lies the printed text. Keep a little plot context as
        # well. At canvas edges shift the crop inward; retain the exact locator.
        left=x-(crop_w-22 if outside_before else 22) if vertical else x-crop_w//2
        top=y-crop_h//2 if vertical else y-(crop_h-20 if outside_before else 20)
        left=max(0,min(left,raw.width-crop_w))
        top=max(0,min(top,raw.height-crop_h))
        box=(left,top,min(left+crop_w,raw.width),min(top+crop_h,raw.height))
        boxes.append(list(box))
        original=raw.crop(box)
        pixels=np.array(original)
        support=mask[top:box[3],left:box[2]]>0
        pixels[support]=(pixels[support]*.35+np.array([0,220,220])*.65).astype(np.uint8)
        marked=Image.fromarray(pixels)
        cue=ImageDraw.Draw(marked)
        cx,cy=x-left,y-top
        # Magenta pointer tips straddle the target tick; they never paint its centre.
        if vertical:
            direction=1 if outside_before else -1
            cue.polygon([(cx+4*direction,cy),(cx+12*direction,cy-3),(cx+12*direction,cy+3)],fill='#c80051')
        else:
            direction=1 if outside_before else -1
            cue.polygon([(cx,cy+4*direction),(cx-3,cy+12*direction),(cx+3,cy+12*direction)],fill='#c80051')
        tx,ty=(card%columns)*tile_w,(card//columns)*tile_h
        draw.text((tx+3,ty+2),f'slot_{i}' if independent_ids is None else 'ABC'[card],fill='#14191b')
        sheet.paste(marked,(tx+2,ty+18))
    if not positions:
        draw.text((4,4),'No predicted slots',fill='#14191b')
    if independent_ids is not None:
        sheet=sheet.resize((sheet.width*3,sheet.height*3),Image.Resampling.LANCZOS)
    elif upscale > 1:
        sheet=sheet.resize((sheet.width*int(upscale),sheet.height*int(upscale)),Image.Resampling.LANCZOS)
    sheet.save(destination)
    return boxes


def recheck_axis(vlm, source, mask, axis, evidence, folder, axis_number, audit):
    plan = recheck_slots(axis, audit)
    if plan is None:
        return audit, None
    ids, shift = plan
    path = folder/f'axis-{axis_number}-independent.png'
    boxes = _slot_crops(source, mask, axis, evidence, path, independent_ids=ids)
    receipt = dict(initial_audit=audit, slot_ids=ids, crop_boxes=boxes, image_sha256=sha256(path))
    try:
        readings = vlm.read_tick_cards(path)
    except ValueError as exc:
        return audit, dict(receipt, decision='independent_read_failed', error=str(exc))
    routed, decision = apply_readings(audit, ids, shift, readings)
    return routed, dict(receipt, readings=readings, decision=decision)


def _try_fast_collinear_audit(axis, positions, *, max_residual: float = 0.008):
    """Strict collinearity fast-path skipping redundant isolated micro-crop VLM tick_audit when ticks & labels agree."""
    from scr.route.contracts.semantic import TickAudit

    if axis.get('scale_type') not in ('linear', 'log') or not axis.get('sequence_complete'):
        return None
    labels = list(axis.get('tick_labels') or [])
    if len(labels) < 3 or len(positions) not in (len(labels), len(labels) + 1):
        return None
    if len(positions) == len(labels) + 1 and len(labels) < 4:
        return None
    if any(t is None or not isinstance(t, str) or not t.strip() for t in labels):
        return None
    p_all = np.asarray(positions, dtype=np.float64)
    if np.any(~np.isfinite(p_all)) or np.any(np.diff(p_all) <= 0):
        return None
    transform, tr_err = annotation_transform(axis)
    if tr_err is not None or transform is None:
        return None
    mult, offset = transform
    vals = []
    for t in labels:
        v = number(t)
        if v is None:
            return None
        v = v * mult + offset
        if not math.isfinite(v):
            return None
        if axis['scale_type'] == 'log':
            if v <= 0:
                return None
            v = math.log10(v)
        vals.append(float(v))
    y_arr = np.asarray(vals, dtype=np.float64)
    diffs = np.diff(y_arr)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        return None
    dim = axis.get('dimension')
    derived = GROWING.get(dim, {}).get(bool(y_arr[-1] > y_arr[0]))
    if derived is None or opposes_reading_convention(dim, derived):
        return None
    span = float(np.ptp(y_arr))
    if span <= 1e-12:
        return None

    def _fit_resid(p_sub):
        slope, intercept = np.polyfit(p_sub, y_arr, 1)
        pred = slope * p_sub + intercept
        max_r = float(np.max(np.abs(pred - y_arr)) / span)
        ss_res = float(np.sum((y_arr - pred) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-15)
        return max_r, r2

    dropped_edge = None
    if len(positions) == len(labels):
        resid, r2 = _fit_resid(p_all)
        if resid > max_residual or r2 < 0.995:
            return None
        slots = [
            dict(position=float(pos), status='anchor', text=str(lbl), source_index=idx, confidence='high')
            for idx, (pos, lbl) in enumerate(zip(positions, labels))
        ]
        method = 'fast_collinear_slot_match.v1'
    else:
        # Exactly one extra edge stub (common at a frame corner): accept ONLY if dropping one
        # outer endpoint achieves ultra-tight <= 0.4% max residual and R^2 >= 0.9985, while the
        # opposite endpoint drop does not compete (unambiguous corner stub).
        r_drop_first, r2_first = _fit_resid(p_all[1:])
        r_drop_last, r2_last = _fit_resid(p_all[:-1])
        first_ok = r_drop_first <= 0.004 and r2_first >= 0.9985
        last_ok = r_drop_last <= 0.004 and r2_last >= 0.9985
        if first_ok == last_ok:
            return None
        if first_ok:
            dropped_edge = 0
            resid, r2 = r_drop_first, r2_first
            slots = [dict(position=float(positions[0]), status='extra', text='nan', source_index=None, confidence='high')]
            slots.extend(
                dict(position=float(pos), status='anchor', text=str(lbl), source_index=idx, confidence='high')
                for idx, (pos, lbl) in enumerate(zip(positions[1:], labels))
            )
        else:
            dropped_edge = len(positions) - 1
            resid, r2 = r_drop_last, r2_last
            slots = [
                dict(position=float(pos), status='anchor', text=str(lbl), source_index=idx, confidence='high')
                for idx, (pos, lbl) in enumerate(zip(positions[:-1], labels))
            ]
            slots.append(dict(position=float(positions[-1]), status='extra', text='nan', source_index=None, confidence='high'))
        method = 'fast_collinear_edge_stub_match.v2'

    audited = dict(status='reviewed', original_labels=labels, slots=slots, missing_source_indices=[])
    TickAudit.model_validate(audited)
    receipt = dict(
        method=method,
        normalized_max_residual=round(resid, 6),
        r_squared=round(r2, 6),
        threshold=float(max_residual),
        dropped_edge_slot=dropped_edge,
        skipped_vlm_tick_audit=True,
    )
    return audited, False, receipt


def _reconcile_equivalent_mirror_systems(coordinate, measured, *, allow_declared_inverted=False):
    """Deduplicate mathematically equivalent mirror axes (left==right Y or bottom==top X) for any len(systems) >= 2."""
    body = coordinate.get('coordinate') or {}
    systems = body.get('systems') or []
    if len(systems) < 2:
        return None
    axes_by_id = {a['axis_id']: a for a in body.get('axes') or []}

    def _pair_equivalent(a0, a1, primary_side):
        if a0['axis_id'] not in measured or a1['axis_id'] not in measured:
            return None
        c0 = calibrate_axis(a0, measured[a0['axis_id']], allow_declared_inverted=allow_declared_inverted)
        c1 = calibrate_axis(a1, measured[a1['axis_id']], allow_declared_inverted=allow_declared_inverted)
        if (c0.get('status') == 'valid' and c1.get('status') == 'valid'
                and c0.get('kind') == c1.get('kind') and c0.get('kind') in ('linear', 'log')):
            p0 = [s['position'] for s in (a0.get('tick_audit') or {}).get('slots', []) if s.get('status') == 'anchor'] or measured[a0['axis_id']].get('positions', [])
            p1 = [s['position'] for s in (a1.get('tick_audit') or {}).get('slots', []) if s.get('status') == 'anchor'] or measured[a1['axis_id']].get('positions', [])
            if p0 and p1:
                p_lo = float(min(min(p0), min(p1)))
                p_hi = float(max(max(p0), max(p1)))
                v0_lo, v0_hi = map_pixel(c0, p_lo), map_pixel(c0, p_hi)
                v1_lo, v1_hi = map_pixel(c1, p_lo), map_pixel(c1, p_hi)
                if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (v0_lo, v0_hi, v1_lo, v1_hi)):
                    span = max(abs(v0_hi - v0_lo), abs(v1_hi - v1_lo))
                    if span > 1e-12:
                        max_rel = max(abs(v0_lo - v1_lo), abs(v0_hi - v1_hi)) / span
                        if max_rel <= 0.02:
                            keep = a0 if a0.get('side') == primary_side else a1
                            drop = a1 if keep is a0 else a0
                            return keep['axis_id'], drop['axis_id'], 'equivalent_calibrated_mirror_scale', float(max_rel)
        elif (c0.get('status') == 'valid') != (c1.get('status') == 'valid'):
            valid_a = a0 if c0.get('status') == 'valid' else a1
            other_a = a1 if valid_a is a0 else a0
            other_labels = other_a.get('tick_labels') or []
            valid_labels = valid_a.get('tick_labels') or []
            if len(other_labels) == 0:
                return valid_a['axis_id'], other_a['axis_id'], 'bare_opposite_frame_spine_without_labels', None
            if other_labels == valid_labels:
                return valid_a['axis_id'], other_a['axis_id'], 'held_duplicate_opposite_labels', None
        return None

    dropped_axes = {}
    reconciled_pairs = []
    for dim, expected_sides, primary_side in (('y', {'left', 'right'}, 'left'), ('x', {'bottom', 'top'}, 'bottom')):
        dim_axes = [a for a in body.get('axes') or [] if a.get('dimension') == dim and a.get('side') in expected_sides]
        if len(dim_axes) == 2 and {dim_axes[0].get('side'), dim_axes[1].get('side')} == expected_sides:
            res = _pair_equivalent(dim_axes[0], dim_axes[1], primary_side)
            if res is not None:
                keep_id, drop_id, reason, max_rel = res
                dropped_axes[drop_id] = keep_id
                reconciled_pairs.append(dict(
                    dimension=dim, kept_axis_id=keep_id, dropped_axis_id=drop_id,
                    reason=reason, max_relative_diff=None if max_rel is None else round(max_rel, 6),
                ))

    if not dropped_axes:
        return None

    kept_systems = []
    dropped_indices = []
    dropped_sys_ids = []
    seen_xy = set()
    for idx, sys_item in enumerate(systems):
        xid, yid = sys_item.get('x_axis_id'), sys_item.get('y_axis_id')
        if xid in dropped_axes or yid in dropped_axes or (xid, yid) in seen_xy:
            dropped_indices.append(idx)
            dropped_sys_ids.append(sys_item['coordinate_id'])
            continue
        seen_xy.add((xid, yid))
        kept_systems.append(sys_item)

    if not kept_systems or len(kept_systems) == len(systems):
        return None

    body['systems'] = kept_systems
    drop_prefixes = tuple(f'/systems/{idx}' for idx in dropped_indices)
    body['issues'] = [
        it for it in body.get('issues', [])
        if not any(it.get('path') == pref or str(it.get('path', '')).startswith(pref + '/') for pref in drop_prefixes)
    ]
    first = reconciled_pairs[0]
    rec = dict(
        method='equivalent_mirror_axis_reconciliation.v2',
        reason=first['reason'],
        kept_coordinate_id=kept_systems[0]['coordinate_id'],
        kept_coordinate_ids=[s['coordinate_id'] for s in kept_systems],
        dropped_coordinate_id=dropped_sys_ids[0] if len(dropped_sys_ids) == 1 else None,
        dropped_coordinate_ids=dropped_sys_ids,
        kept_axis_id=first['kept_axis_id'],
        dropped_axis_id=first['dropped_axis_id'],
        max_relative_diff=first['max_relative_diff'],
        reconciled_axes=reconciled_pairs,
    )
    coordinate['reconciled_mirror_systems'] = rec
    return rec


def _try_pre_audit_fast_match(axis, positions, evidence, *, allow_unit: bool = False):
    """R6+S1: Pre-audit RANSAC numeric lattice & regular categorical fast-path before 3-image VLM tick_audit."""
    from scr.route.contracts.semantic import TickAudit

    # 1. Exact/single-edge-stub collinear match (fastest, highest precision).
    fast = _try_fast_collinear_audit(axis, positions)
    if fast is not None:
        return fast

    # 2. Empty physical slot inventory: no ticks to review on a 3-image contact sheet.
    if not positions:
        audit = dict(status='reviewed', original_labels=list(axis.get('tick_labels') or []),
                     slots=[], missing_source_indices=list(range(len(axis.get('tick_labels') or []))))
        TickAudit.model_validate(audit)
        return audit, False, dict(method='empty_slot_short_circuit.v1', skipped_vlm_tick_audit=True)

    # 3. Pre-audit WP1 zero-fake-position RANSAC for numeric axes (handles extra/missing frame ticks!).
    if axis.get('scale_type') in ('linear', 'log') and len(positions) >= 2:
        empty_audit = dict(status='failed', original_labels=list(axis.get('tick_labels') or []),
                           slots=[], missing_source_indices=[])
        routed, r_rc = recover_numeric_anchors_ransac(axis, empty_audit, positions, evidence)
        if r_rc and r_rc.get('decision') == 'recovered_on_measured_slots':
            matched = r_rc.get('matched_slots') or []
            n_match = int(r_rc.get('matched_count', 0))
            resid = float(r_rc.get('normalized_max_residual', 1.0))
            p_arr = np.asarray(positions, dtype=np.float64)
            total_span = float(p_arr[-1] - p_arr[0]) if len(p_arr) >= 2 else 0.0
            m_pos = [float(m['position']) for m in matched]
            m_span = (max(m_pos) - min(m_pos)) if len(m_pos) >= 2 else 0.0
            exact_two = (n_match == 2 and len(positions) == 2 and len(axis.get('tick_labels') or []) == 2)
            if (n_match >= 3 or exact_two) and resid <= 0.010 and (total_span <= 0 or m_span >= 0.55 * total_span):
                TickAudit.model_validate(routed)
                receipt = dict(r_rc, method='pre_audit_ransac_fast_match.v1', skipped_vlm_tick_audit=True)
                return routed, False, receipt

    # 4. Regular-grid exact-count categorical axis fast-path (when no mixed category_unit decision needed).
    if axis.get('scale_type') == 'categorical' and axis.get('sequence_complete') and not allow_unit:
        labels = list(axis.get('tick_labels') or [])
        if (len(labels) >= 2 and len(positions) == len(labels)
                and all(isinstance(t, str) and t.strip() and t.strip().casefold() != 'nan' for t in labels)):
            p_arr = np.asarray(positions, dtype=np.float64)
            steps = np.diff(p_arr)
            if steps.min() > 4.0 and (len(steps) == 1 or steps.max() <= 1.35 * steps.min()):
                slots = [
                    dict(position=float(pos), status='anchor', text=str(lbl), source_index=idx)
                    for idx, (pos, lbl) in enumerate(zip(positions, labels))
                ]
                audit = dict(status='reviewed', original_labels=labels, slots=slots, missing_source_indices=[])
                TickAudit.model_validate(audit)
                return audit, False, dict(method='fast_regular_categorical_slot_match.v1', skipped_vlm_tick_audit=True)
    return None


def read_coordinates(
    vlm,
    source,
    geometry,
    chart_type,
    folder,
    *,
    images_id,
    image_son_id,
    max_vlm_workers: int = 1,
    fast_tick_audit: bool = False,
    allow_declared_inverted_axes: bool = False,
    upscale_small_vlm_read: bool = False,
):
    """Keep the plain observation intact. Only the audited slot list reaches numeric calibration."""
    folder = Path(folder)
    if upscale_small_vlm_read:
        vlm_source, upscale_receipt = prepare_vlm_read_image(source, folder / 'vlm_read_upscaled.png')
    else:
        vlm_source, upscale_receipt = source, dict(applied=False, scale=1.0)
    original = vlm.infer_task('coordinate', vlm_source, images_id=images_id, image_son_id=image_son_id,
                              context={'chart_type':chart_type})
    save_json(folder/'coordinate_original.json',original)
    coordinate = deepcopy(original)
    if upscale_receipt.get('applied'):
        coordinate['vlm_read_upscale'] = upscale_receipt
    review = _review_mask(geometry, folder)
    overlay,_ = coordinate_view(source,geometry,folder,review=review)
    body = coordinate['coordinate']
    measured = bind_axes(geometry['_coordinate_mask'],body['axes'],geometry['axes'],for_tick_review=True,
                                 tick_mask=geometry.get('_tick_mask'),short_tick_sides=geometry.get('short_tick_sides'),
                                 gutter_tick_sides=geometry.get('gutter_tick_sides'),
                                 plot_xyxy=geometry.get('plot_xyxy'))
    families = set(chart_type['types'])

    # Prepare local marked overlays & crop sheets deterministically before optional parallel VLM review.
    axis_jobs = []
    crop_upscale = 2 if upscale_receipt.get('applied') else 1
    for i, axis in enumerate(body['axes']):
        evidence = measured[axis['axis_id']]
        positions = evidence['positions']
        marked = folder / f'axis-{i}-review.png'
        _mark_slots(overlay, axis, evidence, marked)
        marked_vlm = marked
        if upscale_receipt.get('applied'):
            marked_vlm, _ = prepare_vlm_read_image(marked, folder / f'axis-{i}-review-vlm.png')
        crops = folder / f'axis-{i}-crops.png'
        boxes = _slot_crops(source, review[0], axis, evidence, crops, upscale=crop_upscale)
        allow_unit = (axis['dimension'] == 'x' and axis['scale_type'] == 'categorical'
                      and 'bar' in families and bool(families & {'curve', 'scatter'}))
        axis_jobs.append((i, axis, evidence, positions, marked_vlm, crops, boxes, allow_unit))

    def _run_axis_audit(job):
        i, axis, evidence, positions, marked_vlm, crops, boxes, allow_unit = job
        error = None
        receipt = None
        fast = _try_pre_audit_fast_match(axis, positions, evidence, allow_unit=allow_unit) if fast_tick_audit else None
        if fast is not None:
            audit, unit, receipt = fast
            recheck = None
        else:
            try:
                audit, unit, receipt = vlm.audit_ticks(vlm_source, marked_vlm, crops, axis, positions, allow_category_unit=allow_unit)
            except ValueError as exc:
                error = str(exc)
                audit = dict(status='failed', original_labels=list(axis['tick_labels']), missing_source_indices=[],
                             slots=[dict(position=p, status='uncertain', text='nan', source_index=None) for p in positions])
                unit = False
            audit, recheck = recheck_axis(vlm, source, review[0], axis, evidence, folder, i, audit)
        audit, ransac_receipt = recover_numeric_anchors_ransac(axis, audit, positions, evidence)
        audit, selection = select_numeric_anchors(axis, audit)
        return i, audit, unit, receipt, error, recheck, ransac_receipt, selection

    workers = max(1, min(int(max_vlm_workers), len(axis_jobs))) if axis_jobs else 1
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(_run_axis_audit, axis_jobs))
    else:
        outcomes = [_run_axis_audit(job) for job in axis_jobs]

    for (i, axis, evidence, _positions, _marked, _crops, boxes, _allow_unit), (
        _oi, audit, unit, receipt, error, recheck, ransac_receipt, selection
    ) in zip(axis_jobs, outcomes):
        axis.update(tick_audit=audit, category_unit=unit)
        if axis['scale_type'] != 'categorical':
            axis['tick_labels'] = [s['text'] for s in audit['slots']]
            axis['sequence_complete'] = audit['status'] == 'reviewed'
            prefix = f'/axes/{i}'
            body['issues'] = [item for item in body.get('issues', [])
                              if item['path'] != prefix + '/sequence_complete'
                              and item['path'] != prefix + '/tick_labels'
                              and not item['path'].startswith(prefix + '/tick_labels/')]
            if axis.get('category_groups'):
                axis['sequence_complete'] = False
                axis['category_groups'] = [dict(g, tick_indices=None) for g in axis['category_groups']]
        save_json(folder / f'axis-{i}-slots.json', dict(axis_id=axis['axis_id'], **audit, category_unit=unit,
            error=error, crop_boxes=boxes, geometry=evidence, review_receipt=receipt,
            independent_check=recheck, wp1_ransac_recovery=ransac_receipt, anchor_selection=selection))

    _reconcile_equivalent_mirror_systems(
        coordinate, measured, allow_declared_inverted=allow_declared_inverted_axes
    )
    save_json(folder / 'coordinate_observation.json', coordinate)
    return coordinate
