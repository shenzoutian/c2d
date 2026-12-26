"""Physical spine/tick evidence derived from one complete axis-tick Mask.

No neural per-axis output is invented. Tick support is measured independently
of text inventory; ambiguous/missing physical axes remain held.
"""
import cv2
import numpy as np

VERSION = 'iseg-whole-axis-geometry.v4'
# One axis line can be rasterized as several collinear pieces: the global
# inventory keeps them apart because the mask alone cannot prove they are one
# spine, but a declared axis that names exactly this side is evidence for all
# pieces on that line. Fragments whose normals differ by more than this are
# different lines and are never scanned together.
COLLINEAR_NORMAL_TOLERANCE = 2
# A short tick can survive the hard-thresholded mask as a one pixel sliver
# (measured on real figures: a 3-4 px source stroke leaving a single column
# beyond the spine). That sliver is still observed evidence, so the minimum
# perpendicular support is one pixel; long protrusions stay excluded by the
# radius bound. The tick reviewer may reject a sliver without moving its neighbours.
MIN_TICK_SUPPORT = 1


def _runs(flags):
    edges = np.diff(np.r_[False, flags, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _vertical_search(plane, strict, kernel):
    """Allow 1 px normal jitter and 2 px longitudinal gaps on a search copy."""
    wide = cv2.dilate(plane, np.ones((3, 1), np.uint8))
    joined = cv2.morphologyEx(wide, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    tolerant = cv2.morphologyEx(joined, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(tolerant, 8)
    # Retain exact bands on clean spines, including ones with one-pixel ticks.
    # Runs wider than the maximum accepted tick can establish spine drift.
    width = max(6, round(plane.shape[1] * .015))
    short_kernel = np.ones((1, 2 * ((width + 1) // 2) + 1), np.uint8)
    short_runs = cv2.morphologyEx(plane, cv2.MORPH_OPEN, short_kernel)
    result = strict.copy()
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if h > max(5, round(plane.shape[0] * .02)):
            continue
        region = np.s_[y:y+h, x:x+w]
        ridge = labels[region] == i
        previous = strict[region] & ridge
        if previous.any():
            # Dilation can connect parallel spines across an empty normal row.
            # Keep the originally observed tracks if that happens.
            if len(_runs(previous.any(axis=1))) > 1:
                continue
            extra = short_runs[region] & ridge & ~previous.astype(bool)
            if not extra.any() and previous.any(axis=0).all():
                continue
        result[region][ridge] = 1
    return result


def physical_axes(mask, threshold=64):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError('axis_mask_requires_uint8_2d')
    binary = (mask >= threshold).astype(np.uint8)
    inventory = []
    for dimension, plane in [('x', binary), ('y', binary.T.copy())]:
        length = max(9, round(plane.shape[1] * .12))
        length += (length % 2 == 0)  # symmetric anchor: even kernels shift endpoints by one pixel
        kernel = np.ones((1, length), np.uint8)
        opened = cv2.morphologyEx(plane, cv2.MORPH_OPEN, kernel)
        if dimension == 'y':
            opened = _vertical_search(plane, opened, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
        for i in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[i]]
            if w < length or h > max(5, round(plane.shape[0] * .02)):
                continue
            yy, xx = np.nonzero(labels == i)
            observed_y = yy[plane[yy, xx] != 0]
            low, high = y, y+h
            if not observed_y.size:
                # A search line can lie between two alternating raw columns.
                # Recover its normal from the original one-pixel neighborhood.
                low, high = max(0, low-1), min(plane.shape[0], high+1)
                observed_y = np.nonzero(plane[low:high, x:x+w])[0] + low
                if not observed_y.size:
                    continue
            inventory.append(dict(physical_axis_id=f'{dimension}-{len(inventory)}', dimension=dimension,
                normal=float(np.mean(observed_y)), normal_band=[low,high], span=[int(xx.min()),int(xx.max())],
                source='derived_from_whole_axis_tick_mask', method=VERSION))
    # Thresholded spines can contain tiny holes or parallel pixel bands. Keep
    # their measured fragments, but bind one physical axis rather than choosing
    # an arbitrary connected component at the same side of the panel.
    groups=[]
    for fragment in inventory:
        merged=dict(fragment,fragments=[dict(fragment)])
        again=True
        while again:
            again=False
            for group in list(groups):
                pieces=merged['fragments']+group['fragments']
                normals=[p['normal'] for p in pieces]
                span_gap=max(merged['span'][0],group['span'][0])-min(merged['span'][1],group['span'][1])-1
                if (group['dimension']==merged['dimension'] and max(normals)-min(normals)<=2
                        and span_gap<=4):
                    groups.remove(group);again=True
                    weights=[p['span'][1]-p['span'][0]+1 for p in pieces]
                    merged.update(fragments=pieces,normal=float(np.average(normals,weights=weights)),
                        normal_band=[min(p['normal_band'][0] for p in pieces),max(p['normal_band'][1] for p in pieces)],
                        span=[min(p['span'][0] for p in pieces),max(p['span'][1] for p in pieces)])
        groups.append(merged)
    for n,group in enumerate(groups):group['physical_axis_id']=f"{group['dimension']}-{n}"
    return groups


def _crossing_arms(physical, perpendicular, radius):
    """Ranges along this axis where a stub lies along a crossing spine."""
    low, high = physical['normal_band']
    arms = {-1: [], 1: []}
    for spine in perpendicular:
        start, end = spine['span']
        if start > high or end < low - 1:
            continue
        # A short outward stroke at a genuine endpoint remains tick evidence.
        # Only remove support pointing along a demonstrated long spine arm.
        if low - start > radius:
            arms[-1].append(spine['normal_band'])
        if end - high + 1 > radius:
            arms[1].append(spine['normal_band'])
    return arms


def _independent_tick_support(plane, low, high, radius, threshold):
    # Scan the spine's normal band across the canvas. A broken horizontal
    # spine can survive only at one end even though its tick head is complete.
    start = max(0, low-radius)
    stripe = (plane[start:high+radius] >= threshold).astype(np.uint8)
    # Directional opening separates the arms of crossings before grouping.
    # Elongation extends each directional stroke four pixels at each end.
    core = cv2.morphologyEx(stripe, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    support = np.zeros(plane.shape[1], dtype=float)
    tolerance = max(2, round(min(plane.shape)*.008))
    for idx in range(1, count):
        x, y, w, h, _ = stats[idx]
        if h <= w or y+start > high-1+tolerance or y+start+h-1 < low-tolerance:
            continue
        columns = (labels[y:y+h, x:x+w] == idx).sum(axis=0)
        # A shorter lateral arm at a crossing must not pull the anchor away
        # from the longest observed perpendicular stroke.
        columns[columns < .65*max(columns)] = 0
        support[x:x+w] = np.maximum(support[x:x+w], columns)
    return support


def _combined_tick_support(plane, physical, perpendicular, radius):
    low, high = physical['normal_band']
    start, end = physical['span']
    support = np.zeros(plane.shape[1], dtype=float)
    arms = _crossing_arms(physical, perpendicular, radius)
    rejected = []
    for x in range(start, end+1):
        lengths = []
        for origin, direction in ((low-1,-1),(high,1)):
            count = 0
            y = origin
            while 0 <= y < plane.shape[0] and plane[y,x] and count <= radius:
                count += 1;y += direction
            # Long perpendicular spines are not tick stubs.
            if MIN_TICK_SUPPORT <= count <= radius:
                if any(a <= x < b for a, b in arms[direction]):
                    rejected.append([x, direction, count])
                else:
                    lengths.append(count)
        if lengths:
            support[x] = max(lengths)
    return support, rejected


def _support_slots(support):
    positions,stub_lengths = [],[]
    occupied=support>0
    # A hollow/damaged rasterized stroke may have two edges separated by one
    # blank pixel. Consolidate that pixel-scale gap before counting tick slots;
    # its coordinate still comes only from the observed support weights.
    joined=occupied.copy()
    joined[1:-1] |= occupied[:-2] & occupied[2:]
    for a,b in _runs(joined):
        if b-a <= max(6, round(len(support) * .015)):
            positions.append(float(np.average(np.arange(a,b), weights=support[a:b])))
            stub_lengths.append(float(support[a:b].max()))
    return positions, stub_lengths


def tick_slots(mask, axis, physical, *, threshold=64, perpendicular=(), for_tick_review=False, tick_mask=None):
    base = dict(axis_id=axis['axis_id'], method=VERSION,
                image_source='ISeg.axis_tick_whole', evidence_kind='derived_geometry',
                physical_axis_id=physical.get('physical_axis_id'), positions=[],
                spine_fragments=physical.get('fragments',[]),
                collinear_pieces=physical.get('collinear_pieces'),collinear_gaps=physical.get('collinear_gaps'))
    def held(reason, **kwargs):
        return dict(base, status='held', reason=reason, **kwargs)
    dim, side = axis.get('dimension'), axis.get('side')
    if (dim == 'x' and side not in ('top','bottom')) or (dim == 'y' and side not in ('left','right')):
        return held('axis_dimension_side_conflict')
    plane = np.asarray(mask) >= threshold
    if dim == 'y':
        plane = plane.T
    low, high = physical['normal_band'];start,end = physical['span']
    radius = max(4, round(min(plane.shape) * .035))
    if tick_mask is not None:
        tick_plane = np.asarray(tick_mask)
        if tick_plane.shape != np.shape(mask):
            raise ValueError('independent_tick_canvas_mismatch')
        if dim == 'y':
            tick_plane = tick_plane.T
        support = _independent_tick_support(tick_plane, low, high, radius, threshold)
        rejected = []
        base.update(image_source='ISeg.axis_tick.parts.tick', tick_localization='extended_independent_tick_mask',
                    tick_scan_span=[0, plane.shape[1]-1])
    else:
        support, rejected = _combined_tick_support(plane, physical, perpendicular, radius)
    positions, stub_lengths = _support_slots(support)
    audit = axis.get('tick_audit')
    reviewing = for_tick_review or audit is not None
    if tick_mask is not None and reviewing:
        independent = list(positions)
        sources = ['extended_independent_tick_mask'] * len(positions)
        if len(independent) < 2 and 'tick_labels' in axis:
            # Use only observed protrusions on this spine. Their slot IDs go
            # through the same VLM review as independent predictions. Deduplicate
            # neighbouring pixels against the more specific independent head.
            whole, rejected = _combined_tick_support(plane, physical, perpendicular, radius)
            combined_positions, combined_lengths = _support_slots(whole)
            for position, length in zip(combined_positions, combined_lengths):
                if any(abs(position-original) <= 2 for original in independent):
                    continue
                positions.append(position)
                stub_lengths.append(length)
                sources.append('combined_mask_spine_protrusion')
            if len(positions) > len(independent):
                order = sorted(range(len(positions)),key=positions.__getitem__)
                positions = [positions[i] for i in order]
                stub_lengths = [stub_lengths[i] for i in order]
                sources = [sources[i] for i in order]
                base.update(image_source='ISeg.axis_tick_whole+ISeg.axis_tick.parts.tick',
                            tick_localization='independent_ticks_with_reviewed_spine_candidates')
        base.update(tick_slot_sources=sources, independent_tick_count=len(independent))
    all_positions=list(positions)
    major_policy='single_observed_length_population'
    lengths=np.asarray(stub_lengths)
    # Infer a distinct longer-stub population from geometry alone, before
    # consulting VLM inventory. Never choose top-k to fit a text count.
    if reviewing:
        major_policy = 'all_measured_slots_for_vlm_review'
    elif len(lengths)>=3:
        levels=sorted(set(stub_lengths))
        gaps=[(levels[i+1]-levels[i],i) for i in range(len(levels)-1)]
        distinct=[i for gap,i in gaps if gap>=2 and levels[i+1]>=1.5*levels[i]
                  and levels[i]-levels[0]<=1 and levels[-1]-levels[i+1]<=1]
        if len(distinct)==1:
            split=levels[distinct[0]+1]
            major=lengths>=split
            major_indices=np.flatnonzero(major)
            between=np.diff(major_indices)-1
            # A damaged/shorter major tick is not a minor-tick population.
            # Require repeated subdivisions between at least three long ticks,
            # independently of VLM text count or numeric labels (including log axes).
            repeated=(len(major_indices)>=3 and len(between)>=2
                      and int(between[0])>=1 and bool(np.all(between==between[0])))
            if repeated:
                positions=[p for p,keep in zip(all_positions,major) if keep]
                major_policy='distinct_longer_stub_population'
    base.update(all_tick_positions=all_positions,tick_stub_lengths=stub_lengths,
                crossing_arm_support_rejected=rejected,
                minimum_tick_support=MIN_TICK_SUPPORT,
                thin_tick_slot_count=sum(1 for length in stub_lengths if length <= MIN_TICK_SUPPORT),
                label_slot_policy=major_policy,positions=positions, spine_position=physical['normal'], spine_span=[start,end],
                tick_count_measured=len(all_positions),major_slot_count=len(positions), text_slot_count=len(axis.get('tick_labels',[])))
    if reviewing:
        if audit is not None and audit['status'] != 'reviewed':
            return dict(base,status='held',reason='axis_tick_review_failed')
        if not positions:
            return dict(base,status='held',reason='no_predicted_tick_slots')
        return dict(base,status='bound',reason=None)
    if not axis.get('sequence_complete',False):
        return dict(base,status='held',reason='incomplete_text_slot_inventory')
    if not positions or len(positions) != len(axis.get('tick_labels',[])):
        return dict(base,status='held',reason='axis_mask_tick_text_inventory_mismatch')
    return dict(base,status='bound',reason=None)


def _collinear_union(pieces):
    """Union of the collinear pieces that one declared axis is allowed to scan.

    The union is evidence for a single declared axis only: it is never written
    back into the physical inventory, and the gaps it bridges are recorded so a
    downstream reader can see exactly what was joined.
    """
    if len(pieces) == 1:
        return pieces[0], list(pieces)
    pieces = sorted(pieces, key=lambda p: p['span'][0])
    weights = [p['span'][1]-p['span'][0]+1 for p in pieces]
    union = dict(pieces[0])
    union.update(physical_axis_id='+'.join(p['physical_axis_id'] for p in pieces),
        normal=float(np.average([p['normal'] for p in pieces], weights=weights)),
        normal_band=[min(p['normal_band'][0] for p in pieces), max(p['normal_band'][1] for p in pieces)],
        span=[min(p['span'][0] for p in pieces), max(p['span'][1] for p in pieces)],
        fragments=[dict(f) for p in pieces for f in p['fragments']],
        collinear_pieces=[p['physical_axis_id'] for p in pieces],
        collinear_gaps=[int(pieces[i+1]['span'][0]-pieces[i]['span'][1]-1) for i in range(len(pieces)-1)])
    return union, pieces


def _fragmented_frame_edge(mask, axis, opposite, perpendicular):
    """Identify a fragmented frame edge opposite the only detected side.

    A perpendicular spine must physically reach the opposite edge. At its
    other endpoint, recover only long, narrow, collinear pixels spread across
    the frame height/width. The perpendicular extent alone cannot create a
    spine or any tick.
    """
    if not perpendicular or 'tick_labels' not in axis:
        return None
    plane = np.asarray(mask) if axis['dimension']=='x' else np.asarray(mask).T
    rail = max(perpendicular, key=lambda p:p['span'][1]-p['span'][0])
    near, far = rail['span'] if axis['side'] in ('left','top') else reversed(rail['span'])
    if abs(near-far) < .40*plane.shape[0] or abs(opposite['normal']-far)>max(3,.015*abs(near-far)):
        return None
    start,end=opposite['span']
    if end-start < .35*plane.shape[1]:
        return None
    # Search only a few pixels around the measured crossing. Opening along the
    # spine removes ticks and transverse lines from the directional evidence.
    left=max(0,near-4);right=min(plane.shape[0],near+5)
    strip=np.ascontiguousarray(plane[left:right,start:end+1]>=64,dtype=np.uint8)
    length=max(7,2*round((end-start)*.008)+1)
    opened=cv2.morphologyEx(strip,cv2.MORPH_OPEN,np.ones((1,length),np.uint8),
                            borderType=cv2.BORDER_CONSTANT,borderValue=0)
    row_counts=opened.sum(axis=1)
    peak=int(np.argmax(row_counts))
    row_band=(row_counts>=.15*strip.shape[1]) & (np.abs(np.arange(len(row_counts))-peak)<=2)
    bands=[(int(a),int(b)) for a,b in _runs(row_band) if a<=peak<b]
    if not bands:
        return None
    lo,hi=bands[0]
    along=opened[lo:hi].any(axis=0)
    if min(np.mean(part) for part in np.array_split(along,3))<.4:
        return None
    # A broad predicted blob or two parallel tracks cannot define a thin rail.
    if np.any(np.delete(row_counts,np.arange(lo,hi)) >= .15*strip.shape[1]) or hi-lo>3:
        return None
    normal=float(np.average(np.arange(lo+left,hi+left),weights=row_counts[lo:hi]))
    fragments=[]
    for a,b in _runs(along):
        fragments.append(dict(normal=normal,span=[int(start+a),int(start+b-1)]))
    if not fragments:
        return None
    return dict(physical_axis_id=f"{axis['dimension']}-edge-{round(normal)}",
                dimension=axis['dimension'],normal=normal,normal_band=[left+lo,left+hi],
                span=[fragments[0]['span'][0],fragments[-1]['span'][1]],fragments=fragments,
                recovery=dict(method='collinear_frame_edge_at_perpendicular_endpoint',
                              perpendicular_axis_id=rail['physical_axis_id'],
                              opposite_axis_id=opposite['physical_axis_id'],
                              observed_longitudinal_pixels=int(np.count_nonzero(along)),
                              normal_band=[left+lo,left+hi]))


def _review_short_ticks(axis, marks, for_review):
    audit = axis.get('tick_audit')
    reviewed = audit is not None and audit['status'] == 'reviewed'
    ready = reviewed or (for_review and audit is None)
    return dict(axis_id=axis['axis_id'], method=VERSION, physical_axis_id=None,
                evidence_kind='derived_geometry', image_source='ISeg.axis_tick.original',
                tick_localization='short_ticks_without_spine', normal_source='common_observed_cross_section',
                status='bound' if ready else 'held',
                reason=None if ready else 'independent_ticks_require_slot_review',
                tick_slot_sources=['original_short_tick'] * len(marks['positions']), **marks)


def _gutter_evidence(axis, gutter, for_review, *, base_native=None):
    audit = axis.get('tick_audit')
    reviewed = audit is not None and audit['status'] == 'reviewed'
    ready = reviewed or (for_review and audit is None)
    g_pos = [float(p) for p in gutter['positions']]
    g_src = list(gutter.get('slot_sources') or ['wp1_gutter_tick_peak'] * len(g_pos))
    if base_native is not None and base_native.get('positions'):
        native_pos = [float(p) for p in base_native['positions']]
        native_src = list(base_native.get('tick_slot_sources') or ['extended_independent_tick_mask'] * len(native_pos))
        merged = list(zip(native_pos, native_src))
        for pos, src in zip(g_pos, g_src):
            if all(abs(pos - existing) > 5.0 for existing, _ in merged):
                merged.append((pos, src))
        merged.sort(key=lambda item: item[0])
        positions = [p for p, _ in merged]
        sources = [s for _, s in merged]
        normal = float(base_native.get('reference_normal', base_native.get('spine_position', gutter['reference_normal'])))
        if abs(normal - float(gutter['reference_normal'])) > 15.0:
            normal = float(gutter['reference_normal'])
        result = dict(base_native)
        result.update(
            image_source='ISeg.axis_tick+wp1_gutter',
            tick_localization='native_ticks_supplemented_with_wp1_gutter',
            positions=positions,
            all_tick_positions=positions,
            tick_slot_sources=sources,
            reference_normal=normal,
            plot_edge=float(gutter['plot_edge']),
            opposite_edge=float(gutter['opposite_edge']),
            tick_count_measured=len(positions),
            major_slot_count=len(positions),
            status='bound' if ready else 'held',
            reason=None if ready else ('axis_tick_review_failed' if audit is not None else 'independent_ticks_require_slot_review'),
        )
        return result
    return dict(
        axis_id=axis['axis_id'],
        method=VERSION,
        physical_axis_id=None,
        evidence_kind='derived_geometry',
        image_source='ISeg.route_c_wp1_gutter_tick_peaks',
        tick_localization='wp1_gutter_ink_band_and_tick_peaks',
        normal_source='wp1_plot_edge_or_spine',
        reference_normal=float(gutter['reference_normal']),
        plot_edge=float(gutter['plot_edge']),
        opposite_edge=float(gutter['opposite_edge']),
        positions=g_pos,
        all_tick_positions=g_pos,
        tick_slot_sources=g_src,
        tick_count_measured=len(g_pos),
        major_slot_count=len(g_pos),
        text_slot_count=len(axis.get('tick_labels', [])),
        status='bound' if ready else 'held',
        reason=None if ready else ('axis_tick_review_failed' if audit is not None else 'independent_ticks_require_slot_review'),
    )


def _virtual_plot_edge_spine(shape, dim, side, plot_xyxy):
    """Derive an auditable virtual spine at the ISeg plot_area boundary for frameless charts."""
    if plot_xyxy is None or len(plot_xyxy) != 4:
        return None
    x0, y0, x1, y1 = [float(v) for v in plot_xyxy]
    h, w = int(shape[0]), int(shape[1])
    if x1 - x0 < 8.0 or y1 - y0 < 8.0:
        return None
    if dim == 'x' and side in ('bottom', 'top'):
        normal = y1 if side == 'bottom' else y0
        n_lim, a_lim = h, w
        span = [max(0, int(round(x0))), min(a_lim - 1, int(round(x1)))]
    elif dim == 'y' and side in ('left', 'right'):
        normal = x0 if side == 'left' else x1
        n_lim, a_lim = w, h
        span = [max(0, int(round(y0))), min(a_lim - 1, int(round(y1)))]
    else:
        return None
    n_idx = max(0, min(n_lim - 1, int(round(normal))))
    return dict(
        physical_axis_id=f'{dim}-plot-edge-{side}',
        dimension=dim,
        normal=float(normal),
        normal_band=[max(0, n_idx - 2), min(n_lim, n_idx + 3)],
        span=span,
        fragments=[],
        source='derived_plot_area_virtual_spine.v1',
        method=VERSION,
    )


def bind_axes(mask, axes, inventory=None, *, for_tick_review=False, tick_mask=None, short_tick_sides=None,
              gutter_tick_sides=None, plot_xyxy=None):
    if not inventory or any(p.get('method', VERSION) != VERSION for p in inventory):
        inventory = physical_axes(mask)
    results, used = {}, set()
    for axis in axes:
        aid = axis['axis_id'];dim=axis.get('dimension');side=axis.get('side')
        candidates = [p for p in inventory if p['dimension'] == dim]
        duplicate = sum(a.get('dimension') == dim and a.get('side') == side for a in axes) > 1
        reviewing = for_tick_review or (axis.get('tick_audit') is not None)
        gutter = (gutter_tick_sides or {}).get(side)
        marks = (short_tick_sides or {}).get(side)
        if marks and not duplicate and (dim, side) in {('x','top'),('x','bottom'),('y','left'),('y','right')}:
            # A rail on the opposite edge cannot certify the declared side.
            if all(abs(p['normal'] - marks['plot_edge']) > abs(p['normal'] - marks['opposite_edge'])
                   for p in candidates):
                results[aid] = _review_short_ticks(axis, marks, for_tick_review)
                if reviewing and gutter:
                    native_pos = results[aid].get('positions', [])
                    alo, ahi = gutter.get('plot_along_span', [gutter['positions'][0], gutter['positions'][-1]])
                    plot_span = max(1.0, abs(float(ahi) - float(alo)))
                    native_span = (native_pos[-1] - native_pos[0]) if len(native_pos) >= 2 else 0.0
                    if len(native_pos) < 2 or native_span < 0.65 * plot_span or len(native_pos) < len(gutter['positions']):
                        results[aid] = _gutter_evidence(axis, gutter, for_tick_review, base_native=results[aid])
                continue
        if not candidates or duplicate:
            if reviewing and not duplicate and (dim, side) in {('x','top'),('x','bottom'),('y','left'),('y','right')}:
                virtual = _virtual_plot_edge_spine(np.shape(mask), dim, side, plot_xyxy)
                if virtual is not None:
                    perpendicular = [p for p in inventory if p['dimension'] != dim]
                    v_res = tick_slots(mask, axis, virtual, perpendicular=perpendicular,
                                       for_tick_review=for_tick_review, tick_mask=tick_mask)
                    if gutter:
                        v_pos = v_res.get('positions', [])
                        alo, ahi = gutter.get('plot_along_span', [gutter['positions'][0], gutter['positions'][-1]])
                        plot_span = max(1.0, abs(float(ahi) - float(alo)))
                        v_span = (v_pos[-1] - v_pos[0]) if len(v_pos) >= 2 else 0.0
                        if len(v_pos) < 2 or v_span < 0.65 * plot_span or len(v_pos) < len(gutter['positions']):
                            v_res = _gutter_evidence(axis, gutter, for_tick_review, base_native=v_res if v_pos else None)
                    if len(v_res.get('positions', [])) >= 2:
                        v_res['normal_source'] = v_res.get('normal_source') or 'derived_plot_area_virtual_spine.v1'
                        v_res['spine_recovery'] = dict(method='derived_plot_area_virtual_spine.v1',
                                                       plot_xyxy=[float(v) for v in plot_xyxy],
                                                       virtual_normal=virtual['normal'])
                        results[aid] = v_res
                        continue
                if gutter:
                    results[aid] = _gutter_evidence(axis, gutter, for_tick_review)
                    continue
            results[aid] = dict(status='held',reason='axis_mask_physical_axis_ambiguous' if duplicate else 'axis_mask_spine_missing',
                                positions=[],method=VERSION,evidence_kind='derived_geometry')
            continue
        candidates.sort(key=lambda p:(p['normal'],p['span'][0]))
        extreme = candidates[0] if side in ('top','left') else candidates[-1]
        # Every piece of the same rasterized line on the declared side belongs to
        # this axis; choosing one by sort order would scan an arbitrary fragment.
        line = [p for p in candidates if abs(p['normal']-extreme['normal']) <= COLLINEAR_NORMAL_TOLERANCE]
        candidate, pieces = _collinear_union(line)
        perpendicular = [p for p in inventory if p['dimension'] != dim]
        recovered = _fragmented_frame_edge(mask,axis,candidate,perpendicular)
        if recovered is not None:
            candidate, pieces = recovered, [recovered]
        elif reviewing and not duplicate and plot_xyxy is not None and (dim, side) in {('x','top'),('x','bottom'),('y','left'),('y','right')}:
            virtual = _virtual_plot_edge_spine(np.shape(mask), dim, side, plot_xyxy)
            opp_side = {'top': 'bottom', 'bottom': 'top', 'left': 'right', 'right': 'left'}[side]
            opp_virtual = _virtual_plot_edge_spine(np.shape(mask), dim, opp_side, plot_xyxy)
            if (virtual is not None and opp_virtual is not None
                    and abs(candidate['normal'] - virtual['normal']) > abs(candidate['normal'] - opp_virtual['normal']) + 4.0):
                v_res = tick_slots(mask, axis, virtual, perpendicular=perpendicular,
                                   for_tick_review=for_tick_review, tick_mask=tick_mask)
                if gutter:
                    v_pos = v_res.get('positions', [])
                    alo, ahi = gutter.get('plot_along_span', [gutter['positions'][0], gutter['positions'][-1]])
                    plot_span = max(1.0, abs(float(ahi) - float(alo)))
                    v_span = (v_pos[-1] - v_pos[0]) if len(v_pos) >= 2 else 0.0
                    if len(v_pos) < 2 or v_span < 0.65 * plot_span or len(v_pos) < len(gutter['positions']):
                        v_res = _gutter_evidence(axis, gutter, for_tick_review, base_native=v_res if v_pos else None)
                if len(v_res.get('positions', [])) >= 2:
                    v_res['normal_source'] = v_res.get('normal_source') or 'derived_plot_area_virtual_spine.v1'
                    v_res['spine_recovery'] = dict(method='derived_plot_area_virtual_spine_opposite_guard.v1',
                                                   plot_xyxy=[float(v) for v in plot_xyxy],
                                                   virtual_normal=virtual['normal'])
                    results[aid] = v_res
                    continue
        if any(p['physical_axis_id'] in used for p in pieces):
            results[aid] = dict(status='held',reason='axis_mask_physical_axis_reused',positions=[],method=VERSION,evidence_kind='derived_geometry')
            continue
        used.update(p['physical_axis_id'] for p in pieces)
        results[aid] = tick_slots(mask,axis,candidate,perpendicular=perpendicular,for_tick_review=for_tick_review,tick_mask=tick_mask)
        if recovered is not None:
            results[aid]['spine_recovery'] = recovered['recovery']
        if reviewing and gutter and not duplicate and (dim, side) in {('x','top'),('x','bottom'),('y','left'),('y','right')}:
            native_pos = results[aid].get('positions', [])
            alo, ahi = gutter.get('plot_along_span', [gutter['positions'][0], gutter['positions'][-1]])
            plot_span = max(1.0, abs(float(ahi) - float(alo)))
            native_span = (native_pos[-1] - native_pos[0]) if len(native_pos) >= 2 else 0.0
            if len(native_pos) < 2 or native_span < 0.65 * plot_span or len(native_pos) < len(gutter['positions']):
                results[aid] = _gutter_evidence(axis, gutter, for_tick_review, base_native=results[aid])
    return results
