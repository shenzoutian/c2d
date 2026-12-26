"""Read ordered bar categories from distinct groups of observed child masks."""
from collections import defaultdict
import math

import numpy as np

from .numeric import number


def is_bar_categorical_axis(axis: dict) -> bool:
    """True for explicit categorical bar axes or 'unknown'-scale bar axes carrying readable category labels."""
    if not isinstance(axis, dict):
        return False
    stype = axis.get('scale_type')
    if stype == 'categorical':
        return bool(axis.get('sequence_complete'))
    if stype == 'unknown':
        labels = axis.get('tick_labels') or []
        valid_labels = [t for t in labels if isinstance(t, str) and t.strip() and t.strip().casefold() != 'nan']
        if len(valid_labels) >= 2 and (axis.get('sequence_complete') or any(number(t) is None for t in valid_labels)):
            return True
    return False


def _gutter_positions(base, gutter_tick_sides):
    side = base['raw'].get('side')
    g_entry = (gutter_tick_sides or {}).get(side) if side else None
    g_raw = g_entry.get('positions', []) if isinstance(g_entry, dict) else (g_entry or [])
    g_pos = sorted(float(p) for p in g_raw if isinstance(p, (int, float)) and math.isfinite(p))
    return g_pos


def _try_gutter_partial_match(observed, labels, base, gutter_tick_sides):
    """Bind observed bars to exact-count gutter text positions even when some categories have zero-height/missing bars."""
    count = len(labels)
    if count < 2 or len(observed) < 2:
        return None
    g_pos = _gutter_positions(base, gutter_tick_sides)
    if len(g_pos) != count:
        return None
    g_arr = np.asarray(g_pos, dtype=np.float64)
    g_steps = np.diff(g_arr)
    if g_steps.min() < 6.0 or (count > 2 and g_steps.max() > 2.2 * g_steps.min()):
        return None
    matched_slots = set()
    matched_bars = 0
    for center, _parent, _child, _span in observed:
        idx = int(np.argmin(np.abs(g_arr - center)))
        nbrs = [abs(g_arr[idx] - g_arr[j]) for j in (idx - 1, idx + 1) if 0 <= j < count]
        local_step = min(nbrs) if nbrs else float(g_steps[0])
        if abs(center - g_arr[idx]) <= 0.45 * local_step:
            matched_slots.add(idx)
            matched_bars += 1
    min_slots = min(count, max(2, int(math.ceil(0.5 * count))))
    min_bars = max(2, int(math.ceil(0.75 * len(observed))))
    if len(matched_slots) < min_slots or matched_bars < min_bars:
        return None
    return (
        g_arr,
        'gutter_label_positions_partial_match.v1',
        dict(
            gutter_positions=g_pos,
            matched_slot_indices=sorted(matched_slots),
            matched_bar_count=matched_bars,
        ),
    )


def _try_regular_pitch_missing_grid(observed, count):
    """Recover 1-2 strictly interior missing/zero-height bar categories on a uniquely determined regular grid."""
    if count < 4 or len(observed) < 3:
        return None
    # Group bars by parent to estimate base category pitch robustly.
    by_parent = defaultdict(list)
    for center, parent, _child, span in observed:
        by_parent[parent].append((center, span))
    if len(by_parent) == 1:
        # Single-series bar chart: require disjoint spans so each bar is one category cluster.
        if any(observed[i][3][1] > observed[i + 1][3][0] + 0.5 for i in range(len(observed) - 1)):
            return None
        clusters = [np.asarray([row[0]], dtype=np.float64) for row in observed]
    else:
        parent_gaps = []
        for rows in by_parent.values():
            rows.sort(key=lambda r: r[0])
            if len(rows) >= 2:
                parent_gaps.extend(float(b[0] - a[0]) for a, b in zip(rows, rows[1:]) if b[0] > a[0] + 1.0)
        if not parent_gaps:
            return None
        pg = np.sort(np.asarray(parent_gaps, dtype=np.float64))
        p_est = float(np.median(pg[: max(1, (len(pg) + 1) // 2)]))
        if p_est < 6.0:
            return None
        groups = [[observed[0]]]
        for row in observed[1:]:
            prev = groups[-1][-1]
            span_touch = row[3][0] <= prev[3][1] + 0.5
            diff_parent = row[1] != prev[1]
            if (row[0] - prev[0]) < 0.42 * p_est and (diff_parent or span_touch):
                groups[-1].append(row)
            else:
                groups.append([row])
        clusters = [np.asarray([r[0] for r in g], dtype=np.float64) for g in groups]

    k = len(clusters)
    if k < 3 or not (1 <= count - k <= 2):
        return None
    m_obs = np.asarray([(g[0] + g[-1]) / 2.0 for g in clusters], dtype=np.float64)
    gaps = np.diff(m_obs)
    if gaps.min() <= 0:
        return None
    small_gaps = gaps[gaps <= 1.45 * gaps.min()]
    pitch = float(np.median(small_gaps)) if small_gaps.size else float(gaps.min())
    if pitch < 6.0 or max(float(np.ptp(g)) for g in clusters) > 0.55 * pitch:
        return None
    mults = np.rint(gaps / pitch).astype(int)
    if np.any(mults < 1) or int(mults.sum()) + 1 != count:
        return None
    if float(np.max(np.abs(gaps / pitch - mults))) > 0.14:
        return None
    reconstructed = [float(m_obs[0])]
    inferred_missing = []
    for idx, mult in enumerate(mults):
        start, end = float(m_obs[idx]), float(m_obs[idx + 1])
        for step_j in range(1, int(mult) + 1):
            pos = start + (end - start) * (step_j / float(mult))
            if step_j < int(mult):
                inferred_missing.append(len(reconstructed))
            reconstructed.append(pos)
    if len(reconstructed) != count or not inferred_missing:
        return None
    return (
        np.asarray(reconstructed, dtype=np.float64),
        'regular_pitch_missing_bar_grid.v1',
        dict(
            estimated_pitch_px=round(pitch, 3),
            observed_cluster_count=k,
            inferred_missing_slot_indices=inferred_missing,
        ),
    )


def grouped_bar_categories(items, registry, systems, calibrations, *, gutter_tick_sides=None):
    """Index measured bar centres by their bound categorical axis, across parents."""
    axes = defaultdict(list)
    for item in items:
        if item['kind'] != 'bar' or 'component_id' not in item:
            continue
        component = registry[item['component_id']][1]
        orientation = component['orientation']
        if orientation not in ('horizontal', 'vertical'):
            continue
        dimension = 'x' if orientation == 'vertical' else 'y'
        axis_id = systems[item['coordinate_id']].get(f'{dimension}_axis_id')
        axis = calibrations.get(axis_id, {}).get('raw', {})
        if not is_bar_categorical_axis(axis):
            continue
        for child in item['geometry']['children']:
            if child.get('bbox') is None or child.get('orientation_evidence', {}).get('orientation') != orientation:
                continue
            x0, y0, x1, y1 = child['bbox']
            center = (x0 + x1) / 2 if dimension == 'x' else (y0 + y1) / 2
            span = (x0, x1) if dimension == 'x' else (y0, y1)
            axes[axis_id].append((center, item['group_id'], child['child_id'], span))

    result = {}
    for axis_id, observed in axes.items():
        base = calibrations[axis_id]
        labels = base['raw']['tick_labels']
        count = len(labels)
        if (count < 2 or not observed
                or any(not isinstance(label, str) or not label.strip() or label.strip().casefold() == 'nan' for label in labels)):
            continue
        observed.sort()
        middle = None
        method = 'ordered_bar_mask_groups.v1'
        extra = {}

        if len(observed) >= count:
            centers = np.asarray([row[0] for row in observed])
            # The (N-1) largest empty intervals must uniquely separate N compact
            # groups. A tie at the cut cannot establish a category boundary.
            cuts = np.sort(np.argsort(np.diff(centers))[-(count - 1):] + 1)
            clusters = np.split(centers, cuts)
            separating = min(b[0] - a[-1] for a, b in zip(clusters, clusters[1:]))
            internal = max((np.diff(g).max() for g in clusters if len(g) > 1), default=0.)
            if separating >= max(2., 1.2 * internal):
                cand_middle = np.asarray([(g[0] + g[-1]) / 2 for g in clusters])
                steps = np.diff(cand_middle)
                if steps.min() > 0:
                    regular_ok = (steps.max() <= 1.3 * steps.min()) and (max(np.ptp(g) for g in clusters) <= .55 * steps.min())
                    if regular_ok:
                        middle = cand_middle
                    else:
                        disjoint_single = (
                            len(observed) == count
                            and all(observed[i][3][1] <= observed[i + 1][3][0] + 0.5 for i in range(count - 1))
                            and steps.max() <= 1.85 * steps.min()
                        )
                        g_pos = _gutter_positions(base, gutter_tick_sides)
                        gutter_ok = False
                        if len(g_pos) == count and steps.max() <= 1.85 * steps.min() and max(np.ptp(g) for g in clusters) <= .65 * steps.min():
                            g_arr = np.asarray(g_pos, dtype=np.float64)
                            if np.all(np.diff(g_arr) > 0) and float(np.max(np.abs(cand_middle - g_arr))) <= 0.45 * float(np.median(steps)):
                                gutter_ok = True
                                method = 'ordered_bar_cluster_gutter_aligned.v2'
                                extra['gutter_positions'] = g_pos
                        if disjoint_single or gutter_ok:
                            middle = cand_middle

        if middle is None:
            partial = _try_gutter_partial_match(observed, labels, base, gutter_tick_sides)
            if partial is not None:
                middle, method, extra = partial
        if middle is None:
            missing_grid = _try_regular_pitch_missing_grid(observed, count)
            if missing_grid is not None:
                middle, method, extra = missing_grid
        if middle is None:
            continue

        steps = np.diff(middle)
        if steps.min() <= 0:
            continue
        reviewed = base.get('slots', [])
        displacement = [abs(s['pixel'] - middle[s['index']]) / np.median(steps)
                        for s in reviewed if 0 <= s['index'] < count]
        shifted = len(displacement) >= 2 and np.median(displacement) > .5
        if len(reviewed) >= count and not shifted:
            continue
        result[axis_id] = dict(axis_id=axis_id, raw=base['raw'], kind='categorical',
            status='valid', reason=None, required=False, method=method, derived=True,
            evidence_reason='reviewed_slots_shifted' if shifted else 'incomplete_reviewed_categories',
            source_parent_ids=sorted({parent for _, parent, _, _ in observed}),
            source_child_ids=[child for _, _, child, _ in observed],
            slots=[dict(index=i, text=label, pixel=float(pixel)) for i, (label, pixel) in enumerate(zip(labels, middle))],
            **extra)
    return result
