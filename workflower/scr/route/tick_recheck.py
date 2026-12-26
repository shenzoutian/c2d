"""Route visually read numeric anchors at their measured mask positions."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import math

import numpy as np

from scr.cv_measure.calibration.numeric import annotation_transform, number


def select_numeric_anchors(axis, audit):
    """Choose a distinct pair by visual confidence, peer agreement, then pixel span."""
    from scr.cv_measure.calibration.numeric import MAX_NORMALIZED_TICK_RESIDUAL

    if axis['scale_type'] not in ('linear', 'log') or audit['status'] != 'reviewed':
        return audit, None

    scores = {'high': 2, 'medium': 1}
    slots = audit['slots']
    reasons = {}
    readings = {}
    by_value = defaultdict(list)
    transform, _ = annotation_transform(axis)
    for i, slot in enumerate(slots):
        if slot['status'] != 'anchor':
            continue
        if slot.get('confidence') not in scores:
            reasons[i] = 'no_usable_visual_confidence'
            continue
        value = number(slot['text'])
        if value is None:
            reasons[i] = 'unreadable_numeric_anchor'
            continue
        if transform is not None:
            multiplier, offset = transform
            value = value * multiplier + offset
        if not math.isfinite(value) or (axis['scale_type'] == 'log' and transform is not None and value <= 0):
            reasons[i] = 'value_outside_axis_domain'
            continue
        if axis['scale_type'] == 'log' and transform is not None:
            value = math.log10(value)
        readings[i] = value
        by_value[value].append(i)

    candidates = []
    for group in by_value.values():
        best = max(scores[slots[i]['confidence']] for i in group)
        strongest = [i for i in group if scores[slots[i]['confidence']] == best]
        winner = strongest[0] if len(strongest) == 1 else None
        for i in group:
            if i == winner:
                candidates.append(i)
            else:
                reasons[i] = 'duplicate_value_lower_confidence' if winner is not None else 'ambiguous_duplicate_value'

    def pair_rank(pair):
        left, right = pair
        x, y = slots[left]['position'], readings[left]
        dx, dy = slots[right]['position'] - x, readings[right] - y
        confidence = sorted((scores[slots[i]['confidence']] for i in pair))
        # Compare observed peers in normalized axis units. This also works
        # for inverted and log axes and never creates a value for another slot.
        agreement = [slots[i]['confidence'] for i in candidates
                     if abs((slots[i]['position'] - x) / dx - (readings[i] - y) / dy)
                     <= MAX_NORMALIZED_TICK_RESIDUAL]
        return (*confidence, agreement.count('high'), len(agreement), abs(dx))

    selected = sorted(candidates)
    if len(selected) > 2:
        selected = list(max(combinations(selected, 2), key=pair_rank))
    routed = deepcopy(audit)
    for i, slot in enumerate(routed['slots']):
        if slot['status'] == 'anchor' and i not in selected:
            reason = reasons.setdefault(i, 'outside_selected_pair')
            status = 'unused' if reason == 'outside_selected_pair' else 'uncertain'
            slot.update(status=status, text='nan', source_index=None)
    receipt = dict(method='visual_confidence_then_agreement_then_pixel_span',
        selected_slot_ids=[f'slot_{i}' for i in selected],
        candidates={f'slot_{i}':s for i,s in enumerate(slots) if s['status']=='anchor'},
        discarded_slots={f'slot_{i}':reason for i,reason in sorted(reasons.items())})
    return routed, receipt


def recheck_slots(axis, audit):
    if audit['status'] != 'reviewed' or axis['scale_type'] not in ('linear', 'log'):
        return None
    slots = audit['slots']
    anchors = [i for i, s in enumerate(slots) if s['status'] == 'anchor']
    labels = audit['original_labels']
    if len(anchors) < 4 or any(number(v) is None for v in labels):
        return None
    indices = [slots[i]['source_index'] for i in anchors]
    if None in indices or indices != list(range(indices[0], indices[0] + len(indices))):
        return None
    if anchors != list(range(anchors[0], anchors[-1] + 1)):
        return None
    # One regular edge slot was discarded while the opposite printed end was
    # never assigned. This is also possible on a correct axis; test visually.
    front = anchors[0] == 1 and anchors[-1] == len(slots) - 1 and indices[0] == 0 and indices[-1] < len(labels)-1
    back = anchors[-1] == len(slots)-2 and anchors[0] == 0 and indices[-1] == len(labels)-1 and indices[0] > 0
    if not (front or back):
        return None
    steps = np.diff([s['position'] for s in slots])
    if steps.min() <= 0 or steps.max() > 1.25 * steps.min():
        return None
    # Nonsequential card order, no original text, indices or axis extent on
    # the wire. Each enlarged card shows the actual pixels of one measured slot.
    return [anchors[-1], anchors[0], anchors[len(anchors)//2]], 1 if front else -1


def apply_readings(audit, ids, shift, readings):
    labels = [number(v) for v in audit['original_labels']]
    original = audit['slots']
    confirmed = {}
    for key, i in zip(('A', 'B', 'C'), ids):
        reading = readings[key]
        text = reading['text']
        if text is None or reading['confidence'] not in ('high', 'medium'):
            continue
        value = number(text)
        if value is None or labels.count(value) != 1:
            return audit, 'unresolved_independent_reading'
        index = labels.index(value)
        if index != original[i]['source_index'] + shift:
            return audit, 'independent_reading_does_not_confirm_shift'
        confirmed[i] = dict(position=original[i]['position'], status='anchor', text=text, source_index=index,
                            confidence=reading['confidence'])
    if len(confirmed) < 2:
        return audit, 'insufficient_independent_readings'
    span = max(original[i]['position'] for i in ids) - min(original[i]['position'] for i in ids)
    support = [slot['position'] for slot in confirmed.values()]
    if max(support) - min(support) < .45 * span:
        return audit, 'independent_readings_too_close'
    routed = deepcopy(audit)
    for i, slot in enumerate(routed['slots']):
        if i in confirmed:
            routed['slots'][i] = confirmed[i]
        elif slot['status'] == 'anchor':
            slot.update(status='uncertain', text='nan', source_index=None)
    observed = {s['source_index'] for s in confirmed.values()}
    routed['missing_source_indices'] = [i for i in audit['missing_source_indices'] if i not in observed]
    return routed, 'independently_confirmed_shift'


def recover_numeric_anchors_ransac(axis, audit, positions, evidence=None):
    """Strict zero-fake-position WP1 lattice RANSAC recovery when visual audit yields < 2 numeric anchors.

    Every recovered anchor sits on an actually measured physical slot position in ``positions``
    (never an interpolated or uniform fallback coordinate), requires strict monotonicity in
    standard screen reading direction, >= 3 collinear inliers (or exact 2/2 count match),
    and normalized linear/log fit residual <= MAX_NORMALIZED_TICK_RESIDUAL.
    """
    from scr.cv_measure.calibration.numeric import (
        GROWING,
        MAX_NORMALIZED_TICK_RESIDUAL,
        opposes_reading_convention,
    )

    if axis.get('scale_type') not in ('linear', 'log') or len(positions) < 2:
        return audit, None

    # Check whether the existing visual audit already yields >= 2 distinct usable numeric anchors.
    transform, tr_err = annotation_transform(axis)
    if tr_err is not None or transform is None:
        return audit, None
    mult, offset = transform

    def _to_coord(raw_text):
        v = number(raw_text)
        if v is None:
            return None
        v = v * mult + offset
        if not math.isfinite(v):
            return None
        if axis['scale_type'] == 'log':
            if v <= 0:
                return None
            return math.log10(v)
        return v

    if audit.get('status') == 'reviewed':
        usable_vals = set()
        for slot in audit.get('slots', []):
            if slot.get('status') == 'anchor' and slot.get('confidence') in ('high', 'medium'):
                cv = _to_coord(slot.get('text'))
                if cv is not None:
                    usable_vals.add(cv)
        if len(usable_vals) >= 2:
            return audit, None

    orig_labels = list(audit.get('original_labels') or axis.get('tick_labels') or [])
    nums = []
    for idx, txt in enumerate(orig_labels):
        cv = _to_coord(txt)
        if cv is not None:
            nums.append((idx, str(txt), float(cv)))
    if len(nums) < 2:
        return audit, None

    t_vals = np.array([item[2] for item in nums], dtype=np.float64)
    diffs = np.diff(t_vals)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        return audit, None

    dim = axis.get('dimension')
    expected_growing = GROWING.get(dim, {}).get(bool(t_vals[-1] > t_vals[0]))
    if expected_growing is None or opposes_reading_convention(dim, expected_growing):
        return audit, None

    p_arr = np.asarray(positions, dtype=np.float64)
    if np.any(np.diff(p_arr) <= 0):
        return audit, None

    total_pos_span = float(p_arr[-1] - p_arr[0])
    if total_pos_span < 8.0:
        return audit, None
    t_span = float(t_vals[-1] - t_vals[0])
    if abs(t_span) < 1e-12:
        return audit, None

    min_inliers = 2 if (len(nums) == 2 and len(positions) == 2) else 3
    best = None
    left_cands = list(range(min(4, len(nums))))
    right_cands = list(range(max(0, len(nums) - 4), len(nums)))

    for a_i in left_cands:
        va = float(t_vals[a_i])
        for b_i in right_cands:
            if b_i <= a_i:
                continue
            vb = float(t_vals[b_i])
            dv = vb - va
            if abs(dv) < 1e-12:
                continue
            frac = abs(dv) / abs(t_span)
            for p_i in range(len(p_arr)):
                for p_j in range(p_i + 1, len(p_arr)):
                    dp = float(p_arr[p_j] - p_arr[p_i])
                    if dp < 0.45 * frac * total_pos_span or dp > 1.35 * frac * total_pos_span:
                        continue
                    px_pred = float(p_arr[p_i]) + (t_vals - va) * (dp / dv)
                    matched = []
                    used_slots = set()
                    err_sum = 0.0
                    for n_k in range(len(nums)):
                        k_slot = int(np.argmin(np.abs(p_arr - px_pred[n_k])))
                        dist = abs(float(p_arr[k_slot] - px_pred[n_k]))
                        if dist <= 4.0 and k_slot not in used_slots:
                            if matched and k_slot <= matched[-1][1]:
                                continue
                            used_slots.add(k_slot)
                            matched.append((n_k, k_slot, dist))
                            err_sum += dist
                    if len(matched) < min_inliers:
                        continue
                    m_px = np.array([p_arr[s] for _, s, _ in matched], dtype=np.float64)
                    m_tv = np.array([t_vals[n_k] for n_k, _, _ in matched], dtype=np.float64)
                    if float(m_px[-1] - m_px[0]) < 0.45 * total_pos_span or float(np.ptp(m_tv)) <= 0:
                        continue
                    slope, intercept = np.polyfit(m_px, m_tv, 1)
                    if (slope > 0) != (t_span > 0):
                        continue
                    residual = float(np.max(np.abs(slope * m_px + intercept - m_tv)) / np.ptp(m_tv))
                    if residual > MAX_NORMALIZED_TICK_RESIDUAL:
                        continue
                    score = len(matched) * 100.0 - err_sum - residual * 100.0 + 0.02 * float(m_px[-1] - m_px[0])
                    if best is None or score > best[0]:
                        best = (score, matched, residual)

    if best is None:
        return audit, dict(method='wp1_zero_fake_lattice_ransac.v1', decision='no_consensus_match',
                           measured_slot_count=len(positions), numeric_label_count=len(nums))

    _, matched, residual = best
    by_slot = {slot_i: nums[n_k] for n_k, slot_i, _ in matched}
    recovered_slots = []
    used_src_indices = set()
    for s_idx, pos in enumerate(positions):
        if s_idx in by_slot:
            orig_i, txt, _ = by_slot[s_idx]
            used_src_indices.add(orig_i)
            recovered_slots.append(dict(position=float(pos), status='anchor', text=txt,
                                        source_index=orig_i, confidence='medium'))
        else:
            recovered_slots.append(dict(position=float(pos), status='uncertain', text='nan',
                                        source_index=None, confidence='low'))
    missing = [i for i in range(len(orig_labels)) if i not in used_src_indices]
    routed = dict(status='reviewed', original_labels=orig_labels, slots=recovered_slots,
                  missing_source_indices=missing)
    receipt = dict(
        method='wp1_zero_fake_lattice_ransac.v1',
        decision='recovered_on_measured_slots',
        matched_count=len(matched),
        normalized_max_residual=round(residual, 6),
        matched_slots=[dict(slot_id=f'slot_{s}', source_index=nums[n_k][0], text=nums[n_k][1],
                            position=float(p_arr[s]), lattice_error_px=round(d, 3))
                       for n_k, s, d in matched],
    )
    return routed, receipt
