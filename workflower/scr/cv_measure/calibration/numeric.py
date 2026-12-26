"""Current semantic-to-pixel calibration; copied from the active F2D v3 implementation."""
import math
import re
import numpy as np

MAX_NORMALIZED_TICK_RESIDUAL = .015


def number(raw):
    if not isinstance(raw,str):return None
    text=raw.replace('\u00a0',' ').replace('\u2009',' ').replace('\u202f',' ').strip()
    for dash in ('−','–','—','﹣','－'):
        text=text.replace(dash,'-')
    text=text.replace('＋','+').replace('×','*').replace('·','*')
    text=re.sub(r'^([+-])\s+',r'\1',text)
    vulgar={'½':0.5,'¼':0.25,'¾':0.75,'⅛':0.125,'⅜':0.375,'⅝':0.625,'⅞':0.875}
    if text in vulgar or (len(text)==2 and text[0] in '+-' and text[1] in vulgar):
        sign=-1. if text.startswith('-') else 1.
        return sign*vulgar[text[-1]]
    sup=str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺','0123456789-+')
    text=re.sub(r'(10|2|[eE])\s*([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)',lambda m:m[1]+'^'+m[2].translate(sup),text)
    simple=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    try:
        if re.fullmatch(simple,text):value=float(text)
        elif text in ('e','+e','-e'):value=(-math.e if text.startswith('-') else math.e)
        elif re.fullmatch(simple+r'\s*%',text):value=float(text.rstrip()[:-1].strip())*.01
        elif re.fullmatch(simple+r'\s*k',text):value=float(text.rstrip()[:-1].strip())*1000.
        elif re.fullmatch(simple+r'\s*M',text):value=float(text.rstrip()[:-1].strip())*1e6
        elif re.fullmatch(simple+r'\s*B',text):value=float(text.rstrip()[:-1].strip())*1e9
        else:
            frac=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)',text)
            if frac:
                denom=float(frac[2])
                if denom==0.:return None
                value=float(frac[1])/denom
            else:
                m_exp=re.fullmatch(r'([+-])?(?:exp\(\s*('+simple+r')\s*\)|e\s*\^\s*([+-]?\d+(?:\.\d+)?))',text)
                if m_exp:
                    sign=-1. if m_exp[1]=='-' else 1.
                    exponent=float(m_exp[2] if m_exp[2] is not None else m_exp[3])
                    value=sign*math.exp(exponent)
                else:
                    m_pow2=re.fullmatch(r'([+-])?2\s*\^\s*([+-]?\d+)',text)
                    if m_pow2:
                        sign=-1. if m_pow2[1]=='-' else 1.
                        value=sign*(2.**int(m_pow2[2]))
                    else:
                        m=re.fullmatch('('+simple+r')?\s*(?:[x*]\s*)?10\s*(?:\^\s*([+-]?\d+)|([+-]\d+))',text)
                        if not m:return None
                        exp=m[2] if m[2] is not None else m[3]
                        value=(float(m[1]) if m[1] else 1.)*10.**int(exp)
        return value if math.isfinite(value) else None
    except (ValueError,OverflowError):return None


def annotation_transform(axis):
    multiplier,offset=1.,0.;seen=set()
    for raw in axis['annotations']:
        if raw is None:return None,'unreadable_axis_annotation'
        text=raw.strip()
        if text in (axis.get('unit_raw'), axis.get('title')):continue
        # A neighbouring inset can contribute an axis title with a unit.
        # Names such as 'Wavelength (nm)' carry no numeric offset or factor.
        if re.fullmatch(r'[^\W\d_]+(?:\s+[^\W\d_]+)*\s+\([a-zA-Zµμ%°./ ]+\)', text):continue
        unwrapped=text[1:-1].strip() if len(text)>=2 and text[0]=='(' and text[-1]==')' else text
        if unwrapped.startswith(('×','x','*')):
            value=number(unwrapped[1:]);kind='multiplier'
        elif re.fullmatch(r'10\s*(?:\^\s*[+-]?\d+|[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+|[+-]\d+)', unwrapped):
            value=number(unwrapped);kind='multiplier'
        elif unwrapped.startswith(('+','-','−')):
            value=number(unwrapped);kind='offset'
        else:return None,'uninterpreted_axis_annotation'
        if value is None or kind in seen:return None,'ambiguous_axis_annotation'
        seen.add(kind)
        if kind=='multiplier':multiplier=value
        else:offset=value
    return (multiplier,offset),None


# Both transcription and measured positions must use ascending screen order.
LABEL_ORDERS={'x':{'left_to_right':False}, 'y':{'top_to_bottom':False}}
# Screen direction in which values grow for a slope of the fitted pixel axis.
GROWING={'x':{True:'right',False:'left'},'y':{True:'down',False:'up'}}
READING_CONVENTION='x_values_increase_rightwards; y_values_increase_upwards'


def declared_labels(axis):
    """Label slots in mandatory screen order, plus a false reversal flag.

    Measured tick positions run in ascending pixel order, which is exactly the
    reading convention for that dimension. Returns (labels, reverse, reason):
    labels are None-preserving and never reordered by value here.
    """
    dimension=axis['dimension']
    reverse=LABEL_ORDERS.get(dimension,{}).get(axis.get('tick_labels_order'))
    if reverse is None:
        return None,None,('tick_label_order_not_observed' if axis.get('tick_labels_order') is None
                          else 'tick_label_order_not_screen_order')
    labels=list(axis['tick_labels'])
    return labels,False,None


def opposes_reading_convention(dimension,facing):
    return (dimension=='x' and facing=='left') or (dimension=='y' and facing=='down')


def calibrate_axis(axis,evidence,*,allow_declared_inverted=False):
    # 'required' is published as an explicit field, not left to a caller-side
    # default: a component depends on every axis it has a calibration for.
    result=dict(axis_id=axis['axis_id'],raw=axis,status='held',required=True,slot_evidence=evidence)
    audit = axis.get('tick_audit')
    if audit is not None:
        slots = audit['slots']
        anchors = [slot for slot in slots if slot['status']=='anchor']
        result.update(anchor_count=len(anchors), ignored_slot_count=len(slots)-len(anchors))
    if evidence['status']!='bound':return dict(result,reason=evidence['reason'])
    positions=evidence.get('positions',[])
    if any(not isinstance(p,(int,float)) or not math.isfinite(p) for p in positions):
        return dict(result,reason='axis_slot_contract_mismatch')
    if any(b <= a for a,b in zip(positions,positions[1:])):
        return dict(result,reason='tick_positions_not_strictly_increasing')
    reviewed_numeric = audit is not None and axis['scale_type'] in ('linear','log')
    reversed_order = False
    if not reviewed_numeric:
        labels,reversed_order,order_reason=declared_labels(axis)
        if order_reason:return dict(result,reason=order_reason,
            direction_evidence=dict(dimension=axis['dimension'],tick_labels_order=axis.get('tick_labels_order'),
                expected=[sorted(LABEL_ORDERS[axis['dimension']])] if axis['dimension'] in LABEL_ORDERS else []))
    if audit is not None:
        if audit['status'] != 'reviewed':
            return dict(result,reason='axis_tick_review_failed')
        if positions != [s['position'] for s in slots]:
            return dict(result,reason='axis_slot_contract_mismatch')
        positions = [s['position'] for s in anchors]
        labels = [s['text'] for s in anchors]
    else:
        if len(positions) != len(labels):
            return dict(result,reason='axis_slot_contract_mismatch')
    if any(t is None for t in labels):return dict(result,reason='unreadable_tick_text')
    if axis['scale_type']=='categorical':
        if not labels:return dict(result,reason='no_reviewed_category_anchors')
        indices = [s['source_index'] for s in anchors] if audit is not None else range(len(labels))
        return dict(result,status='valid',kind='categorical',slot_order='ascending_pixel; declared label order as read',
            slots=[dict(index=i,text=t,pixel=p) for i,t,p in zip(indices,labels,positions)])
    if axis['scale_type'] not in {'linear','log'}:return dict(result,reason='unsupported_or_unknown_scale')
    transform,reason=annotation_transform(axis)
    if reason:return dict(result,reason=reason)
    values=[number(t) for t in labels]
    if any(v is None for v in values):return dict(result,reason='numeric_text_unresolved')
    multiplier,offset=transform
    values=np.array(values)*multiplier+offset
    if axis['scale_type']=='log' and np.any(values<=0):return dict(result,reason='nonpositive_log_tick')
    pixels=np.array(positions)
    if len(pixels)<2 or np.ptp(pixels)<=0 or np.ptp(values)<=0:return dict(result,reason='insufficient_numeric_slots')
    yy=np.log10(values) if axis['scale_type']=='log' else values
    slope,intercept=np.polyfit(pixels,yy,1)
    residual=float(np.max(np.abs(slope*pixels+intercept-yy))/np.ptp(yy))
    if residual > MAX_NORMALIZED_TICK_RESIDUAL:
        # A misread label must not invalidate the other measured anchors. A
        # median pairwise slope gives a GT-independent fit to the consensus.
        left,right=np.triu_indices(len(pixels),1)
        median_slope=np.median((yy[right]-yy[left])/(pixels[right]-pixels[left]))
        median_offset=np.median(yy-median_slope*pixels)
        error=np.abs(yy-(median_slope*pixels+median_offset))
        inliers=error <= MAX_NORMALIZED_TICK_RESIDUAL*np.ptp(yy)
        result['initial_normalized_max_residual']=residual
        if inliers.sum()>=3 and inliers.sum()>len(pixels)/2 and np.ptp(yy[inliers])>0:
            slope,intercept=np.polyfit(pixels[inliers],yy[inliers],1)
            residual=float(np.max(np.abs(slope*pixels[inliers]+intercept-yy[inliers]))/np.ptp(yy[inliers]))
            result.update(fit_method='median_slope_consensus',discarded_anchor_pixels=pixels[~inliers].tolist(),
                          fitted_anchor_pixels=pixels[inliers].tolist())
        else:
            result.update(fit_method='all_anchor_estimate',fit_warning='tick_fit_conflict')
    # Labels are normalised into measured pixel order, so the fitted slope now
    # says which screen direction carries growing values. That direction is the
    # independent reading of the printed axis: the declaration (VLM
    # 'increasing_towards') is cross-checked against it and never used to
    # reorder anything.
    dimension=axis['dimension']
    derived=GROWING[dimension][bool(slope>0)]
    facing=axis.get('increasing_towards')
    expected={'right':1.,'left':-1.,'up':-1.,'down':1.}.get(facing)
    if expected is None and audit is None:
        return dict(result,reason='axis_value_direction_not_observed',
            direction_evidence=dict(dimension=dimension,increasing_towards=facing,
                undecided_between=(['values_increase_upwards','values_increase_downwards']
                    if dimension=='y' else ['values_increase_rightwards','values_increase_leftwards'])))
    # Live runs showed the declared direction tracking the reading direction
    # rather than the value direction (y labels transcribed 0.9 -> 0.3 with a
    # 'down' claim). The printed labels paired with measured slots are the
    # physical evidence, so they decide the sign; the declaration is recorded
    # when it disagrees instead of overriding them or blocking every curve.
    advisory=None
    if expected is not None and facing!=derived:
        advisory=dict(claimed=facing,derived_from_printed_labels=derived,
            note='the declaration disagrees with the printed labels; the labels decide the sign and the disagreement is published')
    # An axis that grows against the usual reading convention is measured without
    # opt-in only when per-slot visual review (tick_audit, not a skipped-VLM fast-path)
    # physically grounds each value at its measured slot card. For unreviewed list
    # transcriptions, a reversed transcription and a genuinely inverted axis produce
    # the same self-consistent pair, so opt-in is required.
    opposes=opposes_reading_convention(dimension,derived)
    unreviewed_slots = audit is None or bool(audit.get('skipped_vlm_tick_audit'))
    if opposes and not allow_declared_inverted and unreviewed_slots:
        return dict(result,reason='declared_inverted_axis_requires_opt_in',residual=residual,
            direction_evidence=dict(dimension=dimension,slope=float(slope),increasing_towards=facing,
                derived_from_printed_labels=derived,tick_labels_order=axis.get('tick_labels_order'),
                advisory_conflict=advisory,enable_with='measure.allow_declared_inverted_axes'))
    direction_source='reviewed_tick_positions_and_values' if reviewed_numeric else (
        'axis_observation.v7; declared_inverted_axis_opt_in' if opposes else 'axis_observation.v7')
    return dict(result,status='valid',kind=axis['scale_type'],slope=float(slope),intercept=float(intercept),
        normalized_max_residual=residual,multiplier=multiplier,offset=offset,
        annotation_application='once_before_fit; never_again_in_mapping',
        axis_direction=dict(increasing_towards=facing,source=direction_source,
            tick_labels_order=axis.get('tick_labels_order'),labels_reversed=reversed_order,
            derived_from_printed_labels=derived,advisory_conflict=advisory,
            opposes_screen_reading_convention=opposes,reading_convention=READING_CONVENTION),
        values=values.tolist())


def map_pixel(calibration,pixel):
    if not calibration or calibration['status']!='valid':return None
    if calibration['kind']=='category_unit':
        slots = calibration['slots']
        # Extend the first/last interval at the ends, as for a linear axis.
        i = next((i for i in range(1,len(slots)) if pixel <= slots[i]['pixel']), len(slots)-1)
        left, right = slots[i-1], slots[i]
        fraction = (pixel-left['pixel'])/(right['pixel']-left['pixel'])
        return left['index'] + fraction*(right['index']-left['index'])
    if calibration['kind']=='categorical':
        slots=calibration['slots'];centres=[s['pixel'] for s in slots]
        if not slots:return None
        i=min(range(len(slots)),key=lambda i:abs(pixel-centres[i]))
        spacing=min([abs(centres[i]-p)/abs(slots[i]['index']-slots[j]['index'])
                     for j,p in enumerate(centres) if j!=i] or [8])
        return slots[i] if abs(pixel-centres[i])<=spacing*.48 else None
    value=calibration['slope']*pixel+calibration['intercept']
    try:
        mapped=10.**value if calibration['kind']=='log' else value
    except OverflowError:return None
    return float(mapped) if math.isfinite(mapped) else None


def _snap_linear_bar_category(calibration, cp, numeric_value):
    """Snap a bar's category pixel on a linear numeric axis to its nearest printed tick slot text."""
    if not calibration or calibration.get('status') != 'valid' or calibration.get('kind') != 'linear':
        return None
    raw = calibration.get('raw') or {}
    audit = raw.get('tick_audit')
    anchors = []
    if isinstance(audit, dict) and audit.get('status') == 'reviewed':
        for idx, slot in enumerate(audit.get('slots') or []):
            if slot.get('status') == 'anchor' and isinstance(slot.get('text'), str) and slot['text'].strip():
                pos = slot.get('position')
                if isinstance(pos, (int, float)) and math.isfinite(pos):
                    src_i = slot.get('source_index')
                    anchors.append((float(pos), slot['text'].strip(), src_i if isinstance(src_i, int) else idx))
    else:
        positions = (calibration.get('slot_evidence') or {}).get('positions') or []
        labels = raw.get('tick_labels') or []
        if len(positions) == len(labels):
            for idx, (pos, txt) in enumerate(zip(positions, labels)):
                if isinstance(pos, (int, float)) and math.isfinite(pos) and isinstance(txt, str) and txt.strip():
                    anchors.append((float(pos), txt.strip(), idx))
    if anchors:
        anchors.sort(key=lambda item: item[0])
        nearest = min(anchors, key=lambda item: abs(cp - item[0]))
        steps = [b[0] - a[0] for a, b in zip(anchors, anchors[1:]) if b[0] > a[0]]
        spacing = float(np.median(steps)) if steps else 8.0
        if abs(cp - nearest[0]) <= 0.48 * spacing:
            return dict(index=nearest[2], text=nearest[1], pixel=nearest[0], source='linear_tick_slot_snap.v1')
    # Fallback formatting when a bar sits between printed linear ticks (never emit 15-digit float noise).
    if isinstance(numeric_value, (int, float)) and math.isfinite(numeric_value):
        cal_vals = [float(v) for v in (calibration.get('values') or []) if isinstance(v, (int, float)) and math.isfinite(v)]
        if len(cal_vals) >= 2 and all(abs(v - round(v)) <= 1e-6 for v in cal_vals) and abs(numeric_value - round(numeric_value)) <= 0.25:
            formatted = str(int(round(numeric_value)))
        else:
            step = float(np.median(np.abs(np.diff(sorted(cal_vals))))) if len(cal_vals) >= 2 else 1.0
            decimals = max(0, min(4, int(math.ceil(-math.log10(max(step, 1e-6)))) + 1))
            formatted = f'{numeric_value:.{decimals}f}'.rstrip('0').rstrip('.')
            if formatted == '-0':
                formatted = '0'
        return dict(index=None, text=formatted, pixel=float(cp), source='linear_bar_step_formatted.v1')
    return None


def reconstruct(component,geometry,rectangles,system,calibrations,*,diagnostics=None):
    """One row is always a component/series/category or an explicit held value."""
    from ..diagnostics import event
    diagnostics = diagnostics if diagnostics is not None else []
    def issue(code, stage, **evidence):
        diagnostics.append(event(code, stage, __name__+'.reconstruct',
                                 component_id=component['component_id'], evidence=evidence))
    x=calibrations.get(system.get('x_axis_id'));y=calibrations.get(system.get('y_axis_id'))
    if component['type']!='bar':
        rows=[dict(pixel=[px,py],x=map_pixel(x,px),y=map_pixel(y,py)) for px,py in geometry.source_points_px]
        valid=bool(rows) and all(isinstance(r['x'],(int,float)) and isinstance(r['y'],(int,float)) for r in rows)
        return rows,valid
    orientation=component['orientation']
    if orientation not in {'horizontal','vertical'}:
        issue('bar_orientation_unresolved','semantic');return [],False
    category = y if orientation == 'horizontal' else x
    rows=[]
    for r in rectangles:
        cp=(r.top+r.bottom)/2 if orientation=='horizontal' else (r.left+r.right)/2
        category_value=map_pixel(category,cp)
        cat=category_value if isinstance(category_value,dict) else None
        num_pos=category_value if isinstance(category_value,(int,float)) else None
        if cat is None and num_pos is not None:
            cat=_snap_linear_bar_category(category,cp,num_pos)
        # Cap order and scalar values are resolved from the native masks in the caller.
        rows.append(dict(rect_px=[r.left,r.top,r.right,r.bottom],category_binding=cat,
            category=cat['text'] if cat else None,category_index=cat['index'] if cat else None,
            category_pixel=cp,numeric_category_position=num_pos,
            stacked=component['arrangement'] in {'stacked','grouped_stacked'},orientation=orientation))
    slots=[r['category_index'] for r in rows]
    duplicate=len(set(slots))!=len(slots)
    for r in rows:
        r['duplicate_category_review'] = duplicate and not r['stacked']
    return rows,False
