"""Model padding is not observed-image truncation; real scope exclusions block."""
from scr.cv_measure import measure
from scr.route.publication import publish as _publish


def publish(measurement, *args, **kwargs):
    """State this test's gate evidence explicitly instead of defaulting it away.

    publish() requires every evidence input because each one gates a blocking
    check. A test that supplies none says so here, and the measurement's own
    coordinate_evidence is reused when it has one; gate_coverage records it.
    """
    for name, empty in (('scope', None), ('masks', None), ('axis_inventory', []),
                        ('coordinate_evidence', measurement.get('coordinate_evidence') or {})):
        if kwargs.get(name) is None:
            kwargs[name] = empty
    return _publish(measurement, *args, **kwargs)
from test_child_measurement import semantic,evidence,relation


def test_padding_noise_and_actual_view_loss_have_distinct_evidence(tmp_path):
    sem=semantic('scatter');ev=evidence(tmp_path,'scatter',[(40,60),(80,40)])
    assoc=[relation('child0'),relation('child1')]
    measured=measure(ev,sem,assoc)
    scope=dict(removed_support_pixels={'mask0':1,'mask1':1},stages=[
        dict(method='padding_inverse.v1',removed_support_pixels={'mask0':1}),
        dict(method='view_valid_mask.v1',removed_support_pixels={'mask1':1})])
    out=publish(measured,sem,assoc,scope=scope)
    assert out['released_count']==2
    assert out['components'][0]['status']=='released'
    assert 'physical_scope_truncated_instance' in out['components'][1]['quality_warnings']
    assert out['scope_audit']['model_padding_removed_support_pixels']=={'mask0':1}
    assert out['scope_audit']['observed_view_removed_support_pixels']=={'mask1':1}
    assert scope['removed_support_pixels']=={'mask0':1,'mask1':1}


def test_unclassified_scope_removal_remains_reported(tmp_path):
    sem=semantic('scatter',('child0',));ev=evidence(tmp_path,'scatter',[(40,60)])
    assoc=[relation('child0')]
    for scope in ({'removed_support_pixels':{'mask0':1}},
                  {'stages':[{'method':'unknown','removed_support_pixels':{'mask0':1}}]}):
        out=publish(measure(ev,sem,assoc),sem,assoc,scope=scope)
        assert out['released_count']==1
        assert 'physical_scope_truncated_instance' in out['components'][0]['quality_warnings']


def test_bar_context_clipping_distinguishes_visible_body_loss(tmp_path):
    sem=semantic('bar',('child0',))
    ev=evidence(tmp_path,'bar',[(30,60)])
    assoc=[relation('child0',kind='bar')]
    measured=measure(ev,sem,assoc)
    comp=measured['components'][0]
    child=comp['geometry']['children'][0]
    child.update(method='native_bar_body_endpoints',visible_mask_key='visible',mask_key='roi')
    from scr.route.contracts.masks import measurement_mask_keys
    keys=measurement_mask_keys(child)
    comp['mask_keys']=keys
    for row in comp['rows']:
        row['mask_keys']=keys
    for scope,cut in [({'roi':10},False),({'roi':10,'visible':1},True)]:
        out=publish(measured,sem,assoc,scope={'removed_support_pixels':scope})
        warnings=out['components'][0]['quality_warnings']
        assert 'bar_coarse_roi_clipped' in warnings
        assert ('physical_scope_truncated_instance' in warnings)==cut
