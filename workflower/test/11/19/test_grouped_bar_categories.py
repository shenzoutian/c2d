from scr.cv_measure.calibration.bar_categories import grouped_bar_categories


def grouped(centres, *, ticks=(), labels=('four', 'three', 'two', 'one'), families=None):
    children, registry = [], {}
    for i, (parent, position) in enumerate(centres):
        child_id = f'{parent}-{i}'
        kind = families[i] if families else 'bar'
        children.append(dict(kind=kind, group_id=parent, component_id=child_id, coordinate_id='xy',
            geometry=dict(children=[dict(child_id=child_id, bbox=[10, position - 4, 50, position + 4],
                                         orientation_evidence={'orientation': 'horizontal'})])))
        registry[child_id] = (parent, dict(orientation='horizontal'))
    axis = dict(scale_type='categorical', sequence_complete=True, tick_labels=list(labels))
    reviewed = [dict(index=i, text=labels[i], pixel=x) for i, x in enumerate(ticks)]
    return grouped_bar_categories(children, registry, {'xy': {'x_axis_id': 'x', 'y_axis_id': 'y'}},
                                  {'y': dict(raw=axis, slots=reviewed)})


def test_fragmented_grouped_bars_retain_parents_and_observed_category_order():
    centres = [('red', 20), ('blue', 25), ('red', 51), ('blue', 55), ('blue', 80),
               ('red', 106), ('red', 110), ('blue', 110)]
    categories = grouped(centres)['y']
    assert categories['evidence_reason'] == 'incomplete_reviewed_categories'
    assert categories['source_parent_ids'] == ['blue', 'red']
    assert len(set(categories['source_child_ids'])) == len(centres)
    assert [s['text'] for s in categories['slots']] == ['four', 'three', 'two', 'one']
    assert [s['pixel'] for s in categories['slots']] == [22.5, 53., 80., 108.]


def test_resolve_whole_label_shift_and_preserve_consistent_reviewed_ticks():
    bars = [('series', x) for x in (30, 50, 70, 90)]
    assert grouped(bars, ticks=(10, 30, 50, 70))['y']['evidence_reason'] == 'reviewed_slots_shifted'
    assert not grouped(bars, ticks=(30, 50, 70, 90))
    assert not grouped(bars, labels=('four', None, 'two', 'one'))


def test_ambiguous_group_boundaries_and_scatter_cannot_supply_bar_categories():
    assert not grouped([('series', x) for x in (10, 20, 30, 40, 50)])
    assert not grouped([('series', x) for x in (10, 30, 50, 70)],
                       families=['scatter', 'bar', 'bar', 'bar'])
