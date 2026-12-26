"""The run report keeps the imitated output form: fixed denominators, folding, limits."""
import json
from pathlib import Path

import pytest
from PIL import Image

from scr.route.reporting import records_from_run, run_report


def sample_run(tmp_path, *, status='held'):
    """One extract-style sample directory as run.py leaves it behind."""
    run = tmp_path / 'run'
    sample = run / 'f2dt_fixture_0001'
    (sample / 'extraction' / 'views' / 'p000' / 'mask').mkdir(parents=True)
    (sample / 'extraction' / 'crops').mkdir(parents=True)
    Image.new('RGB', (40, 30), 'white').save(sample / 'extraction' / 'crops' / 'p000.png')
    Image.new('RGB', (40, 30), 'white').save(tmp_path / 'source.png')
    (sample / 'extraction' / 'crop_manifest.json').write_text(json.dumps(
        dict(detections=[dict(raw_index=0, bbox_px=[1, 1, 20, 20], score=0.9, accepted=True)],
             views=[dict(view_id='p000', crop_path=str(sample / 'extraction' / 'crops' / 'p000.png'))])))
    (sample / 'extraction' / 'provider_traces.json').write_text('[]')
    (sample / 'extraction' / 'stage_timings.json').write_text('[]')
    measurement = dict(status=status, candidate_count=567, released_count=0,
        calibrations=dict(a1=dict(status='held', reason='declared_inverted_axis_requires_opt_in',
                                  raw=dict(tick_labels=['0.9', '0.3'], tick_labels_order='top_to_bottom',
                                           increasing_towards='down'),
                                  slot_evidence=dict(positions=[10., 40.], status='bound'),
                                  direction_evidence=dict(derived_from_printed_labels='up',
                                      advisory_conflict=dict(claimed='up', derived_from_printed_labels='down'))),
                           a2=dict(status='valid', kind='linear', slope=1., intercept=0.,
                                   raw=dict(tick_labels=['0', '1'], tick_labels_order='left_to_right',
                                            increasing_towards='right'), slot_evidence=dict(positions=[0., 1.]),
                                   axis_direction=dict(increasing_towards='right', labels_reversed=False,
                                                       opposes_screen_reading_convention=False))),
        components=[], model_provenance=[], coordinate_evidence=dict())
    (sample / 'extraction' / 'views' / 'p000' / 'mask' / 'measurement.json').write_text('{}')
    view = dict(view_id='p000', view=dict(view_id='p000', image_path=str(sample / 'extraction' / 'crops' / 'p000.png')),
                status='held', branches=[dict(branch='mask', status='held', measurement=measurement)],
                semantic=dict(coordinate=dict(axes=[])), chart_type=dict(types=['curve']))
    (sample / 'result.json').write_text(json.dumps(dict(format='f2d-result.v1', status=status, source=str(tmp_path / 'source.png'),
        source_sha256='0' * 64, views=[view], candidate_count=567, released_count=0, stage_timings=[],
        coverage_status='unknown', quality_assessment=dict(status='not_evaluated', scope='source_image_recovery'))))
    (run / 'run_manifest.json').write_text(json.dumps(dict(format='f2d-run.v1', command='extract', status=status)))
    return run


def test_records_come_from_an_extract_run_without_claiming_a_role(tmp_path):
    records = records_from_run(sample_run(tmp_path))
    assert [r['sample_id'] for r in records] == ['f2dt_fixture_0001']
    assert records[0]['role'] == 'unassigned' and records[0]['trace_dir'].endswith('extraction')


def test_records_prefer_the_batch_manifest_when_it_exists(tmp_path):
    run = sample_run(tmp_path)
    (run / 'prediction_manifest.jsonl').write_text(json.dumps(dict(sample_id='declared', role='benchmark')) + '\n')
    records = records_from_run(run)
    assert [r['sample_id'] for r in records] == ['declared']


def test_an_empty_run_directory_is_refused(tmp_path):
    (tmp_path / 'run').mkdir()
    with pytest.raises(ValueError, match='no_reportable_samples'):
        run_report(tmp_path / 'run')


def test_the_report_keeps_fixed_denominators_folding_and_limitations(tmp_path):
    run = sample_run(tmp_path)
    path = run_report(run)
    document = path.read_text()
    assert 'Coverage of this run (fixed denominator: every selected sample)' in document
    assert 'held</td><td>1/1 (100.00%)' in document and 'complete</td><td>0/1 (0.00%)' in document
    assert 'Limitations and scope of this report' in document and '<details' in document
    assert 'the sign follows the printed labels because live runs showed the declaration tracking' in document
    assert 'measure.allow_declared_inverted_axes' in document
    assert 'No sample in this run declares the benchmark role' in document
    assert 'declared_label_order' in document and 'derived_from_printed_labels' in document
    assert '1/1 (100.00%)' in document and '—' not in document.split('Coverage of this run')[1].split('</table>')[0]
    assert (run / 'report-summary.json').is_file() and (run / 'summary.csv').is_file()
    assert not (run / 'prediction_manifest.jsonl').exists()


def test_report_counts_axes_from_every_sample_and_shows_unreached_stages(tmp_path):
    from scr.route.reporting import write_report
    root=sample_run(tmp_path)
    record=records_from_run(root)[0]
    records=[record,dict(record,sample_id='second-sample')]
    report=write_report(root,records,{}).read_text()
    assert 'Axis calibration valid</td><td>2</td>' in report
    assert 'not_reached' in report
    assert report.count('class="sample-card"')==2
    assert 'sample-select' in report and 'show-all' in report


def test_native_evaluation_is_not_reported_as_absent(tmp_path):
    from scr.route.reporting import limitation_notes
    notes=limitation_notes([dict(role='benchmark')],[],dict(samples=[dict(evaluation=dict(status='evaluated'))]))
    assert not any('absent or failed' in n for n in notes)
