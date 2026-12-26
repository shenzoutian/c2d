"""The report accepts the current legend-binding format only; v1 is not an input."""
import json

import pytest

from scr.route.legend_binding import FORMAT
from scr.route.reporting import _snapshot_matching, _legend_binding_panels


def binding_archive(tmp_path, version):
    trace=tmp_path/'trace';mask=trace/'views/v/mask';archive=mask/'legend_binding';archive.mkdir(parents=True)
    document=dict(format=version,legend_items=[],items=[])
    source=mask/'bindings.json';source.write_text(json.dumps(document))
    return trace,source,document


def test_current_binding_snapshot_and_relocation(tmp_path):
    trace,source,document=binding_archive(tmp_path,FORMAT);before=source.read_bytes()
    asset=tmp_path/'assets';asset.mkdir()
    receipt=_snapshot_matching(trace,'v',asset,'v')
    assert json.loads(receipt.read_text())['format']==FORMAT
    _,audit=_legend_binding_panels(receipt,source,[],tmp_path,lambda p,c:c)
    assert audit==[] and source.read_bytes()==before


def test_retired_v1_binding_receipt_is_not_a_report_input(tmp_path):
    trace,source,_=binding_archive(tmp_path,'f2d-legend-bindings.v1');before=source.read_bytes()
    asset=tmp_path/'assets';asset.mkdir()
    with pytest.raises(ValueError,match='Unsupported binding receipt format'):
        _snapshot_matching(trace,'v',asset,'rejected')
    assert source.read_bytes()==before


def test_current_binding_version_is_the_actual_runtime_v2():
    assert FORMAT=='f2d-legend-bindings.v2'
