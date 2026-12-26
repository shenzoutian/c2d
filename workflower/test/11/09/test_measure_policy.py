"""The measurement policy is an explicit run decision, never a silent default."""
import json

import pytest
from pydantic import ValidationError

from scr.route.config import PROJECT, load_config


def test_the_shipped_config_declares_the_fail_closed_policy():
    assert load_config().measure.allow_declared_inverted_axes is False


def test_a_config_without_the_measurement_policy_is_rejected(tmp_path):
    document = json.loads((PROJECT / 'configs/default.json').read_text())
    document.pop('measure')
    path = tmp_path / 'default.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValidationError, match='measure'):
        load_config(path)


def test_the_policy_is_a_boolean_not_a_truthy_string(tmp_path):
    document = json.loads((PROJECT / 'configs/default.json').read_text())
    document['measure'] = dict(allow_declared_inverted_axes='true')
    path = tmp_path / 'default.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValidationError):
        load_config(path)
