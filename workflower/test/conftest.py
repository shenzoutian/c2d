"""All F2D tests run in the isolated f2d-env, with no GPU use and no repo writes."""
import os
import sqlite3  # Preload conda RPATH libstdc++.so.6 (CXXABI_1.3.15) before pip wheels
import sys
import tempfile
from pathlib import Path
import pytest

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
# Detector settings are scratch: tests must not create directories in the project.
os.environ['YOLO_CONFIG_DIR'] = tempfile.mkdtemp(prefix='f2d-yolo-settings-')
os.environ['YOLO_AUTOINSTALL'] = 'false'


def pytest_sessionstart(session):
    if os.environ.get('F2D_ENV_PREFIX'):
        expected_prefix = Path(os.environ['F2D_ENV_PREFIX']).resolve()
        if os.environ.get('F2D_ALLOW_ANY_ENV') != '1' and Path(sys.prefix).resolve() != expected_prefix:
            raise pytest.UsageError(f'Tests require {expected_prefix}/bin/python')


@pytest.fixture(autouse=True)
def no_implicit_network(monkeypatch):
    """Real inference belongs in explicit commands, not ordinary unit tests."""
    import requests
    def reject(*args, **kwargs):
        raise AssertionError('Tests must not call live model/download endpoints')
    monkeypatch.setattr(requests.sessions.Session, 'request', reject)
