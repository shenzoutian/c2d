"""Atomic, finite JSON and immutable run directories."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from uuid import uuid4
import json

from .contracts.digest import sha256_file

sha256 = sha256_file


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(text, encoding='utf-8')
    temp.replace(path)


def new_run(root, label='extract'):
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    path = Path(root)/now.strftime('%m/%d')/(now.strftime('%Y%m%d-%H%M%S-')+label+'-'+uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path
