"""Controlled JSON drawing commands used as offline series targets."""
import gzip
import json
from pathlib import Path

SCHEMA = 'iseg-parent-draw/v1'
OPS = {'curve':'stroke', 'scatter':'marker', 'bar':'bar'}
SHAPES = ('circle','square','diamond','triangle')
VOCAB = {'shape': SHAPES, 'radius_px': (2,3,4,5), 'fill': ('outline','solid'),
         'width_px': (1,2,3), 'dash_px': (0,4,8), 'orientation': ('vertical','horizontal')}
BY_KIND = {'curve': ('width_px','dash_px'), 'scatter': ('shape','radius_px','fill'), 'bar': ('orientation',)}


def encode_command(kind, rgb, style, legend, orientation=None):
    shape, radius, filled, pen, dash = style
    cmd = dict(op=OPS[kind], rgb='#'+bytes(map(int,rgb)).hex(), legend=bool(legend))
    if kind=='curve':
        cmd.update(width_px=pen,dash_px=dash,gap_px=4 if dash else 0)
    elif kind=='scatter':
        cmd.update(shape=SHAPES[shape],radius_px=radius,fill='solid' if filled else 'outline')
    else:
        cmd.update(orientation=orientation)
    return json.dumps(cmd,sort_keys=True,separators=(',',':'))


class ParentCommandStore:
    def __init__(self, root, split):
        self.rows={}
        with gzip.open(Path(root)/'parent-commands-v1'/f'{split}.jsonl.gz','rt') as f:
            for line in f:
                row=json.loads(line)
                if row['schema']!=SCHEMA or row['id'] in self.rows:
                    raise ValueError('Invalid or duplicate panel command record')
                self.rows[row['id']]=row

    def attach(self, target):
        row=self.rows[target['id']]
        if row['image_sha256']!=target['image_sha256']:
            raise ValueError('Renderer command and panel digest differ')
        by_id={r['parent_id']:r for r in row['series']}
        if len(by_id)!=len(row['series']) or set(by_id)!={p['id'] for p in target['parents']}:
            raise ValueError('Parent command inventory differs')
        commands=[by_id[p['id']] for p in target['parents']]
        for gt,rec in zip(target['parents'],commands):
            if json.loads(rec['instruction'])['op']!=OPS[gt['kind']]:
                raise ValueError('Parent command type differs')
        target['parent_commands']=commands
        return target
