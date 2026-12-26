"""Train on every native 50k training view using a resumable global image cursor."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .assemble_50k import sha
from .iseg_v1 import ISegV1Dataset, read_sample


class V3TrainDataset(ISegV1Dataset):
    def __init__(self, root):
        root = Path(root).resolve()
        descriptor = root / 'dataset.json'
        release = json.loads(descriptor.read_bytes())
        if release['release'] != '50k-v1':
            raise ValueError(f"Expected the authoritative 50k-v1 dataset at {root}")
        manifest_sha = sha(root / 'train.jsonl')
        commands_sha = sha(root / 'parent-commands-v1/train.jsonl.gz')
        if (manifest_sha != release['manifest_sha256']['train']
                or commands_sha != release['commands_sha256']['train']):
            raise ValueError('50k training manifest or parent drawing commands changed')
        super().__init__(root, 'train', direct_parent=True)
        ids = {r['id'] for r in self.rows}
        sources = Counter(r['source_dataset'] for r in self.rows)
        if (len(self) != release['splits']['train'] or len(ids) != len(self)
                or ids != self.parent_commands.rows.keys()
                or sources != {s: split['train'] for s, split in release['source_split_counts'].items()}):
            raise ValueError('50k training inventory differs from its release')
        self.contract = dict(release=release['release'], release_sha256=sha(descriptor),
                             split='train', images=len(self), sources=dict(sources),
                             manifest_sha256=manifest_sha, commands_sha256=commands_sha,
                             sampler='pcg64-permuted-views.v1', supervision='single_view')

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, target = read_sample(self.root, row, verify_assets=True)
        if any(target[field] != row[field] for field in ('id', 'split', 'source_id', 'source_group')):
            raise ValueError(f"50k annotation source identity mismatch for {row['id']}")
        # The release indexes the renderer's "Public paper numeric redraw" rows
        # under public_paper_redraw. Use the catalogue's canonical source name.
        target['source_dataset'] = row['source_dataset']
        self.parent_commands.attach(target)
        # Each view owns its complete set assignment. The published source series
        # and point indices remain in the native target, including deletion views.
        return rgb, target


class V3EpochOrder:
    """Disjoint ranks or accumulation slots address the same epoch-wide permutation."""
    def __init__(self, dataset, seed):
        self.size = len(dataset)
        self.seed = seed
        if self.size < 1 or seed < 0:
            raise ValueError('Expected a nonempty training set and nonnegative shuffle seed')

    @lru_cache(maxsize=2)
    def _permutation(self, epoch):
        generator = np.random.Generator(np.random.PCG64([self.seed, epoch]))
        return generator.permutation(self.size)

    def __getitem__(self, position):
        if position < 0:
            raise IndexError('Training image cursor must be nonnegative')
        epoch, offset = divmod(position, self.size)
        return int(self._permutation(epoch)[offset])
