"""Bounded export evidence; never used to select or replace measurement Masks."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .storage import sha


class ExportDiagnostics:
    """Keep two <=64² grids per emitted field, and sparse overlap evidence.

    Mean/max grids summarize probabilities on the original model canvas. They
    cannot recover full-resolution probability values and never enter storage
    or the CV Mask decoder. Rejected queries are not rasterized for this audit.
    """
    def __init__(self, root, sample_id, shape):
        self.root = Path(root)
        self.relative = f'diagnostics/{sample_id}.probabilities.npz'
        self.shape = tuple(shape)
        self.arrays = {}
        self.fields = {}
        self.children = []
        self.overlaps = []

    def field(self, key, probability, *, semantics, threshold=None):
        original = torch.as_tensor(probability).detach()
        value = original.float()
        if tuple(value.shape) != self.shape or not bool(torch.isfinite(value).all()) or bool(((value < 0) | (value > 1)).any()):
            raise ValueError('export_diagnostic_invalid_probability:' + key)
        grid = tuple(min(64, n) for n in self.shape)
        mean = F.adaptive_avg_pool2d(value[None, None], grid)[0, 0].cpu().numpy()
        maximum = F.adaptive_max_pool2d(value[None, None], grid)[0, 0].cpu().numpy()
        names = dict(mean=key + '.mean', maximum=key + '.maximum')
        self.arrays[names['mean']] = np.ascontiguousarray(mean, dtype=np.float32)
        self.arrays[names['maximum']] = np.ascontiguousarray(maximum, dtype=np.float32)
        record = dict(semantics=semantics, canvas_shape=list(self.shape), grid_shape=list(grid),
                      arrays=names, dtype='float32', min=float(value.min()), max=float(value.max()),
                      mean=float(value.mean()), export_threshold=threshold,
                      threshold_comparison_dtype=str(original.dtype))
        if threshold is not None:
            # Counts come from the full field, not the lossy diagnostic grid.
            levels = sorted(set((.25, .4, .5, .6, .75, float(threshold))))
            record['support_at_thresholds'] = [dict(threshold=t, pixels=int((original >= t).sum())) for t in levels]
        self.fields[key] = record

    def child(self, child_id, parent_id, kind, geometry, visible):
        g, v = geometry > 0, visible > 0
        ng, nv = int(g.sum()), int(v.sum())
        intersection = int((g & v).sum())
        union = ng + nv - intersection
        self.overlaps.append(dict(child_id=child_id, parent_id=parent_id, kind=kind,
            support_rule='uint8_nonzero_preserves_antialias_coverage', geometry_pixels=ng,
            visible_pixels=nv, intersection_pixels=intersection, union_pixels=union,
            support_iou=intersection / union if union else None,
            visible_fraction_in_geometry=intersection / nv if nv else None,
            geometry_fraction_visible=intersection / ng if ng else None,
            geometry_empty=ng == 0, visible_empty=nv == 0,
            geometry_gray_pixels=int(((geometry > 0) & (geometry < 255)).sum())))
        for role, mask, support in (('geometry', geometry, g), ('visible', visible, v)):
            flat = np.flatnonzero(support).astype(np.uint32)
            y, x = np.nonzero(support)
            self.children.append(dict(child_id=child_id, parent_id=parent_id, kind=kind, role=role,
                support=flat, box=(int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1) if len(x) else None,
                pixel_sha256=hashlib.sha256(mask.tobytes()).hexdigest()))

    def finish(self):
        from collections import defaultdict

        duplicates = []
        compared = 0
        by_group = defaultdict(list)
        for item in self.children:
            if len(item['support']):
                by_group[(item['kind'], item['role'])].append(item)
        for group in by_group.values():
            m = len(group)
            compared += m * (m - 1) // 2
            ordered = sorted(group, key=lambda c: len(c['support']))
            for i, a in enumerate(ordered):
                na = len(a['support'])
                ax, ay, ar, ab = a['box']
                for b in ordered[i + 1 :]:
                    nb = len(b['support'])
                    if na < 0.9 * nb:
                        break
                    bx, by, br, bb = b['box']
                    if min(ar, br) <= max(ax, bx) or min(ab, bb) <= max(ay, by):
                        continue
                    if a['pixel_sha256'] == b['pixel_sha256']:
                        overlap = 1.0
                    else:
                        intersection = len(np.intersect1d(a['support'], b['support'], assume_unique=True))
                        overlap = intersection / (na + nb - intersection)
                    if overlap >= 0.9:
                        duplicates.append(dict(
                            child_ids=[a['child_id'], b['child_id']],
                            parent_ids=[a['parent_id'], b['parent_id']],
                            kind=a['kind'],
                            role=a['role'],
                            support_iou=overlap,
                            exact_pixels=a['pixel_sha256'] == b['pixel_sha256'],
                        ))
        self.root.joinpath('diagnostics').mkdir(parents=True, exist_ok=True)
        path = self.root / self.relative
        with path.open('xb') as stream:
            np.savez_compressed(stream, **self.arrays)
        return dict(format='iseg-export-diagnostics.v2', coordinate_space='view_pixels',
            canvas_shape=list(self.shape), measurement_effect='none',
            probability_archive=dict(file=self.relative, sha256=sha(path), dtype='float32',
                pooling='adaptive_mean_and_max', max_grid_side=64,
                bin_mapping='start=floor(i*source_size/grid_size),end=ceil((i+1)*source_size/grid_size);source_pixel_index_half_open',
                fidelity='lossy_grids_with_exact_full_field_threshold_counts',
                query_scope='exported_queries_only_rejected_queries_not_rasterized', fields=self.fields),
            geometry_visible=self.overlaps,
            duplicate_masks=dict(min_support_iou=.9, scope='same_kind_same_role_all_exported_parents',
                compared_nonempty_pairs=compared, pairs=duplicates, action='diagnose_only'))
