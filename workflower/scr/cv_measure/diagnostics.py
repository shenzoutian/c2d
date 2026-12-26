"""Versioned, artifact-only diagnostic events shared by measurement and release.

An observation mismatch is not a claim about which model caused it. Causal
attribution requires independent evidence; downstream blocking is separate.
"""

VERSION = 'f2d-component-diagnostics.v1'


def event(code, stage, module, *, blocking=True, evidence=None, caused_by=None, **scope):
    return dict(code=code, stage=stage, module=module, blocking=blocking,
                blocking_scope='component' if scope.get('component_id') else 'view',
                evidence=evidence or {}, caused_by=caused_by or [],
                root_cause='undetermined', **scope)
