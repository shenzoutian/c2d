"""Lightweight contract accessors for view measurements and component inventories.

Contains no model, runtime, or orchestrator imports so evaluators and reports can
share exact precedence rules without cross-layer coupling.
"""


def view_components(view, *, tag_branch: bool = False):
    """Yield one view's components with single authoritative precedence: measurement, else branches."""
    view = view or {}
    if 'components' in (view.get('measurement') or {}):
        for component in view['measurement']['components']:
            yield dict(component, branch=component.get('branch')) if tag_branch else component
    else:
        for branch in view.get('branches', []):
            for component in (branch.get('measurement') or {}).get('components', []):
                yield dict(component, branch=branch.get('branch'))


def iter_result_components(result):
    """Yield (view, component) pairs across all views of a pipeline result."""
    for view in (result or {}).get('views', []):
        if 'components' in (view.get('measurement') or {}):
            for component in view['measurement']['components']:
                yield view, component
        else:
            for branch in view.get('branches', []):
                for component in (branch.get('measurement') or {}).get('components', []):
                    yield view, dict(component, branch=branch.get('branch'))


def view_measurements(view) -> list[dict]:
    """Return the measurement records owning calibrations: branch measurements if calibrated, else view measurement."""
    view = view or {}
    branches = [b.get('measurement') or {} for b in view.get('branches', [])]
    if any(branch.get('calibrations') for branch in branches):
        return branches
    return [view.get('measurement') or {}]
