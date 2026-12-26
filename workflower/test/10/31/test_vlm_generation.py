"""CPU generation invariants retained independently of removed instance matching."""
import ast
import importlib.util
from pathlib import Path
from typing import Any
import pytest
from scr.route.contracts.semantic import validate
from scr.vlm.messages import build_messages


def installed_vllm_schema_guard():
    """Run the installed server's pure preflight without importing its engine."""
    spec=importlib.util.find_spec('vllm')
    assert spec is not None, 'The deployed vLLM package is required for this regression'
    source=Path(next(iter(spec.submodule_search_locations)))/'v1/structured_output/backend_xgrammar.py'
    tree=ast.parse(source.read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef)
        and node.name=='has_xgrammar_unsupported_json_features')
    formats=next(node for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='STRING_SUPPORTED_FORMATS' for target in node.targets))
    namespace={'Any':Any,'STRING_SUPPORTED_FORMATS':ast.literal_eval(formats.value)}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
    return namespace[function.name]
