"""Check that the Python reference covers the public interface of the source tree."""

import ast
from collections import defaultdict
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

from sphinx.ext.autodoc.mock import mock
from sphinx.util import logging

logger = logging.getLogger(__name__)


def _local_names(tree):
    """Types, callables and named constants defined in a public source module."""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                yield node.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id[0].isupper():
                    yield target.id


def _relative_imports(tree, package):
    # Data such as LOG_DTYPE has no __qualname__. Resolve its import, since
    # unrelated constants in different modules can have the same Python value.
    imports = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level and node.module:
            origin = resolve_name("." * node.level + node.module, package)
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{origin}.{alias.name}"
    return imports


def check_api(app, env):
    documented = {
        name for name, _, kind, doc, _, _ in env.get_domain("py").get_objects()
        if kind != "module" and doc.startswith("reference/")
    }
    source = Path(app.confdir).parent / "python"
    spellings = defaultdict(set)
    methods = {}
    with mock(app.config.autodoc_mock_imports):
        for path in sorted((source / "turbomace").rglob("*.py")):
            name = ".".join(path.relative_to(source).with_suffix("").parts).removesuffix(".__init__")
            if any(part.startswith("_") for part in name.split(".")):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for cls in tree.body:
                if isinstance(cls, ast.ClassDef) and not cls.name.startswith("_"):
                    methods[f"{name}.{cls.name}"] = [
                        item.name for item in cls.body
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_")
                    ]
            module = import_module(name)
            imports = _relative_imports(tree, module.__package__)
            names = set(_local_names(tree)).union(getattr(module, "__all__", ()))
            for member in names:
                full = f"{name}.{member}"
                obj = getattr(module, member)
                origin = imports.get(member, full)
                defining = getattr(obj, "__module__", "")
                qualname = getattr(obj, "__qualname__", None)
                if isinstance(defining, str) and defining.startswith("turbomace.") and isinstance(qualname, str):
                    origin = f"{defining}.{qualname}"
                spellings[origin].add(full)

    for origin, aliases in sorted(spellings.items()):
        paths = aliases | {origin}
        if documented.isdisjoint(paths):
            logger.warning("Missing Python API reference for %s", origin)
            continue
        for method in set(methods.get(origin, ())):
            if all(f"{path}.{method}" not in documented for path in paths):
                logger.warning("Missing Python API reference for %s.%s", origin, method)


def setup(app):
    app.connect("env-check-consistency", check_api)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
