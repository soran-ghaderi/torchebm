r"""MkDocs hook that renders live component views from the installed torchebm.

Markers in any markdown page are replaced at build time:

    <!-- torchebm:diagram components -->    layered subpackage diagram from the imports
    <!-- torchebm:table losses -->          public classes of a subpackage
    <!-- torchebm:table contracts -->       root base classes + docstring contracts
    <!-- torchebm:table deprecations -->    the deprecation ledger
    <!-- torchebm:cards components -->      Material grid cards, one per subpackage
    <!-- torchebm:tree packages -->         the package layout tree

Table keys: ``samplers``, ``losses``, ``integrators``, ``interpolants``,
``couplings``, ``datasets``, ``contracts``, ``deprecations``.
The marker ``<!-- torchebm:list components -->`` in the llmstxt plugin's
``markdown_description`` becomes one line of class names per subpackage.
Everything is introspected from the package's public exports, docstrings and
deprecation ledger, so new components appear in the docs automatically and
deprecated ones disappear. New subpackages get a card automatically (default
icon, module docstring as the blurb) until they receive an entry in
``CARD_ICONS``.
"""

import ast
import enum
import importlib
import inspect
import logging
import pathlib
import pkgutil
import posixpath
import re

logger = logging.getLogger("mkdocs")

MARKER = re.compile(r"<!--\s*torchebm:diagram\s+components\s*-->")
TABLE_MARKER = re.compile(r"<!--\s*torchebm:table\s+([a-z_]+)\s*-->")
CARDS_MARKER = re.compile(r"<!--\s*torchebm:cards\s+components\s*-->")
TREE_MARKER = re.compile(r"<!--\s*torchebm:tree\s+packages\s*-->")
LIST_MARKER = re.compile(r"<!--\s*torchebm:list\s+components\s*-->")

PACKAGES = {
    "samplers": "torchebm.samplers",
    "losses": "torchebm.losses",
    "integrators": "torchebm.integrators",
    "interpolants": "torchebm.interpolants",
    "couplings": "torchebm.couplings",
    "datasets": "torchebm.datasets",
}

# Curated icon per subpackage; new subpackages fall back to the default icon.
CARD_ICONS = {
    "core": "material/function-variant",
    "samplers": "material/chart-scatter-plot",
    "losses": "material/scale-balance",
    "interpolants": "material/sine-wave",
    "couplings": "material/vector-link",
    "integrators": "material/math-integral",
    "models": "material/brain",
    "datasets": "material/database-search",
    "utils": "material/tools",
    "cuda": "material/rocket-launch",
}
DEFAULT_CARD_ICON = "material/cube-outline"


def _deprecated(cls: type) -> bool:
    r"""Whether the class or one of its ancestors is in the deprecation ledger."""
    from torchebm._deprecation import DEPRECATIONS

    keys = {info.key for info in DEPRECATIONS.values()}
    return any((c.__module__, c.__name__) in keys for c in cls.__mro__)


def _exported_classes(module_name: str) -> list[type]:
    r"""Public, non-deprecated classes of a module, in ``__all__`` order."""
    mod = importlib.import_module(module_name)
    classes = []
    for name in getattr(mod, "__all__", sorted(dir(mod))):
        try:
            obj = getattr(mod, name)
        except (AttributeError, ImportError):
            continue
        if inspect.isclass(obj) and not issubclass(obj, enum.Enum) and not _deprecated(obj):
            classes.append(obj)
    return classes


def _torchebm_chain(cls: type) -> list[type]:
    r"""The class and its torchebm ``Base*`` ancestors, subclass first.

    Infrastructure mixins (``TorchEBMModule``, ``Schedulable``, ...) are not
    part of a family's conceptual tree and are excluded.
    """
    chain = [cls]
    chain += [
        c
        for c in cls.__mro__[1:]
        if (c.__module__ or "").startswith("torchebm")
        and c.__name__.startswith("Base")
    ]
    return chain


def _concrete(classes: list[type]) -> list[type]:
    return [c for c in classes if not c.__name__.startswith("Base")]


def _family(module_name: str) -> list[type]:
    r"""Concrete classes of a subpackage that derive from one of its ``Base*`` classes."""
    return [c for c in _concrete(_exported_classes(module_name)) if len(_torchebm_chain(c)) > 1]


def _first_line(obj: object) -> str:
    lines = (inspect.getdoc(obj) or "").strip().splitlines()
    return lines[0].replace("|", r"\|") if lines else ""


def _api_link(name: str, page_dir: str) -> str:
    api_page = f"api/torchebm/{name}/index.md"
    return posixpath.relpath(api_page, page_dir) if page_dir else api_page


def _import_targets(node: ast.stmt, package: list[str]) -> list[str]:
    r"""Absolute module names named by one ``import`` or ``from ... import`` statement."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base = package[: len(package) - node.level + 1] if node.level else []
    prefix = ".".join(base + ([node.module] if node.module else []))
    return [prefix] if node.module else [f"{prefix}.{alias.name}" for alias in node.names]


def _is_type_checking(node: ast.AST) -> bool:
    test = getattr(node, "test", None)
    return isinstance(node, ast.If) and (
        (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
        or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
    )


def _is_main_block(node: ast.AST) -> bool:
    test = getattr(node, "test", None)
    return (
        isinstance(node, ast.If)
        and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
    )


def _runtime_imports(path: pathlib.Path, module: str, deprecated: set) -> list[tuple[str, bool]]:
    r"""torchebm modules one source file imports at run time.

    Each entry is ``(module, at_load)``; ``at_load`` marks imports that run
    when the file is imported (module or class level) rather than inside a
    function. ``TYPE_CHECKING`` blocks, the ``__main__`` block and the
    functions it calls, and deprecated top-level classes and functions are
    skipped.
    """
    tree = ast.parse(path.read_text())
    package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    entry_points = {
        call.func.id
        for stmt in tree.body
        if _is_main_block(stmt)
        for call in ast.walk(stmt)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    }
    found = []

    def visit(node: ast.AST, at_load: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if _is_type_checking(child) or _is_main_block(child):
                continue
            is_def = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            if is_def and node is tree and (child.name in entry_points or (module, child.name) in deprecated):
                continue
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                targets = _import_targets(child, package)
                found.extend((target, at_load) for target in targets if target.startswith("torchebm."))
            visit(child, at_load and not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))

    visit(tree, True)
    return found


def _import_all() -> None:
    r"""Import every torchebm module, so every deprecation declaration is registered."""
    package = importlib.import_module("torchebm")
    for module in pkgutil.walk_packages(package.__path__, "torchebm."):
        importlib.import_module(module.name)


def _package_graph() -> tuple[dict[str, int], dict[str, list[str]]]:
    r"""Layer of each subpackage and the subpackages it imports at run time.

    A subpackage is placed one layer above every subpackage it imports. Imports
    enter the ordering strongest first: module-level imports of torchebm
    code, then module-level imports of plain modules that import nothing from
    torchebm (torch functions such as ``models.functional``), then imports
    inside functions. An import that would close a cycle is left out of the
    ordering but still listed.
    """
    from torchebm._deprecation import DEPRECATIONS

    _import_all()
    deprecated = {info.key for info in DEPRECATIONS.values()}
    root = pathlib.Path(importlib.import_module("torchebm").__file__).parent
    imports, packages = {}, set()
    for path in sorted(root.rglob("*.py")):
        parts = ("torchebm", *path.relative_to(root).with_suffix("").parts)
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        imports[module] = _runtime_imports(path, module, deprecated)
        if parts[-1] == "__init__":
            packages.add(module)
    subpackages = _subpackages()
    strength = {}
    for module, found in imports.items():
        source = module.split(".")[1] if "." in module else None
        for target, at_load in found:
            dep = target.split(".")[1]
            if source not in subpackages or dep not in subpackages or dep == source:
                continue
            torch_only = target not in packages and not imports.get(target)
            rank = int(torch_only) if at_load else 2
            strength[source, dep] = min(rank, strength.get((source, dep), 2))
    order = {name: set() for name in subpackages}

    def reaches(start: str, goal: str, seen: tuple = ()) -> bool:
        return start == goal or any(
            reaches(nxt, goal, seen + (start,)) for nxt in order[start] if nxt not in seen
        )

    for (source, dep), _ in sorted(strength.items(), key=lambda item: (item[1], item[0])):
        if not reaches(dep, source):
            order[source].add(dep)
    layer = {}

    def depth(name: str, path: tuple = ()) -> int:
        if name not in layer:
            below = [depth(dep, path + (name,)) for dep in order[name] if dep not in path]
            layer[name] = 1 + max(below, default=-1)
        return layer[name]

    for name in subpackages:
        depth(name)
    return layer, {name: [d for d in subpackages if (name, d) in strength] for name in subpackages}


def _components_diagram(page_src_uri: str) -> str:
    r"""Layered diagram of the subpackages on PyTorch, top layer first.

    Each box is a subpackage, linked to its API page and labelled with the
    subpackages it imports; ``↑`` marks an import of a subpackage that is not
    in a lower layer.
    """
    layer, uses = _package_graph()
    page_dir = posixpath.dirname(page_src_uri)
    lines = ['<div class="tebm-stack" markdown>', ""]
    for level in range(max(layer.values()), -1, -1):
        lines.append('<div class="tebm-stack-row" markdown>')
        for name in [n for n in uses if layer[n] == level]:
            deps = ", ".join(("↑" if layer[d] >= level else "") + f"`{d}`" for d in uses[name])
            imports = f'<span class="tebm-stack-imports">imports {deps}</span>' if deps else ""
            lines.append(
                f'<div class="tebm-stack-box" markdown="span">'
                f"[`{name}`]({_api_link(name, page_dir)}){imports}</div>"
            )
        lines += ["</div>", ""]
    lines += [
        '<div class="tebm-stack-row"><div class="tebm-stack-box tebm-stack-base">PyTorch</div></div>',
        "",
        "</div>",
    ]
    return "\n".join(lines)


def _class_table(classes: list[type]) -> str:
    r"""One row per class: its name linked to its API entry, and its docstring summary."""
    lines = ["| Class | Summary |", "| --- | --- |"]
    for cls in classes:
        ref = f"{cls.__module__}.{cls.__qualname__}"
        lines.append(f"| [`{cls.__name__}`][{ref}] | {_first_line(cls)} |")
    return "\n".join(lines)


def _contracts_table() -> str:
    r"""Root base classes in ``torchebm.core`` with their docstring contracts.

    Root means no ``Base*`` ancestor of its own; family-level bases
    (e.g. ``BaseContrastiveDivergence``) belong to their subpackages.
    """
    core = importlib.import_module("torchebm.core")
    lines = ["| Base class | Contract |", "| --- | --- |"]
    for name in sorted(getattr(core, "__all__", [])):
        obj = getattr(core, name, None)
        if not inspect.isclass(obj):
            continue
        is_root_base = name.startswith("Base") and len(_torchebm_chain(obj)) == 1
        if is_root_base or name == "TorchEBMModule":
            lines.append(f"| `{name}` | {_first_line(obj)} |")
    return "\n".join(lines)


def _deprecations_table() -> str:
    r"""Every declared deprecation with its replacement and removal release.

    Declarations register when their module is imported, and some deprecated
    modules are not re-exported, so every torchebm module is imported first.
    """
    from torchebm._deprecation import DEPRECATIONS

    _import_all()
    lines = ["| Deprecated | Use instead | Removed in |", "| --- | --- | --- |"]
    for info in sorted(DEPRECATIONS.values(), key=lambda info: info.key):
        lines.append(f"| {info.name} | {info.replacement} | {info.until} |")
    return "\n".join(lines)


def _table(key: str) -> str:
    if key == "contracts":
        return _contracts_table()
    if key == "deprecations":
        return _deprecations_table()
    return _class_table(_family(PACKAGES[key]))


def _subpackages() -> list[str]:
    r"""torchebm subpackage names, curated order first, new ones appended."""
    mod = importlib.import_module("torchebm")
    exported = [n for n in getattr(mod, "__all__", []) if not n.startswith("__")]
    ordered = [n for n in CARD_ICONS if n in exported]
    ordered += [n for n in exported if n not in CARD_ICONS]
    return ordered


def _components_cards(page_src_uri: str) -> str:
    r"""Compact Material ``grid cards`` block: one icon + name card per subpackage.

    The package list is introspected at build time, so cards can never drift;
    each card links to the subpackage's API page.
    """
    page_dir = posixpath.dirname(page_src_uri)
    lines = ['<div class="grid cards" markdown>', ""]
    for name in _subpackages():
        icon = CARD_ICONS.get(name, DEFAULT_CARD_ICON)
        link = _api_link(name, page_dir)
        title = name.upper() if name == "cuda" else name.capitalize()
        lines.append(
            f"-   [:{icon.replace('/', '-')}:{{ .lg .middle }} __{title}__]({link})"
        )
        lines.append("")
    lines.append("</div>")
    return "\n".join(lines)


def _packages_tree() -> str:
    r"""The ``torchebm/`` layout tree, one line per subpackage with its module docstring."""
    subs = _subpackages()
    lines = ["```", "torchebm/"]
    for i, name in enumerate(subs):
        branch = "└──" if i == len(subs) - 1 else "├──"
        blurb = _first_line(importlib.import_module(f"torchebm.{name}"))
        lines.append(f"{branch} {name + '/':<14} # {blurb}")
    lines.append("```")
    return "\n".join(lines)


def _components_list() -> str:
    r"""Plain-text list of the public classes per subpackage, for llms.txt."""
    lines = ["Key components:"]
    for name in (*PACKAGES, "models"):
        classes = ", ".join(c.__name__ for c in _concrete(_exported_classes(f"torchebm.{name}")))
        lines.append(f"- {name.capitalize()}: {classes}")
    return "\n".join(lines)


def _safe(render, *args) -> str:
    try:
        return render(*args)
    except Exception as exc:  # noqa: BLE001
        logger.warning("gen_diagrams: could not render %s%s (%s)", render.__name__, args, exc)
        return ""


def on_config(config):
    llmstxt = config.plugins.get("llmstxt")
    if llmstxt is not None and llmstxt.config.markdown_description:
        llmstxt.config.markdown_description = LIST_MARKER.sub(
            lambda _: _safe(_components_list), llmstxt.config.markdown_description
        )
    return config


def on_page_markdown(markdown: str, page, config, files) -> str:
    markdown = MARKER.sub(lambda _: _safe(_components_diagram, page.file.src_uri), markdown)
    markdown = TABLE_MARKER.sub(lambda match: _safe(_table, match.group(1)), markdown)
    markdown = CARDS_MARKER.sub(lambda _: _safe(_components_cards, page.file.src_uri), markdown)
    return TREE_MARKER.sub(lambda _: _safe(_packages_tree), markdown)
