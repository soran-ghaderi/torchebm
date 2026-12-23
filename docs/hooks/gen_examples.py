r"""Generate the example pages and navigation for Zensical.

Each meta.yaml identifies an example and supplies navigation and test
metadata. The entrypoint's module docstring supplies the table summary
(first line) and page introduction (remaining paragraphs). Parsing the
source keeps examples out of the build process.

Group pages combine their optional index.md with a table of examples.
"""

import ast
import logging
import re
from dataclasses import dataclass
from functools import cached_property
from math import inf
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT_DIR / "examples"
DOCS_DIR = ROOT_DIR / "docs"

DEFAULT_BRANCH = "master"
META_FILE = "meta.yaml"
INDEX_FILE = "index.md"  # a folder's prose, mirroring the docs/ convention
EXCLUDE_DIRS = {"__pycache__", "vendor", "assets", "configs"}
EXCLUDE_CODE = {"plot.py"}  # plotting scripts: kept in the repository, not shown on the example page
CODE_SUFFIXES = (".py", ".sh")
LANGUAGE_ALIASES = {"yml": "yaml", "md": "markdown", "py": "python", "sh": "bash"}
LEVELS = ("intro", "intermediate", "advanced")
TIER_ICONS = {
    "00-foundations": "material/layers-outline",
    "10-sampling": "material/chart-scatter-plot",
    "20-training": "material/tune",
    "90-showcase": "material/play-box-outline",
}


def _title(text: str) -> str:
    text = text.replace("_", " ").replace("-", " ").replace("/", " - ").title()
    subs = {
        "api": "API", "cli": "CLI", "cpu": "CPU", "gpu": "GPU",
        "ode": "ODE", "sde": "SDE", "hmc": "HMC", "mcmc": "MCMC", "mc": "MC",
        "ebm": "EBM", "mlp": "MLP", "eqm": "EqM", "cfg": "CFG", "dsm": "DSM",
        "ssm": "SSM", "pcd": "PCD", "cd": "CD", "sm": "SM", "ema": "EMA",
        "nfe": "NFE", "ood": "OOD", "2d": "2D", "3d": "3D",
        "json": "JSON", "yaml": "YAML", "toml": "TOML",
    }
    for pattern, repl in subs.items():
        text = re.sub(rf"\b{pattern}\b", repl, text, flags=re.IGNORECASE)
    return text


def _level_symbol(level: str) -> str:
    r"""Level badge in the style of the mkdocstrings symbol badges; labels and colors live in ``extra.css``."""
    if level not in LEVELS:
        return ""
    return f'<code class="doc-symbol doc-symbol-nav doc-symbol-{level}" title="{level}"></code>'


def _nav_label(segment: str) -> str:
    r"""Pretty label for a folder segment: drop the numeric ``NN-`` prefix."""
    return _title(re.sub(r"^\d+[-_]", "", segment))


def _fence_for(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _github_url(base: str, path: Path) -> str:
    slug = "tree" if path.is_dir() else "blob"
    rel = path.relative_to(ROOT_DIR).as_posix()
    return f"{base}/{slug}/{DEFAULT_BRANCH}/{rel}"


def _fix_relative_links(content: str, src_file: Path, base: str) -> str:
    r"""Keep generated example links on the site and link other repository files to GitHub."""
    link_pattern = r"\[([^\]]*)\]\((?!(?:https?|ftp)://|#)([^)]+)\)"

    def replace_link(match: re.Match) -> str:
        text = match.group(1)
        resolved = (src_file.parent / match.group(2)).resolve()
        if not resolved.exists():
            return match.group(0)
        if resolved.is_relative_to(EXAMPLES_DIR):
            if resolved.name == INDEX_FILE:
                return match.group(0)
            if (resolved / META_FILE).is_file():
                return f"[{text}]({match.group(2).rstrip('/')}.md)"
        try:
            resolved.relative_to(ROOT_DIR)
        except ValueError:
            return match.group(0)
        return f"[{text}]({_github_url(base, resolved)})"

    return re.sub(link_pattern, replace_link, content)


def _render_code_block(file: Path, text: str) -> str:
    ext = file.suffix[1:].lower()
    lang = LANGUAGE_ALIASES.get(ext, ext)
    fence = _fence_for(text)
    return f'{fence}{lang} title="{file.name}"\n{text.rstrip()}\n{fence}'


@dataclass
class Example:
    path: Path  # the example folder (contains meta.yaml)

    @cached_property
    def meta(self) -> dict[str, Any]:
        f = self.path / META_FILE
        try:
            return yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:  # noqa: BLE001
            logger.warning("gen_examples: bad %s (%s)", f, exc)
            return {}

    @cached_property
    def order(self) -> float:
        value = self.meta.get("order")
        return float(value) if isinstance(value, (int, float)) else inf

    @cached_property
    def source(self) -> tuple[str, str]:
        r"""Read the entrypoint once and separate its module docstring from the code."""
        path = self.path / self.entrypoint
        text = path.read_text(encoding="utf-8")
        if path.suffix != ".py":
            return "", text
        module = ast.parse(text, filename=str(path))
        docstring = ast.get_docstring(module)
        if docstring is None:
            return "", text
        node = module.body[0]
        lines = text.splitlines(keepends=True)
        del lines[node.lineno - 1:node.end_lineno]
        return docstring, "".join(lines).lstrip("\n")

    @cached_property
    def summary(self) -> str:
        return self.source[0].partition("\n")[0]

    @cached_property
    def difficulty(self) -> str:
        return str(self.meta.get("difficulty", "")).strip().lower()

    @cached_property
    def status(self) -> str:
        return str(self.meta.get("status", "")).strip().lower()

    @cached_property
    def tags(self) -> list[str]:
        tags = self.meta.get("tags") or []
        return [str(t) for t in tags] if isinstance(tags, list) else []

    @cached_property
    def entrypoint(self) -> str:
        return str(self.meta.get("entrypoint", "main.py"))

    @cached_property
    def title(self) -> str:
        return self.meta.get("title") or _nav_label(self.path.name)

    @cached_property
    def code_files(self) -> list[Path]:
        files = [
            f for f in self.path.iterdir()
            if f.is_file()
            and f.suffix.lower() in CODE_SUFFIXES
            and f.name != META_FILE
            and f.name not in EXCLUDE_CODE
        ]
        ep = self.entrypoint
        return sorted(files, key=lambda f: (f.name != ep, f.name != "main.py", f.name))

    def _badge_line(self, base: str) -> str:
        bits: list[str] = []
        if self.difficulty:
            bits.append(_level_symbol(self.difficulty) or self.difficulty)
        if self.status and self.status != "stable":
            bits.append(self.status)
        bits.append(f"[Source]({_github_url(base, self.path / self.entrypoint)})")
        return " · ".join(bits)

    def _run_block(self) -> str:
        rel = self.path.relative_to(ROOT_DIR).as_posix()
        return f"```bash\npython {rel}/{self.entrypoint}\n```"

    def _render_code_sections(self) -> str:
        parts: list[str] = []
        heading = len(self.code_files) > 1
        for file in self.code_files:
            if heading:
                parts.append(f"## {file.name}")
                parts.append("")
            text = self.source[1] if file.name == self.entrypoint else file.read_text(encoding="utf-8")
            parts.append(_render_code_block(file, text))
            parts.append("")
        return "\n".join(parts)

    def generate(self, base: str) -> str:
        front: dict[str, Any] = {"title": self.title}
        if self.summary:
            front["description"] = self.summary
        if self.tags:
            front["tags"] = self.tags
        parts = ["---", yaml.safe_dump(front, sort_keys=False).strip(), "---", ""]
        parts += [f"# {self.title}", ""]
        parts += [self._badge_line(base), ""]
        docstring, _ = self.source
        intro = docstring.partition("\n")[2].strip() or self.summary
        if intro:
            parts += [_fix_relative_links(intro, self.path / self.entrypoint, base), ""]
        parts += [self._run_block(), ""]
        code = self._render_code_sections()
        if code:
            parts += [code]
        return "\n".join(parts)


def _collect(directory: Path, out: list[Example]) -> None:
    for sub in sorted(p for p in directory.iterdir() if p.is_dir()):
        if sub.name in EXCLUDE_DIRS or sub.name.startswith((".", "_")):
            continue
        if (sub / META_FILE).exists():
            out.append(Example(path=sub))
        else:
            _collect(sub, out)


def _discover_examples() -> list[Example]:
    if not EXAMPLES_DIR.exists():
        return []
    examples: list[Example] = []
    _collect(EXAMPLES_DIR, examples)
    return examples


def _doc_src_path(example: Example) -> str:
    rel = example.path.relative_to(EXAMPLES_DIR)
    return f"examples/{rel.as_posix()}.md"


def _render_table(items: list[tuple[str, Example]], directory: str) -> str:
    if not items:
        return ""
    prefix = f"examples/{directory}/"
    lines = ["| Example | Summary | Level |", "| --- | --- | --- |"]
    for src, ex in sorted(items, key=lambda it: (it[1].order, it[0])):
        rel = src[len(prefix):] if src.startswith(prefix) else Path(src).name
        level = _level_symbol(ex.difficulty) or ex.difficulty
        if ex.status and ex.status != "stable":
            level = f"{level} ({ex.status})" if level else ex.status
        lines.append(f"| [{ex.title}]({rel}) | {ex.summary} | {level} |")
    return "\n".join(lines)


def _render_index(directory: str, items: list[tuple[str, Example]], base: str) -> str:
    r"""Index page of a tier or section folder: its ``index.md`` prose, then a table of its examples."""
    readme = EXAMPLES_DIR / directory / INDEX_FILE
    if readme.exists():
        head = _fix_relative_links(readme.read_text(encoding="utf-8").rstrip(), readme, base)
    else:
        head = f"# {_nav_label(Path(directory).name)}"
    if icon := TIER_ICONS.get(directory):
        head = f"---\nicon: {icon}\n---\n\n{head}"
    table = _render_table(items, directory)
    return head + ("\n\n" + table if table else "") + "\n"


def _render_overview(base: str) -> str:
    r"""Render the Examples landing page from examples/index.md."""
    readme = EXAMPLES_DIR / INDEX_FILE
    if not readme.exists():
        return "# Examples\n"
    body = _fix_relative_links(readme.read_text(encoding="utf-8").rstrip(), readme, base)
    front = "---\ntitle: Examples\nicon: material/code-tags\n---\n\n"
    return front + body + "\n"


def _eff_order(value: Any, order_map: dict[str, float]) -> float:
    if isinstance(value, str):
        return order_map.get(value, inf)
    return min((_eff_order(v, order_map) for v in value.values()), default=inf)


def _tree_to_nav(
    tree: dict[str, Any], prefix: str, order_map: dict[str, float], title_map: dict[str, str]
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for name, value in sorted(tree.items(), key=lambda kv: (_eff_order(kv[1], order_map), kv[0])):
        if isinstance(value, str):
            items.append({title_map.get(value) or _nav_label(Path(name).stem): value})
        else:
            section = f"{prefix}{name}/"
            children = _tree_to_nav(value, section, order_map, title_map)
            label = _nav_label(name)
            items.append({label: [f"{section}{INDEX_FILE}", *children]})
    return items


def _build_entries(
    category: str, src_uris: list[str], order_map: dict[str, float], title_map: dict[str, str]
) -> list[dict[str, Any]]:
    prefix = f"examples/{category}/"
    tree: dict[str, Any] = {}
    for src in src_uris:
        rel = src[len(prefix):] if src.startswith(prefix) else Path(src).name
        parts = rel.split("/")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = src
    return _tree_to_nav(tree, prefix, order_map, title_map)


def _build_examples_section(
    existing_children: list[Any],
    by_category: dict[str, list[str]],
    order_map: dict[str, float],
    title_map: dict[str, str],
) -> list[Any]:
    result: list[Any] = []
    used: set[str] = set()

    for child in existing_children:
        if isinstance(child, dict) and len(child) == 1:
            (label, target), = child.items()
            parts = str(target).split("/")
            if len(parts) == 3 and parts[0] == "examples" and parts[2] == "index.md":
                category = parts[1]
                used.add(category)
                srcs = by_category.get(category, [])
                entries = _build_entries(category, srcs, order_map, title_map)
                result.append({label: [target, *entries]})
                continue
        result.append(child)

    for category in sorted(c for c in by_category if c not in used):
        label = _nav_label(category)
        result.append({label: _build_entries(category, by_category[category], order_map, title_map)})

    return result


def _examples_nav_tiers(nav: list[Any]) -> list[str]:
    r"""Tier categories referenced as ``examples/<cat>/index.md`` in the nav."""
    tiers: list[str] = []
    for item in nav:
        if isinstance(item, dict) and "Examples" in item:
            for child in item["Examples"]:
                if isinstance(child, dict) and len(child) == 1:
                    (_, target), = child.items()
                    parts = str(target).split("/")
                    if len(parts) == 3 and parts[0] == "examples" and parts[2] == "index.md":
                        tiers.append(parts[1])
    return tiers


def _inject_nav(
    config: Any, by_category: dict[str, list[str]], order_map: dict[str, float], title_map: dict[str, str]
) -> None:
    nav = config.get("nav") or []
    new_nav: list[Any] = []
    for item in nav:
        if isinstance(item, dict) and "Examples" in item:
            section = _build_examples_section(item["Examples"], by_category, order_map, title_map)
            new_nav.append({"Examples": section})
        else:
            new_nav.append(item)
    config["nav"] = new_nav


def generate_pages(config: Any) -> dict[str, str]:
    r"""Build the examples navigation and return Markdown keyed by source URI."""
    base = str(config.get("repo_url") or "").rstrip("/")
    pages = {}

    order_map: dict[str, float] = {}
    title_map: dict[str, str] = {}
    by_dir: dict[str, list[tuple[str, Example]]] = {}

    for example in _discover_examples():
        src = _doc_src_path(example)
        if (DOCS_DIR / src).exists():
            continue  # curated on-disk page wins
        pages[src] = example.generate(base)
        order_map[src] = example.order
        title_map[src] = example.title
        folders = src.split("/")[1:-1]
        for depth in range(1, len(folders) + 1):
            by_dir.setdefault("/".join(folders[:depth]), []).append((src, example))
    by_cat = {directory: items for directory, items in by_dir.items() if "/" not in directory}

    # Section overview (from examples/index.md) and one index page per tier and
    # section folder (its index.md + the example table). A curated on-disk
    # page, should one ever be added, still wins.
    if not (DOCS_DIR / "examples/index.md").exists():
        pages["examples/index.md"] = _render_overview(base)

    nav = config.get("nav") or []
    for directory in dict.fromkeys(_examples_nav_tiers(nav) + list(by_dir)):
        idx = f"examples/{directory}/index.md"
        if idx in pages or (DOCS_DIR / idx).exists():
            continue
        pages[idx] = _render_index(directory, by_dir.get(directory, []), base)

    by_category_uris = {cat: [src for src, _ in items] for cat, items in by_cat.items()}
    _inject_nav(config, by_category_uris, order_map, title_map)
    logger.info(
        "gen_examples: prepared %d example pages across %d tiers",
        sum(len(v) for v in by_cat.values()), len(by_cat),
    )
    return pages
