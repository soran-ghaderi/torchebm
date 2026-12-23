"""Give PyMdown's build-time highlighter more specific tokens for code examples."""

from itertools import chain, pairwise

from pygments.filter import Filter
from pygments.token import Name, Operator, Punctuation, Text


class PythonNames(Filter):
    """Distinguish calls and named arguments from ordinary variable references."""

    def filter(self, lexer, stream):
        depth = 0
        for (kind, value), following in pairwise(chain(stream, [(None, "")])):
            if kind is Punctuation:
                depth += (value == "(") - (value == ")")
            elif kind is Name:
                if following == (Punctuation, "("):
                    kind = Name.Function
                elif depth > 0 and following == (Operator, "="):
                    kind = Name.Attribute
                elif value.isupper():
                    kind = Name.Constant
            yield kind, value


class ShellCommands(Filter):
    """Highlight commands and flags that the shell lexer leaves as plain text."""

    def filter(self, lexer, stream):
        line_start = True
        for kind, value in stream:
            if kind is Text and value.strip():
                if line_start:
                    kind = Name.Function
                elif value.startswith("-"):
                    kind = Name.Attribute
            if "\n" in value:
                line_start = True
            elif value.strip():
                line_start = False
            yield kind, value


def on_config(config):
    highlight = config.mdx_configs["pymdownx.highlight"]
    languages = highlight.setdefault("extend_pygments_lang", [])
    for name, token_filter in (
        ("python", PythonNames()),
        ("py", PythonNames()),
        ("bash", ShellCommands()),
        ("sh", ShellCommands()),
        ("shell", ShellCommands()),
    ):
        languages.append({"name": name, "lang": name, "options": {"filters": [token_filter]}})
