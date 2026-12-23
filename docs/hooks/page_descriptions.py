r"""MkDocs hook that gives every page its own meta description.

A page without a ``description`` in its front matter gets the first plain
paragraph of its rendered content, cut at a word boundary to 160 characters.
Search engines show this text as the page snippet; without it every page
repeats ``site_description``. The home page keeps ``site_description``.
Paragraphs with math are skipped, since their text is LaTeX source.
"""

import html
import re

from mkdocs.structure.pages import Page

MAX_LENGTH = 160
MIN_LENGTH = 20

_PARAGRAPH = re.compile(r"<p>(.*?)</p>", re.S)
_TAG = re.compile(r"<[^>]+>")


def on_page_content(content: str, page: Page, **kwargs) -> str:
    if page.is_homepage or page.meta.get("description"):
        return content
    for paragraph in _PARAGRAPH.findall(content):
        if "arithmatex" in paragraph:
            continue
        text = " ".join(html.unescape(_TAG.sub("", paragraph)).split()).lstrip("· ")
        if len(text) < MIN_LENGTH:
            continue
        if len(text) > MAX_LENGTH:
            text = text[: MAX_LENGTH - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
        page.meta["description"] = text
        break
    return content
