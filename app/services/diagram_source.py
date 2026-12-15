"""
Tags a model writes unescaped inside a diagram's source (Deltos schema v2) that are
part of that source, not HTML: Mermaid's line break inside a label. Both the
sanitizer and the HTML-to-ProseMirror builder keep them as text inside a diagram.
"""

from typing import Optional

_SOURCE_TAGS = {"br": "<br/>"}


def diagram_source_for_tag(tag: str) -> Optional[str]:
    """The diagram source text an unescaped tag inside a diagram stands for, or None when it is not source."""
    return _SOURCE_TAGS.get(tag)
