"""
The diagram block's language marker in HTML (Deltos schema v2).

Deltos keeps a diagram as its source text in a `diagram` block (Mermaid for
now). In the HTML Clio exchanges with the model a diagram is a code block whose
`<code>` carries `class="language-<language>"`, the same shape Deltos's v1 to v2
migration turns into a diagram. Only a known language counts: any other class
leaves an ordinary code block.
"""

from typing import Optional

DIAGRAM_LANGUAGES = ("mermaid",)
DEFAULT_DIAGRAM_LANGUAGE = DIAGRAM_LANGUAGES[0]
_PREFIX = "language-"


def diagram_language(code_class: Optional[str]) -> Optional[str]:
    """The diagram language a `<code>` class names (any of its tokens, as highlighters add their own), ignoring
    case; None when no token names one."""
    for token in (code_class or "").lower().split():
        if token.startswith(_PREFIX) and token[len(_PREFIX):] in DIAGRAM_LANGUAGES:
            return token[len(_PREFIX):]
    return None


def diagram_class(language: Optional[str]) -> str:
    """The `<code>` class of a diagram in this language; a language Deltos does not know is the default one."""
    return _PREFIX + (language if language in DIAGRAM_LANGUAGES else DEFAULT_DIAGRAM_LANGUAGE)
