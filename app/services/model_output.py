"""
Small helpers that clean a model's raw text before a service parses it.
"""

import re

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


def strip_code_fence(text: str) -> str:
    """Return the body of a reply wrapped in one Markdown code fence, else the reply unchanged."""
    match = _FENCE.match(text)
    return match.group(1) if match else text


_FENCE_OPEN = re.compile(r"^\s*```[a-zA-Z]*[ \t]*\n?")
_FENCE_CLOSE = re.compile(r"\n?```\s*$")


def unfence(text: str, final: bool) -> str:
    """A streamed reply without a Markdown code fence around it; only the opening one while it is still being
    written (final False)."""
    text = _FENCE_OPEN.sub("", text, count=1)
    return _FENCE_CLOSE.sub("", text, count=1) if final else text
