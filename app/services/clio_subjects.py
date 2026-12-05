"""
Picks the subjects Clio asks Mnemosyne about, from the text a request is about. Pure.

Candidates come from the Ask instruction, the selection, the doc title and the headings, in that order:
identifiers in code spans (`backticks` or <code>) first, then capitalised names (a capitalised word that does
not start a sentence, or a CamelCase word). Simple plurals are singularised (Workspaces -> Workspace,
Categories -> Category) and each subject is kept once, so the first ones are the most specific.
"""

import html
import re
from typing import Iterable, List, Optional, Sequence

_BACKTICK_SPAN = re.compile(r"`([^`\n]+)`")
_CODE_ELEMENT = re.compile(r"<code\b[^>]*>(.*?)</code\s*>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
_BLOCK_END = re.compile(r"</(?:p|h[1-6]|li|blockquote|pre|div)\s*>|<br\s*/?>", re.IGNORECASE)
# An identifier, optionally with a namespace or member part: model:Workspace, Gaia\Model, user.name, is_deleted.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:(?:::|[:.\\])[A-Za-z_][A-Za-z0-9_]*)*")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_SENTENCE_END = re.compile(r"[.!?:;]\s*$|^\s*$")
_CAMEL = re.compile(r"[a-z0-9][A-Z]")
_COMMON = frozenset("""
    a an the this that these those it its i we you he she they my our your their his her
    and or but nor so yet if then else when while for of on in at to by with from as is are be was were
    add write rewrite make use list explain describe summarise summarize fix change update keep remove show
    please also all any each every some no not new note see here there what which who how why where
    yes ok todo tbd n/a
""".split())


def extract_subjects(title: str = "", instruction: str = "", selection_html: str = "",
                     headings: Optional[Sequence[str]] = None, limit: Optional[int] = None) -> List[str]:
    """The subjects, the most specific first; at most limit of them when it is given."""
    sources = [instruction or "", _block_text(selection_html or ""), title or "", *(headings or [])]
    candidates = [*(c for text in sources for c in _code_spans(text)),
                  *(n for text in sources for n in _capitalised_names(_without_code(text)))]
    subjects = list(dict.fromkeys(_singular(c) for c in candidates if c))
    return subjects[:limit] if limit is not None else subjects


def _block_text(fragment: str) -> str:
    """The selection's text, one line per block, with <code> kept as backtick spans for the name pass."""
    text = _CODE_ELEMENT.sub(lambda m: f"`{_TAG.sub('', m.group(1))}`", fragment)
    text = _BLOCK_END.sub("\n", text)
    return html.unescape(_TAG.sub("", text))


def _code_spans(text: str) -> Iterable[str]:
    for match in _BACKTICK_SPAN.finditer(text):
        yield from _identifiers(match.group(1))


def _identifiers(code: str) -> Iterable[str]:
    for match in _IDENTIFIER.finditer(code):
        identifier = match.group(0)
        if len(identifier) > 1 and identifier.lower() not in _COMMON:
            yield identifier


def _without_code(text: str) -> str:
    return _BACKTICK_SPAN.sub(" . ", text)


def _capitalised_names(text: str) -> Iterable[str]:
    for line in text.splitlines():
        for match in _WORD.finditer(line):
            word = match.group(0)
            if len(word) < 2 or not word[0].isupper() or word.lower() in _COMMON or word.isupper() and len(word) < 3:
                continue
            starts_sentence = bool(_SENTENCE_END.search(line[:match.start()]))
            if not starts_sentence or _CAMEL.search(word):
                yield word


def _singular(word: str) -> str:
    """Workspaces -> Workspace, Categories -> Category, Addresses -> Address; status, class, analysis and model:Workspace stay."""
    head, sep, last = word.rpartition(":") if ":" in word else ("", "", word)
    lower = last.lower()
    if len(last) > 4 and lower.endswith("ies"):
        last = last[:-3] + ("Y" if last[-3].isupper() else "y")
    elif len(last) > 5 and lower.endswith("sses"):
        last = last[:-2]
    elif len(last) > 3 and lower.endswith("s") and not lower.endswith(("ss", "us", "is")):
        last = last[:-1]
    return f"{head}{sep}{last}"
