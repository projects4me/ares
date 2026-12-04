"""
What the Ask prompt and the write need from the doc view, as pure functions: the selected blocks, where the
answer goes, the text around the selection and the headings above it.

Env (how much of the doc goes to the model):
- CLIO_ASK_BEFORE_CHARS: doc text kept before the selection, the end nearest it (default 2000)
- CLIO_ASK_AFTER_CHARS: doc text kept after the selection, the start nearest it (default 500)
Without a selection the whole doc is the text before, cut the same way.
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

from app.schemas.collab_doc_view import DocView, FeedBlock
from app.services.prosemirror_html import nodes_to_html

DEFAULT_BEFORE_CHARS = 2000
DEFAULT_AFTER_CHARS = 500
HEADING_LEVELS = 3


class SelectionGone(Exception):
    """A selected block is no longer in the doc."""


@dataclass(frozen=True)
class ContextLimits:
    before_chars: int = DEFAULT_BEFORE_CHARS
    after_chars: int = DEFAULT_AFTER_CHARS

    @classmethod
    def from_env(cls) -> "ContextLimits":
        return cls(_positive_int("CLIO_ASK_BEFORE_CHARS", DEFAULT_BEFORE_CHARS),
                   _positive_int("CLIO_ASK_AFTER_CHARS", DEFAULT_AFTER_CHARS))


@dataclass(frozen=True)
class AskContext:
    """What one attempt works from, read off one view."""

    selection_ids: List[str]  # in doc order; empty without a selection
    selection_html: str
    before: str
    after: str
    heading_path: List[str]
    after_block_id: Optional[str]  # where the answer goes: after this block (None: at the start of an empty doc)
    read_ids: List[str]


def build_context(view: DocView, block_ids: Optional[Sequence[str]], limits: ContextLimits) -> AskContext:
    blocks = view.blocks
    positions = {block.block_id: index for index, block in enumerate(blocks)}
    wanted = list(dict.fromkeys(block_ids or []))
    if any(block_id not in positions for block_id in wanted):
        raise SelectionGone()
    wanted.sort(key=positions.__getitem__)
    if wanted:
        first, last = positions[wanted[0]], positions[wanted[-1]]
        before = _text(blocks[:first])
        after = _text(blocks[last + 1:])
        selection = [blocks[positions[block_id]] for block_id in wanted]
        place, read = wanted[-1], list(wanted)
        headings = _heading_path(blocks[:first])
    else:
        before, after, selection = _text(blocks), "", []
        top = [block for block in blocks if block.parent_id is None]
        place = top[-1].block_id if top else None
        read = [place] if place else []
        headings = _heading_path(blocks)
    return AskContext(
        selection_ids=wanted,
        selection_html=nodes_to_html([block.node for block in selection]),
        before=before[-limits.before_chars:] if before else "",
        after=after[:limits.after_chars],
        heading_path=headings,
        after_block_id=place,
        read_ids=read,
    )


def consecutive_siblings(view: DocView, block_ids: Sequence[str]) -> bool:
    """True when the blocks share a parent and follow each other there, so one deleteBlocks can take them."""
    if not block_ids:
        return False
    chosen = {block_id: view.block(block_id) for block_id in block_ids}
    if any(block is None for block in chosen.values()):
        return False
    parents = {block.parent_id for block in chosen.values()}
    if len(parents) != 1:
        return False
    parent = parents.pop()
    siblings = [block.block_id for block in view.blocks if block.parent_id == parent]
    places = sorted(siblings.index(block_id) for block_id in chosen)
    return places == list(range(places[0], places[0] + len(places)))


def _text(blocks) -> str:
    return "\n".join(block.text for block in blocks if block.text)


def _heading_path(blocks: Sequence[FeedBlock]) -> List[str]:
    """The headings above the selection, one per level, outermost first."""
    path: List[Optional[str]] = [None] * HEADING_LEVELS
    for block in blocks:
        if block.type != "heading":
            continue
        level = (block.node.get("attrs") or {}).get("level", 1)
        level = level if level in range(1, HEADING_LEVELS + 1) else 1
        path[level - 1:] = [block.text] + [None] * (HEADING_LEVELS - level)
    return [heading for heading in path if heading]


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name) or default)
    except ValueError:
        return default
    return value if value > 0 else default
