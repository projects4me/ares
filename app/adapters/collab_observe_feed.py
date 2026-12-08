"""
Maps an observe session's feed (hermes collab/docs/agent-intents-contract.md §1.7, with the authors and `by` of
Hermes D-037) to Clio's observe types (schemas.clio_observe). Pure functions over the frame and the DocView it was
applied to; no network, no logging of content.

- snapshot_of: every block with its authors, in document order.
- batch_of: one ObservedChange per person in a block upsert's `by`, with the block's top-level neighbours in the
  view; upserts nobody (only agents, restores) touched and deletes are left out. None when no person changed a block.
"""

from typing import FrozenSet, List, Optional, Tuple

from app.schemas.clio_observe import ObservedBatch, ObservedBlock, ObservedChange, ObservedSnapshot
from app.schemas.collab_doc_view import DocView


def snapshot_of(doc_id: str, frame: dict, view: DocView) -> ObservedSnapshot:
    blocks = tuple(ObservedBlock(block["blockId"], block.get("text") or "", block.get("hash") or "",
                                 _people(block.get("authors")))
                   for block in _blocks(frame))
    return ObservedSnapshot(doc_id, blocks, pending_block_ids(view))


def batch_of(doc_id: str, frame: dict, view: DocView) -> Optional[ObservedBatch]:
    changes: List[ObservedChange] = []
    for block in _blocks(frame):
        if block.get("op") == "delete":
            continue
        authors = _people(block.get("authors"))
        neighbours = _neighbours(view, block["blockId"])
        for person in _ordered_people(block.get("by")):
            changes.append(ObservedChange(block_id=block["blockId"], text=block.get("text") or "",
                                          hash=block.get("hash") or "", authors=authors, by=person,
                                          neighbours=neighbours))
    if not changes:
        return None
    return ObservedBatch(doc_id, tuple(changes), pending_block_ids(view))


def pending_block_ids(view: DocView) -> FrozenSet[str]:
    """The blocks inside a pending suggestion (Clio does not act there)."""
    return frozenset(block_id for suggestion in view.suggestions for block_id in suggestion.get("blockIds") or []
                     if isinstance(block_id, str))


def _blocks(frame: dict) -> List[dict]:
    """The frame's well-formed blocks (a dict with a string blockId); a malformed one is skipped, not fatal."""
    blocks = frame.get("blocks")
    return [block for block in blocks if isinstance(block, dict) and isinstance(block.get("blockId"), str)
            and block["blockId"]] if isinstance(blocks, list) else []


def _neighbours(view: DocView, block_id: str) -> Tuple[str, ...]:
    """The top-level blocks right before and after this one, as the view orders them now."""
    order = [block.block_id for block in view.blocks if block.parent_id is None or block.block_id == block_id]
    if block_id not in order:
        return ()
    index = order.index(block_id)
    return tuple(order[i] for i in (index - 1, index + 1) if 0 <= i < len(order))


def _people(value) -> FrozenSet[str]:
    return frozenset(_ordered_people(value))


def _ordered_people(value) -> List[str]:
    people: List[str] = []
    for person in value if isinstance(value, list) else []:
        if isinstance(person, str) and person and person not in people:
            people.append(person)
    return people
