"""
The doc as an agent session sees it through the change feed (hermes collab/docs/agent-intents-contract.md
§1.7): the accepted-view blocks in document order, the pending suggestions and the notes, built from
`snapshot` and kept up to date with `changes`.

Hashes, text and nodes are copied from the server, never computed. A `changes` whose seq does not follow
the last one leaves the view out of sync (in_sync False) until the next `snapshot` resyncs it.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from app.schemas.collab_intents import ReadEntry


@dataclass(frozen=True)
class FeedBlock:
    block_id: str
    hash: str
    type: str
    text: str
    node: dict
    parent_id: Optional[str]

    @classmethod
    def from_frame(cls, frame: dict) -> "FeedBlock":
        return cls(block_id=frame["blockId"], hash=frame["hash"], type=frame.get("type") or "",
                   text=frame.get("text") or "", node=frame.get("node") or {}, parent_id=frame.get("parentId"))


class DocView:
    """Owns the feed's picture of one doc. Suggestions and notes are kept as the server sends them (dicts)."""

    def __init__(self):
        self.seq: Optional[int] = None
        self.in_sync = False
        self._order: List[str] = []
        self._blocks: Dict[str, FeedBlock] = {}
        self._suggestions: Dict[str, dict] = {}
        self._notes: Dict[str, dict] = {}

    @property
    def blocks(self) -> List[FeedBlock]:
        return [self._blocks[block_id] for block_id in self._order]

    def block(self, block_id: str) -> Optional[FeedBlock]:
        return self._blocks.get(block_id)

    @property
    def suggestions(self) -> List[dict]:
        return list(self._suggestions.values())

    @property
    def notes(self) -> List[dict]:
        return list(self._notes.values())

    def read_set(self, block_ids: Iterable[str]) -> List[ReadEntry]:
        """The read set of these blocks as the view holds them now; KeyError for a block it doesn't have."""
        return [ReadEntry(block_id, self._blocks[block_id].hash) for block_id in block_ids]

    def apply_snapshot(self, frame: dict) -> None:
        blocks = [FeedBlock.from_frame(block) for block in frame.get("blocks") or []]
        self._order = [block.block_id for block in blocks]
        self._blocks = {block.block_id: block for block in blocks}
        self._suggestions = {entry["id"]: entry for entry in frame.get("suggestions") or []}
        self._notes = {entry["id"]: entry for entry in frame.get("notes") or []}
        self.seq = frame.get("seq")
        self.in_sync = True

    def apply_changes(self, frame: dict) -> bool:
        """Applies a `changes` that follows the last seq; returns False (and leaves the view out of sync) for
        one that doesn't, which is then ignored until a snapshot."""
        seq = frame.get("seq")
        if not self.in_sync or self.seq is None or seq != self.seq + 1:
            self.in_sync = False
            return False
        for change in frame.get("blocks") or []:
            self._apply_block(change)
        _apply_by_id(self._suggestions, frame.get("suggestions") or [])
        _apply_by_id(self._notes, frame.get("notes") or [])
        self.seq = seq
        return True

    def _apply_block(self, change: dict) -> None:
        block_id = change["blockId"]
        if block_id in self._blocks:
            self._order.remove(block_id)
            del self._blocks[block_id]
        if change.get("op") == "delete":
            return
        after = change.get("after")
        index = self._order.index(after) + 1 if after in self._blocks else 0
        self._order.insert(index, block_id)
        self._blocks[block_id] = FeedBlock.from_frame(change)


def _apply_by_id(entries: Dict[str, dict], changes: List[dict]) -> None:
    for change in changes:
        if change.get("op") == "delete":
            entries.pop(change.get("id"), None)
        else:
            entry = {key: value for key, value in change.items() if key != "op"}
            entries[entry["id"]] = entry
