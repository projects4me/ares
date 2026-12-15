"""
The messages of the collab server's agent intent API (hermes collab/docs/agent-intents-contract.md
Part 1) as Ares types: what `ready` grants, the changes of a `propose`, what each request answers and
the events the server sends on its own.

The gateway (adapters.collab_intents) turns them into frames; the Clio services use them through the
port (services.collab_ports), so they live outside both.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union

PROTOCOL_VERSION = 1
# The Deltos editor schema Clio reads and writes; the collab server accepts only its own version (v2: diagram block).
SCHEMA_VERSION = 2

NOTE_SEVERITIES = ("info", "warning")
STOP_REASONS = ("done", "cancelled", "failed")


@dataclass(frozen=True)
class Limits:
    """The `limits` of `ready` (§1.2); the defaults are the contract's."""

    max_frame_bytes: int = 262144
    max_changes_per_propose: int = 50
    max_stream_updates_per_second: int = 10
    lease_edits: int = 5
    max_open_suggestions: int = 20
    max_open_notes: int = 100
    max_open_streams: int = 2
    max_leases: int = 5

    @classmethod
    def from_frame(cls, limits: Optional[dict]) -> "Limits":
        limits = limits or {}
        defaults = cls()

        def read(name: str, default: int) -> int:
            value = limits.get(name)
            return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else default

        return cls(
            max_frame_bytes=read("maxFrameBytes", defaults.max_frame_bytes),
            max_changes_per_propose=read("maxChangesPerPropose", defaults.max_changes_per_propose),
            max_stream_updates_per_second=read("maxStreamUpdatesPerSecond", defaults.max_stream_updates_per_second),
            lease_edits=read("leaseEdits", defaults.lease_edits),
            max_open_suggestions=read("maxOpenSuggestions", defaults.max_open_suggestions),
            max_open_notes=read("maxOpenNotes", defaults.max_open_notes),
            max_open_streams=read("maxOpenStreams", defaults.max_open_streams),
            max_leases=read("maxLeases", defaults.max_leases),
        )


@dataclass(frozen=True)
class Ready:
    """The server accepted the `hello`: the session, the user the agent acts for and the checkpoint taken."""

    session_id: str
    acted_for: Optional[str]  # None for an observe session
    checkpoint_version_id: Optional[str]
    limits: Limits


@dataclass(frozen=True)
class ReadEntry:
    """One block of a read set, with the hash the agent read in the feed (§1.4); never computed by Ares."""

    block_id: str
    hash: str

    def to_frame(self) -> dict:
        return {"blockId": self.block_id, "hash": self.hash}


# The four changes of a `propose` (§1.5). content is a list of ProseMirror JSON block nodes.

@dataclass(frozen=True)
class InsertBlocks:
    after: Optional[str]
    content: List[dict]

    def to_frame(self) -> dict:
        return {"op": "insertBlocks", "after": self.after, "content": self.content}


@dataclass(frozen=True)
class ReplaceText:
    block_id: str
    start: int
    end: int
    text: str

    def to_frame(self) -> dict:
        return {"op": "replaceText", "blockId": self.block_id, "from": self.start, "to": self.end, "text": self.text}


@dataclass(frozen=True)
class DeleteBlocks:
    block_ids: List[str]

    def to_frame(self) -> dict:
        return {"op": "deleteBlocks", "blockIds": list(self.block_ids)}


@dataclass(frozen=True)
class ReplaceBlocks:
    block_ids: List[str]
    content: List[dict]

    def to_frame(self) -> dict:
        return {"op": "replaceBlocks", "blockIds": list(self.block_ids), "content": self.content}


Change = Union[InsertBlocks, ReplaceText, DeleteBlocks, ReplaceBlocks]


@dataclass(frozen=True)
class Quote:
    """A plain-text range of a block, as in replaceText."""

    start: int
    end: int

    def to_frame(self) -> dict:
        return {"from": self.start, "to": self.end}


# What the requests answer (`ok`, §1.3).

@dataclass(frozen=True)
class Proposed:
    suggestion_ids: List[str]
    block_ids: List[str]


@dataclass(frozen=True)
class StreamStarted:
    suggestion_id: str
    block_id: str
    lease_id: str


@dataclass(frozen=True)
class StreamUpdated:
    """coalesced: a later update replaced this one, at the server or in the client's pacing (then not sent)."""

    coalesced: bool = False


@dataclass(frozen=True)
class LeaseGranted:
    lease_id: str
    edits_left: int


# Events the server sends without a ref, in the order received.

@dataclass(frozen=True)
class SuggestionDecided:
    """A person accepted or rejected one of this session's suggestions. A second event with the same id and a
    reason adds the reason to the decision; it is not a second decision."""

    suggestion_id: str
    state: str
    by: Optional[str]
    reason: Optional[str] = None


@dataclass(frozen=True)
class LeaseEnded:
    """A lease ended without lease.release; stream_id is set when it was a stream's lease (the stream is gone)."""

    lease_id: str
    reason: str
    stream_id: Optional[str] = None


@dataclass(frozen=True)
class Stopped:
    reason: str


@dataclass(frozen=True)
class Closed:
    """The socket closed; the last event of a session. cause is the error it closed with, if any."""

    close_code: Optional[int]
    reason: str = ""
    cause: Optional[Exception] = field(default=None, compare=False)


SessionEvent = Union[SuggestionDecided, LeaseEnded, Stopped, Closed]
