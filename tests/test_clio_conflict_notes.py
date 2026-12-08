"""Conflict notes from a fake Mnemosyne: a doc claim against a fact lands on the right block; conflicts
that do not involve this doc, Mnemosyne down and stale ones."""

import asyncio

import httpx

from app.adapters.mnemosyne_client import MnemosyneClient
from app.schemas.collab_doc_view import FeedBlock
from app.services.clio_conflict_notes import ClioConflictNotes
from tests.fake_mnemosyne import FakeMnemosyne, evidence

QUOTE = "isArchived | boolean | Hidden from lists"


def claim(doc_id="d-1", quote=QUOTE):
    return {"role": "claim", "predicate": "has_field", "value": {"field": "isArchived"},
            "source": {"type": "doc", "id": doc_id, "projectId": "p", "field": "plainText",
                       "offsetStart": 1, "offsetEnd": 5}, "quote": quote}


def fact():
    return {"role": "fact", "predicate": "has_field", "value": {"field": "isArchived", "present": False},
            "evidence": [evidence(start=1, end=120)]}


def conflict(sides, stale=False):
    return {"id": "cf-1", "kind": "claim_vs_fact", "subject": "model:Workspace", "predicate": "has_field",
            "sides": sides, "indexedAt": "2026-12-05T14:30:04Z", "possiblyStale": stale}


def block(block_id, text):
    return FeedBlock(block_id, "h", "paragraph", text, {}, None)


BLOCKS = [block("b1", "The `Workspace` model"), block("b2", f"Fields: {QUOTE}")]


async def tok(agent_id):
    return "t"


def run(server_setup, url=None):
    async def go():
        async with FakeMnemosyne() as server:
            server_setup(server)
            client = MnemosyneClient(httpx.AsyncClient(timeout=3), url if url is not None else server.url, tok)
            try:
                return await ClioConflictNotes(client).notes("d-1", BLOCKS, "user-7", "agent-1")
            finally:
                await client.aclose()
    return asyncio.run(go())


def test_doc_claim_against_fact_gives_a_note_on_the_right_block():
    notes = run(lambda s: setattr(s, "conflicts", [conflict([claim(), fact()])]))
    assert len(notes) == 1
    note = notes[0]
    assert note.block_id == "b2"
    assert BLOCKS[1].text[note.start:note.end] == QUOTE
    assert QUOTE in note.text and "app/metadata/model/Workspace.php:1-120" in note.text
    assert "Possibly stale" not in note.text


def test_conflict_not_involving_this_doc_gives_no_note():
    assert run(lambda s: setattr(s, "conflicts", [conflict([claim("d-other"), fact()])])) == []


def test_quote_outside_the_target_blocks_gives_no_note():
    assert run(lambda s: setattr(s, "conflicts", [conflict([claim(quote="elsewhere in the doc"), fact()])])) == []


def test_mnemosyne_down_gives_no_note():
    assert run(lambda s: setattr(s, "fail_with", 503)) == []
    assert run(lambda s: None, url="") == []


def test_stale_is_flagged():
    notes = run(lambda s: setattr(s, "conflicts", [conflict([claim(), fact()], stale=True)]))
    assert "Possibly stale" in notes[0].text
