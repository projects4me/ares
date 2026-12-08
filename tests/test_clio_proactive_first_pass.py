"""Clio's proactive first pass: settling on a fake clock, the rules, and validate. No model or network."""

import asyncio

from app.schemas.clio_observe import ObservedChange
from app.schemas.knowledge import Unavailable, ValidateResult, Violation
from app.services.clio_proactive_rules import ProactiveRules, RuleLimits
from app.services.clio_settle import ChangeSettler

LONG = "This is a sentence that is long enough to matter."


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def change(block="aaaaaaaaaaa1", text=LONG, neighbours=()):
    return ObservedChange(block, text, "h", frozenset({"me"}), "me", tuple(neighbours))


class Knowledge:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def validate(self, draft, acted_for, agent_id, subject=None, repository=None):
        self.calls.append(draft)
        return self.answer


def violation():
    return Violation("f", None, "r", "role", "e", "m", "c", 1, 1)


def result(violations):
    return ValidateResult(None, "ok", not violations, violations, [], False)


def settle(settler, clock, at):
    clock.now = at
    return settler.take_settled("doc", "me")


def test_typing_then_pause_settles():
    clock = Clock()
    settler = ChangeSettler(3, clock)
    settler.observe("doc", change())
    assert settle(settler, clock, 1) == []
    assert len(settle(settler, clock, 3.5)) == 1
    assert settle(settler, clock, 9) == []


def test_continued_typing_waits():
    clock = Clock()
    settler = ChangeSettler(3, clock)
    settler.observe("doc", change())
    clock.now = 2.5
    settler.observe("doc", change())
    assert settle(settler, clock, 4) == []
    assert settler.typing_blocks("doc", "me") == {"aaaaaaaaaaa1"}
    assert len(settle(settler, clock, 6)) == 1


def run(rules, changes, typing=frozenset(), pending=frozenset()):
    return asyncio.run(rules.check("doc", "me", "agent", changes, typing, pending))


def test_short_change_dropped_and_unended_sentence_dropped():
    knowledge = Knowledge(result([]))
    rules = ProactiveRules(knowledge, RuleLimits(40))
    assert run(rules, [change(text="Too short.")]) is None
    assert run(rules, [change(text=LONG[:-1])]) is None
    assert knowledge.calls == []


def test_pending_and_typing_neighbours_drop():
    rules = ProactiveRules(Knowledge(result([])), RuleLimits(10))
    assert run(rules, [change()], pending={"aaaaaaaaaaa1"}) is None
    assert run(rules, [change(neighbours=["bbbbbbbbbbb1"])], typing={"bbbbbbbbbbb1"}) is None
    assert run(rules, [change()]) is not None


def test_violations_attached():
    found = violation()
    candidate = run(ProactiveRules(Knowledge(result([found])), RuleLimits(10)), [change()])
    assert candidate.violations == [found]
    assert candidate.block_ids == ("aaaaaaaaaaa1",)


def test_mnemosyne_down_still_passes():
    candidate = run(ProactiveRules(Knowledge(Unavailable("timeout")), RuleLimits(10)), [change()])
    assert candidate is not None and candidate.violations == []


def test_settle_seconds_from_env_rejects_non_finite(monkeypatch):
    from app.services.clio_settle import DEFAULT_SETTLE_SECONDS, settle_seconds_from_env
    for value in ("inf", "nan", "-1", "0", "x"):
        monkeypatch.setenv("CLIO_PROACTIVE_SETTLE_SECONDS", value)
        assert settle_seconds_from_env() == DEFAULT_SETTLE_SECONDS
    monkeypatch.setenv("CLIO_PROACTIVE_SETTLE_SECONDS", "5")
    assert settle_seconds_from_env() == 5


def test_min_chars_boundary():
    rules = ProactiveRules(Knowledge(result([])), RuleLimits(10))
    assert run(rules, [change(text="123456789.")]) is not None
    assert run(rules, [change(text="12345678.")]) is None
