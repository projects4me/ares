"""Where Clio may act on its own: the doc's AI mode, people's opt-outs and who wrote each block."""

import pytest

from app.schemas.clio_proactive import ProactiveDecision, ProactiveTrigger
from app.services.clio_proactive_policy import ProactivePolicy

MINE_A = "aaaaaaaaaaa1"
MINE_B = "aaaaaaaaaaa2"
OTHERS = "bbbbbbbbbbb1"
SHARED = "ccccccccccc1"
OPTED = "ddddddddddd1"
UNKNOWN = "eeeeeeeeeee1"

BLOCKS = {
    MINE_A: frozenset({"me"}),
    OTHERS: frozenset({"colleague"}),
    SHARED: frozenset({"me", "colleague"}),
    OPTED: frozenset({"opted"}),
    UNKNOWN: frozenset(),
    MINE_B: frozenset({"me"}),
}


def trigger(blocks=None, by="me"):
    return ProactiveTrigger("doc-1", "proj-1", "agent-clio", by, BLOCKS if blocks is None else blocks)


def decide(mode, opted_out=frozenset({"opted"}), **kwargs):
    return ProactivePolicy().decide(trigger(**kwargs), mode, opted_out)


@pytest.mark.parametrize("mode", ["off", "asked", "", "unknown"])
def test_no_proactive_run_in_off_asked_or_an_unknown_mode(mode):
    assert decide(mode) == ProactiveDecision(False, reason="ai_mode")


@pytest.mark.parametrize("mode", ["mine", "everywhere"])
def test_no_proactive_run_for_an_opted_out_person(mode):
    assert decide(mode, opted_out=frozenset({"me"})) == ProactiveDecision(False, reason="opted_out")


def test_mine_acts_only_in_blocks_the_person_alone_wrote():
    assert decide("mine") == ProactiveDecision(True, (MINE_A, MINE_B))


def test_everywhere_acts_in_any_block_but_those_opted_out_people_wrote():
    assert decide("everywhere") == ProactiveDecision(True, (MINE_A, OTHERS, SHARED, MINE_B))


def test_a_block_an_opted_out_person_helped_write_is_left_alone():
    assert decide("everywhere", opted_out=frozenset({"colleague"})) == ProactiveDecision(True, (MINE_A, OPTED, MINE_B))


def test_a_block_with_an_unknown_author_is_never_acted_in():
    assert decide("everywhere", blocks={UNKNOWN: frozenset()}) == ProactiveDecision(False, reason="no_blocks")


def test_mine_with_only_other_peoples_blocks_does_not_run():
    assert decide("mine", blocks={OTHERS: frozenset({"colleague"})}) == ProactiveDecision(False, reason="no_blocks")


def test_ids_that_are_not_block_ids_are_dropped():
    assert decide("everywhere", blocks={"Not-A-Block": frozenset({"me"}), MINE_A: frozenset({"me"})}) == \
        ProactiveDecision(True, (MINE_A,))


def test_at_most_fifty_blocks_in_the_triggers_order():
    blocks = {f"{n:012d}": frozenset({"me"}) for n in range(60)}
    decision = decide("mine", blocks=blocks)
    assert decision.block_ids == tuple(f"{n:012d}" for n in range(50))


@pytest.mark.parametrize("mode", ["mine", "everywhere"])
def test_a_blank_triggering_person_never_runs(mode):
    assert decide(mode, by=" ", blocks={MINE_A: frozenset({" "})}) == ProactiveDecision(False, reason="opted_out")


def test_a_block_with_a_blank_author_is_never_acted_in():
    assert decide("everywhere", blocks={MINE_A: frozenset({"me", ""})}) == ProactiveDecision(False, reason="no_blocks")
