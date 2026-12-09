"""Clio's proactive ledger: per-person limits, expiry, the daily budget pause and rejected titles, on a fake clock."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from app.services.clio_proactive_ledger import IDLE_FORGET, MAX_REJECTED_TITLES, ProactiveLedger


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 8, 22, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def make():
    clock = Clock()
    return ProactiveLedger(clock), clock


def test_limit_blocks_the_person_not_others():
    ledger, _ = make()
    assert ledger.has_room("d", "me", 1)
    ledger.add("d", "me", "s1", 30)
    assert not ledger.has_room("d", "me", 1)
    assert ledger.has_room("d", "you", 1)
    assert ledger.has_room("other-doc", "me", 1)


def test_zero_limit_has_no_room():
    ledger, _ = make()
    assert not ledger.has_room("d", "me", 0)


def test_decided_suggestion_frees_a_slot():
    ledger, _ = make()
    ledger.add("d", "me", "s1", 30)
    assert ledger.decide("d", "s1")
    assert not ledger.decide("d", "s1")
    assert ledger.has_room("d", "me", 1)


def test_expiry_deadline_and_due_list():
    ledger, clock = make()
    start = clock.now
    assert ledger.add("d", "me", "late", 60) == start + timedelta(minutes=60)
    ledger.add("d", "me", "soon", 10)
    assert ledger.due() == []
    clock.now = start + timedelta(minutes=10)
    assert ledger.due() == [("d", "soon")]
    clock.now = start + timedelta(minutes=61)
    assert ledger.due() == [("d", "soon"), ("d", "late")]
    ledger.decide("d", "soon")
    assert ledger.due() == [("d", "late")]


def test_pause_lifts_at_utc_midnight_and_logs_once(caplog):
    ledger, clock = make()
    with caplog.at_level(logging.WARNING):
        assert ledger.pause("d")
        assert not ledger.pause("d")
    assert len(caplog.records) == 1
    assert "doc_budget" in caplog.text and " d " in caplog.text
    assert ledger.is_paused("d") and not ledger.is_paused("other")
    clock.now = datetime(2026, 12, 8, 23, 59, tzinfo=timezone.utc)
    assert ledger.is_paused("d")
    clock.now = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
    assert not ledger.is_paused("d")
    assert ledger.pause("d")


def test_rejected_titles_per_doc_ignore_case_and_space():
    ledger, _ = make()
    ledger.reject_title("d", "  Risks ")
    assert ledger.is_rejected_title("d", "risks")
    assert not ledger.is_rejected_title("d", "Scope")
    assert not ledger.is_rejected_title("other", "risks")


def test_idle_docs_are_forgotten():
    ledger, clock = make()
    ledger.add("d", "me", "s1", 30)
    ledger.pause("d")
    ledger.reject_title("d", "Risks")
    ledger.decide("d", "s1")
    clock.now += IDLE_FORGET
    assert ledger.has_room("d", "me", 1)
    assert not ledger.is_paused("d")
    assert not ledger.is_rejected_title("d", "Risks")
    assert ledger.due() == []


def test_doc_with_open_suggestions_is_not_forgotten():
    ledger, clock = make()
    ledger.add("d", "me", "s1", 30)
    clock.now += IDLE_FORGET + timedelta(hours=1)
    assert not ledger.has_room("d", "me", 1)
    assert ledger.due() == [("d", "s1")]


def test_activity_refreshes_idle_clock_and_just_under_is_kept():
    ledger, clock = make()
    ledger.reject_title("d", "Risks")
    clock.now += timedelta(hours=23)
    ledger.reject_title("d", "Scope")
    clock.now += timedelta(hours=2)
    assert ledger.is_rejected_title("d", "Risks")
    clock.now += IDLE_FORGET
    assert not ledger.is_rejected_title("d", "Risks")


def test_try_add_checks_and_records_in_one_step():
    ledger, _ = make()
    assert ledger.try_add("d", "me", "s1", 30, 1) is not None
    assert ledger.try_add("d", "me", "s2", 30, 1) is None
    assert ledger.try_add("d", "you", "s3", 30, 1) is not None
    assert ledger.try_add("d", "me", "s4", 30, 0) is None


def test_duplicate_suggestion_id_keeps_first_entry():
    ledger, clock = make()
    first = ledger.add("d", "me", "s1", 10)
    clock.now += timedelta(minutes=5)
    assert ledger.add("d", "you", "s1", 10) == first
    assert not ledger.has_room("d", "me", 1)
    assert ledger.has_room("d", "you", 1)


def test_empty_title_ignored_and_inner_space_collapsed():
    ledger, _ = make()
    ledger.reject_title("d", "   ")
    assert not ledger.is_rejected_title("d", "")
    ledger.reject_title("d", "Open   Risks")
    assert ledger.is_rejected_title("d", "open risks")


def test_try_add_retry_of_open_id_returns_its_deadline_at_the_limit():
    ledger, _ = make()
    first = ledger.try_add("d", "me", "s1", 30, 1)
    assert ledger.try_add("d", "me", "s1", 30, 1) == first
    assert ledger.try_add("d", "you", "s1", 30, 0) == first


def test_rejected_titles_are_capped_and_the_oldest_is_evicted():
    ledger, _ = make()
    for i in range(MAX_REJECTED_TITLES + 1):
        ledger.reject_title("d", f"title {i}")
    assert not ledger.is_rejected_title("d", "title 0")
    assert ledger.is_rejected_title("d", "title 1")
    assert ledger.is_rejected_title("d", f"title {MAX_REJECTED_TITLES}")


def test_decide_on_unknown_doc_creates_nothing():
    ledger, _ = make()
    assert not ledger.decide("ghost", "s1")
    assert "ghost" not in ledger._docs


def test_try_add_is_atomic_across_threads():
    ledger, _ = make()
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda i: ledger.try_add("d", "me", f"s{i}", 30, 1), range(64)))
    assert sum(r is not None for r in results) == 1
