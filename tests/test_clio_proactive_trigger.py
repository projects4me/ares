"""Clio's proactive trigger: activity pings, observe sessions, the first pass, the ledger and the starter.
The watch, observe sessions, Gaia, Mnemosyne and the starter are faked; clocks are fake."""

import asyncio
from datetime import datetime, timedelta, timezone

from app.schemas.clio_observe import ActivityPing, ObservedBatch, ObservedChange, ObservedSnapshot
from app.schemas.clio_proactive import (
    NOT_STARTED_BUSY, NOT_STARTED_NO_BLOCKS, NOT_STARTED_REFUSED, ProactiveDocConfig, ProactiveNotStarted,
    ProactiveStarted, RowCreated)
from app.services.clio_proactive_ledger import ProactiveLedger
from app.services.clio_proactive_rules import ProactiveRules
from app.services.clio_proactive_starter import ProactiveStarter
from app.services.clio_proactive_trigger import ClioProactiveTrigger
from app.services.clio_settle import ChangeSettler

DOC = "doc1"
PROJECT = "p1"
AGENT = "agent1"
ME = "me"
OTHER = "other"
BLOCK = "aaaaaaaaaaa1"
BLOCK2 = "bbbbbbbbbbb1"
LONG = "This is a sentence that is long enough to matter."
CONFIG = ProactiveDocConfig(AGENT, "anthropic", {"model": "m"}, open_per_person=2, expiry_minutes=30)


class Clock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class WallClock:
    def __init__(self):
        self.now = datetime(2026, 12, 11, 22, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


class Activity:
    def __init__(self):
        self.queue = asyncio.Queue()

    async def pings(self):
        while True:
            yield await self.queue.get()


class Feed:
    def __init__(self, doc_id):
        self.doc_id = doc_id
        self.queue = asyncio.Queue()
        self.closed = False
        self.end_reason = None
        self.stopped = 0

    async def events(self):
        while True:
            event = await self.queue.get()
            if event is None:
                return
            yield event

    async def stop(self):
        self.stopped += 1
        self.closed = True
        self.end_reason = "stopped"
        self.queue.put_nowait(None)


class Observer:
    def __init__(self):
        self.calls = []
        self.feeds = []

    async def observe(self, doc_id, agent_id):
        self.calls.append((doc_id, agent_id))
        feed = Feed(doc_id)
        self.feeds.append(feed)
        return feed


class Config:
    def __init__(self, config=CONFIG):
        self.config = config

    async def config_for(self, doc_id, project_id):
        return self.config


class Knowledge:
    async def validate(self, draft, acted_for, agent_id, subject=None, repository=None):
        return None  # Mnemosyne unavailable: no violations, never a block


class Starter:
    def __init__(self, *results):
        self.results = list(results)
        self.triggers = []

    async def start(self, trigger):
        self.triggers.append(trigger)
        return self.results.pop(0) if self.results else ProactiveStarted(f"r{len(self.triggers)}")


class Runner:
    def __init__(self):
        self.active = set()

    def is_active(self, request_id):
        return request_id in self.active


def ping(mode="everywhere", doc=DOC):
    return ActivityPing(doc, PROJECT, mode, (ME,), "2026-12-11T10:00:00Z")


def change(block=BLOCK, by=ME, authors=(ME,), text=LONG):
    return ObservedChange(block, text, "hash-" + block, frozenset(authors), by)


def batch(*changes, pending=frozenset()):
    return ObservedBatch(DOC, tuple(changes), frozenset(pending))


def build(starter=None, config=None, ledger=None):
    clock = Clock()
    runner = Runner()
    observer = Observer()
    trigger = ClioProactiveTrigger(Activity(), observer, config or Config(), ledger or ProactiveLedger(),
                                   ProactiveRules(Knowledge()), ChangeSettler(3, clock), starter or Starter(),
                                   runner.is_active, tick_seconds=3600)
    return trigger, observer, clock, runner


async def settle():
    for _ in range(10):
        await asyncio.sleep(0)


async def observing(trigger, observer, mode="everywhere"):
    trigger.on_activity(ping(mode))
    await settle()
    return observer.feeds[-1] if observer.feeds else None


def test_a_settled_edit_starts_one_run():
    async def scenario():
        starter = Starter()
        trigger, observer, clock, runner = build(starter)
        feed = await observing(trigger, observer)
        assert observer.calls == [(DOC, AGENT)]
        feed.queue.put_nowait(ObservedSnapshot(DOC, ()))
        feed.queue.put_nowait(batch(change(), change(BLOCK2, authors=(ME, OTHER))))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        await trigger.check_settled(DOC)
        assert len(starter.triggers) == 1
        sent = starter.triggers[0]
        assert (sent.doc_id, sent.project_id, sent.agent_id, sent.triggered_by) == (DOC, PROJECT, AGENT, ME)
        assert dict(sent.blocks) == {BLOCK: frozenset({ME}), BLOCK2: frozenset({ME, OTHER})}
        assert dict(sent.block_hashes) == {BLOCK: "hash-" + BLOCK, BLOCK2: "hash-" + BLOCK2}
        assert (sent.model_config, sent.provider) == ({"model": "m"}, "anthropic")
        await trigger.stop()

    asyncio.run(scenario())


def test_a_second_ping_keeps_the_one_session():
    async def scenario():
        trigger, observer, _, _ = build()
        await observing(trigger, observer)
        await observing(trigger, observer)
        assert len(observer.calls) == 1
        await trigger.stop()
        assert observer.feeds[0].stopped == 1

    asyncio.run(scenario())


def test_typing_waits_until_the_change_settles():
    async def scenario():
        starter = Starter()
        trigger, observer, clock, _ = build(starter)
        feed = await observing(trigger, observer)
        feed.queue.put_nowait(batch(change()))
        await settle()
        clock.now += 1
        await trigger.check_settled(DOC)
        assert starter.triggers == []
        feed.queue.put_nowait(batch(change(text=LONG + " More.")))  # still typing
        await settle()
        clock.now += 2
        await trigger.check_settled(DOC)
        assert starter.triggers == []
        clock.now += 3
        await trigger.check_settled(DOC)
        assert len(starter.triggers) == 1
        await trigger.stop()

    asyncio.run(scenario())


def test_one_run_in_flight_per_doc_and_person():
    async def scenario():
        starter = Starter()
        trigger, observer, clock, runner = build(starter)
        runner.active.add("r1")
        feed = await observing(trigger, observer)
        feed.queue.put_nowait(batch(change()))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        feed.queue.put_nowait(batch(change(BLOCK2), change(BLOCK2, by=OTHER, authors=(OTHER,))))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        # the other person starts; my change waits for my run
        assert [t.triggered_by for t in starter.triggers] == [ME, OTHER]
        runner.active.clear()
        await trigger.check_settled(DOC)
        assert [t.triggered_by for t in starter.triggers] == [ME, OTHER, ME]
        assert list(starter.triggers[2].blocks) == [BLOCK2]
        await trigger.stop()

    asyncio.run(scenario())


def test_the_limit_reached_means_no_start():
    async def scenario():
        ledger = ProactiveLedger()
        ledger.add(DOC, ME, "s1", 30)
        ledger.add(DOC, ME, "s2", 30)
        starter = Starter()
        trigger, observer, clock, _ = build(starter, ledger=ledger)
        feed = await observing(trigger, observer)
        feed.queue.put_nowait(batch(change()))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        assert starter.triggers == []
        ledger.decide(DOC, "s1")
        feed.queue.put_nowait(batch(change(BLOCK2)))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        assert len(starter.triggers) == 1
        assert set(starter.triggers[0].blocks) == {BLOCK, BLOCK2}  # the change made at the limit waited
        await trigger.stop()

    asyncio.run(scenario())


def test_doc_budget_pauses_the_doc_until_midnight():
    async def scenario():
        wall = WallClock()
        ledger = ProactiveLedger(wall)
        starter = Starter(ProactiveNotStarted(NOT_STARTED_REFUSED, "doc_budget"))
        trigger, observer, clock, _ = build(starter, ledger=ledger)
        feed = await observing(trigger, observer)
        feed.queue.put_nowait(batch(change()))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        await settle()
        assert ledger.is_paused(DOC)
        assert feed.stopped == 1 and not trigger.observing(DOC)
        await observing(trigger, observer)
        assert len(observer.calls) == 1
        wall.now += timedelta(hours=2, minutes=1)  # past UTC midnight
        await observing(trigger, observer)
        assert len(observer.calls) == 2
        await trigger.stop()

    asyncio.run(scenario())


def test_other_refusals_are_only_logged():
    async def scenario():
        starter = Starter(ProactiveNotStarted(NOT_STARTED_BUSY), ProactiveNotStarted(NOT_STARTED_REFUSED, "opted_out"))
        trigger, observer, clock, _ = build(starter)
        feed = await observing(trigger, observer)
        for block in (BLOCK, BLOCK2):
            feed.queue.put_nowait(batch(change(block)))
            await settle()
            clock.now += 4
            await trigger.check_settled(DOC)
        assert len(starter.triggers) == 2
        assert feed.stopped == 0 and trigger.observing(DOC)
        await trigger.stop()

    asyncio.run(scenario())


def test_mine_with_another_persons_block_is_refused_by_the_policy():
    class Settings:
        async def ai_mode(self, doc_id):
            return "mine"

        async def opted_out(self, doc_id):
            return frozenset()

    class Rows:
        def __init__(self):
            self.created = []

        async def create_proactive(self, doc_id, agent_id, requested_by):
            self.created.append(doc_id)
            return RowCreated("r1")

    class Recorder(ProactiveStarter):
        results = []

        async def start(self, trigger):
            result = await super().start(trigger)
            self.results.append(result)
            return result

    async def scenario():
        rows = Rows()
        starter = Recorder(Settings(), rows, reporter=None, submit=lambda *a, **k: None)
        trigger, observer, clock, _ = build(starter)
        feed = await observing(trigger, observer, mode="mine")
        feed.queue.put_nowait(batch(change(authors=(OTHER,))))
        await settle()
        clock.now += 4
        await trigger.check_settled(DOC)
        assert Recorder.results == [ProactiveNotStarted(NOT_STARTED_NO_BLOCKS)]
        assert rows.created == []
        await trigger.stop()

    asyncio.run(scenario())


def test_asked_and_off_docs_are_never_observed():
    async def scenario():
        trigger, observer, _, _ = build()
        for mode in ("asked", "off", ""):
            trigger.on_activity(ping(mode))
        await settle()
        assert observer.calls == [] and not trigger.observing(DOC)
        await trigger.stop()

    asyncio.run(scenario())


def test_a_doc_leaving_proactive_mode_ends_its_session():
    async def scenario():
        trigger, observer, _, _ = build()
        feed = await observing(trigger, observer)
        assert trigger.observing(DOC)
        trigger.on_activity(ping("asked"))
        await settle()
        assert not trigger.observing(DOC) and feed.stopped == 1
        await trigger.stop()

    asyncio.run(scenario())


def test_a_doc_without_proactive_config_is_not_observed():
    async def scenario():
        trigger, observer, _, _ = build(config=Config(None))
        await observing(trigger, observer)
        assert observer.calls == [] and not trigger.observing(DOC)
        await trigger.stop()

    asyncio.run(scenario())


def test_a_session_that_ends_reopens_on_the_next_ping():
    async def scenario():
        trigger, observer, _, _ = build()
        feed = await observing(trigger, observer)
        feed.queue.put_nowait(None)  # idle end
        await settle()
        assert not trigger.observing(DOC)
        await observing(trigger, observer)
        assert len(observer.calls) == 2
        await trigger.stop()

    asyncio.run(scenario())


def test_the_watch_and_tick_run_from_start_until_stop():
    async def scenario():
        clock = Clock()
        activity, observer, starter, closed = Activity(), Observer(), Starter(), []

        async def close():
            closed.append(True)

        trigger = ClioProactiveTrigger(activity, observer, Config(), ProactiveLedger(), ProactiveRules(Knowledge()),
                                       ChangeSettler(3, clock), starter, Runner().is_active, tick_seconds=0.01,
                                       close=close)
        trigger.start()
        assert trigger.running
        activity.queue.put_nowait(ping())
        await settle()
        observer.feeds[0].queue.put_nowait(batch(change()))
        await settle()
        clock.now += 4
        for _ in range(50):
            if starter.triggers:
                break
            await asyncio.sleep(0.01)
        assert len(starter.triggers) == 1
        await trigger.stop()
        assert not trigger.running and closed == [True]
        assert observer.feeds[0].stopped == 1

    asyncio.run(scenario())
