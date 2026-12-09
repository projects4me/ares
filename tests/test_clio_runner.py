"""The Clio queue: bounded, one run per request id, stop cancels runs and hands waiting ones to on_dropped."""

import asyncio

from app.schemas.clio import ClioRequest
from app.services.clio_runner import ClioRunner, Submitted


def make_request(request_id):
    return ClioRequest(requestId=request_id, docId="doc-1", projectId="proj-1", kind="review", prompt="Check it",
                       agentId="agent-clio", actedFor="user-1")


class Recorder:
    def __init__(self, block=False):
        self.runs = []
        self.cancelled = []
        self.block = block
        self.started = asyncio.Event()

    async def __call__(self, request):
        self.runs.append(request.requestId)
        self.started.set()
        if self.block:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(request.requestId)
                raise


def test_a_runner_not_started_refuses():
    async def scenario():
        return ClioRunner(Recorder(), max_size=2, concurrency=1).submit(make_request("a"))

    assert asyncio.run(scenario()) == Submitted.NOT_RUNNING


def test_runs_each_queued_request():
    recorder = Recorder()

    async def scenario():
        runner = ClioRunner(recorder, max_size=5, concurrency=2)
        runner.start()
        results = [runner.submit(make_request(i)) for i in ("a", "b", "c")]
        await runner.join()
        await runner.stop()
        return results

    assert asyncio.run(scenario()) == [Submitted.QUEUED] * 3
    assert sorted(recorder.runs) == ["a", "b", "c"]


def test_the_submit_options_reach_the_run():
    seen = []

    async def run(request, **options):
        seen.append((request.requestId, options))

    async def scenario():
        runner = ClioRunner(run, max_size=5, concurrency=1)
        runner.start()
        runner.submit(make_request("a"))
        runner.submit(make_request("b"), announce_running=False)
        await runner.join()
        await runner.stop()

    asyncio.run(scenario())
    assert seen == [("a", {}), ("b", {"announce_running": False})]


def test_the_same_request_id_runs_once_while_it_waits_or_runs():
    recorder = Recorder()

    async def scenario():
        runner = ClioRunner(recorder, max_size=5, concurrency=1)
        runner.start()
        first = runner.submit(make_request("a"))
        again = runner.submit(make_request("a"))
        await runner.join()
        after = runner.submit(make_request("a"))
        await runner.join()
        await runner.stop()
        return first, again, after

    assert asyncio.run(scenario()) == (Submitted.QUEUED, Submitted.ALREADY_QUEUED, Submitted.QUEUED)
    assert recorder.runs == ["a", "a"]


def test_a_full_queue_refuses():
    recorder = Recorder(block=True)

    async def scenario():
        runner = ClioRunner(recorder, max_size=1, concurrency=1)
        runner.start()
        runner.submit(make_request("a"))
        await recorder.started.wait()
        waiting = runner.submit(make_request("b"))
        full = runner.submit(make_request("c"))
        await runner.stop()
        return waiting, full

    assert asyncio.run(scenario()) == (Submitted.QUEUED, Submitted.FULL)


def test_a_failing_run_does_not_stop_the_worker():
    runs = []

    async def flaky(request):
        runs.append(request.requestId)
        if request.requestId == "a":
            raise RuntimeError("boom")

    async def scenario():
        runner = ClioRunner(flaky, max_size=5, concurrency=1)
        runner.start()
        runner.submit(make_request("a"))
        runner.submit(make_request("b"))
        await runner.join()
        await runner.stop()

    asyncio.run(scenario())
    assert runs == ["a", "b"]


def test_stop_cancels_runs_drops_waiting_ones_then_closes():
    recorder = Recorder(block=True)
    dropped = []
    events = []

    async def on_dropped(request):
        dropped.append(request.requestId)
        events.append("dropped")

    async def close():
        events.append("closed")

    async def scenario():
        runner = ClioRunner(recorder, max_size=5, concurrency=1, on_dropped=on_dropped, close=close)
        runner.start()
        runner.submit(make_request("a"))
        await recorder.started.wait()
        runner.submit(make_request("b"))
        await runner.stop()
        return runner.running, runner.submit(make_request("c"))

    assert asyncio.run(scenario()) == (False, Submitted.NOT_RUNNING)
    assert recorder.cancelled == ["a"]
    assert dropped == ["b"]
    assert events == ["dropped", "closed"]


def test_stop_gives_up_on_slow_drop_reports_and_still_closes(monkeypatch, caplog):
    import app.services.clio_runner as clio_runner
    monkeypatch.setattr(clio_runner, "STOP_DEADLINE_SECONDS", 0.05)
    recorder = Recorder(block=True)
    events = []

    async def on_dropped(request):
        await asyncio.Event().wait()

    async def close():
        events.append("closed")

    async def scenario():
        runner = ClioRunner(recorder, max_size=5, concurrency=1, on_dropped=on_dropped, close=close)
        runner.start()
        runner.submit(make_request("a"))
        await recorder.started.wait()
        runner.submit(make_request("b"))
        runner.submit(make_request("c"))
        await runner.stop()

    asyncio.run(scenario())
    assert events == ["closed"]
    assert "could report 2 dropped requests" in caplog.text


def test_stop_survives_a_failing_close():
    async def close():
        raise RuntimeError("closing failed")

    async def scenario():
        runner = ClioRunner(Recorder(), max_size=5, concurrency=1, close=close)
        runner.start()
        await runner.stop()
        return runner.running

    assert asyncio.run(scenario()) is False
