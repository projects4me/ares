"""
Runs the Hermes collab simulation harness in serve mode (hermes collab/docs/sim-serve.md) for a test: the real
collab server on a loopback port against a stub Gaia, with scripted people typing on the real clock. Clio runs
for real against that port, in this process.

- SimServer: `npm run sim:serve` from the folder named by COLLAB_SIM_DIR (the hermes `collab` folder); keeps its
  stdin open and reads the ready line; `finish()` ends the run and returns the final doc.
- SimConnector: a CollabConnector over the real gateway that retries `no_writer` until the scripted writer
  has connected, and can wait until the doc holds what the scenario typed first.
- ModelScript: a fake streaming model whose deltas wait for the doc to show what a person typed, so the
  people's edits land mid-stream without relying on timing.
- ReportLog: a fake Docassist reporter that keeps what was reported.

Nothing here logs tokens, prompts or doc content.
"""

import asyncio
import copy
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Awaitable, Callable, Dict, List, Optional

from app.adapters.base_ai_adapter import BaseAIAdapter, StreamResult
from app.adapters.collab_intents import CollabIntentsClient
from app.schemas import collab_errors as errors
from app.schemas.clio import DocassistReport, ReportStored
from app.services.collab_ports import CollabSession

ENV_DIR = "COLLAB_SIM_DIR"
AGENT_ID = "agent-sim"
READY_TIMEOUT_SECONDS = 30.0
FINISH_TIMEOUT_SECONDS = 20.0
POLL_SECONDS = 0.02
# Node on Windows sometimes aborts in libuv while it tears down (after the final doc is printed and the run is
# over); the run's own failures exit 1 with the reason on stderr.
NODE_WINDOWS_TEARDOWN_ABORT = 3221226505


def sim_dir() -> Optional[str]:
    """The harness folder, or None when COLLAB_SIM_DIR is unset or is not a folder with package.json."""
    path = os.getenv(ENV_DIR)
    return path if path and os.path.isfile(os.path.join(path, "package.json")) else None


def sim_supports(scenario_field: str) -> bool:
    """Whether the harness reads this scenario field (its serve script names it): newer scenario fields are probed
    so the tests that need them skip on an older Hermes checkout instead of failing."""
    path = os.path.join(sim_dir() or "", "scripts", "sim-serve", "serve.js")
    try:
        with open(path, encoding="utf-8") as handle:
            return f"scenario.{scenario_field}" in handle.read()
    except OSError:
        return False


def skip_reason() -> str:
    return (f"{ENV_DIR} is not set to the hermes collab folder (the one with `npm run sim:serve`); "
            f"see the Ares README, section Collab simulation tests")


class SimServer:
    """One `sim:serve` process for one scenario (a dict as in sim-serve.md)."""

    def __init__(self, scenario: dict):
        self._scenario = scenario
        self._process: Optional[asyncio.subprocess.Process] = None
        self._folder = tempfile.mkdtemp(prefix="clio-sim-")
        self._stderr: List[str] = []
        self._draining: Optional[asyncio.Task] = None
        self.port = 0
        self.doc_id = ""
        self.request_id = ""
        self.token = ""

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    async def __aenter__(self) -> "SimServer":
        path = os.path.join(self._folder, "scenario.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self._scenario, handle)
        npm = shutil.which("npm")
        if npm is None:
            shutil.rmtree(self._folder, ignore_errors=True)
            raise RuntimeError("npm is not on PATH")
        env = {k: v for k, v in os.environ.items() if k != "NODE_ENV"}
        self._process = await asyncio.create_subprocess_exec(
            npm, "run", "sim:serve", "--", "--scenario", path, cwd=sim_dir(), env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        self._draining = asyncio.create_task(self._drain_stderr())
        try:
            ready = await asyncio.wait_for(self._read_json("port"), READY_TIMEOUT_SECONDS)
        except BaseException:
            await self._kill()
            shutil.rmtree(self._folder, ignore_errors=True)
            raise
        self.port, self.doc_id, self.request_id, self.token = (
            ready["port"], ready["docId"], ready["requestId"], ready["token"])
        return self

    async def __aexit__(self, *exc) -> None:
        await self._kill()
        shutil.rmtree(self._folder, ignore_errors=True)

    async def finish(self) -> Dict:
        """Ends the run (closes stdin) and returns the final doc: {"blocks", "suggestions", "notes"}."""
        process = self._process
        process.stdin.close()
        try:
            final = await asyncio.wait_for(self._read_json("blocks"), FINISH_TIMEOUT_SECONDS)
            code = await asyncio.wait_for(process.wait(), FINISH_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            raise RuntimeError("the simulation did not end: " + self._stderr_tail()) from None
        if code != 0 and not (sys.platform == "win32" and code == NODE_WINDOWS_TEARDOWN_ABORT):
            raise RuntimeError(f"the simulation failed ({code}): " + self._stderr_tail())
        return final

    async def _read_json(self, key: str) -> Dict:
        while True:
            line = await self._process.stdout.readline()
            if not line:
                raise RuntimeError("the simulation ended early: " + self._stderr_tail())
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict) and key in value:
                return value

    async def _drain_stderr(self) -> None:
        while True:
            line = await self._process.stderr.readline()
            if not line:
                return
            self._stderr.append(line.decode(errors="replace").rstrip())

    def _stderr_tail(self) -> str:
        return " | ".join(self._stderr[-5:])

    async def _kill(self) -> None:
        process = self._process
        if process is None:
            return
        if process.returncode is None:
            try:
                process.stdin.close()
                await asyncio.wait_for(process.wait(), 5)
            except Exception:
                process.kill()
                await process.wait()
        if self._draining:
            self._draining.cancel()
            await asyncio.gather(self._draining, return_exceptions=True)
        self._process = None


def doc_text(view) -> str:
    return "\n".join(block.text for block in view.blocks)


async def until(condition: Callable[[], bool], timeout: float = 15.0) -> None:
    """Waits (polling) until condition() holds; raises TimeoutError, which the pipeline reports as a failure."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise asyncio.TimeoutError("the doc never showed what the scenario typed")
        await asyncio.sleep(POLL_SECONDS)


class LaggingSession:
    """A real session whose `view` stays the copy taken when it opened until the agent has waited for the feed
    `waits` times, as if the change feed lagged behind a person's edit: the server really refuses the writes built
    from it (`stale`). Everything else is the real session's."""

    def __init__(self, session: CollabSession, waits: int):
        self.live = session
        self._frozen = copy.deepcopy(session.view)
        self._waits_left = waits

    @property
    def view(self):
        return self._frozen if self._waits_left > 0 else self.live.view

    async def wait_for_update(self, after_seq: Optional[int] = None, timeout: Optional[float] = None) -> int:
        self._waits_left -= 1
        try:
            return await self.live.wait_for_update(after_seq, timeout)
        except asyncio.TimeoutError:
            return self.live.view.seq

    def __getattr__(self, name):
        return getattr(self.live, name)


class SimConnector:
    """Opens real agent sessions on the served collab server."""

    def __init__(self, sim: SimServer, seed: Optional[str] = None, retry_no_writer: bool = True,
                 select: Optional[Callable] = None, request=None, lag_waits: int = 0):
        self._client = CollabIntentsClient(sim.url, self._token, hello_timeout=10.0)
        self._token_value = sim.token
        self._seed = seed
        self._retry = retry_no_writer
        self._select = select
        self._lag_waits = lag_waits
        self.live: Optional[CollabSession] = None
        self._request = request
        self.session: Optional[CollabSession] = None
        self.attempts = 0

    async def _token(self, agent_id: str) -> str:
        return self._token_value

    async def open(self, doc_id: str, request_id: str, agent_id: str) -> CollabSession:
        deadline = time.monotonic() + 10.0
        while True:
            self.attempts += 1
            try:
                session = await self._client.open(doc_id, request_id, agent_id)
                break
            except (errors.NoWriter, errors.SessionClosed) as refusal:
                no_writer = isinstance(refusal, errors.NoWriter) or isinstance(refusal.cause, errors.NoWriter)
                if not no_writer or not self._retry or time.monotonic() > deadline:
                    raise
                await asyncio.sleep(0.1)
        self.session = session
        self.live = session
        if self._seed is not None:
            await until(lambda: self._seed in doc_text(session.view))
        if self._select is not None:
            # The ids exist only once the scenario typed the doc: a selection is picked from the view.
            self._request.blockIds = self._select(session.view)
        if self._lag_waits:
            self.session = session = LaggingSession(session, self._lag_waits)
        return session

    async def aclose(self) -> None:
        await self._client.aclose()


class ModelScript(BaseAIAdapter):
    """Streams `deltas`; before delta `i` it waits until `gates[i](connector)()` holds (a view check), so a person's edit
    is in the doc before the model goes on. `hang` keeps the stream open after the last delta."""

    def __init__(self, deltas, gates: Optional[Dict[int, Callable]] = None, hang: bool = False,
                 input_tokens: int = 120, output_tokens: int = 60):
        self.deltas, self.gates, self.hang = list(deltas), gates or {}, hang
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.calls = 0
        self.delivered: List[str] = []
        self.finished = False
        self._connector = None

    def bind(self, connector) -> None:
        """Gates are built from the connector (`gate(connector)` gives a condition), which exists once the sim runs."""
        self._connector = connector

    async def chat(self, message, **kwargs):
        raise NotImplementedError

    async def chat_stream(self, messages, **kwargs):
        self.calls += 1
        for index, delta in enumerate(self.deltas):
            gate = self.gates.get(index)
            if gate is not None:
                await until(gate(self._connector))
            self.delivered.append(delta)
            yield delta
            await asyncio.sleep(0.05)
        if self.hang:
            await asyncio.Event().wait()
        self.finished = True
        yield StreamResult(self.input_tokens, self.output_tokens, "end_turn")

    def get_provider_name(self):
        return "fake"

    async def health_check(self):
        return {}

    async def authenticate(self):
        return {}


class ReportLog:
    """The Docassist reporter: keeps every report in order."""

    def __init__(self, title_gate: Optional[Callable[[], bool]] = None):
        self.reports: List[DocassistReport] = []
        self._title_gate = title_gate

    async def report(self, request_id: str, agent_id: str, report: DocassistReport):
        self.reports.append(report)
        return ReportStored(request_id)

    async def doc_title(self, doc_id: str, agent_id: str) -> str:
        if self._title_gate is not None:
            # The run waits here, before it reads the doc to work from, until the scenario did what it must first.
            await until(self._title_gate)
        return "Simulated doc"

    @property
    def last(self) -> DocassistReport:
        return self.reports[-1]
