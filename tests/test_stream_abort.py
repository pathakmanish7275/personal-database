"""Dropping a stream mid-generation: the NPU idle wait, the slot-fix version check, and
the voice event pump.

The FLM behaviour modelled here was measured on v1.0.10 (+slotfix1): a dropped
client is noticed at the next chunk boundary, and /api/npu/status reports
`npu_available` false until the cancelled request has left the NPU.
"""

from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest

from personal_db import llm_runtime, llm_stream

BASE = "http://localhost:52625"


def _sse(n: int) -> bytes:
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": f"t{i} "}, "finish_reason": None}]}
        for i in range(n)
    ]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


@pytest.fixture
def fake_server(monkeypatch):
    """A model server whose NPU stays busy for `busy_polls` status checks."""
    state = {"busy_polls": 0, "status_code": 200, "polls": [], "gate_held": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, content=_sse(20),
                                  headers={"content-type": "text/event-stream"})
        if request.url.path == "/api/npu/status":
            state["polls"].append(request.url.path)
            state["gate_held"].append(llm_runtime._call_gate.locked())
            if state["status_code"] != 200:
                return httpx.Response(state["status_code"])
            busy = len(state["polls"]) <= state["busy_polls"]
            return httpx.Response(200, json={"npu_available": not busy,
                                             "active_requests": int(busy)})
        return httpx.Response(404)

    real_client = httpx.Client
    monkeypatch.setattr(
        llm_stream.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    monkeypatch.setattr(llm_stream.time, "sleep", lambda s: None)
    return state


def _stream():
    return llm_stream.stream_chat([{"role": "user", "content": "hi"}],
                                  base_url=BASE, model="m")


def test_completed_stream_does_not_poll_the_npu(fake_server):
    events = list(_stream())
    assert events[-1].kind == "done" and events[-1].finish_reason == "stop"
    assert fake_server["polls"] == []
    assert not llm_runtime._call_gate.locked()


def test_dropped_stream_holds_the_gate_until_the_npu_is_free(fake_server):
    fake_server["busy_polls"] = 3
    gen = _stream()
    next(gen)
    next(gen)
    gen.close()
    # Polled until available, and every poll happened with the gate still held:
    # the next request must wait in our process, not in FLM's queue.
    assert len(fake_server["polls"]) == 4
    assert all(fake_server["gate_held"])
    assert not llm_runtime._call_gate.locked()


def test_server_without_npu_status_releases_at_once(fake_server):
    fake_server["status_code"] = 404  # Ollama
    gen = _stream()
    next(gen)
    gen.close()
    assert len(fake_server["polls"]) == 1
    assert not llm_runtime._call_gate.locked()


# ── can_abort ───────────────────────────────────────────────────────────────


@pytest.fixture
def fresh_can_abort(monkeypatch):
    from personal_db.config import config

    llm_stream.can_abort.cache_clear()
    monkeypatch.setattr(config, "flm_abort_on_cancel", None)
    yield config
    llm_stream.can_abort.cache_clear()


def _dpkg_version(monkeypatch, version: str):
    class Done:
        stdout = version

    monkeypatch.setattr(llm_stream.subprocess, "run", lambda *a, **k: Done())


@pytest.mark.parametrize("version, abort", [
    ("1.0.10", False),            # leaks a slot per dropped stream
    ("1.0.11", False),
    ("1.0.10+slotfix1", True),    # local rebuild with the fix
    ("1.0.12", True),             # fixed upstream
    ("1.0.12-1ubuntu1", True),
    ("1.1.0", True),
    ("1.0.9", False),
    ("", False),                  # not installed
])
def test_can_abort_needs_a_package_that_frees_dropped_slots(
    monkeypatch, fresh_can_abort, version, abort
):
    _dpkg_version(monkeypatch, version)
    assert llm_stream.can_abort(BASE) is abort


def test_can_abort_never_guesses_for_a_remote_server(monkeypatch, fresh_can_abort):
    _dpkg_version(monkeypatch, "1.0.10+slotfix1")
    assert llm_stream.can_abort("http://npu-box:52625") is False


def test_can_abort_setting_overrides_the_package(monkeypatch, fresh_can_abort):
    _dpkg_version(monkeypatch, "1.0.10")
    monkeypatch.setattr(fresh_can_abort, "flm_abort_on_cancel", True)
    assert llm_stream.can_abort(BASE) is True


# ── voice event pump ────────────────────────────────────────────────────────


def _numbered(log: list, closed: threading.Event, resume: threading.Event):
    """Yields 0, then blocks until `resume` — so the barge-in lands mid-run."""
    try:
        for i in range(50):
            if i:
                resume.wait()
            log.append(i)
            yield i
    finally:
        closed.set()


async def _pump_until_stopped(abort: bool):
    from personal_db.voice.llm_bridge import _EventPump

    produced, closed, resume = [], threading.Event(), threading.Event()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()
    pump = _EventPump(_numbered(produced, closed, resume), queue, stop, abort=abort)
    worker = asyncio.get_running_loop().run_in_executor(None, pump.run)
    assert await queue.get() == 0
    stop.set()  # barge-in
    resume.set()
    await asyncio.wait_for(worker, timeout=5)
    return produced, closed, queue


async def test_pump_drops_the_stream_on_barge_in_when_abort_is_safe():
    produced, closed, queue = await _pump_until_stopped(abort=True)
    assert closed.is_set()
    assert produced == [0, 1]  # abandoned at the first event after barge-in
    # Nothing after the barge-in reaches the call — not even the end sentinel.
    assert queue.empty()


async def test_pump_drains_the_stream_on_barge_in_with_stock_flm():
    produced, closed, queue = await _pump_until_stopped(abort=False)
    assert closed.is_set()
    assert len(produced) == 50
    assert queue.empty()
