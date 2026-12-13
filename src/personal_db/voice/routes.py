"""Voice routes, mounted into the main app so there is one service and one UI.

`WS /voice/{session_id}/call` carries the audio of one call; the browser's call
button talks to the same origin as the chat page. The session id is in the path,
so a call continues whichever conversation is open on screen.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse

from ..config import config
from . import events as vevents

log = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["voice"])

# Keyed by session, not a bare set: a page reload or a second Call press opens
# a fresh call, and without tearing the previous bot down both pipelines stay
# subscribed to the same audio. Observed live — two aggregators, every utterance
# transcribed twice, and two agent turns racing for the NPU.
_bots: dict[str, asyncio.Task] = {}


async def _retire_existing_bot(session_id: str) -> None:
    task = _bots.pop(session_id, None)
    if task is None or task.done():
        return
    from .bot import end_call

    log.info("replacing the running voice bot for session %s", session_id)
    try:
        await end_call(session_id)
        await asyncio.wait({task}, timeout=5)
    except Exception:  # noqa: BLE001 — never block a new call on old cleanup
        log.debug("could not end the previous call cleanly", exc_info=True)
    if not task.done():
        task.cancel()
        await asyncio.wait({task}, timeout=5)


@router.get("/status")
async def voice_status():
    """Whether a call can currently be placed, and why not if it can't.

    The browser uses this to enable or explain the call button, rather than
    letting the user click and hit a dead connection."""

    async def _serving(base: str, route: str) -> bool:
        """True only if the *right* service is on that port.

        A liveness check is not enough: port 8000 on this machine hosts an
        unrelated API whose /health also returns 200, which made the call
        button claim to be ready when no speech server existed. Probing the
        audio route itself discriminates — an existing POST-only route answers
        405 to a GET, while a different service answers 404."""
        url = base.rstrip("/") + route
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(url)
                return r.status_code != 404
        except httpx.HTTPError:
            return False

    stt_ok, tts_ok = await asyncio.gather(
        _serving(config.stt_base_url, "/audio/transcriptions"),
        _serving(config.tts_base_url, "/audio/speech"),
    )
    ready = bool(config.voice_enabled and stt_ok and tts_ok)
    reasons = []
    if not config.voice_enabled:
        reasons.append("voice disabled (VOICE_ENABLED=false)")
    if not stt_ok:
        reasons.append(f"no speech-to-text service at {config.stt_base_url}")
    if not tts_ok:
        reasons.append(f"no text-to-speech service at {config.tts_base_url}")
    return JSONResponse({"ready": ready, "reasons": reasons})


@router.get("/{session_id}/events")
async def voice_events(session_id: str):
    """Stream what the voice agent is doing, for the call bar in the UI.

    A call is mostly waiting, and unexplained silence reads as a hang — this
    says which kind of waiting it is."""
    from sse_starlette.sse import EventSourceResponse

    async def gen():
        async for ev in vevents.subscribe(session_id):
            yield {"event": "state", "data": json.dumps(ev)}

    return EventSourceResponse(gen())


@router.post("/{session_id}/say")
async def voice_say(session_id: str, request: Request):
    """Send typed text into a call that is already running.

    Speech is the lossy channel: names and spellings arrive mangled ("MuseTalk"
    came through as "new stock" and "MUSP C-A-L-T"), and repeating them louder
    does not help. Typing gives the caller an exact-input path without dropping
    the call, and the reply still comes back as speech.
    """
    body = await request.json()
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="empty text")

    from .bot import say_text

    if not await say_text(session_id, text):
        raise HTTPException(status_code=409, detail="no call is running")
    return {"ok": True}


@router.websocket("/{session_id}/call")
async def voice_call(websocket: WebSocket, session_id: str):
    """One voice call, for as long as the socket stays open. See `wire`."""
    # Imported here, not at module scope: pulls in torch/silero and would make
    # every app start pay for it even when voice is never used.
    from .wire import same_origin

    if not config.voice_enabled or not same_origin(
        websocket.headers.get("origin"), websocket.headers.get("host")
    ):
        await websocket.close(code=1008)  # before accept: refused with a 403
        return
    await websocket.accept()

    from ..web.app import get_stores
    from .bot import run_voice_bot

    stores = get_stores()

    # One bot per session: retire any bot still running for it before starting
    # another, so a reload or a second Call press replaces rather than doubles.
    await _retire_existing_bot(session_id)

    task = asyncio.create_task(
        run_voice_bot(websocket, stores=stores, session_id=session_id)
    )
    _bots[session_id] = task
    try:
        await task
    finally:
        if _bots.get(session_id) is task:
            _bots.pop(session_id, None)
