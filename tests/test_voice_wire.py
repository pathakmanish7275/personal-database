"""The voice link: PCM over a WebSocket, only for this app's own page."""

import asyncio
import json

import pytest

pytest.importorskip("pipecat")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pipecat.frames.frames import InterruptionFrame, OutputAudioRawFrame  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from personal_db.voice import routes, wire  # noqa: E402


def test_only_our_own_page_may_call():
    assert wire.same_origin("http://localhost:8770", "localhost:8770")
    assert wire.same_origin(None, "localhost:8770")
    assert not wire.same_origin("https://evil.example", "localhost:8770")
    assert not wire.same_origin("http://localhost:3000", "localhost:8770")


def test_a_foreign_site_is_refused_before_any_bot_starts():
    app = FastAPI()
    app.include_router(routes.router)
    with pytest.raises(WebSocketDisconnect):
        with TestClient(app).websocket_connect(
            "/voice/s1/call", headers={"origin": "https://evil.example"}
        ):
            pass


def test_mic_audio_is_resampled_and_needs_a_rate_first():
    async def go():
        s = wire.PcmSerializer()
        block = b"\x01\x00" * 960
        assert await s.deserialize(block) is None
        assert await s.deserialize("not json") is None
        assert await s.deserialize(json.dumps({"type": "start", "sampleRate": 48000})) is None
        frames = [f for _ in range(50) if (f := await s.deserialize(block))]
        return frames

    frames = asyncio.run(go())
    assert {f.sample_rate for f in frames} == {16000}
    samples = sum(len(f.audio) for f in frames) / 2
    assert 14000 < samples <= 16000  # one second in, one second out


def test_speech_and_interruptions_reach_the_page():
    async def go():
        s = wire.PcmSerializer()
        audio = OutputAudioRawFrame(audio=b"\x02\x00", sample_rate=24000, num_channels=1)
        return await s.serialize(audio), await s.serialize(InterruptionFrame())

    assert asyncio.run(go()) == (b"\x02\x00", wire.CLEAR)
