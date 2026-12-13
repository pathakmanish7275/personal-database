"""The audio link between the page and the voice pipeline: one WebSocket.

This used to be WebRTC, which cannot work offline: with every network down the
browser has no interface to run it on and sends nothing at all, not even to
127.0.0.1 (observed 2026-12-13 in airplane mode). A WebSocket to this app is the
same kind of connection as loading the page, so a call works whenever the page
does.

Wire format, both directions mono 16-bit PCM:
  page → app   {"type": "start", "sampleRate": N} once, then binary mic audio at N
  app → page   {"type": "ready"}, then binary speech at OUT_SAMPLE_RATE,
               {"type": "clear"} when the caller interrupts
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

OUT_SAMPLE_RATE = 24000
READY = json.dumps({"type": "ready"})
CLEAR = json.dumps({"type": "clear"})


def same_origin(origin: str | None, host: str | None) -> bool:
    """Whether a WebSocket handshake comes from this app's own page.

    Browsers do not apply the same-origin policy to WebSockets, so without this
    any website open in the browser could place a call and question the notes.
    Non-browser clients send no Origin and are let through."""
    if not origin:
        return True
    return bool(host) and urlsplit(origin).netloc.lower() == host.lower()


class PcmSerializer(FrameSerializer):
    """Raw PCM on the wire; the mic is resampled to the pipeline's rate here."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client_rate = 0
        self._pipeline_rate = 16000
        self._resampler = create_stream_resampler()

    async def setup(self, frame: StartFrame):
        self._pipeline_rate = frame.audio_in_sample_rate or self._pipeline_rate

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        if isinstance(frame, InterruptionFrame):
            return CLEAR
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, str):
            try:
                msg = json.loads(data)
                if msg.get("type") == "start":
                    self._client_rate = int(msg["sampleRate"])
            except (ValueError, KeyError, TypeError, AttributeError):
                pass
            return None
        # Without the rate the audio cannot be interpreted.
        if self._client_rate <= 0 or not data or len(data) % 2:
            return None
        audio = await self._resampler.resample(
            data, self._client_rate, self._pipeline_rate
        )
        if not audio:
            return None
        return InputAudioRawFrame(
            audio=audio, sample_rate=self._pipeline_rate, num_channels=1
        )


class _RealTimeOutput(FastAPIWebsocketOutputTransport):
    """Sends speech at about the speed it is played.

    The base class sends at twice that, so the pipeline would believe the reply
    was over, and the page would say "Listening…", halfway through it. A few
    percent fast keeps the page's small buffer from running dry."""

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._send_interval = self.audio_chunk_size / 2 / self.sample_rate * 0.97


class VoiceSocketTransport(FastAPIWebsocketTransport):
    def __init__(self, websocket):
        super().__init__(
            websocket,
            FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_out_sample_rate=OUT_SAMPLE_RATE,
                serializer=PcmSerializer(),
            ),
        )
        self._output = _RealTimeOutput(
            self, self._client, self._params, name=self._output_name
        )
