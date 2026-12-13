"""Verify profile context survives each prompt path and edits between turns."""

import pytest

from personal_db.chat import (
    SYSTEM_PROMPT,
    VOICE_SYSTEM_PROMPT,
    _build_agent_messages,
    _build_messages,
    build_voice_messages,
)
from personal_db.config import config


@pytest.fixture
def profile_path(tmp_path, monkeypatch):
    path = tmp_path / "profile.md"
    monkeypatch.setattr(config, "user_profile_path", path)
    return path


@pytest.mark.parametrize("channel", ["text", "voice", "legacy"])
def test_profile_available_without_retrieval_and_reloads_between_turns(profile_path, channel):
    def prompt():
        if channel == "legacy":
            messages = _build_messages("RECAP", [], "Who am I?", "")
            return messages[0].content, messages[1].content
        builder = build_voice_messages if channel == "voice" else _build_agent_messages
        messages = builder("RECAP", [], "Who am I?")
        return messages[0]["content"], messages[1]["content"]

    profile_path.write_text("Name: Alex. Expected CTC: ₹21 lakh.", encoding="utf-8")
    system, summary = prompt()
    assert "Name: Alex" in system
    assert "₹21 lakh" in system
    assert "RECAP" in summary
    assert system.startswith(VOICE_SYSTEM_PROMPT if channel == "voice" else SYSTEM_PROMPT)

    profile_path.write_text("Name: Sam. Updated by the user.", encoding="utf-8")
    system, _ = prompt()
    assert "Name: Sam" in system
    assert "Name: Alex" not in system
    assert "₹21 lakh" not in system


@pytest.mark.parametrize("contents", [None, "  \n", b"\xff"])
def test_absent_empty_or_invalid_profile_keeps_chat_working(profile_path, contents):
    if contents is not None:
        profile_path.write_bytes(contents if isinstance(contents, bytes) else contents.encode())
    assert _build_agent_messages("", [], "hello")[0]["content"] == SYSTEM_PROMPT
    assert build_voice_messages("", [], "hello")[0]["content"] == VOICE_SYSTEM_PROMPT
