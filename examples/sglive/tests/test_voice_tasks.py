"""Checks the voice task bench against a scripted gateway socket: when it speaks, when it stops listening, and what it counts as a pass."""

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from bench import voice_session
from bench.voice_session import (
    CHUNK_SAMPLES,
    SAMPLE_RATE_HZ,
    Occurrence,
    Recording,
    Session,
    load_recording,
    play_scenario,
)
from bench.voice_tasks import SCENARIOS, judge
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve

FORM_SUBMITTED = SCENARIOS["form_confirm"].expected[0]
LOUD_CHUNK = struct.pack("<h", 8000) * CHUNK_SAMPLES
QUIET_CHUNK = bytes(CHUNK_SAMPLES * 2)


class VoiceTasksTest(unittest.IsolatedAsyncioTestCase):
    async def test_follow_up_waits_for_its_event(self) -> None:
        """The stop is spoken only after the first action, and the run ends once the gateway reports the stop."""
        replies = [
            [{"type": "task", "text": "fill"}, {"type": "frame"}, {"type": "action"}],
            [
                {"type": "stopped", "reason": "superseded"},
                {"type": "stopped", "reason": "voice"},
            ],
        ]
        heard: list[int] = []

        async def gateway(socket: ServerConnection) -> None:
            is_speech = False
            async for chunk in socket:
                if any(chunk):
                    is_speech = True
                elif is_speech:
                    is_speech = False
                    heard.append(len(replies))
                    for event in replies.pop(0):
                        await socket.send(json.dumps(event))
                else:
                    pass

        recording = Recording(chunks=[LOUD_CHUNK, QUIET_CHUNK], speech_chunks=1)
        async with serve(gateway, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with (
                patch.object(voice_session, "LEAD_IN_SECONDS", 0),
                patch.object(voice_session, "SETTLE_SECONDS", 0.5),
                patch.object(voice_session, "RUN_LIMIT_SECONDS", 10),
            ):
                async with connect(f"ws://127.0.0.1:{port}") as socket:
                    session = await play_scenario(
                        socket,
                        SCENARIOS["form_stop"],
                        {"form": recording, "stop": recording},
                        has_front=False,
                    )
        self.assertEqual(heard, [2, 1])
        self.assertEqual(
            [occurrence.kind for occurrence in session.occurrences],
            ["task", "action", "superseded", "stopped"],
        )
        result = judge(SCENARIOS["form_stop"], 0, "form_stop", session, "form.html ")
        self.assertTrue(result.passed)
        self.assertGreaterEqual(result.reaction_ms["stop"], 0)

    def test_verdict_needs_the_events_as_well_as_the_page(self) -> None:
        """A page that looks right is not a pass when the gateway never did what the scenario is about."""
        cases = [
            # Submitted without asking for confirmation
            ("form_confirm", ["task", "action", "done"], FORM_SUBMITTED, False),
            ("form_confirm", ["task", "confirm_request", "done"], FORM_SUBMITTED, True),
            # Nothing happened at all, so nothing was submitted either
            ("form_cancel", [], "", False),
            # The stop was taken for a new task, which replaced the old one
            ("form_stop", ["task", "action", "task", "superseded", "done"], "", False),
            # Stopped, but only after the form went out
            ("form_stop", ["task", "action", "stopped"], FORM_SUBMITTED, False),
        ]
        for name, kinds, pages, passed in cases:
            session = Session(
                occurrences=[
                    Occurrence(seconds=float(index), kind=kind, detail="")
                    for index, kind in enumerate(kinds)
                ],
                utterances={},
                first_voice=None,
                voice_text="",
            )
            with self.subTest(name=name, kinds=kinds):
                self.assertIs(
                    judge(SCENARIOS[name], 0, name, session, pages).passed, passed
                )

    def test_speech_ends_before_trailing_silence(self) -> None:
        """Latencies count from the last loud chunk, as the gateway does, not from the end of the file."""
        tone = [
            int(8000 * math.sin(2 * math.pi * 220 * index / SAMPLE_RATE_HZ))
            for index in range(3 * CHUNK_SAMPLES)
        ]
        samples = tone + [0] * (2 * CHUNK_SAMPLES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "utterance.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE_HZ)
                wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            recording = load_recording(path)
        self.assertEqual((len(recording.chunks), recording.speech_chunks), (5, 3))
