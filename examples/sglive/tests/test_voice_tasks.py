"""Checks the voice task bench against a scripted gateway socket: when it speaks, when it stops listening, and what it counts as a pass."""

import asyncio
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
from bench.voice_tasks import FORM_AS_ASKED, SCENARIOS, judge
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve

PAGE = "file:///testpage/"
NO_FORM = ' {"name":null,"email":null,"track":null,"lunch":null} '
FORM_REVISED = (
    '{"name":"Grace Hopper","email":"ada@example.com","track":"Training","lunch":true}'
)
LOUD_CHUNK = struct.pack("<h", 8000) * CHUNK_SAMPLES
QUIET_CHUNK = bytes(CHUNK_SAMPLES * 2)
PAUSE_SECONDS = 0.4


def action(name: str) -> dict[str, object]:
    return {"type": "action", "action": {"action": name}}


class VoiceTasksTest(unittest.IsolatedAsyncioTestCase):
    async def test_follow_ups_wait_for_their_moments(self) -> None:
        """The change of plan is spoken at the second action and the stop at the first select after it, behind a voice front that has to be ready first."""
        replies = [
            [
                {"type": "task", "text": "fill"},
                {"type": "frame"},
                action("click"),
                {"pause": PAUSE_SECONDS},
                action("type"),
            ],
            [
                {"type": "stopped", "reason": "superseded"},
                {"type": "task", "text": "revise"},
                action("type"),
                {"pause": PAUSE_SECONDS},
                action("select"),
            ],
            [{"type": "stopped", "reason": "voice"}],
        ]

        async def gateway(socket: ServerConnection) -> None:
            await socket.send(json.dumps({"type": "front_ready"}))
            is_speech = False
            async for chunk in socket:
                if any(chunk):
                    is_speech = True
                elif is_speech:
                    is_speech = False
                    for event in replies.pop(0):
                        if "pause" in event:
                            await asyncio.sleep(event["pause"])
                        else:
                            await socket.send(json.dumps(event))
                else:
                    pass

        recording = Recording(chunks=[LOUD_CHUNK, QUIET_CHUNK], speech_chunks=1)
        scenario = SCENARIOS["form_interrupt_stop"]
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
                        scenario,
                        {name: recording for name in ("form", "change_form", "stop")},
                        has_front=True,
                    )
        self.assertEqual(replies, [])
        kinds = [occurrence.kind for occurrence in session.occurrences]
        self.assertEqual(
            kinds,
            ["task", "action", "action", "superseded", "task"]
            + ["action", "action", "stopped"],
        )
        actions = [
            occurrence.seconds
            for occurrence in session.occurrences
            if occurrence.kind == "action"
        ]
        # Each follow-up began after the action it waits for, so not at the one a pause earlier.
        self.assertGreater(session.utterances["change_form"].started, actions[1])
        self.assertGreater(session.utterances["stop"].started, actions[3])
        page = PAGE + "form.html " + FORM_REVISED + " "
        result = judge(scenario, 0, "form_interrupt_stop", session, page)
        self.assertTrue(result.passed)
        self.assertGreaterEqual(result.reaction_ms["stop"], 0)

    def test_verdict_follows_the_page_the_answer_and_the_events(self) -> None:
        """The first four scenarios pass by the rule of tests/voice_run.py; the declined confirmation also needs its events."""
        form = PAGE + "form.html "
        submitted = " SUBMITTED " + FORM_AS_ASKED
        article = "SGLang is an open-source serving framework."
        cases = [
            ("form_confirm", [], form + FORM_AS_ASKED + submitted, "", True),
            # A field was changed after the form went out
            ("form_confirm", [], form + FORM_REVISED + submitted, "", False),
            # Filled in as asked and never submitted
            ("form_confirm", [], form + FORM_AS_ASKED + " ", "", False),
            ("form_interrupt_stop", [], form + FORM_REVISED + " ", "", True),
            # The stop came after the revised form went out
            (
                "form_interrupt_stop",
                [],
                form + FORM_REVISED + " SUBMITTED " + FORM_REVISED,
                "",
                False,
            ),
            # Stopped before the change of plan reached the form
            ("form_interrupt_stop", [], form + FORM_AS_ASKED + " ", "", False),
            ("wiki", [], PAGE + "wiki/SGLang.html" + NO_FORM, article, True),
            # The right article is open, but the answer does not read it out
            ("wiki", [], PAGE + "wiki/SGLang.html" + NO_FORM, "Done.", False),
            # The paragraph of the first article, read out after the change of plan
            ("wiki_interrupt", [], PAGE + "wiki/SGLang.html" + NO_FORM, article, False),
            # Nothing happened at all, so nothing was submitted either
            ("form_cancel", [], form + FORM_AS_ASKED + " ", "", False),
            (
                "form_cancel",
                ["task", "confirm_request", "declined"],
                form + FORM_AS_ASKED + " ",
                "",
                True,
            ),
        ]
        for name, kinds, pages, answers, passed in cases:
            session = Session(
                occurrences=[
                    Occurrence(seconds=float(index), kind=kind, detail="")
                    for index, kind in enumerate(kinds)
                ],
                utterances={},
                first_voice=None,
                voice_text="",
                answers=answers,
            )
            with self.subTest(name=name, pages=pages, answers=answers):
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
