"""Checks the realtime tool probe against a scripted /v1/realtime socket, and what it counts as the expected call."""

import json
import struct
import unittest
from unittest.mock import patch

from bench import realtime_tools
from bench.realtime_tools import Call, Case, Suite, is_expected, probe
from bench.voice_session import CHUNK_SAMPLES, CHUNK_SECONDS, Recording
from websockets.asyncio.server import ServerConnection, serve

LOUD_CHUNK = struct.pack("<h", 8000) * CHUNK_SAMPLES
QUIET_CHUNK = bytes(CHUNK_SAMPLES * 2)


class RealtimeToolsTest(unittest.IsolatedAsyncioTestCase):
    async def test_case_follows_the_protocol(self) -> None:
        """The session is configured first, the screenshot comes before the speech, and the call gets its own output."""
        received: list[dict[str, str]] = []

        async def server(socket: ServerConnection) -> None:
            is_speech = False
            async for message in socket:
                event = json.loads(message)
                if event["type"] == "input_audio_buffer.append":
                    is_loud = event["audio"].strip("A=") != ""
                    received.append(
                        {"type": "speech" if is_loud else "silence", **event["sglang"]}
                    )
                    if is_loud:
                        is_speech = True
                    elif is_speech:
                        is_speech = False
                        call = {
                            "type": "response.function_call_arguments.done",
                            "response_id": "response-1",
                            "call_id": "call-1",
                            "name": "click",
                            "arguments": '{"x": 290, "y": 550}',
                        }
                        await socket.send(json.dumps(call))
                        done = {
                            "type": "response.done",
                            "response": {"id": "response-1"},
                        }
                        await socket.send(json.dumps(done))
                    else:
                        pass
                else:
                    received.append(event)
                    if event["type"] == "session.update":
                        await socket.send(json.dumps({"type": "session.updated"}))
                    else:
                        pass

        suite = Suite(
            session={"tools": [{"type": "function", "name": "click"}]},
            call_outputs={"click": "Clicked."},
            cases={
                "submit": Case(
                    recording="submit",
                    call="click",
                    image="form.jpg",
                    box=(250, 520, 330, 580),
                )
            },
        )
        recording = Recording(chunks=[LOUD_CHUNK, QUIET_CHUNK], speech_chunks=1)
        async with serve(server, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            with (
                patch.object(realtime_tools, "LEAD_IN_SECONDS", CHUNK_SECONDS),
                patch.object(realtime_tools, "QUIET_SECONDS", 0.5),
            ):
                result = await probe(
                    f"ws://127.0.0.1:{port}", suite, "submit", 0, recording, b"jpeg"
                )
        self.assertTrue(result.passed)
        self.assertGreaterEqual(result.calls[0].after_speech_ms, 0)
        kinds = [event["type"] for event in received]
        self.assertEqual(
            kinds[:4],
            ["session.update", "silence", "sglang.input_image.append", "speech"],
        )
        self.assertEqual(received[0]["session"], suite.session)
        audio = [event for event in received if event["type"] in ("speech", "silence")]
        self.assertEqual([event["seq"] for event in audio], list(range(len(audio))))
        outputs = [
            event for event in received if event["type"] == "conversation.item.create"
        ]
        self.assertEqual(
            [event["item"] for event in outputs],
            [
                {
                    "type": "function_call_output",
                    "call_id": "call-1",
                    "output": "Clicked.",
                }
            ],
        )
        self.assertTrue(
            all(event["event_id"] for event in received if "event_id" in event)
        )

    async def test_sound_before_the_end_of_speech_is_negative(self) -> None:
        """A model that starts to speak while the user still talks is timed before the end of the speech, not dropped."""

        async def server(socket: ServerConnection) -> None:
            has_spoken = False
            async for message in socket:
                event = json.loads(message)
                if event["type"] == "session.update":
                    await socket.send(json.dumps({"type": "session.updated"}))
                elif (
                    event["type"] == "input_audio_buffer.append"
                    and event["audio"].strip("A=") != ""
                    and not has_spoken
                ):
                    has_spoken = True
                    sound = {
                        "type": "response.output_audio.delta",
                        "response_id": "response-1",
                        "delta": "AAAA",
                    }
                    await socket.send(json.dumps(sound))
                    done = {"type": "response.done", "response": {"id": "response-1"}}
                    await socket.send(json.dumps(done))
                else:
                    pass

        suite = Suite(
            session={},
            call_outputs={},
            cases={"chat": Case(recording="chat", call=None)},
        )
        recording = Recording(chunks=[LOUD_CHUNK] * 4, speech_chunks=4)
        async with serve(server, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            with (
                patch.object(realtime_tools, "LEAD_IN_SECONDS", CHUNK_SECONDS),
                patch.object(realtime_tools, "QUIET_SECONDS", 0.5),
            ):
                result = await probe(
                    f"ws://127.0.0.1:{port}", suite, "chat", 0, recording, None
                )
        self.assertTrue(result.passed)
        # The sound answers the first of four loud chunks, three chunks before the last one leaves.
        self.assertIsNotNone(result.first_audio_ms)
        self.assertLess(result.first_audio_ms, -2 * CHUNK_SECONDS * 1000)
        self.assertGreater(result.first_audio_ms, -4 * CHUNK_SECONDS * 1000)
        self.assertEqual(
            [kind for after_speech_ms, kind in result.events if after_speech_ms < 0],
            ["response.done"],
        )

    def test_expected_call(self) -> None:
        """Only the one call the case names passes, with its words and its point; small talk passes only without a call."""
        task = Case(recording="wiki", call="computer_task", arguments=("改搜", "vllm"))
        click = Case(recording="submit", call="click", box=(250, 520, 330, 580))
        chat = Case(recording="chat", call=None)
        # The server escapes non-ASCII text in the arguments it sends.
        search = json.dumps({"instruction": "改搜 vLLM"})
        cases = [
            (task, [("computer_task", search)], True),
            (task, [("computer_task", search), ("computer_task", search)], False),
            (task, [("stop_task", search)], False),
            (task, [("computer_task", '{"instruction": "搜索 SGLang"}')], False),
            (task, [("computer_task", '{"instruction": "改搜 vLLM')], False),
            (task, [], False),
            (click, [("click", '{"x": 290, "y": 550}')], True),
            (click, [("click", '{"x": 290, "y": 600}')], False),
            (click, [("click", '{"x": "290", "y": 550}')], False),
            (chat, [], True),
            (chat, [("computer_task", search)], False),
        ]
        for case, calls, passed in cases:
            with self.subTest(case=case.recording, calls=calls):
                made = [
                    Call(name=name, arguments=arguments, after_speech_ms=0.0)
                    for name, arguments in calls
                ]
                self.assertIs(is_expected(case, made), passed)
