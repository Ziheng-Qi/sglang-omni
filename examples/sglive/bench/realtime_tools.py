"""Probes which tool a full-duplex model calls for one spoken request, straight on /v1/realtime.

Every case opens its own session with the suite's session.update, plays one recorded utterance at the pace of a live microphone (after a screenshot, when the case has one), answers any call with the suite's output for that tool, and checks the call's name and arguments. Times count from the end of the utterance, so a sound or a call the model makes before the user has finished is negative. The suite is a JSON file, so the tools and the prompt are those of the model under test. Usage, from examples/sglive: python -m bench.realtime_tools REALTIME_URL SUITE RECORDINGS --runs 3
"""

import argparse
import asyncio
import base64
import itertools
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from bench.voice_session import CHUNK_SAMPLES, CHUNK_SECONDS, Recording, load_recording
from bench.voice_tasks import ROOT, spread
from pydantic import BaseModel, JsonValue
from websockets.asyncio.client import ClientConnection, connect

logger = logging.getLogger(__name__)

LEAD_IN_SECONDS = 1
# A case ends once no response is open and the server has said nothing for this long after the speech.
QUIET_SECONDS = 5
CASE_LIMIT_SECONDS = 40


class Case(BaseModel):
    """One spoken request: the tool it must lead to (none for small talk) and what the call's arguments must hold."""

    recording: str
    call: str | None
    arguments: tuple[str, ...] = ()
    # A screenshot sent just before the utterance, as a path beside the suite file
    image: str | None = None
    # Left, top, right and bottom bounds for the call's x and y
    box: tuple[float, float, float, float] | None = None


class Suite(BaseModel):
    session: dict[str, JsonValue]
    # What the client answers a call with, by tool name
    call_outputs: dict[str, str]
    cases: dict[str, Case]


class Response(BaseModel):
    id: str


class ServerEvent(BaseModel):
    type: str
    response_id: str = ""
    response: Response | None = None
    delta: str = ""
    call_id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass(kw_only=True, frozen=True)
class Call:
    name: str
    arguments: str
    after_speech_ms: float


@dataclass(kw_only=True, frozen=True)
class Result:
    """One line of the output file: a run of a case, its verdict, its calls and its latencies."""

    case: str
    run: int
    passed: bool
    calls: list[Call]
    first_audio_ms: float | None
    spoken: str
    errors: list[str]
    events: list[tuple[float, str]]


def is_expected(case: Case, calls: list[Call]) -> bool:
    """Whether the calls are exactly the one the case asks for, or none when it asks for none."""
    if case.call is None:
        return not calls
    elif [call.name for call in calls] != [case.call]:
        return False
    else:
        try:
            arguments = json.loads(calls[0].arguments)
        except ValueError:
            return False
        spelled = json.dumps(arguments, ensure_ascii=False).lower()
        is_inside = case.box is None or (
            isinstance(arguments, dict)
            and isinstance(arguments.get("x"), (int, float))
            and isinstance(arguments.get("y"), (int, float))
            and case.box[0] <= arguments["x"] <= case.box[2]
            and case.box[1] <= arguments["y"] <= case.box[3]
        )
        return is_inside and all(text.lower() in spelled for text in case.arguments)


async def speak(
    socket: ClientConnection,
    recording: Recording,
    image: bytes | None,
    lead_in_chunks: int,
    started: float,
) -> None:
    """Streams silence, the screenshot, the utterance, then silence without end, one chunk per tick of a clock that begins at started."""
    silence = bytes(CHUNK_SAMPLES * 2)
    chunks = itertools.chain(
        [silence] * lead_in_chunks, recording.chunks, itertools.repeat(silence)
    )
    next_send = started
    for sequence, chunk in enumerate(chunks):
        if sequence == lead_in_chunks and image is not None:
            shown = {
                "type": "sglang.input_image.append",
                "event_id": "image",
                "image": base64.b64encode(image).decode(),
                "sglang": {"t_ms": sequence * CHUNK_SECONDS * 1000},
            }
            await socket.send(json.dumps(shown))
        else:
            pass
        heard = {
            "type": "input_audio_buffer.append",
            "event_id": f"audio-{sequence}",
            "audio": base64.b64encode(chunk).decode(),
            "sglang": {"seq": sequence},
        }
        await socket.send(json.dumps(heard))
        next_send += CHUNK_SECONDS
        await asyncio.sleep(max(0.0, next_send - time.perf_counter()))


async def probe(
    url: str,
    suite: Suite,
    name: str,
    run: int,
    recording: Recording,
    image: bytes | None,
) -> Result:
    """Runs one case in a session of its own."""
    case = suite.cases[name]
    calls: list[Call] = []
    errors: list[str] = []
    events: list[tuple[float, str]] = []
    open_responses: set[str] = set()
    first_audio_ms: float | None = None
    spoken = ""
    async with connect(url, max_size=None) as socket:
        update = {
            "type": "session.update",
            "event_id": "session",
            "session": suite.session,
        }
        await socket.send(json.dumps(update))
        while True:
            message = await socket.recv()
            event = ServerEvent.model_validate_json(message)
            if event.type == "session.updated":
                break
            elif event.type == "error":
                raise RuntimeError(f"the server refused the suite's session: {message}")
            else:
                pass
        # The sender keeps a fixed clock, so the moments the utterance starts and its last loud chunk leaves are known ahead, and a sound or a call that comes before the user has finished gets a negative time.
        lead_in_chunks = round(LEAD_IN_SECONDS / CHUNK_SECONDS)
        started = time.perf_counter()
        speech_start = started + lead_in_chunks * CHUNK_SECONDS
        speech_end = speech_start + (recording.speech_chunks - 1) * CHUNK_SECONDS
        sender = asyncio.create_task(
            speak(socket, recording, image, lead_in_chunks, started)
        )
        last_heard = started
        while True:
            now = time.perf_counter()
            if now - speech_end >= CASE_LIMIT_SECONDS or (
                not open_responses
                and now - max(speech_end, last_heard) >= QUIET_SECONDS
            ):
                break
            else:
                pass
            try:
                message = await asyncio.wait_for(socket.recv(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            event = ServerEvent.model_validate_json(message)
            last_heard = time.perf_counter()
            after_speech_ms = round((last_heard - speech_end) * 1000, 1)
            if event.response_id:
                open_responses.add(event.response_id)
            else:
                pass
            if event.type == "response.output_audio.delta":
                if first_audio_ms is None and last_heard >= speech_start:
                    first_audio_ms = after_speech_ms
                else:
                    pass
                continue
            elif event.type.endswith(".delta"):
                spoken += event.delta
                continue
            elif event.type == "response.function_call_arguments.done":
                calls.append(
                    Call(
                        name=event.name,
                        arguments=event.arguments,
                        after_speech_ms=after_speech_ms,
                    )
                )
                answer = {
                    "type": "conversation.item.create",
                    "event_id": f"output-{event.call_id}",
                    "item": {
                        "type": "function_call_output",
                        "call_id": event.call_id,
                        "output": suite.call_outputs.get(
                            event.name, f"There is no tool named {event.name}."
                        ),
                    },
                }
                await socket.send(json.dumps(answer))
            elif event.type == "response.done" and event.response is not None:
                open_responses.discard(event.response.id)
            elif event.type == "error":
                errors.append(str(message)[:300])
            else:
                pass
            events.append((after_speech_ms, event.type))
        sender.cancel()
    return Result(
        case=name,
        run=run,
        passed=is_expected(case, calls) and not errors,
        calls=calls,
        first_audio_ms=first_audio_ms,
        spoken=spoken,
        errors=errors,
        events=events,
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="the server's /v1/realtime WebSocket address")
    parser.add_argument(
        "suite", type=Path, help="JSON file: session, call_outputs and cases"
    )
    parser.add_argument("recordings", type=Path, help="directory of 16 kHz mono WAVs")
    parser.add_argument("--runs", type=int, default=3, help="runs of every case")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "realtime_tools.jsonl"
    )
    options = parser.parse_args()
    suite = Suite.model_validate_json(options.suite.read_bytes())
    recordings = {
        case.recording: load_recording(options.recordings / f"{case.recording}.wav")
        for case in suite.cases.values()
    }
    images = {
        case.image: (options.suite.parent / case.image).read_bytes()
        for case in suite.cases.values()
        if case.image is not None
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []
    # Cases take turns, so a server that drifts over the session affects all of them alike.
    for run in range(options.runs):
        for name, case in suite.cases.items():
            result = await probe(
                options.url,
                suite,
                name,
                run,
                recordings[case.recording],
                images.get(case.image) if case.image is not None else None,
            )
            results.append(result)
            with options.output.open("a") as output:
                output.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
            logger.info(
                f"{name} run {run}: passed={result.passed} calls={result.calls} "
                f"first_audio_ms={result.first_audio_ms} spoken={result.spoken!r} errors={result.errors}"
            )
    print("| Case | Passed | Call ms | First audio ms |")
    print("|---|---|---|---|")
    for name in suite.cases:
        runs = [result for result in results if result.case == name]
        call_ms = [call.after_speech_ms for run in runs for call in run.calls[:1]]
        print(
            f"| {name} | {sum(run.passed for run in runs)}/{len(runs)} | {spread(call_ms)} "
            f"| {spread([run.first_audio_ms for run in runs])} |"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
