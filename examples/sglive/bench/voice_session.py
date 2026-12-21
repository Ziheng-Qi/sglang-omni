"""Speaks one SGLive voice task into a gateway socket as a live microphone would, and collects what the gateway answers.

The recordings are cut into the chunks the web client sends and go out on a fixed clock with silence in between, so the gateway hears speech at its real pace. bench/voice_tasks.py runs and judges the scenarios; bench/realtime_tools.py plays the same recordings straight into a full-duplex server.
"""

import asyncio
import math
import time
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from websockets.asyncio.client import ClientConnection

SAMPLE_RATE_HZ = 16000
# The size the web client sends
CHUNK_SAMPLES = 2048
CHUNK_SECONDS = CHUNK_SAMPLES / SAMPLE_RATE_HZ
# The gateway's default VAD_RMS: it takes speech to end with the last chunk this loud, and so do the latencies here.
SPEECH_RMS = 500
LEAD_IN_SECONDS = 2
STARTUP_LIMIT_SECONDS = 60
# A run ends once no task is running and nothing was said or finished for this long; it must outlast the reaction to a change of plan.
SETTLE_SECONDS = 8
RUN_LIMIT_SECONDS = 150
# A declined confirmation ends its task without a done event.
TASK_ENDS = ("done", "declined", "stopped", "error")


@dataclass(kw_only=True, frozen=True)
class FollowUp:
    """An utterance played once count events of kind after have arrived since the utterance before it was queued.

    With action set, only action events of that name count. An event of kind reaction shows the gateway acted on it.
    """

    recording: str
    after: str
    reaction: str
    count: int = 1
    action: str = ""
    delay_seconds: float = 0.0


@dataclass(kw_only=True, frozen=True)
class Scenario:
    """One voice task: what is said, which events must happen, and what the open tabs must and must not show at the end.

    With answer_words set, the answers the executor gave must hold one of them.
    """

    start_page: str
    opening: str
    follow_ups: tuple[FollowUp, ...] = ()
    required: tuple[str, ...] = ()
    expected: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    answer_words: tuple[str, ...] = ()


@dataclass(kw_only=True, frozen=True)
class Recording:
    """An utterance cut into microphone chunks; speech_chunks counts them up to the last one the gateway takes as speech."""

    chunks: list[bytes]
    speech_chunks: int


class GatewayAction(BaseModel):
    action: str = ""


class GatewayEvent(BaseModel):
    type: str
    reason: str = ""
    text: str = ""
    answer: str = ""
    action: GatewayAction | None = None


@dataclass(kw_only=True, frozen=True)
class Utterance:
    """When an utterance began to play and when its speech ended."""

    started: float
    speech_ended: float


@dataclass(kw_only=True, frozen=True)
class Occurrence:
    """One gateway event as a run saw it: when, its kind, and the start of its JSON."""

    seconds: float
    kind: str
    detail: str


@dataclass(kw_only=True, frozen=True)
class Session:
    """What one run said and what it heard back from the gateway."""

    utterances: dict[str, Utterance]
    occurrences: list[Occurrence]
    first_voice: float | None
    voice_text: str
    answers: str


def load_recording(path: Path) -> Recording:
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            SAMPLE_RATE_HZ,
            1,
            2,
        ):
            raise ValueError(f"{path} must be 16 kHz mono 16-bit PCM")
        else:
            samples = wav.readframes(wav.getnframes())
    chunk_bytes = CHUNK_SAMPLES * 2
    chunks = [
        samples[start : start + chunk_bytes].ljust(chunk_bytes, b"\0")
        for start in range(0, len(samples), chunk_bytes)
    ]
    loud = [
        index
        for index, chunk in enumerate(chunks)
        if math.sqrt(
            sum(sample * sample for sample in array("h", chunk)) / CHUNK_SAMPLES
        )
        >= SPEECH_RMS
    ]
    if not loud:
        raise ValueError(f"{path} has no chunk at or above RMS {SPEECH_RMS}")
    else:
        return Recording(chunks=chunks, speech_chunks=loud[-1] + 1)


async def microphone(
    socket: ClientConnection,
    recordings: dict[str, Recording],
    queue: asyncio.Queue[str],
    utterances: dict[str, Utterance],
) -> None:
    """Sends silence, and each queued utterance, in chunks on a fixed clock, and notes when each one's speech ended."""
    silence = bytes(CHUNK_SAMPLES * 2)
    next_send = time.perf_counter()
    while True:
        if queue.empty():
            await socket.send(silence)
            next_send += CHUNK_SECONDS
            await asyncio.sleep(max(0.0, next_send - time.perf_counter()))
        else:
            name = queue.get_nowait()
            started = time.perf_counter()
            for index, chunk in enumerate(recordings[name].chunks):
                await socket.send(chunk)
                if index + 1 == recordings[name].speech_chunks:
                    utterances[name] = Utterance(
                        started=started, speech_ended=time.perf_counter()
                    )
                else:
                    pass
                next_send += CHUNK_SECONDS
                await asyncio.sleep(max(0.0, next_send - time.perf_counter()))


async def play_scenario(
    socket: ClientConnection,
    scenario: Scenario,
    recordings: dict[str, Recording],
    has_front: bool,
) -> Session:
    """Speaks the scenario into an open gateway socket and collects its events until the gateway has been idle."""
    queue: asyncio.Queue[str] = asyncio.Queue()
    utterances: dict[str, Utterance] = {}
    sender = asyncio.create_task(microphone(socket, recordings, queue, utterances))
    if has_front:
        async with asyncio.timeout(STARTUP_LIMIT_SECONDS):
            while (
                GatewayEvent.model_validate_json(await socket.recv()).type
                != "front_ready"
            ):
                pass
    else:
        pass
    loop = asyncio.get_running_loop()
    loop.call_later(LEAD_IN_SECONDS, queue.put_nowait, scenario.opening)
    queued = 1
    follow_ups = list(scenario.follow_ups)
    matches = 0
    occurrences: list[Occurrence] = []
    first_voice: float | None = None
    voice_text = ""
    answers = ""
    is_task_running = False
    quiet_since = time.perf_counter()
    opening_from = quiet_since + LEAD_IN_SECONDS
    deadline = quiet_since + RUN_LIMIT_SECONDS
    while (now := time.perf_counter()) < deadline:
        if len(utterances) == queued and not is_task_running:
            last_speech = max(
                utterance.speech_ended for utterance in utterances.values()
            )
            if now - max(quiet_since, last_speech) >= SETTLE_SECONDS:
                break
            else:
                pass
        else:
            pass
        try:
            message = await asyncio.wait_for(socket.recv(), timeout=1)
        except asyncio.TimeoutError:
            continue
        event = GatewayEvent.model_validate_json(message)
        now = time.perf_counter()
        if event.type == "frame":
            continue
        elif event.type == "front_audio":
            if first_voice is None and now >= opening_from:
                first_voice = now
            else:
                pass
            continue
        elif event.type == "front_text":
            voice_text += event.text
            continue
        elif event.type == "stopped" and event.reason == "superseded":
            # A newer task replaced the running one: the user asked for a change, not for a stop.
            kind = "superseded"
        else:
            kind = event.type
        occurrences.append(
            Occurrence(seconds=now, kind=kind, detail=str(message)[:300])
        )
        if kind == "done":
            answers += " " + event.answer
        else:
            pass
        action_name = event.action.action if event.action is not None else ""
        if (
            follow_ups
            and kind == follow_ups[0].after
            and follow_ups[0].action in ("", action_name)
        ):
            matches += 1
            is_due = matches == follow_ups[0].count
        else:
            is_due = False
        if is_due:
            follow_up = follow_ups.pop(0)
            matches = 0
            loop.call_later(
                follow_up.delay_seconds, queue.put_nowait, follow_up.recording
            )
            queued += 1
        else:
            pass
        if kind == "task":
            is_task_running = True
        elif kind in TASK_ENDS or (kind == "confirm_request" and not is_due):
            # Nobody is left to answer a confirmation request no follow-up was waiting for.
            is_task_running, quiet_since = False, now
        else:
            pass
    sender.cancel()
    return Session(
        utterances=utterances,
        occurrences=occurrences,
        first_voice=first_voice,
        voice_text=voice_text,
        answers=answers,
    )
