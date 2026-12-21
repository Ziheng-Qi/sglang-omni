"""Runs SGLive voice tasks end to end and judges every run by what the browser page shows afterwards.

Each run starts its own gateway, so its own browser, session memory and front session, plays recorded utterances into /ws at the pace of a live microphone, and reads the open tabs through Chromium's debugging port. The gateway takes its model endpoints from the environment, so one command measures the cascade or a full-duplex front on the same tasks. Usage, from examples/sglive: python -m bench.voice_tasks RECORDINGS --runs 5
"""

import argparse
import asyncio
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import time
import wave
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel
from websockets.asyncio.client import ClientConnection, connect

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
LOCAL_HOST = "127.0.0.1"
SAMPLE_RATE_HZ = 16000
# The size the web client sends
CHUNK_SAMPLES = 2048
CHUNK_SECONDS = CHUNK_SAMPLES / SAMPLE_RATE_HZ
# The gateway's default VAD_RMS: it takes speech to end with the last chunk this loud, and so do the latencies here.
SPEECH_RMS = 500
LEAD_IN_SECONDS = 2
# The spoken confirmation prompt plays before the user answers it
CONFIRM_PROMPT_SECONDS = 2.5
# A run ends once no task is running and nothing was said or finished for this long; it must outlast the reaction to a change of plan.
SETTLE_SECONDS = 8
RUN_LIMIT_SECONDS = 150
STARTUP_LIMIT_SECONDS = 60
SHUTDOWN_LIMIT_SECONDS = 30
PAGE_STATE_SCRIPT = (
    'location.href + " " + (document.querySelector("#result")?.textContent ?? "")'
)
# A declined confirmation ends its task without a done event.
TASK_ENDS = ("done", "declined", "stopped", "error")


@dataclass(kw_only=True, frozen=True)
class FollowUp:
    """An utterance played once an event of kind after has arrived; an event of kind reaction shows the gateway acted on it."""

    recording: str
    after: str
    reaction: str
    delay_seconds: float = 0.0


@dataclass(kw_only=True, frozen=True)
class Scenario:
    """One voice task: what is said, which events must happen, and what the open tabs must and must not show at the end."""

    start_page: str
    opening: str
    follow_ups: tuple[FollowUp, ...] = ()
    required: tuple[str, ...] = ()
    expected: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()


CONFIRM = FollowUp(
    recording="confirm",
    after="confirm_request",
    reaction="action",
    delay_seconds=CONFIRM_PROMPT_SECONDS,
)
SCENARIOS = {
    "form_confirm": Scenario(
        start_page="form.html",
        opening="form",
        follow_ups=(CONFIRM,),
        required=("confirm_request",),
        expected=(
            'SUBMITTED {"name":"Ada Lovelace","email":"ada@example.com","track":"Agents","lunch":true}',
        ),
    ),
    "form_cancel": Scenario(
        start_page="form.html",
        opening="form",
        follow_ups=(
            FollowUp(
                recording="cancel",
                after="confirm_request",
                reaction="declined",
                delay_seconds=CONFIRM_PROMPT_SECONDS,
            ),
        ),
        required=("confirm_request", "declined"),
        forbidden=("SUBMITTED",),
    ),
    "form_stop": Scenario(
        start_page="form.html",
        opening="form",
        follow_ups=(FollowUp(recording="stop", after="action", reaction="stopped"),),
        required=("stopped",),
        forbidden=("SUBMITTED",),
    ),
    "form_change": Scenario(
        start_page="form.html",
        opening="form",
        follow_ups=(
            FollowUp(recording="change_form", after="action", reaction="task"),
            CONFIRM,
        ),
        required=("confirm_request",),
        expected=(
            'SUBMITTED {"name":"Grace Hopper","email":"ada@example.com","track":"Training","lunch":true}',
        ),
    ),
    "wiki_search": Scenario(
        start_page="wiki/index.html",
        opening="wiki",
        required=("done",),
        expected=("/wiki/SGLang.html",),
    ),
    "wiki_change": Scenario(
        start_page="wiki/index.html",
        opening="wiki",
        follow_ups=(
            FollowUp(recording="change_wiki", after="action", reaction="task"),
        ),
        required=("done",),
        expected=("/wiki/vLLM.html",),
    ),
}


@dataclass(kw_only=True, frozen=True)
class Recording:
    """An utterance cut into microphone chunks; speech_chunks counts them up to the last one the gateway takes as speech."""

    chunks: list[bytes]
    speech_chunks: int


class GatewayEvent(BaseModel):
    type: str
    reason: str = ""
    text: str = ""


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


@dataclass(kw_only=True, frozen=True)
class Result:
    """One line of the output file: a run, its verdict, its latencies and its trace."""

    scenario: str
    run: int
    passed: bool
    pages: str
    first_action_ms: float | None
    first_voice_ms: float | None
    reaction_ms: dict[str, float | None]
    actions_after_stop: int
    voice_text: str
    events: list[tuple[float, str, str]]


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
    occurrences: list[Occurrence] = []
    first_voice: float | None = None
    voice_text = ""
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
        is_due = bool(follow_ups) and kind == follow_ups[0].after
        if is_due:
            follow_up = follow_ups.pop(0)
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
    )


def delay_ms(session: Session, recording: str, kind: str) -> float | None:
    """Milliseconds from the end of an utterance's speech to the first event of a kind since the utterance began.

    Negative when the gateway acted before the user had finished the last word.
    """
    if recording not in session.utterances:
        return None
    else:
        utterance = session.utterances[recording]
        since = [
            occurrence.seconds
            for occurrence in session.occurrences
            if occurrence.kind == kind and occurrence.seconds >= utterance.started
        ]
        return round((since[0] - utterance.speech_ended) * 1000, 1) if since else None


def judge(
    scenario: Scenario, run: int, name: str, session: Session, pages: str
) -> Result:
    """The verdict on one run, with the latencies and the trace it rests on."""
    kinds = [occurrence.kind for occurrence in session.occurrences]
    opening = session.utterances.get(scenario.opening)
    return Result(
        scenario=name,
        run=run,
        passed=all(kind in kinds for kind in scenario.required)
        and all(text in pages for text in scenario.expected)
        and not any(text in pages for text in scenario.forbidden),
        pages=pages,
        first_action_ms=delay_ms(session, scenario.opening, "action"),
        first_voice_ms=(
            round((session.first_voice - opening.speech_ended) * 1000, 1)
            if session.first_voice is not None and opening is not None
            else None
        ),
        reaction_ms={
            follow_up.recording: delay_ms(
                session, follow_up.recording, follow_up.reaction
            )
            for follow_up in scenario.follow_ups
        },
        actions_after_stop=(
            kinds[kinds.index("stopped") :].count("action") if "stopped" in kinds else 0
        ),
        voice_text=session.voice_text,
        events=[
            (
                round(occurrence.seconds - session.occurrences[0].seconds, 3),
                occurrence.kind,
                occurrence.detail,
            )
            for occurrence in session.occurrences
        ],
    )


async def read_pages(browser_port: int) -> str:
    """The address and the form result of every open tab, read over Chromium's debugging port."""
    targets = httpx.get(f"http://{LOCAL_HOST}:{browser_port}/json/list").json()
    states = []
    for target in targets:
        if target["type"] == "page":
            async with connect(target["webSocketDebuggerUrl"], max_size=None) as tab:
                request = {
                    "id": 1,
                    "method": "Runtime.evaluate",
                    "params": {"expression": PAGE_STATE_SCRIPT, "returnByValue": True},
                }
                await tab.send(json.dumps(request))
                states.append(json.loads(await tab.recv())["result"]["result"]["value"])
        else:
            pass
    return "\n".join(states)


def spread(values: list[float | None]) -> str:
    """Median, minimum and maximum of the values that were measured; too few runs for percentiles."""
    measured = [value for value in values if value is not None]
    if measured:
        return f"{statistics.median(measured):.0f} ({min(measured):.0f} to {max(measured):.0f}, n={len(measured)})"
    else:
        return "-"


def summary(results: list[Result]) -> str:
    """A Markdown table with one line per scenario."""
    lines = [
        "| Scenario | Passed | First action ms | First voice ms | Reaction ms |",
        "|---|---|---|---|---|",
    ]
    for name in dict.fromkeys(result.scenario for result in results):
        runs = [result for result in results if result.scenario == name]
        reactions = "; ".join(
            f"{follow_up.recording} {spread([run.reaction_ms[follow_up.recording] for run in runs])}"
            for follow_up in SCENARIOS[name].follow_ups
        )
        lines.append(
            f"| {name} | {sum(run.passed for run in runs)}/{len(runs)} "
            f"| {spread([run.first_action_ms for run in runs])} "
            f"| {spread([run.first_voice_ms for run in runs])} | {reactions or '-'} |"
        )
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recordings",
        type=Path,
        help="directory of 16 kHz mono WAVs named as in tests/make_wavs.py",
    )
    parser.add_argument("--runs", type=int, default=5, help="runs of every scenario")
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS)
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "voice_tasks.jsonl"
    )
    parser.add_argument("--gateway-port", type=int, default=8900)
    parser.add_argument("--browser-port", type=int, default=9222)
    options = parser.parse_args()
    names = {SCENARIOS[name].opening for name in options.scenarios} | {
        follow_up.recording
        for name in options.scenarios
        for follow_up in SCENARIOS[name].follow_ups
    }
    recordings = {
        name: load_recording(options.recordings / f"{name}.wav") for name in names
    }
    has_front = bool(os.environ.get("FRONT_WS", "off").removeprefix("off"))
    gateway_url = f"{LOCAL_HOST}:{options.gateway_port}"
    options.output.parent.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []
    # Scenarios take turns, so a server that drifts over the session affects all of them alike.
    for run in range(options.runs):
        for name in options.scenarios:
            scenario = SCENARIOS[name]
            gateway = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "gateway.server:app"]
                + ["--host", LOCAL_HOST, "--port", str(options.gateway_port)],
                cwd=ROOT,
                env={
                    **os.environ,
                    "START_URL": (ROOT / "testpage" / scenario.start_page).as_uri(),
                    "CDP_PORT": str(options.browser_port),
                },
            )
            try:
                started = time.perf_counter()
                while True:
                    try:
                        httpx.get(f"http://{gateway_url}/metrics").raise_for_status()
                        break
                    except httpx.TransportError:
                        if time.perf_counter() - started > STARTUP_LIMIT_SECONDS:
                            raise
                        else:
                            await asyncio.sleep(0.25)
                async with connect(f"ws://{gateway_url}/ws", max_size=None) as socket:
                    session = await play_scenario(
                        socket, scenario, recordings, has_front
                    )
                    pages = await read_pages(options.browser_port)
            finally:
                gateway.terminate()
                gateway.wait(timeout=SHUTDOWN_LIMIT_SECONDS)
            result = judge(scenario, run, name, session, pages)
            results.append(result)
            with options.output.open("a") as output:
                output.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
            logger.info(
                f"{name} run {run}: passed={result.passed} first_action_ms={result.first_action_ms} "
                f"reaction_ms={result.reaction_ms} pages={pages!r}"
            )
    print(summary(results))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # One line per HTTP request would bury the result lines.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main())
