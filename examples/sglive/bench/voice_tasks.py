"""Runs SGLive voice tasks end to end and judges every run by what the browser page shows afterwards.

Each run starts its own gateway, so its own browser, session memory and front session, plays recorded utterances into /ws at the pace of a live microphone, and reads the open tabs through Chromium's debugging port. The gateway takes its model endpoints from the environment, so one command measures the cascade or a full-duplex front on the same tasks. The first four scenarios are those of tests/voice_run.py, spoken at the same moments and passed by the same rule. Usage, from examples/sglive: python -m bench.voice_tasks RECORDINGS --runs 5
"""

import argparse
import asyncio
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from bench.voice_session import (
    STARTUP_LIMIT_SECONDS,
    FollowUp,
    Scenario,
    Session,
    load_recording,
    play_scenario,
)
from websockets.asyncio.client import connect

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
LOCAL_HOST = "127.0.0.1"
# The spoken confirmation prompt plays before the user answers it
CONFIRM_PROMPT_SECONDS = 2.5
SHUTDOWN_LIMIT_SECONDS = 30
# A tab's address, the form's fields as they stand (null on a page without them), and the form's result line.
PAGE_STATE_SCRIPT = """[
  location.href,
  JSON.stringify(Object.fromEntries(["name", "email", "track", "lunch"].map((id) => {
    const field = document.getElementById(id);
    return [id, field && (field.type === "checkbox" ? field.checked : field.value)];
  }))),
  document.querySelector("#result")?.textContent ?? "",
].join(" ")"""
FORM_AS_ASKED = (
    '{"name":"Ada Lovelace","email":"ada@example.com","track":"Agents","lunch":true}'
)
# A word of either article's first paragraph, in English or Chinese: the answer read the paragraph out.
PARAGRAPH_WORDS = ("open-source", "PagedAttention", "开源")


CONFIRM = FollowUp(
    recording="confirm",
    after="confirm_request",
    reaction="action",
    delay_seconds=CONFIRM_PROMPT_SECONDS,
)
# The change of plan comes at the second action, and the stop at the first select after it, as in tests/voice_run.py.
SCENARIOS = {
    "form_confirm": Scenario(
        start_page="form.html",
        opening="form",
        follow_ups=(CONFIRM,),
        # The fields as asked, and a result line that begins with SUBMITTED
        expected=(FORM_AS_ASKED + " SUBMITTED",),
    ),
    "form_interrupt_stop": Scenario(
        start_page="form.html",
        opening="form",
        follow_ups=(
            FollowUp(recording="change_form", after="action", count=2, reaction="task"),
            FollowUp(
                recording="stop", after="action", action="select", reaction="stopped"
            ),
        ),
        expected=('"name":"Grace Hopper"', '"track":"Training"'),
        forbidden=("SUBMITTED",),
    ),
    "wiki": Scenario(
        start_page="wiki/index.html",
        opening="wiki",
        expected=("SGLang",),
        answer_words=PARAGRAPH_WORDS,
    ),
    "wiki_interrupt": Scenario(
        start_page="wiki/index.html",
        opening="wiki",
        follow_ups=(
            FollowUp(recording="change_wiki", after="action", count=2, reaction="task"),
        ),
        expected=("vLLM",),
        answer_words=PARAGRAPH_WORDS,
    ),
    # Not in tests/voice_run.py: the confirmation is declined, so nothing may be submitted.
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
}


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
    answers: str
    events: list[tuple[float, str, str]]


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
        and not any(text in pages for text in scenario.forbidden)
        and (
            not scenario.answer_words
            or any(word in session.answers for word in scenario.answer_words)
        ),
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
        answers=session.answers.strip(),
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
    """The address, the form fields and the form result of every open tab, read over Chromium's debugging port."""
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
