"""`roark-device eval`: scenario files, checks, local TTS, and whole scripted calls.

The calls run against the fake Roark API on 127.0.0.1 and a fake agent that really
listens: it reads the device's outgoing WebRTC track (the SDK's own MicTrack), takes
a turn when the scripted user goes quiet, and calls device tools over the data
channel. The tools are real Python functions run by the device. Nothing leaves the
machine.
"""

from __future__ import annotations

import asyncio
import json
import sys
import wave
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from fakes import FakeConnection
from handshake import AGENT, API_KEY, SESSION

from roark_device import ToolRegistry
from roark_device.audio.base import SAMPLE_RATE, is_audible
from roark_device.audio.resample import frame_to_mono
from roark_device.cli import EXIT_CONFIG, main
from roark_device.config import DeviceConfig
from roark_device.errors import ConfigError
from roark_device.evals import prepare, run_suite
from roark_device.evals.checks import evaluate, judge, matches, says
from roark_device.evals.report import to_dict, to_junit, to_text
from roark_device.evals.runner import (
    ScenarioResult,
    ToolRoundTrip,
    TranscriptLine,
    TurnRecord,
)
from roark_device.evals.scenario import find_scenarios, load_scenario, load_scenarios
from roark_device.evals.speech import Speaker, read_wav, write_wav

LINK = f"https://platform.roark.ai/calls/{SESSION}/transcript"


def tone(secs: float, rate: int = SAMPLE_RATE, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(secs * rate)) / rate
    return (np.sin(2 * np.pi * freq * t) * 0.3 * 32767).astype(np.int16)


def wav(path: Path, secs: float = 0.4, rate: int = SAMPLE_RATE) -> Path:
    write_wav(path, tone(secs, rate), rate)
    return path


def scenario_file(directory: Path, name: str, body: str, turns: int = 2) -> Path:
    for i in range(1, turns + 1):
        if not (directory / f"u{i}.wav").exists():
            wav(directory / f"u{i}.wav")
    path = directory / f"{name}.toml"
    path.write_text(body)
    return path


FAST = """
first_turn_wait_secs = 1
agent_quiet_secs = 0.3
reply_timeout_secs = 2
timeout_secs = 20
"""


# --- the fake agent ----------------------------------------------------------------------------


class ListeningAgent(FakeConnection):
    """Greets, then answers each user turn from ``plan`` once the user has gone quiet.

    A plan step: ``{"heard": what the agent transcribes, "tool": (name, args),
    "reply": what it says ("{result}" is the tool's answer), "end": hang up after}``.
    ``reply`` None means the agent says nothing to that turn.
    """

    plan: ClassVar[list[dict[str, Any]]] = []
    greeting: str | None = "Hi, how can I help?"

    async def connect(self) -> None:
        await super().connect()
        self.task = asyncio.ensure_future(self._script())

    async def _speak(self, text: str) -> None:
        self.agent_track.say(tone(0.4, 48_000, 300))
        await self.emit("app-message", {"type": "transcript", "role": "assistant", "text": text})

    async def _user_turn(self) -> bool:
        """Wait for audible user audio followed by 0.3 s of quiet. False if the call ended."""
        heard = False
        quiet = 0.0
        while True:
            try:
                frame = await self.audio_track.recv()
            except Exception:
                return False
            pcm, rate = frame_to_mono(frame)
            if is_audible(pcm):
                heard, quiet = True, 0.0
            elif heard:
                quiet += pcm.size / rate
                if quiet >= 0.3:
                    return True

    async def _script(self) -> None:
        await asyncio.sleep(0.01)
        await self.emit("connected")
        while self.audio_track is None:
            await asyncio.sleep(0.01)
        if self.greeting:
            await self._speak(self.greeting)
        for i, step in enumerate(self.plan):
            if not await self._user_turn():
                return
            await self.emit(
                "app-message", {"type": "transcript", "role": "user", "text": step["heard"]}
            )
            result = ""
            if "tool" in step:
                name, args = step["tool"]
                call_id = f"call-{i}"
                await self.emit(
                    "app-message",
                    {"type": "tool_call_request", "id": call_id, "name": name, "arguments": args},
                )
                for _ in range(500):
                    replies = [m for m in self.sent_app_messages if m.get("id") == call_id]
                    if replies:
                        result = replies[0].get("result") or replies[0].get("error") or ""
                        break
                    await asyncio.sleep(0.01)
            if step.get("reply") is not None:
                await asyncio.sleep(0.1)
                await self._speak(step["reply"].format(result=result))
            if step.get("end"):
                await asyncio.sleep(0.5)
                await self.emit("app-message", {"type": "ended", "reason": "completed"})
                return


def agent_with(plan: list[dict[str, Any]], greeting: str | None = "Hi, how can I help?") -> type:
    return type("Agent", (ListeningAgent,), {"plan": plan, "greeting": greeting})


def weather_tools(calls: list[str]) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool
    def get_weather(location: str) -> str:
        """Current weather for a place."""
        calls.append(location)
        return f"In {location} it's overcast and 15°C."

    @registry.tool
    def get_time() -> str:
        """The time."""
        return "It's noon."

    return registry


def config_for(api: Any, **overrides: Any) -> DeviceConfig:
    return DeviceConfig(
        api_key=API_KEY,
        agent_id=AGENT,
        base_url=api.base_url,
        app_url="https://platform.roark.ai",
        connect_attempts=1,
        **overrides,
    )


async def run_one(api, path: Path, agent: type, registry: ToolRegistry, **kwargs):
    scenario = load_scenario(path)
    prepared = [prepare(scenario, Speaker("off"))]
    return await asyncio.wait_for(
        run_suite(
            prepared,
            config_for(api),
            tools=registry.tools,
            connection_factory=lambda ice: agent(ice),
            echo=False,
            **kwargs,
        ),
        30,
    )


WEATHER = (
    FAST
    + """
name = "Weather in Valletta"

[[turns]]
audio = "u1.wav"
say = "What's the weather like in Valletta?"
agent_says = ["Valletta"]

[[turns]]
audio = "u2.wav"
say = "Thanks, goodbye."

[expect]
max_duration_secs = 30
agent_says = ["overcast"]
agent_matches = ['\\d+ ?°C']
forbid_tools = ["get_time"]
only_listed_tools = true

[[expect.tools]]
name = "get_weather"
args = { location = "valletta" }
times = 1
"""
)

WEATHER_PLAN = [
    {
        "heard": "What's the weather like in Valletta?",
        "tool": ("get_weather", {"location": "Valletta"}),
        "reply": "{result}",
    },
    {"heard": "Thanks, goodbye."},  # a stop phrase: the device hangs up
]


# --- whole calls -------------------------------------------------------------------------------


async def test_a_scenario_runs_a_real_call_with_the_real_tool_and_passes(api, tmp_path):
    path = scenario_file(tmp_path, "weather", WEATHER)
    calls: list[str] = []
    suite = await run_one(api, path, agent_with(WEATHER_PLAN), weather_tools(calls))

    assert suite.ok, to_text(suite)
    [s] = suite.scenarios
    assert s.status == "passed"
    assert calls == ["Valletta"]  # the device's own function ran, with the agent's arguments
    assert s.conversation_id == SESSION and s.url == LINK
    assert s.end_reason == "stop_phrase" and s.connected
    assert [t.played for t in s.turns] == [True, True]
    assert s.turns[0].answered is True and s.turns[0].reply_latency_ms is not None
    [trip] = s.tool_calls
    assert trip.name == "get_weather" and trip.arguments == {"location": "Valletta"}
    assert trip.result == "In Valletta it's overcast and 15°C." and trip.turn == 1
    assert [(line.role, line.turn) for line in s.transcript] == [
        ("assistant", 0),
        ("user", 1),
        ("assistant", 1),
        ("user", 2),
    ]
    assert api.count("mint") == 1 and api.ended == 1

    report = to_dict(suite)
    assert report["ok"] and report["passed"] == 1 and report["failed"] == 0
    assert report["scenarios"][0]["url"] == LINK
    assert report["scenarios"][0]["tool_calls"][0]["ok"] is True
    json.dumps(report)  # serialisable as is
    text = to_text(suite)
    assert "PASS  Weather in Valletta" in text and LINK in text
    assert "1 passed, 0 failed, 0 errors" in text


async def test_failed_expectations_fail_the_scenario_with_reasons(api, tmp_path):
    body = WEATHER.replace('agent_says = ["overcast"]', 'agent_says = ["sunny"]').replace(
        'location = "valletta"', 'location = "Paris"'
    )
    path = scenario_file(tmp_path, "weather", body)
    suite = await run_one(api, path, agent_with(WEATHER_PLAN), weather_tools([]))

    [s] = suite.scenarios
    assert s.status == "failed" and not suite.ok
    failed = {c.name: c.detail for c in s.checks if not c.passed}
    assert failed == {
        'agent says "sunny"': "not in the agent's transcript",
        "tool get_weather with {'location': 'Paris'}": "called 0 times, expected 1",
    }
    junit = ET.fromstring(to_junit(suite))
    assert junit.get("failures") == "1"
    assert "sunny" in junit.find("testcase/failure").get("message")


async def test_the_eval_hangs_up_once_the_last_turn_is_answered(api, tmp_path):
    path = scenario_file(
        tmp_path,
        "hangup",
        FAST + '[[turns]]\naudio = "u1.wav"\n[[turns]]\naudio = "u2.wav"\n',
    )
    plan = [{"heard": "one", "reply": "First answer."}, {"heard": "two", "reply": "Second."}]
    suite = await run_one(api, path, agent_with(plan), ToolRegistry())
    [s] = suite.scenarios
    assert s.status == "passed", to_text(suite)
    assert s.end_reason == "hung_up"
    assert [t.answered for t in s.turns] == [True, True]
    assert s.agent_text(2) == "Second."


async def test_the_agent_ending_the_call_early_fails_every_turn_played(api, tmp_path):
    path = scenario_file(
        tmp_path, "early", FAST + '[[turns]]\naudio = "u1.wav"\n[[turns]]\naudio = "u2.wav"\n'
    )
    plan = [{"heard": "one", "reply": "Bye now.", "end": True}]
    suite = await run_one(api, path, agent_with(plan), ToolRegistry())
    [s] = suite.scenarios
    assert s.end_reason == "agent_ended" and s.status == "failed"
    assert [t.played for t in s.turns] == [True, False]
    failed = [c for c in s.checks if not c.passed]
    assert [c.name for c in failed] == ["every turn played"]


async def test_a_turn_with_no_answer_is_reported(api, tmp_path):
    path = scenario_file(
        tmp_path, "silent", FAST + '[[turns]]\naudio = "u1.wav"\n[[turns]]\naudio = "u2.wav"\n'
    )
    plan = [{"heard": "one", "reply": None}, {"heard": "two", "reply": "Here."}]
    suite = await run_one(api, path, agent_with(plan, greeting=None), ToolRegistry())
    [s] = suite.scenarios
    assert [t.answered for t in s.turns] == [False, True]
    failed = {c.name: c.detail for c in s.checks if not c.passed}
    assert failed == {"every turn answered": "no answer to turn 1 within 2s"}


async def test_a_config_refusal_stops_the_suite(api, tmp_path):
    api.mint_responses = [(403, {"code": "forbidden", "message": "Device sessions are off."})]
    path = scenario_file(tmp_path, "weather", WEATHER)
    suite = await run_one(api, path, agent_with(WEATHER_PLAN), weather_tools([]))
    assert suite.scenarios == [] and suite.config_refusal and not suite.ok
    assert "Device sessions may not be enabled" in (suite.aborted or "")


async def test_a_transient_failure_is_that_scenarios_error(api, tmp_path):
    api.mint_responses = [(503, {"code": "service_unavailable", "message": "Busy."})]
    path = scenario_file(tmp_path, "weather", WEATHER)
    suite = await run_one(api, path, agent_with(WEATHER_PLAN), weather_tools([]))
    [s] = suite.scenarios
    assert s.status == "error" and "HTTP 503" in (s.error or "")
    assert not suite.config_refusal
    assert "ERROR Weather in Valletta" in to_text(suite)


class LoudWake:
    """A wake-word engine that fires on the first loud frame."""

    name = "test_wake"

    def __init__(self) -> None:
        self.fired = 0

    def feed(self, frame: np.ndarray) -> bool:
        if is_audible(frame) and np.abs(frame).max() > 5000:
            self.fired += 1
            return True
        return False

    def reset(self) -> None:
        pass


async def test_wake_audio_starts_the_call_through_the_wake_word(api, tmp_path):
    wav(tmp_path / "wake.wav", 0.5)
    path = scenario_file(
        tmp_path, "wake", FAST + 'wake_audio = "wake.wav"\n[[turns]]\naudio = "u1.wav"\n', 1
    )
    engine = LoudWake()
    plan = [{"heard": "one", "reply": "Answer."}]
    suite = await run_one(api, path, agent_with(plan), ToolRegistry(), wake_word=engine)
    [s] = suite.scenarios
    assert s.status == "passed", to_text(suite)
    assert engine.fired == 1


async def test_wake_audio_that_never_wakes_is_an_error(api, tmp_path):
    write_wav(tmp_path / "wake.wav", (tone(0.5) // 20).astype(np.int16))  # too quiet to fire
    path = scenario_file(
        tmp_path, "wake", FAST + 'wake_audio = "wake.wav"\n[[turns]]\naudio = "u1.wav"\n', 1
    )
    suite = await run_one(api, path, agent_with([]), ToolRegistry(), wake_word=LoudWake())
    [s] = suite.scenarios
    assert s.status == "error" and s.error == "the wake word was not detected in wake_audio"
    assert api.count("mint") == 0


async def test_save_audio_keeps_what_the_agent_said(api, tmp_path):
    path = scenario_file(tmp_path, "weather", WEATHER)
    suite = await run_one(
        api, path, agent_with(WEATHER_PLAN), weather_tools([]), save_audio=tmp_path / "out"
    )
    [s] = suite.scenarios
    assert s.agent_audio == str(tmp_path / "out" / "weather-in-valletta.agent.wav")
    assert read_wav(Path(s.agent_audio)).size > SAMPLE_RATE * 0.5  # greeting and the answer


# --- the command -------------------------------------------------------------------------------


@pytest.fixture
def cli_env(api, monkeypatch, tmp_path):
    """The CLI pointed at the fake API, with the fake agent as its WebRTC peer."""
    from roark_device import signaling

    monkeypatch.setenv("ROARK_API_KEY", API_KEY)
    monkeypatch.setenv("ROARK_AGENT_ID", AGENT)
    monkeypatch.setenv("ROARK_BASE_URL", api.base_url)
    (tmp_path / "roark-device.toml").write_text('app_url = "https://platform.roark.ai"\n')
    (tmp_path / "eval_tools.py").write_text(
        "from roark_device import ToolRegistry\n"
        "device = ToolRegistry()\n\n"
        "@device.tool\n"
        "def get_weather(location: str) -> str:\n"
        '    """Weather."""\n'
        '    return f"In {location} it\'s overcast and 15°C."\n\n'
        "@device.tool\n"
        "def get_time() -> str:\n"
        '    """Time."""\n'
        '    return "noon"\n'
    )
    agent = {"cls": agent_with(WEATHER_PLAN)}
    monkeypatch.setattr(signaling, "pipecat_connection", lambda ice: agent["cls"](ice))
    return agent


def _eval(args: list[str]) -> int:
    # main() runs its own event loop; the fake API lives on this test's loop, so the
    # command runs in a thread.
    return asyncio.to_thread(main, ["eval", *args])  # type: ignore[return-value]


async def test_the_command_passes_with_reports_and_exit_0(cli_env, tmp_path, capsys):
    scenario_file(tmp_path, "weather", WEATHER)
    code = await _eval(
        ["weather.toml", "--tools", "eval_tools.py", "--json", "r.json", "--junit", "r.xml"]
    )
    out = capsys.readouterr()
    assert code == 0, out
    assert "PASS  Weather in Valletta" in out.out
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["ok"] and report["scenarios"][0]["conversation_id"] == SESSION
    assert report["half_duplex"] is False  # full duplex unless asked
    assert ET.parse(tmp_path / "r.xml").getroot().get("tests") == "1"
    assert f"● Call started: conversation {SESSION}" in out.err


async def test_the_command_exits_1_when_a_scenario_fails(cli_env, tmp_path, capsys):
    scenario_file(tmp_path, "weather", WEATHER.replace('["overcast"]', '["sunny"]'))
    assert await _eval([".", "--tools", "eval_tools.py", "--json", "-"]) == 1
    out = capsys.readouterr()
    assert json.loads(out.out)["failed"] == 1
    assert "FAIL  Weather in Valletta" in out.err


async def test_the_command_exits_78_on_a_config_refusal(api, cli_env, tmp_path, capsys):
    api.mint_responses = [(401, {"code": "unauthorized", "message": "Bad key."})]
    scenario_file(tmp_path, "weather", WEATHER)
    assert await _eval(["weather.toml", "--tools", "eval_tools.py"]) == EXIT_CONFIG
    assert "Check ROARK_API_KEY" in capsys.readouterr().out


def test_check_needs_no_credentials_and_no_network(tmp_path, capsys):
    scenario_file(tmp_path, "weather", WEATHER)
    (tmp_path / "eval_tools.py").write_text(
        "from roark_device import ToolRegistry\ndevice = ToolRegistry()\n\n"
        "@device.tool\ndef get_weather(location: str) -> str:\n"
        '    """Weather."""\n    return "x"\n'
    )
    assert main(["eval", "weather.toml", "--check", "--tools", "eval_tools.py"]) == 0
    out = capsys.readouterr().out
    assert "turn 1: 0.4s audio" in out and "1 scenario(s) ready" in out


def test_an_expected_tool_that_is_not_loaded_is_a_config_error(tmp_path, capsys):
    scenario_file(tmp_path, "lights", WEATHER.replace('name = "get_weather"', 'name = "turn_on"'))
    assert main(["eval", "lights.toml", "--check"]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert "expects device tool 'turn_on', which is not loaded" in err
    assert "loaded: get_time, get_weather" in err


def test_a_built_in_tool_counts_as_loaded(tmp_path, capsys):
    scenario_file(tmp_path, "weather", WEATHER)
    assert main(["eval", "weather.toml", "--check"]) == 0


def test_without_credentials_the_command_is_a_config_error(tmp_path, capsys):
    scenario_file(tmp_path, "plain", FAST + '[[turns]]\naudio = "u1.wav"\n', 1)
    assert main(["eval", "plain.toml"]) == EXIT_CONFIG
    assert "ROARK_API_KEY" in capsys.readouterr().err


def test_a_text_turn_without_tts_is_a_config_error(tmp_path, capsys):
    (tmp_path / "t.toml").write_text('[[turns]]\nsay = "Hello"\n')
    assert main(["eval", "t.toml", "--check", "--tts", "off"]) == EXIT_CONFIG
    assert "TTS is off" in capsys.readouterr().err


# --- scenario files ----------------------------------------------------------------------------


def test_a_full_scenario_reads(tmp_path):
    s = load_scenario(scenario_file(tmp_path, "weather", WEATHER))
    assert s.name == "Weather in Valletta"
    assert [t.audio for t in s.turns] == [tmp_path / "u1.wav", tmp_path / "u2.wav"]
    assert s.turns[0].agent_says == ("Valletta",)
    assert s.expect.tools[0].args == {"location": "valletta"} and s.expect.tools[0].times == 1
    assert s.agent_quiet_secs == 0.3 and s.hang_up


def test_a_minimal_scenario_takes_its_name_from_the_file(tmp_path):
    (tmp_path / "hello.toml").write_text('[[turns]]\nsay = "Hello"\n')
    s = load_scenario(tmp_path / "hello.toml")
    assert s.name == "hello" and s.turns[0].say == "Hello" and s.turns[0].audio is None
    assert s.expect.end_reasons == ("agent_ended", "session_ended", "stop_phrase", "hung_up")


@pytest.mark.parametrize(
    ("body", "needle"),
    [
        ('[[turns]]\nsay = "x"\n[expect]\nagent_say = ["x"]\n', "unknown key(s) agent_say"),
        ('nmae = "x"\n[[turns]]\nsay = "x"\n', "unknown key(s) nmae"),
        ('name = "x"\n', "needs at least one [[turns]]"),
        ("[[turns]]\n", "turns[1] needs audio"),
        ('[[turns]]\naudio = "missing.wav"\n', "missing.wav not found"),
        ('[[turns]]\nsay = "x"\n[expect]\nagent_matches = ["("]\n', "not a valid regex"),
        ('[[turns]]\nsay = "x"\n[expect]\nend_reason = "hung up"\n', "unknown hung up"),
        ('[[turns]]\nsay = "x"\n[[expect.tools]]\nargs = {}\n', "needs a name"),
        ('[[turns]]\nsay = "x"\n[[expect.tools]]\nname = "a"\ntimes = -1\n', "whole number"),
        ('reply_timeout_secs = 0\n[[turns]]\nsay = "x"\n', "positive number"),
        ("[[turns]\n", "Cannot read scenario"),
    ],
)
def test_bad_scenarios_are_refused_with_the_file_and_the_key(tmp_path, body, needle):
    (tmp_path / "bad.toml").write_text(body)
    with pytest.raises(ConfigError) as e:
        load_scenario(tmp_path / "bad.toml")
    assert needle in str(e.value) and "bad.toml" in str(e.value)


def test_a_directory_holds_scenarios_but_not_the_device_config(tmp_path):
    for name in ("b", "a"):
        (tmp_path / f"{name}.toml").write_text(f'name = "{name.upper()}"\n[[turns]]\nsay = "x"\n')
    (tmp_path / "roark-device.toml").write_text("")
    assert find_scenarios([tmp_path]) == [tmp_path / "a.toml", tmp_path / "b.toml"]
    assert [s.name for s in load_scenarios([tmp_path], only="b")] == ["B"]
    with pytest.raises(ConfigError, match="No scenario matches"):
        load_scenarios([tmp_path], only="zzz")
    (tmp_path / "c.toml").write_text('name = "A"\n[[turns]]\nsay = "x"\n')
    with pytest.raises(ConfigError, match="share a name: A"):
        load_scenarios([tmp_path])
    with pytest.raises(ConfigError, match="No scenario file or directory"):
        find_scenarios([tmp_path / "nope"])


def test_the_example_scenarios_read():
    examples = Path(__file__).parent.parent / "examples" / "evals"
    assert {s.name for s in load_scenarios([examples])} == {
        "Time from the device",
        "Weather in Valletta",
    }


# --- checks ------------------------------------------------------------------------------------


def test_arguments_match_on_the_keys_the_scenario_names():
    assert matches({"location": "valletta "}, {"location": "Valletta", "units": "c"})
    assert not matches({"location": "Paris"}, {"location": "Valletta"})
    assert not matches({"location": "x"}, {})
    assert matches({"n": 2}, {"n": 2.0}) and not matches({"n": True}, {"n": 1})
    assert matches({"ids": ["a", "B"]}, {"ids": ["A", "b"]})
    assert not matches({"ids": ["a"]}, {"ids": ["a", "b"]})
    assert matches({"o": {"k": 1}}, {"o": {"k": 1, "j": 2}})


def test_says_compares_words_not_punctuation_or_case():
    assert says("It's 6:09 PM, Friday.", "6:09 pm")
    assert says("It\u2019s overcast", "it's overcast")
    assert not says("Vallettan", "Valletta")  # whole words
    assert not says("anything", "")


def _result(**kwargs: Any) -> ScenarioResult:
    base: dict[str, Any] = {
        "name": "s",
        "file": "s.toml",
        "connected": True,
        "end_reason": "hung_up",
        "duration_secs": 12.0,
        "turns": [TurnRecord(1, "hi", "audio", "u1.wav", played=True, answered=True)],
    }
    base.update(kwargs)
    return ScenarioResult(**base)


def _trip(name: str, args: Any, error: str | None = None) -> ToolRoundTrip:
    return ToolRoundTrip("1", name, args, None if error else "ok", error, 5, 1.0, 1)


def test_tool_checks_explain_what_happened(tmp_path):
    (tmp_path / "s.toml").write_text(
        '[[turns]]\nsay = "x"\n'
        "[expect]\nforbid_tools = ['unlock']\nonly_listed_tools = true\nmax_duration_secs = 10\n"
        "[[expect.tools]]\nname = 'turn_on'\nargs = { entity_id = 'light.kitchen' }\n"
        "[[expect.tools]]\nname = 'get_time'\nok = false\n"
        "[[expect.tools]]\nname = 'alarm'\ntimes = 0\n"
    )
    scenario = load_scenario(tmp_path / "s.toml")
    result = _result(
        tool_calls=[
            _trip("turn_on", {"entity_id": "light.hall"}),
            _trip("get_time", {}),
            _trip("unlock", {}),
        ]
    )
    failed = {c.name: c.detail for c in evaluate(scenario, result) if not c.passed}
    assert failed == {
        "under 10s": "12.0s",
        "tool turn_on with {'entity_id': 'light.kitchen'}": (
            'called, but with other arguments: {"entity_id": "light.hall"}'
        ),
        "tool get_time": "answered without an error; the scenario expects one",
        "never calls unlock": "called 1 times",
        "only the listed tools": "also called unlock",
    }


def test_per_turn_expectations_look_at_that_turns_reply(tmp_path):
    (tmp_path / "s.toml").write_text(
        '[[turns]]\nsay = "a"\nagent_says = "first"\n[[turns]]\nsay = "b"\nagent_says = "first"\n'
    )
    scenario = load_scenario(tmp_path / "s.toml")
    result = _result(
        turns=[
            TurnRecord(1, "a", "tts", "a.wav", played=True, answered=True),
            TurnRecord(2, "b", "tts", "b.wav", played=True, answered=None),
        ],
        transcript=[
            TranscriptLine("assistant", "The first answer.", 1.0, 1),
            TranscriptLine("assistant", "Another.", 2.0, 2),
        ],
    )
    judge(scenario, result)
    assert result.status == "failed"
    assert [(c.name, c.detail) for c in result.checks if not c.passed] == [
        ('turn 2: agent says "first"', 'the reply was "Another."')
    ]


# --- audio and TTS -----------------------------------------------------------------------------


def test_read_wav_takes_any_rate_and_the_first_channel(tmp_path):
    stereo = np.repeat(tone(1.0, 48_000), 2)
    with wave.open(str(tmp_path / "s.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48_000)
        w.writeframes(stereo.tobytes())
    pcm = read_wav(tmp_path / "s.wav")
    assert pcm.dtype == np.int16 and pcm.size == SAMPLE_RATE
    assert is_audible(pcm[-320:])  # the flush kept the tail

    with wave.open(str(tmp_path / "8bit.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b"\x80" * 800)
    with pytest.raises(ConfigError, match="needs 16-bit PCM"):
        read_wav(tmp_path / "8bit.wav")


FAKE_TTS = """
import sys, wave, pathlib
import numpy as np
out, text = sys.argv[1], sys.stdin.read()
pathlib.Path(out + ".count").parent.mkdir(parents=True, exist_ok=True)
log = pathlib.Path(sys.argv[2])
log.write_text(log.read_text() + text + "\\n" if log.exists() else text + "\\n")
t = np.arange(22050) / 22050
with wave.open(out, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
    w.writeframes((np.sin(2 * np.pi * 300 * t) * 9000).astype(np.int16).tobytes())
"""


def test_a_tts_command_renders_once_and_is_cached(tmp_path):
    script = tmp_path / "tts.py"
    script.write_text(FAKE_TTS)
    log = tmp_path / "log.txt"
    speaker = Speaker(
        command=f"{sys.executable} {script} {{out}} {log}", directory=tmp_path / "cache"
    )
    first = speaker.render("Hello there")
    second = speaker.render("Hello there")
    assert first == second and log.read_text() == "Hello there\n"
    with wave.open(str(first)) as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1
    assert speaker.render("Something else") != first


def test_a_failing_tts_command_is_a_config_error(tmp_path):
    speaker = Speaker(command=f"{sys.executable} -c 'raise SystemExit(3)'", directory=tmp_path)
    with pytest.raises(ConfigError, match="exit 3"):
        speaker.render("Hello")


def test_no_local_tts_says_how_to_get_one(monkeypatch):
    from roark_device.evals import speech

    monkeypatch.setattr(speech.shutil, "which", lambda _: None)
    monkeypatch.setattr(speech.sys, "platform", "linux")
    with pytest.raises(ConfigError, match="espeak-ng"):
        Speaker().resolved()
    with pytest.raises(ConfigError, match="'espeak-ng' is not installed"):
        Speaker("espeak-ng").resolved()


def test_text_turns_are_rendered_when_prepared(tmp_path):
    script = tmp_path / "tts.py"
    script.write_text(FAKE_TTS)
    (tmp_path / "t.toml").write_text('[[turns]]\nsay = "Hi"\n[[turns]]\naudio = "u.wav"\n')
    wav(tmp_path / "u.wav")
    speaker = Speaker(
        command=f"{sys.executable} {script} {{out}} {tmp_path / 'log'}",
        directory=tmp_path / "cache",
    )
    prepared = prepare(load_scenario(tmp_path / "t.toml"), speaker)
    assert [src for src, _ in prepared.sources] == ["tts", "audio"]
    assert prepared.turns[0].size == SAMPLE_RATE


def test_a_silent_turn_is_refused(tmp_path):
    write_wav(tmp_path / "quiet.wav", np.zeros(SAMPLE_RATE, np.int16))
    (tmp_path / "t.toml").write_text('[[turns]]\naudio = "quiet.wav"\n')
    with pytest.raises(ConfigError, match="is silent"):
        prepare(load_scenario(tmp_path / "t.toml"), Speaker("off"))


async def test_a_built_in_tool_runs_and_is_recorded_without_a_tools_module(api, tmp_path):
    body = (
        FAST
        + """
name = "The time"

[[turns]]
audio = "u1.wav"

[[turns]]
audio = "u2.wav"

[[expect.tools]]
name = "get_time"
times = 1
"""
    )
    path = scenario_file(tmp_path, "time", body)
    plan = [
        {
            "heard": "What's the weather like in Valletta?",
            "tool": ("get_time", {}),
            "reply": "{result}",
        },
        {"heard": "Thanks, goodbye."},
    ]
    suite = await run_one(api, path, agent_with(plan), ToolRegistry())

    assert suite.ok, to_text(suite)
    [trip] = suite.scenarios[0].tool_calls
    assert trip.name == "get_time" and trip.error is None
    assert trip.result is not None and trip.result.startswith("It's ")


@pytest.mark.parametrize("calls_the_tool", [True, False], ids=["tool", "told-at-start"])
async def test_the_time_example_passes_with_or_without_a_get_time_call(
    api, tmp_path, calls_the_tool
):
    example = (Path(__file__).parent.parent / "examples" / "evals" / "time.toml").read_text()
    expect = example[example.index("[expect]") :]
    body = (
        FAST + '\nname = "Time"\n\n[[turns]]\naudio = "u1.wav"\n\n[[turns]]\naudio = "u2.wav"\n\n'
    )
    path = scenario_file(tmp_path, "time", body + expect)
    first: dict[str, Any] = {"heard": "What time is it right now?", "reply": "It's 6:09 PM."}
    if calls_the_tool:
        first = {**first, "tool": ("get_time", {}), "reply": "{result}"}
    suite = await run_one(
        api, path, agent_with([first, {"heard": "Thanks, goodbye."}]), ToolRegistry()
    )
    assert suite.ok, to_text(suite)
    assert len(suite.scenarios[0].tool_calls) == (1 if calls_the_tool else 0)


async def test_with_session_tools_a_scenario_sends_more_than_16_tools(api, tmp_path):
    import dataclasses

    path = scenario_file(tmp_path, "weather", WEATHER)
    calls: list[str] = []
    registry = ToolRegistry(max_tools=64)
    registry.extend(weather_tools(calls).tools)
    for i in range(20):
        registry.tool(name=f"extra_{i}", description="An extra tool.")(_no_args)
    config = dataclasses.replace(config_for(api), session_tools=True)
    suite = await asyncio.wait_for(
        run_suite(
            [prepare(load_scenario(path), Speaker("off"))],
            config,
            tools=registry.tools,
            connection_factory=lambda ice: agent_with(WEATHER_PLAN)(ice),
            echo=False,
        ),
        30,
    )
    assert suite.ok, to_text(suite)
    sent = api.first("mint").body["tools"]
    names = [t["name"] for t in sent]
    assert len(registry.tools) == 22 and names[:22] == [t.name for t in registry.tools]
    assert calls == ["Valletta"]


def _no_args() -> str:
    return "ok"


async def test_the_command_sends_session_tools_and_context_when_asked(
    cli_env, api, tmp_path, capsys
):
    scenario_file(tmp_path, "weather", WEATHER)
    (tmp_path / "roark-device.toml").write_text(
        'app_url = "https://platform.roark.ai"\ncontext = "The device is in the kitchen."\n'
    )
    code = await _eval(["weather.toml", "--tools", "eval_tools.py", "--session-tools"])
    assert code == 0, capsys.readouterr()
    body = api.first("mint").body
    assert [t["name"] for t in body["tools"]][:2] == ["get_weather", "get_time"]
    assert body["tools"][0]["parameters"]["properties"]["location"]["type"] == "string"
    assert body["context"] == "The device is in the kitchen."


async def test_without_the_flag_the_command_sends_no_tools(cli_env, api, tmp_path, capsys):
    scenario_file(tmp_path, "weather", WEATHER)
    code = await _eval(["weather.toml", "--tools", "eval_tools.py"])
    assert code == 0, capsys.readouterr()
    assert "tools" not in api.first("mint").body
    assert "context" not in api.first("mint").body


async def test_the_command_loads_more_than_16_tools_with_session_tools(
    cli_env, api, tmp_path, capsys
):
    scenario_file(tmp_path, "weather", WEATHER)
    extra = "".join(
        f"\n@device.tool(name='extra_{i}', description='An extra tool.')\n"
        f"def extra_{i}() -> str:\n    return 'ok'\n"
        for i in range(15)
    )
    module = tmp_path / "eval_tools.py"
    module.write_text(
        module.read_text().replace("device = ToolRegistry()", "device = ToolRegistry(max_tools=64)")
        + extra
    )
    code = await _eval(["weather.toml", "--tools", "eval_tools.py", "--session-tools"])
    assert code == 0, capsys.readouterr()
    assert len(api.first("mint").body["tools"]) >= 17
