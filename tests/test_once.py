"""`run --once`, the conversation link on the console, and refusals as one clear line."""

from __future__ import annotations

import asyncio

import pytest
from handshake import AGENT, SESSION
from test_client import ScriptedConnection, make_device

from roark_device import RoarkApiError, SessionJoinError
from roark_device.cli import EXIT_CONFIG, EXIT_FAILED, EXIT_OK, run_device
from roark_device.errors import describe
from roark_device.links import PUBLIC_APP_URL, app_url_for, conversation_url
from roark_device.wakeword.push_to_talk import PushToTalk

LINK = f"https://platform.roark.ai/calls/{SESSION}/transcript"


def test_the_app_is_known_only_for_the_public_api():
    assert app_url_for("https://api.roark.ai") == PUBLIC_APP_URL == "https://platform.roark.ai"
    assert app_url_for("https://api.roark.ai/") == PUBLIC_APP_URL
    assert app_url_for("https://api.example.com") is None
    assert app_url_for("https://api.example.com", "https://app.example.com/") == (
        "https://app.example.com"
    )
    assert conversation_url(PUBLIC_APP_URL, SESSION) == LINK
    assert conversation_url(None, SESSION) is None
    assert conversation_url(PUBLIC_APP_URL, None) is None


@pytest.mark.parametrize(
    ("status", "code", "message", "expected"),
    [
        (
            403,
            "forbidden",
            "Device sessions are not enabled for this project.",
            "Roark refused the call (HTTP 403 forbidden): Device sessions are not enabled for "
            "this project. Device sessions may not be enabled for this project yet; "
            "ask Roark to turn them on.",
        ),
        (401, "unauthorized", "Authorization required", "Check ROARK_API_KEY"),
        (402, "insufficient_credits", "Out of credit.", "add credit"),
        (402, "spend_cap_reached", "Spend cap reached.", "raise it"),
        (404, "resource_not_found", "No such agent.", "Check ROARK_AGENT_ID"),
        (403, "insufficient_permissions", "Missing permission", '"Start conversations"'),
    ],
)
def test_mint_refusals_read_as_one_line(status, code, message, expected):
    line = describe(RoarkApiError(message, status=status, code=code, step="mint"))
    assert "\n" not in line
    assert expected in line
    assert line.startswith("Roark refused the call")


def test_other_failures_read_as_one_line():
    assert describe(RoarkApiError("ConnectError: refused", step="mint")) == (
        "Could not reach Roark (mint): ConnectError: refused"
    )
    assert describe(SessionJoinError("no offer from the agent within 25s")) == (
        "Could not set up the call: no offer from the agent within 25s"
    )


async def _press_soon(ptt: PushToTalk) -> None:
    await asyncio.sleep(0.05)
    ptt.press()


async def test_once_runs_one_call_and_prints_its_link(api, capsys):
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt, app_url="https://platform.roark.ai")
    presser = asyncio.create_task(_press_soon(ptt))
    code = await asyncio.wait_for(run_device(device, once=True), 10)
    await presser
    assert code == EXIT_OK
    assert api.count("mint") == 1 and api.ended == 1
    err = capsys.readouterr().err
    assert f"● Call started: conversation {SESSION}" in err
    assert f"■ Call ended (agent ended, 0s): conversation {SESSION}" in err
    assert err.count(LINK) == 2  # on start and after the end


async def test_once_returns_the_result_with_its_conversation(api):
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt, app_url="https://platform.roark.ai")
    presser = asyncio.create_task(_press_soon(ptt))
    result = await asyncio.wait_for(device.run(once=True), 10)
    await presser
    assert result is not None and result.ok
    assert result.conversation_id == SESSION
    assert result.url == LINK


async def test_without_a_known_app_the_id_comes_with_a_note(api, capsys):
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt)  # base_url is the fake API: no app to link to
    assert device.app_url is None
    presser = asyncio.create_task(_press_soon(ptt))
    assert await asyncio.wait_for(run_device(device, once=True), 10) == EXIT_OK
    await presser
    err = capsys.readouterr().err
    assert f"conversation {SESSION}" in err
    assert "https://" not in err  # never a guessed URL
    assert "No app link for this base_url: set app_url" in err


@pytest.mark.parametrize(
    ("status", "code", "exit_code", "needle"),
    [
        (403, "forbidden", EXIT_CONFIG, "Device sessions may not be enabled"),
        (401, "unauthorized", EXIT_CONFIG, "Check ROARK_API_KEY"),
        (402, "insufficient_credits", EXIT_FAILED, "add credit"),
        (503, "service_unavailable", EXIT_FAILED, "HTTP 503 service_unavailable"),
    ],
)
async def test_once_refusals_exit_nonzero_with_one_line(
    api, capsys, status, code, exit_code, needle
):
    api.mint_responses = [(status, {"type": "x", "code": code, "message": "Refused."})]
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt, connect_attempts=2)
    presser = asyncio.create_task(_press_soon(ptt))
    assert await asyncio.wait_for(run_device(device, once=True), 10) == exit_code
    await presser
    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(lines) == 1, lines
    assert needle in lines[0]


async def test_once_fails_when_the_call_drops(api):
    class IceFails(ScriptedConnection):
        ending = "ice_failed"

    ptt = PushToTalk()
    device = make_device(api, IceFails, wake_word=ptt)
    presser = asyncio.create_task(_press_soon(ptt))
    assert await asyncio.wait_for(run_device(device, once=True), 10) == EXIT_FAILED
    await presser
    assert api.ended == 1


async def test_the_loop_reports_a_config_refusal_once_and_exits_78(api, capsys, caplog):
    api.mint_responses = [(403, {"code": "forbidden", "message": "Device sessions are off."})]
    ptt = PushToTalk()
    device = make_device(api, wake_word=ptt)
    presser = asyncio.create_task(_press_soon(ptt))
    assert await asyncio.wait_for(run_device(device), 10) == EXIT_CONFIG
    await presser
    err = capsys.readouterr().err
    assert err.count("Roark refused the call") == 1
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_once_is_a_run_flag():
    from roark_device import cli

    parsed = cli._parser().parse_args(["run", "--once", "--push-to-talk", "--agent", AGENT])
    assert parsed.once and parsed.push_to_talk
