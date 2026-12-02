"""Protected-instruction approval fails closed at once, without asking anyone, where nobody can answer.

``hermes chat -q`` (how kanban spawns every worker), cron and unattended platforms can have the CLI approval
callback registered on the agent thread. The gate used to ask it, block for the full approvals timeout, then
report "timed out" — which reads as a human ignoring a prompt nobody saw. The interactive approve/deny paths
are covered in test_file_write_safety.py; the real CLI modal in tests/hermes_cli/test_cli_approval_ui.py.

A managed Kanban worker registers a *gateway notify* callback instead (``agent/managed_worker.py``) and runs a
finite turn, so the same defect reaches the owner as an approval card with no client attached to answer it:
the worker idles for ``approvals.timeout`` while the persisted assistant tool-call row has no ``tool`` reply.
"""

import json
import threading
import time

import pytest

SESSION = "test-protected-instruction-notify"


@pytest.fixture(autouse=True)
def _gate_on(monkeypatch):
    from approval import gate as approval_mod
    import tools.file_tools_write_guards as guards
    from approval import context as approval_context
    from tools.terminal_tool import set_approval_callback
    monkeypatch.setattr(guards, "_protected_instruction_config", lambda: (True, []))
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 3)
    for name in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    set_approval_callback(None)
    yield
    set_approval_callback(None)
    approval_mod.unregister_gateway_notify(SESSION)


@pytest.mark.parametrize("env", [
    {"HERMES_SINGLE_QUERY_SESSION": "1"},
    {"HERMES_CRON_SESSION": "1"},
    {"HERMES_SESSION_PLATFORM": "webhook"},
], ids=["single_query", "cron", "webhook"])
def test_registered_callback_is_never_asked_without_a_user(tmp_path, monkeypatch, env):
    from tools.terminal_tool import set_approval_callback
    from tools.file_tools import write_file_tool

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    asked = []
    set_approval_callback(lambda command, description, **kw: asked.append(command) or "once")
    target = tmp_path / "SOUL.md"
    res = json.loads(write_file_tool(str(target), "content"))

    assert asked == []
    assert "no interactive user or gateway is present" in res["error"]
    assert "timed out" not in res["error"]
    assert not target.exists()


@pytest.mark.parametrize("mode", ["approve", "deny"])
def test_single_query_mode_never_auto_approves_this_gate(tmp_path, monkeypatch, mode):
    """``approvals.single_query_mode`` governs the dangerous-command gate only: a protected-instruction write
    always needs a live human."""
    from tools import approval_context
    from tools.file_tools import write_file_tool
    from tools.terminal_tool import set_approval_callback

    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: mode)
    asked = []
    set_approval_callback(lambda command, description, **kw: asked.append(command) or "once")
    target = tmp_path / "SOUL.md"
    res = json.loads(write_file_tool(str(target), "content"))

    assert asked == []
    assert "BLOCKED" in res["error"]
    assert not target.exists()


def test_finite_worker_with_gateway_notifier_fails_closed_at_once(tmp_path, monkeypatch):
    """The Kanban worker shape: finite turn + registered gateway notifier (`managed_worker` registers
    ``controls.approval``). Nobody is attached to the card's session to resolve the owner's approval card,
    so the gate must fail closed immediately instead of parking an unanswerable prompt."""
    from approval import gate as approval_mod
    from gateway.session_finite import finite_turn_scope
    from tools.file_tools import write_file_tool

    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")  # `agent/managed_worker.py::execute` sets it
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    sent = []
    approval_mod.register_gateway_notify(SESSION, lambda data: sent.append(data))

    target = tmp_path / "SOUL.md"
    started = time.perf_counter()
    with finite_turn_scope(True):  # `kanban.run` admits every card attempt as finite
        res = json.loads(write_file_tool(str(target), "content"))
    elapsed = time.perf_counter() - started

    assert sent == []  # never handed to the owner as a card nobody can answer
    assert "no interactive user or gateway is present" in res["error"]
    assert "timed out" not in res["error"]
    assert elapsed < 1.0  # fail closed, not an approvals.timeout wait
    assert not target.exists()


def test_answerable_gateway_notifier_still_asks(tmp_path, monkeypatch):
    """An attached, answerable gateway session keeps the button round-trip: the fix must not turn every
    gateway surface into an immediate refusal."""
    from approval import gate as approval_mod
    from tools.file_tools import write_file_tool

    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    asked = []

    def notify(data):
        asked.append(data)
        approval_mod.resolve_gateway_approval(SESSION, "once", request_id=data["request_id"])

    approval_mod.register_gateway_notify(SESSION, notify)
    target = tmp_path / "SOUL.md"
    res = json.loads(write_file_tool(str(target), "content"))

    assert asked, "an answerable gateway surface must still receive the approval card"
    assert target.exists() and not res.get("error")
