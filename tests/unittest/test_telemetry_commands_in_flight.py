"""In-flight command gauge on the built-in OpenTelemetry pipeline.

``pr_agent.commands.in_flight`` is an up-down counter with the same labels as
``pr_agent.commands`` (command and git provider). It reads 1 while a command
runs and returns to 0 when the command finishes, so a scale-to-zero or suspend
controller can tell when pr-agent is busy without guessing from idle time. The
decrement lives in the ``finally`` of ``_run_command``, so an exception cannot
leave the gauge above zero, and validation failures before the run (unknown
command, bad arguments, skipped policy) never increment it.
"""

import pytest

import pr_agent.agent.pr_agent as pr_agent_module
from pr_agent.config_loader import get_settings
from tests.unittest._telemetry_helpers import build_in_memory_meter, build_in_memory_tracer


def _data_points(reader, metric_name):
    data = reader.get_metrics_data()
    if data is None:
        return []
    points = []
    for resource_metric in data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name == metric_name:
                    points.extend(metric.data.data_points)
    return points


def _in_flight_values(reader):
    """Map the gauge labels to the exported value."""
    return {
        (dict(point.attributes)["pr_agent.command"], dict(point.attributes)["vcs.provider.name"]): point.value
        for point in _data_points(reader, "pr_agent.commands.in_flight")
    }


class _FakeCommand:
    """A command that records the gauge value while it runs."""

    def __init__(self, pr_url, ai_handler, args):
        pass

    async def run(self):
        return None


class _FailingCommand:
    def __init__(self, pr_url, ai_handler, args):
        pass

    async def run(self):
        raise RuntimeError("boom")


@pytest.fixture
def telemetry(monkeypatch):
    """Route the module's instruments to an in-memory meter."""
    meter, reader = build_in_memory_meter()
    commands_counter = meter.create_counter("pr_agent.commands", unit="{command}")
    in_flight_counter = meter.create_up_down_counter("pr_agent.commands.in_flight", unit="{command}")

    tracer, _ = build_in_memory_tracer()
    monkeypatch.setattr(pr_agent_module, "get_tracer", lambda: tracer)
    monkeypatch.setattr(pr_agent_module, "get_commands_counter", lambda: commands_counter)
    monkeypatch.setattr(pr_agent_module, "get_commands_in_flight_counter", lambda: in_flight_counter)
    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(pr_agent_module.CliArgs, "validate_user_args", lambda args: (True, None))
    monkeypatch.setattr(pr_agent_module, "update_settings_from_args", lambda args: args)
    monkeypatch.setitem(pr_agent_module.command2class, "customcmd", _FakeCommand)
    monkeypatch.setitem(pr_agent_module.command2class, "failcmd", _FailingCommand)
    return reader


@pytest.mark.asyncio
async def test_gauge_is_one_while_command_runs_and_zero_after(telemetry, monkeypatch):
    reader = telemetry
    seen = []

    async def run_and_capture(self):
        seen.append(_in_flight_values(reader))

    monkeypatch.setattr(_FakeCommand, "run", run_and_capture)

    handled = await pr_agent_module.PRAgent(ai_handler="fake")._handle_request(
        "https://example/pr/1", ["customcmd"]
    )

    assert handled is True
    provider = get_settings().config.git_provider
    assert seen == [{("customcmd", provider): 1}]
    assert _in_flight_values(reader) == {("customcmd", provider): 0}


@pytest.mark.asyncio
async def test_gauge_returns_to_zero_when_command_raises(telemetry):
    reader = telemetry

    handled = await pr_agent_module.PRAgent(ai_handler="fake")._handle_request("https://example/pr/1", ["failcmd"])

    assert handled is False
    provider = get_settings().config.git_provider
    assert _in_flight_values(reader) == {("failcmd", provider): 0}


@pytest.mark.asyncio
async def test_gauge_does_not_leak_across_a_failed_then_successful_command(telemetry, monkeypatch):
    reader = telemetry
    seen = []

    async def run_and_capture(self):
        seen.append(_in_flight_values(reader))

    monkeypatch.setattr(_FakeCommand, "run", run_and_capture)
    agent = pr_agent_module.PRAgent(ai_handler="fake")

    await agent._handle_request("https://example/pr/1", ["failcmd"])
    await agent._handle_request("https://example/pr/1", ["customcmd"])

    provider = get_settings().config.git_provider
    # The failed command's series stays at 0; the successful command reads 1 mid-run.
    assert seen == [{("failcmd", provider): 0, ("customcmd", provider): 1}]
    assert _in_flight_values(reader) == {("failcmd", provider): 0, ("customcmd", provider): 0}


@pytest.mark.asyncio
async def test_unknown_command_does_not_increment_gauge(telemetry):
    reader = telemetry

    handled = await pr_agent_module.PRAgent(ai_handler="fake")._handle_request(
        "https://example/pr/1", ["nosuchcmd"]
    )

    assert handled is False
    assert _data_points(reader, "pr_agent.commands.in_flight") == []
    assert _data_points(reader, "pr_agent.commands") == []


@pytest.mark.asyncio
async def test_invalid_arguments_do_not_increment_gauge(telemetry, monkeypatch):
    reader = telemetry
    monkeypatch.setattr(pr_agent_module.CliArgs, "validate_user_args", lambda args: (False, "bad_arg"))

    handled = await pr_agent_module.PRAgent(ai_handler="fake")._handle_request(
        "https://example/pr/1", ["customcmd", "bad_arg"]
    )

    assert handled is False
    assert _data_points(reader, "pr_agent.commands.in_flight") == []


@pytest.mark.asyncio
async def test_skipped_policy_does_not_increment_gauge(telemetry, monkeypatch):
    reader = telemetry
    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: False)

    handled = await pr_agent_module.PRAgent(ai_handler="fake")._handle_request(
        "https://example/pr/1", ["customcmd"]
    )

    assert handled is not True
    assert _data_points(reader, "pr_agent.commands.in_flight") == []
