"""The staggered first chunk: cache-aware dispatch in run_chunk_batch (#4876)."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler
from pr_agent.algo.chunk_runner import run_chunk_batch


def _recorder(order: list, fail_first: bool = False):
    async def call(index):
        order.append(("start", index))
        await asyncio.sleep(0.01)
        if fail_first and index == 0:
            raise ValueError("first chunk failed")
        order.append(("end", index))
        return index

    return call


async def test_stagger_first_chunk_settles_before_siblings_start():
    order = []
    results = await run_chunk_batch([0, 1, 2], _recorder(order), stagger_first=True)
    assert results == [0, 1, 2]
    assert order.index(("end", 0)) < order.index(("start", 1))
    assert order.index(("end", 0)) < order.index(("start", 2))
    # The siblings still run concurrently with each other.
    assert order.index(("start", 2)) < order.index(("end", 1))


async def test_without_stagger_all_chunks_start_before_any_ends():
    order = []
    results = await run_chunk_batch([0, 1, 2], _recorder(order))
    assert results == [0, 1, 2]
    assert order == [("start", 0), ("start", 1), ("start", 2), ("end", 0), ("end", 1), ("end", 2)]


async def test_stagger_survives_a_failed_first_chunk():
    order = []
    results = await run_chunk_batch([0, 1, 2], _recorder(order, fail_first=True), stagger_first=True)
    assert isinstance(results[0], ValueError)
    assert results[1:] == [1, 2]
    assert ("start", 2) in order


async def test_stagger_with_a_single_chunk_behaves_like_plain_gather():
    order = []
    results = await run_chunk_batch([0], _recorder(order), stagger_first=True)
    assert results == [0]
    assert order == [("start", 0), ("end", 0)]


async def test_stagger_cancellation_in_first_chunk_stops_remaining_chunks():
    started = []
    reporter = AsyncMock()

    async def call(index):
        started.append(index)
        if index == 0:
            raise asyncio.CancelledError
        return index

    with pytest.raises(asyncio.CancelledError):
        await run_chunk_batch([0, 1, 2], call, stagger_first=True, reporter=reporter)

    assert started == [0]
    assert reporter.record_settled.await_count == 1


async def test_stagger_outer_cancellation_stops_even_if_reporter_fails():
    started = []
    first_started = asyncio.Event()
    reporter = AsyncMock()
    reporter.record_settled.side_effect = RuntimeError("reporter failed")

    async def call(index):
        started.append(index)
        if index == 0:
            first_started.set()
            await asyncio.Future()
        return index

    task = asyncio.create_task(run_chunk_batch([0, 1, 2], call, stagger_first=True, reporter=reporter))
    await first_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert started == [0]
    assert reporter.record_settled.await_count == 1


@pytest.mark.parametrize(("model", "points", "prompt_tokens", "expected"), (
    ("claude-sonnet-5", [{"location": "message", "role": "system"}], None, True),
    ("gpt-4o", [{"location": "message", "role": "system"}], None, False),
    ("claude-sonnet-5", None, None, False),
    ("claude-sonnet-5", [{"location": "message", "role": "user"}, {"location": "message", "index": -1}], 5000, False),
    ("claude-sonnet-5", [{"location": "message", "role": "user"}, {"location": "message", "role": "system"}],
     5000, True),
))
def test_prompt_cache_active_requires_a_shared_prefix(model, points, prompt_tokens, expected):
    handler = AgentAIHandler(model="gpt-4o", base_url="https://api.openai.com/v1", api_key="fixture-key", timeout=10)
    handler._cache_points = points
    assert handler.prompt_cache_active(model, prompt_tokens=prompt_tokens) is expected


@pytest.mark.parametrize(("model", "minimum"), (
    ("claude-sonnet-5", 1024), ("anthropic/claude-opus-4-6", 4096), ("claude-opus-4-8", 1024),
))
def test_prompt_cache_active_uses_documented_minimum(model, minimum):
    handler = AgentAIHandler(model="gpt-4o", base_url="https://api.openai.com/v1", api_key="fixture-key", timeout=10)
    handler._cache_points = [{"location": "message", "role": "system"}]
    assert handler.prompt_cache_active(model, prompt_tokens=minimum - 1) is False
    assert handler.prompt_cache_active(model, prompt_tokens=minimum) is True
    assert handler.prompt_cache_active(model, prompt_tokens=5000) is True


def test_prompt_cache_active_skips_the_length_check_without_metadata_or_tokens(monkeypatch):
    handler = AgentAIHandler(model="gpt-4o", base_url="https://api.openai.com/v1", api_key="fixture-key", timeout=10)
    handler._cache_points = [{"location": "message", "role": "system"}]
    model = "claude-sonnet-5"
    lookups = []

    def unavailable_metadata(candidate):
        lookups.append(candidate)

    monkeypatch.setattr("pr_agent.algo.ai_handlers.agent_ai_handler.prompt_cache_min_tokens", unavailable_metadata)
    assert handler.prompt_cache_active(model) is True
    assert handler.prompt_cache_active(model, prompt_tokens=500) is True
    assert lookups == [model]
