"""The staggered first chunk: cache-aware dispatch in run_chunk_batch (#4876)."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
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
def test_prompt_cache_active_requires_a_shared_prefix(monkeypatch, model, points, prompt_tokens, expected):
    monkeypatch.setattr(LiteLLMAIHandler, "_resolve_cache_control_injection_points", staticmethod(lambda: points))
    assert LiteLLMAIHandler().prompt_cache_active(model, prompt_tokens=prompt_tokens) is expected


@pytest.mark.parametrize(("model", "minimum"), (
    ("claude-haiku-5-5", 512), ("anthropic/claude-sonnet-5", 1024),
    ("claude-opus-4-7", 2048), ("claude-haiku-4-5-20251001", 4096),
))
def test_prompt_cache_active_uses_documented_minimum(monkeypatch, model, minimum):
    handler = LiteLLMAIHandler()
    points = [{"location": "message", "role": "system"}]
    monkeypatch.setattr(LiteLLMAIHandler, "_resolve_cache_control_injection_points", staticmethod(lambda: points))
    monkeypatch.setattr(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.get_model_info",
        lambda model: pytest.fail("Documented minimum should not query LiteLLM"),
    )
    assert handler.prompt_cache_active(model, prompt_tokens=minimum - 1) is False
    assert handler.prompt_cache_active(model, prompt_tokens=minimum) is True
    assert handler.prompt_cache_active(model, prompt_tokens=5000) is True


def test_prompt_cache_active_skips_the_length_check_without_metadata_or_tokens(monkeypatch):
    handler = LiteLLMAIHandler()
    points = [{"location": "message", "role": "system"}]
    monkeypatch.setattr(
        LiteLLMAIHandler, "_resolve_cache_control_injection_points", staticmethod(lambda: points)
    )

    model = "claude-configured-unknown"
    lookups = []

    def explode(model):
        lookups.append(model)
        raise KeyError(model)

    with monkeypatch.context() as missing_metadata:
        missing_metadata.setattr("pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.get_model_info", explode)
        assert handler.prompt_cache_active(model) is True
        assert handler.prompt_cache_active(model, prompt_tokens=500) is True
        assert handler.prompt_cache_active("claude-fable-5-2", prompt_tokens=500) is True
    assert lookups == [model, "claude-fable-5-2"]


def test_prompt_cache_active_defaults_to_false_on_a_plain_base_handler():
    # OpenAIHandler and LangChainOpenAIHandler only inherit the interface, so the
    # /review and /improve call sites must not AttributeError on them; the default
    # keeps their chunk dispatch on the plain parallel path.
    class PlainHandler(BaseAiHandler):
        def __init__(self):
            pass

        @property
        def deployment_id(self):
            return None

        async def chat_completion(self, model, system, user, temperature=0.2, img_path=None):
            raise AssertionError("not called")

    handler = PlainHandler()
    assert handler.prompt_cache_active("gpt-4o") is False
    assert handler.prompt_cache_active("claude-sonnet-5", prompt_tokens=5000) is False
