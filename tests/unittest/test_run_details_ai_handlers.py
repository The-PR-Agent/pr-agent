import httpx
import pytest

from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler
from pr_agent.algo.run_details import init_run_details
from tests.unittest._sdk_llm_responses import _sdk_chat_response


@pytest.mark.parametrize(("usage", "finish_reason"), [(True, "stop"), (False, "stop"), (False, "length")])
async def test_native_handler_records_successful_call_with_or_without_provider_usage(usage, finish_reason):
    def send(request):
        response = _sdk_chat_response(request, model="gpt-4o", content="hello", finish_reason=finish_reason,
                                      completion_tokens=2, prompt_tokens=10, total_tokens=12)
        if usage:
            return response
        payload = response.json()
        payload.pop("usage")
        return httpx.Response(200, json=payload)

    handler = AgentAIHandler(
        model="gpt-4o", base_url="https://api.openai.com/v1", api_key="fixture-key", timeout=5,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)),
    )
    details = init_run_details()
    assert await handler.chat_completion(model="gpt-4o", system="sys", user="usr") == ("hello", finish_reason)
    assert details.num_ai_calls == 1
    assert details.has_token_usage is usage
    if usage:
        assert (details.prompt_tokens, details.completion_tokens, details.total_tokens) == (10, 2, 12)
