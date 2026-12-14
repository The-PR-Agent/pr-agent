"""Contract for the request-local model attribution retained after migration."""

import asyncio
import json

from pr_agent.algo.ai_handlers.request_attribution import request_user_field
from pr_agent.log import get_logger


def test_user_field_is_empty_without_request_context():
    assert request_user_field() == ""


def test_long_pr_url_keeps_valid_json_under_cap():
    url = "https://gitlab.example.com/group/" + "x" * 400 + "/-/merge_requests/9"
    with get_logger().contextualize(command="improve", pr_url=url):
        value = request_user_field()

    assert len(value) <= 256
    assert json.loads(value) == {"command": "improve", "pr_url": url[:200]}


async def test_concurrent_requests_keep_their_attribution():
    async def capture(command, path):
        with get_logger().contextualize(command=command, pr_url=path):
            await asyncio.sleep(0)
            return json.loads(request_user_field())

    rows = await asyncio.gather(capture("review", "/a/1"), capture("improve", "/b/2"))
    assert rows == [{"command": "review", "pr_url": "/a/1"}, {"command": "improve", "pr_url": "/b/2"}]
