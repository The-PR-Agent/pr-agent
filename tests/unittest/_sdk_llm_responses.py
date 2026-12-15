import json

import httpx


def _sdk_chat_response(request, *, model="gpt-4o", content="ok", finish_reason="stop", completion_tokens=1, **usage):
    return httpx.Response(200, request=request, json={
        "id": "test", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 1, "completion_tokens": completion_tokens,
                  "total_tokens": 1 + completion_tokens, **usage},
    })


def _sdk_responses_response(request, *, content="ok", reason=None, output_tokens=1):
    status = "incomplete" if reason else "completed"
    return httpx.Response(200, request=request, json={
        "id": "resp_test", "object": "response", "created_at": 0, "model": "gpt-4o", "error": None,
        "status": status, "incomplete_details": {"reason": reason} if reason else None,
        "output": [{"id": "msg_test", "type": "message", "role": "assistant", "status": status,
                    "content": [{"type": "output_text", "text": content, "annotations": []}]}],
        "usage": {"input_tokens": 1, "output_tokens": output_tokens, "total_tokens": 1 + output_tokens},
    })


def _sdk_chat_event(delta=None, finish=None, counts=None, *, model="gpt-4o", cost=None, chunk_id="fixture"):
    data = {"id": chunk_id, "object": "chat.completion.chunk", "created": 0, "model": model, "choices": []}
    if delta is not None:
        data["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    if counts is not None:
        data["usage"] = dict(zip(("prompt_tokens", "completion_tokens", "total_tokens"), counts, strict=True))
    if cost is not None:
        data["usage"].update(cost=cost, prompt_tokens_details={"cached_tokens": 1},
                             completion_tokens_details={"reasoning_tokens": 1})
    return f"data: {json.dumps(data)}\n\n".encode()
