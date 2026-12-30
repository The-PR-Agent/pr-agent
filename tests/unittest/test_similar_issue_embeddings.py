"""Embed with the openai>=1.0 client that requirements.txt pins."""
import asyncio
import inspect
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from github.Issue import Issue

import pr_agent.commands.pr_similar_issue as psi


class SettingsStub:
    class openai:
        key = "unit-test-key"


@pytest.fixture(autouse=True)
def stub_settings(monkeypatch):
    monkeypatch.setattr(psi, "get_settings", SettingsStub)
    psi._EMBEDDING_CLIENTS.clear()
    yield
    psi._EMBEDDING_CLIENTS.clear()


def test_embedding_limit_uses_model_tokens_not_character_count():
    # Under 8,000 characters, but over the embedding API token budget.
    text = "🧪" * 4000
    assert len(text) < psi.EMBEDDING_INPUT_TOKEN_LIMIT
    assert len(psi._embedding_token_ids(text)) > psi.EMBEDDING_INPUT_TOKEN_LIMIT
    assert not psi._fits_embedding_input(text)
    assert psi._fits_embedding_input("hello world")
    assert psi._fits_embedding_input("literal <|endoftext|> marker")
    assert psi._embedding_token_ids("literal <|endoftext|> marker")


@pytest.mark.parametrize(
    ("token_count", "expected"),
    [(8000, True), (8001, True), (8191, True), (8192, False)],
)
def test_embedding_accepts_api_token_boundary(monkeypatch, token_count, expected):
    assert psi.EMBEDDING_INPUT_TOKEN_LIMIT == psi.MAX_TOKENS[psi.MODEL] - 1 == 8191

    class Encoding:
        def encode(self, text, disallowed_special=()):
            return [1] * token_count

    monkeypatch.setattr(psi.tiktoken, "encoding_for_model", lambda model: Encoding())
    assert psi._fits_embedding_input("🧪") is expected


def test_no_removed_v0_embedding_api_remains():
    """Assert the removed openai.Embedding.create call is gone; it raises APIRemovedInV1."""
    source = inspect.getsource(psi)

    assert "openai.Embedding.create" not in source


def test_no_module_level_api_key_assignment_remains():
    """Assert the v0 module-level openai.api_key assignment is gone."""
    source = inspect.getsource(psi)

    assert "openai.api_key" not in source


def test_embed_uses_the_v1_client(monkeypatch):
    """Call client.embeddings.create and unwrap response.data."""
    calls = {}

    class FakeEmbeddings:
        def create(self, input, model):
            calls["input"] = input
            calls["model"] = model
            return type("R", (), {"data": [type("D", (), {"embedding": [0.5]})()
                                           for _ in input]})()

    class FakeClient:
        def __init__(self, api_key=None):
            self.embeddings = FakeEmbeddings()

    monkeypatch.setattr(psi.openai, "OpenAI", FakeClient)

    assert psi._embed(["a", "b"]) == [[0.5], [0.5]]
    assert calls["input"] == ["a", "b"]
    assert calls["model"] == psi.MODEL


def test_a_total_embedding_failure_raises_instead_of_indexing_zero_vectors(monkeypatch):
    """Raise on a total embedding failure instead of indexing an all-zero vector set."""
    def always_fails(texts):
        raise RuntimeError("embedding backend down")

    monkeypatch.setattr(psi, "_embed", always_fails)

    with pytest.raises(RuntimeError, match="refusing to index all-zero vectors"):
        psi._embed_with_fallback(["a", "b"])


def test_a_partial_embedding_failure_zeroes_only_the_failing_item(monkeypatch):
    """Zero only the item that fails, keeping the vectors that were embedded."""
    def fails_for_b(texts):
        if texts != ["a"]:
            raise RuntimeError("embedding backend down")
        return [[0.5]]

    monkeypatch.setattr(psi, "_embed", fails_for_b)

    assert psi._embed_with_fallback(["a", "b"]) == [[0.5], [0] * 1536]


@pytest.mark.parametrize("error_type,status_code", [
    (psi.openai.AuthenticationError, 401),
    (psi.openai.PermissionDeniedError, 403),
])
@pytest.mark.parametrize("input_count,max_batch_size,error_call,expected_batch_sizes", [
    pytest.param(65, 32, 1, [65], id="bulk"),
    pytest.param(2049, 32, 1, [32], id="over_input_limit"),
    pytest.param(65, 32, 3, [65, 32, 32], id="batch_after_success"),
    pytest.param(3, 1, 3, [3, 1, 1], id="item_after_success"),
])
def test_authentication_and_permission_errors_abort_embedding_fallback(
    monkeypatch, error_type, status_code, input_count, max_batch_size, error_call, expected_batch_sizes,
):
    """Abort every fallback layer, including after earlier items succeeded."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1/")
    response = httpx.Response(
        status_code, request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"),
    )
    error = error_type("Embedding access denied", response=response, body=None)
    batches = []

    def embed(texts):
        batches.append(list(texts))
        if len(batches) >= error_call:
            raise error
        if len(texts) > max_batch_size:
            raise RuntimeError("oversized request")
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)

    with pytest.raises(error_type) as exc_info:
        psi._embed_with_fallback([str(i) for i in range(input_count)])

    assert exc_info.value is error
    assert [len(batch) for batch in batches] == expected_batch_sizes


def test_the_client_is_reused_across_calls(monkeypatch):
    """Reuse one client per key, so the one-by-one fallback does not rebuild it per item."""
    built = []

    class FakeClient:
        def __init__(self, api_key=None):
            built.append(api_key)
            self.embeddings = type("E", (), {
                "create": lambda _self, input, model: type(
                    "R", (), {"data": [type("D", (), {"embedding": [0.5]})() for _ in input]})()
            })()

    monkeypatch.setattr(psi.openai, "OpenAI", FakeClient)

    psi._embed(["a"])
    psi._embed(["b"])
    psi._embed(["c"])

    assert built == ["unit-test-key"]


@pytest.mark.parametrize("input_count", [65, 2048])
def test_successful_embedding_keeps_a_single_bulk_request(monkeypatch, input_count):
    batches = []

    def embed(texts):
        batches.append(list(texts))
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)
    assert psi._embed_with_fallback([str(i) for i in range(input_count)]) == [[i] for i in range(input_count)]
    assert [len(batch) for batch in batches] == [input_count]


@pytest.mark.parametrize(("base_url", "expected_batches"), [
    ("https://api.openai.com/v1/", [32] * 64 + [1]),
    ("https://embedding.example.com/v1/", [2049]),
])
def test_oversized_embedding_input_skips_bulk_only_on_openai(monkeypatch, base_url, expected_batches):
    monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    batches = []

    def embed(texts):
        batches.append(len(texts))
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)

    assert psi._embed_with_fallback([str(i) for i in range(2049)]) == [[i] for i in range(2049)]
    assert batches == expected_batches


@pytest.mark.parametrize("partial_success", [False, True])
def test_oversized_embedding_preserves_fallback_outcomes(monkeypatch, partial_success):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1/")
    monkeypatch.setattr(psi, "EMBEDDING_REQUEST_INPUT_LIMIT", 2)
    monkeypatch.setattr(psi, "EMBEDDING_BATCH_SIZE", 2)
    batch_error = RuntimeError("batch rejected")
    batches = []

    def embed(texts):
        batches.append(len(texts))
        if len(texts) > 1:
            raise batch_error
        if partial_success and texts == ["1"]:
            return [[1]]
        raise RuntimeError("item rejected")

    monkeypatch.setattr(psi, "_embed", embed)

    if partial_success:
        assert psi._embed_with_fallback(["0", "1", "2"]) == [[0] * 1536, [1], [0] * 1536]
    else:
        with pytest.raises(RuntimeError, match="refusing to index all-zero vectors") as exc:
            psi._embed_with_fallback(["0", "1", "2"])
        assert exc.value.__cause__ is batch_error
    assert batches == [2, 1, 1, 1]


def test_oversized_embedding_logs_singleton_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1/")
    monkeypatch.setattr(psi, "EMBEDDING_REQUEST_INPUT_LIMIT", 2)
    monkeypatch.setattr(psi, "EMBEDDING_BATCH_SIZE", 2)
    logger = Mock()
    monkeypatch.setattr(psi, "get_logger", lambda: logger)

    def embed(texts):
        if texts == ["2"]:
            raise RuntimeError("item rejected")
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)

    assert psi._embed_with_fallback(["0", "1", "2"]) == [[0], [1], [0] * 1536]
    logger.warning.assert_called_once_with("Failed to embed 1 of 3 inputs; substituted zero vectors")


def test_failed_bulk_embedding_retries_in_ordered_batches(monkeypatch):
    batches = []

    def embed(texts):
        batches.append(list(texts))
        if len(texts) > 32:
            raise RuntimeError("oversized request")
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)
    assert psi._embed_with_fallback([str(i) for i in range(65)]) == [[i] for i in range(65)]
    assert [len(batch) for batch in batches] == [65, 32, 32, 1]


def test_failed_embedding_batch_retries_only_its_items(monkeypatch):
    batches = []

    def embed(texts):
        batches.append(list(texts))
        if len(texts) > 32 or (len(texts) > 1 and texts[0] == "32"):
            raise RuntimeError("batch rejected")
        if texts == ["33"]:
            raise RuntimeError("item rejected")
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)
    result = psi._embed_with_fallback([str(i) for i in range(65)])

    assert result[:33] == [[i] for i in range(33)]
    assert result[33] == [0] * 1536
    assert result[34:] == [[i] for i in range(34, 65)]
    assert [len(batch) for batch in batches] == [65, 32, 32] + [1] * 33


def test_short_embedding_responses_retry_without_misaligning_vectors(monkeypatch):
    requests = []

    def embed(texts):
        requests.append(list(texts))
        if len(texts) == 65 or (len(texts) == 32 and texts[0] == "32"):
            return [[int(text)] for text in texts[:-1]]
        return [[int(text)] for text in texts]

    monkeypatch.setattr(psi, "_embed", embed)
    assert psi._embed_with_fallback([str(i) for i in range(65)]) == [[i] for i in range(65)]
    assert [len(batch) for batch in requests] == [65, 32, 32] + [1] * 33


@pytest.mark.asyncio
async def test_pinecone_query_branch_runs(monkeypatch):
    queried = []

    class FakeIndex:
        def query(self, *args, **kwargs):
            queried.append(kwargs)
            return SimpleNamespace(to_dict=lambda: {"matches": []})

    monkeypatch.setattr(psi, "_embed", lambda texts: [[0.5]])
    monkeypatch.setattr(
        psi,
        "get_settings",
        lambda: SimpleNamespace(
            config=SimpleNamespace(publish_output=False),
            pr_similar_issue=SimpleNamespace(vectordb="pinecone", skip_comments=True),
        ),
    )

    issue = SimpleNamespace(title="Issue", body="Body", number=1, get_comments=lambda: [])
    command = psi.PRSimilarIssue.__new__(psi.PRSimilarIssue)
    command.supported = True
    command.issue_url = "https://github.com/example/repo/issues/1"
    command.index_name = "issues"
    command.repo_name_for_index = "example-repo"
    command.pinecone_namespace = psi._pinecone_namespace("example/repo")
    command.pc = SimpleNamespace(Index=lambda name: FakeIndex())
    command.git_provider = SimpleNamespace(
        _parse_issue_url=lambda url: ("example/repo", 1),
        repo_obj=SimpleNamespace(get_issue=lambda number: issue),
    )

    assert await command.run() is None
    assert queried, "run() never entered the pinecone branch"
    assert queried[0]["vector"] == [0.5]
    assert queried[0]["namespace"] == psi._pinecone_namespace("example/repo")


@pytest.mark.parametrize("skip_comments", [False, True])
def test_process_issue_preserves_configured_comment_indexing(monkeypatch, skip_comments):
    monkeypatch.setattr(psi, "get_settings", lambda: SimpleNamespace(
        pr_similar_issue=SimpleNamespace(skip_comments=skip_comments),
    ))
    comments = [SimpleNamespace(body="Existing comment")]
    issue = SimpleNamespace(title="Issue", body="Body", number=1, get_comments=Mock(return_value=iter(comments)))
    command = psi.PRSimilarIssue.__new__(psi.PRSimilarIssue)

    issue_str, returned_comments, number = command._process_issue(issue)

    assert issue_str == "Issue Header: \"Issue\"\n\nIssue Body:\nBody"
    assert list(returned_comments) == ([] if skip_comments else comments)
    assert number == 1
    assert issue.get_comments.call_count == (0 if skip_comments else 1)


@pytest.fixture(params=["pinecone", "lancedb", "qdrant"])
def query_command(monkeypatch, request):
    """Exercise each query branch with ranked rows and an observable publication sink."""
    backend = request.param
    state = SimpleNamespace(attempts=[], responses=[], published=[], embedded=[], fetched=[],
                            comment_fetches=[], publish=True)

    def query(**kwargs):
        state.attempts.append(kwargs)
        rows = state.responses.pop(0)
        if isinstance(rows, BaseException):
            raise rows
        if rows is None:
            if backend == "pinecone":
                return SimpleNamespace(to_dict=lambda: {})
            if backend == "lancedb":
                return [{}]
            return SimpleNamespace(points=[SimpleNamespace(payload={}, score=0.9)])
        if backend == "pinecone":
            return SimpleNamespace(to_dict=lambda: {"matches": [{"id": rid, "score": score} for rid, score in rows]})
        if backend == "lancedb":
            return [{"id": rid, "_distance": 1 - score} for rid, score in rows]
        return SimpleNamespace(points=[SimpleNamespace(payload={"id": rid}, score=score) for rid, score in rows])

    class Builder:
        def distance_type(self, value):
            self.metric = value
            return self

        def limit(self, value):
            self.count = value
            return self

        def where(self, expression, prefilter=False):
            self.filter = (expression, prefilter)
            return self

        def select(self, columns):
            self.columns = columns
            return self

        def to_list(self):
            return query(vector=[0.5], metric=self.metric, limit=self.count, filter=self.filter, columns=self.columns)

    def embed(texts):
        state.embedded.append(texts)
        return [[0.5]]

    def get_issue(number):
        state.fetched.append(number)

        def get_comments():
            state.comment_fetches.append(number)
            return [SimpleNamespace(html_url=f"https://example.test/{number}#comment-0")]

        return SimpleNamespace(
            title=f"Issue {number}", body="Body", number=number,
            html_url=f"https://github.com/example/repo/issues/{number}",
            get_comments=get_comments,
            create_comment=state.published.append,
        )

    monkeypatch.setattr(psi, "_embed", embed)
    monkeypatch.setattr(psi, "get_settings", lambda: SimpleNamespace(
        config=SimpleNamespace(publish_output=state.publish),
        pr_similar_issue=SimpleNamespace(vectordb=backend, skip_comments=False),
    ))
    monkeypatch.setitem(sys.modules, "qdrant_client.models", SimpleNamespace(
        FieldCondition=SimpleNamespace, Filter=SimpleNamespace, MatchValue=SimpleNamespace,
    ))
    command = psi.PRSimilarIssue.__new__(psi.PRSimilarIssue)
    command.supported = True
    command.issue_url = "https://github.com/example/repo/issues/1"
    command.index_name = "issues"
    command.repo_name_for_index = "example-repo"
    command.pinecone_namespace = psi._pinecone_namespace("example/repo")
    command.qdrant_collection_name = "issues-v2"
    command.pc = SimpleNamespace(Index=lambda name: SimpleNamespace(query=query))
    command.qdrant = SimpleNamespace(query_points=query)
    command.table = SimpleNamespace(search=lambda vector: Builder())
    command.git_provider = SimpleNamespace(
        _parse_issue_url=lambda url: ("example/repo", 1), repo_obj=SimpleNamespace(get_issue=get_issue),
    )
    state.command = command
    yield state
    assert len(state.embedded) == 1
    for call in state.attempts:
        if backend == "pinecone":
            assert call == dict(vector=[0.5], top_k=call["top_k"], filter={"repo": "example-repo"},
                                namespace=command.pinecone_namespace, include_metadata=False)
        elif backend == "lancedb":
            assert call == dict(vector=[0.5], metric="cosine", limit=call["limit"],
                                filter=("metadata.repo='example-repo'", True), columns=["id", "_distance"])
        else:
            assert call["collection_name"] == "issues-v2"
            assert call["query"] == [0.5]
            assert call["with_payload"] == ["id"]
            condition, = call["query_filter"].must
            assert (condition.key, condition.match.value) == ("metadata.repo", "example-repo")


@pytest.mark.asyncio
async def test_long_query_uses_bounded_embedding_tokens(query_command):
    state = query_command
    long_text = "🧪" * 4000
    state.command._process_issue = lambda issue, include_comments=False: (long_text, [], issue.number)
    state.responses = [[]]

    await state.command.run()

    assert isinstance(state.embedded[0][0], list)
    assert len(state.embedded[0][0]) == psi.EMBEDDING_INPUT_TOKEN_LIMIT
    assert state.embedded[0][0] == psi._embedding_token_ids(long_text)[:psi.EMBEDDING_INPUT_TOKEN_LIMIT]


def _limits(state):
    return [call.get("top_k", call.get("limit")) for call in state.attempts]


@pytest.mark.asyncio
async def test_healthy_query_keeps_five_results_and_one_request(query_command):
    state = query_command
    state.responses = [[(f"issue_{n}.issue", 0.9) for n in range(2, 7)]]
    await state.command.run()
    assert _limits(state) == [5]
    assert state.fetched == [1, 2, 3, 4, 5, 6]
    assert state.comment_fetches == []
    assert state.embedded == [['Issue Header: "Issue 1"\n\nIssue Body:\nBody']]
    assert len(state.published) == 1
    assert "5. **[Issue 6]" in state.published[0]


@pytest.mark.asyncio
async def test_full_filtered_query_retries_and_uses_only_terminal_order(query_command):
    state = query_command
    state.responses = [
        [("issue_1.issue", 1), ("issue_1.comment_bad", 0.99), ("example_issue_repo", 0.98),
         ("issue_20.issue", 0.97), ("issue_20.comment_0", 0.96)],
        [("issue_1.issue", 1), ("issue_2.comment_bad", 0.99), ("issue_3.comment_0", 0.95),
         ("issue_3.issue", 0.94), ("issue_4.issue", 0.90), ("bad.issue", 0.89),
         ("issue_5.issue", 0.80), ("issue_6.issue", 0.70), ("issue_7.issue", 0.60), ("issue_8.issue", 0.5)],
    ]
    await state.command.run()
    assert _limits(state) == [5, 10]
    assert state.fetched == [1, 3, 4, 5, 6, 7]
    assert len(state.published) == 1
    body = state.published[0]
    assert "1. **[Issue 3](https://example.test/3#comment-0)** (score=0.95)" in body
    assert "2. **[Issue 4](https://github.com/example/repo/issues/4)** (score=0.90)" in body
    assert "5. **[Issue 7]" in body
    assert "Issue 20" not in body


@pytest.mark.asyncio
async def test_short_response_does_not_retry(query_command):
    state = query_command
    state.responses = [[("issue_1.issue", 1), ("issue_2.issue", 0.8)]]
    await state.command.run()
    assert _limits(state) == [5]
    assert state.fetched == [1, 2]
    assert len(state.published) == 1


@pytest.mark.asyncio
async def test_second_full_response_cannot_start_a_third_query(query_command):
    state = query_command
    state.responses = [[("issue_1.issue", 1)] * 5, [("issue_1.issue", 1)] * 10]
    state.publish = False
    await state.command.run()
    assert _limits(state) == [5, 10]
    assert state.published == []
    assert state.fetched == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("query failed"), asyncio.CancelledError(), None])
async def test_retry_failure_does_not_publish_partial_first_response(query_command, failure):
    state = query_command
    state.responses = [[("issue_2.issue", 0.9)] * 5, failure]
    with pytest.raises(type(failure) if failure is not None else KeyError):
        await state.command.run()
    assert _limits(state) == [5, 10]
    assert state.published == []
    assert state.fetched == [1]


@pytest.mark.asyncio
async def test_unresolved_comment_url_prevents_publication(query_command):
    state = query_command
    state.responses = [[("issue_2.comment_9", 0.9)]]
    with pytest.raises(IndexError):
        await state.command.run()
    assert state.published == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("comment_index", "expected_pages"), [(0, [1]), (101, [1, 2]), (249, [1, 2, 3])])
async def test_result_comment_fetch_stops_at_selected_page(query_command, monkeypatch, comment_index, expected_pages):
    from urllib.parse import parse_qs, urlsplit

    state = query_command
    state.responses = [[(f"issue_2.comment_{comment_index}", 0.9)]]
    comments_url = "https://api.github.com/repos/example/repo/issues/2/comments"
    issue_url = "https://github.com/example/repo/issues/2"
    pages = []

    def request(method, url, parameters=None, headers=None):
        assert method == "GET"
        assert url.split("?")[0] == comments_url
        page = int(parse_qs(urlsplit(url).query).get("page", [1])[0])
        pages.append(page)
        data = [
            {"id": index, "html_url": f"{issue_url}#issuecomment-{index}"}
            for index in range((page - 1) * 100, min(page * 100, 250))
        ]
        links = {"link": f'<{comments_url}?page={page + 1}>; rel="next"'} if page < 3 else {}
        return links, data

    requester = SimpleNamespace(per_page=100, is_not_lazy=True, requestJsonAndCheck=request)
    matched_issue = Issue(requester, {}, {
        "url": comments_url.removesuffix("/comments"), "html_url": issue_url, "title": "Issue 2",
    }, completed=True)
    get_issue = state.command.git_provider.repo_obj.get_issue
    monkeypatch.setattr(
        state.command.git_provider.repo_obj, "get_issue",
        lambda number: matched_issue if number == 2 else get_issue(number),
    )

    await state.command.run()

    assert pages == expected_pages
    assert state.published == [
        "### Similar Issues\n___\n\n"
        f"1. **[Issue 2]({issue_url}#issuecomment-{comment_index})** (score=0.90)\n\n"
    ]


@pytest.mark.asyncio
async def test_result_comment_iterable_stops_at_selected_match(query_command, monkeypatch):
    state = query_command
    state.responses = [[("issue_2.comment_2", 0.9)]]
    yielded = []

    def comments():
        for index in range(5):
            yielded.append(index)
            yield SimpleNamespace(html_url=f"https://example.test/2#comment-{index}")

    get_issue = state.command.git_provider.repo_obj.get_issue
    matched_issue = get_issue(2)
    matched_issue.get_comments = comments
    monkeypatch.setattr(state.command.git_provider.repo_obj, "get_issue",
                        lambda number: matched_issue if number == 2 else get_issue(number))

    await state.command.run()

    assert yielded == [0, 1, 2]
    assert state.published == [
        "### Similar Issues\n___\n\n"
        "1. **[Issue 2](https://example.test/2#comment-2)** (score=0.90)\n\n"
    ]


@pytest.mark.parametrize("rid", [None, 17, "bad.issue", "issue_bad.comment_0", "issue_2.comment_bad",
                                  "issue_2.bad_comment_0", "issue_2.comment_0.extra", "issue_1.comment_bad",
                                  "example_issue_repo", "other_2.issue", "issue_2.comment_-2", "issue_2.garbage",
                                  "issue_2"])
def test_ineligible_ids_leave_valid_hits_aligned(rid):
    hits = [(rid, 1), ("issue_2.comment_0", 0.9), ("issue_2.issue", 0.8), ("issue_3.issue", 0.7)]
    assert psi.PRSimilarIssue._select_similar_hits(hits, 1) == ([2, 3], [0, -1], ["0.90", "0.70"])
