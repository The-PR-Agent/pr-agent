import copy
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, unquote, urlsplit

import giteapy
import pytest
from giteapy.rest import ApiException
from starlette_context import context, request_cycle_context
from urllib3 import HTTPHeaderDict
from urllib3.response import HTTPResponse

from pr_agent.algo.git_patch_processing import extend_patch
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import global_settings
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.git_providers.gitea_provider import GiteaProvider, IncompleteGiteaPullRequestFilesError, RepoApi


@pytest.fixture
def guidance_raw_api(monkeypatch):
    client = giteapy.ApiClient()
    request = MagicMock()
    monkeypatch.setattr(client.rest_client.pool_manager, "request", request)
    return RepoApi(client), request


def _guidance_response(body=b"", status=200, *, headers=None, reason=None):
    return HTTPResponse(body=BytesIO(body), status=status, headers=headers, reason=reason, preload_content=False)


def test_gitea_publish_comment_preserves_non_bmp_characters_on_first_send():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.enabled_issue = False
    provider.enabled_pr = True
    provider.pr_number = 123
    provider.owner = "owner"
    provider.repo = "repo"
    provider.max_comment_chars = 10000
    provider.limit_output_characters = lambda text, _max_chars: text
    provider.repo_api = MagicMock()
    provider.repo_api.create_comment.return_value = SimpleNamespace(id=7)
    provider.comments_list = []
    provider.temp_comments = []
    provider.logger = MagicMock()

    result = provider.publish_comment("Review 🔍, tests 🧪, BMP symbol ⚗, clock ⏱️")

    provider.repo_api.create_comment.assert_called_once_with(
        owner="owner",
        repo="repo",
        index=123,
        comment="Review 🔍, tests 🧪, BMP symbol ⚗, clock ⏱️",
    )
    assert result["comment_id"] == 7


@pytest.mark.parametrize(
    ("method", "api_method", "kwargs"),
    [
        (
            "create_comment",
            "issue_create_comment",
            {"owner": "owner", "repo": "repo", "index": 123, "comment": "Review 😀, effort 🔵, marker 🧪<!-- intact"},
        ),
        (
            "edit_comment",
            "issue_edit_comment",
            {
                "owner": "owner",
                "repo": "repo",
                "comment_id": 7,
                "comment": "Review 😀, effort 🔵, marker 🧪<!-- intact",
            },
        ),
    ],
)
def test_repo_api_comment_retries_500_once_with_replacements(
    guidance_raw_api, method, api_method, kwargs
):
    api, _ = guidance_raw_api
    api.issue = MagicMock()
    sender = getattr(api.issue, api_method)
    sender.side_effect = [ApiException(status=500, reason="legacy utf8"), SimpleNamespace(id=7)]

    response = getattr(api, method)(**kwargs)

    assert response.id == 7
    assert sender.call_count == 2
    assert sender.call_args_list[0].kwargs["body"]["body"] == kwargs["comment"]
    assert sender.call_args_list[1].kwargs["body"]["body"] == "Review �, effort ⚫, marker �<!-- intact"


@pytest.mark.parametrize(
    ("method", "api_method", "kwargs"),
    [
        (
            "create_comment",
            "issue_create_comment",
            {"owner": "owner", "repo": "repo", "index": 123, "comment": "Review 🔍"},
        ),
        (
            "edit_comment",
            "issue_edit_comment",
            {"owner": "owner", "repo": "repo", "comment_id": 7, "comment": "Review 🔍"},
        ),
    ],
)
def test_repo_api_comment_does_not_retry_non_500(guidance_raw_api, method, api_method, kwargs):
    api, _ = guidance_raw_api
    api.issue = MagicMock()
    sender = getattr(api.issue, api_method)
    sender.side_effect = ApiException(status=403, reason="forbidden")

    with pytest.raises(ApiException):
        getattr(api, method)(**kwargs)

    sender.assert_called_once()


@pytest.mark.parametrize("ref", ["base-sha", "feature/nested#branch?", ""])
@pytest.mark.parametrize("filepath", [
    "src/plain.py",
    "src/report#draft.py",
    "src/question?.py",
    "src/literal%2Fname.py",
    "src/space name.py",
    "src/你好.py",
    "nested/deep/a+b&c.py",
])
def test_gitea_raw_file_paths_preserve_filename_and_ref(monkeypatch, filepath, ref):
    configuration = giteapy.Configuration()
    configuration.host = "https://gitea.example/api/v1"
    client = giteapy.ApiClient(configuration)
    api = RepoApi(client)
    # Exercise SDK/urllib3 URL parsing; replace only the final HTTP transport.
    transport = MagicMock(return_value=_guidance_response(b"file contents"))
    monkeypatch.setattr("urllib3.HTTPSConnectionPool.urlopen", transport)

    try:
        assert api.get_file_content("owner", "repo", ref, filepath) == "file contents"
        transport.assert_called_once()
        method, target = transport.call_args.args[:2]
        parsed = urlsplit(target)
        assert method == "GET"
        assert unquote(parsed.path) == f"/api/v1/repos/owner/repo/raw/{filepath}"
        assert parse_qs(parsed.query) == ({"ref": [ref]} if ref else {})
        assert not parsed.fragment
    finally:
        client.rest_client.pool_manager.clear()


@pytest.mark.parametrize("propagate_errors", [False, True])
@pytest.mark.parametrize("body,expected", [(b"instructions", "instructions"), (b"caf\xe9", "café"), (b"", "")])
def test_gitea_raw_guidance_preserves_sdk_content(guidance_raw_api, body, expected, propagate_errors):
    api, request = guidance_raw_api
    request.return_value = _guidance_response(body)

    assert api.get_file_content("owner", "repo", "base", "AGENTS.md", propagate_errors=propagate_errors) == expected


@pytest.mark.parametrize("failure", [401, 403, 500, 503, "transport", "body_read"])
@pytest.mark.parametrize("propagate_errors", [False, True])
def test_gitea_raw_guidance_failure_policy(guidance_raw_api, failure, propagate_errors):
    api, request = guidance_raw_api
    if isinstance(failure, int):
        request.return_value = _guidance_response(b"response-body-marker", status=failure,
                                                headers={"X-Diagnostic": "response-header-marker"},
                                                reason="Service Unavailable")
        error_type = ApiException
    elif failure == "transport":
        request.side_effect = OSError("transport failed")
        error_type = OSError
    else:
        response = _guidance_response()
        response.read = MagicMock(side_effect=OSError("body read failed"))
        request.return_value = response
        error_type = OSError

    if propagate_errors:
        with pytest.raises(error_type) as error:
            api.get_file_content("owner", "repo", "base", "AGENTS.md", propagate_errors=True)
        if isinstance(failure, int):
            assert error.value.status == failure
            assert error.value.reason == "Service Unavailable"
            assert "response-body-marker" not in str(error.value)
            assert "response-header-marker" not in str(error.value)
    else:
        assert api.get_file_content("owner", "repo", "base", "AGENTS.md") == ""


@pytest.mark.parametrize("propagate_errors", [False, True])
@pytest.mark.parametrize("body,wrapper", [(b"instructions", "data"), ("instructions", "data"),
                                         (b"", "data"), (bytearray(b"instructions"), "data"),
                                         (b"instructions", "tuple")])
def test_gitea_raw_guidance_preserves_readable_wrapper(guidance_raw_api, body, wrapper, propagate_errors):
    api, _ = guidance_raw_api
    reader = SimpleNamespace(read=lambda: body)
    response = SimpleNamespace(data=reader) if wrapper == "data" else (reader, 200, {})
    with patch.object(api.api_client, "call_api", return_value=response):
        assert api.get_file_content("owner", "repo", "base", "AGENTS.md", propagate_errors=propagate_errors) == (
            body.decode() if isinstance(body, (bytes, bytearray)) else body
        )


@pytest.fixture
def guidance_provider(guidance_raw_api):
    from pr_agent.algo import repo_context
    from pr_agent.git_providers import git_provider

    api, request = guidance_raw_api
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.__dict__.update(owner="owner", repo="repo", base_sha="b" * 40, base_ref="main", pr_number=1,
                             base_url="https://gitea.example", _base_url_html="https://gitea.example",
                             logger=MagicMock(), repo_api=api, repo_settings=None)
    with patch.object(api, "repo_get", return_value=SimpleNamespace(default_branch="main")), \
            patch.dict(git_provider._GLOBAL_SETTINGS_CACHE, clear=True), \
            patch.object(repo_context, "_repo_context_process_cache", repo_context._RepoContextCache()), \
            request_cycle_context({"settings": copy.deepcopy(global_settings)}):
        yield provider, request


@pytest.mark.parametrize("partial", [False, True])
def test_gitea_attempted_guidance_failure_is_retried(guidance_provider, partial, monkeypatch):
    from pr_agent.algo import repo_context
    from pr_agent.config_loader import get_settings

    build_repo_context = repo_context.build_repo_context
    logger = MagicMock()
    monkeypatch.setattr(repo_context, "get_logger", lambda: logger)
    provider, request = guidance_provider
    files = ["PREFIX.md", "AGENTS.md"] if partial else ["AGENTS.md"]
    settings = get_settings()
    settings.set("CONFIG.REPO_CONTEXT_FILES", files)
    settings.set("CONFIG.REPO_CONTEXT_MAX_LINES", 500)
    settings.set("CONFIG.REPO_CONTEXT_FROM_DEFAULT_BRANCH", False)
    settings.set("CONFIG.REPO_CONTEXT_SIBLING_REPOS", [])
    failed = False

    def raw_request(method, url, **kwargs):
        nonlocal failed
        if "/raw/PREFIX.md" in url:
            return _guidance_response(b"prefix guidance")
        if not failed:
            failed = True
            return _guidance_response(b"response-body-marker", status=503,
                                      headers={"X-Diagnostic": "response-header-marker"})
        return _guidance_response(b"recovered guidance")

    request.side_effect = raw_request
    first = build_repo_context(provider)
    assert ("prefix guidance" in first) is partial
    assert "recovered guidance" not in first
    logger.warning.assert_called_once()
    warning = str(logger.warning.call_args)
    assert "503" in warning
    assert "response-body-marker" not in warning
    assert "response-header-marker" not in warning
    provider.__dict__.pop(repo_context.REPO_CONTEXT_CACHE_ATTRIBUTE, None)
    recovered = build_repo_context(provider)
    assert "recovered guidance" in recovered
    assert request.call_count == 2 * len(files)
    provider.__dict__.pop(repo_context.REPO_CONTEXT_CACHE_ATTRIBUTE, None)
    assert build_repo_context(provider) == recovered
    assert request.call_count == 2 * len(files)


@pytest.mark.parametrize("cohort", ["repository", "global"])
@pytest.mark.parametrize("status", [200, 404])
def test_gitea_missing_or_empty_guidance_is_cached(guidance_provider, cohort, status):
    from pr_agent.algo.repo_context import build_repo_context
    from pr_agent.config_loader import get_settings

    provider, request = guidance_provider
    request.side_effect = lambda *args, **kwargs: _guidance_response(status=status)
    settings = get_settings()
    settings.set("CONFIG.REPO_CONTEXT_FILES", ["AGENTS.md"])
    settings.set("CONFIG.REPO_CONTEXT_FROM_DEFAULT_BRANCH", False)
    settings.set("CONFIG.REPO_CONTEXT_SIBLING_REPOS", [])
    settings.set("CONFIG.USE_GLOBAL_SETTINGS_FILE", True)
    settings.set("CONFIG.GLOBAL_SETTINGS_REPO", "pr-agent-settings")
    load = (lambda: build_repo_context(provider)) if cohort == "repository" else provider._get_global_repo_settings

    assert not load()
    assert not load()
    assert request.call_count == 1


def test_gitea_global_guidance_recovers_while_local_settings_remain_best_effort(guidance_provider, monkeypatch):
    from pr_agent.config_loader import get_settings
    from pr_agent.git_providers import git_provider

    logger = MagicMock()
    monkeypatch.setattr(git_provider, "get_logger", lambda: logger)
    provider, request = guidance_provider
    provider.repo_settings = ".pr_agent.toml"
    settings = get_settings()
    settings.set("CONFIG.USE_GLOBAL_SETTINGS_FILE", True)
    settings.set("CONFIG.GLOBAL_SETTINGS_REPO", "pr-agent-settings")
    global_calls = 0
    local_calls = 0
    toml = b"[pr_reviewer]\nextra_instructions = \"recovered guidance\"\n"

    def raw_request(method, url, **kwargs):
        nonlocal global_calls, local_calls
        if "/pr-agent-settings/" in url:
            global_calls += 1
            if global_calls == 1:
                return _guidance_response(b"response-body-marker", status=503,
                                          headers={"X-Diagnostic": "response-header-marker"})
            return _guidance_response(toml)
        local_calls += 1
        return _guidance_response(status=503)

    request.side_effect = raw_request
    assert provider.get_repo_settings() == ""
    logger.warning.assert_called_once()
    warning = str(logger.warning.call_args)
    assert "503" in warning
    assert "response-body-marker" not in warning
    assert "response-header-marker" not in warning
    assert provider.get_repo_settings() == [("global", toml)]
    assert provider.get_repo_settings() == [("global", toml)]
    assert global_calls == 2
    assert local_calls == 3


def test_gitea_comment_url_accepts_dict_fields():
    provider = GiteaProvider.__new__(GiteaProvider)

    html_url_comment = {"html_url": "https://gitea.example/comment/1"}
    assert provider.get_comment_url(html_url_comment) == (
        "https://gitea.example/comment/1"
    )
    url_comment = {"url": "https://gitea.example/comment/2"}
    assert provider.get_comment_url(url_comment) == (
        "https://gitea.example/comment/2"
    )


@pytest.mark.parametrize(
    ("comment", "expected_id"),
    [
        ({"comment_id": 7, "id": 42}, 7),
        ({"id": 42}, 42),
    ],
)
def test_gitea_edit_comment_accepts_dict_ids(comment, expected_id):
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.repo_api = MagicMock()
    provider.owner = "owner"
    provider.repo = "repo"
    provider.max_comment_chars = 1000

    provider.edit_comment(comment, "updated body")

    provider.repo_api.edit_comment.assert_called_once_with(
        owner="owner",
        repo="repo",
        comment_id=expected_id,
        comment="updated body",
    )


def test_gitea_edit_comment_returns_false_on_failure():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.repo_api = MagicMock()
    provider.repo_api.edit_comment.side_effect = RuntimeError("edit failed")
    provider.owner = "owner"
    provider.repo = "repo"
    provider.max_comment_chars = 1000
    provider.logger = MagicMock()

    assert provider.edit_comment({"id": 42}, "updated body") is False


def test_gitea_publish_description_raises_when_update_returns_no_response():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.repo_api = MagicMock()
    provider.repo_api.edit_pull_request.return_value = None
    provider.owner = "owner"
    provider.repo = "repo"
    provider.pr_number = 1
    provider.issue_number = None
    provider.enabled_pr = True
    provider.logger = MagicMock()

    with pytest.raises(RuntimeError, match="Failed to publish PR description"):
        provider.publish_description("AI title", "Updated description")


class _IssueLabelServer:
    """Answers the giteapy HTTP layer like Gitea's label endpoints for issue 1 of owner/repo.

    `labels` maps label ids to names, and `org_labels` holds the ids of organization labels.
    Integer ids resolve to any label. Names match exactly, in the repository only before Gitea
    1.23 and in the organization too since 1.23 (`org_names`). A `rejected` method gets a 422.
    """

    def __init__(self, request, labels, applied, *, org_labels=(), org_names=True, rejected=None):
        self.labels = labels
        self.applied = list(applied)
        self.resolvable_by_name = [i for i in labels if org_names or i not in org_labels]
        self.rejected = rejected
        self.requests = []
        request.side_effect = self.respond

    @property
    def names(self):
        return sorted(self.labels[i] for i in self.applied)

    def respond(self, method, url, body=None, **kwargs):
        assert urlsplit(url).path == "/api/v1/repos/owner/repo/issues/1/labels"
        payload = json.loads(body) if body else None
        self.requests.append((method, payload))
        if method == self.rejected:
            return _guidance_response(b'{"message": "rejected"}', status=422, reason="Unprocessable Entity")
        if method == "DELETE":
            self.applied = []
            return _guidance_response(status=204)
        if method in ("PUT", "POST"):
            wanted = payload["labels"]
            if all(isinstance(item, int) for item in wanted):
                resolved = [i for i in wanted if i in self.labels]
            else:
                resolved = [i for i in self.resolvable_by_name if self.labels[i] in wanted]
            if method == "PUT":
                self.applied = resolved
            else:
                self.applied += [i for i in resolved if i not in self.applied]
        return _guidance_response(json.dumps([{"id": i, "name": self.labels[i]} for i in self.applied]).encode())


class TestGiteaProviderLabels:
    LABELS = {3: "team-backend", 5: "enhancement", 7: "triaged", 11: "Review effort 2/5",
              12: "Possible security concern", 13: "Bug fix", 14: "Review effort 4/5"}

    @pytest.fixture
    def provider(self):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.repo_api = MagicMock()
        provider.repo_api.get_issue_labels.return_value = []
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 1
        provider.issue_number = 2
        provider.enabled_pr = True
        provider.pr = SimpleNamespace(labels=[])
        provider.logger = MagicMock()
        return provider

    @pytest.mark.parametrize("org_names", [False, True], ids=["gitea-1.22-names", "gitea-1.23-names"])
    def test_publish_labels_replaces_by_id_then_adds_only_the_missing_names(self, provider, guidance_raw_api,
                                                                          org_names):
        provider.repo_api, request = guidance_raw_api
        # team-backend and "Possible security concern" are organization labels.
        server = _IssueLabelServer(request, self.LABELS, applied=[3, 7, 11, 12], org_labels={3, 12},
                                   org_names=org_names)

        assert provider.publish_labels(["Review effort 4/5", "team-backend", "triaged"]) is True

        assert server.requests == [
            ("GET", None),
            ("PUT", {"labels": [3, 7]}),
            ("POST", {"labels": ["Review effort 4/5"]}),
        ]
        assert server.names == ["Review effort 4/5", "team-backend", "triaged"]

    def test_publish_labels_with_an_empty_set_removes_every_label(self, provider, guidance_raw_api):
        provider.repo_api, request = guidance_raw_api
        server = _IssueLabelServer(request, self.LABELS, applied=[11, 12], org_labels={12})

        assert provider.publish_labels([]) is True

        assert server.requests == [("GET", None), ("DELETE", None)]
        assert server.names == []

    @pytest.mark.parametrize("applied,labels", [
        ([7, 11], ["Review effort 2/5", "triaged"]),
        # get_user_labels drops a human "enhancement" as the bot's "Enhancement". Removing it to add
        # "Enhancement", a name this repository does not have, would leave the PR without either.
        ([5], ["Enhancement"]),
    ], ids=["same-names", "names-differ-only-in-case"])
    def test_publish_labels_writes_nothing_when_the_labels_already_match(self, provider, guidance_raw_api,
                                                                       applied, labels):
        provider.repo_api, request = guidance_raw_api
        server = _IssueLabelServer(request, self.LABELS, applied=applied)

        assert provider.publish_labels(labels) is True

        assert server.requests == [("GET", None)]

    @pytest.mark.parametrize("status,body", [
        (503, b'{"message": "unavailable"}'),
        (200, b"null"),
        (200, b'[{"name": "triaged"}]'),
    ], ids=["rejected-read", "null-read", "label-without-id"])
    def test_publish_labels_writes_nothing_when_the_labels_cannot_be_read(self, provider, guidance_raw_api,
                                                                        status, body):
        provider.repo_api, request = guidance_raw_api
        request.return_value = _guidance_response(body, status=status)

        assert provider.publish_labels(["Enhancement"]) is False

        assert [c.args[0] for c in request.call_args_list] == ["GET"]

    @pytest.mark.parametrize("applied,labels,rejected", [
        ([7, 11], ["Bug fix", "triaged"], "PUT"),
        ([11], [], "DELETE"),
        ([], ["Bug fix"], "POST"),
    ], ids=["replace", "clear", "add"])
    def test_publish_labels_reports_a_rejected_write(self, provider, guidance_raw_api, applied, labels, rejected):
        provider.repo_api, request = guidance_raw_api
        server = _IssueLabelServer(request, self.LABELS, applied=applied, rejected=rejected)

        assert provider.publish_labels(labels) is False

        assert [method for method, _ in server.requests] == ["GET", rejected]

    @pytest.mark.parametrize("response", [[SimpleNamespace(name="Bug fix")], [], None])
    def test_publish_labels_acknowledges_nonraising_sdk_completion(self, provider, response):
        provider.repo_api.add_labels.return_value = response

        assert provider.publish_labels(["Bug fix"]) is True

        provider.repo_api.add_labels.assert_called_once_with(
            owner="owner", repo="repo", issue_number=1, labels=["Bug fix"],
        )

    def test_publish_labels_reports_only_known_sdk_failure(self, provider):
        provider.repo_api.add_labels.side_effect = ApiException(status=403, reason="rejected")

        assert provider.publish_labels(["Bug fix"]) is False
        provider.repo_api.add_labels.assert_called_once()

    def test_publish_labels_preserves_unrelated_errors(self, provider):
        provider.repo_api.add_labels.side_effect = RuntimeError("unexpected failure")

        with pytest.raises(RuntimeError, match="unexpected failure"):
            provider.publish_labels(["Bug fix"])

    @pytest.mark.parametrize("update,payload,expected", [
        (False, [], []),
        (True, [SimpleNamespace(name="triaged")], ["triaged"]),
        (True, [], []),
        (False, None, None),
        (True, None, None),
        (True, "not a list", None),
        (True, [SimpleNamespace()], None),
        (False, [SimpleNamespace(name=None)], None),
        (True, [SimpleNamespace(name="")], None),
        (True, [SimpleNamespace(name=7)], None),
    ])
    def test_get_pr_labels_validates_returned_and_cached_payloads(self, provider, update, payload, expected):
        provider.pr.labels = payload
        provider.repo_api.get_issue_labels.return_value = payload

        assert provider.get_pr_labels(update=update) == expected
        if update:
            provider.repo_api.get_issue_labels.assert_called_once_with(owner="owner", repo="repo", issue_number=1)
        else:
            provider.repo_api.get_issue_labels.assert_not_called()

    def test_get_pr_labels_reports_known_sdk_failure(self, provider):
        provider.repo_api.get_issue_labels.side_effect = ApiException(status=503, reason="unavailable")

        assert provider.get_pr_labels(update=True) is None

    def test_get_pr_labels_preserves_unrelated_errors(self, provider):
        provider.repo_api.get_issue_labels.side_effect = RuntimeError("unexpected failure")

        with pytest.raises(RuntimeError, match="unexpected failure"):
            provider.get_pr_labels(update=True)


def test_gitea_get_issue_comments_returns_empty_list_when_no_comments():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.enabled_issue = False
    provider.pr_number = 1
    provider.owner = "owner"
    provider.repo = "repo"
    provider.repo_api = MagicMock()
    provider.repo_api.list_all_comments.return_value = []
    provider.logger = MagicMock()

    assert provider.get_issue_comments() == []


def test_gitea_get_issue_comments_raises_when_api_returns_empty_value():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.enabled_issue = False
    provider.pr_number = 1
    provider.owner = "owner"
    provider.repo = "repo"
    provider.repo_api = MagicMock()
    provider.repo_api.list_all_comments.return_value = None
    provider.logger = MagicMock()

    with pytest.raises(RuntimeError, match="Failed to get comments"):
        provider.get_issue_comments()


def test_gitea_get_issue_comments_raises_when_api_returns_error_payload():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.enabled_issue = False
    provider.pr_number = 1
    provider.owner = "owner"
    provider.repo = "repo"
    provider.repo_api = MagicMock()
    provider.repo_api.list_all_comments.return_value = {
        "error": "unauthorized"
    }
    provider.logger = MagicMock()

    with pytest.raises(RuntimeError, match="Failed to get comments"):
        provider.get_issue_comments()


def test_gitea_get_issue_comments_returns_comment_list():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.enabled_issue = False
    provider.pr_number = 1
    provider.owner = "owner"
    provider.repo = "repo"
    provider.repo_api = MagicMock()
    comments = [{"body": "comment", "id": 1}]
    provider.repo_api.list_all_comments.return_value = comments
    provider.logger = MagicMock()

    assert provider.get_issue_comments() == comments


@pytest.mark.parametrize(
    ("fallback_on_error", "expected", "publishes_fallback"),
    [(True, "fallback", True), (False, None, False)],
)
def test_gitea_edit_failure_respects_persistent_fallback(
    fallback_on_error, expected, publishes_fallback
):
    header = "## PR Reviewer Guide 🔍"
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.repo_api = MagicMock()
    provider.repo_api.edit_comment.side_effect = RuntimeError("edit failed")
    provider.owner = "owner"
    provider.repo = "repo"
    provider.max_comment_chars = 1000
    provider.logger = MagicMock()
    provider.get_issue_comments = MagicMock(return_value=[{"body": header, "id": 42}])
    provider.get_latest_commit_url = MagicMock(return_value="commit-url")
    provider.get_comment_url = MagicMock(return_value="comment-url")
    provider.publish_comment = MagicMock(return_value="fallback")

    result = GitProvider.publish_persistent_comment_full(
        provider,
        "new review",
        initial_header=header,
        update_header=False,
        final_update_message=False,
        fallback_on_error=fallback_on_error,
    )

    assert result == expected
    if publishes_fallback:
        provider.publish_comment.assert_called_once_with("new review")
    else:
        provider.publish_comment.assert_not_called()


class TestGiteaProvider:
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_diff_cache_starts_unloaded(self, mock_get_settings, _):
        mock_get_settings.return_value.get.side_effect = lambda key, default=None: {
            "GITEA.PERSONAL_ACCESS_TOKEN": "token",
        }.get(key, default)

        provider = GiteaProvider("https://gitea.example.com/repository")

        assert provider.diff_files is None

    @patch('pr_agent.git_providers.gitea_provider.get_settings')
    @patch('pr_agent.git_providers.gitea_provider.giteapy.ApiClient')
    def test_gitea_provider_auth_header(self, mock_api_client_cls, mock_get_settings):
        # Setup settings
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: {
            'GITEA.URL': 'https://gitea.example.com',
            'GITEA.PERSONAL_ACCESS_TOKEN': 'test-token',
            'GITEA.REPO_SETTING': None,
            'GITEA.SKIP_SSL_VERIFICATION': False,
            'GITEA.SSL_CA_CERT': None
        }.get(k, d)
        mock_get_settings.return_value = settings

        # Setup ApiClient mock
        mock_api_client = mock_api_client_cls.return_value
        # Mock configuration object on client
        mock_api_client.configuration.api_key = {'Authorization': 'token test-token'}

        # Mock responses for calls made during initialization
        def call_api_side_effect(path, method, **kwargs):
            mock_resp = MagicMock()
            if 'files' in path: # get_change_file_pull_request
                mock_resp.data = BytesIO(b'[]')
                return mock_resp
            if 'commits' in path:
                mock_resp.data = BytesIO(b'[]')
                return mock_resp

            # Default fallback
            mock_resp.data = BytesIO(b'{}')
            return mock_resp

        mock_api_client.call_api.side_effect = call_api_side_effect

        from pr_agent.git_providers.gitea_provider import RepoApi

        client = mock_api_client
        repo_api = RepoApi(client)

        # Now test methods independently

        # 1. get_change_file_pull_request
        mock_api_client.reset_mock()
        mock_resp = MagicMock()
        mock_resp.data = BytesIO(b'[]')
        mock_api_client.call_api.return_value = mock_resp

        repo_api.get_change_file_pull_request('owner', 'repo', 123)

        args, kwargs = mock_api_client.call_api.call_args
        assert '/repos/owner/repo/pulls/123/files' in args[0]
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']
        assert 'token=' not in args[0]

        # 2. get_pull_request_diff
        mock_api_client.reset_mock()
        mock_resp = MagicMock()
        mock_resp.data = BytesIO(b'diff content')
        mock_api_client.call_api.return_value = mock_resp

        repo_api.get_pull_request_diff('owner', 'repo', 123)

        args, kwargs = mock_api_client.call_api.call_args
        assert args[0] == '/repos/owner/repo/pulls/123.diff'
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']

        # 3. get_languages
        mock_api_client.reset_mock()
        mock_resp.data = BytesIO(b'{"Python": 100}')
        mock_api_client.call_api.return_value = mock_resp

        repo_api.get_languages('owner', 'repo')

        args, kwargs = mock_api_client.call_api.call_args
        assert args[0] == '/repos/owner/repo/languages'
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']

        # 4. get_file_content
        mock_api_client.reset_mock()
        mock_resp.data = BytesIO(b'content')
        mock_api_client.call_api.return_value = mock_resp

        repo_api.get_file_content('owner', 'repo', 'sha1', 'file.txt')

        args, kwargs = mock_api_client.call_api.call_args
        assert args[0] == '/repos/owner/repo/raw/file.txt'
        assert kwargs.get('query_params') == [('ref', 'sha1')]
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']

        # 5. get_pr_commits
        mock_api_client.reset_mock()
        mock_resp.data = BytesIO(b'[]')
        mock_api_client.call_api.return_value = mock_resp

        repo_api.get_pr_commits('owner', 'repo', 123)

        args, kwargs = mock_api_client.call_api.call_args
        assert args[0] == '/repos/owner/repo/pulls/123/commits'
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']


    @patch('pr_agent.git_providers.gitea_provider.get_settings')
    @patch('pr_agent.git_providers.gitea_provider.giteapy.ApiClient')
    def test_gitea_provider_preserves_non_utf8_text_file_content(self, mock_api_client_cls, mock_get_settings):
        # Regression for the Qodo review on #2440: non-UTF-8 *text* (e.g. UTF-16)
        # must not be dropped to "" (which is indistinguishable from an empty file
        # and loses real content downstream). It is decoded via the shared
        # decode_if_bytes fallback chain instead of crashing or returning "".
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: {
            'GITEA.URL': 'https://gitea.example.com',
            'GITEA.PERSONAL_ACCESS_TOKEN': 'test-token',
            'GITEA.REPO_SETTING': None,
            'GITEA.SKIP_SSL_VERIFICATION': False,
            'GITEA.SSL_CA_CERT': None
        }.get(k, d)
        mock_get_settings.return_value = settings

        mock_api_client = mock_api_client_cls.return_value
        mock_api_client.configuration.api_key = {'Authorization': 'token test-token'}
        mock_resp = MagicMock()
        # UTF-16-LE encoded text — not valid UTF-8, but legitimate text content.
        mock_resp.data = BytesIO("hello world".encode("utf-16"))
        mock_api_client.call_api.return_value = mock_resp

        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(mock_api_client)

        content = repo_api.get_file_content('owner', 'repo', 'sha1', 'notes.txt')
        assert content == "hello world"
        args, kwargs = mock_api_client.call_api.call_args
        assert args[0] == '/repos/owner/repo/raw/notes.txt'
        assert kwargs.get('query_params') == [('ref', 'sha1')]
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']

    @patch('pr_agent.git_providers.gitea_provider.get_settings')
    @patch('pr_agent.git_providers.gitea_provider.giteapy.ApiClient')
    def test_gitea_provider_does_not_crash_on_binary_file_content(self, mock_api_client_cls, mock_get_settings):
        # The original #2380 crash path: raw binary bytes must not raise
        # UnicodeDecodeError. decode_if_bytes yields a best-effort string; binary
        # files are filtered downstream by extension, so this only needs to not crash.
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: {
            'GITEA.URL': 'https://gitea.example.com',
            'GITEA.PERSONAL_ACCESS_TOKEN': 'test-token',
            'GITEA.REPO_SETTING': None,
            'GITEA.SKIP_SSL_VERIFICATION': False,
            'GITEA.SSL_CA_CERT': None
        }.get(k, d)
        mock_get_settings.return_value = settings

        mock_api_client = mock_api_client_cls.return_value
        mock_api_client.configuration.api_key = {'Authorization': 'token test-token'}
        mock_resp = MagicMock()
        mock_resp.data = BytesIO(b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01')  # JPEG header bytes
        mock_api_client.call_api.return_value = mock_resp

        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(mock_api_client)

        # Must not raise; result is a string (content filtered by extension downstream).
        assert isinstance(repo_api.get_file_content('owner', 'repo', 'sha1', 'assets/image.webp'), str)


    @patch('pr_agent.git_providers.gitea_provider.get_settings')
    @patch('pr_agent.git_providers.gitea_provider.giteapy.ApiClient')
    def test_gitea_provider_decodes_non_utf8_diff_with_replacement(self, mock_api_client_cls, mock_get_settings):
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: {
            'GITEA.URL': 'https://gitea.example.com',
            'GITEA.PERSONAL_ACCESS_TOKEN': 'test-token',
            'GITEA.REPO_SETTING': None,
            'GITEA.SKIP_SSL_VERIFICATION': False,
            'GITEA.SSL_CA_CERT': None
        }.get(k, d)
        mock_get_settings.return_value = settings

        mock_api_client = mock_api_client_cls.return_value
        mock_api_client.configuration.api_key = {'Authorization': 'token test-token'}
        mock_resp = MagicMock()
        mock_resp.data = BytesIO(b'diff --git a/image.png b/image.webp\n+' + bytes([0xff]) + b'binary')
        mock_api_client.call_api.return_value = mock_resp

        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(mock_api_client)

        diff = repo_api.get_pull_request_diff('owner', 'repo', 123)

        assert 'diff --git a/image.png b/image.webp' in diff
        assert '�' in diff
        args, kwargs = mock_api_client.call_api.call_args
        assert args[0] == '/repos/owner/repo/pulls/123.diff'
        assert kwargs.get('auth_settings') == ['AuthorizationHeaderToken']
    def test_get_repo_settings_returns_bytes(self):
        """Regression for #2347: the local settings content returned by get_repo_settings
        must be bytes so that utils.apply_repo_settings can os.write() it and later
        .decode() it. The Gitea raw-file API yields str (unlike GitHub/GitLab/Bitbucket,
        which hand back bytes), so the provider must encode before returning. Global
        settings are disabled to isolate the local path."""
        from pr_agent.git_providers.gitea_provider import GiteaProvider

        toml = '[pr_reviewer]\nnum_code_suggestions = 4\n'
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = 'owner'
        provider.repo = 'repo'
        provider.sha = 'sha1'
        provider.base_sha = 'base-sha'
        provider.repo_settings = '.pr_agent.toml'
        provider.repo_api = MagicMock()
        provider.repo_api.get_file_content.return_value = toml  # API decodes to str

        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            result = provider.get_repo_settings()

        assert result == [("local", toml.encode('utf-8'))]
        assert provider.repo_api.get_file_content.call_args.kwargs["commit_sha"] == "base-sha"
        # The bytes must survive the exact operations utils.py performs on them.
        assert result[0][1].decode() == toml

    def test_get_repo_settings_empty_when_unset_or_missing(self):
        """No settings path configured, or empty/absent file: return empty (falsy),
        so apply_repo_settings skips the local file. Global settings are disabled
        to isolate the local path."""
        from pr_agent.git_providers.gitea_provider import GiteaProvider

        unset = GiteaProvider.__new__(GiteaProvider)
        unset.logger = MagicMock()
        unset.repo_settings = None
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            assert unset.get_repo_settings() == ""

        empty = GiteaProvider.__new__(GiteaProvider)
        empty.logger = MagicMock()
        empty.owner = 'owner'
        empty.repo = 'repo'
        empty.sha = 'sha1'
        empty.base_sha = 'base-sha'
        empty.repo_settings = '.pr_agent.toml'
        empty.repo_api = MagicMock()
        empty.repo_api.get_file_content.return_value = ''
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            assert empty.get_repo_settings() == ""

        untargeted = GiteaProvider.__new__(GiteaProvider)
        untargeted.__dict__.update(
            logger=MagicMock(), owner='owner', repo='repo', repo_settings='.pr_agent.toml',
            base_sha='', base_ref='', repo_api=MagicMock(),
        )
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            assert untargeted.get_repo_settings() == ""
        untargeted.repo_api.get_file_content.assert_not_called()

    def test_get_repo_file_content_loads_from_base_sha(self):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.sha = "head-sha"
        provider.base_sha = "base-sha"
        provider.base_ref = "main"
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.get_file_content.return_value = "repo context"

        content = provider.get_repo_file_content("AGENTS.md")

        assert content == "repo context"
        provider.repo_api.get_file_content.assert_called_once_with(
            owner="owner",
            repo="repo",
            commit_sha="base-sha",
            filepath="AGENTS.md",
            propagate_errors=True,
        )

    def test_get_repo_file_content_loads_from_base_ref_when_base_sha_missing(self):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.sha = "head-sha"
        provider.base_sha = ""
        provider.base_ref = "main"
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.get_file_content.return_value = "repo context"

        content = provider.get_repo_file_content("AGENTS.md")

        assert content == "repo context"
        provider.repo_api.get_file_content.assert_called_once_with(
            owner="owner",
            repo="repo",
            commit_sha="main",
            filepath="AGENTS.md",
            propagate_errors=True,
        )

    def test_get_repo_file_content_from_default_branch(self):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.base_sha = "base-sha"
        provider.base_ref = "release-1.0"
        provider.sha = "head-sha"
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.repo_get.return_value = MagicMock(default_branch="main")
        provider.repo_api.get_file_content.return_value = "repo context"

        content = provider.get_repo_file_content("AGENTS.md", from_default_branch=True)

        assert content == "repo context"
        provider.repo_api.get_file_content.assert_called_once_with(
            owner="owner",
            repo="repo",
            commit_sha="main",
            filepath="AGENTS.md",
            propagate_errors=True,
        )

    def test_get_repo_file_content_treats_404_as_missing(self):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.base_sha = "base-sha"
        provider.base_ref = "main"
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.get_file_content.side_effect = ApiException(status=404)

        assert provider.get_repo_file_content("MISSING.md") == ""

    def test_get_repo_file_content_propagates_transient_error(self):
        # Transient/unexpected errors must propagate so the repo-context loader flags a fetch
        # error and does not cache an empty result.
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.base_sha = "base-sha"
        provider.base_ref = "main"
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.get_file_content.side_effect = ApiException(status=500)

        with pytest.raises(ApiException):
            provider.get_repo_file_content("AGENTS.md")

    def test_get_repo_file_content_never_reads_from_pr_head_when_base_missing(self):
        # Security: when no target/base ref is available, the provider must NOT fall back
        # to the PR head (self.sha) — otherwise a PR could supply its own instruction files.
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.sha = "head-sha"
        provider.base_sha = ""
        provider.base_ref = ""
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.get_file_content.return_value = "repo context"

        content = provider.get_repo_file_content("AGENTS.md")

        assert content == ""
        provider.repo_api.get_file_content.assert_not_called()


class TestGiteaGlobalSettings:
    @pytest.fixture(autouse=True)
    def _clear_global_settings_cache(self):
        # The owner global-settings cache is process-level; clear it between tests.
        from pr_agent.git_providers import git_provider as _gp
        _gp._GLOBAL_SETTINGS_CACHE.clear()
        yield
        _gp._GLOBAL_SETTINGS_CACHE.clear()

    def _make_provider(self, repo_settings=".pr_agent.toml"):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = "owner"
        provider.repo = "repo"
        provider.sha = "head-sha"
        provider.base_sha = "base-sha"
        provider.repo_settings = repo_settings
        provider.repo_api = MagicMock()
        return provider

    def test_get_owning_namespace_returns_owner(self):
        provider = self._make_provider()
        assert provider.get_owning_namespace() == "owner"

    def test_get_repo_settings_merges_global_then_local(self):
        global_toml = "[pr_reviewer]\nextra_instructions = \"global\"\n"
        local_toml = "[pr_reviewer]\nextra_instructions = \"local\"\n"
        provider = self._make_provider()
        provider.repo_api.repo_get.return_value = SimpleNamespace(default_branch="main")

        def get_file_content(**kwargs):
            if kwargs["commit_sha"] == "main":
                return global_toml
            return local_toml

        provider.repo_api.get_file_content.side_effect = get_file_content

        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider.get_repo_settings()

        assert result == [("global", global_toml.encode('utf-8')), ("local", local_toml.encode('utf-8'))]

    def test_get_repo_settings_skips_global_when_settings_repo_missing(self):
        local_toml = "[pr_reviewer]\ntemperature = 0.2\n"
        provider = self._make_provider()
        provider.repo_api.repo_get.side_effect = ApiException(status=404)
        provider.repo_api.get_file_content.return_value = local_toml

        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider.get_repo_settings()

        assert result == [("local", local_toml.encode('utf-8'))]

    def test_get_repo_settings_skips_global_when_no_default_branch(self):
        provider = self._make_provider()
        provider.repo_api.repo_get.return_value = SimpleNamespace(default_branch="")
        provider.repo_api.get_file_content.return_value = "[pr_reviewer]\ntemperature = 0.2\n"

        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider.get_repo_settings()

        assert result == [("local", b"[pr_reviewer]\ntemperature = 0.2\n")]

    def test_get_repo_settings_empty_when_global_missing_and_local_unset(self):
        provider = self._make_provider(repo_settings=None)
        provider.repo_api.repo_get.side_effect = ApiException(status=404)

        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider.get_repo_settings()

        assert result == ""

    def test_global_settings_result_is_cached(self):
        provider = self._make_provider()
        provider.repo_api.repo_get.return_value = SimpleNamespace(default_branch="main")
        provider.repo_api.get_file_content.return_value = "[pr_reviewer]\nnum_max_findings = 5\n"

        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == b"[pr_reviewer]\nnum_max_findings = 5\n"
            assert provider._get_global_repo_settings() == b"[pr_reviewer]\nnum_max_findings = 5\n"  # cached

        assert provider.repo_api.repo_get.call_count == 1

    def test_fetch_global_repo_settings_propagates_non_404_errors(self):
        provider = self._make_provider()
        provider.repo_api.repo_get.side_effect = ApiException(status=500)

        with pytest.raises(ApiException):
            provider._fetch_global_repo_settings("owner", "pr-agent-settings")


class TestGiteaProviderPRCommits:
    """Regression tests for #2206: the provider must resolve ``last_commit`` from the
    commits of the PR, not from the commits of the repository's default branch.

    ``__init__`` performs network calls, so the instance is built with ``__new__`` and
    only the attributes ``_set_pr_commits`` uses are wired up.
    """

    @staticmethod
    def _provider(pr_commits, head_sha="head-sha"):
        from pr_agent.git_providers.gitea_provider import GiteaProvider

        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 123
        provider.sha = head_sha
        provider.repo_api = MagicMock()
        provider.repo_api.get_pr_commits.return_value = pr_commits
        return provider

    def test_commits_are_fetched_from_the_pr_not_from_the_repository(self):
        provider = self._provider([{"sha": "head-sha", "html_url": "url/head-sha"}])

        provider._set_pr_commits()

        provider.repo_api.get_pr_commits.assert_called_once_with(
            owner="owner",
            repo="repo",
            pr_number=123
        )

    def test_last_commit_is_the_pr_head_although_gitea_returns_newest_first(self):
        # Gitea returns PR commits newest-first, so the head commit comes first.
        provider = self._provider([
            {"sha": "head-sha", "html_url": "url/head-sha"},
            {"sha": "older-sha", "html_url": "url/older-sha"},
        ])

        provider._set_pr_commits()

        assert provider.last_commit.sha == "head-sha"
        assert provider.last_commit_id is provider.last_commit
        assert provider.get_latest_commit_url() == "url/head-sha"
        # Stored oldest-first, matching the iteration order of the other providers.
        assert [commit.sha for commit in provider.pr_commits] == ["older-sha", "head-sha"]

    def test_last_commit_falls_back_to_newest_commit_when_head_sha_is_unknown(self):
        provider = self._provider([
            {"sha": "newest-sha", "html_url": "url/newest-sha"},
            {"sha": "older-sha", "html_url": "url/older-sha"},
        ], head_sha="")

        provider._set_pr_commits()

        assert provider.last_commit.sha == "newest-sha"

    def test_no_commits_falls_back_to_a_commit_wrapping_the_head_sha(self):
        provider = self._provider([])

        provider._set_pr_commits()

        assert provider.pr_commits == []
        # last_commit must stay a valid object (never None) so callers that dereference
        # last_commit.sha / last_commit_id.sha don't crash, and get a real SHA instead of "".
        assert provider.last_commit is not None
        assert provider.last_commit.sha == "head-sha"
        assert provider.last_commit_id is provider.last_commit
        assert provider.get_latest_commit_url() == ""
        provider.logger.error.assert_called_once()

    def test_non_list_commits_payload_is_treated_as_empty(self):
        provider = self._provider({"message": "not found"})

        provider._set_pr_commits()

        assert provider.pr_commits == []
        assert provider.last_commit.sha == "head-sha"
        provider.logger.error.assert_called()

    def test_file_content_is_read_from_the_pr_head_commit(self):
        provider = self._provider([{"sha": "head-sha", "html_url": "url/head-sha"}])
        provider.repo_api.get_file_content.return_value = "content"

        provider._set_pr_commits()
        provider._get_file_content_from_latest_commit("main.py")

        provider.repo_api.get_file_content.assert_called_once_with(
            owner="owner",
            repo="repo",
            commit_sha="head-sha",
            filepath="main.py",
            propagate_errors=True,
        )


class TestGiteaProviderAddFileDiff:
    """Tests for GiteaProvider.__add_file_diff diff parsing.

    The provider parses the raw unified diff returned by Gitea into a
    ``{file_path: patch}`` mapping. These tests exercise that parsing in
    isolation, bypassing __init__ (which performs network calls) by building the
    instance with ``__new__`` and wiring up only the attributes the method uses.
    """

    @staticmethod
    def _parse_diff(diff_content):
        from pr_agent.git_providers.gitea_provider import GiteaProvider

        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = 'owner'
        provider.repo = 'repo'
        provider.pr_number = 1
        provider.file_diffs = {}
        provider.repo_api = MagicMock()
        provider.repo_api.get_pull_request_diff.return_value = diff_content
        provider.sha, provider.base_sha, provider.merge_base = "head", "base", "merge-base"
        provider.repo_api.get_pull_request.return_value = SimpleNamespace(
            head=SimpleNamespace(sha="head"), merge_base="merge-base",
        )
        # Invoke the name-mangled private method.
        provider._GiteaProvider__add_file_diff()
        return {path: sections[0].patch for path, sections in provider.file_diffs.items()}

    def test_single_hunk_is_parsed(self):
        diff = (
            'diff --git a/file1.py b/file1.py\n'
            'index 1111111..2222222 100644\n'
            '--- a/file1.py\n'
            '+++ b/file1.py\n'
            '@@ -1,3 +1,4 @@\n'
            ' line1\n'
            '+added line\n'
            ' line2\n'
            ' line3\n'
        )
        expected = (
            '@@ -1,3 +1,4 @@\n'
            ' line1\n'
            '+added line\n'
            ' line2\n'
            ' line3\n'
        )
        assert self._parse_diff(diff) == {'file1.py': expected}

    def test_multi_hunk_diff_keeps_all_hunks(self):
        """Regression for multi-hunk diffs (#2137).

        The previous implementation reset ``current_patch`` on every ``@@`` line,
        so only the last hunk of a file survived. All hunks must be preserved.
        """
        diff = (
            'diff --git a/file1.py b/file1.py\n'
            'index 1111111..2222222 100644\n'
            '--- a/file1.py\n'
            '+++ b/file1.py\n'
            '@@ -1,3 +1,4 @@\n'
            ' line1\n'
            '+added line\n'
            ' line2\n'
            ' line3\n'
            '@@ -10,3 +11,4 @@\n'
            ' line10\n'
            '+another added\n'
            ' line11\n'
            ' line12\n'
        )
        expected = (
            '@@ -1,3 +1,4 @@\n'
            ' line1\n'
            '+added line\n'
            ' line2\n'
            ' line3\n'
            '@@ -10,3 +11,4 @@\n'
            ' line10\n'
            '+another added\n'
            ' line11\n'
            ' line12\n'
        )
        file_diffs = self._parse_diff(diff)
        assert file_diffs == {'file1.py': expected}
        # Both hunk headers must be present (the bug dropped the first one).
        assert file_diffs['file1.py'].count('@@ -') == 2

    def test_multiple_files_each_with_multiple_hunks(self):
        diff = (
            'diff --git a/file1.py b/file1.py\n'
            'index 1111111..2222222 100644\n'
            '--- a/file1.py\n'
            '+++ b/file1.py\n'
            '@@ -1,2 +1,3 @@\n'
            ' a\n'
            '+b\n'
            ' c\n'
            '@@ -20,2 +21,3 @@\n'
            ' d\n'
            '+e\n'
            ' f\n'
            'diff --git a/file2.py b/file2.py\n'
            'index 3333333..4444444 100644\n'
            '--- a/file2.py\n'
            '+++ b/file2.py\n'
            '@@ -5,2 +5,3 @@\n'
            ' g\n'
            '+h\n'
            ' i\n'
            '@@ -30,2 +31,3 @@\n'
            ' j\n'
            '+k\n'
            ' l\n'
        )
        file_diffs = self._parse_diff(diff)
        assert set(file_diffs.keys()) == {'file1.py', 'file2.py'}
        assert file_diffs['file1.py'].count('@@ -') == 2
        assert file_diffs['file2.py'].count('@@ -') == 2
        assert file_diffs['file1.py'].startswith('@@ -1,2 +1,3 @@')
        assert file_diffs['file2.py'].startswith('@@ -5,2 +5,3 @@')

    def test_empty_raw_diff_is_rejected(self):
        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            self._parse_diff('')

    def test_rename_only_path_containing_b_slash_uses_rename_metadata(self):
        diff = (
            'diff --git a/x b/old.py b/x b/new.py\n'
            'similarity index 100%\n'
            'rename from x b/old.py\n'
            'rename to x b/new.py\n'
        )
        assert self._parse_diff(diff) == {'x b/new.py': ''}

    def test_mode_only_path_containing_b_slash_is_not_misparsed(self):
        diff = (
            'diff --git a/x b/file.py b/x b/file.py\n'
            'old mode 100644\n'
            'new mode 100755\n'
        )
        assert self._parse_diff(diff) == {'x b/file.py': ''}

    def test_rename_destination_preserves_trailing_spaces(self):
        diff = (
            'diff --git a/old.py b/new.py \n'
            'similarity index 100%\n'
            'rename from old.py\n'
            'rename to new.py \n'
        )
        assert self._parse_diff(diff) == {'new.py ': ''}

    def test_path_containing_b_slash_is_not_truncated(self):
        diff = (
            'diff --git a/x b/y.txt b/x b/y.txt\n'
            'index 7898192..422c2b7 100644\n'
            '--- a/x b/y.txt\t\n'
            '+++ b/x b/y.txt\t\n'
            '@@ -1 +1,2 @@\n'
            ' a\n'
            '+b\n'
        )
        expected = '@@ -1 +1,2 @@\n a\n+b\n'
        assert self._parse_diff(diff) == {'x b/y.txt': expected}

    def test_quoted_path_is_decoded(self):
        diff = (
            r'diff --git "a/quote\"file.txt" "b/quote\"file.txt"'
            '\n'
            'index bca70f3..8a08eba 100644\n'
            r'--- "a/quote\"file.txt"'
            '\n'
            r'+++ "b/quote\"file.txt"'
            '\n'
            '@@ -1 +1,2 @@\n'
            ' q\n'
            '+r\n'
        )
        expected = '@@ -1 +1,2 @@\n q\n+r\n'
        assert self._parse_diff(diff) == {'quote"file.txt': expected}

    def test_quoted_non_ascii_path_is_decoded_as_utf8(self):
        diff = (
            r'diff --git "a/caf\303\251.txt" "b/caf\303\251.txt"'
            '\n'
            'index bca70f3..8a08eba 100644\n'
            r'--- "a/caf\303\251.txt"'
            '\n'
            r'+++ "b/caf\303\251.txt"'
            '\n'
            '@@ -1 +1,2 @@\n'
            ' q\n'
            '+r\n'
        )
        expected = '@@ -1 +1,2 @@\n q\n+r\n'
        assert self._parse_diff(diff) == {'café.txt': expected}

    def test_raw_diff_api_failure_raises_without_caching(self):
        from pr_agent.git_providers.gitea_provider import GiteaProvider

        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = 'owner'
        provider.repo = 'repo'
        provider.pr_number = 1
        provider.file_diffs = {}
        provider.repo_api = MagicMock()
        provider.repo_api.get_pull_request_diff.side_effect = Exception('boom')

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider._GiteaProvider__add_file_diff()
        assert provider.file_diffs is None

    @patch("pr_agent.git_providers.gitea_provider.giteapy.RepositoryApi")
    def test_edit_pull_request_without_title(self, mock_repository_api_cls):
        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(MagicMock())
        repo_api.edit_pull_request("owner", "repo", 123, "Updated description")

        mock_repository_api_cls.return_value.repo_edit_pull_request.assert_called_once_with(
            owner="owner",
            repo="repo",
            index=123,
            body={"body": "Updated description"}
        )

    @patch("pr_agent.git_providers.gitea_provider.giteapy.RepositoryApi")
    def test_edit_pull_request_with_title(self, mock_repository_api_cls):
        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(MagicMock())
        repo_api.edit_pull_request("owner", "repo", 123, "Updated description", "Updated title")

        mock_repository_api_cls.return_value.repo_edit_pull_request.assert_called_once_with(
            owner="owner",
            repo="repo",
            index=123,
            body={"body": "Updated description", "title": "Updated title"}
        )


class TestGiteaProviderUserFacingLinks:
    """Regression tests for #2612: links published in comments must use the
    user-facing base URL, not the (possibly internal) API base URL.

    ``__init__`` performs network calls, so instances are built with ``__new__``
    and only the attributes under test are wired up. ``base_url`` below stands
    in for an internal address (e.g. a Docker service name) that users cannot
    browse. ``pr_url`` uses the user-facing form throughout: ``_parse_pr_url``
    rejects the API form, so a constructed provider could never carry it, and
    Gitea sets ``url``/``html_url`` on the PR payload to the user-facing page.
    """

    @staticmethod
    def _provider(pr_html_url="", pr_url="http://forgejo:3000/owner/repo/pulls/4", pr_number=4):
        from pr_agent.git_providers.gitea_provider import GiteaProvider

        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = pr_number
        provider.base_url = "http://forgejo:3000"
        provider.pr_url = pr_url
        provider.pr = None if pr_html_url is None else MagicMock(html_url=pr_html_url)
        return provider

    @staticmethod
    def _settings(web_url="", configured_url=None):
        # configured_url=None leaves GITEA.URL unset, exercising the derivation path.
        settings = MagicMock()
        values = {"GITEA.WEB_URL": web_url}
        if configured_url is not None:
            values["GITEA.URL"] = configured_url
        settings.get.side_effect = lambda k, d=None: values.get(k, d)
        return settings

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_web_url_setting_takes_precedence(self, mock_get_settings):
        mock_get_settings.return_value = self._settings(
            web_url="https://git.example.com/forgejo/", configured_url="http://forgejo:3000")
        provider = self._provider(pr_html_url="https://other.example.com/owner/repo/pulls/4")

        assert provider._resolve_base_url_html() == "https://git.example.com/forgejo"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_configured_url_preferred_over_pr_html_url(self, mock_get_settings):
        # An operator-set GITEA.URL wins over html_url, which the server builds from
        # its own ROOT_URL - still the (wrong) default on some instances.
        mock_get_settings.return_value = self._settings(configured_url="http://forgejo:3000")
        provider = self._provider(pr_html_url="http://localhost:3000/owner/repo/pulls/4")

        assert provider._resolve_base_url_html() == "http://forgejo:3000"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_shipped_default_url_does_not_shadow_pr_html_url(self, mock_get_settings):
        # configuration.toml always ships url = "https://gitea.com", so the default must not
        # count as operator-set - otherwise the html_url derivation is unreachable in
        # production and the #2612 scenario regresses (review feedback on #2617).
        mock_get_settings.return_value = self._settings(configured_url="https://gitea.com")
        provider = self._provider(pr_html_url="https://git.example.com/forgejo/owner/repo/pulls/4")

        assert provider._resolve_base_url_html() == "https://git.example.com/forgejo"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_shipped_default_url_with_trailing_slash_does_not_shadow(self, mock_get_settings):
        mock_get_settings.return_value = self._settings(configured_url="https://gitea.com/")
        provider = self._provider(pr_html_url="https://git.example.com/forgejo/owner/repo/pulls/4")

        assert provider._resolve_base_url_html() == "https://git.example.com/forgejo"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_derives_base_url_from_pr_html_url(self, mock_get_settings):
        # Zero-config case: Forgejo/Gitea builds html_url from its external ROOT_URL,
        # so the user-facing base URL can be derived even without a web_url setting.
        mock_get_settings.return_value = self._settings()
        provider = self._provider(pr_html_url="https://git.example.com/forgejo/owner/repo/pulls/4")

        assert provider._resolve_base_url_html() == "https://git.example.com/forgejo"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_falls_back_to_base_url_without_pr(self, mock_get_settings):
        # Issue flow has no PR object; existing single-URL deployments stay unchanged.
        mock_get_settings.return_value = self._settings()
        provider = self._provider(pr_html_url=None)

        assert provider._resolve_base_url_html() == "http://forgejo:3000"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_falls_back_to_base_url_when_html_url_missing_or_foreign(self, mock_get_settings):
        mock_get_settings.return_value = self._settings()

        assert self._provider(pr_html_url="")._resolve_base_url_html() == "http://forgejo:3000"
        foreign = self._provider(pr_html_url="https://ci.example.com/artifacts/owner/repo")
        assert foreign._resolve_base_url_html() == "http://forgejo:3000"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_get_line_link_uses_user_facing_base_url(self, mock_get_settings):
        mock_get_settings.return_value = self._settings(web_url="https://git.example.com/forgejo")
        provider = self._provider()
        # Mirror __init__ so the resolver wiring (self.base_url_html assignment) is covered too.
        provider.base_url_html = provider._resolve_base_url_html()
        provider.get_pr_branch = MagicMock(return_value="feat/retry")

        prefix = "https://git.example.com/forgejo/owner/repo/src/branch/feat/retry/app/storage.py"
        assert provider.get_line_link("app/storage.py", 24) == f"{prefix}#L24"
        assert provider.get_line_link("app/storage.py", 24, 30) == f"{prefix}#L24-L30"
        assert provider.get_line_link("app/storage.py", 24, 20) == f"{prefix}#L24-L24"
        assert provider.get_line_link("app/storage.py", 24, "not-a-number") == f"{prefix}#L24"
        assert provider.get_line_link("app/storage.py", -1) == prefix

    @staticmethod
    def _agit_provider(head_sha=None):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 4
        provider.base_url_html = "http://forgejo:3000"
        provider.base_url = "http://forgejo:3000"
        provider.pr_url = "http://forgejo:3000/owner/repo/pulls/4"
        provider.pr = None
        if head_sha is not None:
            provider.pr = MagicMock(head=SimpleNamespace(ref="refs/pull/4/head", sha=head_sha))
        return provider

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_get_line_link_for_agit_pr_uses_head_sha(self, mock_get_settings):
        mock_get_settings.return_value = self._settings()
        provider = self._agit_provider(head_sha="0123456789abcdef")
        provider.get_pr_branch = MagicMock(return_value="refs/pull/4/head")

        prefix = "http://forgejo:3000/owner/repo/src/commit/0123456789abcdef/app/storage.py"
        assert provider.get_line_link("app/storage.py", 24) == f"{prefix}#L24"
        assert provider.get_line_link("app/storage.py", 24, 30) == f"{prefix}#L24-L30"
        assert provider.get_line_link("app/storage.py", -1) == prefix

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_get_line_link_for_agit_pr_without_head_sha_returns_empty(self, mock_get_settings):
        mock_get_settings.return_value = self._settings()
        provider = self._agit_provider(head_sha=None)
        provider.get_pr_branch = MagicMock(return_value="refs/pull/4/head")

        assert provider.get_line_link("app/storage.py", 24) == ""

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_get_pr_url_uses_user_facing_base_url(self, mock_get_settings):
        # html_url here comes from a stale ROOT_URL; the configured WEB_URL must win.
        mock_get_settings.return_value = self._settings(web_url="https://git.example.com/forgejo")
        provider = self._provider(pr_html_url="http://localhost:3000/owner/repo/pulls/4")
        provider.base_url_html = provider._resolve_base_url_html()

        assert provider.get_pr_url() == "https://git.example.com/forgejo/owner/repo/pulls/4"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_get_pr_url_uses_configured_base_url(self, mock_get_settings):
        mock_get_settings.return_value = self._settings(configured_url="http://forgejo:3000")
        provider = self._provider(pr_html_url="http://localhost:3000/owner/repo/pulls/4")
        provider.base_url_html = provider._resolve_base_url_html()

        assert provider.get_pr_url() == "http://forgejo:3000/owner/repo/pulls/4"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_get_pr_url_falls_back_to_raw_pr_url(self, mock_get_settings):
        # Issue flow has no PR number; get_pr_url returns the raw URL unchanged.
        mock_get_settings.return_value = self._settings()
        provider = self._provider(pr_html_url=None, pr_number=None)
        provider.base_url_html = provider._resolve_base_url_html()

        assert provider.get_pr_url() == "http://forgejo:3000/owner/repo/pulls/4"


class TestGiteaProviderUrlParsing:
    """Cover both URL forms: Gitea sets ``pull_request.url`` to the web page,
    Forgejo sets it to ``/api/v1/repos/{owner}/{repo}/pulls/{n}``.

    ``__init__`` performs network calls, so build the provider with ``__new__``
    and exercise the pure helper only.
    """

    @staticmethod
    def _provider():
        return GiteaProvider.__new__(GiteaProvider)

    def test_parse_pr_url_accepts_web_and_api_forms(self):
        provider = self._provider()
        assert provider._parse_pr_url("https://gitea.example.com/owner/repo/pulls/1") == ("owner", "repo", 1)
        assert provider._parse_pr_url(
            "https://gitea.example.com/api/v1/repos/owner/repo/pulls/1") == ("owner", "repo", 1)

    def test_parse_issue_url_accepts_web_and_api_forms(self):
        provider = self._provider()
        assert provider._parse_issue_url("https://gitea.example.com/owner/repo/issues/5") == ("owner", "repo", 5)
        assert provider._parse_issue_url(
            "https://gitea.example.com/api/v1/repos/owner/repo/issues/5") == ("owner", "repo", 5)

    @pytest.mark.parametrize("setting", ["GITEA.URL", "GITEA.WEB_URL"])
    def test_parse_urls_of_an_instance_served_under_a_subpath(self, setting):
        provider = self._provider()
        settings = {"GITEA.URL": "https://gitea.com", "GITEA.WEB_URL": "", setting: "https://host/git/"}
        with patch("pr_agent.git_providers.gitea_provider.get_settings") as mock_get_settings:
            mock_get_settings.return_value.get.side_effect = lambda key, default=None: settings.get(key, default)
            assert provider._parse_pr_url("https://host/git/owner/repo/pulls/1") == ("owner", "repo", 1)
            assert provider._parse_pr_url("https://host/git/api/v1/repos/owner/repo/pulls/1") == ("owner", "repo", 1)
            assert provider._parse_issue_url("https://host/git/owner/repo/issues/5") == ("owner", "repo", 5)
            # Strip the install path only as a whole leading segment.
            with pytest.raises(ValueError):
                provider._parse_pr_url("https://host/gitea/owner/repo/pulls/1")

    @staticmethod
    def _construct(url):
        settings = {"GITEA.URL": "https://gitea.example.com", "GITEA.PERSONAL_ACCESS_TOKEN": "token"}
        with patch("pr_agent.git_providers.gitea_provider.get_settings") as mock_get_settings, \
                patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient"), \
                patch("pr_agent.git_providers.gitea_provider.RepoApi") as mock_repo_api_cls:
            mock_get_settings.return_value.get.side_effect = lambda key, default=None: settings.get(key, default)
            return GiteaProvider(url), mock_repo_api_cls.return_value

    def test_issue_in_a_repository_named_like_pulls_is_an_issue(self):
        provider, repo_api = self._construct("https://gitea.example.com/owner/pulls-helper/issues/7")

        assert (provider.enabled_issue, provider.enabled_pr) == (True, False)
        assert (provider.owner, provider.repo, provider.issue_number) == ("owner", "pulls-helper", 7)
        repo_api.get_pull_request.assert_not_called()

    def test_pull_request_in_a_repository_named_like_issues_is_a_pull_request(self):
        provider, repo_api = self._construct("https://gitea.example.com/owner/issues-tracker/pulls/3")

        assert (provider.enabled_pr, provider.enabled_issue) == (True, False)
        repo_api.get_pull_request.assert_called_once_with(owner="owner", repo="issues-tracker", pr_number=3)


class TestGiteaProviderInlineCommentStatus:
    """Regression tests for the ``/improve`` inline-comment path:

    1. ``publish_inline_comments``/``publish_code_suggestions`` never reported
       success or failure, so the caller always treated the call as failed and
       republished every suggestion a second time, duplicating each one.
    2. ``RepoApi.create_inline_comment`` posted to ``pulls/{id}/reviews``
       without an ``event``, which Gitea/Forgejo defaults to a draft review
       (state ``PENDING``) invisible to everyone but its author - there is no
       later step in this flow that submits it.
    """

    @staticmethod
    def _provider(create_inline_comment_result=True):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 4
        provider.enabled_pr = True
        provider.last_commit = MagicMock(sha="head-sha")
        provider.diff_files = []
        provider.repo_api = MagicMock()
        provider.repo_api.create_inline_comment.return_value = (
            MagicMock() if create_inline_comment_result else None
        )
        return provider

    def test_publish_inline_comments_reports_success(self):
        provider = self._provider(create_inline_comment_result=True)

        assert provider.publish_inline_comments([{"path": "a.py", "body": "x"}]) is True

    def test_publish_inline_comments_reports_failure(self):
        provider = self._provider(create_inline_comment_result=False)

        assert provider.publish_inline_comments([{"path": "a.py", "body": "x"}]) is False

    @pytest.mark.parametrize(
        "error", [ApiException(reason="API rejected the comment"), RuntimeError("transport failed")]
    )
    def test_publish_inline_comments_reports_exception_as_failure(self, error):
        provider = self._provider()
        provider.repo_api.create_inline_comment.side_effect = error

        assert provider.publish_inline_comments([{"path": "a.py", "body": "x"}]) is False

    def test_publish_code_suggestions_does_not_republish_on_success(self):
        # Before the fix, a truthy result here was still treated as failure by
        # the caller, which republished every suggestion a second time.
        provider = self._provider(create_inline_comment_result=True)
        suggestions = [{"body": "**Suggestion:** fix it", "relevant_file": "a.py",
                        "relevant_lines_start": 3}]

        result = provider.publish_code_suggestions(suggestions)

        assert result is True
        assert provider.repo_api.create_inline_comment.call_count == 1

    def test_publish_code_suggestions_reports_failure(self):
        provider = self._provider(create_inline_comment_result=False)
        suggestions = [{"body": "**Suggestion:** fix it", "relevant_file": "a.py",
                        "relevant_lines_start": 3}]

        assert provider.publish_code_suggestions(suggestions) is False

    def test_publish_code_suggestions_reports_success_on_partial_failure(self):
        # A partial failure must not report failure overall: the caller
        # republishes the whole list on any falsy result, which would post the
        # two already-accepted suggestions a second time. Exactly one
        # create_inline_comment call per suggestion, no retries.
        provider = self._provider()
        provider.repo_api.create_inline_comment.side_effect = [MagicMock(), None, MagicMock()]
        suggestions = [
            {"body": "**Suggestion:** one", "relevant_file": "a.py", "relevant_lines_start": 1},
            {"body": "**Suggestion:** two", "relevant_file": "a.py", "relevant_lines_start": 2},
            {"body": "**Suggestion:** three", "relevant_file": "a.py", "relevant_lines_start": 3},
        ]

        result = provider.publish_code_suggestions(suggestions)

        assert result is True
        assert provider.repo_api.create_inline_comment.call_count == 3

    def test_publish_code_suggestions_reports_success_on_partial_exception(self):
        provider = self._provider()
        provider.repo_api.create_inline_comment.side_effect = [
            MagicMock(), ApiException(reason="API rejected the comment"), MagicMock()
        ]
        suggestions = [
            {"body": "**Suggestion:** one", "relevant_file": "a.py", "relevant_lines_start": 1},
            {"body": "**Suggestion:** two", "relevant_file": "a.py", "relevant_lines_start": 2},
            {"body": "**Suggestion:** three", "relevant_file": "a.py", "relevant_lines_start": 3},
        ]

        result = provider.publish_code_suggestions(suggestions)

        assert result is True
        assert provider.repo_api.create_inline_comment.call_count == 3

    def test_publish_code_suggestions_skips_invalid_line_ranges(self):
        provider = self._provider(create_inline_comment_result=True)
        suggestions = [
            {"body": "**Suggestion:** inverted", "relevant_file": "a.py",
             "relevant_lines_start": 5, "relevant_lines_end": 3},
            {"body": "**Suggestion:** no line", "relevant_file": "a.py", "relevant_lines_start": 0},
            {"body": "**Suggestion:** valid", "relevant_file": "a.py",
             "relevant_lines_start": 3, "relevant_lines_end": 5},
        ]

        assert provider.publish_code_suggestions(suggestions) is True

        sent = [call.kwargs["comments"][0]["body"]
                for call in provider.repo_api.create_inline_comment.call_args_list]
        assert sent == ["**Suggestion:** valid"]

    def test_publish_code_suggestions_anchor_to_the_new_file(self):
        # Gitea ignores new_position while old_position is non-zero and anchors the comment
        # to the old side instead (services/pull.CreatePullReview). PR-Agent's relevant lines
        # are new-file lines, so old_position must stay 0 for the anchor to be correct.
        provider = self._provider(create_inline_comment_result=True)
        suggestions = [
            {"body": "**Suggestion:** one", "relevant_file": "a.py", "relevant_lines_start": 3},
            {"body": "**Suggestion:** two", "relevant_file": "b.py", "relevant_lines_start": 12,
             "original_suggestion": {"relevant_lines_start": 12}},
        ]

        assert provider.publish_code_suggestions(suggestions) is True

        sent = [call.kwargs["comments"][0]
                for call in provider.repo_api.create_inline_comment.call_args_list]
        assert sent == [
            {"body": "**Suggestion:** one", "path": "a.py", "old_position": 0, "new_position": 3},
            {"body": "**Suggestion:** two", "path": "b.py", "old_position": 0, "new_position": 12},
        ]

    @staticmethod
    def _provider_with_diff():
        provider = TestGiteaProviderInlineCommentStatus._provider(create_inline_comment_result=True)
        provider.max_comment_chars = 65000
        provider.diff_files = [FilePatchInfo(base_file="a = 1\nc = 3\n", head_file="a = 1\nb = 2\nc = 3\n",
                                             patch="@@ -1,2 +1,3 @@\n a = 1\n+b = 2\n c = 3\n",
                                             filename="a.py")]
        return provider

    def test_publish_inline_comment_anchors_the_found_line_to_the_new_file(self):
        provider = self._provider_with_diff()

        provider.publish_inline_comment("finding", "a.py", "b = 2")

        sent = provider.repo_api.create_inline_comment.call_args.kwargs["comments"]
        assert sent == [{"body": "finding", "path": "a.py", "old_position": 0, "new_position": 2}]

    def test_publish_inline_comment_skips_a_line_missing_from_the_diff(self):
        # Gitea has no file-level review comments, so the old fallback sent an empty
        # comment. Forgejo answers that with a 500 and keeps the PENDING review it
        # opened for it, so nothing must be sent at all.
        provider = self._provider_with_diff()

        provider.publish_inline_comment("finding", "a.py", "not in the diff")

        provider.repo_api.create_inline_comment.assert_not_called()

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    def test_create_inline_comment_submits_as_comment_not_pending(self, mock_api_client_cls):
        from pr_agent.git_providers.gitea_provider import RepoApi

        client = mock_api_client_cls.return_value
        client.call_api.return_value = MagicMock()
        repo_api = RepoApi(client)

        repo_api.create_inline_comment(
            owner="owner", repo="repo", pr_number=4,
            body="Inline comment", commit_id="head-sha",
            comments=[{"path": "a.py", "body": "x"}],
        )

        _, kwargs = client.call_api.call_args
        assert kwargs["body"]["event"] == "COMMENT"


def test_gitea_persistent_wrapper_preserves_identity_and_result():
    published = object()

    class RecordingGiteaProvider:
        # Gitea no longer overrides this: the base implementation persists.
        publish_persistent_comment = GiteaProvider.publish_persistent_comment
        supports_comment_editing = GitProvider.supports_comment_editing

        def __init__(self):
            self.calls = []

        def edit_comment(self, comment, body):
            return True

        def publish_persistent_comment_full(
            self, pr_comment, initial_header, update_header=True, name="review",
            final_update_message=True, as_thread=False, identity_marker=None,
            legacy_initial_header=None, require_agent_authorship=False,
            fallback_on_error=True,
        ):
            self.calls.append((
                pr_comment, initial_header, update_header, name,
                final_update_message, as_thread, identity_marker,
                legacy_initial_header, require_agent_authorship, fallback_on_error,
            ))
            return published

    provider = RecordingGiteaProvider()
    result = provider.publish_persistent_comment(
        "review body",
        "initial header",
        update_header=False,
        name="review",
        final_update_message=False,
        identity_marker="marker",
        legacy_initial_header="legacy header",
    )

    assert result is published
    assert provider.calls == [(
        "review body", "initial header", False, "review", False,
        False, "marker", "legacy header", False, True,
    )]


def _page(items):
    """A raw (non-preloaded) giteapy response carrying one JSON page."""
    return SimpleNamespace(data=BytesIO(json.dumps(items).encode("utf-8")))


def _raw_page(raw):
    return SimpleNamespace(data=BytesIO(raw))


class TestGiteaRepoApiPagination:
    """Gitea answers list endpoints one page at a time (30 items by default), so the PR
    files and commits must be collected across every page."""

    @staticmethod
    def _repo_api(pages):
        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(MagicMock())
        repo_api.logger = MagicMock()
        repo_api.api_client.call_api.side_effect = [_page(items) for items in pages]
        return repo_api

    @staticmethod
    def _requested_pages(repo_api):
        return [dict(call.kwargs["query_params"])["page"] for call in repo_api.api_client.call_api.call_args_list]

    def test_pr_files_are_collected_across_pages(self):
        repo_api = self._repo_api([
            [{"filename": "a.py"}, {"filename": "b.py"}],
            [{"filename": "c.py"}],
            [],
        ])

        files = repo_api.get_change_file_pull_request(owner="owner", repo="repo", pr_number=7)

        assert [f["filename"] for f in files] == ["a.py", "b.py", "c.py"]
        assert self._requested_pages(repo_api) == [1, 2, 3]

    def test_pr_commits_are_collected_across_pages(self):
        repo_api = self._repo_api([
            [{"sha": "newest"}, {"sha": "middle"}],
            [{"sha": "oldest"}],
            [],
        ])

        commits = repo_api.get_pr_commits(owner="owner", repo="repo", pr_number=7)

        assert [c["sha"] for c in commits] == ["newest", "middle", "oldest"]
        assert self._requested_pages(repo_api) == [1, 2, 3]

    def test_a_page_shorter_than_the_requested_limit_is_not_the_last_page(self):
        # A server capped at 30 items answers a limit of 50 with 30 items; only an empty
        # page ends the walk, otherwise the original truncation would be back.
        repo_api = self._repo_api([
            [{"sha": str(i)} for i in range(30)],
            [{"sha": str(i)} for i in range(30, 35)],
            [],
        ])

        commits = repo_api.get_pr_commits(owner="owner", repo="repo", pr_number=7)

        assert len(commits) == 35
        assert self._requested_pages(repo_api) == [1, 2, 3]

    def test_every_page_request_authenticates_via_header(self):
        repo_api = self._repo_api([[{"filename": "a.py"}], []])

        repo_api.get_change_file_pull_request(owner="owner", repo="repo", pr_number=7)

        for call in repo_api.api_client.call_api.call_args_list:
            assert call.kwargs["auth_settings"] == ["AuthorizationHeaderToken"]
            assert "token" not in dict(call.kwargs["query_params"])

    def test_a_failure_mid_way_does_not_return_a_partial_list(self):
        repo_api = self._repo_api([])
        repo_api.api_client.call_api.side_effect = [_page([{"filename": "a.py"}]), ApiException(status=502)]

        with pytest.raises(ApiException):
            repo_api.get_change_file_pull_request(owner="owner", repo="repo", pr_number=7)
        assert self._requested_pages(repo_api) == [1, 2]

    def test_valid_empty_and_tuple_responses(self):
        repo_api = self._repo_api([])
        repo_api.api_client.call_api.side_effect = [(_page([{"filename": "a.py"}]).data, 200, {}),
                                                      (_page([]).data, 200, {})]

        assert repo_api.get_change_file_pull_request("owner", "repo", 7) == [{"filename": "a.py"}]
        assert self._requested_pages(repo_api) == [1, 2]

        repo_api.api_client.call_api.reset_mock()
        repo_api.api_client.call_api.side_effect = [_page([])]
        assert repo_api.get_change_file_pull_request("owner", "repo", 7) == []
        assert self._requested_pages(repo_api) == [1]

    @pytest.mark.parametrize("bad_payload", [
        b"not json", {"filename": "a.py"}, None,
        [42], [{}], [{"filename": ""}], [{"filename": 42}],
    ])
    @pytest.mark.parametrize("after_prefix", [False, True])
    def test_malformed_pages_never_return_an_empty_or_partial_inventory(self, bad_payload, after_prefix):
        repo_api = self._repo_api([])
        pages = [_page([{"filename": "a.py"}])] if after_prefix else []
        if bad_payload is None:
            bad_page = object()
        elif isinstance(bad_payload, bytes):
            bad_page = _raw_page(bad_payload)
        else:
            bad_page = _page(bad_payload)
        repo_api.api_client.call_api.side_effect = [*pages, bad_page]

        with pytest.raises((ValueError, AttributeError, TypeError)):
            repo_api.get_change_file_pull_request("owner", "repo", 7)
        assert self._requested_pages(repo_api) == ([1, 2] if after_prefix else [1])

    @staticmethod
    def _headed_page(payload, headers):
        """The (data, status, headers) tuple giteapy returns for a non-preloaded call."""
        return BytesIO(json.dumps(payload).encode("utf-8")), 200, headers

    @pytest.mark.parametrize("headers", [
        {"X-Total-Count": "15", "X-Pagecount": "1", "X-Hasmore": "false"},
        {"x-total-count": "15"},
        HTTPHeaderDict({"X-Total-Count": "15"}),
    ])
    def test_pr_files_stop_at_the_advertised_total(self, headers):
        repo_api = self._repo_api([])
        files = [{"filename": f"file-{i}.py"} for i in range(15)]
        # Forgejo answers a page past the end with HTTP 200 and a literal `null`.
        repo_api.api_client.call_api.side_effect = [
            self._headed_page(files, headers), self._headed_page(None, headers),
        ]

        assert repo_api.get_change_file_pull_request("owner", "repo", 7) == files
        assert self._requested_pages(repo_api) == [1]

    @pytest.mark.parametrize("received, total, next_page, requested", [
        pytest.param(10, "15", None, [1, 2], id="invalid-next-page"),
        pytest.param(10, "15", [], [1, 2], id="empty-next-page"),
        pytest.param(3, "2", [], [1], id="more-than-advertised"),
    ])
    def test_pr_files_count_must_match_the_advertised_total(self, received, total, next_page, requested):
        repo_api = self._repo_api([])
        files = [{"filename": f"file-{i}.py"} for i in range(received)]
        headers = {"X-Total-Count": total}
        repo_api.api_client.call_api.side_effect = [
            self._headed_page(files, headers), self._headed_page(next_page, headers),
        ]

        with pytest.raises(ValueError):
            repo_api.get_change_file_pull_request("owner", "repo", 7)
        assert self._requested_pages(repo_api) == requested

    @pytest.mark.parametrize("bad_entry", [{}, {"filename": 42}])
    def test_malformed_entry_is_rejected_even_when_the_total_matches(self, bad_entry):
        repo_api = self._repo_api([])
        repo_api.api_client.call_api.side_effect = [
            self._headed_page([{"filename": "a.py"}, bad_entry], {"X-Total-Count": "2"}),
        ]

        with pytest.raises(ValueError, match="changed-file entry"):
            repo_api.get_change_file_pull_request("owner", "repo", 7)
        assert self._requested_pages(repo_api) == [1]

    @pytest.mark.parametrize("headers", [{}, {"X-Total-Count": "many"}, {"X-Total-Count": "-1"}])
    def test_unusable_total_header_falls_back_to_the_empty_page(self, headers):
        repo_api = self._repo_api([])
        repo_api.api_client.call_api.side_effect = [
            self._headed_page([{"filename": "a.py"}], headers), self._headed_page([], headers),
        ]

        assert repo_api.get_change_file_pull_request("owner", "repo", 7) == [{"filename": "a.py"}]
        assert self._requested_pages(repo_api) == [1, 2]


class TestGiteaChangedFileInventory:
    @staticmethod
    def _provider(responses):
        from pr_agent.git_providers.gitea_provider import RepoApi

        repo_api = RepoApi(MagicMock())
        repo_api.api_client.call_api.side_effect = responses
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.repo_api = repo_api
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 7
        provider.git_files = None
        return provider, repo_api

    def test_complete_inventory_is_shared_by_all_consumers_and_cached(self):
        provider, api = self._provider([
            _page([{"filename": "a.py"}]), _page([{"filename": "b.py"}]), _page([]),
        ])
        assert provider.get_num_of_files() == 2
        assert provider.get_files() == ["a.py", "b.py"]
        assert provider.get_pr_file_paths() == ["a.py", "b.py"]
        assert provider._get_changed_files() == [{"filename": "a.py"}, {"filename": "b.py"}]
        assert api.api_client.call_api.call_count == 3

    def test_valid_empty_inventory_is_cached(self):
        provider, api = self._provider([_page([])])
        assert provider.get_files() == []
        assert provider.get_num_of_files() == 0
        assert api.api_client.call_api.call_count == 1

    def test_first_page_failure_does_not_cache_empty_inventory(self):
        provider, api = self._provider([ApiException(status=502), _page([])])
        provider.diff_files = None
        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.git_files is None
        assert provider.get_num_of_files() == 0
        assert api.api_client.call_api.call_count == 2

    @pytest.mark.parametrize("failed_page", [ApiException(status=502), _raw_page(b"not json"),
                                            _page({"message": "failure"}), _page([{}])])
    def test_failure_is_not_cached_and_same_instance_can_recover(self, failed_page):
        provider, api = self._provider([_page([{"filename": "a.py"}]), failed_page,
                                        _page([{"filename": "b.py"}]), _page([])])
        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_files()
        assert provider.git_files is None
        assert provider.get_files() == ["b.py"]
        assert provider.get_num_of_files() == 1
        assert api.api_client.call_api.call_count == 4

    def test_process_control_exception_is_not_translated(self):
        provider, _ = self._provider([KeyboardInterrupt()])
        with pytest.raises(KeyboardInterrupt):
            provider.get_files()
        assert provider.git_files is None


class TestBaseUrlHtmlIsResolvedOnFirstUse:
    """apply_repo_settings builds the provider before it merges the repo's .pr_agent.toml,
    so a user-facing URL fixed in the constructor would ignore a repo-level web_url."""

    @staticmethod
    def _settings(values):
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: values.get(k, d)
        return settings

    @staticmethod
    def _provider():
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.logger = MagicMock()
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 4
        provider.base_url = "http://forgejo:3000"
        provider.pr = MagicMock(html_url="http://forgejo:3000/owner/repo/pulls/4")
        provider.get_pr_branch = MagicMock(return_value="feature")
        return provider

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_the_constructor_leaves_the_url_unresolved(self, mock_get_settings, _):
        mock_get_settings.return_value = self._settings({"GITEA.PERSONAL_ACCESS_TOKEN": "token"})

        provider = GiteaProvider("https://gitea.example.com/repository")

        assert provider._base_url_html is None

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_a_web_url_merged_after_construction_is_honoured(self, mock_get_settings):
        values = {"GITEA.WEB_URL": ""}
        mock_get_settings.return_value = self._settings(values)
        provider = self._provider()
        # The repo's .pr_agent.toml lands after the provider exists and before any link is built.
        values["GITEA.WEB_URL"] = "https://git.example.com"

        link = provider.get_line_link("src/app.py", 7)

        assert link == "https://git.example.com/owner/repo/src/branch/feature/src/app.py#L7"
        assert provider.get_pr_url() == "https://git.example.com/owner/repo/pulls/4"

    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_the_url_is_resolved_once(self, mock_get_settings):
        values = {"GITEA.WEB_URL": "https://git.example.com"}
        mock_get_settings.return_value = self._settings(values)
        provider = self._provider()

        first = provider.base_url_html
        values["GITEA.WEB_URL"] = "https://changed.example.com"

        assert provider.base_url_html == first == "https://git.example.com"

    def test_an_assigned_url_is_used_as_is(self):
        provider = self._provider()

        provider.base_url_html = "https://assigned.example.com"

        assert provider.base_url_html == "https://assigned.example.com"


class TestGiteaRepoIgnoreRules:
    """Regression for #2620: repository-level [ignore] rules from .pr_agent.toml
    are merged into settings AFTER GiteaProvider is constructed. The filter runs inside
    get_diff_files(), at diff time, when the merged repo settings are in effect.
    """

    GITEA_SETTINGS = {
        "GITEA.URL": "https://gitea.example.com",
        "GITEA.PERSONAL_ACCESS_TOKEN": "test-token",
        "GITEA.REPO_SETTING": None,
        "GITEA.SKIP_SSL_VERIFICATION": False,
        "GITEA.SSL_CA_CERT": None,
    }

    FILES = [
        {"filename": "generated/client.py", "additions": 10, "deletions": 0, "status": "added"},
        {"filename": "api/schema.d.ts", "additions": 5, "deletions": 0, "status": "modified"},
        {"filename": "src/application.py", "additions": 3, "deletions": 1, "status": "modified"},
    ]

    def _build_provider(self, mock_repo_api_cls, mock_get_settings, mock_api_client_cls):
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: self.GITEA_SETTINGS.get(k, d)
        mock_get_settings.return_value = settings

        repo_api = mock_repo_api_cls.return_value
        pr = SimpleNamespace(
            head=SimpleNamespace(sha="head-sha"),
            base=SimpleNamespace(sha="base-sha", ref="main"),
        )
        repo_api.get_pull_request.return_value = pr
        repo_api.get_change_file_pull_request.return_value = self.FILES
        repo_api.get_file_content.return_value = "file content"
        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/generated/client.py b/generated/client.py\n"
            "new file mode 100644\n"
            "@@ -0,0 +1,10 @@\n" + "+new\n" * 10 +
            "diff --git a/api/schema.d.ts b/api/schema.d.ts\n"
            "@@ -0,0 +1,5 @@\n" + "+new\n" * 5 +
            "diff --git a/src/application.py b/src/application.py\n"
            "@@ -1 +1,3 @@\n-old\n+new\n+new\n+new\n"
        )
        repo_api.get_pr_commits.return_value = [{"sha": "head-sha"}]

        from pr_agent.git_providers.gitea_provider import GiteaProvider

        provider = GiteaProvider("https://gitea.example.com/owner/repo/pulls/1")
        repo_api.get_change_file_pull_request.assert_not_called()
        return provider

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_repo_ignore_globs_exclude_files_at_diff_time(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        """Construct the provider with NO ignore rules (as happens before
        apply_repo_settings merges the repo .pr_agent.toml), then merge the
        repo's [ignore] rules into the request settings and confirm
        get_diff_files() drops the matching files."""
        provider = self._build_provider(mock_repo_api_cls, mock_get_settings, mock_api_client_cls)
        raw_files = self.FILES + [
            {"filename": "pnpm-lock.yaml", "additions": 1, "deletions": 1, "status": "modified"},
        ]
        mock_repo_api_cls.return_value.get_change_file_pull_request.return_value = raw_files

        with request_cycle_context({}):
            context["settings"] = copy.deepcopy(global_settings)
            context["settings"].ignore.glob = ["generated/**", "api/schema.d.ts"]
            context["settings"].ignore.regex = []

            diff_files = provider.get_diff_files()
            names = [f.filename for f in diff_files]
            assert provider.get_filtered_diff_file_names() == ["pnpm-lock.yaml"]

            assert "src/application.py" in names
            assert "generated/client.py" not in names, \
                "repo-level glob 'generated/**' must exclude generated/client.py"
            assert "api/schema.d.ts" not in names, \
                "repo-level glob 'api/schema.d.ts' must exclude api/schema.d.ts"
            assert provider.get_num_of_files() == 4
            assert provider.get_files() == [file["filename"] for file in raw_files]
            assert provider.get_pr_file_paths() == provider.get_files()
            mock_repo_api_cls.return_value.get_change_file_pull_request.assert_called_once()

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_no_ignore_rules_keeps_all_files(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        provider = self._build_provider(mock_repo_api_cls, mock_get_settings, mock_api_client_cls)

        with request_cycle_context({}):
            context["settings"] = copy.deepcopy(global_settings)
            context["settings"].ignore.glob = []
            context["settings"].ignore.regex = []

            names = [f.filename for f in provider.get_diff_files()]
            assert sorted(names) == ["api/schema.d.ts", "generated/client.py", "src/application.py"]

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_large_pr_skips_unused_head_content_fetches(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        provider = self._build_provider(mock_repo_api_cls, mock_get_settings, mock_api_client_cls)
        repo_api = mock_repo_api_cls.return_value

        with request_cycle_context({}), patch(
            "pr_agent.git_providers.gitea_provider.MAX_FILES_ALLOWED_FULL", 2
        ):
            context["settings"] = copy.deepcopy(global_settings)
            context["settings"].ignore.glob = []
            context["settings"].ignore.regex = []

            diff_files = provider.get_diff_files()

        head_calls = [
            call.kwargs["filepath"]
            for call in repo_api.get_file_content.call_args_list
            if call.kwargs.get("commit_sha") == "head-sha"
        ]
        assert head_calls == ["generated/client.py"]
        assert [file.head_file for file in diff_files] == ["file content", "", ""]


class TestGiteaCommitMessages:
    """Commit messages must stay separable.

    ``get_commit_messages`` feeds seven commands. Gitea previously joined the list with
    ``""``, so two commits reached the prompt as one fused run of text. GitHub
    (``github_provider.py:1879``) and GitLab (``gitlab_provider.py:2286``) both
    number each message and join with newlines, and that is the format Gitea
    should produce too.
    """

    @staticmethod
    def _commit_messages(messages, max_commits_tokens=500):
        provider = GiteaProvider.__new__(GiteaProvider)
        provider.owner = "owner"
        provider.repo = "repo"
        provider.pr_number = 1
        provider.sha = "head-sha"
        provider.logger = MagicMock()
        provider.repo_api = MagicMock()
        provider.repo_api.get_pr_commits.return_value = [
            {"commit": {"message": message}} for message in messages
        ]
        provider._set_pr_commits()

        settings = MagicMock()
        settings.get.return_value = max_commits_tokens
        with patch("pr_agent.git_providers.gitea_provider.get_settings", return_value=settings):
            return provider.get_commit_messages()

    def test_consecutive_commits_are_not_fused_together(self):
        result = self._commit_messages(["Fix the parser", "Handle the edge case"])

        assert "parserHandle" not in result
        assert result == "1. Fix the parser\n2. Handle the edge case"

    def test_single_commit_is_numbered(self):
        assert self._commit_messages(["Only commit"]) == "1. Only commit"

    def test_three_commits_stay_on_their_own_lines(self):
        result = self._commit_messages(["alpha", "beta", "gamma"])

        assert result.splitlines() == ["1. alpha", "2. beta", "3. gamma"]

    def test_multiline_messages_keep_their_own_body(self):
        result = self._commit_messages(["subject\n\nbody line", "second"])

        assert result == "1. subject\n\nbody line\n2. second"

    def test_format_matches_github_and_gitlab(self):
        messages = ["first", "second", "third"]
        expected = "\n".join(f"{i + 1}. {m}" for i, m in enumerate(messages))

        assert self._commit_messages(messages) == expected

    def test_no_commits_returns_empty_string(self):
        assert self._commit_messages([]) == ""

    def test_messages_share_the_head_commit_snapshot_without_another_request(self):
        provider = TestGiteaProviderPRCommits._provider([
            {"sha": "head-sha", "commit": {"message": "new"}},
            {"sha": "older-sha", "commit": {"message": "old"}},
        ])
        provider._set_pr_commits()
        provider.repo_api.get_pr_commits.return_value = [
            {"sha": "later-sha", "commit": {"message": "later push"}},
        ]

        assert [commit.sha for commit in provider.pr_commits] == ["older-sha", "head-sha"]
        assert provider.last_commit.sha == "head-sha"
        assert provider.get_commit_messages() == "1. new\n2. old"
        provider.repo_api.get_pr_commits.side_effect = AssertionError("Unexpected second read")
        assert provider.get_commit_messages() == "1. new\n2. old"
        provider.repo_api.get_pr_commits.assert_called_once_with(
            owner="owner", repo="repo", pr_number=123
        )

    def test_malformed_and_blank_messages_do_not_drop_valid_neighbors(self):
        provider = TestGiteaProviderPRCommits._provider([
            {"commit": {"message": " new\n\nbody "}},
            {"commit": None},
            {"commit": []},
            {"commit": {"message": None}},
            {"commit": {"message": 42}},
            {"commit": {"message": " \n\t"}},
            {},
            {"commit": {"message": "old"}},
        ])
        provider._set_pr_commits()

        assert provider.get_commit_messages() == "1.  new\n\nbody \n2. old"

    @pytest.mark.parametrize("error", [ApiException(status=500), RuntimeError("network failed")])
    def test_initial_wrapper_failure_keeps_empty_context_and_head_fallback(self, error):
        from pr_agent.git_providers.gitea_provider import RepoApi

        provider = TestGiteaProviderPRCommits._provider([])
        provider.repo_api = RepoApi(MagicMock())
        provider.repo_api.api_client.call_api.side_effect = error
        provider._set_pr_commits()

        assert provider.pr_commits == []
        assert provider.last_commit.sha == "head-sha"
        assert provider.get_commit_messages() == ""
        assert provider.repo_api.api_client.call_api.call_count == 1

    def test_token_budget_is_applied_once_to_the_joined_messages(self):
        with patch("pr_agent.git_providers.gitea_provider.clip_tokens", return_value="clipped") as clip:
            assert self._commit_messages(["new", "old"], max_commits_tokens=50) == "clipped"

        clip.assert_called_once_with("1. new\n2. old", 50)

    def test_token_budget_still_truncates(self):
        long_message = "x" * 5000
        result = self._commit_messages([long_message], max_commits_tokens=50)

        assert result
        assert len(result) < len(long_message)


def _gitea_provider_with_temp_comments(count: int) -> GiteaProvider:
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.repo_api = MagicMock()
    provider.owner = "owner"
    provider.repo = "repo"
    provider.logger = MagicMock()
    provider.comments_list = [
        {"comment_id": i, "comment": f"working {i}", "is_temporary": True}
        for i in range(1, count + 1)
    ]
    return provider


def test_remove_initial_comment_deletes_every_temporary_comment():
    provider = _gitea_provider_with_temp_comments(4)

    provider.remove_initial_comment()

    deleted = [
        call.kwargs["comment_id"]
        for call in provider.repo_api.remove_comment.call_args_list
    ]
    assert deleted == [1, 2, 3, 4]
    assert provider.comments_list == []


def test_remove_initial_comment_keeps_non_temporary_comments():
    provider = _gitea_provider_with_temp_comments(2)
    permanent = {"comment_id": 99, "comment": "final review", "is_temporary": False}
    provider.comments_list.insert(0, permanent)

    provider.remove_initial_comment()

    assert provider.comments_list == [permanent]


def test_remove_initial_comment_continues_after_a_failing_comment():
    provider = _gitea_provider_with_temp_comments(3)
    provider.repo_api.remove_comment.side_effect = [
        ApiException(status=500, reason="boom"),
        None,
        None,
    ]

    provider.remove_initial_comment()

    deleted = [
        call.kwargs["comment_id"]
        for call in provider.repo_api.remove_comment.call_args_list
    ]
    assert deleted == [1, 2, 3]
    # The comment that failed to delete is kept so a later retry can clean it up.
    assert [c["comment_id"] for c in provider.comments_list] == [1]


class TestGiteaAddedFileBaseFetch:
    """Skip the base-content fetch for added files, which cannot exist at base_sha.

    Fetching one there costs a request per added file and logs an error from
    RepoApi.get_file_content. GithubProvider.get_diff_files() already guards this case
    with `if avoid_load or file.status == "added"`.
    """

    GITEA_SETTINGS = {
        "GITEA.URL": "https://gitea.example.com",
        "GITEA.PERSONAL_ACCESS_TOKEN": "test-token",
        "GITEA.REPO_SETTING": None,
        "GITEA.SKIP_SSL_VERIFICATION": False,
        "GITEA.SSL_CA_CERT": None,
    }

    def _provider(self, files, mock_get_settings, mock_repo_api_cls, **pr_fields):
        settings = MagicMock()
        settings.get.side_effect = lambda k, d=None: self.GITEA_SETTINGS.get(k, d)
        mock_get_settings.return_value = settings

        repo_api = mock_repo_api_cls.return_value
        repo_api.get_pull_request.return_value = SimpleNamespace(
            head=SimpleNamespace(sha="head-sha"),
            base=SimpleNamespace(sha="base-sha", ref="main"),
            **pr_fields,
        )
        repo_api.get_change_file_pull_request.return_value = files
        repo_api.get_file_content.return_value = "file content"
        repo_api.get_pr_commits.return_value = [{"sha": "head-sha"}]

        def raw_file_diff(file):
            additions = file.get("additions", 1)
            deletions = file.get("deletions", 1)
            old_range = "-1" if deletions == 1 else f"-1,{deletions}"
            new_range = "+1" if additions == 1 else f"+1,{additions}"
            status = file.get("status", "modified")
            metadata = {
                "added": "new file mode 100644\n",
                "deleted": "deleted file mode 100644\n",
                "removed": "deleted file mode 100644\n",
                "renamed": (
                    f"rename from {file.get('previous_filename', file['filename'])}\n"
                    f"rename to {file['filename']}\n"
                ),
            }.get(status, "")
            return (f"diff --git a/{file['filename']} b/{file['filename']}\n"
                    + metadata
                    + f"@@ {old_range} {new_range} @@\n"
                    + "-old\n" * deletions + "+new\n" * additions)

        repo_api.get_pull_request_diff.return_value = "".join(raw_file_diff(file) for file in files)

        provider = GiteaProvider("https://gitea.example.com/owner/repo/pulls/1")
        provider.diff_files = None
        return provider, repo_api

    @pytest.mark.parametrize("changed", ["head", "base_fallback", "merge_base", "unavailable", "malformed"])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_raw_diff_revision_must_match_file_content_snapshot(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, changed
    ):
        files = [{"filename": "src/app.py", "additions": 1, "deletions": 1, "status": "modified"}]
        merge_base = "" if changed == "base_fallback" else "merge-base"
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls, merge_base=merge_base)
        refreshed = SimpleNamespace(
            head=SimpleNamespace(sha="next-head" if changed == "head" else "head-sha"),
            base=SimpleNamespace(sha="next-base" if changed == "base_fallback" else "base-sha", ref="main"),
            merge_base="next-merge-base" if changed == "merge_base" else merge_base,
        )
        repo_api.get_pull_request.return_value = None if changed == "malformed" else refreshed
        if changed == "unavailable":
            repo_api.get_pull_request.side_effect = ApiException(status=503)

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()

        repo_api.get_pull_request_diff.assert_called_once()
        repo_api.get_file_content.assert_not_called()
        assert provider.diff_files is None
        assert provider.file_diffs is None
        assert provider.git_files is None
        assert provider.file_contents == {}

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_target_change_with_identical_diff_revisions_remains_reviewable(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [{"filename": "src/app.py", "additions": 1, "deletions": 1, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls, merge_base="merge-base")
        repo_api.get_pull_request.return_value = SimpleNamespace(
            head=SimpleNamespace(sha="head-sha"),
            base=SimpleNamespace(sha="next-target-tip", ref="release"),
            merge_base="merge-base",
        )

        diff_files = provider.get_diff_files()

        assert [file.filename for file in diff_files] == ["src/app.py"]
        assert provider.get_diff_files() is diff_files
        assert repo_api.get_pull_request.call_count == 2  # Constructor and one raw-diff verification.
        repo_api.get_file_content.assert_any_call(
            owner="owner", repo="repo", commit_sha="merge-base", filepath="src/app.py", propagate_errors=True,
        )

    @pytest.mark.parametrize(("status", "head", "base", "merge_base", "expected_refs", "blocked"), [
        ("modified", "head-sha", "", "", ["head-sha"], True),
        ("deleted", "", "", "", [], True),
        ("deleted", "", "base-sha", "", ["base-sha"], False),
        ("modified", "head-sha", "", "merge-base", ["head-sha", "merge-base"], False),
        ("added", "head-sha", "", "", ["head-sha"], False),
    ])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_diff_content_never_reads_an_unpinned_base_revision(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls,
        status, head, base, merge_base, expected_refs, blocked,
    ):
        files = [{"filename": "src/app.py", "additions": 1, "deletions": 1, "status": status}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls, merge_base=merge_base)
        provider.sha = provider.pr.head.sha = head
        provider.base_sha = provider.pr.base.sha = base
        client = MagicMock()
        client.call_api.side_effect = lambda *_args, **_kwargs: SimpleNamespace(data=BytesIO(b"file content"))
        # Keep the real raw-file wrapper: an empty revision would omit the ref query
        # and let Gitea read its default branch instead of the reviewed base.
        repo_api.get_file_content.side_effect = RepoApi(client).get_file_content

        if blocked:
            # Upstream #4865 leaves an unreadable file in the result without inventing a patch.
            unreadable = provider.get_diff_files()
            assert len(unreadable) == 1
            assert unreadable[0].content_fetch_failed is True
            assert unreadable[0].patch == ""
        else:
            assert len(provider.get_diff_files()) == 1

        actual_refs = [dict(call.kwargs["query_params"]).get("ref") for call in client.call_api.call_args_list]
        assert actual_refs == expected_refs

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_raw_diff_is_fetched_only_when_diff_files_are_needed(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [
            {"filename": "uv.lock", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "assets/app.min.js", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "src/app.py", "additions": 1, "deletions": 1, "status": "modified"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)

        repo_api.get_pull_request_diff.assert_not_called()
        repo_api.get_pr_commits.assert_not_called()
        assert provider.get_files() == [file["filename"] for file in files]
        repo_api.get_pull_request_diff.assert_not_called()
        repo_api.get_pr_commits.assert_not_called()

        diff_files = provider.get_diff_files()
        assert [file.filename for file in diff_files] == ["src/app.py"]
        assert provider.filtered_diff_file_names == ["uv.lock", "assets/app.min.js"]
        assert diff_files[0].patch.splitlines() == ["@@ -1 +1 @@", "-old", "+new"]
        assert diff_files[0].head_file == diff_files[0].base_file == "file content"
        assert diff_files[0].num_plus_lines == diff_files[0].num_minus_lines == 1
        assert diff_files[0].edit_type == EDIT_TYPE.MODIFIED
        assert provider.get_diff_files() is diff_files
        repo_api.get_change_file_pull_request.assert_called_once()
        repo_api.get_pull_request_diff.assert_called_once_with(owner="owner", repo="repo", pr_number=1)
        repo_api.get_pr_commits.assert_not_called()

        repo_api.get_pr_commits.return_value = [{
            "sha": "head-sha", "html_url": "https://gitea.example.com/commit/head-sha",
            "commit": {"message": "Fix bug"},
        }]
        assert "Fix bug" in provider.get_commit_messages()
        assert provider.get_latest_commit_url() == "https://gitea.example.com/commit/head-sha"
        repo_api.get_pr_commits.assert_called_once_with(owner="owner", repo="repo", pr_number=1)

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_truncated_nonempty_raw_diff_rejects_missing_changed_file(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [
            {"filename": "src/a.py", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "src/b.py", "additions": 1, "deletions": 1, "status": "modified"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/src/a.py b/src/a.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
        )

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.file_diffs is None
        assert provider.git_files is None
        assert provider.diff_files is None

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_new_raw_diff_path_rejects_stale_cached_inventory(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        a_file = {"filename": "a.py", "additions": 1, "deletions": 1, "status": "modified"}
        b_file = {"filename": "b.py", "additions": 1, "deletions": 1, "status": "modified"}
        provider, repo_api = self._provider([a_file], mock_get_settings, mock_repo_api_cls)
        assert provider.get_files() == ["a.py"]
        a_diff = "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
        b_diff = "diff --git a/b.py b/b.py\n@@ -1 +1 @@\n-old\n+new\n"
        repo_api.get_pull_request_diff.return_value = a_diff + b_diff

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.file_diffs is None
        assert provider.git_files is None
        assert provider.diff_files is None
        assert provider.file_contents == {}

        repo_api.get_change_file_pull_request.return_value = [a_file, b_file]
        assert [file.filename for file in provider.get_diff_files()] == ["a.py", "b.py"]
        assert repo_api.get_pull_request_diff.call_count == 2

    @pytest.mark.parametrize("raw_diff", [
        "diff --git a/app.py b/app.py\n@@ -1 +1 @@\n-old\n",
        "diff --git a/app.py b/app.py\n",
        "diff --git a/app.py b/app.py\n@@ -1 +1 @@\n-old\n+new\n",
    ], ids=["truncated-last-hunk", "header-only", "missing-final-hunk"])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_truncated_last_file_rejects_and_retries(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, raw_diff
    ):
        files = [{"filename": "app.py", "additions": 2, "deletions": 2, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        repo_api.get_pull_request_diff.return_value = raw_diff

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.file_diffs is None
        assert provider.git_files is None
        assert provider.diff_files is None

        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/app.py b/app.py\n@@ -1,2 +1,2 @@\n-old\n-old\n+new\n+new\n"
        )
        assert len(provider.get_diff_files()) == 1
        assert repo_api.get_pull_request_diff.call_count == 2

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_midline_truncation_with_matching_line_counts_retries(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [{"filename": "app.py", "additions": 1, "deletions": 1, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        raw_diff = "diff --git a/app.py b/app.py\n@@ -1 +1 @@\n-old\n+new_value = 1"
        repo_api.get_pull_request_diff.return_value = raw_diff

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.file_diffs is None

        repo_api.get_pull_request_diff.return_value = raw_diff + "2345\n"
        assert provider.get_diff_files()[0].patch.endswith("+new_value = 12345\n")

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_file_to_symlink_preserves_both_same_path_sections(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [
            {"filename": "config.py", "additions": 0, "deletions": 1, "status": "deleted"},
            {"filename": "config.py", "additions": 1, "deletions": 0, "status": "added"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        deleted_section = (
            "diff --git a/config.py b/config.py\n"
            "deleted file mode 100644\n--- a/config.py\n+++ /dev/null\n"
            "@@ -1 +0,0 @@\n-print('original')\n"
        )
        added_section = (
            "diff --git a/config.py b/config.py\n"
            "new file mode 120000\n--- /dev/null\n+++ b/config.py\n"
            "@@ -0,0 +1 @@\n+old-config.py\n\\ No newline at end of file\n"
        )
        repo_api.get_pull_request_diff.return_value = deleted_section + added_section

        diff_files = provider.get_diff_files()
        assert [f.edit_type for f in diff_files] == [EDIT_TYPE.DELETED, EDIT_TYPE.ADDED]
        assert [(f.num_plus_lines, f.num_minus_lines) for f in diff_files] == [(0, 1), (1, 0)]
        assert diff_files[0].patch.startswith("@@ -1 +0,0 @@\n-print")
        assert diff_files[1].patch.endswith("\\ No newline at end of file\n")

        # Reject an incomplete raw diff even when its remaining section is valid.
        provider.diff_files = None
        provider.file_diffs = None
        repo_api.get_pull_request_diff.return_value = added_section
        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_single_file_change_type_must_match_raw_diff(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [{"filename": "new.py", "additions": 1, "deletions": 0, "status": "added"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        raw_diff = "diff --git a/new.py b/new.py\n"
        hunk = "@@ -0,0 +1 @@\n+hello\n"
        repo_api.get_pull_request_diff.return_value = raw_diff + hunk

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.file_diffs is None

        repo_api.get_pull_request_diff.return_value = raw_diff + "new file mode 100644\n" + hunk
        assert provider.get_diff_files()[0].edit_type == EDIT_TYPE.ADDED

    @pytest.mark.parametrize("metadata", [
        "old mode 100644\nnew mode 100755\n",
        "Binary files a/app.py and b/app.py differ\n",
    ])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_metadata_only_diff_with_zero_changes_remains_valid(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, metadata
    ):
        files = [{"filename": "app.py", "additions": 0, "deletions": 0, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        repo_api.get_pull_request_diff.return_value = "diff --git a/app.py b/app.py\n" + metadata

        assert provider.get_diff_files()[0].patch == ""

        # A zero-line inventory must not make a truncated, header-only section valid.
        provider.diff_files = None
        provider.file_diffs = None
        repo_api.get_pull_request_diff.return_value = "diff --git a/app.py b/app.py\n"
        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()

        repo_api.get_pull_request_diff.return_value = "diff --git a/app.py b/app.py\n" + metadata
        assert provider.get_diff_files()[0].patch == ""

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_truncated_metadata_only_diff_rejects_and_retries(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [{"filename": "app.py", "additions": 0, "deletions": 0, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        raw_diff = "diff --git a/app.py b/app.py\nold mode 100644\nnew mode 1007"
        repo_api.get_pull_request_diff.return_value = raw_diff

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()
        assert provider.file_diffs is None
        assert provider.git_files is None

        repo_api.get_pull_request_diff.return_value = raw_diff + "55\n"
        assert provider.get_diff_files()[0].patch == ""

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_added_file_does_not_fetch_base_content(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [
            {"filename": "added.py", "additions": 3, "deletions": 0, "status": "added"},
            {"filename": "changed.py", "additions": 1, "deletions": 1, "status": "modified"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)

        diff_files = provider.get_diff_files()

        # Only the modified file is read at the base revision; the added one is skipped.
        base_reads = [
            call.kwargs["filepath"]
            for call in repo_api.get_file_content.call_args_list
            if call.kwargs.get("commit_sha") == "base-sha"
        ]
        assert base_reads == ["changed.py"]
        assert [f.filename for f in diff_files] == ["added.py", "changed.py"]
        assert diff_files[0].base_file == ""
        assert diff_files[1].base_file == "file content"

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_all_nonreviewable_files_skip_raw_diff_and_cache_empty_result(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [
            {"filename": "uv.lock", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "assets/app.min.js", "additions": 1, "deletions": 1, "status": "modified"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)

        diff_files = provider.get_diff_files()

        assert diff_files == []
        assert provider.filtered_diff_file_names == ["uv.lock", "assets/app.min.js"]
        repo_api.get_pull_request_diff.assert_not_called()
        repo_api.get_file_content.assert_not_called()
        assert provider.get_diff_files() is diff_files
        repo_api.get_change_file_pull_request.assert_called_once()
        repo_api.get_pull_request_diff.assert_not_called()
        repo_api.get_file_content.assert_not_called()

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_raw_diff_failure_does_not_return_partial_review(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [
            {"filename": name, "additions": 1, "deletions": 1, "status": "modified"}
            for name in ["src/first.py", "src/second.py"]
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        provider.file_diffs = None
        repo_api.get_pull_request_diff.side_effect = RuntimeError("diff unavailable")

        with pytest.raises(IncompleteGiteaPullRequestFilesError):
            provider.get_diff_files()

        assert provider.file_diffs is None
        assert provider.git_files is None
        assert provider.diff_files is None
        repo_api.get_change_file_pull_request.assert_called_once()
        repo_api.get_pull_request_diff.assert_called_once_with(owner="owner", repo="repo", pr_number=1)

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_added_file_edit_type_is_unchanged(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [{"filename": "added.py", "additions": 3, "deletions": 0, "status": "added"}]
        provider, _ = self._provider(files, mock_get_settings, mock_repo_api_cls)

        diff_files = provider.get_diff_files()

        assert diff_files[0].edit_type == EDIT_TYPE.ADDED

    @pytest.mark.parametrize("status", ["removed", "deleted"])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_cold_deleted_files_skip_head_content(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, status
    ):
        files = [{"filename": "gone.py", "additions": 0, "deletions": 2, "status": status}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        patch_text = "@@ -1,2 +0,0 @@\n-old\n-content\n"
        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n" + patch_text
        )
        repo_api.get_file_content.side_effect = lambda **kwargs: (
            "old\ncontent\n" if kwargs["commit_sha"] == "base-sha" else ""
        )

        diff_files = provider.get_diff_files()

        assert [(call.kwargs["filepath"], call.kwargs["commit_sha"])
                for call in repo_api.get_file_content.call_args_list] == [("gone.py", "base-sha")]
        assert len(diff_files) == 1
        file = diff_files[0]
        assert file.filename == "gone.py"
        assert file.old_filename is None
        assert file.base_file == "old\ncontent\n"
        assert file.head_file == ""
        assert file.patch == patch_text
        assert file.num_plus_lines == 0
        assert file.num_minus_lines == 2
        assert file.edit_type == EDIT_TYPE.DELETED
        assert provider.file_contents == {"gone.py": ""}
        assert provider.get_diff_files() is diff_files
        assert repo_api.get_file_content.call_count == 1

    @pytest.mark.parametrize("cached_content", ["", "cached head content"])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_deleted_files_preserve_warm_head_content(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, cached_content
    ):
        files = [{"filename": "gone.py", "additions": 0, "deletions": 1, "status": "deleted"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        patch_text = "@@ -1 +0,0 @@\n-old\n"
        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n" + patch_text
        )
        provider.file_contents["gone.py"] = cached_content
        repo_api.get_file_content.return_value = "old\n"

        file = provider.get_diff_files()[0]

        repo_api.get_file_content.assert_called_once_with(
            owner="owner", repo="repo", commit_sha="base-sha", filepath="gone.py",
            propagate_errors=True,
        )
        assert file.head_file == cached_content
        assert provider.file_contents == {"gone.py": cached_content}
        assert file.base_file == "old\n"
        assert file.patch == patch_text
        assert file.num_plus_lines == 0
        assert file.num_minus_lines == 1
        assert file.edit_type == EDIT_TYPE.DELETED

    @pytest.mark.parametrize("active_incremental", [False, True])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_deleted_head_reads_follow_effective_incremental_scope(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, active_incremental
    ):
        files = [{"filename": "gone.py", "additions": 0, "deletions": 1, "status": "removed"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        provider.incremental.is_incremental = True
        provider.unreviewed_files_map = {"gone.py": "previous patch"} if active_incremental else {}
        provider.last_commit = SimpleNamespace(sha="latest-sha")
        patch_text = "@@ -1 +0,0 @@\n-old\n"
        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n" + patch_text
        )
        repo_api.get_file_content.side_effect = lambda **kwargs: kwargs["commit_sha"]

        file = provider.get_diff_files()[0]

        expected_refs = ["head-sha", "latest-sha"] if active_incremental else ["base-sha"]
        assert [(call.kwargs["filepath"], call.kwargs["commit_sha"])
                for call in repo_api.get_file_content.call_args_list] == [
                    ("gone.py", ref) for ref in expected_refs
                ]
        expected_head = "head-sha" if active_incremental else ""
        assert file.head_file == expected_head
        assert provider.file_contents == {"gone.py": expected_head}
        assert file.base_file == ("latest-sha" if active_incremental else "base-sha")
        assert file.patch == patch_text
        assert provider.unreviewed_files_map == ({"gone.py": patch_text} if active_incremental else {})

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_deleted_file_without_head_sha_leaves_cache_empty(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        files = [{"filename": "gone.py", "additions": 0, "deletions": 1, "status": "deleted"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        provider.sha = ""
        provider.pr.head.sha = ""

        file = provider.get_diff_files()[0]

        repo_api.get_file_content.assert_called_once_with(
            owner="owner", repo="repo", commit_sha="base-sha", filepath="gone.py",
            propagate_errors=True,
        )
        assert file.head_file == ""
        assert provider.file_contents == {}

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_only_added_files_skip_the_base_fetch(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        """Fetch base content for deleted and renamed files, but not added files."""
        files = [
            {"filename": "gone.py", "additions": 0, "deletions": 3, "status": "deleted"},
            {"filename": "renamed.py", "previous_filename": "original.py",
             "additions": 1, "deletions": 1, "status": "renamed"},
            {"filename": "changed.py", "additions": 1, "deletions": 1, "status": "modified"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        repo_api.get_file_content.side_effect = lambda **kwargs: (
            f"{kwargs['commit_sha']}:{kwargs['filepath']}"
        )

        diff_files = provider.get_diff_files()

        base_reads = sorted(
            call.kwargs["filepath"]
            for call in repo_api.get_file_content.call_args_list
            if call.kwargs.get("commit_sha") == "base-sha"
        )
        assert base_reads == ["changed.py", "gone.py", "original.py"]
        assert [f.edit_type for f in diff_files] == [
            EDIT_TYPE.DELETED, EDIT_TYPE.RENAMED, EDIT_TYPE.MODIFIED,
        ]
        assert diff_files[1].filename == "renamed.py"
        assert diff_files[1].old_filename == "original.py"
        assert diff_files[1].base_file == "base-sha:original.py"
        assert diff_files[1].head_file == "head-sha:renamed.py"

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_file_without_status_still_fetches_base_content(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        # file.get("status", "") defaults to "", which is not in the skip set.
        files = [{"filename": "mystery.py", "additions": 1, "deletions": 1}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)

        diff_files = provider.get_diff_files()

        base_reads = [
            call.kwargs["filepath"]
            for call in repo_api.get_file_content.call_args_list
            if call.kwargs.get("commit_sha") == "base-sha"
        ]
        assert base_reads == ["mystery.py"]
        assert diff_files[0].edit_type == EDIT_TYPE.UNKNOWN

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_base_content_is_read_at_the_merge_base(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        """Gitea diffs a PR from its merge base; base.sha is the current tip of the target branch."""
        files = [
            {"filename": "changed.py", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "renamed.py", "previous_filename": "original.py",
             "additions": 1, "deletions": 1, "status": "renamed"},
            {"filename": "gone.py", "additions": 0, "deletions": 1, "status": "deleted"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls,
                                            merge_base="merge-base-sha")
        repo_api.get_file_content.side_effect = lambda **kwargs: (
            f"{kwargs['commit_sha']}:{kwargs['filepath']}"
        )

        diff_files = provider.get_diff_files()

        assert [(f.base_file, f.head_file) for f in diff_files] == [
            ("merge-base-sha:changed.py", "head-sha:changed.py"),
            ("merge-base-sha:original.py", "head-sha:renamed.py"),
            ("merge-base-sha:gone.py", ""),
        ]
        # Repository files such as AGENTS.md are still read at the tip of the target branch.
        assert provider.get_repo_context_ref() == "base-sha"
        assert provider.get_repo_file_content("AGENTS.md") == "base-sha:AGENTS.md"

    @pytest.mark.parametrize("pr_fields", [{}, {"merge_base": ""}, {"merge_base": None}],
                             ids=["absent", "empty", "null"])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_base_content_falls_back_to_base_sha_without_a_merge_base(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, pr_fields
    ):
        files = [{"filename": "changed.py", "additions": 1, "deletions": 1, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls, **pr_fields)
        repo_api.get_file_content.side_effect = lambda **kwargs: (
            f"{kwargs['commit_sha']}:{kwargs['filepath']}"
        )

        assert provider.get_diff_files()[0].base_file == "base-sha:changed.py"

    @pytest.mark.parametrize("target_header", [
        '"""Billing helpers."""\nimport logging\n\n',
        '"""Billing helpers.\n\nPrices are in cents.\n"""\nimport logging\n\n',
    ], ids=["no-longer-matches", "matches-by-chance"])
    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_extra_context_comes_from_the_merge_base(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls, monkeypatch, target_header
    ):
        """The target branch added lines on top of the changed file after the PR branched off.

        Read at base.sha, the hunk either no longer matched the old side and got no extra
        context, or matched by chance and was extended with a line of the shifted file.
        """
        monkeypatch.setitem(global_settings.config, "allow_dynamic_context", True)
        monkeypatch.setitem(global_settings.config, "max_extra_lines_before_dynamic_context", 10)
        merge_base_file = (
            "import math\n\n\n"
            "def subtotal(items):\n"
            "    total = 0\n"
            "    for item in items:\n"
            "        total += item.price * item.qty\n"
            "    return total\n\n\n"
            "def apply_discount(total, percent):\n"
            "    if percent < 0:\n"
            '        raise ValueError("negative discount")\n'
            "    discount = total * percent / 100\n"
            "    return total - discount\n\n\n"
            "def tax(total, rate):\n"
            "    return math.floor(total * rate * 100) / 100\n"
        )
        head_file = merge_base_file.replace("percent < 0:", "percent < 0 or percent > 100:").replace(
            "negative discount", "discount must be between 0 and 100")
        contents = {"merge-base-sha": merge_base_file, "base-sha": target_header + merge_base_file,
                    "head-sha": head_file}
        patch_text = (
            "@@ -9,8 +9,8 @@ def subtotal(items):\n"
            " \n"
            " \n"
            " def apply_discount(total, percent):\n"
            "-    if percent < 0:\n"
            '-        raise ValueError("negative discount")\n'
            "+    if percent < 0 or percent > 100:\n"
            '+        raise ValueError("discount must be between 0 and 100")\n'
            "     discount = total * percent / 100\n"
            "     return total - discount\n"
            " \n"
        )
        files = [{"filename": "billing.py", "additions": 2, "deletions": 2, "status": "modified"}]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls,
                                            merge_base="merge-base-sha")
        repo_api.get_pull_request_diff.return_value = "diff --git a/billing.py b/billing.py\n" + patch_text
        repo_api.get_file_content.side_effect = lambda **kwargs: contents[kwargs["commit_sha"]]

        file = provider.get_diff_files()[0]
        extended = extend_patch(file.base_file, file.patch, patch_extra_lines_before=5,
                                patch_extra_lines_after=1, filename=file.filename, new_file_str=file.head_file)

        assert extended.splitlines()[1:] == [
            "@@ -4,14 +4,14 @@ ",
            " def subtotal(items):",
            "     total = 0",
            "     for item in items:",
            "         total += item.price * item.qty",
            "     return total",
            " ",
            " ",
            " def apply_discount(total, percent):",
            "-    if percent < 0:",
            '-        raise ValueError("negative discount")',
            "+    if percent < 0 or percent > 100:",
            '+        raise ValueError("discount must be between 0 and 100")',
            "     discount = total * percent / 100",
            "     return total - discount",
            " ",
            " ",
        ]

    @patch("pr_agent.git_providers.gitea_provider.giteapy.ApiClient")
    @patch("pr_agent.git_providers.gitea_provider.RepoApi")
    @patch("pr_agent.git_providers.gitea_provider.get_settings")
    def test_failed_content_fetch_is_not_treated_as_an_empty_file(
        self, mock_get_settings, mock_repo_api_cls, mock_api_client_cls
    ):
        """A failed per-file fetch must not look like a legitimately empty file.

        One modified file raises ApiException. A second modified file in the same
        pull request is read normally, and a third is genuinely empty at head.
        """
        files = [
            {"filename": "broken.py", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "ok.py", "additions": 1, "deletions": 1, "status": "modified"},
            {"filename": "empty.py", "additions": 0, "deletions": 1, "status": "modified"},
        ]
        provider, repo_api = self._provider(files, mock_get_settings, mock_repo_api_cls)
        provider.logger = MagicMock()

        def get_file_content(**kwargs):
            filepath = kwargs["filepath"]
            if filepath == "broken.py":
                raise ApiException(status=503, reason="unavailable")
            if filepath == "empty.py":
                return "" if kwargs["commit_sha"] == "head-sha" else "was here\n"
            if kwargs["commit_sha"] == "head-sha":
                return "after\n"
            return "before\n"

        repo_api.get_file_content.side_effect = get_file_content
        repo_api.get_pull_request_diff.return_value = (
            "diff --git a/broken.py b/broken.py\n"
            "@@ -1 +1 @@\n"
            "-before\n"
            "+after\n"
            "diff --git a/ok.py b/ok.py\n"
            "@@ -1 +1 @@\n"
            "-before\n"
            "+after\n"
            "diff --git a/empty.py b/empty.py\n"
            "@@ -1 +0,0 @@\n"
            "-was here\n"
        )

        diff_files = provider.get_diff_files()
        by_name = {diff_file.filename: diff_file for diff_file in diff_files}

        assert set(by_name) == {"broken.py", "ok.py", "empty.py"}
        broken = by_name["broken.py"]
        assert broken.content_fetch_failed is True
        assert broken.edit_type == EDIT_TYPE.MODIFIED
        assert broken.patch == ""
        assert broken.head_file == ""
        assert broken.base_file == ""
        assert "broken.py" not in provider.file_contents

        ok = by_name["ok.py"]
        assert ok.content_fetch_failed is False
        assert ok.head_file == "after\n"
        assert ok.base_file == "before\n"
        assert ok.edit_type == EDIT_TYPE.MODIFIED
        assert "-before" in ok.patch
        assert "+after" in ok.patch

        empty = by_name["empty.py"]
        assert empty.content_fetch_failed is False
        assert empty.head_file == ""
        assert empty.base_file == "was here\n"
        assert "-was here" in empty.patch
        assert provider.file_contents["empty.py"] == ""
        assert provider.file_contents["ok.py"] == "after\n"

        warnings = " ".join(str(call) for call in provider.logger.warning.call_args_list)
        assert "broken.py" in warnings
        assert "ok.py" not in warnings
        assert "empty.py" not in warnings


# Review finding state: PR-Agent's identity comes from GET /user, and the inline threads come from the review
# comments, shaped like Forgejo 15 / Gitea answer them (`resolver` on a conversation's first comment).
_AGENT = {"id": 7, "login": "pr-agent", "full_name": ""}
_HUMAN = {"id": 42, "login": "alice", "full_name": "Alice Example"}
_KEY_ISSUE = "**Possible Issue**\n\nThe lock is never released."


def _key_issue_body(body=_KEY_ISSUE):
    from pr_agent.algo.inline_comment_dedup import key_issue_body_with_markers
    return key_issue_body_with_markers(body, "aabbccddeeff", "112233445566")


def _review_comment(comment_id, review_id, *, user=_AGENT, body=None, resolver=None, path="app.py", position=2,
                    original_position=0):
    return {"id": comment_id, "pull_request_review_id": review_id, "user": user, "resolver": resolver,
            "body": _key_issue_body() if body is None else body, "path": path, "position": position,
            "original_position": original_position, "commit_id": "head", "original_commit_id": "base",
            "diff_hunk": "@@ -1,2 +1,2 @@", "html_url": f"https://gitea.test/owner/repo/pulls/1#issuecomment-{comment_id}",
            "pull_request_url": "https://gitea.test/owner/repo/pulls/1", "created_at": "2026-12-07T10:00:00Z",
            "updated_at": "2026-12-07T10:00:00Z"}


class _ReviewCommentServer:
    """Answers the giteapy HTTP layer like Gitea's /user and pull-review endpoints for pull request 1."""

    def __init__(self, request, reviews, comments_by_review, *, user=_AGENT, user_status=200, page_size=2):
        self.reviews = reviews
        self.comments_by_review = comments_by_review
        self.user = user
        self.user_status = user_status
        self.page_size = page_size
        self.paths = []
        request.side_effect = self.respond

    def respond(self, method, url, body=None, **kwargs):
        assert method == "GET"
        parts = urlsplit(url)
        self.paths.append(parts.path)
        if parts.path == "/api/v1/user":
            if self.user_status != 200:
                return _guidance_response(b'{"message": "token does not have at least one of required scope(s)"}',
                                          status=self.user_status, reason="Forbidden")
            return _guidance_response(json.dumps(self.user).encode())
        if parts.path == "/api/v1/repos/owner/repo/pulls/1/reviews":
            page = dict(kwargs.get("fields") or ())["page"]
            start = (page - 1) * self.page_size
            return _guidance_response(json.dumps(self.reviews[start:start + self.page_size]).encode())
        prefix = "/api/v1/repos/owner/repo/pulls/1/reviews/"
        assert parts.path.startswith(prefix) and parts.path.endswith("/comments")
        review_id = int(parts.path[len(prefix):-len("/comments")])
        return _guidance_response(json.dumps(self.comments_by_review[review_id]).encode())


def _finding_state_provider(repo_api):
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.repo_api = repo_api
    provider.owner = "owner"
    provider.repo = "repo"
    provider.pr_number = 1
    provider.enabled_pr = True
    provider.logger = MagicMock()
    return provider


def test_repo_api_lists_review_comments_of_every_review_page(guidance_raw_api):
    api, request = guidance_raw_api
    reviews = [{"id": 1, "comments_count": 1}, {"id": 2, "comments_count": 0}, {"id": 3, "comments_count": 2}]
    comments = {1: [_review_comment(10, 1)],
                3: [_review_comment(30, 3), _review_comment(31, 3, user=_HUMAN, body="Reply")]}
    server = _ReviewCommentServer(request, reviews, comments)

    listed = api.list_pull_review_comments("owner", "repo", 1)

    assert [comment["id"] for comment in listed] == [10, 30, 31]
    assert "/api/v1/repos/owner/repo/pulls/1/reviews/2/comments" not in server.paths
    assert api.list_pull_review_comment_bodies("owner", "repo", 1) == [_key_issue_body(), _key_issue_body(), "Reply"]


def test_repo_api_review_comment_listing_propagates_errors(guidance_raw_api):
    api, request = guidance_raw_api
    request.return_value = _guidance_response(b'{"message": "boom"}', status=500, reason="Internal Server Error")

    with pytest.raises(ApiException):
        api.list_pull_review_comments("owner", "repo", 1)


def test_gitea_finding_state_resolves_identity_once_from_the_token_user(guidance_raw_api):
    api, request = guidance_raw_api
    server = _ReviewCommentServer(request, [], {})
    provider = _finding_state_provider(api)

    assert provider.supports_review_finding_state() is True
    assert provider.review_finding_state_fails_closed() is True
    assert provider.is_comment_authored_by_pr_agent(SimpleNamespace(user=SimpleNamespace(id=7))) is True
    assert provider.is_comment_authored_by_pr_agent({"user": dict(_HUMAN)}) is False
    assert server.paths.count("/api/v1/user") == 1


def test_gitea_token_without_read_user_turns_finding_state_off_without_failing_closed(guidance_raw_api):
    api, request = guidance_raw_api
    server = _ReviewCommentServer(request, [], {}, user_status=403)
    provider = _finding_state_provider(api)

    assert provider.supports_review_finding_state() is False
    assert provider.review_finding_state_fails_closed() is False
    assert server.paths.count("/api/v1/user") == 1
    provider.logger.warning.assert_called_once()
    assert "lacks the read:user scope" in provider.logger.warning.call_args.args[0]
    with pytest.raises(RuntimeError, match="authenticated user cannot be verified"):
        provider.is_comment_authored_by_pr_agent({"user": dict(_AGENT)})


@pytest.mark.parametrize("status", [401, 500, 503])
def test_gitea_transient_identity_failure_keeps_the_stored_state(guidance_raw_api, status):
    # Falling back to the ordinary persistent review would rewrite the review without its state marker.
    api, request = guidance_raw_api
    _ReviewCommentServer(request, [], {}, user_status=status)
    provider = _finding_state_provider(api)

    assert provider.supports_review_finding_state() is False
    assert provider.review_finding_state_fails_closed() is True
    provider.logger.warning.assert_called_once()
    message = provider.logger.warning.call_args.args[0]
    assert "the stored review state is kept" in message
    assert "read:user" not in message


def test_gitea_transport_failure_of_the_identity_lookup_keeps_the_stored_state():
    repo_api = MagicMock()
    repo_api.get_authenticated_user.side_effect = TimeoutError("read timed out")
    provider = _finding_state_provider(repo_api)

    assert provider.supports_review_finding_state() is False
    assert provider.review_finding_state_fails_closed() is True


@pytest.mark.parametrize("user", [{"id": -2, "login": "gitea-actions"}, {"id": -1, "login": "Ghost"},
                                  {"id": 0, "login": "x"}])
def test_gitea_token_user_that_cannot_name_pr_agent_turns_finding_state_off(guidance_raw_api, user):
    api, request = guidance_raw_api
    _ReviewCommentServer(request, [], {}, user=user)
    provider = _finding_state_provider(api)

    assert provider.supports_review_finding_state() is False
    assert provider.review_finding_state_fails_closed() is False
    assert "belongs to no regular Gitea user" in provider.logger.warning.call_args.args[0]


@pytest.mark.parametrize("user", [["not", "a", "user"], {"login": "pr-agent"}, {"id": "7"}, {"id": True},
                                  {"id": None}])
def test_gitea_malformed_identity_payload_keeps_the_stored_state(guidance_raw_api, user):
    # Only a numeric non-regular user is a configuration; anything else is an unexpected answer and fails closed.
    api, request = guidance_raw_api
    _ReviewCommentServer(request, [], {}, user=user)
    provider = _finding_state_provider(api)

    assert provider.supports_review_finding_state() is False
    assert provider.review_finding_state_fails_closed() is True
    provider.logger.warning.assert_called_once()


@pytest.mark.parametrize("comment", [{"user": None}, {"user": {"login": "pr-agent"}}, SimpleNamespace(user=None),
                                     {"user": {"id": "7"}}])
def test_gitea_comment_without_a_numeric_author_cannot_be_verified(comment):
    provider = _finding_state_provider(MagicMock())
    provider._own_user_id = 7

    with pytest.raises(RuntimeError, match="comment author cannot be verified"):
        provider.is_comment_authored_by_pr_agent(comment)


def test_gitea_review_threads_group_conversations_and_report_who_resolved_them(guidance_raw_api):
    api, request = guidance_raw_api
    reviews = [{"id": 1, "comments_count": 3}, {"id": 2, "comments_count": 1}, {"id": 3, "comments_count": 1},
               {"id": 4, "comments_count": 3}]
    comments = {
        # Resolved by a human, with replies that Gitea attaches to the bot's review on the same line.
        1: [_review_comment(12, 1, user=_HUMAN, body="Not a problem here."),
            _review_comment(11, 1, resolver=_HUMAN),
            _review_comment(13, 1, user={"id": 43, "login": "bob", "full_name": ""}, body="By design.")],
        2: [_review_comment(20, 2, resolver=_AGENT, path="lib.py")],
        3: [_review_comment(30, 3, path="open.py")],
        # Not PR-Agent's: a human comment, an old-side comment and a comment by another user with a marker.
        4: [_review_comment(40, 4, user=_HUMAN, body="Just a note", path="x.py"),
            _review_comment(41, 4, position=0, original_position=5, path="removed.py"),
            _review_comment(42, 4, user=_HUMAN, resolver=_HUMAN, path="forged.py")],
    }
    _ReviewCommentServer(request, reviews, comments)
    provider = _finding_state_provider(api)

    threads = list(provider._iter_review_threads())

    assert [(thread.thread_id, thread.file, thread.status, thread.authored_by_agent) for thread in threads] == [
        (42, "forged.py", "resolved", False),
        (30, "open.py", "open", True),
        (20, "lib.py", "auto_resolved", True),
        (11, "app.py", "resolved", True),
    ]
    human_resolved = threads[-1]
    assert (human_resolved.start_line, human_resolved.end_line) == (2, 2)
    assert human_resolved.suggestion == _key_issue_body()
    assert human_resolved.replies == [("Alice Example", "Not a problem here."), ("bob", "By design.")]


def test_gitea_review_threads_split_one_review_into_one_conversation_per_line():
    repo_api = MagicMock()
    repo_api.list_pull_review_comments.return_value = [
        _review_comment(11, 1, position=2, resolver=_HUMAN),
        _review_comment(12, 1, position=9),
        _review_comment(13, 1, position=9, user=_HUMAN, body="Fixed in the next commit."),
    ]
    provider = _finding_state_provider(repo_api)
    provider._own_user_id = 7

    threads = list(provider._iter_review_threads())

    assert [(thread.thread_id, thread.start_line, thread.status, thread.replies) for thread in threads] == [
        (12, 9, "open", [("Alice Example", "Fixed in the next commit.")]),
        (11, 2, "resolved", []),
    ]


def test_gitea_review_threads_are_empty_when_the_listing_fails():
    repo_api = MagicMock()
    repo_api.list_pull_review_comments.side_effect = ApiException(status=500, reason="Internal Server Error")
    provider = _finding_state_provider(repo_api)

    assert list(provider._iter_review_threads()) == []
    provider.logger.warning.assert_called_once()


def test_gitea_review_threads_mark_authorship_unknown_without_an_identity():
    repo_api = MagicMock()
    repo_api.list_pull_review_comments.return_value = [_review_comment(11, 1, resolver=_HUMAN)]
    provider = _finding_state_provider(repo_api)
    provider._own_user_id = None

    [thread] = provider._iter_review_threads()

    assert (thread.status, thread.authored_by_agent) == ("resolved", None)
