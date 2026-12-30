import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch
from urllib.parse import unquote, urlsplit

import pytest
from atlassian.bitbucket import Bitbucket
from packaging.version import parse as parse_version
from requests import Request, Response, Session
from requests.adapters import BaseAdapter
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError, Timeout
from requests.utils import get_encoding_from_headers

from pr_agent.algo.comment_identity import (
    PRReviewHeader,
    PRReviewIdentity,
    hidden_marker_forms,
)
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import global_settings
from pr_agent.git_providers import BitbucketServerProvider
from pr_agent.git_providers.bitbucket_provider import (
    BitbucketProvider,
    _diff_header_paths,
    _get_identity_request_timeout,
)
from pr_agent.git_providers.git_provider import FileContentSnapshot, IncompleteBitbucketPullRequestFilesError
from pr_agent.git_providers.request_timeout import DEFAULT_HTTP_REQUEST_TIMEOUT


def _added_file(filename="src/example.py", lines=("a = 1", "b = 2", "c = 3")):
    patch = f"@@ -0,0 +1,{len(lines)} @@\n" + "\n".join("+" + line for line in lines)
    return FilePatchInfo(base_file="", head_file="\n".join(lines), patch=patch, filename=filename,
                         edit_type=EDIT_TYPE.ADDED)


def _raw_file_response(contents: str, content_type: str, encoding: str = "utf-8") -> Response:
    """Answer like the src endpoint: the Content-Type comes from the file extension and carries no charset."""
    response = Response()
    response.status_code = 200
    response.url = "https://api.bitbucket.org/2.0/repositories/workspace/repository/src/a1b2c3d4e5f6/CHANGELOG.md"
    response.headers["Content-Type"] = content_type
    # As in requests' HTTPAdapter.build_response: ISO-8859-1 for a text/* type without a charset.
    response.encoding = get_encoding_from_headers(response.headers)
    response._content = contents.encode(encoding)
    return response


class _RawFileTransport(BaseAdapter):
    """Answer like Bitbucket Server: raw files by the path and query it decodes, and the PR merge base."""

    def __init__(self):
        super().__init__()
        self.files = {}
        self.reads = []

    def send(self, request, **kwargs):
        target = urlsplit(request.url)  # a fragment after "#" is never sent
        response = Response()
        response.request = request
        response.headers["Content-Type"] = "application/json"
        if target.path.endswith("/merge-base"):
            response.status_code, response._content = 200, b'{"id": "base-sha"}'
            return response
        read = (unquote(target.path.removeprefix("/rest/api/1.0/projects/AAA/repos/my-repo/raw/")), target.query)
        self.reads.append(read)
        if read in self.files:
            response.status_code, response._content = 200, self.files[read].encode()
        else:
            response.status_code, response._content = 404, b'{"errors": [{"message": "No such path"}]}'
        return response

    def close(self):
        pass


class TestBitbucketProvider:
    @staticmethod
    def _source_write_provider():
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "workspace"
        provider.repo_slug = "repository"
        provider.headers = {"Authorization": "Bearer test-value"}
        provider.pr = MagicMock()
        provider.pr.source_branch = "feature"
        provider.pr.data = {
            "source": {"repository": {"uuid": "{base-repo}"}, "commit": {"hash": "a1b2c3d4e5f6"}},
            "destination": {"repository": {"uuid": "{base-repo}"}},
        }
        return provider

    @staticmethod
    def _source_write_response(status_code: int):
        url = "https://api.bitbucket.org/2.0/repositories/workspace/repository/src/"
        response = Response()
        response.status_code = status_code
        response.url = url
        response.request = Request("POST", url).prepare()
        response._content = b"response-body-sentinel"
        return response

    @staticmethod
    def _code_suggestion(line: int, end_line: int = None):
        return {
            "body": "**Suggestion:** fix it",
            "relevant_file": "src/example.py",
            "relevant_lines_start": line,
            "relevant_lines_end": line if end_line is None else end_line,
        }

    @staticmethod
    def _inline_comment_response(status_code: int):
        response = MagicMock(status_code=status_code)
        if status_code >= 400:
            response.raise_for_status.side_effect = HTTPError(f"{status_code} response")
        return response

    @staticmethod
    def _provider_for_code_suggestions():
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.max_comment_length = 32_768
        provider.bitbucket_comment_api_url = "https://api.bitbucket.org/comments"
        provider.headers = {"Authorization": "Bearer token"}
        return provider

    @staticmethod
    def _get_single_diff_file(raw_diff, status, lines_added, lines_removed, filename, old_filename=None):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.diff_files = None
        provider.pr = MagicMock()

        diffstat = MagicMock()
        diffstat.new.path = None if status == "removed" else filename
        diffstat.old.path = None if status == "added" else old_filename or filename
        diffstat.data = {
            "status": status,
            "lines_added": lines_added,
            "lines_removed": lines_removed,
        }
        provider.pr.diffstat.return_value = [diffstat]
        provider.pr.diff.return_value = raw_diff

        settings = MagicMock()
        settings.get.return_value = True
        with (
            patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=[diffstat]),
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
        ):
            return provider.get_diff_files()[0]

    def test_edit_comment_returns_false_on_provider_failure(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.max_comment_length = 1000
        comment = MagicMock()
        comment.update.side_effect = RuntimeError("edit failed")

        assert provider.edit_comment(comment, "updated body") is False

    def test_is_comment_authored_by_pr_agent_uses_authenticated_account_id(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.headers = {"Authorization": "Bearer token"}
        comment = SimpleNamespace(
            body="notice",
            _cloud_comment=SimpleNamespace(data={"user": {"account_id": "agent-account"}}),
        )
        response = MagicMock()
        response.json.return_value = {"account_id": "agent-account"}
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            assert provider.is_comment_authored_by_pr_agent(comment) is True
            assert provider.is_comment_authored_by_pr_agent(comment) is True

        request.assert_called_once_with(
            "GET",
            "https://api.bitbucket.org/2.0/user",
            headers=provider.headers,
            timeout=global_settings.get("bitbucket.identity_request_timeout"),
        )
        response.raise_for_status.assert_called_once_with()

    @pytest.mark.parametrize("configured_timeout", [12, "12.5"])
    def test_authenticated_account_lookup_uses_configured_timeout(self, configured_timeout):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.headers = {"Authorization": "Bearer token"}
        response = MagicMock()
        response.json.return_value = {"account_id": "agent-account"}
        settings = MagicMock()
        settings.get.return_value = configured_timeout

        with (
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
            patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request,
        ):
            assert provider._get_authenticated_account_id() == "agent-account"

        request.assert_called_once_with(
            "GET",
            "https://api.bitbucket.org/2.0/user",
            headers=provider.headers,
            timeout=float(configured_timeout),
        )
        settings.get.assert_called_once_with("bitbucket.identity_request_timeout")

    @pytest.mark.parametrize("configured_timeout", [None, "", False, True, 0, -1, float("inf"), float("nan")])
    def test_identity_request_timeout_rejects_invalid_values(self, configured_timeout):
        settings = MagicMock()
        settings.get.return_value = configured_timeout

        with (
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
            pytest.raises(ValueError, match="positive finite number"),
        ):
            _get_identity_request_timeout()
        settings.get.assert_called_once_with("bitbucket.identity_request_timeout")

    def test_identity_request_timeout_default_is_wired_to_configuration(self):
        assert global_settings.get("bitbucket.identity_request_timeout") == 30
        assert _get_identity_request_timeout() == 30

    def test_is_comment_authored_by_pr_agent_rejects_foreign_or_unverifiable_comment(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider._agent_account_id = "agent-account"
        assert provider.is_comment_authored_by_pr_agent({"user": {"account_id": "other-account"}}) is False
        with pytest.raises(RuntimeError, match="comment author"):
            provider.is_comment_authored_by_pr_agent({"user": {}})

    def test_edit_comment_updates_the_payload_returned_by_publish_comment(self):
        # publish_comment returns the raw API payload, which carries no update method of its own,
        # so the edit has to reach Bitbucket through the pull request endpoint.
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.max_comment_length = 1000
        provider.pr = MagicMock()
        comment = {"id": 42, "type": "pullrequest_comment", "content": {"raw": "progress"}}

        assert provider.edit_comment(comment, "updated body") is True

        provider.pr.put.assert_called_once_with(
            "comments/42", data={"content": {"raw": "updated body"}}
        )

    def test_edit_comment_truncates_a_payload_body_over_the_comment_limit(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.max_comment_length = 50
        provider.pr = MagicMock()
        comment = {"id": 42, "content": {"raw": "progress"}}

        assert provider.edit_comment(comment, "a" * 200) is True

        sent = provider.pr.put.call_args.kwargs["data"]["content"]["raw"]
        assert len(sent) <= provider.max_comment_length

    def test_edit_comment_returns_false_when_updating_a_payload_fails(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.max_comment_length = 1000
        provider.pr = MagicMock()
        provider.pr.put.side_effect = HTTPError("edit failed")

        assert provider.edit_comment({"id": 42}, "updated body") is False

    def test_edit_comment_updates_a_comment_object_through_the_client(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.max_comment_length = 1000
        provider.pr = MagicMock()
        cloud_comment = MagicMock()
        comment = SimpleNamespace(body="progress", _cloud_comment=cloud_comment)

        assert provider.edit_comment(comment, "updated body") is True

        cloud_comment.update.assert_called_once_with(content={"raw": "updated body"})
        provider.pr.put.assert_not_called()

    def test_publish_description_raises_on_non_success_response(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.bitbucket_pull_request_api_url = "https://api.bitbucket.org/pullrequests/1"
        provider.headers = {"Authorization": "Bearer token"}
        response = MagicMock(status_code=500)

        with (
            patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response),
            pytest.raises(RuntimeError, match="error code: 500"),
        ):
            provider.publish_description("AI title", "Updated description")

    @pytest.mark.parametrize("status_code,content", [(200, "old content"), (200, ""), (404, "not found")])
    def test_file_snapshot_reads_immutable_source_commit(self, status_code, content):
        provider = self._source_write_provider()
        response = self._source_write_response(status_code)
        response._content = content.encode("utf-8")
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            snapshot = provider.get_pr_file_content_snapshot("CHANGELOG.md", "feature")
        assert snapshot == FileContentSnapshot(content if status_code != 404 else "", status_code != 404,
                                               "a1b2c3d4e5f6")
        request.assert_called_once_with(
            "GET", "https://api.bitbucket.org/2.0/repositories/workspace/repository/src/"
            "a1b2c3d4e5f6/CHANGELOG.md", headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_file_content_reads_encoded_path(self):
        provider = self._source_write_provider()
        provider.pr = MagicMock()
        provider.pr.source_branch = "feature"
        provider.pr.data = {"source": {"commit": {"hash": "a1b2c3"}}}
        response = self._source_write_response(200)
        response._content = b"file contents"

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            assert provider.get_pr_file_content("src/a#b?c%.py", "feature") == "file contents"

        request.assert_called_once_with(
            "GET", "https://api.bitbucket.org/2.0/repositories/workspace/repository/src/"
            "a1b2c3/src/a%23b%3Fc%25.py", headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_file_snapshot_reads_encoded_path(self):
        provider = self._source_write_provider()
        provider.pr = MagicMock()
        provider.pr.source_branch = "feature"
        provider.pr.data = {"source": {"commit": {"hash": "a1b2c3"}, "repository": {"uuid": "{repo}"}},
                            "destination": {"repository": {"uuid": "{repo}"}}}
        response = self._source_write_response(200)
        response._content = b"file contents"

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            assert provider.get_pr_file_content_snapshot("src/a#b?c%.py", "feature") == FileContentSnapshot(
                "file contents", True, "a1b2c3"
            )

        request.assert_called_once_with(
            "GET", "https://api.bitbucket.org/2.0/repositories/workspace/repository/src/"
            "a1b2c3/src/a%23b%3Fc%25.py", headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    @pytest.mark.parametrize("content_type,contents,encoding", [
        ("text/markdown", "## 1.2.0 — Café support\n- Thanks José Müller → 中文 ✨\n", "utf-8"),
        ("text/x-python", "# Bonjour, café crème\nGREETING = 'Grüße'\n", "utf-8"),
        ("text/plain", "Größe — 中文\n", "utf-8"),
        ("text/plain", "Größe — 中文\n", "utf-16"),
        # A file that is not UTF-8 still decodes as Latin-1, as it did before.
        ("text/plain", "Größe, Maß\n", "latin-1"),
    ], ids=["markdown", "python", "plain", "utf-16 with BOM", "latin-1"])
    def test_file_reads_decode_raw_contents_sent_without_a_charset(self, content_type, contents, encoding):
        provider = self._source_write_provider()
        response = _raw_file_response(contents, content_type, encoding)

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            assert provider.get_pr_file_content("CHANGELOG.md", "feature") == contents
            assert provider.get_pr_file_content_snapshot("CHANGELOG.md", "feature") == FileContentSnapshot(
                contents, True, "a1b2c3d4e5f6"
            )
            assert provider._get_pr_file_content(response.url) == contents

    def test_file_snapshot_propagates_server_failure(self):
        provider = self._source_write_provider()
        provider.pr.data["source"]["commit"]["hash"] = "captured-source-commit"
        response = self._source_write_response(500)
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            with pytest.raises(HTTPError) as raised:
                provider.get_pr_file_content_snapshot("CHANGELOG.md", "feature")
        assert raised.value.response is response

    @pytest.mark.parametrize("revision", [None, ""])
    def test_file_snapshot_rejects_missing_source_commit(self, revision):
        provider = self._source_write_provider()
        provider.pr.data["source"]["commit"]["hash"] = revision
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as request:
            with pytest.raises(ValueError):
                provider.get_pr_file_content_snapshot("CHANGELOG.md", "feature")
        request.assert_not_called()

    @pytest.mark.parametrize("source_repository", [
        {"uuid": "{fork-repo}"},
        None,
    ])
    def test_fork_changelog_write_is_rejected_before_api_request(self, source_repository):
        provider = self._source_write_provider()
        provider.pr.data["source"]["repository"] = source_repository

        assert provider.is_supported("push_code") is False
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as request:
            with pytest.raises(ValueError, match="fork pull request"):
                provider.get_pr_file_content_snapshot("CHANGELOG.md", "feature")
            with pytest.raises(ValueError, match="fork pull request"):
                provider.create_or_update_pr_file(
                    "CHANGELOG.md", "feature", "new content",
                    expected_snapshot=FileContentSnapshot("old", True, "a1b2c3d4e5f6"),
                )
        request.assert_not_called()

    def test_same_repository_name_allows_write_when_uuids_are_absent(self):
        provider = self._source_write_provider()
        provider.pr.data["source"]["repository"] = {"full_name": "workspace/repository"}
        provider.pr.data["destination"]["repository"] = {"full_name": "workspace/repository"}

        assert provider._pr_head_in_base_repo() is True

    def test_changelog_write_rejects_another_branch(self):
        provider = self._source_write_provider()
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as request:
            with pytest.raises(ValueError, match="PR source branch"):
                provider.create_or_update_pr_file(
                    "CHANGELOG.md", "main", "new content",
                    expected_snapshot=FileContentSnapshot("old", True, "a1b2c3d4e5f6"),
                )
        request.assert_not_called()

    @pytest.mark.parametrize("status_code", [200, 201, 204])
    def test_publish_description_accepts_success_response(self, status_code):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.bitbucket_pull_request_api_url = "https://api.bitbucket.org/pullrequests/1"
        provider.headers = {"Authorization": "Bearer token"}
        response = MagicMock(status_code=status_code)

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            provider.publish_description("AI title", "Updated description")

    @pytest.mark.parametrize("status_code", [200, 201, 204])
    def test_create_or_update_pr_file_accepts_success_response(self, status_code):
        provider = self._source_write_provider()
        response = self._source_write_response(status_code)

        with patch(
            "pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response
        ) as request:
            result = provider.create_or_update_pr_file(
                "CHANGELOG.md", "feature", "new content", "Update changelog",
                expected_snapshot=FileContentSnapshot("old", True, "a1b2c3d4e5f6"),
            )

        assert result is None
        request.assert_called_once()
        assert request.call_args.args == (
            "POST",
            "https://api.bitbucket.org/2.0/repositories/workspace/repository/src/",
        )
        # Assert the parent guard only for an existing branch; Bitbucket can recreate a deleted branch.
        assert request.call_args.kwargs["data"] == {
            "message": "Update changelog", "branch": "feature", "parents": "a1b2c3d4e5f6"
        }
        assert request.call_args.kwargs["files"] == {"CHANGELOG.md": "new content"}
        assert set(request.call_args.kwargs["headers"]) == {"Authorization"}

    @pytest.mark.parametrize("status_code", [401, 403, 409, 500, 503])
    def test_create_or_update_pr_file_propagates_http_errors(self, status_code):
        provider = self._source_write_provider()
        response = self._source_write_response(status_code)

        with (
            patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request,
            patch("pr_agent.git_providers.bitbucket_provider.get_logger") as get_logger,
            pytest.raises(HTTPError) as raised,
        ):
            provider.create_or_update_pr_file(
                "CHANGELOG.md", "feature", "new content", "Update changelog",
                expected_snapshot=FileContentSnapshot("old", True, "captured-source-commit"),
            )

        assert raised.value.response is response
        request.assert_called_once()
        get_logger.assert_not_called()

    @pytest.mark.parametrize("error_type", [RequestsConnectionError, Timeout])
    def test_create_or_update_pr_file_propagates_transport_errors(self, error_type):
        provider = self._source_write_provider()
        error = error_type("transport failed")

        with (
            patch("pr_agent.git_providers.bitbucket_provider.requests.request", side_effect=error) as request,
            patch("pr_agent.git_providers.bitbucket_provider.get_logger") as get_logger,
            pytest.raises(error_type) as raised,
        ):
            provider.create_or_update_pr_file(
                "CHANGELOG.md", "feature", "new content", "Update changelog",
                expected_snapshot=FileContentSnapshot("old", True, "captured-source-commit"),
            )

        assert raised.value is error
        request.assert_called_once()
        get_logger.assert_not_called()

    def test_parse_pr_url(self):
        url = "https://bitbucket.org/WORKSPACE_XYZ/MY_TEST_REPO/pull-requests/321"
        workspace_slug, repo_slug, pr_number = BitbucketProvider._parse_pr_url(url)
        assert workspace_slug == "WORKSPACE_XYZ"
        assert repo_slug == "MY_TEST_REPO"
        assert pr_number == 321

    @pytest.mark.parametrize("pr_url", [
        "https://bitbucket.org/WORKSPACE_XYZ/MY_TEST_REPO/pull-requests/321",
        "https://bitbucket.org/WORKSPACE_XYZ/MY_TEST_REPO/pull-requests/321/",
        "https://bitbucket.org/WORKSPACE_XYZ/MY_TEST_REPO/pull-requests/321/diff",
        "https://bitbucket.org/WORKSPACE_XYZ/MY_TEST_REPO/pull-requests/321#comment-7",
    ])
    def test_get_line_link_uses_the_canonical_pr_url(self, pr_url):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr_url = pr_url
        with patch.object(BitbucketProvider, "_get_pr"):
            provider.set_pr(pr_url)
        base = "https://bitbucket.org/WORKSPACE_XYZ/MY_TEST_REPO/pull-requests/321/#Lsrc/a%20b.py"

        assert provider.get_line_link("src/a b.py", 12) == f"{base}T12"
        assert provider.get_line_link("src/a b.py", -1) == base

    @pytest.mark.parametrize(
        (
            "status",
            "lines_added",
            "lines_removed",
            "filename",
            "old_filename",
            "raw_diff",
            "expected_patch",
            "edit_type",
        ),
        [
            (
                "modified",
                1,
                1,
                "src/example.py",
                None,
                """diff --git a/src/example.py b/src/example.py
index 1111111..2222222 100644
--- a/src/example.py
+++ b/src/example.py
@@ -1 +1 @@
-old
+new
""",
                "@@ -1 +1 @@\n-old\n+new\n",
                EDIT_TYPE.MODIFIED,
            ),
            (
                "added",
                1,
                0,
                "src/added.py",
                None,
                """diff --git a/src/added.py b/src/added.py
new file mode 100644
index 0000000..2222222
--- /dev/null
+++ b/src/added.py
@@ -0,0 +1 @@
+new
""",
                "@@ -0,0 +1 @@\n+new\n",
                EDIT_TYPE.ADDED,
            ),
            (
                "removed",
                0,
                1,
                "src/deleted.py",
                None,
                """diff --git a/src/deleted.py b/src/deleted.py
deleted file mode 100644
index 1111111..0000000
--- a/src/deleted.py
+++ /dev/null
@@ -1 +0,0 @@
-old
""",
                "@@ -1 +0,0 @@\n-old\n",
                EDIT_TYPE.DELETED,
            ),
            (
                "renamed",
                2,
                2,
                "src/new_name.py",
                "src/old_name.py",
                """diff --git a/src/old_name.py b/src/new_name.py
similarity index 80%
rename from src/old_name.py
rename to src/new_name.py
index 1111111..2222222 100644
--- a/src/old_name.py
+++ b/src/new_name.py
@@ -1 +1 @@
-old
+new
@@ -5 +5 @@
-before
+after
""",
                "@@ -1 +1 @@\n-old\n+new\n@@ -5 +5 @@\n-before\n+after\n",
                EDIT_TYPE.RENAMED,
            ),
            (
                "modified",
                1,
                1,
                "scripts/run.sh",
                None,
                """diff --git a/scripts/run.sh b/scripts/run.sh
old mode 100644
new mode 100755
index 1111111..2222222
--- a/scripts/run.sh
+++ b/scripts/run.sh
@@ -1 +1 @@
-echo old
+echo new
""",
                "@@ -1 +1 @@\n-echo old\n+echo new\n",
                EDIT_TYPE.MODIFIED,
            ),
        ],
    )
    def test_get_diff_files_strips_variable_headers(
        self, status, lines_added, lines_removed, filename, old_filename, raw_diff, expected_patch, edit_type
    ):
        diff_file = self._get_single_diff_file(
            raw_diff,
            status,
            lines_added,
            lines_removed,
            filename,
            old_filename,
        )

        assert diff_file.filename == filename
        assert diff_file.patch == expected_patch
        assert diff_file.edit_type == edit_type

    @pytest.mark.parametrize(
        ("status", "filename", "old_filename", "raw_diff", "edit_type"),
        [
            (
                "renamed",
                "src/new_name.py",
                "src/old_name.py",
                """diff --git a/src/old_name.py b/src/new_name.py
similarity index 100%
rename from src/old_name.py
rename to src/new_name.py
""",
                EDIT_TYPE.RENAMED,
            ),
            (
                "added",
                "src/generated.py",
                None,
                """diff --git a/src/generated.py b/src/generated.py
new file mode 100644
index 0000000..2222222
Binary files /dev/null and b/src/generated.py differ
""",
                EDIT_TYPE.ADDED,
            ),
        ],
    )
    def test_get_diff_files_keeps_no_hunk_changes_empty(
        self, status, filename, old_filename, raw_diff, edit_type
    ):
        diff_file = self._get_single_diff_file(raw_diff, status, 0, 0, filename, old_filename)

        assert diff_file.patch == ""
        assert diff_file.edit_type == edit_type

    def test_get_diff_files_real_content_read_failure_marks_unreadable(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.diff_files = None
        provider.headers = {"Authorization": "Bearer token"}
        provider.pr = MagicMock()

        diffstat = MagicMock()
        diffstat.new.path = diffstat.old.path = "src/example.py"
        diffstat.old.get_data.return_value = {"self": {"href": "https://api.bitbucket.org/base"}}
        diffstat.new.get_data.return_value = {"self": {"href": "https://api.bitbucket.org/head"}}
        diffstat.data = {"status": "modified", "lines_added": 1, "lines_removed": 1}
        provider.pr.diffstat.return_value = [diffstat]
        provider.pr.diff.return_value = (
            "diff --git a/src/example.py b/src/example.py\n"
            "--- a/src/example.py\n+++ b/src/example.py\n@@ -1 +1 @@\n-old\n+new\n"
        )

        settings = MagicMock()
        settings.get.return_value = False
        with (
            patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=[diffstat]),
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
            patch(
                "pr_agent.git_providers.bitbucket_provider.requests.request",
                side_effect=RequestsConnectionError("connection refused"),
            ),
        ):
            diff_file = provider.get_diff_files()[0]

        assert diff_file.content_fetch_failed is True
        assert diff_file.base_file == ""
        assert diff_file.head_file == ""
        assert diff_file.patch == ""

    def test_get_diff_files_marks_content_fetch_failure_unreadable(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.diff_files = None
        provider.pr = MagicMock()

        diffstat = MagicMock()
        diffstat.new.path = diffstat.old.path = "src/example.py"
        diffstat.data = {"status": "modified", "lines_added": 1, "lines_removed": 1}
        provider.pr.diffstat.return_value = [diffstat]
        provider.pr.diff.return_value = (
            "diff --git a/src/example.py b/src/example.py\n"
            "--- a/src/example.py\n+++ b/src/example.py\n@@ -1 +1 @@\n-old\n+new\n"
        )
        provider._get_pr_file_content = MagicMock(side_effect=RuntimeError("boom"))

        settings = MagicMock()
        settings.get.return_value = False
        with (
            patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=[diffstat]),
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
        ):
            diff_file = provider.get_diff_files()[0]

        assert diff_file.content_fetch_failed is True
        assert diff_file.base_file == ""
        assert diff_file.head_file == ""

    def test_get_diff_files_warns_for_nonempty_change_without_hunks(self):
        raw_diff = """diff --git a/src/example.py b/src/example.py
index 1111111..2222222 100644
--- a/src/example.py
+++ b/src/example.py
not a valid hunk
"""

        with patch("pr_agent.git_providers.bitbucket_provider.get_logger") as get_logger:
            diff_file = self._get_single_diff_file(
                raw_diff,
                "modified",
                1,
                1,
                "src/example.py",
            )

        assert diff_file.patch == ""
        get_logger.return_value.warning.assert_called_once_with(
            "Bitbucket failed to get diff for file src/example.py"
        )

    def test_get_diff_files_keeps_diff_header_literals_inside_hunks(self):
        raw_diff = """diff --git a/src/parser.py b/src/parser.py
index 1111111..2222222 100644
--- a/src/parser.py
+++ b/src/parser.py
@@ -1,2 +1,2 @@
 diff --git context literal
-diff --git removed literal
+diff --git added literal
"""

        diff_file = self._get_single_diff_file(
            raw_diff,
            "modified",
            1,
            1,
            "src/parser.py",
        )

        assert diff_file.patch == (
            "@@ -1,2 +1,2 @@\n"
            " diff --git context literal\n"
            "-diff --git removed literal\n"
            "+diff --git added literal\n"
        )

    _CRLF_DIFF_WITH_PREAMBLE = (
        "Bitbucket generated diff\r\n"
        "\r\n"
        "diff --git a/src/first.py b/src/first.py\r\n"
        "index 1111111..2222222 100644\r\n"
        "--- a/src/first.py\r\n"
        "+++ b/src/first.py\r\n"
        "@@ -1 +1 @@\r\n"
        "-old first\r\n"
        "+new first\r\n"
        "diff --git a/src/second.py b/src/second.py\r\n"
        "index 3333333..4444444 100644\r\n"
        "--- a/src/second.py\r\n"
        "+++ b/src/second.py\r\n"
        "@@ -1 +1 @@\r\n"
        "-old second\r\n"
        "+new second\r\n"
    )

    def test_get_diff_files_splits_crlf_headers_after_preamble_in_diffstat_order(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.diff_files = None
        provider.pr = MagicMock()

        first = MagicMock()
        first.new.path = "src/first.py"
        first.old.path = "src/first.py"
        first.data = {"status": "modified", "lines_added": 1, "lines_removed": 1}

        second = MagicMock()
        second.new.path = "src/second.py"
        second.old.path = "src/second.py"
        second.data = {"status": "modified", "lines_added": 1, "lines_removed": 1}

        diffstats = [first, second]
        provider.pr.diffstat.return_value = diffstats
        provider.pr.diff.return_value = self._CRLF_DIFF_WITH_PREAMBLE

        settings = MagicMock()
        settings.get.return_value = True
        with (
            patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats),
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
        ):
            diff_files = provider.get_diff_files()

        assert [diff_file.filename for diff_file in diff_files] == ["src/first.py", "src/second.py"]
        assert diff_files[0].patch.startswith("@@ -1 +1 @@\r\n-old first")
        assert diff_files[1].patch.startswith("@@ -1 +1 @@\r\n-old second")

    @staticmethod
    def _aggregate_diff_provider(patch_paths):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.diff_files = None
        provider.pr = MagicMock()
        provider._get_pr_file_content = MagicMock()
        diffstats = []
        for filename in ["src/first.py", "src/second.py"]:
            diffstat = MagicMock()
            diffstat.new.path = diffstat.old.path = filename
            diffstat.data = {"status": "modified", "lines_added": 1, "lines_removed": 1}
            diffstats.append(diffstat)
        provider.pr.diffstat.return_value = diffstats
        provider.pr.diff.return_value = "".join(
            f"diff --git a/{filename} b/{filename}\n"
            f"--- a/{filename}\n+++ b/{filename}\n@@ -1 +1 @@\n-old\n+new\n"
            for filename in patch_paths
        )
        return provider, diffstats

    def test_cold_filename_and_diff_pair_share_one_diffstat_acquisition(self):
        provider, diffstats = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        provider.pr.diffstat.side_effect = lambda: iter(diffstats)
        with patch("pr_agent.git_providers.bitbucket_provider.context", {}):
            assert provider.get_files() == ["src/first.py", "src/second.py"]
            files = provider.get_diff_files()
            assert provider.get_diff_files() is files

        assert [(file.filename, file.edit_type, file.num_plus_lines, file.num_minus_lines) for file in files] == [
            ("src/first.py", EDIT_TYPE.MODIFIED, 1, 1),
            ("src/second.py", EDIT_TYPE.MODIFIED, 1, 1),
        ]
        assert all(file.patch == "@@ -1 +1 @@\n-old\n+new\n" for file in files)
        provider.pr.diffstat.assert_called_once_with()
        provider.pr.diff.assert_called_once_with()

    def test_warm_context_filenames_do_not_supply_a_raw_diffstat(self):
        provider, _ = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        shared_names = ["shared.py"]
        with patch("pr_agent.git_providers.bitbucket_provider.context", {"git_files": shared_names}):
            assert provider.get_files() is shared_names
            provider.pr.diffstat.assert_not_called()
            files = provider.get_diff_files()

        assert [file.filename for file in files] == ["src/first.py", "src/second.py"]
        provider.pr.diffstat.assert_called_once_with()

    def test_successful_empty_filenames_discard_an_older_raw_handoff(self):
        provider, diffstats = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        provider.pr.diffstat.side_effect = [iter(diffstats), iter([]), iter([diffstats[1]])]
        provider.pr.diff.return_value = (
            "diff --git a/src/second.py b/src/second.py\n"
            "--- a/src/second.py\n+++ b/src/second.py\n@@ -1 +1 @@\n-old\n+new\n"
        )
        request_context = {}
        with patch("pr_agent.git_providers.bitbucket_provider.context", request_context):
            assert provider.get_files() == ["src/first.py", "src/second.py"]
            request_context["git_files"] = []
            assert provider.get_files() == []
            assert [file.filename for file in provider.get_diff_files()] == ["src/second.py"]

        assert provider.pr.diffstat.call_count == 3

    def test_filtered_empty_diff_is_consistent_within_a_command_and_reacquires_at_the_boundary(self):
        provider, _ = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        with (
            patch("pr_agent.git_providers.bitbucket_provider.context", {}),
            patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=[]),
        ):
            assert provider.get_files() == ["src/first.py", "src/second.py"]
            assert provider.get_diff_files() == []
            calls_after_first_diff = provider.pr.diffstat.call_count
            assert calls_after_first_diff == 1
            # The filtered-empty verdict is completed, so the second call in the command
            # is served from the cache instead of re-fetching (#4860).
            assert provider.get_diff_files() == []
            assert provider.pr.diffstat.call_count == calls_after_first_diff

            # The command boundary re-acquires, as every auto command gets a fresh scope.
            provider.reset_diff_cache_for_command()
            assert provider.get_diff_files() == []

        assert provider.pr.diffstat.call_count == calls_after_first_diff + 1

    def test_partial_filename_pagination_falls_back_without_partial_publication(self):
        provider, diffstats = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None

        def partial_page():
            yield diffstats[0]
            assert provider.git_files is None
            assert getattr(provider, "_pending_diffstat", None) is None
            raise RuntimeError("next page failed")

        provider.pr.diffstat.side_effect = [partial_page(), iter(diffstats), iter(diffstats)]
        with patch("pr_agent.git_providers.bitbucket_provider.context", {}):
            assert provider.get_files() == ["src/first.py", "src/second.py"]
            assert provider.pr.diffstat.call_count == 2
            assert [file.filename for file in provider.get_diff_files()] == ["src/first.py", "src/second.py"]
            assert provider.pr.diffstat.call_count == 2

    @pytest.mark.parametrize("recover", [False, True])
    def test_filename_conversion_stops_iteration_and_reacquires_in_fallback(self, recover):
        provider, diffstats = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        events = []
        malformed = SimpleNamespace(new=SimpleNamespace())

        def bad_page():
            events.append("start")
            yield malformed
            events.append("advanced past malformed filename")
            raise AssertionError("conversion must precede the next page")

        provider.pr.diffstat.side_effect = [bad_page(), iter(diffstats) if recover else bad_page()]
        request_context = {}
        with patch("pr_agent.git_providers.bitbucket_provider.context", request_context):
            if recover:
                assert provider.get_files() == ["src/first.py", "src/second.py"]
            else:
                with pytest.raises(AttributeError, match="path"):
                    provider.get_files()
                assert provider.git_files is None
                assert getattr(provider, "_pending_diffstat", None) is None
            assert request_context == {}

        assert provider.pr.diffstat.call_count == 2
        assert events == (["start"] if recover else ["start", "start"])

    def test_context_write_failure_keeps_the_complete_filename_result(self):
        provider, _ = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        request_context = MagicMock()
        request_context.get.return_value = None
        request_context.__setitem__.side_effect = RuntimeError("context write failed")
        with patch("pr_agent.git_providers.bitbucket_provider.context", request_context):
            assert provider.get_files() == ["src/first.py", "src/second.py"]
            provider.pr.diffstat.assert_called_once_with()
            assert [file.filename for file in provider.get_diff_files()] == ["src/first.py", "src/second.py"]
            provider.pr.diffstat.assert_called_once_with()

    def test_downstream_diff_failure_reacquires_after_a_filename_handoff(self):
        provider, _ = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        complete_patch = provider.pr.diff.return_value
        provider.pr.diff.side_effect = ["", complete_patch]
        with patch("pr_agent.git_providers.bitbucket_provider.context", {}):
            provider.get_files()
            with pytest.raises(IncompleteBitbucketPullRequestFilesError, match="changed-file inventory"):
                provider.get_diff_files()
            assert provider.diff_files is None
            calls_after_failure = provider.pr.diffstat.call_count
            assert calls_after_failure == 1
            assert [file.filename for file in provider.get_diff_files()] == ["src/first.py", "src/second.py"]

        assert provider.pr.diffstat.call_count == calls_after_failure + 1

    def test_warm_normalized_diff_discards_an_unused_raw_handoff(self):
        provider, _ = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        provider.git_files = None
        cached = [_added_file()]
        provider.diff_files = cached
        with patch("pr_agent.git_providers.bitbucket_provider.context", {}):
            provider.get_files()
            assert provider.get_diff_files() is cached

        provider.pr.diffstat.assert_called_once_with()
        provider.pr.diff.assert_not_called()
        assert getattr(provider, "_pending_diffstat", None) is None

    @pytest.mark.parametrize("patch_paths", [[], ["src/first.py"],
                                             ["src/first.py", "src/second.py", "src/third.py"]])
    def test_get_diff_files_rejects_inconsistent_aggregate_without_recovery_or_cache(self, patch_paths):
        provider, diffstats = self._aggregate_diff_provider(patch_paths)
        with patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats):
            with pytest.raises(IncompleteBitbucketPullRequestFilesError, match="changed-file inventory"):
                provider.get_diff_files()

        provider.pr.diff.assert_called_once_with()
        provider.pr.diffstat.assert_called_once_with()
        provider._get_pr_file_content.assert_not_called()
        assert provider.diff_files is None

    def test_get_diff_files_aligns_reordered_patches_by_path(self):
        provider, diffstats = self._aggregate_diff_provider(["src/second.py", "src/first.py"])
        provider.pr.diff.return_value = (
            provider.pr.diff.return_value
            .replace("-old\n+new\n", "-old second\n+new second\n", 1)
            .replace("-old\n+new\n", "-old first\n+new first\n", 1)
        )
        with patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats):
            files = provider.get_diff_files()

        assert [file.filename for file in files] == ["src/first.py", "src/second.py"]
        assert "+new first" in files[0].patch
        assert "+new second" in files[1].patch

    @pytest.mark.parametrize("header,paths", [
        ('diff --git "a/has space.py" "b/has space.py"', ("has space.py", "has space.py")),
        ('diff --git a/has space.py b/has space.py', ("has space.py", "has space.py")),
        (r'diff --git "a/caf\303\251.py" "b/caf\303\251.py"', ("café.py", "café.py")),
    ])
    def test_diff_header_paths_decode_quoted_git_paths(self, header, paths):
        assert _diff_header_paths(header + "\n") == paths

    @pytest.mark.parametrize("patch,paths", [
        (
            "diff --git a/old name.py b/new name.py\n"
            "similarity index 100%\n"
            "rename from old name.py\n"
            "rename to new name.py\n",
            ("old name.py", "new name.py"),
        ),
        (
            "diff --git a/old name.py b/new name.py\n"
            "similarity index 85%\n"
            "rename from old name.py\n"
            "rename to new name.py\n"
            "--- a/old name.py\n"
            "+++ b/new name.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n",
            ("old name.py", "new name.py"),
        ),
        (
            'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251 renamed.py"\n'
            "similarity index 100%\n"
            'rename from "caf\\303\\251.py"\n'
            'rename to "caf\\303\\251 renamed.py"\n',
            ("café.py", "café renamed.py"),
        ),
        (
            "diff --git a/old name.py b/new name.py\n"
            "--- a/old name.py\n"
            "+++ b/new name.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n",
            ("old name.py", "new name.py"),
        ),
        (
            "diff --git a/new name.py b/new name.py\n"
            "--- /dev/null\n"
            "+++ b/new name.py\n"
            "@@ -0,0 +1 @@\n"
            "+new\n",
            ("new name.py", "new name.py"),
        ),
        (
            "diff --git a/old name.py b/old name.py\n"
            "--- a/old name.py\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-old\n",
            ("old name.py", "old name.py"),
        ),
    ])
    def test_diff_header_paths_read_ambiguous_headers_from_patch_metadata(self, patch, paths):
        assert _diff_header_paths(patch) == paths

    def test_get_diff_files_keeps_renamed_file_with_space_in_path(self):
        diff_file = self._get_single_diff_file(
            "diff --git a/old name.py b/new name.py\n"
            "similarity index 100%\n"
            "rename from old name.py\n"
            "rename to new name.py\n",
            "renamed",
            0,
            0,
            "new name.py",
            "old name.py",
        )

        assert diff_file.filename == "new name.py"
        assert diff_file.old_filename == "old name.py"
        assert diff_file.edit_type == EDIT_TYPE.RENAMED

    def test_get_diff_files_preserves_old_filename_for_risk_checks_and_omits_for_non_renames(self):
        from pr_agent.algo.deterministic_risk import build_risk_checks

        renamed = self._get_single_diff_file(
            "diff --git a/.pr_agent.toml b/notes.py\n"
            "similarity index 90%\n"
            "rename from .pr_agent.toml\n"
            "rename to notes.py\n"
            "--- a/.pr_agent.toml\n"
            "+++ b/notes.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n",
            "renamed",
            1,
            1,
            "notes.py",
            ".pr_agent.toml",
        )
        added = self._get_single_diff_file(
            "diff --git a/added.py b/added.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/added.py\n"
            "@@ -0,0 +1 @@\n"
            "+x = 1\n",
            "added",
            1,
            0,
            "added.py",
            None,
        )
        removed = self._get_single_diff_file(
            "diff --git a/removed.py b/removed.py\n"
            "deleted file mode 100644\n"
            "--- a/removed.py\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-x = 1\n",
            "removed",
            0,
            1,
            None,
            "removed.py",
        )
        modified = self._get_single_diff_file(
            "diff --git a/app.py b/app.py\n"
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n",
            "modified",
            1,
            1,
            "app.py",
            "app.py",
        )

        assert renamed.old_filename == ".pr_agent.toml"
        assert added.old_filename is None
        assert removed.old_filename is None
        assert modified.old_filename is None

        risk = build_risk_checks([renamed])
        assert risk is not None
        assert any(entry["file"] == ".pr_agent.toml" for entry in risk["sensitive_paths"])

    @pytest.mark.parametrize("patch_paths", [
        ["src/first.py", "src/other.py"],
        ["src/first.py", "src/first.py"],
    ])
    def test_get_diff_files_rejects_same_count_wrong_or_duplicate_path(self, patch_paths):
        provider, diffstats = self._aggregate_diff_provider(patch_paths)
        with patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats):
            with pytest.raises(IncompleteBitbucketPullRequestFilesError):
                provider.get_diff_files()

        assert provider.diff_files is None

    def test_get_diff_files_aligns_ignored_files_before_completeness_check(self):
        provider, diffstats = self._aggregate_diff_provider(["src/second.py", "src/first.py"])
        settings = MagicMock()
        settings.get.return_value = True
        with (
            patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=[diffstats[1]]),
            patch("pr_agent.git_providers.bitbucket_provider.get_settings", return_value=settings),
        ):
            result = provider.get_diff_files()

        assert len(result) == 1
        assert result[0].filename == "src/second.py"
        assert result[0].patch == "@@ -1 +1 @@\n-old\n+new\n"
        assert provider.diff_files is result
        provider.pr.diff.assert_called_once_with()
        provider._get_pr_file_content.assert_not_called()

    def test_get_diff_files_retains_filtered_lockfile_name(self):
        provider, diffstats = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        diffstats[0].new.path = "pnpm-lock.yaml"
        diffstats[0].old.path = "pnpm-lock.yaml"
        provider.pr.diff.return_value = provider.pr.diff.return_value.replace("src/first.py", "pnpm-lock.yaml")
        with patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats):
            files = provider.get_diff_files()

        assert [file.filename for file in files] == ["src/second.py"]
        assert provider.get_filtered_diff_file_names() == ["pnpm-lock.yaml"]

    def test_get_diff_files_decodes_each_file_of_a_diff_that_is_not_all_utf8(self):
        provider, diffstats = self._aggregate_diff_provider([])
        diffstats[1].new.path = diffstats[1].old.path = "messages_de.properties"
        utf8_patch = "@@ -1,2 +1,2 @@\n # Grüße aus Köln – 你好\n-print('café')\n+print('café ☕')\n"
        latin1_patch = "@@ -1 +1 @@\n-greeting=Grüße\n+greeting=Schöne Grüße\n"
        raw_diff = (
            ("diff --git a/src/first.py b/src/first.py\n--- a/src/first.py\n+++ b/src/first.py\n"
             + utf8_patch).encode("utf-8")
            + ("diff --git a/messages_de.properties b/messages_de.properties\n"
               "--- a/messages_de.properties\n+++ b/messages_de.properties\n" + latin1_patch).encode("iso-8859-1")
        )
        # Like atlassian's PullRequest.diff(), which decodes the response bytes with the requested encoding.
        provider.pr.diff.side_effect = lambda encoding="utf-8": str(raw_diff, encoding)
        with patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats):
            files = provider.get_diff_files()

        assert [file.patch for file in files] == [utf8_patch, latin1_patch]
        assert provider.pr.diff.call_args_list == [call(), call(encoding="iso-8859-1")]

    def test_get_diff_files_keeps_utf8_text_when_the_first_diff_request_fails(self):
        provider, diffstats = self._aggregate_diff_provider(["src/first.py", "src/second.py"])
        raw_diff = provider.pr.diff.return_value.replace("+new\n", "+new café ☕\n").encode("utf-8")
        failures = [RequestsConnectionError("Connection reset by peer")]

        def diff(encoding="utf-8"):
            if failures:
                raise failures.pop()
            return str(raw_diff, encoding)

        provider.pr.diff.side_effect = diff
        with patch("pr_agent.git_providers.bitbucket_provider.filter_ignored", return_value=diffstats):
            files = provider.get_diff_files()

        assert [file.patch for file in files] == ["@@ -1 +1 @@\n-old\n+new café ☕\n"] * 2

    def test_get_repo_file_content_reads_from_target_branch(self):
        # Repo-context files must be read from the PR destination (target) branch,
        # matching the other providers.
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock(destination_branch="release-1.0")
        provider.get_pr_file_content = MagicMock(return_value="repo context")

        content = provider.get_repo_file_content("AGENTS.md")

        assert content == "repo context"
        provider.get_pr_file_content.assert_called_once_with("AGENTS.md", "release-1.0", propagate_errors=True)

    def test_get_repo_file_content_from_default_branch(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock(destination_branch="release-1.0")
        provider.get_repo_default_branch = MagicMock(return_value="main")
        provider.get_pr_file_content = MagicMock(return_value="repo context")

        content = provider.get_repo_file_content("AGENTS.md", from_default_branch=True)

        assert content == "repo context"
        provider.get_pr_file_content.assert_called_once_with("AGENTS.md", "main", propagate_errors=True)

    def test_get_repo_file_content_propagates_non_404_http_errors(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "workspace"
        provider.repo_slug = "repository"
        provider.headers = {"Authorization": "Bearer token"}
        provider.pr = MagicMock(destination_branch="main")
        response = MagicMock(status_code=500, text="upstream failure")
        response.raise_for_status.side_effect = HTTPError("500 Internal Server Error")

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            with pytest.raises(HTTPError, match="500 Internal Server Error"):
                provider.get_repo_file_content("AGENTS.md")

        response.raise_for_status.assert_called_once_with()

    def test_get_pr_file_content_propagates_non_404_http_errors_by_default(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "workspace"
        provider.repo_slug = "repository"
        provider.headers = {"Authorization": "Bearer token"}
        provider.pr = MagicMock(
            source_branch="feature",
            destination_branch="main",
            data={"destination": {"commit": {"hash": "base-sha"}}},
        )
        response = MagicMock(status_code=500, text="upstream failure")
        response.raise_for_status.side_effect = HTTPError("500 Internal Server Error")

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            with pytest.raises(HTTPError, match="500 Internal Server Error"):
                provider.get_pr_file_content("CHANGELOG.md", "main")

        response.raise_for_status.assert_called_once_with()

    def test_get_pr_file_content_strict_missing_file_is_empty(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "workspace"
        provider.repo_slug = "repository"
        provider.headers = {"Authorization": "Bearer token"}
        provider.pr = MagicMock(
            source_branch="feature",
            destination_branch="main",
            data={"destination": {"commit": {"hash": "base-sha"}}},
        )
        response = MagicMock(status_code=404, text="not found")

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            assert provider.get_pr_file_content("CHANGELOG.md", "main", propagate_errors=True) == ""

        response.raise_for_status.assert_not_called()

    @pytest.mark.parametrize("comment", [{"id": 123}, 123, "123"])
    def test_remove_comment_accepts_returned_comment_or_stored_id(self, comment):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()

        provider.remove_comment(comment)

        provider.pr.delete.assert_called_once_with("comments/123")

    def test_remove_comment_deletes_issue_comment_through_the_client(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        cloud_comment = MagicMock()
        cloud_comment.raw = "failure notice"
        provider.pr = MagicMock()
        provider.pr.comments.return_value = [cloud_comment]

        [comment] = provider.get_issue_comments()
        provider.remove_comment(comment)

        cloud_comment.delete.assert_called_once_with()
        provider.pr.delete.assert_not_called()

    def test_remove_comment_deletes_unwrapped_cloud_comment_through_the_client(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()
        cloud_comment = MagicMock()

        provider.remove_comment(cloud_comment)

        cloud_comment.delete.assert_called_once_with()
        provider.pr.delete.assert_not_called()

    @pytest.mark.parametrize("comment", [None, True, ""])
    def test_remove_comment_does_not_delete_invalid_reference(self, comment):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()

        provider.remove_comment(comment)

        provider.pr.delete.assert_not_called()

    def test_persistent_review_update_does_not_duplicate_when_status_message_fails(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()
        provider.max_comment_length = 32768
        provider.get_latest_commit_url = MagicMock(return_value="https://bitbucket.org/c/abc")
        provider.get_comment_url = MagicMock(return_value="https://bitbucket.org/n/1")

        header = "## PR Review"
        existing = MagicMock()
        existing.raw = f"{header}\n\nprevious review"
        provider.pr.comments.return_value = [existing]

        def publish_comment(body):
            if "updated to latest commit" in body:
                raise Exception("status publish failed")
            return MagicMock()

        provider.publish_comment = MagicMock(side_effect=publish_comment)

        with patch("pr_agent.git_providers.git_provider.get_logger") as mock_get_logger:
            provider.publish_persistent_comment(f"{header}\n\nnew review",
                                                initial_header=header,
                                                update_header=True,
                                                final_update_message=True)

        existing.update.assert_called_once()
        provider.publish_comment.assert_called_once()
        assert "updated to latest commit" in provider.publish_comment.call_args.args[0]
        mock_get_logger.return_value.opt.assert_called_once_with(exception=True)
        mock_get_logger.return_value.opt.return_value.warning.assert_called_once_with(
            "Failed to publish persistent review update message; review was already updated")

    def test_persistent_review_update_falls_back_when_edit_fails(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()
        provider.max_comment_length = 32768
        provider.get_latest_commit_url = MagicMock(return_value="https://bitbucket.org/c/abc")
        provider.get_comment_url = MagicMock(return_value="https://bitbucket.org/n/1")

        header = "## PR Review"
        new_review = f"{header}\n\nnew review"
        existing = MagicMock()
        existing.raw = f"{header}\n\nprevious review"
        existing.update.side_effect = Exception("edit failed")
        provider.pr.comments.return_value = [existing]
        provider.publish_comment = MagicMock()

        provider.publish_persistent_comment(new_review,
                                            initial_header=header,
                                            update_header=True,
                                            final_update_message=True)

        existing.update.assert_called_once()
        provider.publish_comment.assert_called_once_with(new_review)

    def _make_persistent_provider(self, comments):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()
        provider.pr.comments.return_value = comments
        provider.max_comment_length = 32768
        provider.get_latest_commit_url = MagicMock(
            return_value="https://bitbucket.org/commit/abc"
        )
        provider.get_comment_url = MagicMock(
            return_value="https://bitbucket.org/comment/1"
        )
        provider.publish_comment = MagicMock()
        return provider

    def test_persistent_review_migrates_legacy_heading_to_stable_identity(self):
        legacy = MagicMock()
        legacy.raw = "## PR Reviewer Guide 🔍\n\nprevious review"
        provider = self._make_persistent_provider([legacy])

        provider.publish_persistent_comment(
            "## Guideline Compliance Check 🔍\n\nnew review",
            initial_header="## Guideline Compliance Check 🔍",
            update_header=True,
            final_update_message=False,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )

        legacy.update.assert_called_once()
        updated_body = legacy.update.call_args.kwargs["content"]["raw"]
        assert updated_body.startswith("## Guideline Compliance Check 🔍\n\n")
        assert "[pr-agent:review:full]: https://github.com/The-PR-Agent/pr-agent" in updated_body
        provider.publish_comment.assert_not_called()

    def test_persistent_review_prefers_marked_comment_over_legacy_comment(self):
        legacy = MagicMock()
        legacy.raw = "## PR Reviewer Guide 🔍\n\nlegacy review"
        marked = MagicMock()
        marked.raw = (
            "## Old Custom Heading 🔍\n\n"
            f"{PRReviewIdentity.REGULAR.value}\n\nmarked review"
        )
        provider = self._make_persistent_provider([legacy, marked])

        provider.publish_persistent_comment(
            "## New Custom Heading 🔍\n\nnew review",
            initial_header="## New Custom Heading 🔍",
            update_header=True,
            final_update_message=False,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )

        marked.update.assert_called_once()
        legacy.update.assert_not_called()

    def test_persistent_review_does_not_match_quoted_identity(self):
        unrelated = MagicMock()
        unrelated.raw = (
            "## Human comment\n\n"
            f"{PRReviewHeader.REGULAR.value} 🔍\n"
            "quoted review\nmore context\n"
            f"{PRReviewIdentity.REGULAR.value}\n"
        )
        provider = self._make_persistent_provider([unrelated])

        provider.publish_persistent_comment(
            "## New Custom Heading 🔍\n\nnew review",
            initial_header="## New Custom Heading 🔍",
            update_header=True,
            final_update_message=False,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )

        unrelated.put.assert_not_called()
        provider.publish_comment.assert_called_once()
        assert "[pr-agent:review:full]: https://github.com/The-PR-Agent/pr-agent" in (
            provider.publish_comment.call_args.args[0]
        )

    def test_nonreview_persistent_comment_requires_header_at_start(self):
        existing = MagicMock()
        existing.raw = "Configuration prefix\n## PR-Agent Configuration\nbody"
        provider = self._make_persistent_provider([existing])

        provider.publish_persistent_comment(
            "## PR-Agent Configuration\nnew body",
            initial_header="## PR-Agent Configuration",
            update_header=False,
            final_update_message=False,
        )

        existing.update.assert_not_called()
        provider.publish_comment.assert_called_once_with(
            "## PR-Agent Configuration\nnew body"
        )

    def test_publish_inline_comment_maps_payload_correctly(self):
        provider = self._provider_for_code_suggestions()
        response = self._inline_comment_response(201)

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            result = provider.publish_inline_comment("looks good", "src/example.py", 42)

        assert result is True
        request.assert_called_once_with(
            "POST",
            provider.bitbucket_comment_api_url,
            data='{"content": {"raw": "looks good"}, "inline": {"to": 42, "path": "src/example.py"}}',
            headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_publish_inline_comment_resolves_line_text_to_line_number(self):
        # The GitProvider contract passes the line's text, as the other providers already accept.
        provider = self._provider_for_code_suggestions()
        provider.get_diff_files = MagicMock(return_value=[_added_file()])
        response = self._inline_comment_response(201)

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            result = provider.publish_inline_comment("looks good", "src/example.py", "b = 2")

        assert result is True
        request.assert_called_once_with(
            "POST",
            provider.bitbucket_comment_api_url,
            data='{"content": {"raw": "looks good"}, "inline": {"to": 2, "path": "src/example.py"}}',
            headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_publish_inline_comment_does_not_post_when_line_text_is_not_in_the_diff(self):
        provider = self._provider_for_code_suggestions()
        provider.get_diff_files = MagicMock(return_value=[_added_file()])

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as request:
            result = provider.publish_inline_comment("looks good", "src/example.py", "no such line")

        assert result is False
        request.assert_not_called()

    def test_publish_code_suggestions_reports_success(self):
        provider = self._provider_for_code_suggestions()
        responses = [self._inline_comment_response(201), self._inline_comment_response(201)]

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", side_effect=responses) as request:
            result = provider.publish_code_suggestions([
                self._code_suggestion(2),
                self._code_suggestion(3),
            ])

        assert result is True
        assert request.call_count == 2
        for response in responses:
            response.raise_for_status.assert_called_once_with()

    @pytest.mark.parametrize(
        ("separator", "suffix"),
        [("", ""), ("\f", ""), ("\u2028", ""), ("", "\f"), ("", "\u2028")],
        ids=["backslashes", "form-feed", "unicode-separator", "trailing-form-feed", "trailing-unicode-separator"],
    )
    def test_publish_code_suggestions_preserves_source_characters_in_diff(self, separator, suffix):
        provider = self._provider_for_code_suggestions()
        provider.publish_inline_comments = MagicMock(return_value=True)
        suggestion = self._code_suggestion(2)
        existing_code = f'pattern = r"\\w+{separator}"{suffix}'
        improved_code = f'pattern = r"\\d+{separator}"{suffix}'
        suggestion["body"] = f"```suggestion\n{improved_code}\n```"
        suggestion["original_suggestion"] = {
            "existing_code": existing_code,
            "improved_code": improved_code,
        }

        result = provider.publish_code_suggestions([suggestion])

        assert result is True
        post_parameters = provider.publish_inline_comments.call_args.args[0]
        assert len(post_parameters) == 1
        assert f"-{existing_code}" in post_parameters[0]["body"]
        assert f"+{improved_code}" in post_parameters[0]["body"]

    @pytest.mark.parametrize("at_limit", [False, True])
    def test_publish_code_suggestion_keeps_mixed_line_endings_inside_diff_fence(self, at_limit):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(2, 3)
        existing_code = "Run:\r```bash\rmake run\r```\nContinue."
        improved_code = "Run:\n```bash\nmake test\n```\nContinue."
        suggestion["relevant_file"] = "README.md"
        expected = (
            "\n\n~~~diff\n-Run:\r```bash\rmake run\r```\n+Run:\n+```bash\n+make test\n+```\n Continue.\n~~~"
        )
        provider.max_comment_length = 31_000
        prefix = "x" * (provider.max_comment_length - len(expected)) if at_limit else ""
        suggestion["body"] = f"{prefix}````suggestion\n{improved_code}\n````"
        suggestion["original_suggestion"] = {"existing_code": existing_code, "improved_code": improved_code}

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   return_value=self._inline_comment_response(201)) as request:
            assert provider.publish_code_suggestions([suggestion]) is True

        request.assert_called_once()
        payload = json.loads(request.call_args.kwargs["data"])
        assert payload["content"]["raw"] == prefix + expected
        assert payload["inline"] == {"start_to": 2, "to": 3, "path": "README.md"}

    def test_publish_code_suggestions_reports_http_failures(self):
        provider = self._provider_for_code_suggestions()
        responses = [self._inline_comment_response(403), self._inline_comment_response(500)]

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", side_effect=responses) as request:
            result = provider.publish_code_suggestions([
                self._code_suggestion(2),
                self._code_suggestion(3),
            ])

        assert result is False
        assert request.call_count == 2
        for response in responses:
            response.raise_for_status.assert_called_once_with()

    def test_publish_code_suggestions_reports_success_on_partial_http_failure(self):
        provider = self._provider_for_code_suggestions()
        responses = [
            self._inline_comment_response(201),
            self._inline_comment_response(500),
            self._inline_comment_response(201),
        ]

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", side_effect=responses) as request:
            result = provider.publish_code_suggestions([
                self._code_suggestion(1),
                self._code_suggestion(2),
                self._code_suggestion(3),
            ])

        assert result is True
        assert request.call_count == 3

    def test_publish_code_suggestions_reports_transport_failure(self):
        provider = self._provider_for_code_suggestions()

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=RuntimeError("transport failed")) as request:
            result = provider.publish_code_suggestions([self._code_suggestion(3)])

        assert result is False
        request.assert_called_once()

    def test_publish_code_suggestions_reports_success_on_partial_transport_failure(self):
        provider = self._provider_for_code_suggestions()
        responses = [
            self._inline_comment_response(201),
            RuntimeError("transport failed"),
            self._inline_comment_response(201),
        ]

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", side_effect=responses) as request:
            result = provider.publish_code_suggestions([
                self._code_suggestion(1),
                self._code_suggestion(2),
                self._code_suggestion(3),
            ])

        assert result is True
        assert request.call_count == 3

    def test_publish_code_suggestions_treats_empty_list_as_successful_noop(self):
        provider = self._provider_for_code_suggestions()

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as request:
            result = provider.publish_code_suggestions([])

        assert result is True
        request.assert_not_called()

    def test_publish_code_suggestions_treats_unpublishable_list_as_successful_noop(self):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(3)
        suggestion["relevant_lines_start"] = -1

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as request:
            result = provider.publish_code_suggestions([suggestion])

        assert result is True
        request.assert_not_called()

    def test_publish_code_suggestions_anchors_a_multi_line_suggestion_to_the_whole_range(self):
        provider = self._provider_for_code_suggestions()
        response = self._inline_comment_response(201)

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            result = provider.publish_code_suggestions([self._code_suggestion(10, 16)])

        assert result is True
        request.assert_called_once_with(
            "POST",
            provider.bitbucket_comment_api_url,
            data='{"content": {"raw": "**Suggestion:** fix it"}, '
                 '"inline": {"start_to": 10, "to": 16, "path": "src/example.py"}}',
            headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_publish_code_suggestions_keeps_a_single_line_suggestion_on_one_line(self):
        provider = self._provider_for_code_suggestions()
        response = self._inline_comment_response(201)

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            result = provider.publish_code_suggestions([self._code_suggestion(2)])

        assert result is True
        request.assert_called_once_with(
            "POST",
            provider.bitbucket_comment_api_url,
            data='{"content": {"raw": "**Suggestion:** fix it"}, "inline": {"to": 2, "path": "src/example.py"}}',
            headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    @pytest.mark.parametrize("end", [{"line": 7}, {"line": 6}, {"line": None}, {}],
                             ids=["end equal", "end below", "end null", "end absent"])
    def test_publish_inline_comments_stays_single_line_without_a_real_range(self, end):
        # Only a genuine span may become 'start_to'; everything else stays a single-line comment.
        provider = self._provider_for_code_suggestions()
        response = self._inline_comment_response(201)
        comment = {"body": "watch out", "path": "src/example.py", "start_line": 7, **end}

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            result = provider.publish_inline_comments([comment])

        assert result is True
        request.assert_called_once_with(
            "POST",
            provider.bitbucket_comment_api_url,
            data='{"content": {"raw": "watch out"}, "inline": {"to": 7, "path": "src/example.py"}}',
            headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_publish_inline_comments_truncates_a_multi_line_body(self):
        provider = self._provider_for_code_suggestions()
        provider.max_comment_length = 10
        response = self._inline_comment_response(201)
        comment = {"body": "x" * 50, "path": "src/example.py", "start_line": 3, "line": 5}

        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response) as request:
            result = provider.publish_inline_comments([comment])

        assert result is True
        request.assert_called_once_with(
            "POST",
            provider.bitbucket_comment_api_url,
            data='{"content": {"raw": "xxxxxxx..."}, '
                 '"inline": {"start_to": 3, "to": 5, "path": "src/example.py"}}',
            headers=provider.headers,
            timeout=DEFAULT_HTTP_REQUEST_TIMEOUT,
        )

    def test_get_issue_comments_normalizes_cloud_comments(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()

        comment = MagicMock()
        comment.raw = "## PR Review\n\nreview body"
        provider.pr.comments.return_value = [comment]

        comments = provider.get_issue_comments()

        assert len(comments) == 1
        assert comments[0].body == "## PR Review\n\nreview body"
        assert comments[0]._cloud_comment is comment

    def test_persistent_review_update_links_status_to_existing_cloud_comment(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.pr = MagicMock()
        provider.max_comment_length = 32_768
        provider.get_latest_commit_url = MagicMock(return_value="https://bitbucket.org/acme/repo/commits/head")
        provider.publish_comment = MagicMock(return_value={"id": 8})

        header = "## PR Review"
        identity = PRReviewIdentity.REGULAR.value
        comment_url = "https://bitbucket.org/acme/repo/pull-requests/1#comment-7"
        existing = MagicMock()
        existing.raw = f"{header}\n\n{identity}\n\nprevious review"
        existing.data = {"links": {"html": {"href": comment_url}}}
        provider.pr.comments.return_value = [existing]

        provider.publish_persistent_comment(
            f"{header}\n\n{identity}\n\nupdated review",
            initial_header=header,
            final_update_message=True,
            identity_marker=identity,
        )

        provider.publish_comment.assert_called_once_with(
            f"**[Persistent review]({comment_url})** updated to latest commit "
            "https://bitbucket.org/acme/repo/commits/head"
        )


    def test_get_languages_returns_empty_map_when_repo_has_no_language(self):
        # Bitbucket Cloud reports "language": null for repos it cannot classify;
        # get_languages() must not emit a {None: 0} key or sort_files_by_main_languages()
        # crashes on None.lower() (issue #3340).
        repo = MagicMock()
        repo.get_data.side_effect = lambda key: None
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.repo = repo

        assert provider.get_languages() == {}

    def test_get_languages_includes_detected_language(self):
        repo = MagicMock()
        repo.get_data.side_effect = lambda key: "Python"
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.repo = repo

        assert provider.get_languages() == {"Python": 0}

class TestBitbucketServerProvider:
    @staticmethod
    def _diff_provider(version, changes):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.diff_files = None
        provider._pr_changes = None
        provider.pr = SimpleNamespace(fromRef={"latestCommit": "head"}, toRef={"latestCommit": "target"})
        provider.pr_url = "https://git.example.com/projects/AAA/repos/my-repo/pull-requests/1"
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.pr_num = 1
        provider.bitbucket_api_version = parse_version(version) if version else None
        provider.bitbucket_client = MagicMock()
        provider.bitbucket_client.get.return_value = {"id": "merge-base"}
        provider.bitbucket_client.get_pull_requests_commits.return_value = [
            {"id": "head", "parents": [{"id": "parent-base"}]}
        ]
        provider.bitbucket_client.get_commits.return_value = []
        provider.bitbucket_client.get_pull_requests_changes.return_value = changes
        provider.get_file = MagicMock(side_effect=lambda path, ref, **_: f"{path}@{ref}\n")
        return provider

    @pytest.mark.parametrize("version,changes,ignored,invalid", [
        (None, [], False, []),
        ("6.0", [{"path": {"toString": "new.py"}, "type": "ADD"}], False, []),
        ("7.0", [{"path": {"toString": "ignored.py"}, "type": "MODIFY"}], True, []),
        ("8.15", [{"path": {"toString": "image.png"}, "type": "MODIFY"}], False, ["image.png"]),
        ("8.16", [{"path": {"toString": "new.py"}, "type": "ADD"}], False, []),
    ])
    def test_get_diff_files_skips_base_without_retained_base_consumer(
        self, version, changes, ignored, invalid, monkeypatch
    ):
        provider = self._diff_provider(version, changes)
        if ignored:
            monkeypatch.setitem(global_settings.ignore, "glob", ["ignored.py"])

        files = provider.get_diff_files()

        assert [file.filename for file in files] == (["new.py"] if changes and not ignored and not invalid else [])
        assert provider.filtered_diff_file_names == invalid
        provider.bitbucket_client.get_pull_requests_commits.assert_not_called()
        provider.bitbucket_client.get_commits.assert_not_called()
        provider.bitbucket_client.get.assert_not_called()
        if files:
            provider.get_file.assert_called_once_with("new.py", "head", missing_is_error=True)
            assert files[0].base_file == ""
            assert files[0].head_file == "new.py@head\n"
            assert files[0].edit_type == EDIT_TYPE.ADDED
        else:
            provider.get_file.assert_not_called()

    @pytest.mark.parametrize("version,change_type,expected_reads,edit_type,old_filename", [
        ("8.16", "DELETE", [call("new.py", "merge-base")], EDIT_TYPE.DELETED, None),
        ("8.16", "MOVE", [call("old.py", "merge-base"), call("new.py", "head")], EDIT_TYPE.RENAMED, "old.py"),
        ("8.16", "RENAME", [call("old.py", "merge-base"), call("new.py", "head")], EDIT_TYPE.RENAMED, "old.py"),
        ("8.16", "MODIFY", [call("new.py", "merge-base"), call("new.py", "head")], EDIT_TYPE.MODIFIED, None),
        (None, "UNKNOWN", [call("new.py", "parent-base"), call("new.py", "head")], EDIT_TYPE.MODIFIED, None),
    ])
    def test_get_diff_files_retained_types_resolve_base_once(
        self, version, change_type, expected_reads, edit_type, old_filename
    ):
        provider = self._diff_provider(version, [
            {"path": {"toString": "new.py"}, "srcPath": {"toString": "old.py"}, "type": change_type}
        ])

        files = provider.get_diff_files()

        if version:
            provider.bitbucket_client.get.assert_called_once_with(provider._get_merge_base())
        else:
            provider.bitbucket_client.get.assert_not_called()
            provider.bitbucket_client.get_pull_requests_commits.assert_called_once_with("AAA", "my-repo", 1)
        provider.get_file.assert_has_calls([call(*read.args, missing_is_error=True) for read in expected_reads])
        assert provider.get_file.call_count == len(expected_reads)
        assert files[0].edit_type == edit_type
        assert files[0].old_filename == old_filename
        assert files[0].base_file == f"{expected_reads[0].args[0]}@{expected_reads[0].args[1]}\n"

    def test_get_diff_files_mixed_add_then_modify_preserves_order_and_resolves_base_first(self):
        changes = [
            {"path": {"toString": "added.py"}, "type": "ADD"},
            {"path": {"toString": "changed.py"}, "type": "MODIFY"},
        ]
        provider = self._diff_provider("8.15", changes)
        events = []
        provider.bitbucket_client.get_pull_requests_commits.side_effect = lambda *args: events.append("base") or [
            {"id": "head", "parents": [{"id": "parent-base"}]}
        ]
        provider.get_file.side_effect = lambda path, ref, **_: events.append(f"content:{path}") or f"{path}@{ref}\n"

        files = provider.get_diff_files()

        assert events == ["base", "content:added.py", "content:changed.py", "content:changed.py"]
        provider.bitbucket_client.get_commits.assert_called_once_with("AAA", "my-repo", "parent-base", "target")
        assert [file.filename for file in files] == ["added.py", "changed.py"]
        assert [file.edit_type for file in files] == [EDIT_TYPE.ADDED, EDIT_TYPE.MODIFIED]
        assert files[0].base_file == ""
        assert files[1].base_file == "changed.py@parent-base\n"
        assert provider.get_diff_files() is files
        provider.bitbucket_client.get_pull_requests_changes.assert_called_once()

    def test_get_diff_files_base_error_precedes_all_content_reads(self):
        provider = self._diff_provider("8.16", [
            {"path": {"toString": "added.py"}, "type": "ADD"},
            {"path": {"toString": "changed.py"}, "type": "MODIFY"},
        ])
        provider.bitbucket_client.get.side_effect = RuntimeError("base failed")

        with pytest.raises(RuntimeError, match="base failed"):
            provider.get_diff_files()

        provider.get_file.assert_not_called()
        assert provider.diff_files is None

    def test_get_diff_files_change_error_precedes_base_request(self):
        provider = self._diff_provider("8.16", [])
        provider.bitbucket_client.get_pull_requests_changes.side_effect = RuntimeError("changes failed")
        provider.bitbucket_client.get.side_effect = RuntimeError("base failed")

        with pytest.raises(RuntimeError, match="changes failed"):
            provider.get_diff_files()

        provider.bitbucket_client.get.assert_not_called()
        provider.get_file.assert_not_called()

    def test_get_diff_files_truthy_cache_and_empty_result_cache_behavior(self):
        provider = self._diff_provider("8.16", [])
        cached = [_added_file()]
        provider.diff_files = cached
        assert provider.get_diff_files() is cached
        provider.bitbucket_client.get_pull_requests_changes.assert_not_called()

        provider.diff_files = None
        assert provider.get_diff_files() == []
        assert provider.get_diff_files() == []
        provider.bitbucket_client.get_pull_requests_changes.assert_called_once()
        provider.bitbucket_client.get.assert_not_called()

    @staticmethod
    def _code_suggestion(line: int):
        return {
            "body": "**Suggestion:** fix it",
            "relevant_file": "src/example.py",
            "relevant_lines_start": line,
            "relevant_lines_end": line,
        }

    @staticmethod
    def _provider_for_code_suggestions():
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.pr_num = 1
        provider.bitbucket_client = MagicMock()
        return provider

    @staticmethod
    def _persistent_provider(
        pr_url="https://git.example.com/bitbucket/projects/AAA/repos/my-repo/pull-requests/1",
        workspace_slug="AAA",
    ):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = workspace_slug
        provider.repo_slug = "my-repo"
        provider.pr_num = 1
        provider.pr_url = pr_url
        provider.pr = SimpleNamespace(fromRef={"latestCommit": "deadbeef12345678"})
        provider.bitbucket_client = MagicMock()
        provider.bitbucket_client.get_pull_requests_activities.return_value = []
        return provider

    @staticmethod
    def _comment_activity(body, comment_id=7, version=3, **comment_fields):
        comment = {
            "id": comment_id,
            "version": version,
            "text": body,
            "author": {"name": "pr-agent"},
            **comment_fields,
        }
        return {"action": "COMMENTED", "comment": comment}

    def test_parse_pr_url(self):
        url = "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1"
        workspace_slug, repo_slug, pr_number = BitbucketServerProvider._parse_pr_url(url)
        assert workspace_slug == "AAA"
        assert repo_slug == "my-repo"
        assert pr_number == 1

    def test_parse_pr_url_with_users(self):
        url = "https://bitbucket.company-server.url/users/username/repos/my-repo/pull-requests/1"
        workspace_slug, repo_slug, pr_number = BitbucketServerProvider._parse_pr_url(url)
        assert workspace_slug == "~username"
        assert repo_slug == "my-repo"
        assert pr_number == 1

    @pytest.mark.parametrize(
        ("pr_url", "server_url"),
        [
            (
                "https://git.example.com/projects/PROJ/repos/repo/pull-requests/7",
                "https://git.example.com",
            ),
            (
                "https://git.example.com/users/alice/repos/repo/pull-requests/7",
                "https://git.example.com",
            ),
            (
                "https://git.example.com/bitbucket/projects/PROJ/repos/repo/pull-requests/7",
                "https://git.example.com/bitbucket",
            ),
            (
                "https://git.example.com/bitbucket/users/alice/repos/repo/pull-requests/7",
                "https://git.example.com/bitbucket",
            ),
            (
                "http://git.example.com:7990/apps/bitbucket/projects/PROJ/repos/repo/pull-requests/7",
                "http://git.example.com:7990/apps/bitbucket",
            ),
            (
                "http://git.example.com:7990/apps/bitbucket/users/alice/repos/repo/pull-requests/7/?tab=overview#comment-1",
                "http://git.example.com:7990/apps/bitbucket",
            ),
        ],
    )
    def test_parse_bitbucket_server_url(self, pr_url, server_url):
        assert BitbucketServerProvider._parse_bitbucket_server(pr_url) == server_url

    @pytest.mark.parametrize(
        ("pr_url", "server_url", "workspace_slug"),
        [
            (
                "https://git.example.com/projects/PROJ/repos/repo/pull-requests/7",
                "https://git.example.com",
                "PROJ",
            ),
            (
                "https://git.example.com/users/alice/repos/repo/pull-requests/7",
                "https://git.example.com",
                "~alice",
            ),
            (
                "https://git.example.com/bitbucket/projects/PROJ/repos/repo/pull-requests/7",
                "https://git.example.com/bitbucket",
                "PROJ",
            ),
            (
                "https://git.example.com/bitbucket/users/alice/repos/repo/pull-requests/7",
                "https://git.example.com/bitbucket",
                "~alice",
            ),
        ],
    )
    def test_constructor_uses_pr_context_path_for_api_client(self, pr_url, server_url, workspace_slug):
        bitbucket_client = MagicMock(Bitbucket)
        bitbucket_client.get.return_value = {"version": "8.16"}
        bitbucket_client.get_pull_request.return_value = {}

        with patch(
            "pr_agent.git_providers.bitbucket_server_provider.Bitbucket",
            return_value=bitbucket_client,
        ) as bitbucket_class:
            provider = BitbucketServerProvider(pr_url)

        assert provider.bitbucket_server_url == server_url
        assert provider.workspace_slug == workspace_slug
        assert bitbucket_class.call_args.kwargs["url"] == server_url
        bitbucket_client.get.assert_called_once_with("rest/api/1.0/application-properties")
        bitbucket_client.get_pull_request.assert_called_once_with(workspace_slug, "repo", pull_request_id=7)

    @pytest.mark.parametrize(
        ("pr_url", "parsed_pr", "server_url"),
        [
            (
                "https://git.example.com/projects/PROJ/repos/users/pull-requests/7",
                ("PROJ", "users", 7),
                "https://git.example.com",
            ),
            (
                "https://git.example.com/projects/~ALICE/repos/users/pull-requests/7",
                ("~ALICE", "users", 7),
                "https://git.example.com",
            ),
            (
                "https://git.example.com/users/alice/repos/projects/pull-requests/7",
                ("~alice", "projects", 7),
                "https://git.example.com",
            ),
            (
                "https://git.example.com/bitbucket/users/alice/repos/projects/pull-requests/7/overview",
                ("~alice", "projects", 7),
                "https://git.example.com/bitbucket",
            ),
            (
                "https://git.example.com/projects/projects/PROJ/repos/repo/pull-requests/7",
                ("PROJ", "repo", 7),
                "https://git.example.com/projects",
            ),
        ],
    )
    def test_parse_urls_with_segments_named_projects_or_users(self, pr_url, parsed_pr, server_url):
        assert BitbucketServerProvider._parse_pr_url(pr_url) == parsed_pr
        assert BitbucketServerProvider._parse_bitbucket_server(pr_url) == server_url

    def test_constructor_reads_project_of_repository_named_users(self):
        bitbucket_client = MagicMock(Bitbucket)
        bitbucket_client.get.return_value = {"version": "8.16"}
        bitbucket_client.get_pull_request.return_value = {}

        with patch(
            "pr_agent.git_providers.bitbucket_server_provider.Bitbucket",
            return_value=bitbucket_client,
        ):
            provider = BitbucketServerProvider("https://git.example.com/projects/PROJ/repos/users/pull-requests/7")

        assert provider.workspace_slug == "PROJ"
        bitbucket_client.get_pull_request.assert_called_once_with("PROJ", "users", pull_request_id=7)

    def test_get_issue_comments_normalizes_top_level_comments_from_all_activities(self):
        provider = self._persistent_provider()
        provider.bitbucket_client.get_pull_requests_activities.return_value = iter([
            {"action": "OPENED"},
            {"action": "COMMENTED", "comment": None},
            self._comment_activity("missing version", version=None),
            self._comment_activity("reply", comment_id=8, parent={"id": 7}),
            self._comment_activity("inline", comment_id=9, anchor={"line": 4}),
            self._comment_activity("deleted", comment_id=10, state="DELETED"),
            self._comment_activity("first review", comment_id=11, version=2),
            self._comment_activity("second review", comment_id=12, version=5, author={"slug": "review-bot"}),
        ])

        comments = provider.get_issue_comments()

        assert provider.is_supported("get_issue_comments") is True
        assert provider.supports_review_comment_identity() is True
        assert [(comment.id, comment.version, comment.body, comment.user.login) for comment in comments] == [
            (11, 2, "first review", "pr-agent"),
            (12, 5, "second review", "review-bot"),
        ]
        provider.bitbucket_client.get_pull_requests_activities.assert_called_once_with("AAA", "my-repo", 1, limit=100)

    @pytest.mark.parametrize("activity_ids", [(100, 200), (200, 100)])
    def test_get_issue_comments_uses_oldest_first_contract(self, activity_ids):
        provider = self._persistent_provider()
        provider.bitbucket_client.get_pull_requests_activities.return_value = [
            self._comment_activity("review", comment_id=comment_id)
            for comment_id in activity_ids
        ]

        comments = provider.get_issue_comments()

        assert [comment.id for comment in comments] == [100, 200]

    @pytest.mark.parametrize("activity_ids", [(100, 200), (200, 100)])
    def test_get_issue_comments_newest_first_uses_comment_id(self, activity_ids):
        provider = self._persistent_provider()
        provider.bitbucket_client.get_pull_requests_activities.return_value = [
            self._comment_activity("review", comment_id=comment_id)
            for comment_id in activity_ids
        ]

        comments = provider.get_issue_comments_newest_first()

        assert [comment.id for comment in comments] == [200, 100]

    def test_persistent_review_creates_once_then_updates_the_same_comment(self):
        provider = self._persistent_provider()
        provider.bitbucket_client.add_pull_request_comment.return_value = {"id": 7, "version": 0}
        header = "## Team Review 🔍"

        provider.publish_persistent_comment(
            f"{header}\n\nfirst review",
            initial_header=header,
            final_update_message=False,
            as_thread=True,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )
        first_body = provider.bitbucket_client.add_pull_request_comment.call_args.args[3]
        html_marker, *_, markdown_marker = hidden_marker_forms(PRReviewIdentity.REGULAR.value)
        assert first_body == f"{header}\n\n{markdown_marker}\n\nfirst review"
        provider.bitbucket_client.get_pull_requests_activities.return_value = [
            self._comment_activity(first_body),
        ]

        updated = provider.publish_persistent_comment(
            f"{header}\n\nsecond review",
            initial_header=header,
            final_update_message=False,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )

        assert updated.id == 7
        provider.bitbucket_client.add_pull_request_comment.assert_called_once()
        provider.bitbucket_client.update_pull_request_comment.assert_called_once()
        update_args = provider.bitbucket_client.update_pull_request_comment.call_args.args
        assert update_args[:4] == ("AAA", "my-repo", 1, 7)
        assert update_args[5] == 3
        assert markdown_marker in update_args[4]
        assert html_marker not in update_args[4]
        assert "second review" in update_args[4]

    @pytest.mark.parametrize("previous_body", [
        "## PR Reviewer Guide 🔍\n\nprevious review",
        f"## Custom Review 🔍\n\n{PRReviewIdentity.REGULAR.value}\n\nprevious review",
    ], ids=["legacy-heading", "html-marker"])
    def test_persistent_review_migrates_to_markdown_identity(self, previous_body):
        provider = self._persistent_provider()
        provider.bitbucket_client.get_pull_requests_activities.return_value = [
            self._comment_activity(previous_body),
        ]

        provider.publish_persistent_comment(
            "## Team Review 🔍\n\nnew review",
            initial_header="## Team Review 🔍",
            final_update_message=False,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )

        provider.bitbucket_client.add_pull_request_comment.assert_not_called()
        provider.bitbucket_client.update_pull_request_comment.assert_called_once()
        project, repo, pr_id, comment_id, updated_body, version = (
            provider.bitbucket_client.update_pull_request_comment.call_args.args
        )
        html_marker, *_, markdown_marker = hidden_marker_forms(PRReviewIdentity.REGULAR.value)
        assert (project, repo, pr_id, comment_id, version) == ("AAA", "my-repo", 1, 7, 3)
        assert updated_body.startswith(f"## Team Review 🔍\n\n{markdown_marker}\n\n")
        assert html_marker not in updated_body
        assert updated_body.endswith("\n\nnew review")

    def test_edit_comment_retries_once_with_refreshed_version_after_conflict(self):
        provider = self._persistent_provider()
        response = MagicMock(status_code=409)
        conflict = HTTPError("409 Conflict", response=response)
        provider.bitbucket_client.update_pull_request_comment.side_effect = [conflict, {"version": 5}]
        provider.bitbucket_client.get_pull_request_comment.return_value = {"id": 7, "version": 4}
        comment = SimpleNamespace(id=7, version=3, body="previous review")

        assert provider.edit_comment(comment, "new review") is True

        assert provider.bitbucket_client.update_pull_request_comment.call_args_list[0].args[-1] == 3
        assert provider.bitbucket_client.update_pull_request_comment.call_args_list[1].args[-1] == 4
        provider.bitbucket_client.get_pull_request_comment.assert_called_once_with("AAA", "my-repo", 1, 7)

    def test_persistent_review_falls_back_to_one_new_comment_when_update_fails(self):
        provider = self._persistent_provider()
        existing_body = f"## Team Review 🔍\n\n{PRReviewIdentity.REGULAR.value}\n\nprevious review"
        provider.bitbucket_client.get_pull_requests_activities.return_value = [
            self._comment_activity(existing_body),
        ]
        provider.bitbucket_client.update_pull_request_comment.side_effect = RuntimeError("update failed")
        provider.bitbucket_client.add_pull_request_comment.return_value = {"id": 8, "version": 0}

        result = provider.publish_persistent_comment(
            "## Team Review 🔍\n\nnew review",
            initial_header="## Team Review 🔍",
            final_update_message=False,
            identity_marker=PRReviewIdentity.REGULAR.value,
            legacy_initial_header=f"{PRReviewHeader.REGULAR.value} 🔍",
        )

        assert result == {"id": 8, "version": 0}
        provider.bitbucket_client.update_pull_request_comment.assert_called_once()
        provider.bitbucket_client.add_pull_request_comment.assert_called_once()

    @pytest.mark.parametrize(
        "pr_url,workspace_slug,expected_repo_url",
        [
            (
                "https://git.example.com/bitbucket/projects/AAA/repos/my-repo/pull-requests/1",
                "AAA",
                "https://git.example.com/bitbucket/projects/AAA/repos/my-repo",
            ),
            (
                "https://git.example.com/bitbucket/users/alice/repos/my-repo/pull-requests/1/overview",
                "~alice",
                "https://git.example.com/bitbucket/users/alice/repos/my-repo",
            ),
        ],
    )
    def test_persistent_comment_links_preserve_project_and_personal_repository_paths(
        self, pr_url, workspace_slug, expected_repo_url
    ):
        provider = self._persistent_provider(pr_url, workspace_slug)
        comment = SimpleNamespace(id=7)

        assert provider.get_comment_url(comment) == f"{expected_repo_url}/pull-requests/1/overview?commentId=7"
        assert provider.get_latest_commit_url() == f"{expected_repo_url}/commits/deadbeef12345678"

    def test_publish_inline_comment_maps_payload_correctly(self):
        provider = self._provider_for_code_suggestions()

        result = provider.publish_inline_comment("looks good", "src/example.py", 42)


        assert result is True
        provider.bitbucket_client.post.assert_called_once_with(
            "rest/api/latest/projects/AAA/repos/my-repo/pull-requests/1/comments",
            data={
                "text": "looks good",
                "severity": "NORMAL",
                "anchor": {
                    "diffType": "EFFECTIVE",
                    "path": "src/example.py",
                    "lineType": "ADDED",
                    "line": 42,
                    "fileType": "TO",
                },
            },
        )

    def test_publish_inline_comment_resolves_line_text_to_line_number(self):
        # The GitProvider contract passes the line's text, as the other providers already accept.
        provider = self._provider_for_code_suggestions()
        provider.get_diff_files = MagicMock(return_value=[_added_file()])

        result = provider.publish_inline_comment("looks good", "src/example.py", "b = 2")

        assert result is True
        anchor = provider.bitbucket_client.post.call_args.kwargs["data"]["anchor"]
        assert anchor["path"] == "src/example.py"
        assert anchor["line"] == 2

    def test_publish_inline_comment_does_not_post_when_line_text_is_not_in_the_diff(self):
        provider = self._provider_for_code_suggestions()
        provider.get_diff_files = MagicMock(return_value=[_added_file()])

        result = provider.publish_inline_comment("looks good", "src/example.py", "no such line")

        assert result is False
        provider.bitbucket_client.post.assert_not_called()

    def test_publish_code_suggestions_reports_success(self):
        provider = self._provider_for_code_suggestions()

        result = provider.publish_code_suggestions([
            self._code_suggestion(2),
            self._code_suggestion(3),
        ])

        assert result is True
        assert provider.bitbucket_client.post.call_count == 2

    @pytest.mark.parametrize(
        ("separator", "suffix"),
        [("", ""), ("\f", ""), ("\u2028", ""), ("", "\f"), ("", "\u2028")],
        ids=["backslashes", "form-feed", "unicode-separator", "trailing-form-feed", "trailing-unicode-separator"],
    )
    def test_publish_code_suggestions_preserves_source_characters_in_diff(self, separator, suffix):
        provider = self._provider_for_code_suggestions()
        provider.publish_inline_comments = MagicMock(return_value=True)
        suggestion = self._code_suggestion(2)
        existing_code = f'pattern = r"\\w+{separator}"{suffix}'
        improved_code = f'pattern = r"\\d+{separator}"{suffix}'
        suggestion["body"] = f"```suggestion\n{improved_code}\n```"
        suggestion["original_suggestion"] = {
            "existing_code": existing_code,
            "improved_code": improved_code,
        }

        result = provider.publish_code_suggestions([suggestion])

        assert result is True
        post_parameters = provider.publish_inline_comments.call_args.args[0]
        assert len(post_parameters) == 1
        assert f"-{existing_code}" in post_parameters[0]["body"]
        assert f"+{improved_code}" in post_parameters[0]["body"]

    @pytest.mark.parametrize("at_limit", [False, True])
    def test_publish_code_suggestion_keeps_markdown_context_inside_diff_fence(self, at_limit):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(2)
        existing_code = "Run:\n```bash\nmake run\n```\nCheck old log."
        improved_code = "Run:\n```bash\nmake run\n```\nCheck new log."
        suggestion["relevant_file"] = "README.md"
        suggestion["relevant_lines_end"] = 6
        expected = (
            "\n\n~~~diff\n Run:\n ```bash\n make run\n ```\n-Check old log.\n+Check new log.\n~~~"
        )
        prefix = "x" * (32_768 - len(expected)) if at_limit else ""
        suggestion["body"] = f"{prefix}````suggestion\n{improved_code}\n````"
        suggestion["original_suggestion"] = {"existing_code": existing_code, "improved_code": improved_code}

        assert provider.publish_code_suggestions([suggestion]) is True

        provider.bitbucket_client.post.assert_called_once()
        payload = provider.bitbucket_client.post.call_args.kwargs["data"]
        assert payload["text"] == prefix + expected
        assert payload["anchor"]["path"] == "README.md"
        assert payload["anchor"]["line"] == 2

    def test_publish_code_suggestion_keeps_commonmark_fence_at_comment_limit(self):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(2)
        context = "`" * 64 + "\x02\n" + "~" * 64
        existing_code = context + "\nold()"
        improved_code = context + "\nnew()"
        expected = "\n\n```diff\n " + context.replace("\n", "\n ") + "\n-old()\n+new()\n```"
        prefix = "x" * (32_768 - len(expected))
        fence = "`" * 65
        suggestion["body"] = f"{prefix}{fence}suggestion\n{improved_code}\n{fence}"
        suggestion["original_suggestion"] = {"existing_code": existing_code, "improved_code": improved_code}
        suggestion["relevant_lines_end"] = 4

        assert provider.publish_code_suggestions([suggestion]) is True

        payload = provider.bitbucket_client.post.call_args.kwargs["data"]
        assert payload["text"] == prefix + expected
        assert payload["anchor"]["line"] == 2

    def test_publish_code_suggestion_preserves_literal_suggestion_context(self):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(2)
        existing_code = "```suggestion\nold()"
        improved_code = "```suggestion\nnew()"
        suggestion["relevant_file"] = "README.md"
        suggestion["relevant_lines_end"] = 3
        suggestion["body"] = f"````suggestion\n{improved_code}\n````"
        suggestion["original_suggestion"] = {"existing_code": existing_code, "improved_code": improved_code}

        assert provider.publish_code_suggestions([suggestion]) is True

        provider.bitbucket_client.post.assert_called_once()
        payload = provider.bitbucket_client.post.call_args.kwargs["data"]
        assert payload["text"] == "\n\n```diff\n ```suggestion\n-old()\n+new()\n```"
        assert payload["anchor"]["path"] == "README.md"
        assert payload["anchor"]["line"] == 2

    @pytest.mark.parametrize("has_original", [False, True])
    def test_publish_multiline_suggestion_without_rendered_diff_keeps_fallback(self, has_original):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(2)
        suggestion["relevant_lines_end"] = 3
        suggestion["body"] = "```suggestion\nnew()"
        if has_original:
            # An unclosed wrapper cannot be replaced by the diff renderer.
            suggestion["original_suggestion"] = {"existing_code": "old()", "improved_code": "new()"}
        else:
            suggestion["body"] += "\n```"

        assert provider.publish_code_suggestions([suggestion]) is True

        payload = provider.bitbucket_client.post.call_args.kwargs["data"]
        assert payload["text"] == "```\nnew()" + ("" if has_original else "\n```")
        assert payload["anchor"]["line"] == 2

    def test_publish_code_suggestions_reports_failures_and_continues(self):
        provider = self._provider_for_code_suggestions()
        provider.bitbucket_client.post.side_effect = [
            HTTPError("403 response"),
            RuntimeError("transport failed"),
        ]

        result = provider.publish_code_suggestions([
            self._code_suggestion(2),
            self._code_suggestion(3),
        ])

        assert result is False
        assert provider.bitbucket_client.post.call_count == 2

    def test_publish_code_suggestions_reports_success_on_partial_failure(self):
        provider = self._provider_for_code_suggestions()
        provider.bitbucket_client.post.side_effect = [
            None,
            HTTPError("500 response"),
            None,
        ]

        result = provider.publish_code_suggestions([
            self._code_suggestion(1),
            self._code_suggestion(2),
            self._code_suggestion(3),
        ])

        assert result is True
        assert provider.bitbucket_client.post.call_count == 3

    def test_publish_code_suggestions_treats_empty_list_as_successful_noop(self):
        provider = self._provider_for_code_suggestions()

        result = provider.publish_code_suggestions([])

        assert result is True
        provider.bitbucket_client.post.assert_not_called()

    def test_publish_code_suggestions_treats_unpublishable_list_as_successful_noop(self):
        provider = self._provider_for_code_suggestions()
        suggestion = self._code_suggestion(3)
        suggestion["relevant_lines_start"] = -1

        result = provider.publish_code_suggestions([suggestion])

        assert result is True
        provider.bitbucket_client.post.assert_not_called()

    def test_get_repo_file_content_reads_from_target_ref(self):
        # Repo-context files must be read from the PR target ref (toRef), matching
        # the other providers.
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.pr = MagicMock(toRef={"latestCommit": "base-sha"})
        provider.get_file = MagicMock(return_value="repo context")

        content = provider.get_repo_file_content("AGENTS.md")

        assert content == "repo context"
        provider.get_file.assert_called_once_with("AGENTS.md", "base-sha")

    def test_remove_comment_deletes_comment_with_id_and_version(self):
        provider = self._persistent_provider()
        comment = SimpleNamespace(id=7, version=3)

        assert provider.remove_comment(comment) is True

        provider.bitbucket_client.delete_pull_request_comment.assert_called_once_with(
            "AAA", "my-repo", 1, 7, 3
        )

    def test_remove_comment_rejects_missing_version(self):
        provider = self._persistent_provider()
        comment = {"id": 7}

        assert provider.remove_comment(comment) is False

        provider.bitbucket_client.delete_pull_request_comment.assert_not_called()

    def test_get_repo_file_content_from_default_branch(self):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.pr = MagicMock(toRef={"latestCommit": "base-sha"})
        provider.bitbucket_client = MagicMock()
        provider.bitbucket_client.get_default_branch.return_value = {"displayId": "main"}
        provider.get_file = MagicMock(return_value="repo context")

        content = provider.get_repo_file_content("AGENTS.md", from_default_branch=True)

        assert content == "repo context"
        provider.get_file.assert_called_once_with("AGENTS.md", "main")

    def test_get_repo_file_content_treats_404_as_missing(self):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.pr = MagicMock(toRef={"latestCommit": "base-sha"})
        provider.bitbucket_client = MagicMock()
        response = MagicMock(status_code=404)
        error = HTTPError("404 Not Found")
        error.response = response
        provider.bitbucket_client.get_content_of_file.side_effect = error

        assert provider.get_repo_file_content("AGENTS.md") == ""

    @staticmethod
    def _missing_content_provider(change_type, missing_path, missing_ref, status_code=404):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.pr_num = 1
        provider.pr = SimpleNamespace(fromRef={"latestCommit": "head-sha"})
        provider.bitbucket_api_version = None
        # Nothing cached yet; under the #4860 contract an empty list is a completed
        # verdict, so "not fetched" is None.
        provider.diff_files = None
        provider.bitbucket_client = MagicMock()
        provider.bitbucket_client.get_pull_requests_commits.return_value = [
            {"parents": [{"id": "base-sha"}]}
        ]
        change = {"type": change_type, "path": {"toString": "app.py"}}
        if change_type == "RENAME":
            change["srcPath"] = {"toString": "old.py"}
        sibling = {"type": "MODIFY", "path": {"toString": "lib.py"}}
        provider._get_pull_request_changes = MagicMock(return_value=[change, sibling])
        error = HTTPError(f"{status_code} error")
        error.response = MagicMock(status_code=status_code)

        def get_content(_workspace, _repo, path, ref):
            if (path, ref) == (missing_path, missing_ref):
                raise error
            return "old\n" if ref == "base-sha" else "new\n"

        provider.bitbucket_client.get_content_of_file.side_effect = get_content
        return provider

    @pytest.mark.parametrize(("change_type", "missing_path", "missing_ref"), [
        ("MODIFY", "app.py", "base-sha"),
        ("MODIFY", "app.py", "head-sha"),
        ("ADD", "app.py", "head-sha"),
        ("DELETE", "app.py", "base-sha"),
        ("RENAME", "old.py", "base-sha"),
        ("RENAME", "app.py", "head-sha"),
    ])
    def test_missing_diff_content_marks_file_unreadable(self, change_type, missing_path, missing_ref):
        provider = self._missing_content_provider(change_type, missing_path, missing_ref)

        unreadable, sibling = provider.get_diff_files()

        assert unreadable.filename == "app.py"
        assert unreadable.content_fetch_failed is True
        assert unreadable.patch == ""
        assert (unreadable.num_plus_lines, unreadable.num_minus_lines) == (0, 0)
        assert sibling.content_fetch_failed is False
        assert sibling.patch == "@@ -1 +1 @@\n-old\n+new\n"

    def test_non_404_diff_content_error_propagates(self):
        provider = self._missing_content_provider("MODIFY", "app.py", "base-sha", status_code=500)

        with pytest.raises(HTTPError, match="500 error"):
            provider.get_diff_files()

    @pytest.fixture
    def raw_read_provider(self):
        transport = _RawFileTransport()
        with Session() as session:
            session.mount("https://", transport)
            provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
            provider.workspace_slug = "AAA"
            provider.repo_slug = "my-repo"
            provider.bitbucket_client = Bitbucket(url="https://bb.example.com", token="test-token", session=session)
            yield provider, transport

    @pytest.mark.parametrize("path", ["src/C#/Program.cs", "docs/what?.md", "data/100%25.txt"])
    def test_get_file_sends_the_whole_path_and_revision(self, raw_read_provider, path):
        provider, transport = raw_read_provider
        transport.files[(path, "at=abc123")] = "content\n"

        content = provider.get_file(path, "abc123")

        assert transport.reads == [(path, "at=abc123")]
        assert content == b"content\n"

    def test_get_diff_files_reads_a_csharp_folder_file_at_both_revisions(self, raw_read_provider):
        provider, transport = raw_read_provider
        transport.files[("src/C#/Program.cs", "at=base-sha")] = "old\n"
        transport.files[("src/C#/Program.cs", "at=head-sha")] = "new\n"
        provider.pr_num = 1
        provider.pr = SimpleNamespace(fromRef={"latestCommit": "head-sha"})
        provider.bitbucket_api_version = parse_version("8.16")
        provider.diff_files = None
        provider._get_pull_request_changes = MagicMock(
            return_value=[{"type": "MODIFY", "path": {"toString": "src/C#/Program.cs"}}]
        )

        [diff_file] = provider.get_diff_files()

        assert transport.reads == [("src/C#/Program.cs", "at=base-sha"), ("src/C#/Program.cs", "at=head-sha")]
        assert diff_file.filename == "src/C#/Program.cs"
        assert diff_file.content_fetch_failed is False
        assert diff_file.patch == "@@ -1 +1 @@\n-old\n+new\n"

    def test_get_repo_file_content_propagates_non_404_errors(self):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.pr = MagicMock(toRef={"latestCommit": "base-sha"})
        provider.bitbucket_client = MagicMock()
        response = MagicMock(status_code=500)
        error = HTTPError("500 Internal Server Error")
        error.response = response
        provider.bitbucket_client.get_content_of_file.side_effect = error

        with pytest.raises(HTTPError, match="500 Internal Server Error"):
            provider.get_repo_file_content("AGENTS.md")

    @pytest.mark.parametrize("pr_url", [
        "https://bb.example.com/projects/AAA/repos/my-repo/pull-requests/5",
        "https://bb.example.com/projects/AAA/repos/my-repo/pull-requests/5/",
        "https://bb.example.com/projects/AAA/repos/my-repo/pull-requests/5/overview",
    ])
    def test_get_line_link_uses_the_canonical_pr_url(self, pr_url):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.pr_url = pr_url
        provider.pr_num = 5
        base = "https://bb.example.com/projects/AAA/repos/my-repo/pull-requests/5/diff#src%2Fa+b.py"

        assert provider.get_line_link("src/a b.py", 12) == f"{base}?t=12"
        assert provider.get_line_link("src/a b.py", -1) == base

    def test_get_languages_returns_language_names(self):
        # get_languages() must key on language NAMES (e.g. "Python"), not raw
        # extensions ("py"): sort_files_by_main_languages() maps names back to
        # extensions, so extension keys would drop every file into "Other".
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.get_files = MagicMock(return_value=["a.py", "b.py", "c.py", "d.js", "weird.zzz"])

        languages = provider.get_languages()

        # 3 Python + 1 JavaScript known; .zzz is unknown and excluded from the total.
        assert languages == {"Python": 75.0, "JavaScript": 25.0}

    def test_get_languages_returns_empty_map_when_nothing_matches(self):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.get_files = MagicMock(return_value=["weird.zzz", ""])

        assert provider.get_languages() == {}

    def _make_provider_for_repo_settings(self, get_content_side_effect):
        # Bypass __init__ (which performs live API calls) and only wire up the
        # attributes get_repo_settings() relies on.
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.bitbucket_client = MagicMock(Bitbucket)
        provider.bitbucket_client.get_content_of_file.side_effect = get_content_side_effect
        return provider

    def test_get_repo_settings_missing_file_not_logged_as_error(self):
        # A missing .pr_agent.toml is expected/optional and must not be logged as an
        # error, matching the other git providers (issue #2481).
        def raise_not_found(*args, **kwargs):
            raise Exception("File not found")

        provider = self._make_provider_for_repo_settings(raise_not_found)

        with patch("pr_agent.git_providers.bitbucket_server_provider.get_logger") as mock_get_logger:
            logger = mock_get_logger.return_value
            result = provider.get_repo_settings()

        assert result == ""
        logger.error.assert_not_called()
        logger.info.assert_called_once()

    def test_get_repo_settings_404_returns_empty_silently(self):
        response = MagicMock()
        response.status_code = 404
        http_error = HTTPError("404 Not Found")
        http_error.response = response

        def raise_http_404(*args, **kwargs):
            raise http_error

        provider = self._make_provider_for_repo_settings(raise_http_404)

        with patch("pr_agent.git_providers.bitbucket_server_provider.get_logger") as mock_get_logger:
            logger = mock_get_logger.return_value
            result = provider.get_repo_settings()

        assert result == ""
        logger.error.assert_not_called()
        logger.info.assert_not_called()

    def test_get_diff_files_preserves_bitbucket_server_move_semantics(self):
        bitbucket_client = MagicMock(Bitbucket)
        bitbucket_client.get_pull_request.return_value = {
            'toRef': {'latestCommit': 'base-sha'},
            'fromRef': {'latestCommit': 'head-sha'},
        }
        bitbucket_client.get_pull_requests_commits.return_value = [
            {'id': 'head-sha', 'parents': [{'id': 'base-sha'}]},
        ]
        bitbucket_client.get_pull_requests_changes.return_value = [
            {
                'path': {'toString': 'new.py'},
                'srcPath': {'toString': 'old.py'},
                'type': 'MOVE',
            },
        ]

        def get_content_of_file(project_key, repository_slug, path, at=None, markup=None):
            contents = {
                ('old.py', 'base-sha'): 'old content\n',
                ('new.py', 'head-sha'): 'new content\n',
            }
            return contents.get((path, at), '')

        bitbucket_client.get_content_of_file.side_effect = get_content_of_file

        provider = BitbucketServerProvider(
            "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1",
            bitbucket_client=bitbucket_client,
        )

        actual = provider.get_diff_files()

        assert len(actual) == 1
        assert actual[0].base_file == 'old content\n'
        assert actual[0].head_file == 'new content\n'
        assert actual[0].filename == 'new.py'
        assert actual[0].old_filename == 'old.py'
        assert actual[0].edit_type == EDIT_TYPE.RENAMED
        assert '-old content' in actual[0].patch
        assert '+new content' in actual[0].patch

    def mock_get_content_of_file(self, project_key, repository_slug, filename, at=None, markup=None):
        content_map = {
            '9c1cffdd9f276074bfb6fb3b70fbee62d298b058': 'file\nwith\nsome\nlines\nto\nemulate\na\nreal\nfile\n',
            '2a1165446bdf991caf114d01f7c88d84ae7399cf': 'file\nwith\nmultiple \nlines\nto\nemulate\na\nfake\nfile\n',
            'f617708826cdd0b40abb5245eda71630192a17e3': 'file\nwith\nmultiple \nlines\nto\nemulate\na\nreal\nfile\n',
            'cb68a3027d6dda065a7692ebf2c90bed1bcdec28': 'file\nwith\nsome\nchanges\nto\nemulate\na\nreal\nfile\n',
            '1905dcf16c0aac6ac24f7ab617ad09c73dc1d23b': 'file\nwith\nsome\nlines\nto\nemulate\na\nfake\ntest\n',
            'ae4eca7f222c96d396927d48ab7538e2ee13ca63': 'readme\nwithout\nsome\nlines\nto\nsimulate\na\nreal\nfile',
            '548f8ba15abc30875a082156314426806c3f4d97': 'file\nwith\nsome\nlines\nto\nemulate\na\nreal\nfile',
            '0e898cb355a5170d8c8771b25d43fcaa1d2d9489': 'file\nwith\nmultiple\nlines\nto\nemulate\na\nreal\nfile'
        }
        return content_map.get(at, '')

    def mock_get_from_bitbucket_60(self, url):
        response_map = {
            "rest/api/1.0/application-properties": {
                "version": "6.0"
            }
        }
        return response_map.get(url, '')

    def mock_get_from_bitbucket_70(self, url):
        response_map = {
            "rest/api/1.0/application-properties": {
                "version": "7.0"
            }
        }
        return response_map.get(url, '')

    def mock_get_from_bitbucket_816(self, url):
        response_map = {
            "rest/api/1.0/application-properties": {
                "version": "8.16"
            },
            "rest/api/latest/projects/AAA/repos/my-repo/pull-requests/1/merge-base": {
                'id': '548f8ba15abc30875a082156314426806c3f4d97'
            }
        }
        return response_map.get(url, '')


    '''
    tests the 2-way diff functionality where the diff should be between the HEAD of branch b and node c
    NOT between the HEAD of main and the HEAD of branch b

          - o  branch b
         /
    o - o - o  main
        ^ node c
    '''
    def test_get_diff_files_simple_diverge_70(self):
        bitbucket_client = MagicMock(Bitbucket)
        bitbucket_client.get_pull_request.return_value = {
            'toRef': {'latestCommit': '9c1cffdd9f276074bfb6fb3b70fbee62d298b058'},
            'fromRef': {'latestCommit': '2a1165446bdf991caf114d01f7c88d84ae7399cf'}
        }
        bitbucket_client.get_pull_requests_commits.return_value = [
            {'id': '2a1165446bdf991caf114d01f7c88d84ae7399cf',
             'parents': [{'id': 'f617708826cdd0b40abb5245eda71630192a17e3'}]}
        ]
        bitbucket_client.get_commits.return_value = [
            {'id': '9c1cffdd9f276074bfb6fb3b70fbee62d298b058'},
            {'id': 'dbca09554567d2e4bee7f07993390153280ee450'}
        ]
        bitbucket_client.get_pull_requests_changes.return_value = [
            {
                'path': {'toString': 'Readme.md'},
                'type': 'MODIFY',
            }
        ]

        bitbucket_client.get.side_effect = self.mock_get_from_bitbucket_70
        bitbucket_client.get_content_of_file.side_effect = self.mock_get_content_of_file

        provider = BitbucketServerProvider(
            "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1",
            bitbucket_client=bitbucket_client
        )

        expected = [
            FilePatchInfo(
                'file\nwith\nmultiple \nlines\nto\nemulate\na\nreal\nfile\n',
                'file\nwith\nmultiple \nlines\nto\nemulate\na\nfake\nfile\n',
                '@@ -5,5 +5,5 @@\n to\n emulate\n a\n-real\n+fake\n file\n',
                'Readme.md',
                edit_type=EDIT_TYPE.MODIFIED,
                num_plus_lines=1,
                num_minus_lines=1,
            )
        ]

        actual = provider.get_diff_files()

        assert actual == expected


    '''
    tests the 2-way diff functionality where the diff should be between the HEAD of branch b and node c
    NOT between the HEAD of main and the HEAD of branch b

          - o - o - o  branch b
         /     /
    o - o -- o - o     main
             ^ node c
    '''
    def test_get_diff_files_diverge_with_merge_commit_70(self):
        bitbucket_client = MagicMock(Bitbucket)
        bitbucket_client.get_pull_request.return_value = {
            'toRef': {'latestCommit': 'cb68a3027d6dda065a7692ebf2c90bed1bcdec28'},
            'fromRef': {'latestCommit': '1905dcf16c0aac6ac24f7ab617ad09c73dc1d23b'}
        }
        bitbucket_client.get_pull_requests_commits.return_value = [
            {'id': '1905dcf16c0aac6ac24f7ab617ad09c73dc1d23b',
             'parents': [{'id': '692772f456c3db77a90b11ce39ea516f8c2bad93'}]},
            {'id': '692772f456c3db77a90b11ce39ea516f8c2bad93', 'parents': [
                {'id': '2a1165446bdf991caf114d01f7c88d84ae7399cf'},
                {'id': '9c1cffdd9f276074bfb6fb3b70fbee62d298b058'},
            ]},
            {'id': '2a1165446bdf991caf114d01f7c88d84ae7399cf',
             'parents': [{'id': 'f617708826cdd0b40abb5245eda71630192a17e3'}]}
        ]
        bitbucket_client.get_commits.return_value = [
            {'id': 'cb68a3027d6dda065a7692ebf2c90bed1bcdec28'},
            {'id': '9c1cffdd9f276074bfb6fb3b70fbee62d298b058'},
            {'id': 'dbca09554567d2e4bee7f07993390153280ee450'}
        ]
        bitbucket_client.get_pull_requests_changes.return_value = [
            {
                'path': {'toString': 'Readme.md'},
                'type': 'MODIFY',
            }
        ]

        bitbucket_client.get.side_effect = self.mock_get_from_bitbucket_70
        bitbucket_client.get_content_of_file.side_effect = self.mock_get_content_of_file

        provider = BitbucketServerProvider(
            "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1",
            bitbucket_client=bitbucket_client
        )

        expected = [
            FilePatchInfo(
                'file\nwith\nsome\nlines\nto\nemulate\na\nreal\nfile\n',
                'file\nwith\nsome\nlines\nto\nemulate\na\nfake\ntest\n',
                '@@ -5,5 +5,5 @@\n to\n emulate\n a\n-real\n-file\n+fake\n+test\n',
                'Readme.md',
                edit_type=EDIT_TYPE.MODIFIED,
                num_plus_lines=2,
                num_minus_lines=2,
            )
        ]

        actual = provider.get_diff_files()

        assert actual == expected


    '''
    tests the 2-way diff functionality where the diff should be between the HEAD of branch c and node d
    NOT between the HEAD of main and the HEAD of branch c

            ---- o - o branch c
           /    /
          ---- o       branch b
         /    /
        o - o - o      main
            ^ node d
    '''
    def get_multi_merge_diverge_mock_client(self, api_version):
        bitbucket_client = MagicMock(Bitbucket)
        bitbucket_client.get_pull_request.return_value = {
            'toRef': {'latestCommit': '9569922b22fe4fd0968be6a50ed99f71efcd0504'},
            'fromRef': {'latestCommit': 'ae4eca7f222c96d396927d48ab7538e2ee13ca63'}
        }
        bitbucket_client.get_pull_requests_commits.return_value = [
            {'id': 'ae4eca7f222c96d396927d48ab7538e2ee13ca63',
             'parents': [{'id': 'bbf300fb3af5129af8c44659f8cc7a526a6a6f31'}]},
            {'id': 'bbf300fb3af5129af8c44659f8cc7a526a6a6f31', 'parents': [
                {'id': '10b7b8e41cb370b48ceda8da4e7e6ad033182213'},
                {'id': 'd1bb183c706a3ebe4c2b1158c25878201a27ad8c'},
            ]},
            {'id': 'd1bb183c706a3ebe4c2b1158c25878201a27ad8c', 'parents': [
                {'id': '5bd76251866cb415fc5ff232f63a581e89223bda'},
                {'id': '548f8ba15abc30875a082156314426806c3f4d97'}
            ]},
            {'id': '5bd76251866cb415fc5ff232f63a581e89223bda',
             'parents': [{'id': '0e898cb355a5170d8c8771b25d43fcaa1d2d9489'}]},
            {'id': '10b7b8e41cb370b48ceda8da4e7e6ad033182213',
             'parents': [{'id': '0e898cb355a5170d8c8771b25d43fcaa1d2d9489'}]}
        ]
        bitbucket_client.get_commits.return_value = [
            {'id': '9569922b22fe4fd0968be6a50ed99f71efcd0504'},
            {'id': '548f8ba15abc30875a082156314426806c3f4d97'}
        ]
        bitbucket_client.get_pull_requests_changes.return_value = [
            {
                'path': {'toString': 'Readme.md'},
                'type': 'MODIFY',
            }
        ]

        bitbucket_client.get_content_of_file.side_effect = self.mock_get_content_of_file
        if api_version == 60:
            bitbucket_client.get.side_effect = self.mock_get_from_bitbucket_60
        elif api_version == 70:
            bitbucket_client.get.side_effect = self.mock_get_from_bitbucket_70
        elif api_version == 816:
            bitbucket_client.get.side_effect = self.mock_get_from_bitbucket_816

        return bitbucket_client

    def test_get_diff_files_multi_merge_diverge_60(self):
        bitbucket_client = self.get_multi_merge_diverge_mock_client(60)

        provider = BitbucketServerProvider(
            "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1",
            bitbucket_client=bitbucket_client
        )

        expected = [
            FilePatchInfo(
                'file\nwith\nmultiple\nlines\nto\nemulate\na\nreal\nfile',
                'readme\nwithout\nsome\nlines\nto\nsimulate\na\nreal\nfile',
                (
                    "@@ -1,9 +1,9 @@\n-file\n-with\n-multiple\n+readme\n+without\n"
                    "+some\n lines\n to\n-emulate\n+simulate\n a\n real\n file\n"
                ),
                'Readme.md',
                edit_type=EDIT_TYPE.MODIFIED,
                num_plus_lines=4,
                num_minus_lines=4,
            )
        ]

        actual = provider.get_diff_files()

        assert actual == expected

    def test_get_diff_files_multi_merge_diverge_70(self):
        bitbucket_client = self.get_multi_merge_diverge_mock_client(70)

        provider = BitbucketServerProvider(
            "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1",
            bitbucket_client=bitbucket_client
        )

        expected = [
            FilePatchInfo(
                'file\nwith\nsome\nlines\nto\nemulate\na\nreal\nfile',
                'readme\nwithout\nsome\nlines\nto\nsimulate\na\nreal\nfile',
                (
                    "@@ -1,9 +1,9 @@\n-file\n-with\n+readme\n+without\n some\n lines\n"
                    " to\n-emulate\n+simulate\n a\n real\n file\n"
                ),
                'Readme.md',
                edit_type=EDIT_TYPE.MODIFIED,
                num_plus_lines=3,
                num_minus_lines=3,
            )
        ]

        actual = provider.get_diff_files()

        assert actual == expected

    def test_get_diff_files_multi_merge_diverge_816(self):
        bitbucket_client = self.get_multi_merge_diverge_mock_client(816)

        provider = BitbucketServerProvider(
            "https://git.onpreminstance.com/projects/AAA/repos/my-repo/pull-requests/1",
            bitbucket_client=bitbucket_client
        )

        expected = [
            FilePatchInfo(
                'file\nwith\nsome\nlines\nto\nemulate\na\nreal\nfile',
                'readme\nwithout\nsome\nlines\nto\nsimulate\na\nreal\nfile',
                (
                    "@@ -1,9 +1,9 @@\n-file\n-with\n+readme\n+without\n some\n lines\n"
                    " to\n-emulate\n+simulate\n a\n real\n file\n"
                ),
                'Readme.md',
                edit_type=EDIT_TYPE.MODIFIED,
                num_plus_lines=3,
                num_minus_lines=3,
            )
        ]

        actual = provider.get_diff_files()

        assert actual == expected


class TestBitbucketServerGlobalSettings:
    def _make_provider(self, get_content_side_effect):
        provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
        provider.workspace_slug = "AAA"
        provider.repo_slug = "my-repo"
        provider.bitbucket_client = MagicMock(Bitbucket)
        provider.bitbucket_client.get_content_of_file.side_effect = get_content_side_effect
        return provider

    @staticmethod
    def _http_404():
        error = HTTPError("404 Not Found")
        response = MagicMock()
        response.status_code = 404
        error.response = response
        return error

    def test_get_repo_settings_merges_global_then_local(self):
        global_content = b"[pr_reviewer]\nextra_instructions = \"global\"\n"
        local_content = b"[pr_reviewer]\nextra_instructions = \"local\"\n"

        def get_content(project_key, repository_slug, filename):
            if repository_slug == "pr-agent-settings":
                return global_content
            return local_content

        provider = self._make_provider(get_content)
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider.get_repo_settings()

        assert result == [("global", global_content), ("local", local_content)]

    def test_get_repo_settings_skips_missing_global_and_keeps_local(self):
        def get_content(project_key, repository_slug, filename):
            if repository_slug == "pr-agent-settings":
                raise self._http_404()
            return b"[pr_reviewer]\ntemperature = 0.2\n"

        provider = self._make_provider(get_content)
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider.get_repo_settings()

        assert result == [("local", b"[pr_reviewer]\ntemperature = 0.2\n")]

    def test_get_repo_settings_empty_when_global_disabled_and_local_missing(self):
        def raise_http_404(*args, **kwargs):
            raise self._http_404()

        provider = self._make_provider(raise_http_404)
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            result = provider.get_repo_settings()

        assert result == ""

    def test_global_settings_result_is_cached_per_workspace(self):
        provider = self._make_provider(lambda *a, **k: b"[pr_reviewer]\nnum_max_findings = 5\n")
        with patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == b"[pr_reviewer]\nnum_max_findings = 5\n"
            assert provider._get_global_repo_settings() == b"[pr_reviewer]\nnum_max_findings = 5\n"  # cached

        assert provider.bitbucket_client.get_content_of_file.call_count == 1


@pytest.fixture(autouse=True)
def _clear_global_settings_cache():
    from pr_agent.git_providers import git_provider as _gp
    _gp._GLOBAL_SETTINGS_CACHE.clear()
    yield
    _gp._GLOBAL_SETTINGS_CACHE.clear()


class TestBitbucketGlobalSettings:
    def _provider(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "myws"
        provider.headers = {"Authorization": "Bearer x"}
        return provider

    def test_loads_workspace_pr_agent_settings(self):
        provider = self._provider()
        repo_resp = MagicMock(status_code=200)
        repo_resp.json.return_value = {"mainbranch": {"name": "release/1.0"}}
        ref_resp = MagicMock(status_code=200)
        ref_resp.json.return_value = {"target": {"hash": "settings-sha"}}
        file_resp = MagicMock(status_code=200)
        file_resp.content = b"[pr_reviewer]\nnum_max_findings = 5\n"
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=[repo_resp, ref_resp, file_resp]) as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            result = provider._get_global_repo_settings()
        assert result == b"[pr_reviewer]\nnum_max_findings = 5\n"
        assert rq.call_count == 3  # repo info + default-branch ref + file
        assert "myws/pr-agent-settings" in rq.call_args_list[0].args[1]
        assert "refs/branches/release%2F1.0" in rq.call_args_list[1].args[1]
        assert "src/settings-sha/.pr_agent.toml" in rq.call_args_list[2].args[1]

    def test_workspace_settings_keep_non_ascii_values(self):
        provider = self._provider()
        repo_resp = MagicMock(status_code=200)
        repo_resp.json.return_value = {"mainbranch": {"name": "main"}}
        ref_resp = MagicMock(status_code=200)
        ref_resp.json.return_value = {"target": {"hash": "settings-sha"}}
        toml = '[pr_reviewer]\nextra_instructions = "Antworte auf Deutsch: Größe, Maß — 中文"\n'
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=[repo_resp, ref_resp, _raw_file_response(toml, "text/plain")]), \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == toml.encode("utf-8")

    @pytest.mark.parametrize("status_code", [403, 404])
    def test_missing_or_inaccessible_default_branch_ref_returns_empty_and_caches(self, status_code):
        provider = self._provider()
        repo_resp = MagicMock(status_code=200)
        repo_resp.json.return_value = {"mainbranch": {"name": "release/1.0"}}
        ref_resp = MagicMock(status_code=status_code)
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=[repo_resp, ref_resp]) as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == ""
            assert provider._get_global_repo_settings() == ""  # served from cache
        assert rq.call_count == 2

    def test_malformed_default_branch_ref_is_not_cached(self):
        provider = self._provider()
        repo_resp = MagicMock(status_code=200)
        repo_resp.json.return_value = {"mainbranch": {"name": "main"}}
        ref_resp = MagicMock(status_code=200)
        ref_resp.json.return_value = {"target": {}}
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=[repo_resp, ref_resp, repo_resp, ref_resp]) as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == ""
            assert provider._get_global_repo_settings() == ""
        assert rq.call_count == 4

    def test_no_access_403_returns_empty_and_caches(self):
        # A 403 (no access) is a stable/expected condition like 404: return "" AND cache it.
        provider = self._provider()
        repo_resp = MagicMock(status_code=403)
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=repo_resp) as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == ""
            assert provider._get_global_repo_settings() == ""  # served from cache
        assert rq.call_count == 1

    def test_missing_settings_repo_returns_empty(self):
        provider = self._provider()
        repo_resp = MagicMock(status_code=404)
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   return_value=repo_resp), \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            assert provider._get_global_repo_settings() == ""

    def test_disabled_returns_empty(self):
        provider = self._provider()
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request") as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            assert provider._get_global_repo_settings() == ""
        rq.assert_not_called()

    def test_result_is_cached(self):
        provider = self._provider()
        repo_resp = MagicMock(status_code=200)
        repo_resp.json.return_value = {"mainbranch": {"name": "main"}}
        ref_resp = MagicMock(status_code=200)
        ref_resp.json.return_value = {"target": {"hash": "settings-sha"}}
        file_resp = MagicMock(status_code=200)
        file_resp.content = b"[pr_reviewer]\nx = 1\n"
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=[repo_resp, ref_resp, file_resp]) as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = True
            ms.return_value.config.global_settings_repo = "pr-agent-settings"
            provider._get_global_repo_settings()
            provider._get_global_repo_settings()
        # Three HTTP calls total (first fetch), none on the cached second call.
        assert rq.call_count == 3


class TestBitbucketLocalSettingsRobustness:
    def test_get_repo_settings_reads_local_file_by_destination_commit(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "myws"
        provider.repo_slug = "myrepo"
        provider.headers = {"Authorization": "Bearer x"}
        provider.pr = MagicMock(
            destination_branch="release/1.0",
            data={"destination": {"commit": {"hash": "destination-sha"}}},
        )
        resp = MagicMock(status_code=200)
        resp.content = b"[pr_reviewer]\nnum_max_findings = 5\n"
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=resp) as rq, \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            result = provider.get_repo_settings()
        assert result == [("local", b"[pr_reviewer]\nnum_max_findings = 5\n")]
        assert "src/destination-sha/.pr_agent.toml" in rq.call_args.args[1]

    def test_get_repo_settings_keeps_non_ascii_values(self):
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "myws"
        provider.repo_slug = "myrepo"
        provider.headers = {"Authorization": "Bearer x"}
        provider.pr = MagicMock(data={"destination": {"commit": {"hash": "destination-sha"}}})
        toml = '[pr_reviewer]\nextra_instructions = "Antworte auf Deutsch: Größe, Maß — 中文"\n'
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   return_value=_raw_file_response(toml, "text/plain")), \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            assert provider.get_repo_settings() == [("local", toml.encode("utf-8"))]

    def test_get_repo_settings_ignores_error_response_for_local(self):
        # A non-200/404 response (e.g. 500 error page) must NOT be treated as local TOML content.
        provider = BitbucketProvider.__new__(BitbucketProvider)
        provider.workspace_slug = "myws"
        provider.repo_slug = "myrepo"
        provider.headers = {"Authorization": "Bearer x"}
        provider.pr = MagicMock(
            destination_branch="main",
            data={"destination": {"commit": {"hash": "destination-sha"}}},
        )
        resp = MagicMock(status_code=500)
        resp.text = "<html>internal error</html>"
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=resp), \
             patch("pr_agent.git_providers.git_provider.get_settings") as ms:
            ms.return_value.config.use_global_settings_file = False
            result = provider.get_repo_settings()
        assert result == ""


def _capture_logs(call, level="DEBUG"):
    import io

    from pr_agent.log import get_logger

    buffer = io.StringIO()
    handler_id = get_logger().add(buffer, level=level, format="{message}", colorize=False)
    try:
        call()
    finally:
        get_logger().remove(handler_id)
    return buffer.getvalue()


@pytest.mark.parametrize("status_code", [401, 429, 500])
@pytest.mark.parametrize("operation", ["default_branch", "raw_file", "propagated_file"])
def test_http_error_responses_do_not_become_repository_content(status_code, operation):
    provider = BitbucketProvider.__new__(BitbucketProvider)
    provider.workspace_slug = "workspace"
    provider.repo_slug = "repository"
    provider.headers = {}
    provider.pr = SimpleNamespace(source_branch="feature", destination_branch="main")
    response = Response()
    response.status_code = status_code
    response.url = "https://api.bitbucket.org/2.0/repositories/workspace/repository/"
    response._content = b'{"error": {"message": "request failed"}}'

    def read():
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request", return_value=response):
            if operation == "default_branch":
                assert provider.get_repo_default_branch() == "main"
            elif operation == "raw_file":
                assert provider._get_pr_file_content(response.url) == ""
            else:
                with pytest.raises(HTTPError):
                    provider.get_pr_file_content("file.py", "commit")

    logs = _capture_logs(read, level="WARNING")
    if operation == "propagated_file":
        assert logs == ""
    else:
        assert "HTTPError" in logs
        assert "request failed" not in logs


def _bitbucket_failure(kind):
    """Return a representative transport failure."""

    if kind == "timeout":
        return Timeout("read timed out")
    assert kind == "connection", kind
    return RequestsConnectionError("connection refused")


@pytest.mark.parametrize("failure", ["timeout", "connection"])
def test_a_failed_default_branch_read_is_reported(failure):
    """Report transport failures before using the destination branch."""

    provider = BitbucketProvider.__new__(BitbucketProvider)
    provider.workspace_slug = "workspace"
    provider.repo_slug = "repository"
    provider.headers = {"Authorization": "Bearer token"}
    provider.pr = MagicMock(destination_branch="main")

    def read():
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=_bitbucket_failure(failure)):
            return provider.get_repo_default_branch()

    assert read() == "main", "the fallback still has to happen"
    assert "Failed to read the default branch" in _capture_logs(read)


@pytest.mark.parametrize("failure", ["timeout", "connection"])
def test_a_failed_file_read_is_reported(failure):
    """Distinguish failed requests from missing files in the warning."""

    provider = BitbucketProvider.__new__(BitbucketProvider)
    provider.headers = {"Authorization": "Bearer token"}
    link = "https://bitbucket.org/workspace/repository/raw/file.py"

    def read():
        with patch("pr_agent.git_providers.bitbucket_provider.requests.request",
                   side_effect=_bitbucket_failure(failure)):
            return provider._get_pr_file_content(link)

    assert read() == ""
    assert f"Failed to read {link!r}" in _capture_logs(read)


@pytest.mark.parametrize("old,new", [
    (" old.py", "new.py"), ("old.py ", "new.py"),
    ("old.py", " new.py"), ("old.py", "new.py "),
])
@pytest.mark.parametrize("crlf", [False, True])
def test_significant_rename_spaces_stay_aligned_with_the_changed_file_inventory(old, new, crlf):
    raw = (f"diff --git a/{old} b/{new}\nsimilarity index 100%\n"
           f"rename from {old}\nrename to {new}\n")
    if crlf:
        raw = raw.replace("\n", "\r\n")

    diff_file = TestBitbucketProvider._get_single_diff_file(raw, "renamed", 0, 0, new, old)

    assert diff_file.filename == new
    assert _diff_header_paths(raw) == (old, new)
    assert diff_file.edit_type == EDIT_TYPE.RENAMED


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot create all significant-space filenames")
@pytest.mark.parametrize("old,new", [
    (" old.py", "new.py"), ("old.py ", "new.py"),
    ("old.py", " new.py"), ("old.py", "new.py "),
])
def test_paths_preserve_spaces_in_actual_git_rename_output(tmp_path, old, new):
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "-C", str(tmp_path), *args],
            env=environment, stderr=subprocess.PIPE, text=True,
        )

    git("init", "-q")
    (tmp_path / old).write_text("sample\n", encoding="utf-8")
    git("add", "--all")
    git("-c", "user.name=Regression", "-c", "user.email=regression@example.invalid", "commit", "-qm", "baseline")
    git("mv", "--", old, new)
    raw_diff = git("diff", "--cached", "--no-ext-diff", "--find-renames")

    assert _diff_header_paths(raw_diff) == (old, new)


@pytest.mark.parametrize("repo_git_url", [
    "https://bitbucket.org/workspace/site.github.io.git",
    "https://bitbucket.org/workspace/site.github.io.git/",
])
def test_get_canonical_url_parts_keeps_dot_git_inside_repo_name(repo_git_url):
    provider = BitbucketProvider.__new__(BitbucketProvider)

    assert provider.get_canonical_url_parts(repo_git_url=repo_git_url, desired_branch="main") == (
        "https://bitbucket.org/workspace/site.github.io/src/main",
        "",
    )


def test_server_get_canonical_url_parts_keeps_dot_git_inside_repo_name():
    provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
    provider.bitbucket_server_url = "https://bitbucket.example.com"

    assert provider.get_canonical_url_parts(
        repo_git_url="https://bitbucket.example.com/scm/PROJ/site.github.io.git", desired_branch="main"
    ) == (
        "https://bitbucket.example.com/projects/PROJ/repos/site.github.io/browse",
        "?at=refs%2Fheads%2Fmain",
    )
