import unittest
from unittest.mock import MagicMock, patch

from pr_agent.config_loader import get_settings
from pr_agent.git_providers import AzureDevopsProvider


class TestAzureDevopsProviderPublishComment(unittest.TestCase):
    @patch("pr_agent.git_providers.azuredevops_provider.get_settings")
    def test_publish_comment_default_closed(self, mock_get_settings):
        # Simulate config with no default_comment_status
        mock_settings = MagicMock()
        mock_settings.azure_devops.get.return_value = "closed"
        mock_settings.config.publish_output_progress = True
        mock_get_settings.return_value = mock_settings

        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = AzureDevopsProvider()
            provider.workspace_slug = "ws"
            provider.repo_slug = "repo"
            provider.pr_num = 1

            # Patch CommentThread and create_thread
            with patch("pr_agent.git_providers.azuredevops_provider.CommentThread") as MockThread:
                provider.azure_devops_client.create_thread.return_value.comments = [MagicMock()]
                provider.azure_devops_client.create_thread.return_value.comments[0].thread_id = 123
                provider.azure_devops_client.create_thread.return_value.id = 123

                provider.publish_comment("test comment")
                args, kwargs = MockThread.call_args
                assert kwargs.get("status") == "closed"

    @patch("pr_agent.git_providers.azuredevops_provider.get_settings")
    def test_publish_comment_active(self, mock_get_settings):
        # Simulate config with default_comment_status = "active"
        mock_settings = MagicMock()
        mock_settings.azure_devops.get.return_value = "active"
        mock_settings.config.publish_output_progress = True
        mock_get_settings.return_value = mock_settings

        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = AzureDevopsProvider()
            provider.workspace_slug = "ws"
            provider.repo_slug = "repo"
            provider.pr_num = 1

            # Patch CommentThread and create_thread
            with patch("pr_agent.git_providers.azuredevops_provider.CommentThread") as MockThread:
                provider.azure_devops_client.create_thread.return_value.comments = [MagicMock()]
                provider.azure_devops_client.create_thread.return_value.comments[0].thread_id = 123
                provider.azure_devops_client.create_thread.return_value.id = 123

                provider.publish_comment("test comment")
                args, kwargs = MockThread.call_args
                assert kwargs.get("status") == "active"

    @staticmethod
    def _provider_with_statuses(mock_get_settings, statuses):
        mock_settings = MagicMock()
        mock_settings.azure_devops.get.side_effect = lambda key, default=None: statuses.get(key, default)
        mock_settings.config.publish_output_progress = True
        mock_get_settings.return_value = mock_settings
        provider = AzureDevopsProvider()
        provider.workspace_slug = "ws"
        provider.repo_slug = "repo"
        provider.pr_num = 1
        return provider

    @patch("pr_agent.git_providers.azuredevops_provider.get_settings")
    def test_general_comment_status_applies_to_pr_level_comments_only(self, mock_get_settings):
        statuses = {"default_comment_status": "active", "general_comment_status": "closed"}
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = self._provider_with_statuses(mock_get_settings, statuses)
            with patch("pr_agent.git_providers.azuredevops_provider.CommentThread") as MockThread:
                provider.publish_comment("review summary")
                assert MockThread.call_args.kwargs.get("status") == "closed"

                provider.publish_comment("finding", thread_context={"filePath": "/src/a.py"})
                assert MockThread.call_args.kwargs.get("status") == "active"

    @patch("pr_agent.git_providers.azuredevops_provider.get_settings")
    def test_empty_general_comment_status_uses_default(self, mock_get_settings):
        statuses = {"default_comment_status": "active", "general_comment_status": ""}
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = self._provider_with_statuses(mock_get_settings, statuses)
            with patch("pr_agent.git_providers.azuredevops_provider.CommentThread") as MockThread:
                provider.publish_comment("review summary")
                assert MockThread.call_args.kwargs.get("status") == "active"

    @patch("pr_agent.git_providers.azuredevops_provider.get_settings")
    def test_unanchored_finding_keeps_default_comment_status(self, mock_get_settings):
        statuses = {"default_comment_status": "active", "general_comment_status": "closed"}
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = self._provider_with_statuses(mock_get_settings, statuses)
            with patch("pr_agent.git_providers.azuredevops_provider.CommentThread") as MockThread:
                assert provider.publish_inline_comments([{"body": "finding", "relevant_file": "missing.py"}])
                assert MockThread.call_args.kwargs.get("thread_context") is None
                assert MockThread.call_args.kwargs.get("status") == "active"

    @patch("pr_agent.git_providers.azuredevops_provider.get_settings")
    def test_fallback_code_suggestions_keep_default_comment_status(self, mock_get_settings):
        statuses = {"default_comment_status": "active", "general_comment_status": "closed"}
        suggestions = [({"body": "suggestion", "relevant_file": "missing.py"}, "file not in diff")]
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = self._provider_with_statuses(mock_get_settings, statuses)
            with (
                patch.object(provider, "_render_suggestion_as_diff", return_value="suggestion"),
                patch.object(provider, "_fallback_suggestion_section", return_value="section"),
                patch("pr_agent.git_providers.azuredevops_provider.CommentThread") as MockThread,
            ):
                assert provider._publish_fallback_suggestions(suggestions)
                assert MockThread.call_args.kwargs.get("status") == "active"

                # The combined comment fails, so each suggestion is posted on its own.
                MockThread.reset_mock()
                response = MagicMock()
                provider.azure_devops_client.create_thread.side_effect = [RuntimeError("too long"), response]
                assert provider._publish_fallback_suggestions(suggestions)
                assert [call.kwargs.get("status") for call in MockThread.call_args_list] == ["active", "active"]

    def test_default_comment_status_from_config_file(self):
        # Import get_settings directly to read from configuration.toml
        status = get_settings().azure_devops.default_comment_status
        # The expected value should match what's in your configuration.toml
        self.assertEqual(status, "closed")


class TestAzureDevopsProviderCommitUrl(unittest.TestCase):
    def test_get_latest_commit_url_cache_preserves_encoding_and_resets(self):
        # workspace/repo slugs are stored decoded for the REST API; the web URL must
        # re-encode them so project/repo names with spaces don't emit raw spaces
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = AzureDevopsProvider()
            provider.workspace_slug = "Dev Project"
            provider.repo_slug = "repo name"
            provider.pr_num = 1234

            client = provider.azure_devops_client
            client.normalized_url = "https://dev.azure.com/org"
            commit = MagicMock()
            commit.commit_id = "abc123"
            client.get_pull_request_commits.return_value = [commit]

            url = provider.get_latest_commit_url()

            assert url == "https://dev.azure.com/org/Dev%20Project/_git/repo%20name/commit/abc123"
            assert " " not in url
            assert provider.get_latest_commit_url() == url
            client.get_pull_request_commits.assert_called_once_with("repo name", 1234, "Dev Project")

            commit.commit_id = "def456"
            provider.reset_diff_cache_for_command()
            assert provider.get_latest_commit_url().endswith("/def456")
            assert client.get_pull_request_commits.call_count == 2

            provider.set_pr("https://dev.azure.com/org/Other%20Project/_git/other%20repo/pullrequest/2")
            assert provider.get_latest_commit_url() == (
                "https://dev.azure.com/org/Other%20Project/_git/other%20repo/commit/def456"
            )
            assert client.get_pull_request_commits.call_count == 3

    def test_get_latest_commit_url_empty_commit_list(self):
        # a PR force-pushed back onto its base has zero commits; the provider must not
        # index an empty list, and should fall back to the base-class empty-string contract
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = AzureDevopsProvider()
            provider.workspace_slug = "ws"
            provider.repo_slug = "repo"
            provider.pr_num = 1234

            client = provider.azure_devops_client
            client.normalized_url = "https://dev.azure.com/org"
            client.get_pull_request_commits.side_effect = [[], [MagicMock(commit_id="abc123")]]

            assert provider.get_latest_commit_url() == ""
            assert provider.get_latest_commit_url() == "https://dev.azure.com/org/ws/_git/repo/commit/abc123"
            assert provider.get_latest_commit_url().endswith("/abc123")
            assert client.get_pull_request_commits.call_count == 2

    def test_latest_commit_url_does_not_cache_failures(self):
        with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
            provider = AzureDevopsProvider("https://dev.azure.com/org/project/_git/repo/pullrequest/1")
            client = provider.azure_devops_client
            client.normalized_url = "https://dev.azure.com/org"
            client.get_pull_request_commits.side_effect = [
                ConnectionError("unavailable"), [MagicMock(commit_id="abc123")]
            ]

            with self.assertRaisesRegex(ConnectionError, "unavailable"):
                provider.get_latest_commit_url()
            assert provider.get_latest_commit_url() == "https://dev.azure.com/org/project/_git/repo/commit/abc123"
            assert provider.get_latest_commit_url().endswith("/abc123")
            assert client.get_pull_request_commits.call_count == 2
