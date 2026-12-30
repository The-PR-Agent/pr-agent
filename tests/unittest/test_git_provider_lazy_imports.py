import subprocess
import sys

import pytest

_NATIVE_HANDLER_MODULE = "pr_agent.algo.ai_handlers.agent_ai_handler"

_PROVIDER_MODULES = {
    "azure": "pr_agent.git_providers.azuredevops_provider",
    "bitbucket": "pr_agent.git_providers.bitbucket_provider",
    "bitbucket_server": "pr_agent.git_providers.bitbucket_server_provider",
    "codecommit": "pr_agent.git_providers.codecommit_provider",
    "gerrit": "pr_agent.git_providers.gerrit_provider",
    "gitea": "pr_agent.git_providers.gitea_provider",
    "github": "pr_agent.git_providers.github_provider",
    "gitlab": "pr_agent.git_providers.gitlab_provider",
    "local": "pr_agent.git_providers.local_git_provider",
    "plain-diff": "pr_agent.git_providers.plain_diff_provider",
}


def _assert_loaded(statement: str, expected: list[str], modules: tuple[str, ...] | None = None) -> None:
    """Run the import in a fresh interpreter and require that exactly the expected modules loaded."""
    source = f"""
import sys

{statement}
loaded = [module for module in {list(modules or _PROVIDER_MODULES.values())!r} if module in sys.modules]
assert loaded == {expected!r}, loaded
"""
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_importing_git_providers_does_not_import_builtin_provider_modules():
    _assert_loaded("import pr_agent.git_providers", [])


def test_registry_loads_only_selected_builtin_provider():
    _assert_loaded(
        "from pr_agent.git_providers import _GIT_PROVIDERS as p\nassert p['github'].__name__ == 'GithubProvider'",
        ["pr_agent.git_providers.github_provider"],
    )


def test_package_level_provider_import_stays_compatible_and_lazy():
    _assert_loaded(
        "from pr_agent.git_providers import GitLabProvider\nassert GitLabProvider.__name__ == 'GitLabProvider'",
        ["pr_agent.git_providers.gitlab_provider"],
    )


def test_injected_ai_factory_does_not_import_the_default_handler_before_preflight():
    _assert_loaded(
        "from pr_agent import cli\nfrom pr_agent.servers import github_action_runner as a\n"
        "cli.PRAgent(ai_handler=object)\nassert 'pr_agent.algo.ai_handlers.agent_ai_handler' not in sys.modules\n"
        "import os\nfrom pr_agent.config_loader import get_settings\nos.environ.pop('OPENAI_API_KEY', None)\n"
        "for k, v in {'OPENAI.KEY': '', 'config.model': 'gpt-6.1-sol', 'config.model_weak': None,\n"
        "             'config.fallback_models': []}.items(): get_settings().set(k, v)\n"
        "assert a.missing_native_credential().provider == 'openai'", [],
        modules=("litellm", "pr_agent.algo.ai_handlers.litellm_ai_handler"),
    )


def test_polling_main_preloads_the_default_handler_before_it_starts():
    _assert_loaded(
        "import asyncio, multiprocessing as mp, runpy\nasyncio.run = lambda coro: coro.close()\n"
        "calls = []\nmp.get_all_start_methods = lambda: ['forkserver']\nmp.set_forkserver_preload = calls.append\n"
        "runpy.run_path('pr_agent/servers/github_polling.py', run_name='__main__')\n"
        "assert calls == [['__main__', 'pr_agent.algo.ai_handlers.agent_ai_handler']]",
        [_NATIVE_HANDLER_MODULE], modules=("litellm", _NATIVE_HANDLER_MODULE),
    )


@pytest.mark.parametrize("server", ("github_app", "gitlab_webhook", "bitbucket_server_webhook", "gitea_app",
                                    "bitbucket_app", "azuredevops_server_webhook", "gerrit_server"))
def test_shipping_webhook_servers_preload_the_default_handler(server):
    _assert_loaded(
        f"import pr_agent.servers.{server}", [_NATIVE_HANDLER_MODULE], modules=("litellm", _NATIVE_HANDLER_MODULE),
    )
