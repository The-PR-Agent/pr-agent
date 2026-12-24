"""Shared configuration boundaries for repository-provided settings."""

# Sections that touch host-level capabilities cannot be fully configured from
# a repository's settings file. The same allowlist is used by repo settings
# application and CLI argument validation so the two entry points cannot drift.
# For each section listed here, only the keys in its allowlist may be set from a
# repository; every other key is dropped with a warning.
#
# skills: `enabled` and `max_skills_tokens` are safe per-repo preferences (a repo can opt in to, or
# size, the host's admin-curated skill library). `paths` is NOT overridable: it points at the
# PR-Agent host's filesystem, so letting a repo set it would allow a malicious repo to read
# sensitive host files (e.g. ~/.ssh/*) into the LLM prompt. `paths` therefore stays host-only.
#
# push_outputs: routes review data to operator-controlled sinks (webhook/slack/telegram/teams/file). Letting a
# repo set any of these would let a malicious repo exfiltrate review data to an arbitrary host,
# reach internal endpoints (SSRF), or append to arbitrary host files. The whole section is
# therefore host-only (empty allowlist -> every key dropped).
#
# prompt_fragments: contains Jinja source rendered by the host before it is inserted into command
# prompts. Keep the whole section host-only so repository settings and comment arguments cannot
# supply executable template expressions.
#
# bedrock: guardrail settings are host-only so a repository cannot disable or swap the guardrail.
# custom_labels and config.enable_custom_labels are host-only because every configured custom label
# is treated as PR-Agent-owned and may be removed when it is absent from the generated label set.
REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION = {
    "skills": frozenset({"enabled", "max_skills_tokens"}),
    "push_outputs": frozenset(),
    "prompt_fragments": frozenset(),
    "bedrock": frozenset(),
    "custom_labels": frozenset(),
}

_CONNECTION_KEY_SUFFIXES = ("url", "base_url", "endpoint", "org", "key", "token", "secret")
_REPO_OVERRIDABLE_SUFFIX_KEYS_BY_SECTION = {

    "gitea": frozenset({"web_url"}),
}
_REPO_OVERRIDABLE_SUFFIX_SECTIONS = frozenset({"language_extension_map_org"})


# Keep individual settings in otherwise repository-configurable sections host-only.
# Protect generic provider connection locations and credentials in every section,
# using the exceptions above only for documented repository preferences.
REPO_HOST_ONLY_KEYS_BY_SECTION = {
    "aws": frozenset({"aws_access_key_id", "aws_region_name"}),
    # Keep api_base, api_type and api_version host-controlled, matching the comment-argument filter.
    "azure_ad": frozenset({"api_base"}),
    "azure_devops": frozenset({"pat"}),
    # agent_identity decides which Azure DevOps comments PR-Agent treats as its own and may edit,
    # so the reviewed repository must not choose it.
    "azure_devops_server": frozenset({"agent_identity"}),
    "bitbucket": frozenset({"auth_type"}),
    "databricks": frozenset({"api_base"}),
    "gerrit": frozenset({"command_timeout_seconds", "webhook_password", "webhook_username"}),
    "gitea": frozenset({"skip_ssl_verification", "ssl_ca_cert"}),
    # agent_login decides which comments PR-Agent treats as its own and may edit, so the
    # reviewed repository must not choose it.
    "github": frozenset({
        "agent_login", "deployment_type", "polling_repositories",
        "seconds_between_requests", "seconds_between_writes", "api_retries", "ratelimit_retries",
    }),
    # The trusted Host may disable the App-mode override, but repository files
    # must not switch authentication away from the verified installation.
    "github_app": frozenset({"override_deployment_type"}),
    "gitlab": frozenset({"auth_type", "ssl_verify"}),
    "huggingface": frozenset({"api_base"}),
    # Jira lookups use the host's Atlassian credentials, so the reviewed repository must not
    # choose the site or account they authenticate as, or widen the project allowlist they may read.
    "jira": frozenset({"cloud_id", "jira_api_email", "jira_site", "project_keys"}),
    # External ticket lookups must stay within the scope chosen by the token operator.
    "asana": frozenset({"project_gids"}),
    "linear": frozenset({"team_keys"}),
    # extra_headers is attached to every model request, so on a shared gateway that routes or
    # authenticates by header the reviewed repository must not choose the headers the operator sends.
    # suppress_debug_info sets a LiteLLM process global, so one repository must not change it for the others.
    "litellm": frozenset({"extra_headers", "suppress_debug_info"}),
    "moonshot": frozenset({"api_base"}),
    "ollama": frozenset({"api_base"}),
    "openai": frozenset({"api_base", "api_type", "api_version"}),
    "openrouter": frozenset({"api_base"}),
    # The CLI sets these for --diff-file and --stdin. Any plain_diff.content switches the command to the
    # plain-diff provider, which writes its output to output_path and json_output_path on the host.
    "plain_diff": frozenset({"content", "json_output_path", "output_path"}),
    # structural_reach_input_file is read from the host and echoed into the review, and outside
    # GITHUB_WORKSPACE nothing bounds the path. extra_risky_shapes contains custom regex patterns
    # compiled and run against diff hunks, so repository settings must not specify untrusted patterns.
    # require_artifact_findings quotes CI output into the public review, so only the host turns it on.
    # Verdict bounds and sensitive-path patterns must come from host configuration: repo files
    # must not weaken the checks that gate a no_concerns_found recommendation.
    # The per-check merge-verdict toggles belong to the operator for the same reason: disabling
    # enable_merge_verdict_risk_check drops the .github/workflows/** sensitive-path veto, so a
    # repository that could set them could approve its own failing gate.
    "pr_reviewer": frozenset({
        "enable_merge_verdict_authors_check",
        "enable_merge_verdict_changed_lines_check",
        "enable_merge_verdict_ci_check",
        "enable_merge_verdict_risk_check",
        "enable_merge_verdict_staleness_check",
        "extra_risky_shapes", "max_changed_lines", "publish_error_details", "require_artifact_findings",
        "sensitive_paths", "structural_reach_input_file",
    }),
    # List the sibling repositories whose files and GitHub tickets a consuming repo
    # (or a comment command) may select into model context. A repo's .pr_agent.toml alone must
    # not be able to name an arbitrary same-owner private sibling: the actor check bounds who
    # triggers the read, not who chose the target or where the output lands, so a sibling
    # collaborator running /review on a public repo would otherwise print the sibling's private
    # content into that public thread. The list stays host-only (default empty).
    # repo_context_max_sibling_files bounds sibling-repository fetches per repo-context build.
    # Letting a repo's .pr_agent.toml or a comment command raise it would defeat the safety
    # bound and let a commenter force unbounded cross-repository API calls; it stays host-only.
    # repo_context_sibling_namespaces names the namespaces besides its own that a reviewed
    # repository's approved siblings may resolve into. A repo that could set it would hand
    # itself the second half of the bound the allowlist above enforces, so the operator who
    # approves the repositories also approves the namespaces they may live in.
    # description_issue_regex is compiled and run with finditer over the whole
    # pull-request description, which is attacker-supplied and not length-capped. A pattern
    # whose matching is ambiguous backtracks exponentially, so a caller who can choose it can
    # burn a worker for an unbounded time on a short body. The setting is only meaningful as
    # an operator choice, and this is what makes it one: without it, [config] is otherwise
    # repo-configurable, so a reviewed repo's .pr_agent.toml or a comment argument could
    # supply the pattern. The operator still sets it through host configuration.
    # global_settings_repo names the repository whose .pr_agent.toml applies to every repository
    # in the namespace, so the operator chooses it, not a reviewed repo or a comment argument.
    # use_group_settings_file opts into inheriting GitLab subgroup defaults; only the operator
    # may enable it, not a repository settings file or an untrusted comment argument.
    # extra_config_url is host-only: the next apply_repo_settings() call fetches it over
    # HTTP(S) (attaching PR_AGENT_EXTRA_CONFIG_AUTH_HEADER) and merges *every* section of the
    # response into runtime settings without host-key filtering. A malicious reviewed repo
    # would otherwise repoint that fetch to an arbitrary internal URL (SSRF), exfiltrate the
    # auth header, and override secrets/model routing/output sinks wholesale. CLI arguments
    # for it are already blocked; the repo-settings entry point now matches.
    # Provider request timeouts stay host-controlled so repository settings cannot lengthen
    # worker occupancy across SDK retries. Command arguments enforce this same boundary.
    # bot_display_name sets the operator branding shown in PR comments, so a reviewed repo or a
    # comment argument must not be able to impersonate another service (e.g. "GitHub Security").
    # enable_auto_approval lets a reviewed repository switch on an approval action taken with
    # the host's credentials, so only the operator may enable it.
    # is_auto_command is a trusted dispatch marker; repository settings and comment
    # arguments must not impersonate or disable automatic webhook processing.
    # system_instructions is appended to every model system prompt. A repository or comment
    # must not be able to remove or replace an operator's mandatory policy.
    # custom_comment_footer is operator text published under the bot's comments, so a
    # repository or comment must not be able to rewrite or remove it.
    "config": frozenset({
        "bot_display_name",
        "custom_comment_footer",
        "extra_config_url",
        "description_issue_regex",
        "enable_auto_approval",
        "enable_custom_labels",
        "is_auto_command",
        "global_settings_repo",
        "use_group_settings_file",
        "http_request_timeout",
        "repo_context_max_sibling_files",
        "repo_context_sibling_namespaces",
        "repo_context_sibling_repos",
        "num_retries",
        "system_instructions",
    }),
}


def canonical_setting_name(name) -> str:
    """Normalise a setting name the way Dynaconf resolves it on lookup."""
    return str(name).strip().upper().lower()


def is_repo_host_only_key(section: str, key: str) -> bool:
    """Return whether a repository must not override a setting."""
    section = canonical_setting_name(section)
    key = canonical_setting_name(key)
    allowed_keys = REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION.get(section)
    if allowed_keys is not None and key not in allowed_keys:
        return True
    if key in REPO_HOST_ONLY_KEYS_BY_SECTION.get(section, frozenset()):
        return True
    return (
        section not in _REPO_OVERRIDABLE_SUFFIX_SECTIONS
        and key not in _REPO_OVERRIDABLE_SUFFIX_KEYS_BY_SECTION.get(section, frozenset())
        and key.endswith(_CONNECTION_KEY_SUFFIXES)
    )


def should_skip_config_key(section: str, key: str, skip_keys=()) -> bool:
    """Return whether a setting must be omitted from published configuration output."""
    key_name = canonical_setting_name(key)
    if is_repo_host_only_key(str(section), key_name):
        return True
    if key_name in {canonical_setting_name(skip_key) for skip_key in skip_keys}:
        return True
    return any(part in key_name for part in ("key", "secret", "token", "private"))


# Keys that repositories may still configure from their own default-branch settings but that
# comment/CLI *arguments* must never override. repo_context_files selects which repository and
# sibling files are fetched and rendered as the model's instruction context, so an untrusted
# commenter must not be able to point the bot at arbitrary sibling repo content. Values curated
# by the repo's maintainers in .pr_agent.toml stay accepted (apply_repo_settings does not consult
# this map); only CliArgs.validate_user_args enforces it, so repo settings and comment args do
# not drift. repo_context_max_glob_matches bounds how many files those entries fetch, so it
# follows the same rule. repo_context_expand_imports adds repository-controlled provider
# fetches, so a comment argument cannot enable it either.
# github_action_config.fail_on_command_errors decides whether a command's recorded failure fails the
# GitHub Action. The runner reads it after the command has applied its arguments, so a comment
# such as `/review --github_action_config.fail_on_command_errors=false` could turn a failed review
# into a green workflow; the workflow's operator sets it instead.
# reasoning_effort, openrouter.reasoning_max_tokens and pr_similar_issue.max_issues_to_scan raise
# model spend, and add_user_to_requests / litellm.add_session_id_to_requests send the PR's host and
# repository path to the model provider. litellm.turn_off_message_logging sets a LiteLLM process
# global, so one comment would silence callbacks for every later request on the server.
CLI_HOST_ONLY_KEYS_BY_SECTION = {
    "config": frozenset({
        "add_user_to_requests",
        "branch_issue_regex",
        "ai_timeout",
        "enable_custom_labels",
        "fallback_models",
        "include_pr_labels",
        "num_retries",
        "output_relevant_configurations",
        "reasoning_effort",
        "repo_context_files",
        "repo_context_max_glob_matches",
        "repo_context_expand_imports",
        "skip_unchanged_diff",
        "system_instructions",
    }),
    "github_action_config": frozenset({"fail_on_command_errors"}),
    "ignore": frozenset({"regex"}),
    "litellm": frozenset({"add_session_id_to_requests", "turn_off_message_logging"}),
    "openrouter": frozenset({"reasoning_effort", "reasoning_max_tokens"}),
    # Host-only in repository settings too (see REPO_HOST_ONLY_KEYS_BY_SECTION); the CLI sets them directly.
    "plain_diff": frozenset({"content", "json_output_path", "output_path"}),
    "pr_description": frozenset({"max_ai_calls"}),
    # PR comments must not enable ticket reads performed with the operator's credentials.
    "pr_questions": frozenset({"resolve_threads", "use_ticket_context"}),
    # A commenter must not choose which host file the structural-reach row reads, or turn on quoting of CI output.
    # A commenter must also not disable a merge-verdict check for the run that decides its own PR; the host
    # (configuration or environment) sets these.
    "pr_reviewer": frozenset({
        "enable_large_pr_chunking",
        "enable_merge_verdict_authors_check",
        "enable_merge_verdict_changed_lines_check",
        "enable_merge_verdict_ci_check",
        "enable_merge_verdict_risk_check",
        "enable_merge_verdict_staleness_check",
        "enable_risk_checks",
        "extra_risky_shapes",
        "max_changed_lines",
        "max_commits_per_review",
        "max_number_of_calls",
        "per_commit_review",
        "publish_merge_recommendation_status",
        "require_artifact_findings",
        "sensitive_paths",
        "structural_reach_input_file",
    }),
    "pr_similar_issue": frozenset({"force_update_dataset", "max_issues_to_scan"}),
    "pr_update_changelog": frozenset({"push_changelog_changes", "changelog_path"}),
}

# Keys a per-directory `.pr_agent.toml` can never override, even when their section is
# otherwise open (None) in REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS. Nested files live in
# the working repository where any contributor can edit them, so keys that perform
# host-side writes (label mutation, resolving human review threads, publishing inline
# review findings, replacing pull-request labels with reviewer effort/security labels) or
# consume unbounded external resources (forcing a full issue-index refresh, scanning
# arbitrary issue counts, or repointing the vector backend) stay root-config- or host-
# controlled. Likewise, keys that rewrite pull-request metadata (AI title generation,
# comment-only description publication) stay root-controlled so a nested file cannot
# bypass the operator's choice of which PR fields the bot edits. Ticket extraction
# (require_ticket_analysis_review, use_ticket_context) stays root-controlled too: enabling it from a nested
# file would make the bot run authenticated Jira lookups the root config already disabled.
# Thread-history collection (pr_questions.use_conversation_history) is
# also root-controlled so a nested file cannot re-enable sending private review-thread
# discussion bodies to the model after the operator opted out.
# Similarly, budget/call-count controls (max_number_of_calls, max_ai_calls, parallel_calls,
# enable_large_pr_chunking, per_commit_review, max_commits_per_review, enable_large_pr_handling,
# async_ai_calls) are restricted so a nested file cannot multiply AI calls independently of the host-trusted defaults.
# The merge-verdict check toggles are restricted here too: a nested file must not switch off a
# deterministic gate its own pull request cannot satisfy.
PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION = {
    "pr_reviewer": frozenset({
        "enable_large_pr_chunking", "max_number_of_calls", "per_commit_review", "max_commits_per_review",
        "enable_merge_verdict_authors_check", "enable_merge_verdict_changed_lines_check",
        "enable_merge_verdict_ci_check", "enable_merge_verdict_risk_check",
        "enable_merge_verdict_staleness_check",
        "inline_key_issues", "enable_review_labels_security",
        "enable_review_labels_effort", "require_estimate_effort_to_review",
        "require_security_review", "require_ticket_analysis_review", "max_previous_findings_chars",
        "max_changed_lines", "sensitive_paths",
    }),
    "pr_description": frozenset({
        "publish_labels", "enable_large_pr_handling", "max_ai_calls", "async_ai_calls",
        "generate_ai_title", "publish_description_as_comment",
        "publish_description_as_comment_persistent",
    }),
    "pr_questions": frozenset({"resolve_threads", "use_conversation_history", "use_ticket_context"}),
    "pr_code_suggestions": frozenset({
        "committable_code_suggestions",
        # The deprecated pre-1.0 spelling stays host-only for the same reason: a nested file
        # must not be able to flip inline fixes to committable comments through the alias that
        # get_committable_code_suggestions() still accepts. This layer works by subtraction
        # (the whole section is overridable in REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS), and
        # an unrecognized key survives the merge, so leaving the alias out of this set would
        # hand a nested file the very control the canonical name is denied.
        "commitable_code_suggestions",
    }),
    "pr_similar_issue": frozenset({"force_update_dataset", "max_issues_to_scan", "vectordb", "skip_comments"}),
}

# Sections a *per-directory* `.pr_agent.toml` may override at all. Nested config
# files live in the working repository where any contributor can edit them, so this
# layer is deliberately narrower than the root/global repo settings: command
# instructions, suggestion limits, ignore lists and model routing only. A frozenset
# value restricts the section to those keys; None allows every key in the section.
# Secrets, identity and deployment-critical settings (provider tokens, git_provider,
# push_outputs, skills, prompt_fragments, ...) can only be influenced from the root
# config or host environment, never from a nested file.
#
# Command sections that can trigger bot-side writes (commits, changelog pushes) or
# read/connect from arbitrary URLs or paths are likewise restricted to drop-only keys:
# `pr_update_changelog` cannot be given `push_changelog_changes` (a nested config
# must not cause the bot to commit), and `pr_help_docs` cannot be given `repo_url`,
# `docs_path`, or `supported_doc_exts` (`repo_url` can be resolved into a token-embedded
# clone URL, while `docs_path` plus `supported_doc_exts` can point collection at any
# repository path or extension, so a nested file could read arbitrary source files into
# the model prompt).
#
# The `ignore` section is open to `glob` only: fnmatch translates glob patterns
# into bounded regexes, whereas `ignore.regex` accepts arbitrary expressions that
# filter_ignored() compiles and matches against every changed filename on every
# review. A catastrophic-backtracking pattern committed in a nested file could
# stall a worker, so nested files keep the bounded glob form only. The expansion
# that glob form allows is bounded by the per-glob and per-list variant ceilings
# in pr_agent/algo/file_filter.py; each glob is also capped at 1024 characters.
# The number of globs a nested file may list is not capped here.
#
# The `config` section lists model-routing and output knobs but deliberately
# excludes the repo-context builders: `repo_context_files` fetches every listed
# file in full and `repo_context_max_lines` sizes the trimmed output, so without
# a host-trusted upper bound a nested file could balloon repository calls and
# token budget whenever a command builds context for a directory it crosses. Those
# knobs stay root-/host-controlled. `fallback_models` is excluded too: the retry
# helper treats each entry as one routing attempt per failing model, so an
# arbitrarily long nested list could multiply AI calls; fallback routing stays
# root-/host-controlled. The token-budget keys (`max_model_tokens`,
# `custom_model_max_tokens`, `max_output_tokens`) are excluded as well because
# they directly size request context and completion limits, so without a trusted
# ceiling a nested file could inflate the size and cost of every model request.
REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS = {
    "config": frozenset({
        "model", "model_weak", "model_reasoning",
        "temperature", "response_language",
        "repo_context_from_default_branch",
    }),
    "ignore": frozenset({"glob"}),
    "pr_reviewer": None,
    "pr_description": None,
    "pr_questions": None,
    "pr_code_suggestions": None,
    "pr_add_docs": None,
    "pr_update_changelog": frozenset({"extra_instructions", "add_pr_link"}),
    "pr_help": None,
    "pr_help_docs": frozenset({"exclude_root_readme", "enable_help_text"}),
    "pr_similar_issue": None,
}
