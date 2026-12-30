import asyncio
import copy
import math
import re
import sys
import traceback
from urllib.parse import urlparse

import aiohttp

from pr_agent.algo.pr_processing import OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD
from pr_agent.algo.token_budget import AttemptTokenBudget, FallbackEligibleError
from pr_agent.algo.token_handler import TokenHandler
from pr_agent.algo.user_regex import UserRegexBudget, compile_user_regex
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.log import get_logger

# A `#N` that is the whole text of a link (HTML anchor or Markdown), e.g. Dependabot's changelog links.
_HASH_LINK_TEXT_PATTERN = re.compile(
    r"""<a\b(?:[^"'<>]|"[^"]*"|'[^']*')*>\s*(#\d+)\s*</a\s*>"""
    r"|\[\s*(#\d+)\s*\](?:\(|\[[^\]]*\])",
    re.IGNORECASE,
)


def _html_comment_spans(text):
    """Spans of closed HTML comments, found in one left-to-right pass."""
    spans, pos = [], 0
    while (start := text.find("<!--", pos)) != -1:
        end = text.find("-->", start + 4)
        if end == -1:
            break
        end += 3
        spans.append((start, end))
        pos = end
    return spans


def _non_reference_hash_starts(text, comment_spans):
    """Offsets of hashes inside comments or forming the whole text of a link."""
    starts = {i for start, end in comment_spans for i in range(start, end) if text[i] == "#"}
    for m in _HASH_LINK_TEXT_PATTERN.finditer(text):
        starts.add(m.start(1) if m.group(1) else m.start(2))
    return starts


def _is_non_reference_hash(text, start, end, non_reference_starts):
    """True when a bare `#N` at [start, end) is markup, a colour, or glued to a word, not an issue reference."""
    if start in non_reference_starts:
        return True
    # GFM decimal character references (e.g. &#8203;) require a trailing semicolon.
    if (start > 0 and text[start - 1] == "&" and text[end:end + 1] == ";"
            and text[start + 1:end].isascii()):
        return True
    # Glued to a word on either side: `issue#12`, `#0a0a0a`. A `owner/repo#N` tail is still a reference.
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        if not re.search(r"/[A-Za-z0-9._-]+$", text[max(0, start - 200):start]):
            return True
    if end < len(text) and (text[end].isalnum() or text[end] == "_"):
        return True
    # Tailwind arbitrary value: `bg-[#121212]`, `dark:bg-[#0a0a0a]`.
    if start >= 2 and text[start - 1] == "[" and (text[start - 2].isalnum() or text[start - 2] in "_-"):
        return True
    return False


def _github_ticket_pattern(base_url_html):
    """Match full issue URLs only on the provider's configured HTTPS web origin."""
    full_url = r"(?!)"
    try:
        origin = urlparse(base_url_html)
        host = origin.hostname
        port = origin.port
        if (origin.scheme == "https" and host and origin.username is None and origin.password is None
                and origin.path in ("", "/") and not origin.params and not origin.query and not origin.fragment
                and not origin.netloc.endswith(":")):
            host = f"[{host}]" if ":" in host else host
            authority = re.escape(host)
            authority += r"(?::443)?" if port in (None, 443) else f":{port}"
            full_url = (
                rf"(?<![\w@/])(?ai:https://{authority})/"
                r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/(?!\.{1,2}/)[A-Za-z0-9._-]+/issues/0*[1-9][0-9]*"
                r"(?![\w-]|/[\w-])"
            )
    except (AttributeError, TypeError, ValueError):
        get_logger().warning(
            "Could not parse the configured GitHub web origin; full issue-URL matching is disabled. "
            "Shorthand matching will still be attempted."
        )

    # Keep the six capture groups and their spans used by explicit/custom references.
    return re.compile(
        rf"({full_url})"
        r"|((?<![\w./-])([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)/([A-Za-z0-9._-]+)#(\d+)\b)"
        r"|(#\d+)"
    )
# Option A: issue number at start of branch or after /, followed by - or end (e.g. feature/1-test-issue, 123-fix).
# A year followed by a month (release/2026-11-15, deploy/2025-03) is a date, not an issue number.
BRANCH_ISSUE_PATTERN = re.compile(r"(?:^|/)(?!(?:19|20)\d\d-(?:0[1-9]|1[0-2])(?:[-/._]|$))(\d{1,6})(?=-|$)")
# A bare "#12345" is as likely to be an error code as an issue, so a shorthand reference is
# only followed up to this many digits. The bound matches BRANCH_ISSUE_PATTERN above: the same
# number written in a branch name and in the description should resolve the same way.
MAX_SHORTHAND_ISSUE_DIGITS = 6

# Cap on the total tickets analysed per PR, enforced at the Jira step (see add_jira_tickets).
# The provider-native lookups keep their own budgets (MAX_GITHUB_TICKETS, MAX_GITLAB_TICKETS,
# MAX_ASANA_TICKETS).
MAX_TICKETS = 5
# Upper bound on Jira lookups per PR. The key pattern also matches strings like "SHA-256"
# and "UTF-8", so candidates are tried until MAX_TICKETS resolve rather than truncated up
# front; this bounds the cost of a PR whose text is mostly key-shaped noise.
MAX_JIRA_FETCH_ATTEMPTS = 10
# Max characters kept from any ticket body or requirements field.
MAX_TICKET_CHARACTERS = 10000

# Jira REST API version. Pinned to "2" because extract_jira_tickets() reads description
# and custom fields as plain strings. v2 returns them that way; v3 returns ADF JSON dicts
# that would need separate parsing. The atlassian-python-api client defaults to "2" today,
# but pinning keeps the contract stable across dependency upgrades.
JIRA_API_VERSION = "2"

# Jira Cloud site name (the "<site>" in https://<site>.atlassian.net). Only Jira Cloud is
# supported: the base URL is built from this name rather than taken as a free-form URL, so
# repo-controlled config cannot redirect the authenticated request (and the token) to an
# arbitrary host. The name must be a single DNS label (letters, digits, hyphens) so it
# cannot contain '.', '/', ':', '@' etc. that would let it escape *.atlassian.net.
JIRA_SITE_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.IGNORECASE)
JIRA_CLOUD_ID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

# A Jira project key as configured in jira.project_keys: the "<PROJECT>" in PROJECT-123.
# Jira Cloud keys start with a letter, followed by letters or digits (PROJ, B2B, P2P).
# Bounded like the prefix in find_jira_tickets (2-10 characters) so an entry can only ever be
# a plain label, never a URL or a full ticket key. Case-sensitive: Jira project keys are
# upper case, so a configured "proj" is a typo rather than a spelling variant, and
# accepting it silently would widen the lookup to a project the repo never named. Keys
# found in the PR text are still matched case-insensitively and upper-cased
# (find_jira_tickets) before they are compared.
JIRA_PROJECT_KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{1,9}$")


def _jira_cloud_base_url():
    """
    Return the Jira Cloud gateway URL for a valid cloud ID, or the site URL for classic
    tokens. A validated site name is used rather than a free-form base URL, ensuring
    authenticated requests stay on Atlassian-controlled hosts even if settings were
    overridden by untrusted repository configuration.
    """
    site = get_settings().get("JIRA.JIRA_SITE", None)
    cloud_id = get_settings().get("JIRA.CLOUD_ID", None)
    if cloud_id:
        if not isinstance(cloud_id, str) or not JIRA_CLOUD_ID_PATTERN.fullmatch(cloud_id.strip()):
            get_logger().warning(
                "Invalid jira.cloud_id; expected a UUID. Skipping Jira ticket lookup.")
            return None
    if cloud_id is not None and not isinstance(cloud_id, str):
        get_logger().warning(
            "Invalid jira.cloud_id; expected a UUID. Skipping Jira ticket lookup.")
        return None
    site = str(site or "").strip()
    if not site:
        return None
    if not JIRA_SITE_PATTERN.fullmatch(site):
        get_logger().warning(
            f"Invalid jira_site '{site}'; expected a Jira Cloud site name like 'mycompany' "
            f"(the '<site>' in https://<site>.atlassian.net). Skipping Jira ticket lookup.")
        return None
    if cloud_id:
        return f"https://api.atlassian.com/ex/jira/{cloud_id.strip()}"
    return f"https://{site}.atlassian.net"


def _jira_project_keys():
    """
    Return the configured jira.project_keys allowlist as a set of project keys, or None
    when a wildcard was supplied (look up every key found).

    An unconfigured setting (None) or a top-level string that is blank (the shell spelling
    of an unset environment variable, `jira__project_keys=""`) defaults to the wildcard
    behaviour, returning None.
    A wildcard ("*") in the list or string means look up every key found, returning None.
    An empty list or container disables Jira ticket lookups, returning an empty set.

    Everything else is a supplied value and is judged on its entries. Entries that are not
    plain upper-case project keys (or "*"), including a blank one (so `[""]` is a malformed
    override), are ignored with a warning, and a supplied value left with no valid entry
    yields an empty set, which drops every key. So does a value that is not a list at all
    (a boolean or number from a YAML or CLI override). A typo fails closed instead of
    silently widening the lookup to every key-shaped string. Accepts a list or a
    comma-separated string, the latter for environment-variable overrides
    (jira__project_keys="PROJ,OPS").
    """
    configured = get_settings().get("JIRA.PROJECT_KEYS", None)
    if configured is None:
        return None
    if isinstance(configured, str):
        if not configured.strip():
            return None
        configured = configured.split(",")
    elif not isinstance(configured, (list, tuple)):
        # A YAML/CLI override such as `project_keys=true` or `=false` is neither
        # "unset" nor a list; fail closed rather than guess what it meant.
        get_logger().warning(
            f"jira.project_keys must be a list of project keys, got {type(configured).__name__}; "
            "skipping Jira ticket lookup until it is fixed")
        return set()
    if not configured:
        # An empty container disables Jira ticket lookups.
        return set()
    allowed = set()
    for index, item in enumerate(configured):
        # Only strings are candidates: a TOML/YAML boolean or null in the list must not
        # be stringified into a key-shaped label ("TRUE", "NONE") that then filters.
        key = item.strip() if isinstance(item, str) else item
        if key == "*":
            return None
        if not isinstance(key, str) or not JIRA_PROJECT_KEY_PATTERN.match(key):
            # The entry is named by position and type, never quoted back. Its content is
            # configuration this command does not control: it can be long, hold a secret
            # pasted into the wrong setting, or carry newlines that would forge log
            # lines. The position is what an operator needs to find and fix it.
            get_logger().warning(
                f"Ignoring invalid jira.project_keys entry at index {index} "
                f"(type {type(item).__name__}); expected a plain upper-case project key "
                "like 'PROJ'")
            continue
        allowed.add(key)
    if not allowed:
        get_logger().warning(
            "jira.project_keys has no valid entry; skipping Jira ticket lookup until it is fixed")
    return allowed


def find_jira_tickets(text):
    # Regular expression patterns for JIRA tickets. Matching is case-insensitive so
    # lowercased branch names (e.g. bugfix/abc-123-description) are detected; keys are
    # normalized to upper case to match Jira's canonical form. A key never starts inside a
    # run of letters and digits, so part of a hex ID (4f3a9c1e-2716) or of a long word
    # (authentication-2) is not a key, while an underscore still separates one (feature_abc-123).
    # The end follows the same rule: abc-123_fix holds a key, abc-123x does not.
    patterns = [
        r'\b[A-Z][A-Z0-9]{1,9}-\d{1,7}(?![A-Z0-9])',  # Standard JIRA ticket format (e.g., PROJ-123 or B2B-7)
        # JIRA URL or just the ticket
        r'(?:https?://[^\s/]+/browse/)?(?<![A-Z0-9])([A-Z][A-Z0-9]{1,9}-\d{1,7})(?![A-Z0-9])'
    ]

    # Preserve first-seen order while de-duplicating, so the MAX_TICKETS cap applied
    # later is deterministic across runs (a plain set would fetch arbitrary tickets).
    seen = set()
    tickets = []
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                # If it's a tuple (from the URL pattern), take the last non-empty group
                ticket = next((m for m in reversed(match) if m), None)
            else:
                ticket = match
            if ticket:
                ticket = ticket.upper()
                if ticket not in seen:
                    seen.add(ticket)
                    tickets.append(ticket)

    return tickets


def _get_jira_client():
    """
    Build a Jira Cloud client from the [jira] settings. Returns None if Jira is not
    configured. With a valid cloud ID, scoped or service-account tokens use the Atlassian
    API gateway; otherwise the base URL is derived from the validated site name so
    untrusted repository configuration cannot redirect the authenticated request to an
    arbitrary host. Cloud authenticates with the account email and API token. The REST
    API version is pinned via JIRA_API_VERSION (see its definition for why).
    """
    site = get_settings().get("JIRA.JIRA_SITE", None)
    api_email = get_settings().get("JIRA.JIRA_API_EMAIL", None)
    api_token = get_settings().get("JIRA.JIRA_API_TOKEN", None)
    base_url = _jira_cloud_base_url()  # None if site is missing or invalid (already warned if invalid)
    if not (base_url and api_email and api_token):
        # Warn when Jira is partially configured: some [jira] value is set but the required
        # site + email + token are incomplete, which is likely a mistake. Stay silent when
        # nothing is set (Jira simply not in use), and don't double-warn when the site was
        # set but invalid (_jira_cloud_base_url already warned about that).
        site_set_but_invalid = site and not base_url
        if any([site, api_email, api_token]) and not site_set_but_invalid:
            missing = [
                name for name, value in (
                    ("jira_site", site),
                    ("jira_api_email", api_email),
                    ("jira_api_token", api_token),
                ) if not value
            ]
            get_logger().warning(
                f"Jira is partially configured; skipping Jira ticket lookup. Missing: {', '.join(missing)}")
        return None
    try:
        from atlassian import Jira
    except ModuleNotFoundError:
        get_logger().warning(
            "Jira ticket lookup requires the Bitbucket integration dependencies. "
            "Install pr-agent[bitbucket] to enable Jira support."
        )
        return None

    try:
        return Jira(url=base_url, username=api_email, password=api_token, api_version=JIRA_API_VERSION)
    except Exception as e:
        get_logger().error(f"Failed to initialize Jira client: {e}",
                           artifact={"traceback": traceback.format_exc()})
        return None


def extract_jira_tickets(text, max_characters=MAX_TICKET_CHARACTERS, max_tickets=MAX_TICKETS):
    """
    Find Jira ticket keys in the given text and fetch their content. Returns a list of
    ticket dicts in the same shape used by the rest of the ticket-analysis flow. Returns
    an empty list when no keys are found or when Jira is not configured.

    Candidates are tried in first-seen order until max_tickets resolve or
    MAX_JIRA_FETCH_ATTEMPTS lookups have been made. Counting resolved tickets rather than
    truncating the candidate list keeps key-shaped noise ("SHA-256", "UTF-8") from
    displacing a real ticket that appears later in the text.

    When jira.project_keys is configured, candidates whose prefix isn't in that allowlist
    are dropped before any lookup, so they don't consume a fetch attempt.
    """
    # Look for keys before building a client: most PRs have none, and building the
    # client first would do needless work (and log a noisy init failure if Jira is
    # misconfigured) even when there is nothing to fetch.
    keys = find_jira_tickets(text or "")
    if not keys:
        return []

    # Optional allowlist: key-shaped false positives like "SHA-256" or "UTF-8" match the
    # regex but aren't real Jira keys. Filtering by known project prefixes here means they
    # never consume one of the MAX_JIRA_FETCH_ATTEMPTS lookups below. Wildcard ["*"] keeps
    # unfiltered behaviour; an empty list disables lookup; a supplied but invalid allowlist
    # drops every key (see _jira_project_keys).
    allowed_projects = _jira_project_keys()
    if allowed_projects is not None:
        # Partitioned in one pass: the candidate list is not capped until lookups begin,
        # so a PR carrying many distinct key-shaped tokens would otherwise pay a
        # membership scan of the skipped list for every one of them.
        kept, skipped = [], []
        for key in keys:
            target = kept if key.split("-", 1)[0] in allowed_projects else skipped
            target.append(key)
        if skipped:
            get_logger().debug(
                f"Skipping Jira lookup for keys outside jira.project_keys: {', '.join(skipped)}")
        keys = kept
        if not keys:
            return []

    jira_client = _get_jira_client()
    if jira_client is None:
        return []

    site = str(get_settings().get("JIRA.JIRA_SITE", "") or "").strip()
    ticket_base_url = (
        f"https://{site}.atlassian.net"
        if JIRA_SITE_PATTERN.fullmatch(site)
        else ""
    )
    # Custom field that holds acceptance criteria / requirements. The field id is
    # instance-specific (e.g. "customfield_10127"), so it must be configured; empty
    # means no requirements are extracted.
    requirements_field = get_settings().get("JIRA.JIRA_REQUIREMENTS_FIELD", "") or ""
    requested_fields = "summary,description,labels"
    if requirements_field:
        if isinstance(requirements_field, str) and re.fullmatch(r"customfield_[0-9]+", requirements_field):
            requested_fields += "," + requirements_field
        else:
            # Preserve other existing field keys without interpreting them as Jira selectors.
            requested_fields = "*all"
    tickets_content = []
    for attempt, key in enumerate(keys, start=1):
        if len(tickets_content) >= max_tickets:
            get_logger().info(f"Reached the cap of {max_tickets} Jira tickets; skipping remaining keys")
            break
        if attempt > MAX_JIRA_FETCH_ATTEMPTS:
            get_logger().info(
                f"Stopped after {MAX_JIRA_FETCH_ATTEMPTS} Jira lookups; skipping remaining keys")
            break
        try:
            issue = jira_client.issue(key, fields=requested_fields)
        except Exception as e:
            get_logger().warning(f"Failed to fetch Jira ticket {key}: {e}")
            continue
        if not issue:
            continue

        fields = issue.get("fields", {}) or {}
        # The client is pinned to REST v2 (see _get_jira_client), which returns
        # description and rich-text custom fields as plain wiki-markup strings. The
        # isinstance guards below defend against anything non-string (e.g. v3 ADF dicts).
        body = fields.get("description") or ""
        if not isinstance(body, str):
            body = ""
        if len(body) > max_characters:
            body = body[:max_characters] + "..."

        requirements = ""
        if requirements_field:
            requirements = fields.get(requirements_field) or ""
            if not isinstance(requirements, str):
                requirements = ""
            if len(requirements) > max_characters:
                requirements = requirements[:max_characters] + "..."

        labels = fields.get("labels", []) or []
        tickets_content.append({
            "ticket_id": key,
            "ticket_url": f"{ticket_base_url}/browse/{key}" if ticket_base_url else "",
            "title": fields.get("summary", ""),
            "body": body,
            "requirements": requirements,
            "labels": ", ".join(labels),
        })
    return tickets_content


def _get_pr_title(git_provider) -> str:
    """Return the PR/MR title across providers (GitHub/Bitbucket use .pr, GitLab .mr)."""
    for attr in ("pr", "mr"):
        obj = getattr(git_provider, attr, None)
        title = getattr(obj, "title", None)
        if title:
            return title
    return ""


def add_jira_tickets(git_provider, tickets_content):
    """
    Provider-agnostic Jira lookup. Scans the PR title, description and branch name for
    Jira ticket keys and appends any found tickets to tickets_content (de-duplicated by
    ticket_url). No-op when Jira is not configured. Works for any git provider, since it
    only relies on get_user_description() and get_pr_branch().

    MAX_TICKETS is the overall per-PR cap, so any provider-native tickets already in
    tickets_content count against it: only the remaining budget is offered to the Jira
    lookup, keeping the existing tickets first.
    """
    try:
        if len(tickets_content) >= MAX_TICKETS:
            return tickets_content
        jira_context = "\n".join(filter(None, [
            _get_pr_title(git_provider),
            git_provider.get_user_description() or "",
            git_provider.get_pr_branch() or "",
        ]))
        existing_urls = {t.get("ticket_url") for t in tickets_content}
        remaining = MAX_TICKETS - len(tickets_content)
        for jira_ticket in extract_jira_tickets(jira_context, MAX_TICKET_CHARACTERS, remaining):
            if jira_ticket.get("ticket_url") not in existing_urls:
                tickets_content.append(jira_ticket)
    except Exception as e:
        get_logger().error(f"Error extracting Jira tickets: {e}",
                           artifact={"traceback": traceback.format_exc()})
    return tickets_content


_ASANA_TASK_URL_PATTERN = re.compile(
    r"https://app\.asana\.com/(?:"
    r"0/\d+/(?P<legacy_task_gid>\d+)(?:/f)?"
    r"|1/\d+/(?:project/\d+/|home/)?task/(?P<current_task_gid>\d+)(?:/comment/\d+)?"
    r")/?(?=$|[^\w/])"
)
# Security boundary: keep the token-bearing request target fixed to Asana rather than making it configurable.
ASANA_TASK_API_URL = "https://app.asana.com/api/1.0/tasks/{task_gid}"
ASANA_TASK_OPT_FIELDS = "gid,name,notes,permalink_url,tags.name,projects.gid"
DEFAULT_ASANA_REQUEST_TIMEOUT = 10
MAX_ASANA_REQUEST_TIMEOUT = 60
MAX_ASANA_TICKETS = 3
LINEAR_API_URL = "https://api.linear.app/graphql"
LINEAR_ISSUE_QUERY = """
query PrAgentLinearIssue($id: String!) {
  issue(id: $id) {
    id identifier url title description
    labels(first: 20) { nodes { name } }
  }
}
"""
DEFAULT_LINEAR_REQUEST_TIMEOUT = 10
MAX_LINEAR_REQUEST_TIMEOUT = 60
MAX_LINEAR_TICKETS = 3
_LINEAR_ISSUE_PATH_PATTERN = re.compile(
    r"/([A-Za-z0-9_-]+)/issue/([A-Za-z][A-Za-z0-9]*-[0-9]+)(?:/[^/]+)?/?"
)
_LINEAR_URL_PATTERN = re.compile(r"(?<![\w@/])https://linear\.app/[^\s<>\[\]()`\"']+")
_LINEAR_TEAM_KEY_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_ASANA_PROJECT_GID_PATTERN = re.compile(r"[0-9]+")
MAX_GITHUB_TICKETS = 3
MAX_GITHUB_TICKET_LOOKUPS = 30
MAX_SUB_ISSUES_PER_TICKET = 10
MAX_GITLAB_TICKETS = 3
MAX_GITLAB_TICKET_LOOKUPS = 10
GITLAB_TICKET_PATTERN = re.compile(
    r"(?P<url>https?://[^\s<>(),;]+)"
    r"|(?<![\w./-])(?P<project>[\w.-]+(?:/[\w.-]+)+)#(?P<project_issue>\d+)\b"
    r"|(?<![\w/#])#(?P<local_issue>\d+)\b"
)
GITLAB_ISSUE_PATH_PATTERN = re.compile(r"/-/(?:issues|work_items)/(?P<iid>\d+)(?=/|$)")


def fit_related_tickets_to_prompt_budget(
    pr,
    raw_vars: dict,
    system_prompt: str,
    user_prompt: str,
    model: str,
    *,
    ai_handler=None,
    image_path: str | None = None,
    output_token_reserve=None,
    default_output_tokens: int = OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD,
    additional_input_reserve: int = OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD,
) -> tuple[dict, TokenHandler]:
    """Fit complete related-ticket records while preserving room for the PR diff."""
    prompt_vars = copy.deepcopy(raw_vars)
    raw_tickets = prompt_vars.get("related_tickets")
    if not isinstance(raw_tickets, list):
        raw_tickets = prompt_vars["related_tickets"] = []

    full_budget = AttemptTokenBudget.for_prompt_attempt(
        model,
        pr,
        prompt_vars,
        system_prompt,
        user_prompt,
        ai_handler=ai_handler,
        image_path=image_path,
        output_token_reserve=output_token_reserve,
    )
    prompt_token_limit = full_budget.input_token_limit(
        default_output_tokens,
        preserve_minimum=True,
        additional_input_reserve=additional_input_reserve,
    )
    if not raw_tickets or full_budget.prompt_tokens <= prompt_token_limit:
        full_budget.require_input_capacity(
            default_output_tokens,
            preserve_minimum=True,
        )
        return prompt_vars, full_budget.token_handler

    best_vars = None
    best_budget = None
    lower_bound = 0
    upper_bound = len(raw_tickets) - 1
    while lower_bound <= upper_bound:
        prefix_size = (lower_bound + upper_bound) // 2
        candidate_vars = {
            key: copy.deepcopy(value)
            for key, value in prompt_vars.items()
            if key != "related_tickets"
        }
        candidate_vars["related_tickets"] = copy.deepcopy(raw_tickets[:prefix_size])
        candidate_vars["related_tickets_omitted"] = len(raw_tickets) - prefix_size
        candidate_budget = AttemptTokenBudget.for_prompt_attempt(
            model,
            pr,
            candidate_vars,
            system_prompt,
            user_prompt,
            ai_handler=ai_handler,
            image_path=image_path,
            output_token_reserve=output_token_reserve,
        )
        if candidate_budget.prompt_tokens > prompt_token_limit:
            upper_bound = prefix_size - 1
        else:
            best_vars = candidate_vars
            best_budget = candidate_budget
            lower_bound = prefix_size + 1

    if best_vars is None or best_budget is None:
        raise FallbackEligibleError("Related-ticket omission marker exceeds the prompt token budget")

    prompt_vars = best_vars
    included_tickets = len(prompt_vars["related_tickets"])
    get_logger().info(
        "Clipped related tickets to preserve the prompt token budget",
        artifact={
            "included_tickets": included_tickets,
            "omitted_tickets": len(raw_tickets) - included_tickets,
            "model": model,
        },
    )

    best_budget.require_input_capacity(
        default_output_tokens,
        preserve_minimum=True,
    )

    return prompt_vars, best_budget.token_handler


def _external_ticket_scope(setting: str, pattern: re.Pattern, *, numeric: bool = False) -> set[str] | None:
    """Read a host allowlist; only an explicit wildcard (or the default) allows all."""
    configured = get_settings().get(setting, ["*"])
    if isinstance(configured, str):
        configured = configured.split(",")
    elif numeric and type(configured) is int:
        # Dynaconf can parse a single numeric environment value as an integer.
        configured = [configured]
    elif not isinstance(configured, (list, tuple)):
        get_logger().warning(f"Invalid {setting}; skipping ticket lookups")
        return set()

    allowed = set()
    for item in configured:
        if numeric and type(item) is int:
            item = str(item)
        if isinstance(item, str):
            item = item.strip()
            if item == "*":
                return None
            if pattern.fullmatch(item):
                allowed.add(item.upper())
                continue
        get_logger().warning(f"Ignoring invalid entry in {setting}")
    return allowed


def _asana_project_gids() -> set[str] | None:
    return _external_ticket_scope("asana.project_gids", _ASANA_PROJECT_GID_PATTERN, numeric=True)


def find_asana_tickets(text: str | None) -> list:
    """Extract Asana task references from text.

    Supports legacy ``/0/{project_gid}/{task_gid}`` links and current ``/1/.../task/{task_gid}``
    permalinks. Tasks are de-duplicated by GID while preserving their first-seen order.

    Args:
        text: The text to scan for Asana task references.

    Returns:
        A list of Asana task URLs.
    """
    if not isinstance(text, str) or not text:
        return []

    seen_task_gids = set()
    tickets = []
    for match in _ASANA_TASK_URL_PATTERN.finditer(text):
        task_gid = match.group("legacy_task_gid") or match.group("current_task_gid")
        if task_gid not in seen_task_gids:
            seen_task_gids.add(task_gid)
            tickets.append(match.group(0))
    return tickets


def _get_asana_task_gid(ticket_url: str) -> str:
    match = _ASANA_TASK_URL_PATTERN.fullmatch(ticket_url)
    if not match:
        raise ValueError("Invalid Asana task URL")
    return match.group("legacy_task_gid") or match.group("current_task_gid")


def _get_asana_request_timeout() -> float:
    timeout = get_settings().get("asana.request_timeout", DEFAULT_ASANA_REQUEST_TIMEOUT)
    try:
        timeout = float(timeout)
    except (OverflowError, TypeError, ValueError):
        return DEFAULT_ASANA_REQUEST_TIMEOUT
    if not math.isfinite(timeout) or timeout <= 0:
        return DEFAULT_ASANA_REQUEST_TIMEOUT
    return min(timeout, MAX_ASANA_REQUEST_TIMEOUT)


async def _fetch_asana_ticket_content(session, ticket_url: str, max_body_characters: int) -> dict | None:
    allowed_projects = _asana_project_gids()
    if allowed_projects == set():
        return None
    task_gid = _get_asana_task_gid(ticket_url)
    request_url = ASANA_TASK_API_URL.format(task_gid=task_gid)
    async with session.get(request_url, params={"opt_fields": ASANA_TASK_OPT_FIELDS}) as response:
        if response.status != 200:
            raise RuntimeError(f"Asana API returned HTTP {response.status}")
        payload = await response.json()

    task = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(task, dict):
        raise ValueError("Asana API response did not contain task data")

    # URL project segments are not authoritative; use only the API's task memberships.
    if allowed_projects is not None:
        projects = task.get("projects")
        if not isinstance(projects, list) or not any(
            isinstance(project, dict) and isinstance(gid := project.get("gid"), str) and gid in allowed_projects
            for project in projects
        ):
            return None

    body = task.get("notes") if isinstance(task.get("notes"), str) else ""
    if len(body) > max_body_characters:
        body = body[:max_body_characters] + "..."

    labels = []
    tags = task.get("tags")
    if isinstance(tags, list):
        labels = [tag["name"] for tag in tags if isinstance(tag, dict) and isinstance(tag.get("name"), str)]

    return {
        "ticket_id": str(task.get("gid") or task_gid),
        "ticket_url": task.get("permalink_url") or ticket_url,
        "title": task.get("name") or f"Asana task {task_gid}",
        "body": body,
        "labels": ", ".join(labels),
    }


async def _fetch_asana_ticket_contents(
    ticket_urls: list,
    max_tickets: int,
    max_body_characters: int,
) -> list:
    if not ticket_urls or max_tickets <= 0 or _asana_project_gids() == set():
        return []

    api_token = get_settings().get("asana.api_token", "")
    if not isinstance(api_token, str) or not api_token.strip():
        get_logger().warning("Asana task references found, but asana.api_token is not configured")
        return []

    timeout = aiohttp.ClientTimeout(total=_get_asana_request_timeout())
    headers = {"Authorization": f"Bearer {api_token.strip()}"}
    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
        # Bound attempts as well as successful results so invalid references cannot
        # multiply request latency, rate-limit usage, or warning logs.
        selected_tickets = []
        for ticket_url in ticket_urls[:max_tickets]:
            try:
                task_gid = _get_asana_task_gid(ticket_url)
            except Exception as e:
                get_logger().warning(f"Failed to fetch Asana task invalid reference: {e}")
                continue
            selected_tickets.append((ticket_url, task_gid))

        async def fetch_ticket(ticket_url):
            try:
                return await _fetch_asana_ticket_content(session, ticket_url, max_body_characters), None
            except Exception as e:
                return None, e

        tasks = [asyncio.create_task(fetch_ticket(ticket_url)) for ticket_url, _task_gid in selected_tickets]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    tickets_content = []
    for (_ticket_url, task_gid), (ticket_content, error) in zip(selected_tickets, results, strict=True):
        if error is not None:
            get_logger().warning(f"Failed to fetch Asana task {task_gid}: {error}")
            continue
        if ticket_content is not None:
            tickets_content.append(ticket_content)
    return tickets_content


def _get_linear_issue_identity(ticket_url: str) -> tuple[str, str]:
    parsed = urlparse(ticket_url)
    match = _LINEAR_ISSUE_PATH_PATTERN.fullmatch(parsed.path)
    if parsed.scheme != "https" or parsed.netloc != "linear.app" or not match or parsed.params:
        raise ValueError("Invalid Linear issue URL")
    return match.group(1).lower(), match.group(2).upper()


def find_linear_tickets(text: str | None) -> list:
    """Extract canonical Linear issue links, preserving first-seen workspace/issue order."""
    if not isinstance(text, str):
        return []
    tickets = []
    seen = set()
    for match in _LINEAR_URL_PATTERN.finditer(text):
        ticket_url = match.group(0).rstrip(".,;:!?")
        try:
            identity = _get_linear_issue_identity(ticket_url)
        except ValueError:
            continue
        if identity not in seen:
            seen.add(identity)
            tickets.append(ticket_url)
    return tickets


def _get_linear_request_timeout() -> float:
    timeout = get_settings().get("linear.request_timeout", DEFAULT_LINEAR_REQUEST_TIMEOUT)
    try:
        timeout = float(timeout)
    except (OverflowError, TypeError, ValueError):
        return DEFAULT_LINEAR_REQUEST_TIMEOUT
    if not math.isfinite(timeout) or timeout <= 0:
        return DEFAULT_LINEAR_REQUEST_TIMEOUT
    return min(timeout, MAX_LINEAR_REQUEST_TIMEOUT)


async def _fetch_linear_ticket_content(session, ticket_url: str, max_body_characters: int) -> dict:
    identity = _get_linear_issue_identity(ticket_url)
    async with session.post(
        LINEAR_API_URL,
        json={"query": LINEAR_ISSUE_QUERY, "variables": {"id": identity[1]}},
        allow_redirects=False,
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"Linear API returned HTTP {response.status}")
        payload = await response.json()
    if not isinstance(payload, dict) or payload.get("errors"):
        raise ValueError("Linear API returned an invalid or failed GraphQL response")
    data = payload.get("data")
    issue = data.get("issue") if isinstance(data, dict) else None
    if not isinstance(issue, dict) or not isinstance(issue.get("id"), str) or not issue["id"]:
        raise ValueError("Linear API response did not contain issue data")
    canonical_url = issue.get("url")
    if (not isinstance(canonical_url, str) or not isinstance(issue.get("identifier"), str)
            or issue["identifier"].upper() != identity[1]
            or _get_linear_issue_identity(canonical_url) != identity):
        raise ValueError("Linear API returned a different issue identity")
    body = issue.get("description") if isinstance(issue.get("description"), str) else ""
    if len(body) > max_body_characters:
        body = body[:max_body_characters] + "..."
    labels = issue.get("labels")
    nodes = labels.get("nodes") if isinstance(labels, dict) else None
    names = [node["name"] for node in nodes[:20]
             if isinstance(node, dict) and isinstance(node.get("name"), str)] if isinstance(nodes, list) else []
    title = issue.get("title")
    return {
        "ticket_id": identity[1],
        "ticket_url": canonical_url,
        "title": title if isinstance(title, str) and title else f"Linear issue {identity[1]}",
        "body": body,
        "labels": ", ".join(names),
    }


async def _fetch_linear_ticket_contents(ticket_urls: list, max_tickets: int, max_body_characters: int) -> list:
    if not ticket_urls or max_tickets <= 0:
        return []
    allowed_teams = _external_ticket_scope("linear.team_keys", _LINEAR_TEAM_KEY_PATTERN)
    if allowed_teams is not None:
        scoped_urls = []
        for url in ticket_urls:
            try:
                _, identifier = _get_linear_issue_identity(url)
            except ValueError:
                continue
            if identifier.split("-", 1)[0] in allowed_teams:
                scoped_urls.append(url)
        ticket_urls = scoped_urls
        if not ticket_urls:
            return []
    api_token = get_settings().get("linear.api_token", "")
    if not isinstance(api_token, str) or not api_token.strip():
        get_logger().warning("Linear issue references found, but linear.api_token is not configured")
        return []
    timeout = aiohttp.ClientTimeout(total=_get_linear_request_timeout())
    async with aiohttp.ClientSession(headers={"Authorization": api_token.strip()}, timeout=timeout) as session:
        async def fetch_ticket(ticket_url):
            try:
                return await _fetch_linear_ticket_content(session, ticket_url, max_body_characters)
            except Exception:
                # HTTP exceptions can contain credentials or response bodies; keep warnings payload-free.
                get_logger().warning("Failed to fetch Linear issue; skipping ticket context")
                return None

        tasks = [asyncio.create_task(fetch_ticket(url)) for url in ticket_urls[:min(max_tickets, MAX_LINEAR_TICKETS)]]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    return [ticket for ticket in results if ticket is not None]


def _get_user_description_for_asana(git_provider) -> str:
    get_user_description = getattr(git_provider, "get_user_description", None)
    if not callable(get_user_description):
        return ""
    try:
        description = get_user_description()
    except Exception as e:
        get_logger().warning(f"Failed to read PR description for Asana references: {e}")
        return ""
    return description if isinstance(description, str) else ""


def _gitlab_web_origin(parsed_url):
    """Return the HTTP(S) origin, or None for an unusable authority."""
    try:
        scheme = parsed_url.scheme.lower()
        hostname = parsed_url.hostname
        port = parsed_url.port
        if scheme not in ("http", "https") or not hostname:
            return None
        return scheme, hostname.lower(), port if port is not None else (443 if scheme == "https" else 80)
    except (AttributeError, TypeError, ValueError):
        return None


def extract_gitlab_ticket_references(pr_description, repo_path, gitlab_url, max_tickets=MAX_GITLAB_TICKETS,
                                     *, source="description"):
    """Extract ``(project_path, issue_iid)`` references from GitLab MR metadata."""
    if not isinstance(pr_description, str) or not pr_description:
        return []

    try:
        provider_url = urlparse(gitlab_url or "")
        provider_origin = _gitlab_web_origin(provider_url)
        provider_base_path = provider_url.path.rstrip("/")
    except (AttributeError, TypeError, ValueError):
        provider_origin = None
        provider_base_path = ""

    # Link labels can contain issue-shaped text; their destinations determine the references.
    link_starts = []
    link_labels = []
    for token in re.finditer(r"\\[\\\[\]]|(?P<bracket>[\[\]])(?P<destination>\(\s*<?https?://)?", pr_description):
        if token.group("bracket") == "[":
            link_starts.append(token.start())
        elif token.group("bracket") == "]" and link_starts:
            start = link_starts.pop()
            if token.group("destination"):
                while link_labels and link_labels[-1][0] >= start:
                    link_labels.pop()
                link_labels.append((start, token.start()))

    comment_spans = _html_comment_spans(pr_description)
    non_reference_starts = None
    comment_index = 0
    references = []
    seen = set()
    label_index = 0
    for match in GITLAB_TICKET_PATTERN.finditer(pr_description):
        start, end = match.span()
        while comment_index < len(comment_spans) and comment_spans[comment_index][1] <= start:
            comment_index += 1
        if comment_index < len(comment_spans) and comment_spans[comment_index][0] < end:
            continue
        while label_index < len(link_labels) and link_labels[label_index][1] <= start:
            label_index += 1
        if label_index < len(link_labels) and link_labels[label_index][0] <= start:
            continue
        if match.group("url"):
            try:
                parsed_ticket_url = urlparse(match.group("url").rstrip(".:!?'\\\"]}`*"))
            except ValueError:
                continue
            if provider_origin is None or _gitlab_web_origin(parsed_ticket_url) != provider_origin:
                continue

            ticket_path = parsed_ticket_url.path
            if provider_base_path:
                if not ticket_path.startswith(f"{provider_base_path}/"):
                    continue
                ticket_path = ticket_path[len(provider_base_path):]

            path_match = GITLAB_ISSUE_PATH_PATTERN.search(ticket_path)
            if not path_match:
                continue
            iid_text = path_match.group("iid")
            issue_project = ticket_path[:path_match.start()].strip("/")
        elif match.group("project"):
            issue_project = match.group("project")
            iid_text = match.group("project_issue")
        else:
            if non_reference_starts is None:
                non_reference_starts = _non_reference_hash_starts(pr_description, ())
            if _is_non_reference_hash(pr_description, start, end, non_reference_starts):
                continue
            iid_text = match.group("local_issue")
            if len(iid_text) > MAX_SHORTHAND_ISSUE_DIGITS:
                continue
            issue_project = repo_path

        iid_text = iid_text.lstrip("0")
        if not issue_project or not iid_text or not (iid_text.isascii() and iid_text.isdigit()):
            continue
        try:
            issue_iid = int(iid_text)
        except ValueError:
            continue
        reference = (issue_project, issue_iid)
        dedupe_key = (issue_project.casefold(), issue_iid)
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            references.append(reference)

    if len(references) > max_tickets:
        get_logger().info(f"Too many GitLab tickets found in MR {source}: {len(references)}")
    return references[:max_tickets]


def _github_issue_lookup_url(url):
    """Avoid passing oversized zero-padded numbers to the provider's int() parser."""
    parts = url.rsplit("/issues/", 1)
    if len(parts) != 2:
        return url
    number = parts[1]
    max_digits = sys.get_int_max_str_digits()
    if max_digits and len(number) > max_digits:
        normalized = number.lstrip("0") or "0"
        if len(normalized) <= max_digits:
            return f"{parts[0]}/issues/{normalized}"
    return url


def _github_issue_identity(url):
    """Identify an issue across equivalent URL spellings without changing its original URL."""
    try:
        parsed = urlparse(url)
        repo_path, number = parsed.path.rsplit("/issues/", 1)
        port = parsed.port
        if parsed.scheme == "https" and port in (None, 443):
            port = 443
        return parsed.scheme, parsed.hostname, port, repo_path.lower(), number.lstrip("0") or "0"
    except (AttributeError, TypeError, ValueError):
        return url


def extract_ticket_links_from_pr_description(pr_description, repo_path, base_url_html='https://github.com',
                                             max_tickets=MAX_GITHUB_TICKETS, *, use_description_regex=True,
                                             source="description"):
    """
    Extract ticket links, optionally using the description-only custom regex.
    """
    # Preserve first-seen order while de-duplicating, so the cap below selects a
    # deterministic subset (a plain set would slice an arbitrary, run-varying one).
    seen = set()
    github_tickets = []

    def _add(url):
        url = _github_issue_lookup_url(url)
        identity = _github_issue_identity(url)
        if identity not in seen:
            seen.add(identity)
            github_tickets.append(url)

    try:
        custom_pattern = None
        custom_matches = []
        custom_regex = get_settings().get("config.description_issue_regex", "") if use_description_regex else ""
        if custom_regex:
            try:
                custom_pattern = re.compile(custom_regex)
                if custom_pattern.groups != 1:
                    raise ValueError("expected exactly one capturing group for the issue number")
                custom_matches = list(custom_pattern.finditer(pr_description))
            except (re.error, TypeError, ValueError, OverflowError, RecursionError) as e:
                get_logger().warning(f"Invalid description_issue_regex: {e}; using default pattern.")
                custom_pattern = None

        candidates = []
        comment_spans = _html_comment_spans(pr_description)
        explicit_spans = list(comment_spans)
        non_reference_starts = _non_reference_hash_starts(pr_description, comment_spans)
        for match in _github_ticket_pattern(base_url_html).finditer(pr_description):
            if match[1]:  # Full URL match
                candidates.append((match.start(), match[1]))
                explicit_spans.append(match.span())
            elif match[2]:  # Shorthand notation match: owner/repo#issue_number
                owner, repo, issue_number = match[3], match[4], match[5]
                candidates.append((match.start(),
                                   f"{base_url_html.strip('/')}/{owner}/{repo}/issues/{issue_number}"))
                explicit_spans.append(match.span())
            elif custom_pattern is None:  # Default #123 format
                issue_number = match[6][1:]
                if _is_non_reference_hash(pr_description, match.start(), match.end(), non_reference_starts):
                    continue
                if (issue_number.isdigit() and repo_path
                        and len(issue_number) <= MAX_SHORTHAND_ISSUE_DIGITS):
                    candidates.append((match.start(),
                                       f"{base_url_html.strip('/')}/{repo_path}/issues/{issue_number}"))

        if custom_pattern is not None and repo_path:
            # Reserve issue-shaped URL tokens on any host, including their suffixes,
            # so custom captures cannot turn their numbers into local tickets.
            # Suppress captures in these spans; admit URLs only on the configured origin.
            issue_url_pattern = (
                r'''(?ai:https?://)[^/\s?#<>"'`(){}]+/'''
                r'''[^/\s?#<>"'`()\[\]{}]+/'''
                r'''[^/\s?#<>"'`()\[\]{}]+/issues/'''
                r'''[^/\s?#.,;:!<>"'`()\[\]{}]+'''
                r'''(?:[/?#][^\s<>"'`()\[\]{}]*)?'''
            )
            explicit_spans.extend(match.span() for match in re.finditer(issue_url_pattern, pr_description))
            explicit_spans.sort()
            explicit_index = 0
            for match in custom_matches:
                issue_number = match[1]
                # Keep explicit references from also becoming tickets in the current repository.
                # Use one forward pointer because both match sequences are ordered.
                start, end = match.span(1)
                while explicit_index < len(explicit_spans) and explicit_spans[explicit_index][1] <= start:
                    explicit_index += 1
                if explicit_index < len(explicit_spans) and explicit_spans[explicit_index][0] < end:
                    continue
                if issue_number and issue_number.isascii() and issue_number.isdigit():
                    try:
                        int(issue_number)
                    except ValueError:
                        continue
                    candidates.append((match.start(),
                                       f"{base_url_html.strip('/')}/{repo_path}/issues/{issue_number}"))

        for _, url in sorted(candidates, key=lambda candidate: candidate[0]):
            _add(url)

        if len(github_tickets) > max_tickets:
            get_logger().info(f"Too many tickets found in PR {source}: {len(github_tickets)}")
            github_tickets = github_tickets[:max_tickets]
    except Exception as e:
        get_logger().error(f"Error extracting tickets from PR {source}: {e}",
                           artifact={"traceback": traceback.format_exc()})

    return github_tickets


def _branch_issue_extraction_enabled(settings):
    enabled = settings.get("extract_issue_from_branch", settings.get("config.extract_issue_from_branch", True))
    if isinstance(enabled, str):
        return enabled.strip().casefold() in ("true", "1", "yes", "on")
    return bool(enabled)


def extract_ticket_links_from_branch_name(branch_name, repo_path, base_url_html="https://github.com"):
    """
    Extract GitHub issue URLs from branch name. Numbers are matched at start of branch or after /,
    followed by - or end (e.g. feature/1-test-issue -> #1); a date prefix such as release/2026-11-15
    is skipped. Respects extract_issue_from_branch
    and optional branch_issue_regex (may be under [config] in TOML).
    """
    if not branch_name or not repo_path:
        return []
    if not isinstance(branch_name, str):
        return []
    settings = get_settings()
    if not _branch_issue_extraction_enabled(settings):
        return []
    seen = set()
    github_tickets = []
    custom_regex_str = settings.get("branch_issue_regex") or settings.get("config.branch_issue_regex", "") or ""
    if custom_regex_str:
        try:
            pattern = compile_user_regex(custom_regex_str)
            if pattern.groups < 1:
                get_logger().error(
                    "branch_issue_regex must contain at least one capturing group for the issue number; "
                    "using default pattern."
                )
                pattern = BRANCH_ISSUE_PATTERN
        except re.error as e:
            get_logger().error(f"Invalid custom regex for branch issue extraction: {e}")
            return []
    else:
        pattern = BRANCH_ISSUE_PATTERN
    if pattern is BRANCH_ISSUE_PATTERN:
        matches = pattern.finditer(branch_name)
    else:
        matches = UserRegexBudget().run(pattern, "finditer", branch_name, "config.branch_issue_regex") or []
    for match in matches:
        try:
            issue_number = match.group(1)
        except IndexError:
            continue
        if issue_number and issue_number.isdigit():
            ticket_url = f"{base_url_html.strip('/')}/{repo_path}/issues/{issue_number}"
            if ticket_url not in seen:
                seen.add(ticket_url)
                github_tickets.append(ticket_url)
    return github_tickets


def _normalize_github_host(url):
    """
    Host of a GitHub URL, normalized so that forms addressing the same instance compare equal:
    `urlparse().hostname` drops the port and any userinfo and lowercases the result, so
    `github.com:443` and `github.com` are one host, and `api.github.com` is folded onto
    `github.com` (on GitHub Enterprise both forms already share a host and differ only by the
    `/api/v3` path prefix). Returns "" when no host can be determined.
    """
    try:
        host = urlparse(url or "").hostname or ""
    except (AttributeError, TypeError, ValueError):
        return ""
    return host.removeprefix("api.")


async def _get_repo_obj_for_ticket(git_provider, ticket_url, repo_name, repo_obj_cache):
    """
    Resolve the repository handle that owns the ticket at `ticket_url`.

    The PR's `repo_obj` is reused for its own tickets. Other repositories must pass the
    provider's host-approved sibling and requester checks before any issue is fetched.

    `_parse_issue_url` drops the host, so `owner/repo` alone does not identify a repository
    when a description links across GitHub instances (e.g. GitHub Enterprise and github.com).
    A ticket hosted elsewhere is rejected rather than served from the PR's instance, since
    `github_client` is authenticated against a single host. Hosts that cannot be determined
    are treated as local, keeping the previous behaviour.
    """
    ticket_host = _normalize_github_host(ticket_url)
    provider_host = _normalize_github_host(getattr(git_provider, "base_url_html", ""))
    if ticket_host and provider_host and ticket_host != provider_host:
        # The URL itself is left out of the message: it comes from PR description content and
        # is logged by the caller, so only the parsed host and repo are reported.
        raise ValueError(f"Ticket {repo_name} is hosted on {ticket_host}, "
                         f"which is not the PR's GitHub instance ({provider_host})")

    # GitHub owner/repo names are case-insensitive, so a link spelled `Org/Repo` addresses the
    # same repository as `org/repo` and must hit the same fast path and cache entry.
    cache_key = (ticket_host, repo_name.lower())
    if cache_key in repo_obj_cache:
        cached = repo_obj_cache[cache_key]
        # Failures are cached too: several tickets or sub-issues of one run may point at the
        # same unreachable repository, and retrying the lookup each time only repeats the
        # failing API call and its log line.
        if isinstance(cached, Exception):
            raise cached
        return cached

    pr_repo_name = getattr(git_provider, "repo", None) or ""
    pr_repo_obj = getattr(git_provider, "repo_obj", None)
    try:
        if repo_name.lower() == pr_repo_name.lower():
            repo_obj = pr_repo_obj
            if repo_obj is None:
                repo_obj = await _run_ticket_io(git_provider.github_client.get_repo, repo_name)
        else:
            repo_obj = await _run_ticket_io(git_provider.get_sibling_repo, repo_name)
    except Exception as e:
        repo_obj_cache[cache_key] = e
        raise

    repo_obj_cache[cache_key] = repo_obj
    return repo_obj


def _provider_supports(git_provider, capability: str) -> bool:
    """Read an opt-in ticket capability from a provider.

    Objects outside the GitProvider hierarchy (test doubles, minimal adapters) may not
    define the method at all; absence means the capability is not supported, which keeps
    the previous behaviour for providers that matched none of the concrete classes.

    A permissive double such as a bare MagicMock answers every valid capability truthily and
    so takes the first branch. Unknown capabilities raise to expose misspelled names.
    """
    if not hasattr(GitProvider, capability):
        raise AttributeError(f"unknown provider capability: {capability!r}")
    check = getattr(git_provider, capability, None)
    return bool(check()) if callable(check) else False


def _issue_url_sort_key(url):
    """Order issue URLs by repository, then by issue number, so #9 comes before #10."""
    prefix, _, number = url.rstrip("/").rpartition("/")
    return prefix, int(number) if number.isascii() and number.isdigit() else float("inf"), url


async def _run_ticket_io(function, *args):
    """Offload ticket reads only when settings are isolated from shared state."""
    if get_settings() is get_settings(use_context=False):
        return function(*args)
    return await asyncio.to_thread(function, *args)


def _gitlab_issue_covers_mr_audience(project, mr_project, is_own_project):
    """Require known issue access that covers everyone who can read the MR."""
    visibility = getattr(project, "visibility", None)
    mr_visibility = getattr(mr_project, "visibility", None)
    access = getattr(project, "issues_access_level", None)
    if visibility not in ("public", "internal", "private") or mr_visibility not in ("public", "internal", "private"):
        return False
    if is_own_project:
        members_only = visibility == "private" or getattr(project, "merge_requests_access_level", None) == "private"
        return access == "enabled" or (access == "private" and members_only)
    # Membership in separate projects is not an audience guarantee, and internal projects
    # exclude external users who may be members of the MR project.
    return access == "enabled" and visibility == "public"


async def extract_tickets(git_provider):
    try:
        user_description = _get_user_description_for_asana(git_provider)
        linear_ticket_urls = find_linear_tickets(user_description)
        try:
            linear_tickets_content = await _fetch_linear_ticket_contents(
                linear_ticket_urls, MAX_LINEAR_TICKETS, MAX_TICKET_CHARACTERS,
            )
        except Exception:
            get_logger().warning("Failed to initialize Linear issue fetching; skipping ticket context")
            linear_tickets_content = []
        asana_ticket_urls = find_asana_tickets(user_description)
        try:
            asana_tickets_content = await _fetch_asana_ticket_contents(
                asana_ticket_urls,
                MAX_ASANA_TICKETS,
                MAX_TICKET_CHARACTERS,
            )
        except Exception as e:
            get_logger().warning(f"Failed to initialize Asana task fetching: {e}")
            asana_tickets_content = []

        if _provider_supports(git_provider, "supports_issue_url_tickets"):
            description_tickets = extract_ticket_links_from_pr_description(
                user_description, git_provider.repo, git_provider.base_url_html,
                max_tickets=MAX_GITHUB_TICKET_LOOKUPS,
            )
            branch_name = git_provider.get_pr_branch()
            branch_tickets = extract_ticket_links_from_branch_name(
                branch_name, git_provider.repo, git_provider.base_url_html
            )
            title = _get_pr_title(git_provider)
            title_tickets = extract_ticket_links_from_pr_description(
                title if isinstance(title, str) else "", git_provider.repo, git_provider.base_url_html,
                max_tickets=MAX_GITHUB_TICKET_LOOKUPS, use_description_regex=False, source="title",
            )
            seen = set()
            merged = []
            for link in description_tickets + branch_tickets + title_tickets:
                link = _github_issue_lookup_url(link)
                identity = _github_issue_identity(link)
                if identity not in seen:
                    seen.add(identity)
                    merged.append(link)

            if len(merged) > MAX_GITHUB_TICKETS:
                get_logger().info(f"Too many GitHub tickets (description + branch + title): {len(merged)}")
            # Bound lookups separately so skipped PRs do not consume the issue budget.
            tickets = merged[:MAX_GITHUB_TICKET_LOOKUPS]
            tickets_content = []
            repo_obj_cache = {}

            if tickets:
                issue_cache = {}

                async def get_issue_once(ticket_url, repo_name, repo_obj, issue_number):
                    # Reuse successful reads shared by direct references and sub-issues.
                    key = (_normalize_github_host(ticket_url), repo_name.lower(), issue_number)
                    if key not in issue_cache:
                        issue_cache[key] = await _run_ticket_io(
                            git_provider.get_issue_content, repo_obj, issue_number)
                    return issue_cache[key]

                for ticket in tickets:
                    if len(tickets_content) >= MAX_GITHUB_TICKETS:
                        break

                    try:
                        repo_name, original_issue_number = git_provider._parse_issue_url(ticket)
                        repo_obj = await _get_repo_obj_for_ticket(git_provider, ticket, repo_name, repo_obj_cache)
                        if repo_obj is None:
                            continue
                        issue_main = await get_issue_once(ticket, repo_name, repo_obj, original_issue_number)
                    except Exception as e:
                        get_logger().error(f"Error getting main issue {ticket!r}: {e}",
                                           artifact={"traceback": traceback.format_exc()})
                        continue

                    if getattr(issue_main, "pull_request", None) is not None:
                        continue

                    issue_body_str = issue_main.body or ""
                    if len(issue_body_str) > MAX_TICKET_CHARACTERS:
                        issue_body_str = issue_body_str[:MAX_TICKET_CHARACTERS] + "..."

                    # Extract sub-issues
                    sub_issues_content = []
                    try:
                        # Reuse the completed parent response when it explicitly reports no children.
                        issue_data = getattr(issue_main, "raw_data", {})
                        summary = issue_data.get("sub_issues_summary") if isinstance(issue_data, dict) else None
                        total = summary.get("total") if isinstance(summary, dict) else None
                        known_empty = isinstance(total, int) and not isinstance(total, bool) and total == 0
                        raw_sub_issues = (
                            [] if known_empty else await _run_ticket_io(git_provider.fetch_sub_issues, ticket) or []
                        )
                        valid_sub_issues = [
                            url for url in raw_sub_issues
                            if isinstance(url, str) and url.strip()
                        ]
                        sub_issue_urls = sorted(valid_sub_issues, key=_issue_url_sort_key)
                        if len(sub_issue_urls) > MAX_SUB_ISSUES_PER_TICKET:
                            get_logger().info(
                                f"Using the first {MAX_SUB_ISSUES_PER_TICKET} of {len(sub_issue_urls)} "
                                f"sub-issues of {ticket}")
                        for sub_issue_url in sub_issue_urls[:MAX_SUB_ISSUES_PER_TICKET]:
                            try:
                                sub_repo, sub_issue_number = git_provider._parse_issue_url(sub_issue_url)
                                sub_repo_obj = await _get_repo_obj_for_ticket(
                                    git_provider, sub_issue_url, sub_repo, repo_obj_cache)
                                if sub_repo_obj is None:
                                    continue
                                sub_issue = await get_issue_once(
                                    sub_issue_url, sub_repo, sub_repo_obj, sub_issue_number)

                                sub_body = sub_issue.body or ""
                                if len(sub_body) > MAX_TICKET_CHARACTERS:
                                    sub_body = sub_body[:MAX_TICKET_CHARACTERS] + "..."

                                # Extract sub-issue labels
                                sub_labels = []
                                try:
                                    sub_labels.extend(
                                        label.name if hasattr(label, "name") else label for label in sub_issue.labels
                                    )
                                except Exception as e:
                                    get_logger().error(f"Error extracting labels error= {e}",
                                                       artifact={"traceback": traceback.format_exc()})

                                sub_issues_content.append({
                                    'ticket_url': sub_issue_url,
                                    'title': sub_issue.title,
                                    'body': sub_body,
                                    'labels': ", ".join(sub_labels)
                                })
                            except Exception as e:
                                get_logger().warning(f"Failed to fetch sub-issue content for {sub_issue_url}: {e}")

                    except Exception as e:
                        get_logger().warning(f"Failed to fetch sub-issues for {ticket!r}: {e}")

                    # Extract labels
                    labels = []
                    try:
                        labels.extend(label.name if hasattr(label, "name") else label for label in issue_main.labels)
                    except Exception as e:
                        get_logger().error(f"Error extracting labels error= {e}",
                                           artifact={"traceback": traceback.format_exc()})

                    tickets_content.append({
                        'ticket_id': issue_main.number,
                        'ticket_url': ticket,
                        'title': issue_main.title,
                        'body': issue_body_str,
                        'labels': ", ".join(labels),
                        'sub_issues': sub_issues_content  # Store sub-issues content
                    })

        elif _provider_supports(git_provider, "supports_issue_reference_tickets"):
            own_project = str(getattr(git_provider, "id_project", "") or "")
            description_references = extract_gitlab_ticket_references(
                user_description,
                own_project,
                git_provider.gitlab_url,
                max_tickets=MAX_GITLAB_TICKET_LOOKUPS,
            )
            title = _get_pr_title(git_provider)
            title_references = extract_gitlab_ticket_references(
                title if isinstance(title, str) else "", own_project, git_provider.gitlab_url,
                max_tickets=MAX_GITLAB_TICKET_LOOKUPS, source="title",
            )
            branch_references = []
            settings = get_settings()
            if _branch_issue_extraction_enabled(settings):
                mr = getattr(git_provider, "mr", None)
                source_project_id = getattr(mr, "source_project_id", None)
                target_project_id = getattr(mr, "target_project_id", None)
                if source_project_id is not None and target_project_id is not None \
                        and str(source_project_id) == str(target_project_id):
                    try:
                        branch_name = git_provider.get_pr_branch()
                    except Exception as e:
                        get_logger().warning(f"Skipping GitLab branch issue inference: {e}")
                        branch_name = None
                    # Reuse the GitHub date-prefix guard while keeping GitLab's start-only <IID>- rule.
                    match = BRANCH_ISSUE_PATTERN.match(branch_name) if isinstance(branch_name, str) else None
                    if match and match.group(1).isascii() and match.group(1)[0] != "0" \
                            and branch_name[match.end():].startswith("-") and own_project:
                        branch_references.append((own_project, int(match.group(1))))
            own_aliases = {own_project.casefold()}
            if own_project.isascii() and own_project.isdigit():
                try:
                    gitlab_base = urlparse(git_provider.gitlab_url)
                    gitlab_origin = _gitlab_web_origin(gitlab_base)
                    mr_url = urlparse(getattr(getattr(git_provider, "mr", None), "web_url", ""))
                    if gitlab_origin and _gitlab_web_origin(mr_url) == gitlab_origin:
                        normalized_mr_url = mr_url._replace(netloc=gitlab_base.netloc).geturl()
                        canonical_project, _ = git_provider._parse_merge_request_url(normalized_mr_url)
                        if "/" in canonical_project:
                            own_aliases.add(canonical_project.casefold())
                except (AttributeError, TypeError, ValueError):
                    # Keep the numeric project ID when the MR URL cannot provide a canonical path.
                    pass

            def reference_key(project_path, issue_iid):
                path = project_path.casefold()
                return (own_project.casefold() if path in own_aliases else path, issue_iid)

            explicit_references = description_references + title_references
            explicit_keys = {
                reference_key(project_path, issue_iid)
                for project_path, issue_iid in explicit_references
            }
            explicit_local_iids = {
                issue_iid for project_path, issue_iid in explicit_references
                if project_path.casefold() == own_project.casefold()
            }
            references = []
            seen = set()
            branch_only_keys = set()
            for project_path, issue_iid in explicit_references + branch_references:
                key = reference_key(project_path, issue_iid)
                if key not in seen:
                    seen.add(key)
                    # Prefer an explicitly referenced local issue over its project-path alias when deduplicating.
                    if issue_iid in explicit_local_iids and project_path.casefold() in own_aliases:
                        project_path = own_project
                    references.append((project_path, issue_iid))
                    if key not in explicit_keys:
                        branch_only_keys.add(key)
            tickets_content = []
            project_cache = {}

            async def get_ticket_project(project_path):
                key = own_project.casefold() if project_path.casefold() in own_aliases else project_path.casefold()
                if key not in project_cache:
                    # Cache failures too, but only for this extraction.
                    project_cache[key] = None
                    if key == own_project.casefold():
                        project_cache[key] = await _run_ticket_io(git_provider.gl.projects.get, own_project)
                    else:
                        project_cache[key] = await _run_ticket_io(git_provider.get_sibling_repo, project_path)
                return project_cache[key]

            for project_path, issue_iid in references[:MAX_GITLAB_TICKET_LOOKUPS]:
                try:
                    is_own_project = project_path.casefold() in own_aliases
                    project = await get_ticket_project(project_path)
                    if project is None:
                        continue
                    mr_project = project if is_own_project else await get_ticket_project(own_project)
                    if not _gitlab_issue_covers_mr_audience(project, mr_project, is_own_project):
                        get_logger().warning(
                            f"Ignoring GitLab issues with insufficient or unknown visibility: {project_path}"
                        )
                        continue
                    if reference_key(project_path, issue_iid) in branch_only_keys:
                        # Require known MR feature visibility for branch-only references as well.
                        mr_access = getattr(project, "merge_requests_access_level", None)
                        if mr_access not in ("enabled", "private"):
                            get_logger().info(
                                "Skipping branch-only GitLab issue with restricted or unknown visibility"
                            )
                            continue
                    issue = await _run_ticket_io(project.issues.get, issue_iid)
                    if getattr(issue, "confidential", False):
                        get_logger().warning(f"Ignoring confidential GitLab issue: {project_path}#{issue_iid}")
                        continue

                    issue_body = issue.description or ""
                    if len(issue_body) > MAX_TICKET_CHARACTERS:
                        issue_body = issue_body[:MAX_TICKET_CHARACTERS] + "..."

                    tickets_content.append(
                        {
                            "ticket_id": issue.iid,
                            "ticket_url": issue.web_url,
                            "title": issue.title,
                            "body": issue_body,
                            "labels": ", ".join(issue.labels or []),
                        }
                    )
                except Exception as e:
                    get_logger().error(
                        f"Error getting GitLab issue {project_path}#{issue_iid}: {e}",
                        artifact={"traceback": traceback.format_exc()},
                    )
                    continue

                if len(tickets_content) >= MAX_GITLAB_TICKETS:
                    break

        elif _provider_supports(git_provider, "supports_linked_work_item_tickets"):
            try:
                tickets_info = await _run_ticket_io(git_provider.get_linked_work_items)
            except Exception:
                get_logger().warning("Failed to get linked work items; continuing without them")
                tickets_info = []
            tickets_content = []
            for ticket in tickets_info:
                try:
                    ticket_body_str = ticket.get("body", "")
                    if len(ticket_body_str) > MAX_TICKET_CHARACTERS:
                        ticket_body_str = ticket_body_str[:MAX_TICKET_CHARACTERS] + "..."

                    # Cap acceptance criteria like the body, so a large work-item field
                    # can't push an unbounded blob into the review prompt.
                    requirements_str = ticket.get("acceptance_criteria", "") or ""
                    if not isinstance(requirements_str, str):
                        requirements_str = ""
                    if len(requirements_str) > MAX_TICKET_CHARACTERS:
                        requirements_str = requirements_str[:MAX_TICKET_CHARACTERS] + "..."

                    labels_str = ", ".join(ticket.get("tags", []))

                    tickets_content.append(
                        {
                            "ticket_id": ticket.get("id"),
                            "ticket_url": ticket.get("url"),
                            "title": ticket.get("title"),
                            "body": ticket_body_str,
                            "requirements": requirements_str,
                            "labels": labels_str,
                        }
                    )
                except Exception as e:
                    get_logger().error(
                        f"Error processing Azure DevOps ticket: {e}",
                        artifact={"traceback": traceback.format_exc()},
                    )
        else:
            # Providers with no ticket integration of their own still reach Jira: keys are
            # usually referenced in the PR title, description or branch name rather than by a
            # provider-native link. The Asana results seed the list so they count against
            # MAX_TICKETS, as on the provider-specific paths. Returning None when nothing at
            # all was found keeps the "provider unsupported" contract intact.
            tickets_content = await _run_ticket_io(add_jira_tickets, git_provider, list(asana_tickets_content))
            tickets_content.extend(linear_tickets_content)
            if asana_ticket_urls or linear_ticket_urls or tickets_content:
                return tickets_content
            return None

        # Preserve each provider's native tickets, then add the independently bounded Asana results
        # before Jira calculates its remaining budget. Linear remains last.
        tickets_content.extend(asana_tickets_content)
        await _run_ticket_io(add_jira_tickets, git_provider, tickets_content)
        tickets_content.extend(linear_tickets_content)
        return tickets_content

    except Exception as e:
        get_logger().error(f"Error extracting tickets error= {e}",
                           artifact={"traceback": traceback.format_exc()})
        return []


async def extract_and_cache_pr_tickets(git_provider, vars, *, enabled: bool | None = None, use_cache: bool = True):
    if enabled is None:
        enabled = get_settings().get('pr_reviewer.require_ticket_analysis_review', False)
    if not enabled:
        return

    related_tickets = get_settings().get('related_tickets', []) if use_cache else []

    if not related_tickets:
        tickets_content = await extract_tickets(git_provider)

        if tickets_content:
            # Preserve directly linked tickets before expanded sub-issues when prompt clipping keeps a prefix.
            related_tickets.extend(tickets_content)
            for ticket in tickets_content:
                if "sub_issues" in ticket and ticket["sub_issues"]:
                    parent_url = ticket.get("ticket_url")
                    for sub_issue in ticket["sub_issues"]:
                        child = sub_issue.copy()
                        if isinstance(parent_url, str) and parent_url.strip():
                            child["parent_ticket_url"] = parent_url
                            if ticket.get("title"):
                                child["parent_ticket_title"] = ticket["title"]
                        related_tickets.append(child)

            get_logger().info("Extracted tickets and sub-issues from PR description",
                              artifact={"tickets": related_tickets})

            vars['related_tickets'] = related_tickets
            if use_cache:
                get_settings().set('related_tickets', related_tickets)
    else:
        get_logger().info("Using cached tickets", artifact={"tickets": related_tickets})
        vars['related_tickets'] = related_tickets
