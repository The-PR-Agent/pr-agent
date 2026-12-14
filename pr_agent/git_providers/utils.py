import copy
import itertools
import math
import os
import posixpath
import re
import tempfile
import tomllib
import traceback
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, url2pathname, urlopen

from dynaconf import Dynaconf
from dynaconf.loaders import env_loader
from starlette_context import context

from pr_agent.algo.review_json_output import hosted_markdown_config_error, hosted_markdown_export
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.config_loader import DEFAULT_BOT_DISPLAY_NAME, get_bot_display_name, get_settings
from pr_agent.config_security import (
    PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION,
    REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION,
    REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS,
    canonical_setting_name,
    is_repo_host_only_key,
)
from pr_agent.custom_merge_loader import MAX_TOML_SIZE_IN_BYTES, validate_file_security
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.git_provider import get_config_branch
from pr_agent.log import get_logger
from pr_agent.telemetry.message_logging import (
    HOST_MESSAGE_LOGGING_DISABLED_CONTEXT_KEY,
    MESSAGE_LOGGING_DISABLED_SETTING,
)

_MAX_EXTRA_CONFIG_BYTES = 1 * 1024 * 1024  # 1 MB cap for a remote .toml
_FETCH_TIMEOUT_SECONDS = 10
# Hard ceiling on the number of per-directory `.pr_agent.toml` files applied per MR,
# so a wide, multi-service diff cannot trigger a burst of config fetches.
_DEFAULT_MAX_PER_DIRECTORY_SETTINGS = 20
# Aggregate byte budget for per-directory settings retained per MR. The per-file cap is
# MAX_TOML_SIZE_IN_BYTES (the same limit the loader applies); this trusted total keeps a
# batch of contributor-controlled files from being retained and parsed in bulk.
_PER_DIRECTORY_SETTINGS_AGGREGATE_BYTES = 5 * 1024 * 1024
# Bare Windows drive-letter paths (e.g. "C:\\shared.toml", "D:/cfg.toml").
# urlparse() would otherwise interpret the drive letter as a URL scheme.
_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _safe_url_for_log(url: str) -> str:
    """
    Render a URL safe for logging: strip userinfo (user:pass@) and the query
    string, both of which may carry credentials (e.g. ?private_token=...).
    Falls back to a redacted placeholder on any parse error.
    """
    try:
        parsed = urlparse(url)
        netloc = parsed.hostname or ''
        if parsed.port:
            netloc = f"{netloc}:{parsed.port}"
        return f"{parsed.scheme}://{netloc}{parsed.path}"
    except Exception:
        return "<extra config URL redacted>"


def _resolve_extra_config_to_file(source):
    """
    Resolve --extra_config_url to a local readable .toml file.

    Accepts:
      - http:// or https:// URL: fetched via urllib (with optional auth header
        from PR_AGENT_EXTRA_CONFIG_AUTH_HEADER, e.g. "PRIVATE-TOKEN: <token>").
      - file:// URL: treated as a local path.
      - bare local path: used directly.

    Returns (path, is_temp). Caller must remove path if is_temp is True.
    Returns (None, False) if source can't be resolved.

    Logs never include the raw URL — `_safe_url_for_log()` strips userinfo and
    query string so embedded credentials don't leak into CI logs.
    """
    # Validate / normalise the input at the boundary
    if not isinstance(source, str):
        get_logger().warning(
            f"Ignoring CONFIG.EXTRA_CONFIG_URL: expected str, got {type(source).__name__}"
        )
        return None, False
    source = source.strip()
    if not source:
        return None, False

    frozen = context.get("automatic_host_settings_source") == source if context.exists() else False
    cached = context.setdefault("extra_config_payloads", {}) if context.exists() else {}
    if frozen and source in cached:
        return None, False

    # Bare Windows drive-letter paths must be handled before urlparse() — it
    # would otherwise treat the drive letter as a URL scheme.
    if _WINDOWS_DRIVE_PATH_RE.match(source):
        local_path = source
    else:
        local_path = None

    parsed = urlparse(source) if local_path is None else None
    scheme = (parsed.scheme or "").lower() if parsed else ""

    # Local path (bare or file:// or a Windows drive path)
    if scheme in ("", "file"):
        if local_path is None:
            if scheme == "file":
                # Preserve UNC-style paths and URL-decode percent escapes.
                netloc = parsed.netloc or ""
                raw = parsed.path
                if netloc and netloc.lower() != "localhost":
                    raw = f"//{netloc}{raw}"
                local_path = url2pathname(raw)
            else:
                local_path = source
        if frozen:
            if os.path.splitext(local_path)[1].lower() != ".toml":
                get_logger().warning(f"Only .toml files are allowed. Skipping: {local_path}")
                cached[source] = None
                return None, False
            try:
                with open(local_path, "rb") as stream:
                    data = stream.read(MAX_TOML_SIZE_IN_BYTES + 1)
                if len(data) > MAX_TOML_SIZE_IN_BYTES:
                    get_logger().warning(f"Extra config exceeds {MAX_TOML_SIZE_IN_BYTES} bytes: {local_path}")
                    cached[source] = None
                    return None, False
                cached[source] = data
                return None, False
            except OSError:
                cached[source] = None
                get_logger().warning(f"Extra config not found at local path: {local_path}")
                return None, False
        if os.path.isfile(local_path):
            return local_path, False
        get_logger().warning(f"Extra config not found at local path: {local_path}")
        return None, False

    if scheme not in ("http", "https"):
        get_logger().warning(f"Unsupported scheme for extra config: {scheme}")
        if frozen:
            cached[source] = None
        return None, False

    # Fetch over HTTP(S)
    safe_url = _safe_url_for_log(source)
    headers = {"Accept": "text/plain, application/toml, */*"}
    auth_header = os.environ.get("PR_AGENT_EXTRA_CONFIG_AUTH_HEADER")
    if auth_header:
        if ":" in auth_header:
            name, value = auth_header.split(":", 1)
            headers[name.strip()] = value.strip()
        else:
            # Surface misconfiguration instead of silently dropping the header.
            get_logger().warning(
                "PR_AGENT_EXTRA_CONFIG_AUTH_HEADER is set but malformed "
                "(expected '<HeaderName>: <value>'); ignoring."
            )

    try:
        # Reuse remote payloads within a request; each replay still uses a fresh tempfile.
        # A failed frozen load stores None. Once a manual webhook command
        # unpins the source, allow the original best-effort refetch behavior.
        cache_hit = cached.get(source) is not None
        if cache_hit:
            data = cached[source]
        else:
            req = Request(source, headers=headers, method="GET")
            with urlopen(req, timeout=_FETCH_TIMEOUT_SECONDS) as resp:
                data = resp.read(_MAX_EXTRA_CONFIG_BYTES + 1)
        if len(data) > _MAX_EXTRA_CONFIG_BYTES:
            get_logger().warning(
                f"Extra config exceeds {_MAX_EXTRA_CONFIG_BYTES} bytes, skipping: {safe_url}"
            )
            if frozen:
                cached[source] = None
            return None, False
        cached[source] = data
        if not cache_hit:
            get_logger().info(f"Fetched extra config from {safe_url} ({len(data)} bytes)")
        if frozen:
            return None, False
        fd, tmp_path = tempfile.mkstemp(suffix=".toml")
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        return tmp_path, True
    except Exception as e:
        get_logger().warning(f"Failed to fetch extra config from {safe_url}: {e}")
        if frozen:
            cached[source] = None
        return None, False


def _restore_authenticated_provider_settings():
    """Keep verified request credentials authoritative over host and repository layers."""
    if context.exists():
        for key, value in context.get("authenticated_provider_settings", {}).items():
            if (key.lower() == "github.deployment_type"
                    and not _as_bool_setting(
                        get_settings().get("GITHUB_APP.OVERRIDE_DEPLOYMENT_TYPE", True), default=True,
                    )):
                # An explicit trusted Host choice can disable the default App-mode override.
                continue
            section, name = key.split(".")
            section_settings = get_settings().get(section, {})
            for shadow in [k for k in section_settings if k.lower() == name and k != name]:
                del section_settings[shadow]
            get_settings().set(key, value)


def _reapply_env_overrides(*, raise_on_error: bool = False):
    """
    Re-run dynaconf's env_loader against the global settings so env-sourced
    values win over any keys just merged from a config file.

    Why: _apply_settings_from_file() and the repo-local merge below both
    overwrite section dicts wholesale. Without this re-application, an extra
    config file or repo .pr_agent.toml can silently replace a secret supplied
    via environment variable — breaking the documented precedence (env vars
    are the highest layer; see docs/usage-guide/configuration_options.md).
    """
    try:
        env_loader.load(get_settings())
    except Exception as e:
        # Preserve best-effort repository settings, but fail closed on frozen Host settings.
        get_logger().warning(f"Failed to re-apply env-var overrides: {e}")
        if raise_on_error:
            raise
    finally:
        _restore_authenticated_provider_settings()


def _merge_section_keys(section_dict: dict, contents: dict):
    """Merge contents into section_dict, replacing keys case-insensitively.

    Dynaconf looks keys up case-insensitively, so a key that differs only in
    casing from an existing one must replace it instead of sitting beside it
    (the effective value would otherwise depend on dict ordering).
    """
    for key, value in contents.items():
        for existing_key in [k for k in section_dict if k.lower() == key.lower()]:
            del section_dict[existing_key]
        section_dict[key] = value


def _apply_settings_from_file(path: str, label: str):
    """
    Merge an external .toml settings file into the global settings, section-by-section.
    Uses the same custom_merge_loader as repo-local settings so security checks
    (forbidden includes/preloads/loaders) apply consistently.
    """
    if not path or not os.path.isfile(path):
        return
    try:
        dynconf_kwargs = {
            "core_loaders": [],
            "loaders": ["pr_agent.custom_merge_loader"],
            "merge_enabled": True,
        }
        try:
            new_settings = Dynaconf(
                settings_files=[path],
                load_dotenv=False,
                envvar_prefix=False,
                **dynconf_kwargs,
            )
        except TypeError as e:
            # Older Dynaconf versions don't accept load_dotenv / merge_enabled.
            # The fallback Dynaconf(...) call below skips our custom_merge_loader,
            # which is where validate_file_security() runs. Pre-validate the file
            # explicitly here so forbidden directives (includes, preloads, custom
            # loaders, ...) still cannot slip through on those older versions.
            try:
                with open(path, "rb") as f:
                    parsed_toml = tomllib.load(f)
                validate_file_security(parsed_toml, path)
            except Exception as sec_err:
                get_logger().warning(
                    f"Extra config failed security pre-validation; skipping: {sec_err}"
                )
                return

            get_logger().warning(
                "Your Dynaconf version does not support disabled "
                "'load_dotenv'/'merge_enabled' parameters. Loading extra config "
                "after explicit security pre-validation; some Dynaconf-level "
                "hardening flags are off. Please upgrade Dynaconf for better "
                "security.",
                artifact={"error": e, "traceback": traceback.format_exc()},
            )
            new_settings = Dynaconf(settings_files=[path])

        merged_sections = []
        for section, contents in new_settings.as_dict().items():
            if not contents:
                continue
            section_dict = copy.deepcopy(get_settings().as_dict().get(section, {}))
            _merge_section_keys(section_dict, contents)
            get_settings().unset(section)
            get_settings().set(section, section_dict, merge=False)
            merged_sections.append(section)
        # Restore env-var precedence: the section-level unset()/set() above can
        # silently overwrite values originally sourced from env vars. Replay
        # env_loader so the env layer remains the top of the precedence stack.
        _reapply_env_overrides()
        # Do NOT log the merged dict: external/repo .pr_agent.toml may contain
        # secrets (e.g. openai.key, gitlab.personal_access_token) that would
        # otherwise leak into CI logs. Section names are safe and sufficient
        # for debugging which file contributed what.
        get_logger().info(
            f"Applied {label} settings from {path} (sections merged: {sorted(merged_sections)})"
        )
        return new_settings.as_dict()
    except Exception as e:
        get_logger().warning(f"Failed to apply {label} settings from {path}: {e}")


def _apply_settings_from_bytes(data: bytes, label: str):
    """Replay a trusted, frozen host TOML snapshot without needing a writable temp directory."""
    previous_settings = None
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
        validate_file_security(parsed, "host configuration")
        for section, contents in parsed.items():
            if not isinstance(contents, dict):
                raise ValueError(f"Host settings section '{section}' must be a table")
        # Keep a request-local rollback point before merging any Host sections.
        if context.exists() and context.get("settings") is not None:
            previous_settings = copy.deepcopy(get_settings())
        merged_sections = []
        for section, contents in parsed.items():
            if not contents:
                continue
            section_name = section.upper()
            section_dict = copy.deepcopy(get_settings().as_dict().get(section_name, {}))
            _merge_section_keys(section_dict, contents)
            get_settings().unset(section_name)
            get_settings().set(section_name, section_dict, merge=False)
            merged_sections.append(section_name)
        _reapply_env_overrides(raise_on_error=True)
        get_logger().info(f"Applied {label} settings (sections merged: {sorted(merged_sections)})")
        return parsed
    except Exception as e:
        if previous_settings is not None:
            context["settings"] = previous_settings
        get_logger().warning(f"Failed to apply {label} settings from frozen host configuration: {e}")
        if context.exists():
            source = context.get("automatic_host_settings_source")
            if source:
                context.setdefault("extra_config_payloads", {})[source] = None


def _apply_frozen_host_settings(payload: bytes):
    if not context.get("native_callback_host_settings"):
        return _apply_settings_from_bytes(payload, label="extra")
    # CLI and polling keep the file loader's merge semantics for their pinned snapshot.
    trusted_settings = None
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "host.toml"
            path.write_bytes(payload)
            trusted_settings = _apply_settings_from_file(str(path), label="extra")
    except OSError as error:
        get_logger().warning(f"Failed to replay cached host settings: {type(error).__name__}")
    return trusted_settings


def _extra_config_disables_message_logging(contents: dict | None) -> bool:
    """Check the trusted extra config, not the mutable request settings."""
    if not contents:
        return False
    disabled = False
    for section, values in contents.items():
        if section.lower() == "litellm" and isinstance(values, dict):
            for key, value in values.items():
                if key.lower() == "turn_off_message_logging":
                    disabled = _as_bool_setting(value, setting_name=MESSAGE_LOGGING_DISABLED_SETTING)
    return disabled


def apply_host_settings():
    """Merge and return trusted extra settings before provider initializers read connection settings."""
    os.environ["AUTO_CAST_FOR_DYNACONF"] = "false"
    extra_source = (
        context.get("automatic_host_settings_source")
        if context.exists() and context.get("automatic_host_settings_source")
        else get_settings().get("CONFIG.EXTRA_CONFIG_URL", None)
    )
    if isinstance(extra_source, str):
        extra_source = extra_source.strip()
    # The loaded file may clear its own URL; keep the original selection for this request.
    if context.exists() and isinstance(extra_source, str) and extra_source.strip():
        context["extra_config_source_seen"] = True
    trusted_settings = None
    try:
        if isinstance(extra_source, str) and extra_source.strip():
            extra_path, extra_is_temp = _resolve_extra_config_to_file(extra_source)
            if context.exists() and context.get("automatic_host_settings_source") == extra_source.strip():
                payload = context.get("extra_config_payloads", {}).get(extra_source.strip())
                if payload is not None:
                    trusted_settings = _apply_frozen_host_settings(payload)
            elif extra_path:
                try:
                    trusted_settings = _apply_settings_from_file(extra_path, label="extra")
                finally:
                    if extra_is_temp:
                        try:
                            os.remove(extra_path)
                        except Exception as error:
                            get_logger().error(f"Failed to remove temp extra config {extra_path}: {error}")
            # Only elevate an effective opt-out that originated in trusted host TOML.
            key = MESSAGE_LOGGING_DISABLED_SETTING
            if (
                context.exists()
                and _extra_config_disables_message_logging(trusted_settings)
                and _as_bool_setting(get_settings().get(key, False), setting_name=key)
            ):
                context[HOST_MESSAGE_LOGGING_DISABLED_CONTEXT_KEY] = True
        elif extra_source is not None and not isinstance(extra_source, str):
            get_logger().warning(f"Ignoring CONFIG.EXTRA_CONFIG_URL: expected str, got {type(extra_source).__name__}")
    finally:
        _restore_authenticated_provider_settings()
    return trusted_settings


def apply_repo_settings(pr_url):
    """Apply repository overrides and return the provider that loaded them."""
    os.environ["AUTO_CAST_FOR_DYNACONF"] = "false"
    _restore_per_directory_settings()

    # The webhook marks automatic dispatch at runtime. Replaying a host TOML must
    # not turn an already-running automatic command into a manual one.
    is_auto_command = get_settings().get("CONFIG.IS_AUTO_COMMAND", False) is True
    apply_host_settings()
    if is_auto_command:
        get_settings().set("CONFIG.IS_AUTO_COMMAND", True)
    git_provider = get_git_provider_with_context(pr_url)

    if get_settings().config.use_repo_settings_file:
        repo_settings_files = []
        try:
            try:
                repo_settings = context.get("repo_settings", None)
            except Exception:
                repo_settings = None
                pass
            if repo_settings is None:  # None is different from "", which is a valid value
                repo_settings = git_provider.get_repo_settings()
                try:
                    context["repo_settings"] = repo_settings
                except Exception:
                    pass

            config_errors = []
            if repo_settings:
                # Apply each settings source (e.g. global then local) independently and in order.
                # Loading them in a single Dynaconf call would fail all sources on one bad file and
                # misattribute the error to the last source; applying per-scope keeps error reporting
                # (and redaction) accurate and lets valid sources still take effect.
                for category, settings_content in _normalize_repo_settings(repo_settings):
                    repo_settings_file = _write_settings_temp(settings_content, repo_settings_files)
                    try:
                        _apply_repo_settings_file(repo_settings_file)
                    except Exception as e:
                        get_logger().warning(f"Failed to apply repo {category} settings, error: {str(e)}")
                        config_errors.append({'error': str(e), 'settings': settings_content, 'category': category})

            # Per-directory layer (monorepo support, opt-in): merge `.pr_agent.toml` files found in
            # the directories the PR touches. Applied after the root config so a nearer file
            # overrides a farther one; only non-critical sections are accepted (see
            # REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS).
            for category, settings_content in _get_per_directory_settings(git_provider):
                repo_settings_file = _write_settings_temp(settings_content, repo_settings_files)
                try:
                    _apply_repo_settings_file(repo_settings_file, repo_settings_scope="per_directory")
                except Exception as e:
                    get_logger().warning(f"Failed to apply per-directory settings {category}, error: {str(e)}")
                    config_errors.append({'error': str(e), 'settings': settings_content, 'category': category})

            if config_errors:
                handle_configurations_errors(config_errors, git_provider)
        except Exception as e:
            get_logger().exception("Failed to apply repo settings", e)
        finally:
            for repo_settings_file in repo_settings_files:
                try:
                    os.remove(repo_settings_file)
                except Exception as e:
                    get_logger().error(f"Failed to remove temporary settings file {repo_settings_file}: {e}")
    return git_provider


def _restore_per_directory_settings():
    """Remove the previous directory overlay before applying this command's trusted settings."""
    settings = get_settings()
    previous = vars(settings).pop("_per_directory_original_values", {})
    for section, original_values in previous.items():
        contents = copy.deepcopy(settings.as_dict().get(section, {}))
        for key, (present, value) in original_values.items():
            for current_key in list(contents):
                if canonical_setting_name(current_key) == key:
                    del contents[current_key]
            if present:
                contents[key] = value
        settings.unset(section)
        if contents:
            settings.set(section, contents, merge=False)


def _write_settings_temp(settings_content, repo_settings_files: list) -> str:
    """Write a settings payload (str or bytes) to a temp .toml file registered for cleanup.

    os.fdopen takes ownership of the fd (closes it) and write() writes all bytes,
    avoiding a silently-truncated file from a partial os.write.
    """
    fd, repo_settings_file = tempfile.mkstemp(suffix='.toml')
    repo_settings_files.append(repo_settings_file)
    if isinstance(settings_content, str):
        settings_content = settings_content.encode("utf-8")
    with os.fdopen(fd, "wb") as settings_file_handle:
        settings_file_handle.write(settings_content)
    return repo_settings_file


def _apply_repo_settings_file(repo_settings_file, repo_settings_scope="repo"):
    """Load a single repo settings file and merge its allowed keys into the global settings.

    Enforces the per-repo host-key restrictions and logs only section names (values may contain
    secrets). With ``repo_settings_scope="per_directory"`` the per-directory section allowlist
    (REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS) is enforced on top, so a nested config committed by
    any contributor cannot touch secrets/identity or deployment-critical settings that the root
    config may set. Raises on load/parse failure so the caller can attribute the error to the
    correct settings scope (e.g. 'global' vs 'local').
    """
    # Enforce the same size cap as the loader BEFORE parsing, so an oversized file can't be fully
    # read/parsed in-process (OOM/CPU) by the explicit validation below.
    if os.path.getsize(repo_settings_file) > MAX_TOML_SIZE_IN_BYTES:
        get_logger().warning(
            f"Settings file too large (> {MAX_TOML_SIZE_IN_BYTES} bytes); skipping repo settings file")
        return

    # Validate the file explicitly first: the shared custom_merge_loader runs with silent=True and
    # would otherwise swallow TOML/security errors, skipping the file without surfacing a scoped
    # configuration error. Parsing here makes malformed/forbidden config raise so it gets reported.
    with open(repo_settings_file, "rb") as f:
        parsed_toml = tomllib.load(f)
    # Use a generic name (not the temp path) so a SecurityError message can't leak the server's
    # internal filesystem path into the PR configuration-error comment.
    validate_file_security(parsed_toml, ".pr_agent.toml")

    # Apply the already-parsed data directly instead of re-reading the file through Dynaconf, which
    # would parse the same TOML a second time. Section names are matched case-insensitively (Dynaconf
    # stores them upper-cased); list/dict values replace rather than merge, matching the loader.
    for section, contents in parsed_toml.items():
        if not isinstance(contents, dict) or not contents:
            get_logger().debug(f"Skipping non-table or empty section: {section}")
            continue
        section = canonical_setting_name(section)
        section_name = section
        if "__" in section or "." in section:
            get_logger().warning(f"Ignoring section [{section}] from repo settings: '__' and '.' are not allowed here")
            continue
        dunder_keys = [key for key in contents if "__" in key]
        if dunder_keys:
            get_logger().warning(f"Ignoring key(s) {dunder_keys} in section [{section}]: '__' is not allowed here")
            contents = {key: value for key, value in contents.items() if key not in dunder_keys}
            if not contents:
                continue
        if repo_settings_scope == "per_directory":
            if section_name not in REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS:
                get_logger().warning(
                    f"Ignoring section [{section}] from per-directory settings: only "
                    f"{sorted(REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS)} may be set per directory"
                )
                continue
            per_dir_allowed_keys = REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS[section_name]
            if isinstance(per_dir_allowed_keys, frozenset):
                rejected = [k for k in contents if canonical_setting_name(k) not in per_dir_allowed_keys]
                if rejected:
                    get_logger().warning(
                        f"Ignoring non-overridable key(s) {rejected} in section [{section}] from "
                        f"per-directory settings; only {sorted(per_dir_allowed_keys)} may be set here"
                    )
                contents = {
                    k: v for k, v in contents.items() if canonical_setting_name(k) in per_dir_allowed_keys
                }
                if not contents:
                    continue
            if section_name == "pr_description":
                normalized_contents = {canonical_setting_name(key): value for key, value in contents.items()}
                threshold = normalized_contents.get("collapsible_file_list_threshold")
                if (
                    "collapsible_file_list_threshold" in normalized_contents
                    and (
                        isinstance(threshold, bool)
                        or not isinstance(threshold, int)
                        or not 0 <= threshold <= 1000
                    )
                ):
                    get_logger().warning(
                        "Ignoring invalid collapsible_file_list_threshold from per-directory settings; expected an "
                        "integer between 0 and 1000"
                    )
                    contents = {
                        key: value for key, value in contents.items()
                        if canonical_setting_name(key) != "collapsible_file_list_threshold"
                    }
                    if not contents:
                        continue
            per_dir_host_only_keys = PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION.get(section_name, frozenset())
            rejected = [k for k in contents if canonical_setting_name(k) in per_dir_host_only_keys]
            if rejected:
                get_logger().warning(
                    f"Ignoring host-only key(s) {rejected} in section [{section}] from per-directory settings"
                )
            contents = {
                k: v for k, v in contents.items() if canonical_setting_name(k) not in per_dir_host_only_keys
            }
            if not contents:
                continue
            if section_name == "config":
                normalized_contents = {canonical_setting_name(key): value for key, value in contents.items()}
                invalid_config_keys = [
                    key for key in ("model", "model_weak", "model_reasoning", "response_language")
                    if key in normalized_contents
                    and (not isinstance(normalized_contents[key], str) or not normalized_contents[key].strip())
                ]
                if invalid_config_keys:
                    get_logger().warning(
                        f"Ignoring non-string or empty setting(s) {invalid_config_keys} from per-directory settings"
                    )
                    contents = {
                        key: value for key, value in contents.items()
                        if canonical_setting_name(key) not in invalid_config_keys
                    }
                if not contents:
                    continue
                invalid_temperature = (
                    "temperature" in normalized_contents
                    and (
                        isinstance(normalized_contents["temperature"], bool)
                        or not isinstance(normalized_contents["temperature"], (int, float))
                        or not math.isfinite(normalized_contents["temperature"])
                        or not 0 <= normalized_contents["temperature"] <= 2
                    )
                )
                if invalid_temperature:
                    get_logger().warning(
                        "Ignoring invalid temperature setting from per-directory settings; expected a finite number "
                        "between 0 and 2"
                    )
                    contents = {
                        key: value for key, value in contents.items()
                        if canonical_setting_name(key) != "temperature"
                    }
                if not contents:
                    continue
        allowed_keys = REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION.get(section_name)
        if allowed_keys is not None:
            rejected = [k for k in contents if canonical_setting_name(k) not in allowed_keys]
            if rejected:
                get_logger().warning(
                    f"Ignoring host-only key(s) {rejected} in section [{section}] from repo "
                    f"settings; only {sorted(allowed_keys)} may be set per-repo for this section"
                )
            contents = {k: v for k, v in contents.items() if canonical_setting_name(k) in allowed_keys}
            if not contents:
                continue
        else:
            rejected = [k for k in contents if is_repo_host_only_key(section, k)]
            if rejected:
                get_logger().warning(
                    f"Ignoring host-only key(s) {rejected} in section [{section}] from repo settings"
                )
                contents = {k: v for k, v in contents.items() if not is_repo_host_only_key(section, k)}
                if not contents:
                    continue
        section_dict = copy.deepcopy(get_settings().as_dict().get(section.upper(), {}))
        if repo_settings_scope == "per_directory":
            previous = vars(get_settings()).setdefault("_per_directory_original_values", {})
            original_values = previous.setdefault(section.upper(), {})
            normalized = {canonical_setting_name(key): value for key, value in section_dict.items()}
            for key in contents:
                key_name = canonical_setting_name(key)
                original_values.setdefault(
                    key_name, (key_name in normalized, copy.deepcopy(normalized.get(key_name))))
        _merge_section_keys(section_dict, contents)
        get_settings().unset(section)
        get_settings().set(section, section_dict, merge=False)
    # Same precedence-restoration rationale as the extra-config path: env-sourced values
    # must remain the highest layer.
    _reapply_env_overrides()
    # Do NOT log the merged dict: repo/global .pr_agent.toml may contain secrets
    # (e.g. openai.key, gitlab.personal_access_token) that would otherwise leak into
    # CI logs. Section names are safe and sufficient for debugging.
    get_logger().info(
        f"Applying repo settings (sections: {sorted(parsed_toml.keys())})"
    )


def _normalize_repo_settings(repo_settings):
    if isinstance(repo_settings, (bytes, str)):
        return [("local", repo_settings)]
    return repo_settings


def _get_changed_file_paths(git_provider) -> list[str]:
    """Return the repository-relative paths the PR/MR touches.

    Includes rename metadata (old_path / previous_filename) when the provider
    surfaces it, so ancestor configs for both sides of a move apply. Prefers the
    complete PR file set (get_pr_file_paths) over get_files(), which many
    providers narrow to the unreviewed subset while an incremental review is
    active; discovery must always see the whole PR so applied settings do not
    change between commands. Tolerates each provider's entry shape (str, dict
    keyed by new_path/filename/path, or an object with .filename/.new_path). A
    failure to list files degrades to no per-directory configs rather than
    failing the request.
    """
    try:
        full_paths = getattr(git_provider, "get_pr_file_paths", None)
        files = full_paths() if full_paths is not None else git_provider.get_files()
    except Exception as e:
        get_logger().warning(f"Failed to list changed files for per-directory settings: {e}")
        return []
    paths = []
    for entry in files or []:
        for name in _entry_path_names(entry):
            if name not in paths:
                paths.append(name)
    return paths


def _entry_path_names(entry) -> list[str]:
    """Extract any repository-relative path names an entry carries (new and old)."""
    if isinstance(entry, str):
        return [entry.strip()] if entry.strip() else []
    if isinstance(entry, dict):
        keys = ("new_path", "filename", "path", "old_path", "previous_filename")
    else:
        keys = ("filename", "new_path", "old_path", "previous_filename")
    names = []
    for key in keys:
        value = entry.get(key) if isinstance(entry, dict) else getattr(entry, key, None)
        if isinstance(value, str) and value.strip() and value != "/dev/null":
            names.append(value.strip())
    return names


def _get_per_directory_settings(git_provider) -> list:
    """Resolve the `.pr_agent.toml` files for the directories an MR touches.

    Walks up from each changed file toward the repository root and keeps every
    ancestor config whose directory has one (the root `.pr_agent.toml` is already
    applied through get_repo_settings()). Results are returned ordered
    shallowest-directory-first so a nearer (more specific) file overrides a farther
    one on shared keys; list/dict values replace rather than concatenate, matching
    the loader.

    With a diff spanning several sibling directories (e.g. ``services/auth`` and
    ``services/billing``), all of their configs apply to the whole MR: an explicit
    deterministic tie-break orders equal-depth directories by path, so the
    lexicographically-last sibling wins on a shared key. That is only meaningful as
    a fallback, so overlapping keys between same-depth configs applied to one MR are
    reported with a warning naming the conflict and the winner.

    Returns [] when the feature is disabled, the provider lacks per-directory support,
    the tree has no nested configs, or nothing is crossed.
    """
    settings = get_settings()
    if not settings.config.get("enable_per_directory_settings", False):
        return []
    config_branch = get_config_branch()
    tree_method = getattr(git_provider, "get_repo_settings_tree", None)
    if tree_method is None:
        return []
    try:
        tree_paths, resolved_ref = tree_method(config_branch)
    except Exception as e:
        get_logger().warning(f"Failed to list per-directory settings candidates: {e}")
        return []
    # The root `.pr_agent.toml` (directory '') is already applied through
    # get_repo_settings(); only nested directories add per-directory behavior.
    config_dirs = {
        posixpath.dirname(p)
        for p in tree_paths
        if posixpath.basename(p) == ".pr_agent.toml" and posixpath.dirname(p)
    }
    if not config_dirs:
        return []
    changed_paths = _get_changed_file_paths(git_provider)
    if not changed_paths:
        return []

    try:
        max_configs = int(settings.config.get(
            "per_directory_settings_max_files", _DEFAULT_MAX_PER_DIRECTORY_SETTINGS))
    except (TypeError, ValueError):
        max_configs = _DEFAULT_MAX_PER_DIRECTORY_SETTINGS
    max_configs = max(1, max_configs)
    crossed = set()
    for changed_path in changed_paths:
        directory = posixpath.dirname(changed_path)
        while directory:
            if directory in config_dirs:
                crossed.add(directory)
            parent = posixpath.dirname(directory)
            if parent == directory:
                break
            directory = parent

    if len(crossed) > max_configs:
        get_logger().warning(
            f"{len(crossed)} per-directory .pr_agent.toml files apply to this PR; "
            f"applying at most {max_configs}, preferring shallower files and keeping "
            f"later-path winners within a partially included depth"
        )
    # Shallowest (closest to root) first: later files override earlier ones, so the
    # nearest directory wins on scalar keys. Equal-depth siblings are ordered by
    # path, so the lexicographically-last directory wins deterministically (any
    # overlap is surfaced by _warn_on_sibling_key_conflicts). When the cap cuts
    # through an equal-depth group, the lexicographically-later (winning) entries
    # are retained and the earlier ones dropped, so the documented winner still
    # participates in the merge.
    ordered = sorted(crossed, key=lambda directory: (directory.count("/"), directory))
    if len(ordered) > max_configs:
        kept = []
        budget = max_configs
        for _, siblings in itertools.groupby(ordered, key=lambda directory: directory.count("/")):
            siblings = list(siblings)
            if budget >= len(siblings):
                kept.extend(siblings)
                budget -= len(siblings)
                continue
            kept.extend(siblings[len(siblings) - budget:])
            break
        ordered = kept
    if not ordered:
        return []

    contents_method = getattr(git_provider, "get_repo_settings_contents", None)
    if contents_method is None:
        return []
    config_paths = [f"{directory}/.pr_agent.toml" for directory in ordered]
    contents = contents_method(config_paths, resolved_ref) or {}
    # Reject oversized or over-budget payloads before any conflict inspection or
    # retention: files are contributor-controlled and unvalidated at fetch time, so a
    # batch of them must not be held and parsed wholesale in one worker.
    contents = _size_bounded_per_directory_contents(config_paths, contents)
    _warn_on_sibling_key_conflicts(ordered, contents)
    resolved = []
    for path in config_paths:
        content = contents.get(path)
        if content is None:
            continue
        resolved.append((path, content))
    if resolved:
        get_logger().info(
            f"Applying {len(resolved)} per-directory settings file(s): "
            f"{sorted(entry[0] for entry in resolved)}"
        )
    return resolved


def _size_bounded_per_directory_contents(config_paths: list[str], contents: dict[str, bytes]) -> dict[str, bytes]:
    """Drop per-directory payloads that exceed the size caps before any parsing or retention.

    Per-directory files are contributor-controlled and unvalidated at fetch time. Payloads
    larger than ``MAX_TOML_SIZE_IN_BYTES`` are skipped, and retention stops once the
    aggregate byte budget is exhausted, so a batch of oversized nested files cannot be kept
    and parsed wholesale. Files already downloaded by the provider are unavoidable, but they
    are not retained, parsed, or logged beyond a bounded warning.
    """
    bounded: dict[str, bytes] = {}
    total_bytes = 0
    for path in config_paths:
        content = contents.get(path)
        if content is None:
            continue
        size = len(content)
        if size > MAX_TOML_SIZE_IN_BYTES:
            get_logger().warning(
                f"Per-directory settings file '{path}' is {size} bytes "
                f"(> {MAX_TOML_SIZE_IN_BYTES}); skipping it"
            )
            continue
        if total_bytes + size > _PER_DIRECTORY_SETTINGS_AGGREGATE_BYTES:
            get_logger().warning(
                f"Per-directory settings aggregate exceeds "
                f"{_PER_DIRECTORY_SETTINGS_AGGREGATE_BYTES} bytes; skipping further files"
            )
            break
        bounded[path] = content
        total_bytes += size
    return bounded


def _warn_on_sibling_key_conflicts(ordered: list[str], contents: dict[str, bytes]) -> list[tuple[str, str, str]]:
    """Log (section, key) collisions between equal-depth sibling configs.

    Equal-depth directories are applied in path order (see _get_per_directory_settings),
    so the lexicographically-last sibling wins on a shared key. Surface any such overlap
    instead of letting it stay an arbitrary-looking silent choice. Returns the detected
    conflicts as ``(section, key, winning_directory)`` for tests; parsing failures are
    ignored here, since the real file is validated when applied and then reported
    through handle_configurations_errors().
    """
    conflicts: list[tuple[str, str, str]] = []
    grouped = itertools.groupby(sorted(ordered, key=lambda d: d.count("/")),
                                key=lambda d: d.count("/"))
    for _, group in grouped:
        group = list(group)
        if len(group) < 2:
            continue
        parsed = {}
        for directory in group:
            content = contents.get(f"{directory}/.pr_agent.toml")
            if not content:
                continue
            if len(content) > MAX_TOML_SIZE_IN_BYTES:
                get_logger().warning(
                    f"Per-directory settings file '{directory}/.pr_agent.toml' exceeds "
                    f"{MAX_TOML_SIZE_IN_BYTES} bytes; skipping sibling-conflict inspection"
                )
                continue
            try:
                parsed[directory] = tomllib.loads(content.decode("utf-8"))
            except Exception:
                continue
        key_owners: dict[tuple[str, str], list[str]] = {}
        for directory, data in parsed.items():
            for section, table in data.items():
                if not isinstance(table, dict):
                    continue
                for key in table:
                    key_owners.setdefault((section.lower(), key.lower()), []).append(directory)
        for (section, key), owners in sorted(key_owners.items()):
            if len(owners) < 2:
                continue
            winner_directory = owners[-1]
            get_logger().warning(
                f"Per-directory settings at the same depth set the same key "
                f"'{section}.{key}': sibling configs {sorted(owners)} all set it "
                f"and '{winner_directory}/.pr_agent.toml' wins (later path overrides)"
            )
            conflicts.append((section, key, winner_directory))
    return conflicts


def handle_configurations_errors(config_errors, git_provider):
    try:
        if not any(config_errors):
            return

        for err in config_errors:
            if err:
                config_type = err['category']
                # Parser/security diagnostics can contain private table names or values,
                # even when the shared file body is omitted from the comment.
                err_message = (
                    "Invalid shared configuration; check the settings repository and server logs for details."
                    if config_type in {"global", "group"} else err['error']
                )
                if hosted_markdown_export.get():
                    # Preserve local diagnostics without writing to the hosting platform.
                    hosted_markdown_config_error.set(True)
                    get_logger().warning(
                        "Configuration error during unpublished hosted review export",
                        artifact={"category": config_type, "error": err_message},
                    )
                    continue
                bot_display_name = get_bot_display_name()
                header = f"❌ **{bot_display_name} failed to apply '{config_type}' repo settings**"
                body = (
                    f"{header}\n\nThe configuration file needs to be a valid "
                    "[TOML](https://docs.pr-agent.ai/usage-guide/configuration_options/), please fix it.\n\n"
                )
                body += f"___\n\n**Error message:**\n`{err_message}`\n\n"
                if config_type in {"global", "group"}:
                    # Shared settings may contain private values: never render their contents
                    # into a reviewed repository, including GitLab subgroup configuration.
                    body += (f"\n\nThe invalid configuration came from the {config_type} settings "
                             "repository (`config.global_settings_repo`).")
                else:
                    settings_content = err['settings']
                    configuration_file_content = (
                        settings_content.decode("utf-8", errors="replace")
                        if isinstance(settings_content, bytes) else settings_content
                    )
                    if git_provider.is_supported("gfm_markdown"):
                        body += (
                            "\n\n<details><summary>Configuration content:</summary>\n\n"
                            f"```toml\n{configuration_file_content}\n```\n\n</details>"
                        )
                    else:
                        body += f"\n\n**Configuration content:**\n\n```toml\n{configuration_file_content}\n```\n\n"

                # Build a minimal log body that excludes raw configuration content
                log_body = f"{header}\n\n**Error message:**\n`{err_message}`"

                get_logger().warning("Sending a 'configuration error' comment to the PR", artifact={'body': log_body})
                # git_provider.publish_comment(body)
                if hasattr(git_provider, 'publish_persistent_comment'):
                    # Use a per-scope name so multiple settings errors (e.g. global + local) don't
                    # collide: in GitHub check-run mode the name keys the check run, so a shared name
                    # would make later errors overwrite earlier ones and hide failures.
                    git_provider.publish_persistent_comment(body,
                                                            initial_header=header,
                                                            update_header=False,
                                                            final_update_message=False,
                                                            name=f"config-errors-{config_type}",
                                                            legacy_initial_header=(
                                                                f"❌ **{DEFAULT_BOT_DISPLAY_NAME} failed to apply "
                                                                f"'{config_type}' repo settings**"))
                else:
                    git_provider.publish_comment(body)
    except Exception as e:
        get_logger().exception("Failed to handle configurations errors", e)
