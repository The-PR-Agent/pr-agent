"""PR-Agent package setup."""

import os


def _configure_tiktoken_cache() -> None:
    """Honor the host cache before selecting the cache seeded in the service image."""
    if "TIKTOKEN_CACHE_DIR" in os.environ or "DATA_GYM_CACHE_DIR" in os.environ:
        return
    cache = os.environ.get("CUSTOM_TIKTOKEN_CACHE_DIR")
    if not cache and os.path.isdir("/opt/pr-agent/tiktoken"):
        cache = "/opt/pr-agent/tiktoken"
    if cache:
        os.environ["TIKTOKEN_CACHE_DIR"] = cache


_configure_tiktoken_cache()
