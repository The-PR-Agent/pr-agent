"""Details of a single PR-Agent run, collected while the command executes.

The data is held in a ``ContextVar`` so that the AI handler can record token
usage without changing ``chat_completion``'s return signature. Context vars are
copied into ``asyncio`` child tasks while still referencing the same mutable
``RunDetails`` object, so concurrent AI calls accumulate into one instance and
stay isolated between concurrent requests.
"""

import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Optional

_run_details: ContextVar[Optional["RunDetails"]] = ContextVar(
    "pr_agent_run_details", default=None
)


@dataclass
class RunDetails:
    """Counters and identifiers accumulated over a single command run.

    Every field is filled opportunistically: whatever the provider does not report
    stays at its default, and the renderer omits the corresponding line rather than
    displaying a zero.
    """

    # Model that produced the answer, which differs from `config.model` when a fallback
    # took over. Stays None when no prediction succeeded, which the renderer reads as
    # "nothing worth showing".
    model_used: str | None = None
    # Retain every model contributing to a merged review; keep scalar output for other commands.
    models_used: list[str] = field(default_factory=list)
    # Sticky: once a fallback has won, a later success on the primary model must not
    # clear this, or the comment would hide that a fallback ran at all.
    fallback_used: bool = False
    # Input/output tokens summed over every AI call of the run. Named after litellm's
    # normalized usage object, which is what the collector reads. Both stay 0 when no usage
    # reaches the collector, e.g. streaming responses or the langchain handler.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Provider-reported total when available, otherwise derived from prompt + completion.
    # Counts failed fallback attempts as well, so it reflects what the run really cost,
    # while `model_used` names only the model behind the final answer.
    total_tokens: int = 0
    # Provider-reported prompt-cache activity summed over every AI call of the run.
    # Named after litellm's normalized usage fields (Anthropic cache_read_input_tokens /
    # cache_creation_input_tokens; DeepSeek prompt_cache_hit_tokens maps onto read).
    # Both stay 0 when the provider does not report cache usage.
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    # Successful LLM invocations, counted even when their token usage is unavailable.
    num_ai_calls: int = 0
    # Accumulate positive USD amounts for successful calls when cost output is enabled.
    # Use the known-call count to distinguish priced calls from missing pricing data.
    # Retain per-model totals to keep fallback and multi-call runs auditable.
    total_cost_usd: Decimal = field(default_factory=lambda: Decimal(0))
    known_cost_call_count: int = 0
    model_costs_usd: dict[str, Decimal] = field(default_factory=dict)
    # Monotonic reference taken when the collector is installed, i.e. at the top of the
    # command's run(). Monotonic so that wall-clock adjustments cannot yield a negative duration.
    start_time: float = field(default_factory=time.monotonic)
    # Set when a command caught its own error and, because `propagate_command_errors` is false by
    # default, returned normally anyway. Without this a caller cannot tell a run that published
    # nothing because it failed from one that had nothing to say.
    command_failed: bool = False

    @property
    def duration_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_time)

    @property
    def has_token_usage(self) -> bool:
        return (
            self.total_tokens > 0
            or self.prompt_tokens > 0
            or self.completion_tokens > 0
        )

    @property
    def has_cache_usage(self) -> bool:
        return self.cache_read_tokens > 0 or self.cache_creation_tokens > 0

    @property
    def cost_status(self) -> str:
        """Return whether every, some, or none of the successful calls were priced."""
        if self.known_cost_call_count == 0:
            return "unavailable"
        if self.known_cost_call_count == self.num_ai_calls:
            return "complete"
        return "partial"


def init_run_details() -> RunDetails:
    """Install a fresh collector for the current run and return it."""
    details = RunDetails()
    _run_details.set(details)
    return details


def get_run_details() -> RunDetails | None:
    """Return the collector for the current run, or None if not initialized."""
    return _run_details.get()


def record_command_failure() -> None:
    """Mark the current run as failed, for a command that is about to swallow its own error."""
    details = get_run_details()
    if details is None:
        return
    details.command_failed = True


def command_failed() -> bool:
    """Whether the current run recorded a swallowed failure."""
    details = get_run_details()
    return bool(details is not None and details.command_failed)


def record_model_used(model: str, is_fallback: bool) -> None:
    """Record the model that produced a successful completion."""
    details = get_run_details()
    if details is None:
        return
    details.model_used = model
    if is_fallback:
        # sticky: later primary success must not hide that a fallback ran
        details.fallback_used = True


def _response_field(response, name):
    if isinstance(response, dict):
        return response.get(name)
    return getattr(response, name, None)


def _read_token_field(usage, name: str) -> int:
    value = _response_field(usage, name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _read_cache_token_field(usage, public_name: str, private_name: str) -> int:
    """Read a cache-token field from a litellm usage object or dict.

    litellm's ``Usage`` keeps these under private attributes (``_cache_read_input_tokens``,
    ``_cache_creation_input_tokens``), while a raw dict carries the public key.
    ``prompt_tokens_details.cached_tokens`` is litellm's normalized alias for cache reads, and
    DeepSeek reports cache hits as ``prompt_cache_hit_tokens``. The details sub-object may be
    None in the raw payload, so the lookup must never assume it is a mapping.
    """
    read_aliases = ("prompt_tokens_details", "prompt_cache_hit_tokens")
    if isinstance(usage, dict):
        value = usage.get(public_name)
        if value is None and public_name == "cache_read_input_tokens":
            for alias in read_aliases:
                details = usage.get(alias)
                if isinstance(details, dict):
                    value = details.get("cached_tokens")
                elif isinstance(details, int) and not isinstance(details, bool):
                    value = details
                if value is not None:
                    break
    else:
        value = getattr(usage, public_name, None)
        if value is None:
            value = getattr(usage, private_name, None)
        if value is None and public_name == "cache_read_input_tokens":
            for alias in read_aliases:
                details = getattr(usage, alias, None)
                if isinstance(details, dict):
                    value = details.get("cached_tokens")
                elif isinstance(details, int) and not isinstance(details, bool):
                    value = details
                elif details is not None:
                    value = getattr(details, "cached_tokens", None)
                if value is not None:
                    break
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def add_token_usage(usage) -> None:
    """Accumulate token counts from a litellm usage object or dict."""
    details = get_run_details()
    if details is None or usage is None:
        return
    prompt_tokens = _read_token_field(usage, "prompt_tokens")
    completion_tokens = _read_token_field(usage, "completion_tokens")
    total_tokens = _read_token_field(usage, "total_tokens") or (
        prompt_tokens + completion_tokens
    )
    details.prompt_tokens += prompt_tokens
    details.completion_tokens += completion_tokens
    details.total_tokens += total_tokens
    details.cache_read_tokens += _read_cache_token_field(
        usage, "cache_read_input_tokens", "_cache_read_input_tokens"
    )
    details.cache_creation_tokens += _read_cache_token_field(
        usage, "cache_creation_input_tokens", "_cache_creation_input_tokens"
    )


def _as_decimal_cost(cost_usd) -> Decimal | None:
    """Normalize a positive finite USD value without introducing float math.

    Zero is rejected on purpose: litellm.completion_cost returns 0.0 both for
    zero-priced model entries (e.g. local/ollama models) and for usage without
    billable tokens, so a zero here means "could not be priced", not "free" —
    recording it would render a false "$0.00" with cost status complete.
    """
    if cost_usd is None or isinstance(cost_usd, bool):
        return None
    try:
        cost = cost_usd if isinstance(cost_usd, Decimal) else Decimal(str(cost_usd))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not cost.is_finite() or cost <= 0:
        return None
    return cost


def read_positive_response_cost(response, usage) -> Decimal | None:
    """Read a finalized inline cost, rejecting zero placeholders and invalid values."""
    candidates = [
        _response_field(usage, "response_cost"),
        _response_field(usage, "cost"),
    ]

    hidden_params = _response_field(response, "_hidden_params")
    if hasattr(hidden_params, "model_dump"):
        hidden_params = hidden_params.model_dump()
    if isinstance(hidden_params, dict):
        candidates.append(hidden_params.get("response_cost"))

    for candidate in candidates:
        decimal_cost = _as_decimal_cost(candidate)
        if decimal_cost is not None:
            return decimal_cost
    return None


def record_ai_call(usage=None, model: str | None = None, cost_usd=None) -> None:
    """Count one successful AI call and accumulate usage and known cost."""
    details = get_run_details()
    if details is None:
        return
    details.num_ai_calls += 1
    if usage is not None:
        add_token_usage(usage)
    cost = _as_decimal_cost(cost_usd)
    if cost is not None:
        details.total_cost_usd += cost
        details.known_cost_call_count += 1
        model_name = model or "unknown"
        details.model_costs_usd[model_name] = details.model_costs_usd.get(model_name, Decimal(0)) + cost
