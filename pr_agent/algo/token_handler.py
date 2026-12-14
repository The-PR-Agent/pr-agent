import asyncio
import contextvars
import re
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from threading import Lock

from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment
from tiktoken import encoding_for_model, get_encoding

from pr_agent.algo.instruction_context import append_protected_system_instructions
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger


def _await_coroutine(coro):
    """Run a coroutine to completion from a synchronous call site.

    ``asyncio.run`` cannot be called from a running event loop, and the accurate
    token-count path is invoked synchronously from commands that run inside one, so
    an active loop runs the coroutine on a dedicated worker loop instead. The
    caller's contextvars are copied into the worker so request-scoped settings
    (e.g. starlette ``context``) stay visible to the token-count coroutine.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    worker_loop = asyncio.new_event_loop()
    context = contextvars.copy_context()
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="token-count") as executor:
            return executor.submit(context.run, worker_loop.run_until_complete, coro).result()
    finally:
        worker_loop.close()


class ModelTypeValidator:
    @staticmethod
    def is_openai_model(model_name: str) -> bool:
        return 'gpt' in model_name or re.match(r"^o[1-9](-mini|-preview)?$", model_name)


class TokenEncoder:
    _encoder_instance = None
    _model = None
    _lock = Lock()  # Create a lock object

    @classmethod
    def get_token_encoder(cls, model=None):
        configured_model = get_settings().config.model
        model = model or configured_model

        # Use a fresh tokenizer for explicit fallback models without replacing
        # the cached tokenizer for the configured primary model.
        if model != configured_model:
            return cls._create_encoder(model)

        # The cached encoder and the model it belongs to must be read and written
        # as one unit. Checking outside the lock let a concurrent caller see the
        # new `_model` while `_encoder_instance` still held the previous model's
        # tokenizer, and it would then get an encoder for the wrong model. Reading
        # the cache again on return had the same problem in reverse: another
        # request could swap the cache in between, so the encoder to return is
        # captured here rather than re-read after the lock is released.
        with cls._lock:
            if cls._encoder_instance is None or model != cls._model:
                encoder = cls._create_encoder(model)
                cls._model = model
                cls._encoder_instance = encoder
            encoder = cls._encoder_instance
        return encoder

    @staticmethod
    def _create_encoder(model):
        try:
            return encoding_for_model(model) if "gpt" in model else get_encoding("o200k_base")
        except Exception:
            return get_encoding("o200k_base")


class TokenHandler:
    """
    A class for handling tokens in the context of a pull request.

    Attributes:
    - encoder: An object of the encoding_for_model class from the tiktoken module. Used to encode strings and count the
      number of tokens in them.
    - limit: The maximum number of tokens allowed for the given model, as defined in the MAX_TOKENS dictionary in the
      pr_agent.algo module.
    - prompt_tokens: The number of tokens in the system and user strings, as calculated by the _get_system_user_tokens
      method.
    """

    # Constants
    CLAUDE_MAX_CONTENT_SIZE = 9_000_000 # Maximum allowed content size (9MB) for Claude API

    def __init__(self, pr=None, vars: dict | None = None, system="", user="", model=None, *,
                 count_prompt_tokens: bool = True, ai_handler=None):
        """
        Initializes the TokenHandler object.

        Args:
        - pr: The pull request object.
        - vars: A dictionary of variables.
        - system: The system string.
        - user: The user string.
        - model: Optional model name whose tokenizer should be used.
        - count_prompt_tokens: Whether to render and count the initial prompt during construction.
        - ai_handler: Optional request handler whose token-limit policy applies to this prompt.
        """
        if vars is None:
            vars = {}
        self.model = model or get_settings().config.model
        self.ai_handler = ai_handler
        self.pr = pr
        self.vars = vars
        self.system = system
        self.user = user
        self.prompt_tokens = 0
        self.encoder = TokenEncoder.get_token_encoder(self.model)

        if pr is not None and count_prompt_tokens:
            self.prompt_tokens = self._get_system_user_tokens(pr, self.encoder, vars, system, user)

    def for_model(self, model: str):
        """Return a handler bound to ``model`` without mutating this handler."""
        if model == self.model:
            return self
        return TokenHandler(self.pr, self.vars, self.system, self.user, model=model, ai_handler=self.ai_handler)

    def _get_system_user_tokens(self, pr, encoder, vars: dict, system, user):
        """
        Calculates the number of tokens in the system and user strings.

        Args:
        - pr: The pull request object.
        - encoder: An object of the encoding_for_model class from the tiktoken module.
        - vars: A dictionary of variables.
        - system: The system string.
        - user: The user string.

        Returns:
        The sum of the number of tokens in the system and user strings.
        """
        try:
            environment = SandboxedEnvironment(undefined=StrictUndefined)
            system_prompt = environment.from_string(system).render(vars)
            system_prompt = append_protected_system_instructions(system_prompt)
            user_prompt = environment.from_string(user).render(vars)
            system_prompt_tokens = len(encoder.encode(system_prompt, disallowed_special=()))
            user_prompt_tokens = len(encoder.encode(user_prompt, disallowed_special=()))
            return system_prompt_tokens + user_prompt_tokens
        except Exception as e:
            get_logger().error(f"Error in _get_system_user_tokens: {e}")
            return 0

    async def _acount_tokens(self, patch: str) -> int:
        """Count through a native operation for the configured model, if available.

        Return 0 if no provider count is available so the caller uses its local estimate.
        """
        if len(patch.encode('utf-8')) > self.CLAUDE_MAX_CONTENT_SIZE:
            get_logger().warning(
                "Content too large for provider token counting API, falling back to local estimate"
            )
            return 0

        ai_handler = getattr(self, "ai_handler", None)
        count_input_tokens = getattr(type(ai_handler), "count_input_tokens", None)
        if callable(count_input_tokens):
            try:
                count = await asyncio.wait_for(
                    count_input_tokens(ai_handler, self.model, patch),
                    timeout=get_settings().get("config.ai_timeout", 120),
                )
            except Exception:
                get_logger().debug("Provider token counting failed, falling back to local estimate")
                return 0
            if count is not None:
                return count

        return 0

    def _apply_estimation_factor(self, model_name: str, default_estimate: int) -> int:
        raw_factor = get_settings().get("config.model_token_count_estimate_factor", 0)
        try:
            factor = 1 + float(raw_factor)
        except (TypeError, ValueError, OverflowError):
            factor = None
        if factor is None or isinstance(raw_factor, bool) or not factor > 0:
            get_logger().warning(
                f"model_token_count_estimate_factor is not a usable number ({raw_factor!r}), using 1")
            factor = 1
        get_logger().warning(f"{model_name}'s token count cannot be accurately estimated. Using factor of {factor}")

        try:
            return ceil(factor * default_estimate)
        except (OverflowError, ValueError):
            get_logger().warning(
                f"model_token_count_estimate_factor is too large ({raw_factor!r}), using the estimate as is")
            return default_estimate

    def _get_token_count_by_model_type(self, patch: str, default_estimate: int) -> int:
        """
        Get token count based on model type.

        Args:
            patch: The text to count tokens for.
            default_estimate: The default token count estimate.

        Returns:
            int: The calculated token count.
        """
        model_name = str(getattr(self, "model", None) or get_settings().config.model).lower()

        accurate_count = _await_coroutine(self._acount_tokens(patch))
        if accurate_count > 0:
            return accurate_count
        if ModelTypeValidator.is_openai_model(model_name) and get_settings().get("OPENAI.KEY"):
            return default_estimate

        return self._apply_estimation_factor(model_name, default_estimate)

    def count_tokens(self, patch: str, force_accurate: bool = False) -> int:
        """
        Counts the number of tokens in a given patch string.

        Args:
        - patch: The patch string.
        - force_accurate: If True, uses a more precise calculation method.

        Returns:
        The number of tokens in the patch string.
        """
        encoder_estimate = len(self.encoder.encode(patch, disallowed_special=()))

        # If an estimate is enough (for example, where the maximal allowed tokens is
        # way below the known limits), return it.
        if not force_accurate:
            return encoder_estimate

        return self._get_token_count_by_model_type(patch, encoder_estimate)
