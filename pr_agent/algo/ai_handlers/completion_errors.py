"""Errors shared by model completion handlers."""

import openai


class EmptyTruncatedResponseError(openai.APIError):
    """The model exhausted its output budget without returning visible content.

    The handler skips a same-model retry unless config.retry_same_model_on_length is enabled.
    """


class InterruptedStreamError(openai.APIError):
    """An opened completion stream stopped before a complete answer was received."""


class AzureOIDCTransportError(openai.APIConnectionError):
    """A failed Entra POST with its assertion removed from the request."""
