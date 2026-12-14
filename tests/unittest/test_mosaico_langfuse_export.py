"""Verify that the native app owns tracing without installing an ambient provider."""

import langfuse
from opentelemetry import trace

from pr_agent.mosaico import native, server


async def test_native_app_does_not_construct_an_ambient_langfuse_client(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.invalid")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-fixture")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-fixture")
    monkeypatch.setattr(native, "global_settings", {"AI.SUCCESS_CALLBACK": ["langfuse_otel"]})
    provider = trace.get_tracer_provider()

    def unexpected_client(**_kwargs):
        raise AssertionError("native app constructed an ambient Langfuse client")

    monkeypatch.setattr(langfuse, "Langfuse", unexpected_client)
    app = server.build_app()
    async with app.router.lifespan_context(app):
        assert trace.get_tracer_provider() is provider
    assert trace.get_tracer_provider() is provider
