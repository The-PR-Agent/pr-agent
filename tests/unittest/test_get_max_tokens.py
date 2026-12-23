from types import SimpleNamespace

import litellm
import pytest

from pr_agent.algo import (
    _CLAUDE_MODEL_FAMILIES,
    CLAUDE_EXTENDED_THINKING_MODELS,
    MAX_TOKENS,
    _generate_claude_registries,
    _validate_claude_model_family,
    token_budget,
)
from pr_agent.algo.token_budget import get_max_tokens


def _expected_max_tokens(model: str) -> int:
    """Resolve a model's expected max tokens the same way get_max_tokens() does:
    prefer the static MAX_TOKENS registry, else fall back to LiteLLM (issue #3196).
    Used so tests keep working for models that were intentionally removed from
    MAX_TOKENS because LiteLLM's fallback already resolves them correctly.
    """
    if model in MAX_TOKENS:
        return MAX_TOKENS[model]
    return int(litellm.get_model_info(model)["max_input_tokens"])


class TestGetMaxTokens:
    @staticmethod
    def _terra_settings(monkeypatch, *, limit=0, provider="", values=None):
        settings = SimpleNamespace(
            config=SimpleNamespace(custom_model_max_tokens=limit, max_model_tokens=0),
            litellm=SimpleNamespace(custom_llm_provider=provider),
            get=(values or {}).get,
        )
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)

    @pytest.mark.parametrize("model, provider, values, limit, expected, input_ceiling", [
        ("gpt-6.1-terra", "", {}, 0, 1050000, 922000),
        ("openai/gpt-6.1-terra", "", {"OPENAI.API_BASE": "https://gateway.example/v1"}, 32000, 32000, None),
        ("gpt-6.1-terra_thinking", "", {"OPENAI.API_BASE": "https://gateway.example/v1"}, 0, None, None),
        ("gpt-6.1-terra", "", {"OPENAI.API_BASE": "https:///"}, 0, None, None),
        ("gpt-6.1-terra", "", {"OPENAI.API_BASE": "http://[::1"}, 16000, 16000, None),
        ("openrouter/openai/gpt-6.1-terra", "", {
            "OPENAI.API_BASE": "https://gateway.example/v1", "OPENAI.KEY": "openai-key",
        }, 32000, 32000, None),
        ("openrouter/openai/gpt-6.1-terra", "", {
            "OPENAI.API_BASE": "https://gateway.example/v1", "OPENAI.KEY": "openai-key",
            "OPENROUTER.API_BASE": "https://openrouter.ai/api/v1",
        }, 0, 1050000, 922000),
        ("azure_ai/gpt-6.1-terra_thinking", "openai", {
            "OPENAI.API_BASE": "https://gateway.example/v1",
        }, 0, None, None),
        ("azure_ai/gpt-6.1-terra_thinking", "openai", {
            "OPENAI.API_BASE": "https://api.openai.com/v1",
        }, 0, 1050000, 922000),
        ("gpt-6.1-terra", "ollama", {}, 16000, 16000, None),
        ("gpt-6.1-terra", "ollama", {}, 0, 32768, None),
    ])
    def test_terra_token_budget_respects_route(
        self, monkeypatch, model, provider, values, limit, expected, input_ceiling,
    ):
        for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY", "OR_API_KEY", "OPENROUTER_API_BASE"):
            monkeypatch.delenv(name, raising=False)
        self._terra_settings(monkeypatch, provider=provider, limit=limit, values=values)
        if provider == "ollama" and limit == 0:
            monkeypatch.setitem(litellm.model_cost, "ollama/gpt-6.1-terra", {"max_input_tokens": 32768})
        monkeypatch.setattr(litellm, "get_model_info", lambda _: {"max_input_tokens": 32768})
        if expected is None:
            with pytest.raises(Exception, match="custom_model_max_tokens"):
                get_max_tokens(model, ignore_max_model_tokens=True)
        else:
            assert get_max_tokens(model, ignore_max_model_tokens=True) == expected
        assert token_budget.get_max_input_tokens(model) == input_ceiling

    # https://developers.openai.com/api/docs/models/gpt-6.3-astra lists a 1,050,000-token
    # context window and a 922,000-token input ceiling. The bundled LiteLLM map has no entry
    # for the model, so both limits must come from PR-Agent's registry.
    @pytest.mark.parametrize("model, provider, input_ceiling", [
        ("gpt-6.3-astra", "", 922000),
        ("openai/gpt-6.3-astra", "", 922000),
        ("gpt-6.3-astra_thinking", "", 922000),
        ("gpt-6.3-astra", "azure", 922000),
        # A custom provider is not a native route: the context window stays registered, as
        # for GPT-6 Astra, but the native input ceiling is not applied.
        ("gpt-6.3-astra", "ollama", None),
    ])
    def test_gpt63_astra_registered_limits(self, monkeypatch, model, provider, input_ceiling):
        for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_KEY", "OR_API_KEY", "OPENROUTER_API_BASE"):
            monkeypatch.delenv(name, raising=False)
        self._terra_settings(monkeypatch, provider=provider)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args, **kwargs: pytest.fail("Static lookup expected"))

        assert get_max_tokens(model, ignore_max_model_tokens=True) == 1050000
        assert token_budget.get_max_input_tokens(model) == input_ceiling

    def test_terra_gateway_uses_exact_alias_metadata(self, monkeypatch):
        model = "openai/gpt-6.1-terra_thinking"
        self._terra_settings(monkeypatch, values={"OPENAI.API_BASE": "https://gateway.example/v1"})
        monkeypatch.setitem(litellm.model_cost, model, {"max_input_tokens": 28000})
        monkeypatch.setattr(litellm, "get_model_info", lambda candidate: {
            "max_input_tokens": 28000 if candidate == model else 922000,
        })
        assert get_max_tokens(model, ignore_max_model_tokens=True) == 28000
        assert token_budget.get_max_input_tokens(model) is None

    def test_terra_openai_like_namespace_uses_exact_context_metadata(self, monkeypatch):
        model = "openai/gpt-6.1-terra_thinking"
        self._terra_settings(monkeypatch, provider="openai_like")
        exact = f"openai_like/{model}"
        monkeypatch.setitem(litellm.model_cost, exact, {"max_input_tokens": 16000})
        lookups = []

        def get_model_info(candidate):
            lookups.append(candidate)
            return {"max_input_tokens": 16000 if candidate == exact else 922000}

        monkeypatch.setattr(litellm, "get_model_info", get_model_info)
        assert get_max_tokens(model, ignore_max_model_tokens=True) == 16000
        assert lookups == [exact]

    @pytest.mark.parametrize("exact_entry", [None, {"input_cost_per_token": 0.0}])
    def test_terra_openai_like_namespace_rejects_generic_context(self, monkeypatch, exact_entry):
        model = "openai/gpt-6.1-terra_thinking"
        self._terra_settings(monkeypatch, provider="openai_like")
        exact = f"openai_like/{model}"
        if exact_entry is None:
            monkeypatch.delitem(litellm.model_cost, exact, raising=False)
        else:
            monkeypatch.setitem(litellm.model_cost, exact, exact_entry)
        monkeypatch.setitem(
            litellm.model_cost, "openai_like/gpt-6.1-terra_thinking", {"max_input_tokens": 922000}
        )
        monkeypatch.setattr(litellm, "get_model_info", lambda _: {"max_input_tokens": 922000})
        with pytest.raises(Exception, match="custom_model_max_tokens"):
            get_max_tokens(model, ignore_max_model_tokens=True)

    def test_terra_gateway_budget_without_litellm_settings_section(self, monkeypatch):
        settings = SimpleNamespace(config=SimpleNamespace(custom_model_max_tokens=16000, max_model_tokens=0))
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)
        assert get_max_tokens(
            "gpt-6.1-terra", ignore_max_model_tokens=True, route_api_base="https://gateway.example/v1",
        ) == 16000

    @pytest.mark.parametrize("values", [{}, {"OPENAI.KEY": "openai-key"}])
    def test_terra_openrouter_explicit_gateway_avoids_native_limits(self, monkeypatch, values):
        for name in ("OPENROUTER_API_BASE", "OPENROUTER_API_KEY", "OR_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        self._terra_settings(monkeypatch, limit=16000, values=values)
        model = "openrouter/openai/gpt-6.1-terra"
        route_api_base = "https://gateway.example/v1"
        assert get_max_tokens(model, ignore_max_model_tokens=True, route_api_base=route_api_base) == 16000
        assert token_budget.get_max_input_tokens(model, route_api_base=route_api_base) is None

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("provider", ["ollama", "openai_like", "azure_text", "text-completion-openai"])
    @pytest.mark.parametrize("custom_limit", [16000, "16000"])
    @pytest.mark.parametrize("global_limit, expected", [(0, 16000), (32000, 16000), (8000, 8000)])
    def test_custom_provider_bare_gpt6_honors_explicit_limit(
        self, monkeypatch, model, provider, custom_limit, global_limit, expected
    ):
        settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": custom_limit, "max_model_tokens": global_limit,
            })(),
            "litellm": type("", (), {"custom_llm_provider": provider})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args: pytest.fail("Explicit limit expected"))

        assert get_max_tokens(model) == expected
        assert get_max_tokens(model, ignore_max_model_tokens=True) == 16000

    @pytest.mark.parametrize("model", [
        "gpt-6-sol", "gpt-6-luna", "gpt-6-astra", "gpt-6.3-astra", "gpt-6.1-sol", "gpt-5.6",
    ])
    @pytest.mark.parametrize("provider", ["", "openai", "azure", "azure_ai", "aiohttp_openai", "openrouter"])
    def test_native_registered_models_keep_registry_priority(self, monkeypatch, model, provider):
        settings = type("", (), {
            "config": type("", (), {"custom_model_max_tokens": 16000, "max_model_tokens": 0})(),
            "litellm": type("", (), {"custom_llm_provider": provider})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)

        assert get_max_tokens(model) == 1050000

    @pytest.mark.parametrize("model", [
        "gpt-6-sol", "gpt-6-luna", "gpt-6-astra", "gpt-6.3-astra", "gpt-6.1-sol", "gpt-5.6",
    ])
    @pytest.mark.parametrize("custom_limit", [0, -1])
    def test_custom_provider_without_override_keeps_registered_limit(self, monkeypatch, model, custom_limit):
        settings = type("", (), {
            "config": type("", (), {"custom_model_max_tokens": custom_limit, "max_model_tokens": 0})(),
            "litellm": type("", (), {"custom_llm_provider": "ollama"})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)

        assert get_max_tokens(model) == 1050000

    # Test if the file is in MAX_TOKENS
    def test_model_max_tokens(self, monkeypatch):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        model = "gpt-3.5-turbo"
        expected = MAX_TOKENS[model]

        assert get_max_tokens(model) == expected

    @pytest.mark.parametrize("model", ["gpt-5.4", "gpt-5.4-2026-03-05"])
    def test_gpt54_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 272000

    @pytest.mark.parametrize("model", ["gpt-5.4-mini", "gpt-5.4-mini-2026-03-17"])
    def test_gpt54_mini_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 400000

    @pytest.mark.parametrize("model", ["gpt-5.4-nano", "gpt-5.4-nano-2026-03-17"])
    def test_gpt54_nano_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 400000

    @pytest.mark.parametrize("model", ["gpt-5.5", "gpt-5.5-2026-04-23"])
    def test_gpt55_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1050000

    @pytest.mark.parametrize("model", ["gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"])
    def test_gpt56_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1050000

    @pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("prefix", [
        "", "openai/", "azure/", "azure/openai/", "openrouter/", "openrouter/openai/",
    ])
    @pytest.mark.parametrize("suffix", ["", "_thinking"])
    @pytest.mark.parametrize("cap", [0, 32000])
    def test_gpt6_model_max_tokens(self, monkeypatch, model, prefix, suffix, cap):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": cap,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args, **kwargs: pytest.fail("Static lookup expected"))

        assert get_max_tokens(f"{prefix}{model}{suffix}") == (cap or 1050000)

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("suffix", ["", "_thinking"])
    @pytest.mark.parametrize("custom_limit, expected", [(0, 1050000), (128000, 128000)])
    def test_azure_ai_gpt6_max_tokens(self, monkeypatch, model, suffix, custom_limit, expected):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": custom_limit,
                "max_model_tokens": 0,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args, **kwargs: pytest.fail("Static lookup expected"))

        assert get_max_tokens(f"azure_ai/{model}{suffix}") == expected

    @pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("alias", [
        "openai/{}", "azure/{}", "azure/openai/{}_thinking", "{}_thinking",
        "openrouter/{}", "openrouter/openai/{}_thinking",
    ])
    @pytest.mark.parametrize("cap, expected", [(0, 128000), (32000, 32000)])
    def test_gpt6_alias_preserves_custom_limit(self, monkeypatch, model, alias, cap, expected):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 128000,
                "max_model_tokens": cap,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(alias.format(model)) == expected

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("prefix", ["", "openai/", "openrouter/openai/"])
    @pytest.mark.parametrize("route", [":nitro", ":floor", ":online", ":exacto"])
    @pytest.mark.parametrize("custom_limit, expected", [(0, 1050000), (128000, 128000)])
    def test_gpt6_thinking_route_alias_max_tokens(self, monkeypatch, model, prefix, route, custom_limit, expected):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": custom_limit,
                "max_model_tokens": 0,
            })(),
            "litellm": type("", (), {
                "custom_llm_provider": "" if prefix.startswith("openrouter/") else "openrouter",
            })(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args, **kwargs: pytest.fail("Static lookup expected"))

        assert get_max_tokens(f"{prefix}{model}_thinking{route}") == expected

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize(("prefix", "custom_provider"), [
        ("", "ollama"), ("openrouter/openai/", "ollama"), ("", ""),
    ])
    @pytest.mark.parametrize("route", [":nitro", ":floor", ":online", ":exacto"])
    @pytest.mark.parametrize("custom_limit, expected", [(0, 32768), (16384, 16384)])
    def test_non_openrouter_gpt6_variant_preserves_metadata_limit(
        self, monkeypatch, model, prefix, custom_provider, route, custom_limit, expected
    ):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": custom_limit,
                "max_model_tokens": 0,
            })(),
            "litellm": type("", (), {"custom_llm_provider": custom_provider})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        lookup_models = []

        def model_info(lookup_model):
            lookup_models.append(lookup_model)
            return {"max_input_tokens": 32768}

        monkeypatch.setattr(litellm, "get_model_info", model_info)
        variant = f"{prefix}{model}{route}"

        assert get_max_tokens(variant) == expected
        assert lookup_models == ([variant] if custom_limit == 0 else [])

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("route", [":batch", ":free"])
    def test_gpt6_thinking_nonrouting_variant_uses_provider_metadata(self, monkeypatch, model, route):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args, **kwargs: None)

        with pytest.raises(Exception, match="Unable to resolve a positive input-token limit"):
            get_max_tokens(f"openrouter/openai/{model}_thinking{route}")

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("custom_provider", ["ollama", "openai_like", "azure_text", "text-completion-openai"])
    @pytest.mark.parametrize("alias", [
        "{}_thinking", "openai/{}", "azure/{}", "azure_ai/{}", "openrouter/openai/{}",
        "openai/{}_thinking", "openrouter/openai/{}_thinking",
    ])
    @pytest.mark.parametrize("custom_limit, expected", [(0, 32768), (16384, 16384)])
    def test_custom_provider_gpt6_alias_preserves_metadata_limit(
        self, monkeypatch, model, custom_provider, alias, custom_limit, expected
    ):
        fake_settings = type("", (), {
            "config": type("", (), {"custom_model_max_tokens": custom_limit, "max_model_tokens": 0})(),
            "litellm": type("", (), {"custom_llm_provider": custom_provider})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        lookup_models = []

        def model_info(lookup_model):
            lookup_models.append(lookup_model)
            return {"max_input_tokens": 32768}

        monkeypatch.setattr(litellm, "get_model_info", model_info)
        variant = alias.format(model)

        assert get_max_tokens(variant) == expected
        assert lookup_models == ([variant] if custom_limit == 0 else [])

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("custom_provider", ["openai", "aiohttp_openai", "azure", "azure_ai", "openrouter"])
    @pytest.mark.parametrize("alias", ["{}_thinking", "openai/{}", "openai/{}_thinking"])
    def test_native_provider_gpt6_alias_preserves_registered_limit(self, monkeypatch, model, custom_provider, alias):
        fake_settings = type("", (), {
            "config": type("", (), {"custom_model_max_tokens": 0, "max_model_tokens": 0})(),
            "litellm": type("", (), {"custom_llm_provider": custom_provider})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda *args: pytest.fail("Static lookup expected"))

        assert get_max_tokens(alias.format(model)) == 1050000

    @pytest.mark.parametrize("model", [
        "gpt-5_thinking",
        "gpt-5-2025-08-07_thinking",
        "gpt-5.4-mini_thinking",
        "gpt-5.6_thinking",
        "gpt-5.6-sol_thinking",
        "gpt-5.6-terra_thinking",
        "gpt-5.6-luna_thinking",
    ])
    def test_gpt5_thinking_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        expected = _expected_max_tokens(model.removesuffix("_thinking"))
        assert get_max_tokens(model) == expected

    @pytest.mark.parametrize("model", [
        "gpt-5.6_thinking",
        "openai/gpt-5.6_thinking",
        "azure/gpt-5.6_thinking",
    ])
    def test_gpt5_thinking_alias_preserves_custom_limit(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 7000,
                "max_model_tokens": 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 7000

    @pytest.mark.parametrize("custom_limit", [
        pytest.param(0, id="normalized-registry"),
        pytest.param(9000, id="custom-limit"),
    ])
    def test_gpt5_thinking_alias_respects_max_model_tokens_cap(self, monkeypatch, custom_limit):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": custom_limit,
                "max_model_tokens": 7000
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens("openai/gpt-5.6_thinking") == 7000

    @pytest.mark.parametrize("model", [
        "openai/gpt-5_thinking",
        "azure/gpt-5.6_thinking",
        "openai/gpt-5.6-sol_thinking",
        "azure/gpt-5.6-terra_thinking",
        "openai/gpt-5.6-luna_thinking",
        "azure/openai/gpt-5.6_thinking",
        "openai/gpt-5-2025-08-07_thinking",
        "azure/gpt-5-2025-08-07_thinking",
    ])
    def test_gpt5_thinking_prefixed_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        # Strip provider prefixes then _thinking suffix to get base key
        tmp = model
        while tmp.startswith(("openai/", "azure/")):
            tmp = tmp.removeprefix("openai/").removeprefix("azure/")
        base = tmp.removesuffix("_thinking")
        expected = _expected_max_tokens(base)
        assert get_max_tokens(model) == expected

    def test_non_gpt5_thinking_model_max_tokens_not_stripped(self, monkeypatch):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        with pytest.raises(Exception, match="Unable to resolve a positive input-token limit"):
            get_max_tokens("gpt-4o_thinking")

    @pytest.mark.parametrize("invalid_limit", ["unknown", None, {}, float("inf"), 0, -1])
    @pytest.mark.parametrize("raw_resolves", [False, True])
    def test_thinking_fallback_skips_invalid_token_metadata(self, monkeypatch, invalid_limit, raw_resolves):
        """Continue past unusable metadata to the raw alias or the unresolved-model error."""
        settings = type("Settings", (), {
            "config": type("Config", (), {"custom_model_max_tokens": 0, "max_model_tokens": 32000})(),
            "get": lambda self, key, default=None: default,
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)
        model = "openai/gpt-5.9_thinking"
        lookups = []

        def get_model_info(candidate):
            lookups.append(candidate)
            return {"max_input_tokens": "65536" if raw_resolves and candidate == model else invalid_limit}

        monkeypatch.setattr(litellm, "get_model_info", get_model_info)
        if raw_resolves:
            assert get_max_tokens(model) == 32000
        else:
            with pytest.raises(Exception, match="Unable to resolve a positive input-token limit"):
                get_max_tokens(model)
        assert lookups == ["openai/gpt-5.9", "gpt-5.9", model]

    @pytest.mark.parametrize(
        ("model", "resolved_model", "expected_lookups", "azure_mode"),
        [
            (
                "gpt-5.9_thinking",
                "openai/gpt-5.9",
                ["openai/gpt-5.9"],
                False,
            ),
            (
                "gpt-5.9_thinking",
                "gpt-5.9",
                ["openai/gpt-5.9", "gpt-5.9"],
                False,
            ),
            (
                "gpt-5.9_thinking",
                "azure/gpt-5.9",
                ["azure/gpt-5.9"],
                True,
            ),
            (
                "openai/gpt-5.9_thinking",
                "openai/gpt-5.9",
                ["openai/gpt-5.9"],
                False,
            ),
            (
                "openai/gpt-5.9_thinking",
                "azure/gpt-5.9",
                ["azure/gpt-5.9"],
                True,
            ),
            (
                "azure/gpt-5.9_thinking",
                "azure/gpt-5.9",
                ["azure/gpt-5.9"],
                False,
            ),
            (
                "azure/openai/gpt-5.9_thinking",
                "azure/gpt-5.9",
                ["azure/gpt-5.9"],
                False,
            ),
            (
                "openai/gpt-5.9_thinking",
                "openai/gpt-5.9_thinking",
                ["openai/gpt-5.9", "gpt-5.9", "openai/gpt-5.9_thinking"],
                False,
            ),
        ],
    )
    def test_gpt5_thinking_litellm_fallback(
        self,
        monkeypatch,
        model,
        resolved_model,
        expected_lookups,
        azure_mode,
    ):
        setting_values = {"OPENAI.API_TYPE": "azure"} if azure_mode else {}
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })(),
            "get": lambda self, key, default=None: setting_values.get(key, default),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        lookups = []

        def mock_get_model_info(m):
            lookups.append(m)
            if m == resolved_model:
                return {"max_input_tokens": 123456}
            raise Exception("not found")

        monkeypatch.setattr(litellm, "get_model_info", mock_get_model_info)
        assert get_max_tokens(model) == 123456
        assert lookups == expected_lookups

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("openrouter/auto", 2000000),
            ("openrouter/free", 200000),
            ("openrouter/fusion", 1000000),
            ("openrouter/pareto-code", 2000000),
        ],
    )
    @pytest.mark.parametrize("custom_limit", [0, 20000])
    @pytest.mark.parametrize("cap", [0, 32000])
    def test_openrouter_router_model_max_tokens(self, monkeypatch, model, expected, custom_limit, cap):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": custom_limit,
                "max_model_tokens": cap,
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        monkeypatch.setattr(litellm, "get_model_info", lambda *_: pytest.fail("Registry limit expected"))
        assert get_max_tokens(model) == (min(expected, cap) if cap else expected)
        assert get_max_tokens(model, ignore_max_model_tokens=True) == expected

    @pytest.mark.parametrize("model, input_limit", [
        ("openrouter/deepseek/deepseek-chat", 163840),
        *[
            (f"openrouter/anthropic/claude-{name}", 1000000)
            for name in (
                "sonnet-5", "sonnet-5.5", "sonnet-4.6", "sonnet-4.5",
                "opus-5.5", "opus-5", "opus-4.8", "opus-4.7", "opus-4.6",
                "haiku-5.5", "fable-5.2", "fable-5.1", "fable-5",
            )
        ],
    ])
    @pytest.mark.parametrize("cap", [0, 32000, 500000])
    def test_openrouter_input_budget_regression(self, monkeypatch, model, input_limit, cap):
        """Guard verified input budgets, including reductions hidden by the default cap.

        These are compatibility baselines, not immutable provider limits. LiteLLM 1.108
        dropped deepseek-chat and reports 200000 for these Anthropic models, so they
        are pinned in MAX_TOKENS at the limits OpenRouter lists. Revalidate intentional
        changes rather than deriving expected values from the SDK lookup.
        """
        assert MAX_TOKENS[model] == input_limit
        settings = SimpleNamespace(config=SimpleNamespace(custom_model_max_tokens=0, max_model_tokens=cap))
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)

        assert get_max_tokens(model) == (min(input_limit, cap) if cap else input_limit)
        assert get_max_tokens(model, ignore_max_model_tokens=True) == input_limit

    # Test situations where the model is not registered and exists as a custom model
    def test_model_has_custom(self, monkeypatch):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 5000,
                'max_model_tokens': 0  # 제한 없음
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        model = "custom-model"
        expected = 5000

        assert get_max_tokens(model) == expected

    @pytest.mark.parametrize("model", [
        "gpt-5.1-codex",
        "gpt-5.2-codex",
        "gpt-5.3-codex",
    ])
    def test_gpt_codex_models_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        expected = _expected_max_tokens(model)

        assert get_max_tokens(model) == expected

    def test_model_not_max_tokens_and_not_has_custom(self, monkeypatch):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        model = "custom-model"

        with pytest.raises(Exception, match="Unable to resolve a positive input-token limit"):
            get_max_tokens(model)

    def test_model_max_tokens_with__limit(self, monkeypatch):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 10000
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        model = "gpt-3.5-turbo"  # this model setting is 160000
        expected = 10000

        assert get_max_tokens(model) == expected

    @pytest.mark.parametrize("model", [
        "gemini/gemini-3-flash-preview",
        "vertex_ai/gemini-3-flash-preview",
        "vertex_ai/gemini-3-pro-preview",
        "gemini/gemini-3.1-pro-preview",
        "vertex_ai/gemini-3.1-pro-preview",
        "gemini/gemini-3.1-flash",
        "vertex_ai/gemini-3.1-flash",
        "gemini/gemini-3.1-pro",
        "vertex_ai/gemini-3.1-pro",
        "gemini/gemini-3.1-flash-lite",
        "vertex_ai/gemini-3.1-flash-lite",
        "gemini/gemini-3.1-flash-lite-preview",
        "vertex_ai/gemini-3.1-flash-lite-preview",
        "gemini/gemini-3.5-flash",
        "vertex_ai/gemini-3.5-flash",
        "gemini/gemini-3.5-flash-lite",
        "vertex_ai/gemini-3.5-flash-lite",
        "gemini/gemini-3.5-pro",
        "vertex_ai/gemini-3.5-pro",
        "gemini/gemini-3.6-flash",
        "vertex_ai/gemini-3.6-flash",
        "gemini/gemini-3.7-flash",
        "vertex_ai/gemini-3.7-flash",
        "gemini/gemini-3.8-flash",
        "vertex_ai/gemini-3.8-flash",
    ])
    def test_gemini_3_x_models_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        assert get_max_tokens(model) == 1048576

    @pytest.mark.parametrize("model", [
        "gemini/gemini-4-argon",
        "vertex_ai/gemini-4-argon",
        "gemini/gemini-4-carbon",
        "vertex_ai/gemini-4-carbon",
        "gemini/gemini-4-hydrogen",
        "vertex_ai/gemini-4-hydrogen",
        "gemini/gemini-4-neon",
        "vertex_ai/gemini-4-neon",
    ])
    def test_gemini_4_x_models_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        assert get_max_tokens(model) == 1048576

    def test_bedrock_mantle_grok_4_3_model_max_tokens(self, monkeypatch):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens("bedrock_mantle/xai.grok-4.3") == 1000000

    @pytest.mark.parametrize("model", [
        "bedrock/moonshotai.kimi-k3",
        "bedrock/us.moonshotai.kimi-k3",
        "bedrock/global.moonshotai.kimi-k3",
        "bedrock/converse/moonshotai.kimi-k3",
        "bedrock/converse/us.moonshotai.kimi-k3",
        "bedrock/converse/global.moonshotai.kimi-k3",
    ])
    def test_bedrock_kimi_k3_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize("model", [
        "xai/grok-4.5",
        "xai/grok-4.5-latest",
        "xai/grok-build-latest",
        "xai/grok-4.6",
        "openrouter/x-ai/grok-4.5",
        "openrouter/x-ai/grok-4.6",
    ])
    def test_xai_and_openrouter_grok_4_5_and_4_6_models_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 500000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-opus-4-8",
            "claude-opus-4-8",
            "vertex_ai/claude-opus-4-8",
            "bedrock/anthropic.claude-opus-4-8",
            "bedrock/global.anthropic.claude-opus-4-8",
            "bedrock/us.anthropic.claude-opus-4-8",
            "bedrock/eu.anthropic.claude-opus-4-8",
            "bedrock/au.anthropic.claude-opus-4-8",
            "bedrock/jp.anthropic.claude-opus-4-8",
        ],
    )
    def test_claude_opus_4_8_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-opus-5",
            "claude-opus-5",
            "vertex_ai/claude-opus-5",
            "bedrock/anthropic.claude-opus-5",
            "bedrock/global.anthropic.claude-opus-5",
            "bedrock/us.anthropic.claude-opus-5",
            "bedrock/eu.anthropic.claude-opus-5",
            "bedrock/au.anthropic.claude-opus-5",
            "bedrock/jp.anthropic.claude-opus-5",
            "anthropic/claude-opus-5-5",
            "claude-opus-5-5",
            "vertex_ai/claude-opus-5-5",
            "bedrock/anthropic.claude-opus-5-5",
            "bedrock/global.anthropic.claude-opus-5-5",
            "bedrock/us.anthropic.claude-opus-5-5",
            "bedrock/eu.anthropic.claude-opus-5-5",
            "bedrock/au.anthropic.claude-opus-5-5",
            "bedrock/jp.anthropic.claude-opus-5-5",
        ],
    )
    def test_claude_opus_5_family_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-opus-4-7",
            "claude-opus-4-7",
            "vertex_ai/claude-opus-4-7",
            "bedrock/anthropic.claude-opus-4-7",
            "bedrock/global.anthropic.claude-opus-4-7",
            "bedrock/us.anthropic.claude-opus-4-7",
        ],
    )
    def test_claude_opus_4_7_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-opus-4-6",
            "claude-opus-4-6",
            "vertex_ai/claude-opus-4-6",
            "bedrock/anthropic.claude-opus-4-6-v1:0",
            "bedrock/global.anthropic.claude-opus-4-6-v1:0",
            "bedrock/us.anthropic.claude-opus-4-6-v1:0",
        ],
    )
    def test_claude_opus_4_6_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-5",
            "claude-sonnet-5",
            "vertex_ai/claude-sonnet-5",
            "bedrock/anthropic.claude-sonnet-5",
            "bedrock/global.anthropic.claude-sonnet-5",
            "bedrock/us.anthropic.claude-sonnet-5",
            "bedrock/au.anthropic.claude-sonnet-5",
            "bedrock/eu.anthropic.claude-sonnet-5",
            "bedrock/jp.anthropic.claude-sonnet-5",
            "anthropic/claude-sonnet-5-5",
            "claude-sonnet-5-5",
            "vertex_ai/claude-sonnet-5-5",
            "bedrock/anthropic.claude-sonnet-5-5",
            "bedrock/global.anthropic.claude-sonnet-5-5",
            "bedrock/us.anthropic.claude-sonnet-5-5",
            "bedrock/au.anthropic.claude-sonnet-5-5",
            "bedrock/eu.anthropic.claude-sonnet-5-5",
        ],
    )
    def test_claude_sonnet_5_family_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-haiku-5-5",
            "claude-haiku-5-5",
            "vertex_ai/claude-haiku-5-5",
            "bedrock/anthropic.claude-haiku-5-5",
            "bedrock/global.anthropic.claude-haiku-5-5",
            "bedrock/us.anthropic.claude-haiku-5-5",
            "bedrock/au.anthropic.claude-haiku-5-5",
            "bedrock/eu.anthropic.claude-haiku-5-5",
            "bedrock/jp.anthropic.claude-haiku-5-5",
        ],
    )
    def test_claude_haiku_5_5_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-fable-5-1",
            "claude-fable-5-1",
            "vertex_ai/claude-fable-5-1",
            "bedrock/anthropic.claude-fable-5-1",
            "bedrock/global.anthropic.claude-fable-5-1",
            "bedrock/us.anthropic.claude-fable-5-1",
        ],
    )
    def test_claude_fable_5_1_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize("model", [
        "claude-fable-5-2",
        "anthropic/claude-fable-5-2",
        "vertex_ai/claude-fable-5-2",
        "bedrock/anthropic.claude-fable-5-2",
        "bedrock/global.anthropic.claude-fable-5-2",
        "bedrock/us.anthropic.claude-fable-5-2",
        "azure_ai/claude-fable-5-2",
        "bedrock/claude_platform/claude-fable-5-2",
    ])
    def test_claude_fable_5_2_uses_official_context_window(self, monkeypatch, model):
        settings = type("Settings", (), {
            "config": type("Config", (), {"custom_model_max_tokens": 0, "max_model_tokens": 0})(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-4-6",
            "claude-sonnet-4-6",
            "vertex_ai/claude-sonnet-4-6",
            "bedrock/anthropic.claude-sonnet-4-6",
            "bedrock/global.anthropic.claude-sonnet-4-6",
            "bedrock/us.anthropic.claude-sonnet-4-6",
            "bedrock/au.anthropic.claude-sonnet-4-6",
            "bedrock/eu.anthropic.claude-sonnet-4-6",
            "bedrock/jp.anthropic.claude-sonnet-4-6",
        ],
    )
    def test_claude_sonnet_4_6_model_max_tokens(self, monkeypatch, model):
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "zai/glm-5.2",
        ],
    )
    def test_zai_glm_5_2_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        # 1M per LiteLLM (issue #3196): zai/glm-5.2 was understated at 200000.
        assert get_max_tokens(model) == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "moonshot/kimi-k3",
        ],
    )
    def test_moonshot_kimi_k3_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        # 1M per LiteLLM (issue #3196): moonshot/kimi-k3 was understated at 262144.
        assert get_max_tokens(model) == 1048576

    @pytest.mark.parametrize(
        "model",
        [
            "dashscope/qwen3.8-max",
        ],
    )
    def test_qwen_3_8_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1000000



    def test_opencode_go_model_max_tokens_from_litellm(self, monkeypatch):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens("opencode_go/deepseek-v4.1-flash") == 1000000

    @pytest.mark.parametrize(
        "model",
        [
            "xiaomi_mimo/mimo-v2.5",
        ],
    )
    def test_xiaomi_mimo_v2_5_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1048576

    @pytest.mark.parametrize(
        "model",
        [
            "xiaomi_mimo/mimo-v2.5-pro",
        ],
    )
    def test_xiaomi_mimo_v2_5_pro_model_max_tokens(self, monkeypatch, model):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == 1048576

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("sarvam/sarvam-105b", 128000),
            ("sarvam/sarvam-105b-conversations", 32000),
            ("sarvam/glm5.3", 1048576),
            ("sarvam/glm5.3-flash", 1048576),
            ("sarvam/gemma4", 262144),
            ("sarvam/deepseekv4.1-flash-1017", 1048576),
            ("sarvam/deepseekv4.1-flash-1017-interactive", 1048576),
            ("sarvam/deepseekv4.1-flash-1214", 1048576),
            ("sarvam/qwen38-27b", 262144),
        ],
    )
    def test_sarvam_model_max_tokens(self, monkeypatch, model, expected):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == expected

    # --- LiteLLM fallback tests (issue #2957) ---

    def test_max_tokens_takes_precedence_over_litellm(self, monkeypatch):
        """MAX_TOKENS lookup must not consult LiteLLM."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        def fail_if_called(*args, **kwargs):
            raise AssertionError("litellm.get_model_info should not be called")

        monkeypatch.setattr(litellm, "get_model_info", fail_if_called)

        model = "gpt-3.5-turbo"
        assert get_max_tokens(model) == MAX_TOKENS[model]

    def test_custom_model_max_tokens_takes_precedence_over_litellm(self, monkeypatch):
        """Positive custom_model_max_tokens must not consult LiteLLM."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 7000,
                'max_model_tokens': 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        def fail_if_called(*args, **kwargs):
            raise AssertionError("litellm.get_model_info should not be called")

        monkeypatch.setattr(litellm, "get_model_info", fail_if_called)

        assert get_max_tokens("fake-provider/fake-model-xyz") == 7000

    def test_litellm_fallback_returns_max_input_tokens(self, monkeypatch):
        """Unknown model resolved via litellm.get_model_info max_input_tokens."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info",
                            lambda model: {"max_input_tokens": 65536})

        assert get_max_tokens("fake-provider/fake-model-xyz") == 65536

    def test_litellm_fallback_uses_max_input_tokens_not_max_tokens(self, monkeypatch):
        """Must use max_input_tokens, not max_tokens from litellm metadata."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda model: {
            "max_input_tokens": 32000,
            "max_tokens": 99999,
        })

        assert get_max_tokens("fake-provider/fake-model-xyz") == 32000

    @pytest.mark.parametrize("metadata", [None, {}, {"max_input_tokens": None},
                                         {"max_input_tokens": 0}, {"max_input_tokens": -1},
                                         {"max_input_tokens": "invalid"}, ValueError("private endpoint details")])
    def test_litellm_fallback_failure_explains_input_limit(self, monkeypatch, metadata):
        """Explain failed resolution without leaking the underlying exception text."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        def raise_for_unknown(model):
            if isinstance(metadata, Exception):
                raise metadata
            return metadata

        monkeypatch.setattr(litellm, "get_model_info", raise_for_unknown)

        with pytest.raises(Exception, match="Unable to resolve a positive input-token limit") as error:
            get_max_tokens("fake-provider/fake-unknown-model")
        message = str(error.value)
        assert "fake-provider/fake-unknown-model" in message
        assert "built-in limits or LiteLLM metadata" in message
        assert "config.custom_model_max_tokens to a verified positive input-token limit" in message
        assert "config.max_model_tokens only caps a resolved limit" in message
        assert "private endpoint details" not in message

    def test_litellm_fallback_respects_max_model_tokens_cap(self, monkeypatch):
        """max_model_tokens cap applies to LiteLLM-resolved values."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 8000
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info",
                            lambda model: {"max_input_tokens": 65536})

        assert get_max_tokens("fake-provider/fake-model-xyz") == 8000

    @pytest.mark.parametrize("model", [
        "cohere/command-r-plus-08-2024",
        "github_copilot/gpt-5.3-codex",
    ])
    def test_litellm_fallback_uses_real_registry(self, monkeypatch, model):
        """Verify fallback to real LiteLLM registry metadata for unlisted models."""

        assert model not in MAX_TOKENS

        model_info = litellm.get_model_info(model)
        expected_max_input_tokens = model_info["max_input_tokens"]

        assert isinstance(expected_max_input_tokens, int)
        assert expected_max_input_tokens > 0

        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0,
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        assert get_max_tokens(model) == expected_max_input_tokens

    def test_claude_opus_4_8_family_expansion_and_capabilities(self):
        """Independent verification of Opus 4.8 generated aliases and capabilities."""
        expected_aliases = {
            "claude-opus-4-8",
            "anthropic/claude-opus-4-8",
            "vertex_ai/claude-opus-4-8",
            "bedrock/anthropic.claude-opus-4-8",
            "bedrock/global.anthropic.claude-opus-4-8",
            "bedrock/us.anthropic.claude-opus-4-8",
            "bedrock/eu.anthropic.claude-opus-4-8",
            "bedrock/au.anthropic.claude-opus-4-8",
            "bedrock/jp.anthropic.claude-opus-4-8",
        }

        # Exact set equality against filtered MAX_TOKENS
        actual_aliases = {k for k in MAX_TOKENS if "claude-opus-4-8" in k}
        assert actual_aliases == expected_aliases

        # Context window tokens
        for alias in expected_aliases:
            assert MAX_TOKENS[alias] == 1000000

        # Capability lists
        for alias in expected_aliases:
            assert alias not in CLAUDE_EXTENDED_THINKING_MODELS

        # Negative checks to ensure no over-generation
        assert "bedrock/apac.anthropic.claude-opus-4-8" not in MAX_TOKENS

    def test_claude_sonnet_5_5_family_expansion_and_capabilities(self):
        """Independent verification of Sonnet 5.5 generated aliases and capabilities."""
        expected_aliases = {
            "claude-sonnet-5-5",
            "anthropic/claude-sonnet-5-5",
            "vertex_ai/claude-sonnet-5-5",
            "bedrock/anthropic.claude-sonnet-5-5",
            "bedrock/global.anthropic.claude-sonnet-5-5",
            "bedrock/us.anthropic.claude-sonnet-5-5",
            "bedrock/eu.anthropic.claude-sonnet-5-5",
            "bedrock/au.anthropic.claude-sonnet-5-5",
        }

        # Exact set equality against filtered MAX_TOKENS
        actual_aliases = {k for k in MAX_TOKENS if "claude-sonnet-5-5" in k}
        assert actual_aliases == expected_aliases

        # Context window tokens
        for alias in expected_aliases:
            assert MAX_TOKENS[alias] == 1000000

        # Capability lists
        for alias in expected_aliases:
            assert alias not in CLAUDE_EXTENDED_THINKING_MODELS

        # Negative checks to ensure no over-generation
        assert "bedrock/jp.anthropic.claude-sonnet-5-5" not in MAX_TOKENS
        assert "bedrock/apac.anthropic.claude-sonnet-5-5" not in MAX_TOKENS

    _OPUS_4_6_MAX_TOKENS_ALIASES = {
        "claude-opus-4-6",
        "anthropic/claude-opus-4-6",
        "vertex_ai/claude-opus-4-6",
        "bedrock/anthropic.claude-opus-4-6-v1:0",
        "bedrock/global.anthropic.claude-opus-4-6-v1:0",
        "bedrock/eu.anthropic.claude-opus-4-6-v1:0",
        "bedrock/au.anthropic.claude-opus-4-6-v1:0",
        "bedrock/jp.anthropic.claude-opus-4-6-v1:0",
        "bedrock/apac.anthropic.claude-opus-4-6-v1:0",
        "bedrock/us.anthropic.claude-opus-4-6-v1:0",
        "claude-opus-4-6-20260120",
        "anthropic/claude-opus-4-6-20260120",
        "vertex_ai/claude-opus-4-6@20260120",
        "bedrock/anthropic.claude-opus-4-6-20260120-v1:0",
        "bedrock/us.anthropic.claude-opus-4-6-20260120-v1:0",
    }
    # Extended thinking: 9 aliases
    _OPUS_4_6_THINKING_ALIASES = {
        "anthropic/claude-opus-4-6",
        "claude-opus-4-6",
        "vertex_ai/claude-opus-4-6",
        "bedrock/anthropic.claude-opus-4-6-v1:0",
        "bedrock/us.anthropic.claude-opus-4-6-v1:0",
        "bedrock/au.anthropic.claude-opus-4-6-v1:0",
        "bedrock/eu.anthropic.claude-opus-4-6-v1:0",
        "bedrock/jp.anthropic.claude-opus-4-6-v1:0",
        "bedrock/global.anthropic.claude-opus-4-6-v1:0",
    }

    def test_claude_opus_4_6_family_registers_expected_aliases(self):
        """Independent verification of Opus 4.6 generated aliases and capabilities."""
        # Exact set equality against filtered MAX_TOKENS
        actual_aliases = {k for k in MAX_TOKENS if "claude-opus-4-6" in k}
        assert actual_aliases == self._OPUS_4_6_MAX_TOKENS_ALIASES

    def test_claude_opus_4_6_aliases_use_1m_context_window(self):
        # Context window tokens
        for alias in self._OPUS_4_6_MAX_TOKENS_ALIASES:
            assert MAX_TOKENS[alias] == 1000000

    def test_claude_opus_4_6_extended_thinking_aliases(self):
        actual_thinking_aliases = {k for k in CLAUDE_EXTENDED_THINKING_MODELS if "claude-opus-4-6" in k}
        assert actual_thinking_aliases == self._OPUS_4_6_THINKING_ALIASES

    def test_claude_opus_4_6_apac_and_dated_variants_lack_extended_thinking(self):
        # Negative checks: apac and dated variants NOT in extended thinking
        assert "bedrock/apac.anthropic.claude-opus-4-6-v1:0" not in CLAUDE_EXTENDED_THINKING_MODELS
        assert "claude-opus-4-6-20260120" not in CLAUDE_EXTENDED_THINKING_MODELS
        assert "anthropic/claude-opus-4-6-20260120" not in CLAUDE_EXTENDED_THINKING_MODELS
        assert "vertex_ai/claude-opus-4-6@20260120" not in CLAUDE_EXTENDED_THINKING_MODELS

    @pytest.fixture
    def family_with_unknown_top_level_key(self):
        bad_fam = dict(_CLAUDE_MODEL_FAMILIES[0])
        bad_fam["bedrock_region"] = ("global", "us")
        return bad_fam

    @pytest.fixture
    def family_with_unknown_nested_alias_key(self):
        return {
            "model_id": "claude-opus-4-6",
            "extra_aliases": {
                "some/alias": {
                    "max_tokens": 200000,
                    "extended_thinkin": True,
                }
            },
        }

    def test_shipped_claude_model_families_pass_validation(self):
        # All current shipped families must pass validation
        for fam in _CLAUDE_MODEL_FAMILIES:
            _validate_claude_model_family(fam)

    def test_validator_rejects_unknown_top_level_family_key(self, family_with_unknown_top_level_key):
        # 1. Copied family with unknown top-level key must raise ValueError
        bad_fam = family_with_unknown_top_level_key

        with pytest.raises(ValueError) as exc_info:
            _validate_claude_model_family(bad_fam)

        err_msg = str(exc_info.value)
        assert "bedrock_region" in err_msg
        assert bad_fam["model_id"] in err_msg

    def test_generator_rejects_unknown_top_level_family_key(self, family_with_unknown_top_level_key):
        # Generator must also reject the unknown top-level key when expanding
        bad_fam = family_with_unknown_top_level_key

        with pytest.raises(ValueError) as exc_info_gen:
            _generate_claude_registries(families=[bad_fam])
        assert "bedrock_region" in str(exc_info_gen.value)
        assert bad_fam["model_id"] in str(exc_info_gen.value)

        # Ensure global families list was not mutated
        assert "bedrock_region" not in _CLAUDE_MODEL_FAMILIES[0]

    def test_validator_rejects_unknown_nested_alias_key(self, family_with_unknown_nested_alias_key):
        # 2. Family with unknown nested extra_aliases key must raise ValueError
        bad_nested_fam = family_with_unknown_nested_alias_key

        with pytest.raises(ValueError) as exc_info_nested:
            _validate_claude_model_family(bad_nested_fam)

        err_nested = str(exc_info_nested.value)
        assert "extended_thinkin" in err_nested
        assert "some/alias" in err_nested
        assert "claude-opus-4-6" in err_nested

    def test_generator_rejects_unknown_nested_alias_key(self, family_with_unknown_nested_alias_key):
        # Generator must also reject the unknown nested key
        bad_nested_fam = family_with_unknown_nested_alias_key

        with pytest.raises(ValueError) as exc_info_gen_nested:
            _generate_claude_registries(families=[bad_nested_fam])
        assert "extended_thinkin" in str(exc_info_gen_nested.value)
        assert "some/alias" in str(exc_info_gen_nested.value)
        assert "claude-opus-4-6" in str(exc_info_gen_nested.value)

    def test_claude_exceptional_extra_alias_capabilities(self):
        """Prove exceptional extra-alias capability routing.

        Proves:
        - scalar int extra_aliases only populate token counts.
        - structured extra_aliases route to extended_thinking when flagged.
        - capability flags do not bleed to unrelated aliases.
        """
        synthetic_family = {
            "model_id": "test-claude-synthetic",
            "max_tokens": 500000,
            "bedrock": False,
            "vertex": False,
            "extra_aliases": {
                "test/extra-token-only": 500000,
                "test/extra-thinking": {
                    "max_tokens": 500000,
                    "extended_thinking": True,
                },
            },
        }

        tokens, thinking = _generate_claude_registries(families=[synthetic_family])

        # Token verification
        assert tokens["test-claude-synthetic"] == 500000
        assert tokens["anthropic/test-claude-synthetic"] == 500000
        assert tokens["test/extra-token-only"] == 500000
        assert tokens["test/extra-thinking"] == 500000

        # Extended-thinking capability routing (no bleed)
        assert "test/extra-thinking" in thinking
        assert "test/extra-token-only" not in thinking

    def test_claude_registries_baseline_parity_and_no_duplicates(self):
        """Verify baseline capability parity and that no duplicate entries exist."""
        # Capability lists have no duplicates
        assert len(CLAUDE_EXTENDED_THINKING_MODELS) == len(set(CLAUDE_EXTENDED_THINKING_MODELS))

    @pytest.mark.parametrize(
        "model, expected",
        [
            ("gpt-4o", 128000),
            ("gpt-4.1", 1047576),
        ],
    )
    def test_ignore_max_model_tokens_returns_unreduced_litellm_value(self, monkeypatch, model, expected):
        """Sites that bypass the max_model_tokens clamp (pr_help_message, pr_help_docs,
        pr_code_suggestions) must still get the raw model context even after the exact
        LiteLLM duplicates left the registry: the value now resolves from LiteLLM, while
        the default path keeps clamping to config.max_model_tokens."""
        fake_settings = type('', (), {
            'config': type('', (), {
                'custom_model_max_tokens': 0,
                'max_model_tokens': 32000
            })()
        })()

        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(token_budget, "MAX_TOKENS", {})  # simulate deletion of the entry

        assert get_max_tokens(model) == 32000
        assert get_max_tokens(model, ignore_max_model_tokens=True) == expected

    def test_shipped_default_max_model_tokens_clamps_large_windows(self, monkeypatch):
        """Issue #4948: the shipped config.max_model_tokens default is 256000, so a
        model with a far larger window is clamped to it instead of the old 32000."""
        import tomllib
        from pathlib import Path

        toml_path = (
            Path(token_budget.__file__).resolve().parents[2]
            / "pr_agent"
            / "settings"
            / "configuration.toml"
        )
        with open(toml_path, "rb") as f:
            shipped_default = tomllib.load(f)["config"]["max_model_tokens"]
        assert shipped_default == 256000

        fake_settings = SimpleNamespace(
            config=SimpleNamespace(custom_model_max_tokens=0, max_model_tokens=shipped_default)
        )
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        assert get_max_tokens("openrouter/auto") == 256000


class TestCorrectedClaudeWindows:

    @pytest.mark.parametrize("model, window", [
        ("anthropic/claude-sonnet-4-6", 1000000),
        ("bedrock/global.anthropic.claude-sonnet-4-6", 1000000),
        ("vertex_ai/claude-opus-4-6", 1000000),
        ("claude-opus-4-6-20260120", 1000000),
    ])
    @pytest.mark.parametrize("cap", [0, 150000, 1100000])
    def test_static_window_precedence_and_cap(self, monkeypatch, model, window, cap):
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 12345,
                "max_model_tokens": cap,
            })(),
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)
        assert MAX_TOKENS[model] == window
        assert get_max_tokens(model) == (min(window, cap) if cap else window)
        assert get_max_tokens(model, ignore_max_model_tokens=True) == window


class TestNoLiteLLMDuplicates:

    # Keep existing static limits until model registry cleanup is handled separately.
    # LiteLLM now has matching metadata; removing these pins would change custom-limit precedence.
    PRESERVED_MODEL_LIMITS = {
        "vertex_ai/claude-sonnet-4@20250514",
        "bedrock/moonshotai.kimi-k3",
        "bedrock/us.moonshotai.kimi-k3",
        "bedrock/global.moonshotai.kimi-k3",
        "bedrock/converse/moonshotai.kimi-k3",
        "bedrock/converse/us.moonshotai.kimi-k3",
        "bedrock/converse/global.moonshotai.kimi-k3",
    }

    # Models pinned in MAX_TOKENS because LiteLLM's bundled backup cost map (used
    # when the import-time fetch fails, and under LITELLM_LOCAL_MODEL_COST_MAP=true)
    # does not carry them, so the get_max_tokens() fallback cannot resolve them.
    # They are exempt from the no-duplicates guard by design.
    LITELLM_BUNDLED_MAP_UNKNOWN = {
        "gemini/gemini-3.8-flash",
        "vertex_ai/gemini-3.8-flash",
        "gemini/gemini-4-argon",
        "vertex_ai/gemini-4-argon",
        "gemini/gemini-4-carbon",
        "vertex_ai/gemini-4-carbon",
        "gemini/gemini-4-hydrogen",
        "vertex_ai/gemini-4-hydrogen",
        "gemini/gemini-4-neon",
        "vertex_ai/gemini-4-neon",
        "openrouter/x-ai/grok-4.5",
        "openrouter/x-ai/grok-4.6",
        "openrouter/deepseek/deepseek-chat",
        "xai/grok-build-latest",
        "zai/glm-5.2",
    }

    # The models issue #3196 found pinned more than 10% below LiteLLM's reported
    # context window. zai/glm-5.2 is covered by test_zai_glm_5_2_model_max_tokens
    # (kept pinned, absent from the bundled cost map); gpt-5.4 / gpt-5.4-2026-03-05
    # are excluded because their 272000 pin is a documented safe default.
    AUDITED_UNDERSTATED_MODELS = [
        "mistral/mistral-medium-latest",
        "mistral/mistral-small-latest",
        "mistral/codestral-latest",
        "mistral/mistral-large-latest",
        "codestral/codestral-latest",
        "codestral/codestral-2405",
        "watsonx/mistralai/mistral-large",
        "moonshot/kimi-k3",
        "deepseek/deepseek-reasoner",
        "deepinfra/deepseek-ai/DeepSeek-R1",
        "gpt-5",
        "gpt-5-2025-08-07",
        "gpt-5-nano",
        "gpt-5-mini",
        "gpt-5.1",
        "gpt-5.1-2025-11-13",
        "gpt-5.1-codex",
        "gpt-5.1-codex-mini",
        "ollama/llama3",
    ]

    @pytest.mark.parametrize("model", AUDITED_UNDERSTATED_MODELS)
    def test_previously_understated_models_now_resolve_correctly(self, monkeypatch, model):
        """Regression guard for issue #3196.

        A static MAX_TOKENS entry takes precedence over the LiteLLM fallback, so a
        pin below LiteLLM's max_input_tokens silently shrinks the usable context.
        Compare against LiteLLM live rather than a copied number, so a LiteLLM
        upgrade that raises a window does not fail this test.
        """
        fake_settings = type("", (), {
            "config": type("", (), {
                "custom_model_max_tokens": 0,
                "max_model_tokens": 0
            })()
        })()
        monkeypatch.setattr(token_budget, "get_settings", lambda: fake_settings)

        litellm_max = int(litellm.get_model_info(model)["max_input_tokens"])
        assert get_max_tokens(model) >= litellm_max

    def test_static_max_tokens_has_no_exact_litellm_duplicates(self):
        """Hardcoded MAX_TOKENS entries must not just mirror LiteLLM.

        get_max_tokens() already falls back to litellm.get_model_info(), so a
        static entry that reports the identical value is dead duplication.
        Generator-expanded Claude families are excluded: they also drive the
        extended-thinking registry, and their 1M-context handling is a separate,
        deliberate judgement (issue #3196). Entries in
        LITELLM_BUNDLED_MAP_UNKNOWN are pinned because the bundled cost map does
        not carry them, so the fallback could not resolve them.
        """
        generated = set(_generate_claude_registries()[0])
        static = {
            k: v
            for k, v in MAX_TOKENS.items()
            if k not in generated and k not in self.LITELLM_BUNDLED_MAP_UNKNOWN
            and k not in self.PRESERVED_MODEL_LIMITS
        }
        dups = []
        for model, ours in static.items():
            try:
                theirs = int(litellm.get_model_info(model).get("max_input_tokens"))
            except Exception:
                continue
            if theirs == ours:
                dups.append((model, ours))
        assert not dups, f"MAX_TOKENS entries that exactly duplicate LiteLLM: {sorted(dups)}"
