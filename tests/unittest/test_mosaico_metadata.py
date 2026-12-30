"""Observability metadata + langfuse_span no-op-safety tests.

parse_observability_metadata: all-3 -> all 3; missing-one -> PARTIAL dict (not {});
non-string value -> key omitted; extra keys ignored; non-Mapping -> {}; never raises.
langfuse_span: no-op-safe when langfuse unavailable AND when meta is partial/empty."""
import sys

import pytest

from pr_agent.mosaico.observability import langfuse_span, mosaico_log_context, parse_observability_metadata

ROOT_ID, SUPER_ID = "123e4567-e89b-12d3-a456-426614174000", "00112233-4455-6677-8899-aabbccddeeff"
R, S, N = "mosaico-root-task-id", "mosaico-super-task-id", "mosaico-root-task-name"


@pytest.mark.parametrize(("raw", "expected"), [
    ({R: ROOT_ID, S: SUPER_ID, N: "n"}, {R: ROOT_ID, S: SUPER_ID, N: "n"}),
    ({R: ROOT_ID, S: SUPER_ID, N: "name1"}, {R: ROOT_ID, S: SUPER_ID, N: "name1"}),
    ({R: ROOT_ID, N: "n"}, {R: ROOT_ID, N: "n"}),
    ({R: ROOT_ID, N: "name1"}, {R: ROOT_ID, N: "name1"}),
    ({R: ROOT_ID, S: 5}, {R: ROOT_ID}),
    ({R: ROOT_ID, S: 12345}, {R: ROOT_ID}),
    ({R: ROOT_ID, "unrelated": "x"}, {R: ROOT_ID}),
], ids=["all-three", "all-three-name1", "partial", "partial-name1", "non-string", "non-string-12345", "extra-key"])
def test_parse_keeps_only_valid_known_keys(raw, expected):
    assert parse_observability_metadata(raw) == expected


@pytest.mark.parametrize("bad", [
    None, [], "x", "string", "str", 7, 42, 0, ("a",), [1, 2], {}, {"x": "y"}, object(),
])
def test_non_mapping_or_unrelated_input_returns_empty_and_never_raises(bad):
    assert parse_observability_metadata(bad) == {}


class TestLangfuseSpanNoOpSafety:
    @pytest.mark.parametrize(("meta", "langfuse_importable"), [
        ({}, True), (None, True), ({R: "r"}, False),
    ], ids=["empty", "none", "partial-without-langfuse"])
    def test_meta_is_noop_or_untraced(self, monkeypatch, meta, langfuse_importable):
        if not langfuse_importable:
            # Simulate langfuse import failure inside the CM; it must degrade to untraced.
            monkeypatch.setitem(sys.modules, "langfuse", None)
        ran = {"v": False}
        with langfuse_span(meta, "ctx"):
            ran["v"] = True
        assert ran["v"] is True  # body still executed despite langfuse failure

    @pytest.mark.parametrize(("meta", "context_id"), [({R: "r"}, "ctx"), ({}, None)], ids=["partial", "empty"])
    def test_log_context_partial_and_empty(self, meta, context_id):
        executed = []
        with mosaico_log_context(meta, context_id):
            executed.append(True)
        assert executed == [True]


@pytest.mark.parametrize("bad_id", [
    "", "not-a-uuid", "123e4567e89b12d3a456426614174000", "123e4567-e89b-12d3-a456-42661417400z",
    "00000000-0000-0000-0000-000000000000", 123, None,
])
def test_invalid_observability_ids_are_omitted_independently(bad_id):
    assert parse_observability_metadata({R: bad_id, S: SUPER_ID.upper(), N: "review"}) == {S: SUPER_ID, N: "review"}
    assert parse_observability_metadata({S: bad_id}) == {}


def test_zero_w3c_parent_span_is_omitted():
    assert parse_observability_metadata({R: ROOT_ID.upper(), S: "123e4567-e89b-12d3-0000-000000000000"}) == {R: ROOT_ID}
