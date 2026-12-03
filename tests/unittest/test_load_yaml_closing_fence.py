"""Strip a closing code fence only when it closes a fence the response opened."""
import time

from pr_agent.algo.utils import load_yaml

ANSWER_ENDING_IN_A_FENCE = (
    "response: |\n"
    "  Use this:\n"
    "  ```python\n"
    "  print(1)\n"
    "  ```\n"
)


def test_keep_a_closing_fence_that_belongs_to_the_content():
    """An unfenced response must keep the fence its own answer opened."""
    answer = load_yaml(ANSWER_ENDING_IN_A_FENCE)["response"]

    assert answer.count("```") == 2


def test_strip_the_wrapper_fence_the_model_was_primed_to_emit():
    """The prompts end with an open ```yaml, so a wrapped response must still unwrap."""
    wrapped = "```yaml\nresponse: |\n  hello\n```"

    assert load_yaml(wrapped)["response"].strip() == "hello"


def test_strip_the_wrapper_fence_around_content_that_also_ends_in_one():
    """Unwrap the outer fence while leaving the inner one intact."""
    wrapped = "```yaml\n" + ANSWER_ENDING_IN_A_FENCE + "```"

    assert load_yaml(wrapped)["response"].count("```") == 2


def test_strip_a_closing_fence_the_response_never_opened():
    """8 of the 12 user prompts end with a dangling open ```yaml, so the model answers with a
    closing fence and no opening one. That fence is the wrapper and must still be stripped."""
    primed = "review:\n  estimated_effort_to_review_[1-5]: |\n    2\n```"

    assert load_yaml(primed) == {"review": {"estimated_effort_to_review_[1-5]": "2\n"}}


def test_a_primed_answer_keeps_its_value_intact():
    """The wrapper fence must not be folded into the value of the last block scalar."""
    assert load_yaml("response: |\n  hello\n```")["response"] == "hello\n"


def test_strip_a_four_backtick_wrapper_around_content_with_its_own_fence():
    wrapped = "````yaml\nresponse: |\n  ```python\n  print(1)\n  ```\n````"

    assert load_yaml(wrapped)["response"].strip() == "```python\nprint(1)\n```"


def test_a_wrapped_block_scalar_keeps_its_trailing_newline():
    wrapped = "```yaml\nresponse: |\n  hello\n```"

    assert load_yaml(wrapped)["response"] == "hello\n"


def test_strip_a_dangling_tilde_closing_fence():
    assert load_yaml("key: value\n~~~") == {"key": "value"}
    assert load_yaml("response: |\n  hello\n~~~")["response"] == "hello\n"


def test_strip_a_dangling_longer_backtick_closing_fence():
    assert load_yaml("key: value\n````") == {"key": "value"}


def test_strip_a_tilde_wrapper_around_fenced_content():
    wrapped = "~~~~yaml\nresponse: |\n  ```python\n  print(1)\n  ```\n~~~~"

    assert load_yaml(wrapped)["response"].strip() == "```python\nprint(1)\n```"


def test_drop_a_sign_off_after_a_tilde_wrapper():
    wrapped = "~~~yaml\nkey: value\n~~~\nHope this helps!"

    assert load_yaml(wrapped) == {"key": "value"}


def test_an_unfenced_response_parses_unchanged():
    """Keep the ordinary unfenced case working."""
    assert load_yaml("response: |\n  hello\n")["response"].strip() == "hello"


def test_a_bare_yaml_prefix_is_still_removed():
    """Keep removing the bare 'yaml' prefix some models emit."""
    assert load_yaml("yaml\nresponse: |\n  hello\n")["response"].strip() == "hello"


def test_recover_an_unlabelled_tilde_yaml_block_amid_prose():
    wrapped = "Here is the answer:\n~~~\nkey: value\n~~~"

    assert load_yaml(wrapped) == {"key": "value"}


def test_recover_a_tilde_yaml_block_amid_prose():
    wrapped = "Here is the answer:\n~~~yaml\nkey: value\n~~~"

    assert load_yaml(wrapped) == {"key": "value"}


def test_ignore_a_shorter_fence_inside_a_four_backtick_prose_block():
    wrapped = ("Here:\n````yaml\nresponse: |\n  ```python\n  print(1)\n  ```\n````\n"
               "Hope this helps!")

    assert load_yaml(wrapped)["response"].strip() == "```python\nprint(1)\n```"


def test_long_fence_run_stays_linear():
    for marker in ("~", "`"):
        t0 = time.perf_counter()
        result = load_yaml(marker * 8000 + "\nnot: [valid")
        elapsed = time.perf_counter() - t0
        assert result == {}
        assert elapsed < 0.5
