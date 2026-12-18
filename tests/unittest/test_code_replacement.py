import pytest

from pr_agent.algo.code_replacement import python_replacement_compiles, reindent_to_line


@pytest.mark.parametrize(
    "code,original_line,expected",
    [
        ("if x:\n    return 1", "        if y:", "        if x:\n            return 1"),
        ("        if x:\n            return 1", "    if y:", "    if x:\n        return 1"),
        ("if x:\n    return 1", "\tif y:", "\tif x:\n\t\treturn 1"),
        ("if x:\n\n    return 1", "  if y:", "  if x:\n\n      return 1"),
        ("x = 1\u2028y = 2", "  x = 0", "  x = 1\u2028y = 2"),
        # A snippet that already carries the file's tabs keeps every line at its own nesting level.
        ("\t # note\n\tx = 2\ny = x", "\t # note", "\t # note\n\tx = 2\ny = x"),
        ("\t    # note\n\tx = 2\ny = x", "\t    # note", "\t    # note\n\tx = 2\ny = x"),
        ("\t # note\n\tx = 2\n\ny = x", "\t\t # note", "\t\t # note\n\t\tx = 2\n\n\ty = x"),
        ("x = (\n\t1,\n\t  2)", "\tx = (", "\tx = (\n\t\t1,\n\t\t  2)"),
    ],
)
def test_reindent_to_line(code, original_line, expected):
    assert reindent_to_line(code, original_line) == expected


HEAD = "def f():\n    return 1\n"


@pytest.mark.parametrize(
    "filename,head_file,start,end,replacement,expected",
    [
        ("app.py", HEAD, 2, 2, "    return 2", True),
        ("app.py", HEAD, 2, 2, "    return (", False),
        ("app.js", HEAD, 2, 2, "    return (", None),
        ("app.py", "def f(:\n", 1, 1, "def f():", None),
        ("app.py", HEAD, 2, 5, "    return 2", None),
        ("app.py", "", 1, 1, "x = 1", None),
    ],
)
def test_python_replacement_compiles(filename, head_file, start, end, replacement, expected):
    assert python_replacement_compiles(filename, head_file, start, end, replacement) is expected


def test_already_aligned_replacement_preserves_multiline_string_data():
    code = 'payload = """start\n    \nend"""\n'
    aligned = reindent_to_line(code, "previous = 1")
    namespace = {}
    exec(aligned, namespace)
    assert namespace["payload"] == "start\n    \nend"
    assert aligned == code


@pytest.mark.parametrize("comment_prefix", ["\t", "\t\t", "\t ", "\t    "])
@pytest.mark.parametrize("stripped_tabs", [0, 1])
def test_tab_replacement_with_leading_comment_keeps_control_flow(comment_prefix, stripped_tabs):
    head = "def f(flag):\n\tmarker = 0\n\tif flag:\n"
    replaced = [f"\t{comment_prefix}# leading note", "\t\tmarker = 1", "\tresult = marker"]
    tail = "\n\treturn result\n"
    code = "\n".join(line[stripped_tabs:] for line in replaced).replace("marker = 1", "marker = 2")

    aligned = reindent_to_line(code, replaced[0])

    assert aligned == "\n".join(replaced).replace("marker = 1", "marker = 2")
    namespace = {}
    exec(head + aligned + tail, namespace)
    assert [namespace["f"](flag) for flag in (False, True)] == [0, 2]
