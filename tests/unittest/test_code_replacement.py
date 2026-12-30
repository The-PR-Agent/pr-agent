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


@pytest.mark.parametrize("width,unit", [(1, 1), (2, 2), (4, 4), (8, 4)])
def test_tab_indented_snippet_matches_space_indented_line(width, unit):
    result = reindent_to_line("\tif x:\n\t\treturn 1", " " * width + "if y:")
    assert result == " " * width + "if x:\n" + " " * (width + unit) + "return 1"


def test_snippet_with_leading_tab_on_later_line_matches_space_indented_line():
    result = reindent_to_line("if x:\n\treturn 1", "    if y:")
    assert result == "    if x:\n        return 1"


def test_space_indented_snippet_matches_spaces_then_tab_line():
    result = reindent_to_line("if x:\n    return 1", "    \tif y:")
    assert result == "        if x:\n            return 1"


def test_mixed_indentation_keeps_lines_dedented_below_the_first_line():
    result = reindent_to_line("\t\treturn 1\n\treturn 2", "        if y:")
    assert result == "        return 1\n    return 2"


def test_aligned_replacement_preserves_tab_inside_multiline_string():
    code = 'payload = """start\n\tdata\nend"""\n'
    assert reindent_to_line(code, "previous = 1") == code


def test_empty_replacement_with_spaces_then_tab_target():
    assert reindent_to_line("", "    \tif y:") == ""
