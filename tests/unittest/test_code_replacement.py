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


@pytest.mark.parametrize(
    "code,original_line,expected",
    [
        ('payload = """id,name\n1,Ada\n2,Ben"""\nreturn payload', "    x = 0",
         '    payload = """id,name\n1,Ada\n2,Ben"""\n    return payload'),
        ("        value = '''alpha\n    beta'''\n        return value", "    x = 0",
         "    value = '''alpha\n    beta'''\n    return value"),
        ('text = """a\n    \nb"""', "  x = 0", '  text = """a\n    \nb"""'),
        ('msg = f"""a\n{name}\n"""', "    x = 0", '    msg = f"""a\n{name}\n"""'),
        ('data = rb"""a\n  b"""', "    x = 0", '    data = rb"""a\n  b"""'),
        ('line = "a\\\n b"', "    x = 0", '    line = "a\\\n b"'),
        ('if x:\n    y = """a\nb"""\n    z = 1', "    x = 0", '    if x:\n        y = """a\nb"""\n        z = 1'),
        ('call(\n    """a\nb""",', "    x = 0", '    call(\n        """a\nb""",'),
        ('x = """a\nb', "    x = 0", '    x = """a\n    b'),
        ('x = """a\n  b"""\ny = 1', "\tz = 0", '\tx = """a\n  b"""\n\ty = 1'),
    ],
)
def test_reindent_to_line_keeps_python_string_lines(code, original_line, expected):
    assert reindent_to_line(code, original_line, "app.py") == expected


def test_reindent_to_line_shifts_every_line_outside_python():
    assert reindent_to_line('x = """a\nb"""', "    x = 0", "app.js") == '    x = """a\n    b"""'
