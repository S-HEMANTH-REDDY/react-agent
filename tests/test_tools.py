import pytest

from tools import TOOL_FN_MAP, calculator, lookup, search_docs


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 * (3 + 4)", "14"),
        ("2**10 + sqrt(16)", "1028"),
        ("-7 // 2", "-4"),
        ("round(pi, 3)", "3.142"),
        ("max(3, 9, 4) % 5", "4"),
        ("10 / 4", "2.5"),
    ],
)
def test_calculator_arithmetic(expr, expected):
    assert calculator(expr) == expected


def test_calculator_division_by_zero():
    assert calculator("1 / 0") == "Error: division by zero."


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('true')",
        "().__class__.__bases__[0].__subclasses__()",
        "open('/etc/passwd').read()",
        "[x for x in range(3)]",
        "lambda: 1",
        "abs.__self__",
        "9**9**9",
        "pow(10, 10**6)",
    ],
)
def test_calculator_rejects_code_and_huge_powers(expr):
    assert calculator(expr).startswith("Error")


def test_search_and_lookup_return_text():
    assert isinstance(search_docs("KV cache"), str) and search_docs("KV cache")
    assert isinstance(lookup("transformer"), str)


def test_every_tool_has_a_schema():
    for name, (fn, schema) in TOOL_FN_MAP.items():
        assert callable(fn) and schema.model_fields, name
