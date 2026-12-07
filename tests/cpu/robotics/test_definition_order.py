"""Every private module-level function or class under ``halo/robotics`` is defined above its first use, so a reader
meets each helper before any code that calls it."""

import ast

import pytest

from tests.common.repo import REPO_ROOT

ROBOTICS_ROOT = REPO_ROOT / "halo" / "robotics"


def _uses_before_definition(tree: ast.Module) -> list[str]:
    defined_at = {
        node.name: node.lineno
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.name.startswith("_")
    }
    return sorted(
        f"line {node.lineno}: {node.id} (defined on line {defined_at[node.id]})"
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in defined_at and node.lineno < defined_at[node.id]
    )


@pytest.mark.parametrize(
    "path", sorted(ROBOTICS_ROOT.rglob("*.py")), ids=lambda path: str(path.relative_to(ROBOTICS_ROOT))
)
def test_private_helpers_are_defined_before_their_first_use(path):
    offenders = _uses_before_definition(ast.parse(path.read_text(encoding="utf-8")))
    assert not offenders, f"{path.relative_to(REPO_ROOT)} uses a private helper above its definition: {offenders}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
