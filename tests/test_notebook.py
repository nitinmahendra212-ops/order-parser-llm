import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def python_source(cell_source: str) -> str:
    """Drop IPython shell/magic lines so the rest can be compiled as plain Python."""
    lines = []
    for line in cell_source.splitlines():
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith(("!", "%")):
            lines.append(indent + "pass")
        elif re.match(r"^\w+ = !", stripped):
            lines.append(indent + stripped.split("=")[0] + "= []")
        else:
            lines.append(line)
    return "\n".join(lines)


def test_notebooks_exist() -> None:
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_compile(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        src = "".join(cell["source"])
        compile(python_source(src), f"{path.name}[{i}]", "exec")
        assert not cell.get("outputs"), "commit notebooks without outputs"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_referenced_files_exist(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for ref in set(re.findall(r"(?:scripts|configs)/[\w.]+\.(?:py|yaml)", text)):
        assert (ROOT / ref).exists(), ref
