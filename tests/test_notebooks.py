"""Checks of the stored notebooks, Markdown math hygiene, and repository decoupling."""

import json
import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
LECTURES = sorted((ROOT / "notebooks").glob("part*/*.ipynb"))
SOLUTIONS = sorted((ROOT / "solutions").glob("part*/*.ipynb"))
MD_FILES = sorted(p for p in ROOT.rglob("*.md") if ".git" not in p.parts and "_build" not in p.parts)
_GFM_PARSER = MarkdownIt("commonmark").enable("table")


def _cells(path):
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def test_there_are_18_lectures_and_18_solution_notebooks():
    assert [p.name[:2] for p in LECTURES] == [f"{n:02d}" for n in range(18)]
    assert [p.name[:2] for p in SOLUTIONS] == [f"{n:02d}" for n in range(18)]


@pytest.mark.parametrize("path", LECTURES + SOLUTIONS, ids=lambda p: f"{p.parent.name[:5]}_{p.stem[:12]}")
def test_notebook_is_stored_executed_and_free_of_errors(path):
    for cell in _cells(path):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is not None, "a code cell was not executed"
        for output in cell["outputs"]:
            assert output["output_type"] != "error", "a cell stored an error"
            assert output.get("name") != "stderr", "a cell wrote to stderr"
            txt = "".join(output.get("text", []))
            assert "np.float64(" not in txt and "np.int64(" not in txt, f"unformatted NumPy scalar wrapper in {path.name}"


def _figures_and_captions(path, prefix):
    """Number of figures in a notebook, and whether each is followed by its caption in sequence."""
    cells = _cells(path)
    number, k, in_order = int(path.name[:2]), 0, True
    for index, cell in enumerate(cells):
        if any("image/png" in output.get("data", {}) for output in cell.get("outputs", [])):
            k += 1
            following = "".join(cells[index + 1]["source"]) if index + 1 < len(cells) else ""
            in_order &= following.startswith(f"**Figure {prefix}{number}.{k}.**")
    return k, in_order


@pytest.mark.parametrize("path", LECTURES, ids=lambda p: p.stem[:12])
def test_lecture_has_captioned_figures_and_three_exercises(path):
    n_figures, captioned = _figures_and_captions(path, "")
    text = "\n".join("".join(cell["source"]) for cell in _cells(path) if cell["cell_type"] == "markdown")
    assert n_figures >= 2
    assert captioned, "a figure is not followed by its numbered caption"
    assert "## Exercises" in text and "\n3. **" in text


@pytest.mark.parametrize("path", SOLUTIONS, ids=lambda p: p.stem[:12])
def test_solution_figures_are_captioned(path):
    _, captioned = _figures_and_captions(path, "S")
    assert captioned, "a figure is not followed by its numbered caption"


def test_every_notebook_is_in_the_table_of_contents():
    toc = (ROOT / "myst.yml").read_text(encoding="utf-8")
    for path in LECTURES + SOLUTIONS:
        assert path.relative_to(ROOT).as_posix() in toc


def test_notebook_code_parses_on_this_python():
    """Every code cell must be valid syntax on the interpreter that runs the tests (3.10 in the workflow)."""
    import ast

    for path in LECTURES + SOLUTIONS:
        for index, cell in enumerate(_cells(path)):
            if cell["cell_type"] == "code":
                try:
                    ast.parse("".join(cell["source"]))
                except SyntaxError as error:  # pragma: no cover - reported as a failure
                    raise AssertionError(f"{path.name}, cell {index}: {error}") from error


def _assert_clean_gfm_math(label: str, md_text: str) -> None:
    no_code = re.sub(r"```.*?```", "", md_text, flags=re.S)
    assert r"\tag{" not in no_code, f"duplicate equation \\tag{{}} found in {label}"
    no_disp = re.sub(r"\$\$.*?\$\$", "DISPLAYMATH", no_code, flags=re.S)
    no_inline_code = re.sub(r"`[^`\n]+`", "CODESPAN", no_disp)
    for sp in re.findall(r"(?<!\$)\$(?!\$)([^\$\n]+?)\$(?!\$)", no_inline_code):
        assert "%" not in sp, f"percent sign inside inline math in {label}: ${sp}$"
        assert r"\\" not in sp, f"row-break \\\\ inside inline math in {label}: ${sp}$"
        assert r"\{" not in sp and r"\}" not in sp, f"escaped brace \\{{/\\}} inside inline math in {label}: ${sp}$"

    html = _GFM_PARSER.render(no_disp)
    html_no_code = re.sub(r"<code.*?</code>", "", html, flags=re.S)
    for line_no, line in enumerate(html_no_code.splitlines(), 1):
        rem = re.sub(r"\$[^\$<\n]+\$", "", line)
        assert "$" not in rem, f"CommonMark HTML tag broke inline math in {label} (HTML line {line_no}): {rem.strip()[:140]}"


@pytest.mark.parametrize("md_path", MD_FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_markdown_files_have_clean_gfm_math(md_path):
    _assert_clean_gfm_math(md_path.relative_to(ROOT).as_posix(), md_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("nb_path", LECTURES + SOLUTIONS, ids=lambda p: f"{p.parent.name[:5]}_{p.stem[:12]}")
def test_notebook_markdown_cells_have_clean_gfm_math(nb_path):
    joined_md = "\n\n".join("".join(c["source"]) for c in _cells(nb_path) if c["cell_type"] == "markdown")
    _assert_clean_gfm_math(nb_path.name, joined_md)


def test_no_legacy_package_or_stale_companion_tokens():
    stale_tokens = ("engcomprheo", "ktwyw/engsim", "ktwyw/engmaterials", "ktwyw/op-computational-rheology")
    checked_files = (
        list((ROOT / "computational_rheology_applied").glob("*.py"))
        + list((ROOT / "scripts").glob("*.py"))
        + list((ROOT / "tests").glob("*.py"))
        + MD_FILES
        + [ROOT / "pyproject.toml", ROOT / "CITATION.cff", ROOT / "myst.yml"]
        + LECTURES
        + SOLUTIONS
    )
    for path in checked_files:
        if path.name == "test_notebooks.py":
            continue
        txt = path.read_text(encoding="utf-8")
        for tok in stale_tokens:
            assert tok not in txt, f"stale legacy token {tok!r} found in {path.relative_to(ROOT)}"


def test_stored_notebooks_match_generator_sources_and_have_clean_code_math():
    import sys

    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import build_notebooks as bn

    for lec in bn.CURRICULUM:
        num = lec["num"]
        part_dir = bn.PART_OF[num]
        lec_cells = bn.lecture_cells(lec)
        sol_cells = bn.solution_cells(lec)

        lec_path = ROOT / "notebooks" / part_dir / f"{lec['slug']}.ipynb"
        sol_path = ROOT / "solutions" / part_dir / f"{num}_solutions.ipynb"
        stored_lec = _cells(lec_path)
        stored_sol = _cells(sol_path)

        assert ["".join(c["source"]) for c in stored_lec] == [c["source"] for c in lec_cells], (
            f"{lec_path.name} is out of sync with scripts/build_notebooks.py"
        )
        assert ["".join(c["source"]) for c in stored_sol] == [c["source"] for c in sol_cells], (
            f"{sol_path.name} is out of sync with scripts/build_notebooks.py"
        )

        for nb_label, cells in ((lec_path.name, stored_lec), (sol_path.name, stored_sol)):
            for idx, cell in enumerate(cells):
                if cell["cell_type"] == "code":
                    for ln in "".join(cell["source"]).splitlines():
                        assert not ("$" in ln and "\\\\" in ln), (
                            f"{nb_label} cell {idx} contains non-raw double-backslash math string: {ln.strip()}"
                        )
