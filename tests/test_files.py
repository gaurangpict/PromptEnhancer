import json

import pytest

from app.files import (
    READ_MAX_LINES,
    SEARCH_MAX_HITS,
    FileError,
    FileTools,
    UnsupportedFileError,
    extract_text,
    safe_name,
)
from app.schemas import RefFile
from tests.samples import make_docx, make_pdf

# --- text extraction ------------------------------------------------------------------


def test_plain_text_is_decoded_and_newlines_normalised():
    assert extract_text("notes.txt", b"\xef\xbb\xbfone\r\ntwo\rthree") == "one\ntwo\nthree"


def test_utf16_with_bom_is_decoded():
    assert extract_text("notes.txt", "héllo".encode("utf-16")) == "héllo"


def test_non_utf8_text_still_reads():
    assert extract_text("old.csv", "café".encode("cp1252")) == "café"


def test_binary_files_are_rejected():
    with pytest.raises(UnsupportedFileError, match="not a text file"):
        extract_text("photo.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")


def test_empty_files_are_rejected():
    with pytest.raises(FileError, match="No text"):
        extract_text("empty.txt", b"  \n ")


def test_pdf_text_is_extracted():
    text = extract_text("resume.pdf", make_pdf(["Jane Doe", "Backend developer"]))
    assert "Jane Doe" in text
    assert "Backend developer" in text


def test_pdf_is_detected_by_content_too():
    assert "Hello" in extract_text("download", make_pdf(["Hello"]))


def test_broken_pdf_gives_a_clear_error():
    with pytest.raises(FileError, match="as a PDF"):
        extract_text("broken.pdf", b"%PDF-1.4\nthis is not really a pdf")


def test_docx_paragraphs_are_extracted():
    data = make_docx(["Summary", "Built APIs in Python & Go"])
    assert extract_text("cv.docx", data) == "Summary\nBuilt APIs in Python & Go"


def test_broken_docx_gives_a_clear_error():
    with pytest.raises(FileError, match="Word document"):
        extract_text("cv.docx", b"PK not a zip")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("../../etc/passwd", "passwd"),
        ("bad\x00name\n.txt", "badname.txt"),
        ("", "file.txt"),
        (None, "file.txt"),
    ],
)
def test_safe_name(raw, expected):
    assert safe_name(raw) == expected


# --- tools for the agent -----------------------------------------------------------------


@pytest.fixture
def tools() -> FileTools:
    schema = "\n".join(
        [
            "CREATE TABLE customers (",
            "  id INT PRIMARY KEY,",
            "  name TEXT",
            ");",
            "CREATE TABLE orders (",
            "  id INT PRIMARY KEY,",
            "  customer_id INT REFERENCES customers(id),",
            "  total NUMERIC",
            ");",
        ]
    )
    return FileTools(
        [RefFile(name="schema.sql", text=schema), RefFile(name="notes.md", text="Use Postgres")]
    )


def run(tools: FileTools, name: str, **args) -> str:
    return tools.run(name, json.dumps(args))


def test_search_finds_lines_case_insensitively(tools):
    out = run(tools, "search_files", query="ORDERS")
    assert out == "schema.sql:5: CREATE TABLE orders ("


def test_search_one_file(tools):
    assert "notes.md" not in run(tools, "search_files", query="e", file="schema.sql")


def test_search_falls_back_to_any_word(tools):
    out = run(tools, "search_files", query="postgres customers")
    assert "notes.md:1: Use Postgres" in out
    assert "schema.sql:1:" in out
    assert "exact phrase" in out


def test_search_with_no_hits(tools):
    assert "No lines" in run(tools, "search_files", query="invoices")


def test_search_caps_its_hits():
    many = FileTools([RefFile(name="log.txt", text="\n".join(["error"] * 100))])
    out = run(many, "search_files", query="error")
    assert out.count("log.txt:") == SEARCH_MAX_HITS
    assert "70 more matches" in out


def test_read_returns_numbered_lines(tools):
    out = run(tools, "read_file", file="schema.sql", start_line=5, end_line=6)
    assert out == (
        "schema.sql lines 5-6 of 9:\n"
        "5: CREATE TABLE orders (\n"
        "6:   id INT PRIMARY KEY,\n"
        "… 3 more lines"
    )


def test_read_is_capped():
    long = FileTools([RefFile(name="big.txt", text="\n".join(str(i) for i in range(500)))])
    out = run(long, "read_file", file="big.txt", start_line=1, end_line=500)
    assert f"lines 1-{READ_MAX_LINES} of 500" in out


def test_file_names_are_forgiving(tools):
    assert "schema.sql lines 1-1" in run(
        tools, "read_file", file="./db/SCHEMA.sql", start_line=1, end_line=1
    )


@pytest.mark.parametrize(
    ("tool", "arguments", "error"),
    [
        ("read_file", '{"file": "nope.txt", "start_line": 1, "end_line": 2}', "no file named"),
        ("read_file", '{"file": "notes.md", "start_line": 9, "end_line": 12}', "only 1 lines"),
        ("read_file", '{"file": "notes.md", "start_line": "x", "end_line": 1}', "invalid"),
        ("read_file", "{not json", "JSON object"),
        ("read_file", "[1, 2]", "JSON object"),
        ("search_files", '{"query": ""}', "empty"),
        ("delete_file", "{}", "unknown tool"),
    ],
)
def test_bad_tool_calls_explain_the_problem(tools, tool, arguments, error):
    assert error in tools.run(tool, arguments)
