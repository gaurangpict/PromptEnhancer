"""Reference files: turn uploads into plain text, and the tools the file agent
uses to look inside them. See docs/reference-files.md.

Nothing is stored: /api/files returns the text, and the client sends it back
with each request.
"""

import io
import json
import re
import zipfile
from xml.etree import ElementTree

from pypdf import PdfReader

from app.schemas import RefFile


class FileError(Exception):
    """A file we can't use. The message is safe to show to the user."""


class UnsupportedFileError(FileError):
    pass


# --- Text extraction --------------------------------------------------------------

MAX_PDF_PAGES = 300
MAX_DOCX_XML_BYTES = 30_000_000  # guards against zip bombs


def safe_name(filename: str | None) -> str:
    """A short, printable file name without any directory part."""
    name = re.split(r"[\\/]", filename or "")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:120] or "file.txt"


def extract_text(filename: str, data: bytes) -> str:
    """Plain text of a text, code, PDF or Word (.docx) file."""
    ext = filename.lower().rpartition(".")[2] if "." in filename else ""
    if ext == "pdf" or data.startswith(b"%PDF-"):
        text = _pdf_text(filename, data)
    elif ext == "docx":
        text = _docx_text(filename, data)
    else:
        text = _plain_text(filename, data)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not text.strip():
        hint = " Scanned PDFs (images of text) are not supported." if ext == "pdf" else ""
        raise FileError(f"No text found in {filename}.{hint}")
    return text


def _plain_text(filename: str, data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data[:8192]:
        raise UnsupportedFileError(
            f"{filename} is not a text file. Supported: text, Markdown, CSV, JSON, code, "
            "PDF and Word (.docx)."
        )
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _pdf_text(filename: str, data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise FileError(f"{filename} is password-protected.")
        return "\n\n".join(
            (page.extract_text() or "").strip() for page in reader.pages[:MAX_PDF_PAGES]
        )
    except FileError:
        raise
    except Exception as e:  # a parser on untrusted input can fail in many ways
        raise FileError(f"Could not read {filename} as a PDF.") from e


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_text(filename: str, data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if z.getinfo("word/document.xml").file_size > MAX_DOCX_XML_BYTES:
                raise FileError(f"{filename} is too large.")
            root = ElementTree.fromstring(z.read("word/document.xml"))
    except FileError:
        raise
    except Exception as e:  # bad zip, missing part, broken XML, encrypted, ...
        raise FileError(f"Could not read {filename} as a Word document.") from e

    paragraphs = []
    for p in root.iter(f"{_W}p"):
        parts = []
        for el in p.iter():
            if el.tag == f"{_W}t" and el.text:
                parts.append(el.text)
            elif el.tag == f"{_W}tab":
                parts.append("\t")
            elif el.tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
        paragraphs.append("".join(parts))
    return "\n".join(paragraphs)


# --- Tools for the file agent ---------------------------------------------------------

READ_MAX_LINES = 120
SEARCH_MAX_HITS = 30
LINE_MAX_CHARS = 300

TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "Find lines that contain a word or phrase (case-insensitive). Returns up to "
                f"{SEARCH_MAX_HITS} matching lines as 'file:line: text'. If the exact phrase "
                "is not found, returns lines with any of its words."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Word or phrase to look for."},
                    "file": {"type": "string", "description": "Only search this file."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                f"Read lines of a file, with line numbers. At most {READ_MAX_LINES} lines per call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "start_line": {"type": "integer", "description": "First line, from 1."},
                    "end_line": {"type": "integer", "description": "Last line, inclusive."},
                },
                "required": ["file", "start_line", "end_line"],
            },
        },
    },
]


def _clip(line: str) -> str:
    return line if len(line) <= LINE_MAX_CHARS else line[:LINE_MAX_CHARS] + " …"


class FileTools:
    """Read-only access to the request's files, by name and line number."""

    def __init__(self, files: list[RefFile]) -> None:
        self.files = files
        self._lines = {f.name: f.text.split("\n") for f in files}

    def find(self, name: str) -> str | None:
        """The real name of a file, forgiving case and directory prefixes."""
        if name in self._lines:
            return name
        wanted = safe_name(name).lower()
        return next((n for n in self._lines if n.lower() == wanted), None)

    def lines(self, name: str) -> list[str]:
        return self._lines[name]

    def run(self, tool: str, arguments: str) -> str:
        """Run one tool call. Problems come back as text the model can act on."""
        try:
            args = json.loads(arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            return "Error: the arguments must be a JSON object."
        try:
            if tool == "search_files":
                return self.search(str(args.get("query") or ""), args.get("file"))
            if tool == "read_file":
                return self.read(
                    str(args.get("file") or ""),
                    int(args.get("start_line") or 1),
                    int(args.get("end_line") or 0) or None,
                )
        except (TypeError, ValueError):
            return "Error: invalid arguments."
        return f"Error: unknown tool '{tool}'. Use search_files or read_file."

    def search(self, query: str, file: str | None = None) -> str:
        query = query.strip().lower()
        if not query:
            return "Error: query is empty."
        names = list(self._lines)
        if file:
            found = self.find(str(file))
            if found is None:
                return self._unknown(str(file))
            names = [found]

        def hits(match) -> list[str]:
            out = []
            for name in names:
                for i, line in enumerate(self._lines[name], 1):
                    if match(line.lower()):
                        out.append(f"{name}:{i}: {_clip(line.strip())}")
            return out

        found_lines = hits(lambda line: query in line)
        note = ""
        if not found_lines:
            words = [w for w in re.findall(r"\w+", query) if len(w) > 1]
            if len(words) > 1:
                found_lines = hits(lambda line: any(w in line for w in words))
                note = f"(no line has the exact phrase; lines with any of {words})\n"
        if not found_lines:
            return f"No lines contain '{query}'."
        more = len(found_lines) - SEARCH_MAX_HITS
        tail = f"\n… {more} more matches; search for something more specific." if more > 0 else ""
        return note + "\n".join(found_lines[:SEARCH_MAX_HITS]) + tail

    def read(self, file: str, start_line: int, end_line: int | None) -> str:
        name = self.find(file)
        if name is None:
            return self._unknown(file)
        lines = self._lines[name]
        start = max(1, start_line)
        if start > len(lines):
            return f"Error: {name} has only {len(lines)} lines."
        end = min(len(lines), end_line or start + READ_MAX_LINES - 1, start + READ_MAX_LINES - 1)
        if end < start:
            return "Error: end_line is before start_line."
        body = "\n".join(f"{i}: {_clip(lines[i - 1])}" for i in range(start, end + 1))
        tail = f"\n… {len(lines) - end} more lines" if end < len(lines) else ""
        return f"{name} lines {start}-{end} of {len(lines)}:\n{body}{tail}"

    def _unknown(self, file: str) -> str:
        return f"Error: no file named '{file}'. Files: {', '.join(self._lines)}."
