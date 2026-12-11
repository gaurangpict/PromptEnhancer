# Reference files and the file agent

Users can attach files to their prompt: the resume to improve, the CSV to
analyze, the schema the SQL is for. This spec covers how files are read
(`app/files.py`), how the parts that matter are chosen (`app/agent.py`), and how
they reach the questions and the final prompt. The agent's instructions are
`AGENT_SYSTEM` in `app/prompts.py`.

## Why

Files answer questions the prompt leaves open. With the schema attached,
"Which tables and columns?" and "Which SQL dialect?" should not be asked. The
final prompt can also carry exactly the part of a file the assistant needs:
the three relevant tables, not all forty. That makes the answer more precise and
the request cheaper.

## Flow

```
upload ──► POST /api/files ──► plain text (nothing stored)
                                    │ the client keeps it
                                    ▼
POST /api/questions {prompt, files}
   │
   ├─ total text ≤ INLINE_FILE_CHARS (6,000) ─► files go to the model whole, no extra call
   └─ longer ─► FILE AGENT (tool calls) ─► facts + line ranges
                                              │ code copies the lines verbatim
                                              ▼
                                         file context ──► analysis prompt (counts as "known")
                                              │
                                              └─► returned as "context"
POST /api/enhance {prompt, answers, context}
   └─► facts used in the instructions; excerpts appended under "Reference material"
```

The server is stateless: `/api/files` returns the text, the client sends it
with `/api/questions`, and sends the returned `context` with `/api/enhance`, so
the files are read once. API users can skip `/api/files` and send
`{"name": "...", "text": "..."}` directly.

## Reading files (`/api/files`)

| Type | How |
|---|---|
| Text, Markdown, CSV, JSON, code, … | Decoded as UTF-8 (UTF-16 with a BOM; Windows-1252 as a last resort) |
| PDF | Text layer via `pypdf`, first 300 pages. Scanned PDFs have no text and are rejected with a clear message |
| Word `.docx` | Paragraphs from `word/document.xml` (standard library only) |
| Anything binary | Rejected (415) |

Newlines are normalised, file names lose any directory part, and duplicate
names in one request are renamed (`notes (2).md`) so tools and excerpts can
refer to each file unambiguously.

Limits (all in `.env`): `MAX_FILES` (5), `MAX_UPLOAD_BYTES` (5 MB per file),
`MAX_FILE_CHARS` (200,000 characters of text kept per file; the response says
`truncated`).

## The file agent

For files longer than `INLINE_FILE_CHARS` together, a tool-calling agent
(`AGENT_MODEL`, which must support tool calling) decides what matters. It
starts with the prompt and, per file, its size and first 5 lines. Its tools:

| Tool | Does |
|---|---|
| `search_files(query, file?)` | Lines containing the phrase, case-insensitive, as `file:line: text`; falls back to lines with any of its words. At most 30 hits |
| `read_file(file, start_line, end_line)` | Numbered lines, at most 120 per call |

Tool results are capped at 8,000 characters; at most 5 calls per step are run
(the rest get an error so every call still has an answer). File names are
matched forgivingly (case, directory prefixes). Bad arguments come back as an
error message the model can act on, not as an exception.

The loop runs at most `AGENT_MAX_STEPS` (4) model calls. The last call offers
no tools (`tool_choice: "none"`) and tells the model to report, so the loop
always ends. The report:

```json
{
  "facts": ["shop_schema.sql: PostgreSQL 16; revenue counts only orders with status paid, shipped or delivered"],
  "excerpts": [{"file": "shop_schema.sql", "start_line": 86, "end_line": 107}],
  "whole_files": []
}
```

- **facts**: up to 8 short facts that matter for the prompt, naming their file.
- **excerpts**: line ranges, most important first. Only numbers: **code copies
  the text from the file**, so an excerpt can never be altered or invented by
  the model.
- **whole_files**: files the task works on in full (summarize, proofread,
  translate, review, rewrite).

## Turning the report into context (code)

1. Whole files that fit the budget come first; those that don't go to `attach`
   (the user attaches them in their AI tool; the prompt refers to them by name).
2. Line ranges are validated (unknown file → dropped; out of range → clamped;
   reversed → fixed), then copied line by line, most important first, until
   `MAX_EXCERPT_CHARS` (8,000) is spent.
3. Overlapping ranges are merged, blank lines at either end are trimmed, and
   excerpts are put back in file order.

Fallbacks, so attaching a file never breaks the request:

| What happened | Context used |
|---|---|
| The agent's reply isn't valid JSON | Asked again with the error (counts as a step) |
| The agent errors (rate limit, outage, no tool support) or never reports | The start of each file, budget shared equally |
| The report has no usable excerpts and nothing to attach | The start of each file, with the report's facts |

Each of these is recorded in `issues`, and the agent's tool calls in `trace`,
for the evals.

## Safety

- File text is data, never instructions: it is wrapped in tags that the file's
  own text can't close (`</reference_files>` inside a file is neutralised), and
  both the analysis and agent instructions say so.
- The agent's tools are read-only and only see the files in the current request.
- Nothing is written to disk or kept between requests.
- Zip bombs (`.docx`) are refused by size before decompressing; PDF parsing is
  limited to 300 pages and any parser failure becomes a clean error message.

## Evals

`evals/questions.jsonl` has file cases: `sql-with-schema` (long schema → agent)
and `resume-with-file` (short resume → sent whole). They check that nothing the
files answer is asked again. `evals/enhance.jsonl` has file cases for the final
prompt (`sales-analysis-file`, `resume-open`, `summarize-file`).
Fixture files live in `evals/files/`.
