import pytest

from app.agent import build_excerpts, gather_context
from app.config import Settings
from app.files import FileTools
from app.llm import LLMRateLimitError
from app.schemas import RefFile
from tests.fakes import FakeLLM, tool_calls

SCHEMA = "\n".join(
    [
        "-- shop database",  # 1
        "CREATE TABLE customers (",  # 2
        "  id INT PRIMARY KEY,",  # 3
        "  name TEXT",  # 4
        ");",  # 5
        "CREATE TABLE orders (",  # 6
        "  id INT PRIMARY KEY,",  # 7
        "  customer_id INT,",  # 8
        "  total NUMERIC",  # 9
        ");",  # 10
        *[f"-- filler line {i}" for i in range(11, 201)],
    ]
)
NOTES = "We use PostgreSQL 16.\n" + "Lorem ipsum.\n" * 50


@pytest.fixture
def settings() -> Settings:
    # Low inline limit, so these small files go through the agent.
    return Settings(
        nvidia_api_key="nvapi-test", inline_file_chars=100, agent_max_steps=3, _env_file=None
    )


@pytest.fixture
def files() -> list[RefFile]:
    return [RefFile(name="schema.sql", text=SCHEMA), RefFile(name="notes.md", text=NOTES)]


def report(facts=(), excerpts=(), whole_files=()):
    return {"facts": list(facts), "excerpts": list(excerpts), "whole_files": list(whole_files)}


def ref(file: str, start: int, end: int) -> dict:
    return {"file": file, "start_line": start, "end_line": end}


async def test_no_files_needs_no_call(settings):
    llm = FakeLLM()
    result = await gather_context("x", [], llm, settings)
    assert result.context.excerpts == [] and llm.calls == []


async def test_small_files_are_kept_whole_without_a_call():
    settings = Settings(nvidia_api_key="nvapi-test", _env_file=None)
    llm = FakeLLM()
    files = [RefFile(name="a.txt", text="one\ntwo"), RefFile(name="b.txt", text="three")]
    result = await gather_context("x", files, llm, settings)
    assert llm.calls == []
    assert [(e.file, e.start_line, e.end_line, e.text) for e in result.context.excerpts] == [
        ("a.txt", 1, 2, "one\ntwo"),
        ("b.txt", 1, 1, "three"),
    ]


async def test_agent_uses_tools_then_reports(settings, files):
    llm = FakeLLM(
        tool_calls(("search_files", {"query": "orders"}), ("search_files", {"query": "postgres"})),
        report(
            facts=["notes.md: the database is PostgreSQL 16"],
            excerpts=[ref("schema.sql", 6, 10), ref("schema.sql", 2, 5)],
        ),
    )
    result = await gather_context("sql query to get top customers", files, llm, settings)

    # First call: the prompt, the file list with a preview, and the tools.
    first = llm.calls[0]
    assert first["model"] == settings.agent_model
    assert first["tools"] and first["tool_choice"] == "auto"
    assert "sql query to get top customers" in first["messages"][1]["content"]
    assert "schema.sql: 200 lines" in first["messages"][1]["content"]

    # Second call: both tool results were sent back, each tied to its call id.
    tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_0", "call_1"]
    assert "schema.sql:6: CREATE TABLE orders (" in tool_msgs[0]["content"]
    assert "notes.md:1: We use PostgreSQL 16." in tool_msgs[1]["content"]
    assistant = llm.calls[1]["messages"][-3]
    assert assistant["tool_calls"][0]["function"]["name"] == "search_files"

    # Excerpts are copied from the file by code, merged, and in file order.
    ctx = result.context
    assert ctx.facts == ["notes.md: the database is PostgreSQL 16"]
    assert [(e.file, e.start_line, e.end_line) for e in ctx.excerpts] == [("schema.sql", 2, 10)]
    assert ctx.excerpts[0].text == "\n".join(SCHEMA.split("\n")[1:10])
    assert result.usage.calls == 2
    assert len(result.trace) == 2
    assert result.issues == []


async def test_last_step_forces_a_report(settings, files):
    llm = FakeLLM(
        tool_calls(("read_file", ref("notes.md", 1, 1))),
        tool_calls(("read_file", ref("notes.md", 2, 2))),
        report(excerpts=[ref("notes.md", 1, 1)]),
    )
    result = await gather_context("x", files, llm, settings)
    last = llm.calls[-1]
    assert last["tool_choice"] == "none"
    assert "Stop using tools" in last["messages"][-1]["content"]
    assert result.context.excerpts[0].text == "We use PostgreSQL 16."


async def test_invalid_report_is_retried(settings, files):
    llm = FakeLLM(
        "I looked at the files and they are fine.", report(excerpts=[ref("notes.md", 1, 1)])
    )
    result = await gather_context("x", files, llm, settings)
    assert "not a valid report" in llm.calls[1]["messages"][-1]["content"]
    assert result.context.excerpts[0].start_line == 1
    assert any("unusable report" in i for i in result.issues)


async def test_agent_that_never_reports_falls_back_to_file_starts(settings, files):
    llm = FakeLLM(
        tool_calls(("search_files", {"query": "a"})),
        tool_calls(("search_files", {"query": "b"})),
        tool_calls(("search_files", {"query": "c"})),  # ignores tool_choice="none"
    )
    result = await gather_context("x", files, llm, settings)
    assert len(llm.calls) == settings.agent_max_steps
    assert [e.file for e in result.context.excerpts] == ["schema.sql", "notes.md"]
    assert all(e.start_line == 1 for e in result.context.excerpts)
    assert any("start of each file" in i for i in result.issues)


async def test_llm_errors_fall_back_to_file_starts(settings, files):
    result = await gather_context("x", files, FakeLLM(LLMRateLimitError("slow")), settings)
    assert result.context.excerpts
    assert any("LLMRateLimitError" in i for i in result.issues)


async def test_bad_tool_arguments_are_reported_back_to_the_model(settings, files):
    llm = FakeLLM(tool_calls(("read_file", "{broken")), report(excerpts=[ref("notes.md", 1, 1)]))
    await gather_context("x", files, llm, settings)
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "JSON object" in tool_msg["content"]


async def test_too_many_parallel_calls_are_refused_but_answered(settings, files):
    calls = [("search_files", {"query": f"q{i}"}) for i in range(7)]
    llm = FakeLLM(tool_calls(*calls), report(excerpts=[ref("notes.md", 1, 1)]))
    await gather_context("x", files, llm, settings)
    tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 7  # every call id gets an answer
    assert sum("at most 5" in m["content"] for m in tool_msgs) == 2


async def test_whole_file_is_included_when_it_fits(settings, files):
    llm = FakeLLM(report(whole_files=["notes.md"]))
    result = await gather_context("summarize the notes", files, llm, settings)
    (e,) = result.context.excerpts
    # The trailing newline's empty last line is trimmed.
    assert (e.file, e.start_line, e.end_line, e.text) == ("notes.md", 1, 51, NOTES.rstrip("\n"))
    assert result.context.attach == []


async def test_whole_file_too_long_is_left_to_attach(files):
    settings = Settings(
        nvidia_api_key="nvapi-test", inline_file_chars=100, max_excerpt_chars=500, _env_file=None
    )
    llm = FakeLLM(report(excerpts=[ref("schema.sql", 2, 5)], whole_files=["schema.sql"]))
    result = await gather_context("review the whole schema", files, llm, settings)
    assert result.context.attach == ["schema.sql"]
    assert [e.start_line for e in result.context.excerpts] == [2]


async def test_empty_report_falls_back_to_file_starts(settings, files):
    result = await gather_context("x", files, FakeLLM(report(facts=["a fact"])), settings)
    assert result.context.facts == ["a fact"]
    assert result.context.excerpts


# --- building excerpts ----------------------------------------------------------------------


@pytest.fixture
def tools(files) -> FileTools:
    return FileTools(files)


def test_excerpts_respect_the_budget_in_priority_order(tools):
    lines = SCHEMA.split("\n")
    budget = sum(len(line) + 1 for line in lines[5:10]) + len(lines[1]) + 1
    excerpts, issues = build_excerpts(
        [ref("schema.sql", 6, 10), ref("schema.sql", 2, 5)], tools, budget
    )
    # The first range fits whole; only the first line of the second one fits.
    assert [(e.start_line, e.end_line) for e in excerpts] == [(2, 2), (6, 10)]
    assert "cut" in issues[0]


def test_bad_references_are_dropped_or_clamped(tools):
    excerpts, issues = build_excerpts(
        [
            ref("missing.txt", 1, 2),
            ref("schema.sql", 500, 600),
            {"file": "notes.md", "start_line": "two", "end_line": 3},
            "not a dict",
            ref("NOTES.MD", 51, 1),  # reversed, and past the end
        ],
        tools,
        10_000,
    )
    assert [(e.file, e.start_line, e.end_line) for e in excerpts] == [("notes.md", 1, 51)]
    assert len(issues) == 3


def test_blank_lines_at_the_ends_of_excerpts_are_trimmed():
    tools = FileTools([RefFile(name="a.txt", text="\n\nhello\n\nworld\n\n")])
    (e,) = build_excerpts([ref("a.txt", 1, 7)], tools, 1000)[0]
    assert (e.start_line, e.end_line, e.text) == (3, 5, "hello\n\nworld")


def test_blank_ranges_are_skipped():
    tools = FileTools([RefFile(name="a.txt", text="x\n\n\n\ny")])
    excerpts, _ = build_excerpts([ref("a.txt", 2, 4)], tools, 1000)
    assert excerpts == []
