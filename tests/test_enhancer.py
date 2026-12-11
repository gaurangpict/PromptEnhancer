import pytest

from app import prompts
from app.config import Settings
from app.enhancer import (
    REFERENCE_HEADING,
    build_template,
    check_rewrite,
    enhance,
    extract_tagged,
    placeholders,
    render_reference,
)
from app.llm import LLMRateLimitError
from app.schemas import Answer, Excerpt, FileContext, RefFile
from tests.fakes import FakeLLM, tool_calls

PROMPT = "write an email to my boss about leave"


@pytest.fixture
def settings() -> Settings:
    return Settings(nvidia_api_key="nvapi-test", _env_file=None)


def answers() -> list[Answer]:
    return [
        Answer(
            id="leave_type",
            question="Planned leave (vacation) or sudden (sick or emergency)?",
            effect="Write it as a short-notice message about unplanned leave due to illness.",
        ),
        Answer(
            id="dates",
            question="Leave [date] blanks for you to fill in?",
            effect="Use placeholders like [start date] and [end date] for the leave dates.",
        ),
        Answer(id="handover", question="Mention who covers your work while you're away?"),
    ]


GOOD = """<enhanced_prompt>
Write a short email to my boss saying I need unplanned leave due to illness.

- Use the placeholders [start date] and [end date] for the leave dates.
</enhanced_prompt>"""


# --- the rewrite --------------------------------------------------------------------------


async def test_rewrite_is_used_when_it_passes_the_checks(settings):
    llm = FakeLLM(GOOD)
    result = await enhance(PROMPT, answers(), llm, settings)

    assert result.method == "rewrite"
    assert result.prompt.startswith("Write a short email to my boss")
    assert "<enhanced_prompt>" not in result.prompt
    assert result.issues == []
    assert result.usage.calls == 1

    call = llm.calls[0]
    assert call["model"] == settings.enhance_model
    user = call["messages"][-1]["content"]
    assert f"<user_prompt>\n{PROMPT}\n</user_prompt>" in user
    assert "→ Use placeholders like [start date]" in user
    # "Doesn't matter" goes to <left_open>, never to <instructions>.
    assert "<left_open>\n- Mention who covers your work while you're away?\n</left_open>" in user
    assert "<reference_files>" not in user


async def test_dropped_placeholder_is_retried_with_the_reason(settings):
    llm = FakeLLM("<enhanced_prompt>Write an email asking for sick leave.</enhanced_prompt>", GOOD)
    result = await enhance(PROMPT, answers(), llm, settings)

    assert result.method == "rewrite"
    retry = llm.calls[1]["messages"]
    assert retry[-2]["role"] == "assistant"
    assert "[start date], [end date]" in retry[-1]["content"]
    assert any("placeholders" in i for i in result.issues)


async def test_rewrite_that_keeps_failing_falls_back_to_the_template(settings):
    llm = FakeLLM("", "<enhanced_prompt>  </enhanced_prompt>")
    result = await enhance(PROMPT, answers(), llm, settings)

    assert result.method == "template"
    assert result.prompt == (
        f"{PROMPT}\n\n"
        "- Write it as a short-notice message about unplanned leave due to illness.\n"
        "- Use placeholders like [start date] and [end date] for the leave dates."
    )
    assert "rewrite: unusable, used the template" in result.issues


async def test_answering_the_prompt_instead_is_caught(settings):
    essay = (
        "<enhanced_prompt>Dear boss, " + "I am writing to you today. " * 60 + "</enhanced_prompt>"
    )
    llm = FakeLLM(essay, GOOD)
    result = await enhance(PROMPT, answers(), llm, settings)
    assert result.method == "rewrite"
    assert "do not answer it" in llm.calls[1]["messages"][-1]["content"]


async def test_custom_answers_are_marked_as_the_users_words(settings):
    custom = Answer(id="dialect", question="Which SQL dialect?", effect="postgres 16", custom=True)
    llm = FakeLLM("<enhanced_prompt>Write a PostgreSQL 16 query.</enhanced_prompt>")
    await enhance("sql query to get top customers", [custom], llm, settings)
    assert (
        "- Which SQL dialect? → (their own words) postgres 16"
        in llm.calls[0]["messages"][-1]["content"]
    )


async def test_llm_errors_are_not_hidden(settings):
    with pytest.raises(LLMRateLimitError):
        await enhance(PROMPT, answers(), FakeLLM(LLMRateLimitError("slow")), settings)


# --- reference files ------------------------------------------------------------------------

CONTEXT = FileContext(
    facts=["sales.csv: columns date, region, revenue"],
    excerpts=[
        Excerpt(file="sales.csv", start_line=1, end_line=2, text="date,region,revenue\n1,EU,5")
    ],
)


async def test_excerpts_are_appended_verbatim(settings):
    llm = FakeLLM(
        "<enhanced_prompt>Find the top region in the attached sales.csv.</enhanced_prompt>"
    )
    result = await enhance("analyze my sales", [], llm, settings, context=CONTEXT)

    assert result.body == "Find the top region in the attached sales.csv."
    assert result.prompt == (
        "Find the top region in the attached sales.csv.\n\n"
        f"{REFERENCE_HEADING}:\n\n"
        "sales.csv (lines 1-2):\n```\ndate,region,revenue\n1,EU,5\n```"
    )
    assert result.attach == []
    user = llm.calls[0]["messages"][-1]["content"]
    assert "sales.csv: columns date, region, revenue" in user
    assert "added after your prompt automatically" in user


async def test_without_excerpts_the_user_attaches_the_files(settings):
    llm = FakeLLM(
        "<enhanced_prompt>Find the top region in the attached sales.csv.</enhanced_prompt>"
    )
    result = await enhance(
        "analyze my sales", [], llm, settings, context=CONTEXT, include_excerpts=False
    )
    assert REFERENCE_HEADING not in result.prompt
    assert result.attach == ["sales.csv"]
    assert "will attach these files" in llm.calls[0]["messages"][-1]["content"]


async def test_files_without_context_are_read_here(settings):
    settings.inline_file_chars = 10
    files = [RefFile(name="notes.txt", text="Budget is 2000 EUR.\n" * 5)]
    llm = FakeLLM(
        tool_calls(("search_files", {"query": "budget"})),
        {"facts": ["notes.txt: budget 2000 EUR"], "excerpts": [], "whole_files": []},
        "<enhanced_prompt>Plan a trip with a budget of 2000 EUR.</enhanced_prompt>",
    )
    result = await enhance("plan a trip", [], llm, settings, files=files)
    assert result.context.facts == ["notes.txt: budget 2000 EUR"]
    assert result.usage.calls == 3
    assert result.method == "rewrite"


async def test_files_to_attach_are_reported(settings):
    context = FileContext(facts=["report.pdf: Q3 board report"], attach=["report.pdf"])
    llm = FakeLLM("<enhanced_prompt>Summarize the attached report.pdf.</enhanced_prompt>")
    result = await enhance("summarize my report", [], llm, settings, context=context)
    assert result.attach == ["report.pdf"]
    assert "the user will attach them: report.pdf" in llm.calls[0]["messages"][-1]["content"]


def test_template_mentions_files_to_attach():
    assert build_template("summarize", [], ["report.pdf"]) == (
        "summarize\n\n- Use the attached files: report.pdf."
    )


def test_reference_fence_is_longer_than_any_fence_inside():
    text = "```python\nprint(1)\n```"
    out = render_reference([Excerpt(file="a.md", start_line=1, end_line=3, text=text)])
    assert f"````\n{text}\n````" in out


# --- helpers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "<enhanced_prompt>\nWrite X.\n</enhanced_prompt>",
        "Sure! <enhanced_prompt>Write X.</enhanced_prompt> Hope it helps.",
        "<enhanced_prompt>Write X.",  # cut off before the closing tag
        "Here is the improved prompt:\nWrite X.",
        "```\nWrite X.\n```",
        "<enhanced_prompt>\n```text\nWrite X.\n```\n</enhanced_prompt>",
    ],
)
def test_extract_tagged_tolerates_messy_replies(reply):
    assert extract_tagged(reply, "enhanced_prompt") == "Write X."


def test_template_keeps_the_question_for_custom_answers():
    custom = Answer(id="n", question="How many customers?", effect="50", custom=True)
    assert (
        build_template("top customers", [custom], []) == "top customers\n\n- How many customers? 50"
    )


def test_template_without_answers_is_the_prompt():
    assert build_template("hello", [], []) == "hello"


def test_placeholders_in_the_users_prompt_must_survive_too():
    problems = check_rewrite("Write to Sam.", "Write to [name].", [], None)
    assert "[name]" in problems[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dear [name], see you on [start date].", ["[name]", "[start date]"]),
        ("[Company] is hiring", ["[Company]"]),
        ("दोस्त के नाम के लिए [नाम] लिखो।", ["[नाम]"]),
        ("why does arr[i] fail? and d['key'] or f(x)[0]?", []),
        ("see [the docs](https://example.com)", []),
    ],
)
def test_what_counts_as_a_placeholder(text, expected):
    assert placeholders(text) == expected


def test_placeholders_are_found_once_each():
    assert placeholders("[a] and [b], then [a] again; [] and [x\ny] are not") == ["[a]", "[b]"]


# --- the example we show the model must pass our own checks -----------------------------------


def test_enhance_example_passes_the_checks():
    lines = [
        line.split(" → ", 1)
        for line in prompts._ENHANCE_EXAMPLE_IN.split("<instructions>\n")[1]
        .split("\n</instructions>")[0]
        .splitlines()
    ]
    chosen = [Answer(id=f"a{i}", question=q[2:], effect=e) for i, (q, e) in enumerate(lines)]
    out = extract_tagged(prompts._ENHANCE_EXAMPLE_OUT, "enhanced_prompt")
    assert check_rewrite(out, "write an email to my boss about leave", chosen, None) == []
    # The left-open decision must not show up in the example's output.
    assert "cover" not in out.lower()


def test_enhance_example_uses_the_real_no_filler_effect():
    from app.analyzer import NO_FILLER

    assert NO_FILLER.question in prompts._ENHANCE_EXAMPLE_IN
    assert NO_FILLER.options[0].effect in prompts._ENHANCE_EXAMPLE_IN
