"""Checks that the eval runners work end to end, using fakes (no quota used)."""

from app.config import Settings
from app.schemas import Answer
from evals import run_enhance
from evals.common import FILES
from evals.run_questions import load_cases, run_case, summarize
from tests.fakes import FakeLLM, analysis, gap


def test_dataset_is_well_formed():
    cases = load_cases()
    assert len(cases) >= 15
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        low, high = c["expect"]["questions"]
        assert 0 <= low <= high <= 5, c["id"]
        assert isinstance(c["expect"]["gaps"], list)
        assert isinstance(c["expect"]["stated"], list)
        for name in c.get("files", []):
            assert (FILES / name).is_file(), name


def test_file_cases_cover_both_paths():
    """One case needs the agent (long file), one is sent whole (short file)."""
    settings = Settings(_env_file=None)
    sizes = [
        sum(len((FILES / n).read_text()) for n in c["files"]) for c in load_cases() if "files" in c
    ]
    assert any(s > settings.inline_file_chars for s in sizes)
    assert any(s <= settings.inline_file_chars for s in sizes)


def test_enhance_dataset_is_well_formed():
    cases = run_enhance.load_cases()
    assert len(cases) >= 10
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        answers = [Answer.model_validate(a) for a in c["answers"]]
        assert len({a.id for a in answers}) == len(answers), c["id"]
        assert isinstance(c["stated"], list)
        for name in c.get("files", []):
            assert (FILES / name).is_file(), name
    # The set must exercise the hard parts.
    all_answers = [a for c in cases for a in c["answers"]]
    assert any(a.get("custom") for a in all_answers)
    assert any(a["effect"] is None for a in all_answers)
    assert any(all(a["effect"] is None for a in c["answers"]) for c in cases)


async def test_run_case_and_summary():
    settings = Settings(nvidia_api_key="nvapi-test", _env_file=None)
    case = {
        "id": "email-leave",
        "prompt": "write an email to my boss about leave",
        "expect": {"questions": [1, 3], "gaps": ["type of leave", "tone"], "stated": ["boss"]},
    }
    llm = FakeLLM(
        analysis(gap("leave_type", 5, 2, question="Planned leave or sick day?", kind="either"))
    )
    judge = FakeLLM(
        {
            "gaps": [
                {"gap": "type of leave", "covered_by": "question"},
                {"gap": "tone", "covered_by": "missing"},
            ],
            "stated": [{"fact": "boss", "asked_again": False}],
            "questions": [
                {
                    "id": "leave_type",
                    "one_idea": True,
                    "neutral": True,
                    "specific": True,
                    "same_language": True,
                }
            ],
        }
    )

    row = await run_case(case, llm, judge, settings)
    assert row["count_ok"] is True
    assert row["coverage"] == 0.5
    assert row["missing"] == ["tone"]
    assert row["rules_ok"] == 1.0
    assert judge.calls[0]["model"] == settings.judge_model

    summary = summarize([row, {"id": "broken", "error": "rate limit"}])
    assert summary["errors"] == 1
    assert summary["gap_coverage"] == 0.5


async def test_enhance_run_case_and_summary():
    settings = Settings(nvidia_api_key="nvapi-test", _env_file=None)
    case = {
        "id": "email",
        "prompt": "write an email to my boss about leave",
        "answers": [
            {"id": "tone", "question": "Casual?", "effect": "Use a formal tone."},
            {"id": "cc", "question": "CC the team?", "effect": None},
        ],
        "stated": ["it is an email"],
    }
    llm = FakeLLM("<enhanced_prompt>Write a formal email to my boss about leave.</enhanced_prompt>")
    judge = FakeLLM(
        {
            "instructions": [{"id": "tone", "present": True}],
            "left_open": [{"id": "cc", "constrained": True}],
            "stated": [{"fact": "it is an email", "kept": True}],
            "answered": False,
            "invented": ["mentions a return date"],
            "same_language": True,
        }
    )
    row = await run_enhance.run_case(case, llm, judge, settings)
    assert row["method"] == "rewrite"
    assert row["instruction_coverage"] == 1.0
    assert row["open_respected"] == 0.0
    assert row["constrained"] == ["cc"]
    assert row["facts_kept"] == 1.0
    assert judge.calls[0]["model"] == settings.judge_model
    assert "Write a formal email" in judge.calls[0]["messages"][-1]["content"]

    summary = run_enhance.summarize([row, {"id": "broken", "error": "rate limit"}])
    assert summary["errors"] == 1
    assert summary["rewrite_rate"] == 1.0
    assert summary["invented_items"] == 1


async def test_question_case_with_files_reads_them():
    settings = Settings(nvidia_api_key="nvapi-test", _env_file=None)
    case = {
        "id": "resume",
        "prompt": "improve my resume",
        "files": ["resume.txt"],
        "expect": {"questions": [1, 3], "gaps": [], "stated": []},
    }
    llm = FakeLLM(analysis(gap("role", 5, 2, question="Which role?")))
    judge = FakeLLM({"gaps": [], "stated": [], "questions": []})
    row = await run_case(case, llm, judge, settings)
    assert row["file_trace"] == ["inline"]
    assert "PRIYA SHARMA" in llm.calls[0]["messages"][-1]["content"]
    assert "resume.txt" in judge.calls[0]["messages"][-1]["content"]
