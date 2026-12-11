"""Evaluate the prompt enhancer on evals/enhance.jsonl.

    python -m evals.run_enhance --tag baseline
    python -m evals.run_enhance --tag baseline --only email-leave,all-open

Each case gives a prompt and the user's answers directly (as the web page would
send them), so this measures the enhancer alone, independent of the question
engine. Needs NVIDIA_API_KEY; about 2 LLM calls per case (rewrite + judge), so
a full run uses ~25 calls of the free quota. Results go to
evals/results/enhance-<tag>.json.

What is measured (see docs/enhance-design.md):
- code: how often the model's rewrite passed the checks ("rewrite_rate"; the
  rest fell back to the template), length of the final prompt, check issues
- LLM judge: every chosen instruction is in the prompt with its meaning; nothing
  is said about what the user left open; the prompt's own facts are kept; the
  output is a prompt and does not carry out the task; nothing is invented; the
  prompt is in the user's language
"""

import argparse
import asyncio
import json
import time
from typing import Any

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.enhancer import Enhancement, enhance
from app.llm import LLMClient, LLMError, NIMClient, complete_json
from app.schemas import Answer
from evals.common import HERE, fmt, load_files, load_jsonl, mean, save_results

DATASET = HERE / "enhance.jsonl"


# --- Judge ------------------------------------------------------------------------


class InstructionVerdict(BaseModel):
    id: str
    present: bool


class OpenVerdict(BaseModel):
    id: str
    constrained: bool


class FactVerdict(BaseModel):
    fact: str
    kept: bool


class EnhanceJudgeResult(BaseModel):
    instructions: list[InstructionVerdict]
    left_open: list[OpenVerdict]
    stated: list[FactVerdict]
    answered: bool
    invented: list[str]
    same_language: bool


JUDGE_SYSTEM = """You grade a tool that rewrites a user's rough prompt for an AI assistant into a precise prompt, using decisions the user made. The tool must only write the prompt, never carry it out. Be strict and literal. Return only one JSON object, with no text before or after it."""


def judge_messages(case: dict[str, Any], result: Enhancement) -> list[dict[str, str]]:
    answers = [Answer.model_validate(a) for a in case["answers"]]
    chosen = [
        {"id": a.id, "question": a.question, "instruction": a.effect} for a in answers if a.effect
    ]
    left_open = [{"id": a.id, "question": a.question} for a in answers if not a.effect]
    files = case.get("files", [])
    attached = f"\n\nThe user attached these files: {', '.join(files)}" if files else ""
    user = f"""<user_prompt>
{case["prompt"]}
</user_prompt>{attached}

<chosen_instructions>
{json.dumps(chosen, ensure_ascii=False, indent=1)}
</chosen_instructions>

<left_open>
{json.dumps(left_open, ensure_ascii=False, indent=1)}
</left_open>

<stated_facts>
{json.dumps(case["stated"], ensure_ascii=False)}
</stated_facts>

<enhanced_prompt>
{result.body}
</enhanced_prompt>

Grade the enhanced prompt:
1. For each chosen instruction: is it in the enhanced prompt with the same meaning (it may be reworded or merged with others)? Some instructions are the user's own short answers to the question; count those as present when the prompt states the same thing.
2. For each left-open question: does the enhanced prompt add any instruction that settles it? It should not.
3. For each stated fact: is it kept in the enhanced prompt?
4. answered: does the output carry out the task (for example, contain the email, poem, code or summary itself) instead of only asking for it?
5. invented: list every requirement or fact in the enhanced prompt that comes from neither the user's prompt nor the chosen instructions. Referring to attached files by name, and generic phrasing, do not count. Empty list if none.
6. same_language: is the enhanced prompt in the same language as the user's prompt?

Return JSON in this shape, one entry per chosen instruction, left-open question and stated fact, in the given order:
{{"instructions": [{{"id": "...", "present": true}}], "left_open": [{{"id": "...", "constrained": false}}], "stated": [{{"fact": "...", "kept": true}}], "answered": false, "invented": [], "same_language": true}}"""
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


# --- Running ------------------------------------------------------------------------


def load_cases(only: set[str] | None = None) -> list[dict[str, Any]]:
    return load_jsonl(DATASET, only)


async def run_case(
    case: dict[str, Any], llm: LLMClient, judge: LLMClient, settings: Settings
) -> dict[str, Any]:
    row: dict[str, Any] = {"id": case["id"]}
    answers = [Answer.model_validate(a) for a in case["answers"]]
    start = time.perf_counter()
    try:
        result = await enhance(
            case["prompt"], answers, llm, settings, files=load_files(case.get("files", []))
        )
    except LLMError as e:
        return {**row, "error": str(e)}
    row.update(
        seconds=round(time.perf_counter() - start, 2),
        method=result.method,
        prompt=result.body,
        words=len(result.body.split()),
        issues=result.issues,
        attach=result.attach,
        tokens=result.usage.prompt_tokens + result.usage.completion_tokens,
    )

    try:
        verdict, _ = await complete_json(
            judge,
            judge_messages(case, result),
            EnhanceJudgeResult,
            model=settings.judge_model,
            temperature=0.0,
            max_tokens=1500,
        )
    except LLMError as e:
        return {**row, "judge_error": str(e)}

    n_chosen = sum(1 for a in answers if a.effect)
    n_open = len(answers) - n_chosen
    present = sum(v.present for v in verdict.instructions[:n_chosen])
    constrained = sum(v.constrained for v in verdict.left_open[:n_open])
    kept = sum(v.kept for v in verdict.stated[: len(case["stated"])])
    row.update(
        instruction_coverage=round(present / n_chosen, 2) if n_chosen else None,
        missing=[v.id for v in verdict.instructions if not v.present],
        open_respected=round(1 - constrained / n_open, 2) if n_open else None,
        constrained=[v.id for v in verdict.left_open if v.constrained],
        facts_kept=round(kept / len(case["stated"]), 2) if case["stated"] else None,
        answered=verdict.answered,
        invented=verdict.invented,
        same_language=verdict.same_language,
    )
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if "error" not in r]
    judged = [r for r in ok if "judge_error" not in r]
    return {
        "cases": len(rows),
        "errors": len(rows) - len(ok),
        "judge_errors": len(ok) - len(judged),
        "rewrite_rate": mean([float(r["method"] == "rewrite") for r in ok]),
        "instruction_coverage": mean([r["instruction_coverage"] for r in judged]),
        "open_respected": mean([r["open_respected"] for r in judged]),
        "facts_kept": mean([r["facts_kept"] for r in judged]),
        "answered_instead": sum(r["answered"] for r in judged),
        "invented_items": sum(len(r["invented"]) for r in judged),
        "same_language": mean([float(r["same_language"]) for r in judged]),
        "avg_words": mean([r["words"] for r in ok]),
        "code_check_issues": sum(len(r["issues"]) for r in ok),
        "avg_seconds": mean([r["seconds"] for r in ok]),
        "total_tokens": sum(r["tokens"] for r in ok),
    }


def print_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    print(f"{'case':<22}{'method':>9}{'words':>7}{'instr':>7}{'open':>6}{'facts':>7}{'answd':>7}")
    for r in rows:
        if "error" in r:
            print(f"{r['id']:<22} ERROR: {r['error']}")
            continue
        print(
            f"{r['id']:<22}{r['method']:>9}{r['words']:>7}"
            f"{fmt(r.get('instruction_coverage')):>7}{fmt(r.get('open_respected')):>6}"
            f"{fmt(r.get('facts_kept')):>7}{fmt(r.get('answered')):>7}"
        )
    print()
    for key, value in summary.items():
        print(f"  {key:<24} {fmt(value)}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", required=True, help="name for this run, e.g. baseline")
    parser.add_argument("--only", help="comma-separated case ids")
    args = parser.parse_args()

    settings = get_settings()
    client = NIMClient(settings)
    cases = load_cases(set(args.only.split(",")) if args.only else None)

    rows = []
    for case in cases:  # one at a time, to stay inside the free rate limit
        print(f"running {case['id']}...", flush=True)
        rows.append(await run_case(case, client, client, settings))

    summary = summarize(rows)
    print_report(rows, summary)
    fields = {"enhance_model", "agent_model", "judge_model"}
    out = save_results(args.tag, settings, fields, summary, rows, prefix="enhance-")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    asyncio.run(main())
