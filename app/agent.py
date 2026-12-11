"""The file agent: decides what in the user's reference files matters for the prompt.

Small files go to the model whole, with no extra call. Longer ones are read by a
tool-calling agent that searches and reads them, then reports facts and the line
ranges worth keeping. Code copies those lines from the file, so excerpts are
always verbatim. See docs/reference-files.md.
"""

from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.files import TOOL_SPECS, FileTools
from app.llm import (
    LLMClient,
    LLMError,
    Message,
    Usage,
    assistant_message,
    describe_error,
    parse_json_object,
)
from app.prompts import AGENT_REPORT_NOW, agent_messages
from app.schemas import AgentReport, Excerpt, FileContext, RefFile

MAX_FACTS = 8
MAX_FACT_CHARS = 300
MAX_CALLS_PER_STEP = 5
TOOL_RESULT_MAX_CHARS = 8_000
CHARS_PER_LINE_GUESS = 60  # turns the character budget into a line count for the model


@dataclass
class ContextResult:
    context: FileContext
    usage: Usage = field(default_factory=Usage)
    # What went wrong or had to be fixed. Useful in evals and for tuning.
    issues: list[str] = field(default_factory=list)
    # How the context was built: "inline", or the agent's tool calls.
    trace: list[str] = field(default_factory=list)


async def gather_context(
    prompt: str, files: list[RefFile], llm: LLMClient, settings: Settings
) -> ContextResult:
    if not files:
        return ContextResult(FileContext())
    tools = FileTools(files)
    total = sum(len(f.text) for f in files)
    if total <= settings.inline_file_chars:
        whole = [
            {"file": f.name, "start_line": 1, "end_line": len(tools.lines(f.name))} for f in files
        ]
        excerpts, _ = build_excerpts(whole, tools, budget=total + len(files))
        return ContextResult(FileContext(excerpts=excerpts), trace=["inline"])

    result = ContextResult(FileContext())
    try:
        report = await run_agent(prompt, tools, llm, settings, result)
    except LLMError as e:
        report = None
        result.issues.append(f"agent: failed ({type(e).__name__})")
    if report is None:
        result.issues.append("agent: no usable report, using the start of each file")
        result.context = head_context(tools, settings.max_excerpt_chars)
        return result

    result.context, more = report_to_context(report, tools, settings.max_excerpt_chars)
    result.issues += more
    return result


async def run_agent(
    prompt: str, tools: FileTools, llm: LLMClient, settings: Settings, result: ContextResult
) -> AgentReport | None:
    """The tool loop. The last step allows no tools, so the agent must report.
    Usage, issues and the trace are recorded on `result`."""
    steps = settings.agent_max_steps
    messages: list[Message] = agent_messages(
        prompt,
        tools.files,
        max_lines=settings.max_excerpt_chars // CHARS_PER_LINE_GUESS,
        tool_steps=steps - 1,
    )
    for step in range(steps):
        final = step == steps - 1
        if final and step > 0 and messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": AGENT_REPORT_NOW})
        resp = await llm.chat(
            messages,
            model=settings.agent_model,
            temperature=0.1,
            max_tokens=1500,
            tools=TOOL_SPECS,
            tool_choice="none" if final else "auto",
        )
        result.usage.add(resp.usage)

        if resp.tool_calls and not final:
            messages.append(assistant_message(resp))
            for i, call in enumerate(resp.tool_calls):
                if i < MAX_CALLS_PER_STEP:
                    output = tools.run(call.name, call.arguments)
                    result.trace.append(f"{call.name} {call.arguments[:100]}")
                else:
                    output = f"Error: at most {MAX_CALLS_PER_STEP} tool calls at once."
                if len(output) > TOOL_RESULT_MAX_CHARS:
                    output = output[:TOOL_RESULT_MAX_CHARS] + "\n… cut; read fewer lines."
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            continue

        try:
            return AgentReport.model_validate(parse_json_object(resp.text))
        except (ValueError, ValidationError) as e:
            result.issues.append(f"agent: unusable report ({describe_error(e)})")
            messages += [
                {"role": "assistant", "content": resp.text},
                {
                    "role": "user",
                    "content": f"Your reply was not a valid report ({describe_error(e)}). "
                    "Reply with only the JSON object.",
                },
            ]
    return None


# --- Turning line ranges into excerpts ------------------------------------------------


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_excerpts(
    refs: list[dict[str, Any]], tools: FileTools, budget: int
) -> tuple[list[Excerpt], list[str]]:
    """Copy the referenced lines from the files, most important range first,
    until the character budget is spent. Overlapping ranges are merged."""
    issues: list[str] = []
    chosen: dict[str, set[int]] = {}
    spent = 0
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        name = tools.find(str(ref.get("file") or ""))
        start, end = _as_int(ref.get("start_line")), _as_int(ref.get("end_line"))
        if name is None or start is None or end is None:
            issues.append(f"excerpt dropped: {str(ref)[:80]}")
            continue
        lines = tools.lines(name)
        start, end = max(1, min(start, end)), min(len(lines), max(start, end))
        if start > len(lines):
            issues.append(f"excerpt dropped: {name} has no line {start}")
            continue
        taken = chosen.setdefault(name, set())
        for i in range(start, end + 1):
            if i in taken:
                continue
            cost = len(lines[i - 1]) + 1
            if spent + cost > budget:
                issues.append(f"excerpts cut at {budget} characters")
                return _runs(chosen, tools), issues
            taken.add(i)
            spent += cost
    return _runs(chosen, tools), issues


def _runs(chosen: dict[str, set[int]], tools: FileTools) -> list[Excerpt]:
    """Group chosen line numbers into contiguous excerpts, in file order."""
    excerpts = []
    for f in tools.files:
        numbers = sorted(chosen.get(f.name, ()))
        lines = tools.lines(f.name)
        run: list[int] = []
        for n in [*numbers, None]:
            if run and (n is None or n != run[-1] + 1):
                # Blank lines at either end add nothing.
                while run and not lines[run[0] - 1].strip():
                    run.pop(0)
                while run and not lines[run[-1] - 1].strip():
                    run.pop()
                if run:
                    text = "\n".join(lines[run[0] - 1 : run[-1]])
                    excerpts.append(
                        Excerpt(file=f.name, start_line=run[0], end_line=run[-1], text=text)
                    )
                run = []
            if n is not None:
                run.append(n)
    return excerpts


def head_context(tools: FileTools, budget: int) -> FileContext:
    """Fallback when the agent can't help: the start of each file, budget shared."""
    share = budget // max(1, len(tools.files))
    excerpts: list[Excerpt] = []
    for f in tools.files:
        whole = [{"file": f.name, "start_line": 1, "end_line": len(tools.lines(f.name))}]
        excerpts += build_excerpts(whole, tools, share)[0]
    return FileContext(excerpts=excerpts)


def report_to_context(
    report: AgentReport, tools: FileTools, budget: int
) -> tuple[FileContext, list[str]]:
    issues: list[str] = []
    facts = [f.strip()[:MAX_FACT_CHARS] for f in report.facts if isinstance(f, str) and f.strip()]
    facts = facts[:MAX_FACTS]

    # Files needed in full come first if they fit; otherwise the user attaches them.
    refs: list[dict[str, Any]] = []
    attach: list[str] = []
    room = budget
    for wanted in dict.fromkeys(report.whole_files):
        name = tools.find(str(wanted))
        if name is None:
            continue
        size = sum(len(line) + 1 for line in tools.lines(name))
        if size <= room:
            refs.append({"file": name, "start_line": 1, "end_line": len(tools.lines(name))})
            room -= size
        else:
            attach.append(name)
    refs += report.excerpts

    excerpts, more = build_excerpts(refs, tools, budget)
    issues += more
    if not excerpts and not attach:
        issues.append("agent: no excerpts, using the start of each file")
        excerpts = head_context(tools, budget).excerpts
    return FileContext(facts=facts, excerpts=excerpts, attach=attach), issues
