"""The enhancer: the user's prompt + their decisions → one precise prompt.

One LLM call writes the prompt. Code checks what it can check reliably and asks
once more if something is wrong; if the rewrite still can't be trusted, the
user's prompt plus the chosen instructions is returned as is, so no decision is
ever lost. File excerpts are appended by code, verbatim.
See docs/enhance-design.md.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from app.agent import gather_context
from app.config import Settings
from app.llm import LLMClient, Message, Usage
from app.prompts import enhance_messages
from app.schemas import Answer, EnhanceResponse, Excerpt, FileContext, RefFile

REFERENCE_HEADING = "Reference material"
# A blank to fill in, like [start date] or [नाम]. Not code (arr[i], d["key"]),
# which follows a name, and not a Markdown link ([text](url)).
PLACEHOLDER = re.compile(r"(?<![\w\]\)])\[[^\[\]\n]{1,40}\](?!\()")
# A prompt this much longer than everything it is built from is probably an
# answer to the prompt, or has the file excerpts copied in.
MAX_GROWTH = 2.0
GROWTH_SLACK_CHARS = 400


@dataclass
class Enhancement:
    prompt: str  # the final prompt, reference material included
    body: str  # the prompt without the appended reference material
    method: Literal["rewrite", "template"]
    attach: list[str] = field(default_factory=list)
    # What the code checks found, and what the file agent had to fix.
    issues: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    context: FileContext | None = None

    def to_response(self) -> EnhanceResponse:
        return EnhanceResponse(prompt=self.prompt, method=self.method, attach=self.attach)


async def enhance(
    prompt: str,
    answers: list[Answer],
    llm: LLMClient,
    settings: Settings,
    *,
    context: FileContext | None = None,
    files: list[RefFile] | None = None,
    include_excerpts: bool = True,
) -> Enhancement:
    usage = Usage()
    issues: list[str] = []
    if context is None and files:
        found = await gather_context(prompt, files, llm, settings)
        context = found.context
        usage.add(found.usage)
        issues += found.issues

    chosen = [a for a in answers if a.effect]
    left_open = [a for a in answers if not a.effect]
    messages = enhance_messages(
        prompt, chosen, left_open, context, excerpts_appended=include_excerpts
    )

    body = await _rewrite(messages, prompt, chosen, context, llm, settings, usage, issues)
    method: Literal["rewrite", "template"] = "rewrite"
    if body is None:
        body = build_template(prompt, chosen, context.attach if context else [])
        method = "template"

    final = body
    attach: list[str] = list(context.attach) if context else []
    if context and context.excerpts:
        if include_excerpts:
            final = body + "\n\n" + render_reference(context.excerpts)
        else:
            attach = list(dict.fromkeys([*(e.file for e in context.excerpts), *attach]))
    return Enhancement(
        prompt=final,
        body=body,
        method=method,
        attach=attach,
        issues=issues,
        usage=usage,
        context=context,
    )


async def _rewrite(
    messages: list[Message],
    prompt: str,
    chosen: list[Answer],
    context: FileContext | None,
    llm: LLMClient,
    settings: Settings,
    usage: Usage,
    issues: list[str],
    retries: int = 1,
) -> str | None:
    """The model's prompt, or None if it still fails the checks after retrying."""
    history = list(messages)
    for _ in range(retries + 1):
        resp = await llm.chat(
            history, model=settings.enhance_model, temperature=0.3, max_tokens=1500
        )
        usage.add(resp.usage)
        text = extract_tagged(resp.text, "enhanced_prompt")
        problems = check_rewrite(text, prompt, chosen, context)
        if not problems:
            return text
        issues += [f"rewrite: {p}" for p in problems]
        history = [
            *messages,
            {"role": "assistant", "content": resp.text},
            {
                "role": "user",
                "content": "Your prompt has problems: "
                + "; ".join(problems)
                + ". Reply again with only the corrected prompt inside <enhanced_prompt> tags.",
            },
        ]
    issues.append("rewrite: unusable, used the template")
    return None


# --- Checks -------------------------------------------------------------------------


def placeholders(text: str) -> list[str]:
    return list(dict.fromkeys(PLACEHOLDER.findall(text)))


def check_rewrite(
    text: str, prompt: str, chosen: list[Answer], context: FileContext | None
) -> list[str]:
    """What code can check reliably. Whether every instruction made it in, with
    its meaning intact, is judged in the evals (evals/run_enhance.py)."""
    if not text.strip():
        return ["it is empty"]
    problems = []
    lowered = text.lower()
    sources = [prompt, *(a.effect or "" for a in chosen)]
    missing = [p for p in placeholders("\n".join(sources)) if p.lower() not in lowered]
    if missing:
        problems.append(f"it drops the placeholders {', '.join(missing)}; keep them exactly")
    budget = sum(len(s) for s in sources) + (sum(len(f) for f in context.facts) if context else 0)
    if len(text) > MAX_GROWTH * budget + GROWTH_SLACK_CHARS:
        problems.append(
            "it is far longer than the request and instructions; write only the prompt, "
            "do not answer it or copy file excerpts into it"
        )
    return problems


# --- Building the output ---------------------------------------------------------------

_PREAMBLE = re.compile(r"^(here|sure|below)\b[^\n]*:\s*\n", re.IGNORECASE)
_FENCED = re.compile(r"^```[\w-]*\n(.*?)\n?```$", re.DOTALL)


def extract_tagged(text: str, tag: str) -> str:
    """The text inside <tag>…</tag>. Tolerates a missing closing tag, and a
    missing tag altogether (then drops a 'Here is…:' line and code fences)."""
    m = re.search(rf"<{tag}>(.*?)(?:</{tag}>|$)", text, re.DOTALL)
    body = m.group(1).strip() if m else _PREAMBLE.sub("", text.strip(), count=1).strip()
    fenced = _FENCED.match(body)
    return fenced.group(1).strip() if fenced else body


def build_template(prompt: str, chosen: list[Answer], attach: list[str]) -> str:
    """The fallback: the user's prompt as written, plus each chosen instruction."""
    bullets = [f"- {a.question} {a.effect}" if a.custom else f"- {a.effect}" for a in chosen]
    if attach:
        bullets.append(f"- Use the attached files: {', '.join(attach)}.")
    return prompt if not bullets else prompt + "\n\n" + "\n".join(bullets)


def _fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`{3,}", text)), default=2)
    return "`" * (longest + 1)


def render_reference(excerpts: list[Excerpt]) -> str:
    parts = [f"{REFERENCE_HEADING}:"]
    for e in excerpts:
        fence = _fence(e.text)
        parts.append(f"{e.file} (lines {e.start_line}-{e.end_line}):\n{fence}\n{e.text}\n{fence}")
    return "\n\n".join(parts)
