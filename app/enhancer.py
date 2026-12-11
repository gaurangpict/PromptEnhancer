"""The enhancer: rough prompt + chosen options → one precise prompt.

The effects of the chosen options are fixed text, so the only open question is
how they are woven into the prompt:

- quick:   plain code appends them. Instant, free, always exact.
- rewrite: one LLM call writes a natural prompt. Code then checks that every
           effect made it in, and adds back any the model dropped, so the
           final prompt never silently loses a decision.
"""

import re
from dataclasses import dataclass, field

from app.config import Settings
from app.llm import LLMClient, LLMOutputError, Usage, complete_json
from app.prompts import writer_messages
from app.schemas import AppliedEffect, EnhanceRequest, EnhanceResponse, RawEnhanced

# Words too common to show whether an instruction made it into the prompt.
_STOPWORDS = frozenset(
    """a an and are as at be but by do does for from has have in into is it its
    not of on or so that the their them then there these this those to too use
    using was were when where which while who will with within without you your
    should would could must""".split()
)


@dataclass
class Enhanced:
    response: EnhanceResponse
    usage: Usage = field(default_factory=Usage)


def resolve(req: EnhanceRequest) -> tuple[list[AppliedEffect], list[str]]:
    """Pick one effect per decision: the user's answer, else the default.
    Decisions answered "Doesn't matter" add nothing and are listed as open."""
    applied: list[AppliedEffect] = []
    left_open: list[str] = []
    for d in req.decisions:
        if d.id in req.answers:
            choice = req.answers[d.id]
            if choice is None:
                left_open.append(d.question)
                continue
            source = "answer"
        else:
            choice, source = d.default, "default"
        option = d.options[choice]
        applied.append(
            AppliedEffect(
                id=d.id,
                question=d.question,
                label=option.label,
                effect=option.effect,
                source=source,  # type: ignore[arg-type]
            )
        )
    return applied, left_open


def assemble(prompt: str, effects: list[str], layout: str) -> str:
    """Quick mode: the prompt plus its instructions, no LLM involved."""
    if not effects:
        return prompt
    if layout == "sections":
        bullets = "\n".join(f"- {e}" for e in effects)
        return f"## Task\n{prompt}\n\n## Requirements\n{bullets}"
    if layout == "xml":
        bullets = "\n".join(f"- {e}" for e in effects)
        return f"<task>\n{prompt}\n</task>\n\n<requirements>\n{bullets}\n</requirements>"
    return f"{prompt}\n\n{' '.join(_sentence(e) for e in effects)}"


def append_missing(text: str, effects: list[str], layout: str) -> str:
    """Add instructions the writer model dropped, in the prompt's own layout."""
    if not effects:
        return text
    if layout == "xml":
        bullets = "\n".join(f"- {e}" for e in effects)
        if "</requirements>" in text:
            return text.replace("</requirements>", f"{bullets}\n</requirements>", 1)
        return f"{text}\n\n<requirements>\n{bullets}\n</requirements>"
    if layout == "sections":
        bullets = "\n".join(f"- {e}" for e in effects)
        return f"{text}\n\n## Also\n{bullets}"
    return f"{text}\n\n{' '.join(_sentence(e) for e in effects)}"


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text[-1:] in ".!?。！？" else f"{text}."


def _content_words(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    # A 5-letter prefix tolerates small changes like "words"/"word" or "mention"/"mentioning".
    return {w[:5] for w in words if len(w) > 2 and w not in _STOPWORDS}


def is_covered(effect: str, text: str, threshold: float = 0.6) -> bool:
    """Whether most of an effect's content words appear in the text.

    A cheap guard, not a judge: it catches an instruction that was dropped, not
    one that was reworded badly. Short effects with no content words pass.
    """
    wanted = _content_words(effect)
    if not wanted:
        return True
    have = _content_words(text)
    return len(wanted & have) / len(wanted) >= threshold


def _word_count(text: str) -> int:
    return len(text.split())


async def enhance(req: EnhanceRequest, llm: LLMClient, settings: Settings) -> Enhanced:
    applied, left_open = resolve(req)
    effects = [a.effect for a in applied]
    usage = Usage()
    restored: list[str] = []

    if req.mode == "quick":
        text = assemble(req.prompt, effects, req.layout)
    else:
        raw, usage = await complete_json(
            llm,
            writer_messages(req.prompt, effects, req.layout),
            RawEnhanced,
            model=settings.writer_model,
            temperature=0.3,
            max_tokens=2500,
        )
        text = raw.prompt.strip()
        if not text:
            raise LLMOutputError("The model returned an empty prompt. Please try again.")
        restored = [e for e in effects if not is_covered(e, text)]
        text = append_missing(text, restored, req.layout)

    return Enhanced(
        response=EnhanceResponse(
            enhanced=text,
            mode=req.mode,
            layout=req.layout,
            applied=applied,
            left_open=left_open,
            restored=restored,
            original_words=_word_count(req.prompt),
            enhanced_words=_word_count(text),
        ),
        usage=usage,
    )
