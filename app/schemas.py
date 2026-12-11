"""Data shapes: what the model returns, and what the API returns."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TaskType = Literal["code", "writing", "analysis", "learning", "other"]
Kind = Literal["yesno", "either", "choice"]

# How many options each question kind must have (see docs/question-design.md).
OPTION_COUNTS: dict[str, tuple[int, int]] = {"yesno": (2, 2), "either": (2, 2), "choice": (3, 4)}


class Option(BaseModel):
    label: str = Field(min_length=1, max_length=60)
    # The exact instruction added to the final prompt when this option is chosen.
    effect: str = Field(min_length=1, max_length=300)

    @field_validator("label", "effect", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v


class Decision(BaseModel):
    """One gap in the user's prompt, written as a question with options.

    Asked decisions are answered by the user; assumed ones use `default` and
    are shown so the user can flip them.
    """

    id: str = Field(min_length=1, max_length=40)
    dimension: str = "other"
    impact: int = Field(ge=1, le=5)
    confidence: int = Field(ge=1, le=5)
    question: str = Field(min_length=1, max_length=200)
    kind: Kind
    options: list[Option]
    default: int = 0

    @field_validator("question", "dimension", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _check_options(self) -> "Decision":
        low, high = OPTION_COUNTS[self.kind]
        if not low <= len(self.options) <= high:
            expected = str(low) if low == high else f"{low}-{high}"
            raise ValueError(f"'{self.kind}' needs {expected} options, got {len(self.options)}")
        if not 0 <= self.default < len(self.options):
            raise ValueError(f"default {self.default} is not a valid option index")
        return self

    @property
    def value(self) -> int:
        """How much asking this is worth: high impact and low confidence first."""
        return self.impact * (6 - self.confidence)


# --- Model output ----------------------------------------------------------------


class RawAnalysis(BaseModel):
    """The analysis model's reply. Gaps stay as raw dicts here so one malformed
    gap can be dropped on its own instead of failing the whole reply."""

    task_type: str = "other"
    known: list[str] = Field(default_factory=list)
    gaps: list[dict[str, Any]] = Field(default_factory=list)


# --- Reference files ---------------------------------------------------------------


class RefFile(BaseModel):
    """A reference file the user attached, as plain text (see /api/files)."""

    name: str = Field(min_length=1, max_length=120)
    text: str


class UploadedFile(RefFile):
    chars: int
    lines: int
    truncated: bool  # the text was cut to MAX_FILE_CHARS


class FilesResponse(BaseModel):
    files: list[UploadedFile]


class Excerpt(BaseModel):
    """Lines copied verbatim from a reference file."""

    file: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    text: str


class FileContext(BaseModel):
    """What the model needs from the reference files: short facts, plus the
    excerpts that go into the final prompt word for word."""

    facts: list[str] = Field(default_factory=list)
    excerpts: list[Excerpt] = Field(default_factory=list)
    # Files the task needs in full that are too long to include: the user
    # attaches them in their AI tool, and the prompt refers to them by name.
    attach: list[str] = Field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(len(f) for f in self.facts) + sum(len(e.text) for e in self.excerpts)


class AgentReport(BaseModel):
    """The file agent's final reply. Excerpts are line ranges only: code copies
    the text from the file, so the model can't alter it."""

    facts: list[str] = Field(default_factory=list)
    excerpts: list[dict[str, Any]] = Field(default_factory=list)
    whole_files: list[str] = Field(default_factory=list)


# --- API -------------------------------------------------------------------------


def _strip_prompt(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("prompt must not be empty")
    return v


def _unique_names(files: list[RefFile]) -> list[RefFile]:
    """Give every file a distinct name, so tools and excerpts can refer to it."""
    seen: set[str] = set()
    out = []
    for f in files:
        name, n = f.name, 1
        while name.lower() in seen:
            n += 1
            stem, dot, ext = f.name.rpartition(".")
            name = f"{stem} ({n}).{ext}" if dot and stem else f"{f.name} ({n})"
        seen.add(name.lower())
        out.append(f if name == f.name else RefFile(name=name, text=f.text))
    return out


class QuestionsRequest(BaseModel):
    prompt: str
    files: list[RefFile] = Field(default_factory=list)

    _check_prompt = field_validator("prompt")(_strip_prompt)
    _check_files = field_validator("files")(_unique_names)


class QuestionsResponse(BaseModel):
    task_type: TaskType
    known: list[str]
    questions: list[Decision]  # ask the user, most valuable first
    assumptions: list[Decision]  # decided automatically, shown so the user can flip them
    # What was taken from the reference files. Send it back to /api/enhance so
    # the files are not read twice.
    context: FileContext | None = None


class Answer(BaseModel):
    """One settled decision: the question, and the instruction the user chose."""

    id: str = Field(min_length=1, max_length=40)
    question: str = Field(min_length=1, max_length=200)
    # The chosen option's effect, or the user's own words. None means "Doesn't
    # matter": the final prompt adds no instruction about it.
    effect: str | None = Field(default=None, max_length=500)
    # True when `effect` is the user's own typed answer, not one of the options.
    custom: bool = False

    @field_validator("effect")
    @classmethod
    def _blank_is_none(cls, v: str | None) -> str | None:
        v = v.strip() if v else v
        return v or None


class EnhanceRequest(BaseModel):
    prompt: str
    answers: list[Answer] = Field(default_factory=list)
    # From /api/questions. When missing but files are given, the files are read again.
    context: FileContext | None = None
    files: list[RefFile] = Field(default_factory=list)
    # Put the file excerpts at the end of the prompt. Turn off if you will
    # attach the files yourself in the AI tool you use.
    include_excerpts: bool = True

    _check_prompt = field_validator("prompt")(_strip_prompt)
    _check_files = field_validator("files")(_unique_names)


class EnhanceResponse(BaseModel):
    prompt: str
    # "rewrite": written by the model. "template": the model's rewrite was not
    # usable, so your prompt plus the chosen instructions was used as is.
    method: Literal["rewrite", "template"]
    # Files to attach yourself in your AI tool along with the prompt.
    attach: list[str] = Field(default_factory=list)
