# PromptEnhancer

LLM answers are long because prompts are vague: the model has to guess the
audience, length, tone and format, so it pads the answer to cover every guess.

PromptEnhancer asks a few **one-tap questions** about what your prompt leaves
open, then turns it into a **precise prompt** you paste into any AI assistant.
It never answers the prompt itself. It runs on free, open-source models via
[NVIDIA NIM](https://build.nvidia.com).

**No hidden assumptions:** every gap in your prompt is either asked about or
shown to you as an assumption you can flip.

```
write an email to my boss about leave
        │   tap: Sudden · Yes, leave [date] blanks · Formal
        ▼
Write a short email to my boss saying I need unplanned leave due to illness.

- Use the placeholders [start date] and [end date] for the leave dates.
- Use a polite, formal tone.
- Keep the email under 120 words.
- Reply with only the email: no preamble before it, no recap after it, and no offers of further help.
```

## Status

| Part | State |
|---|---|
| Setup, NIM client, `/api/health` | ✅ done |
| Question engine, `/api/questions` | ✅ done |
| Evals for the question engine | ✅ done |
| Prompt enhancer, `/api/enhance` | ✅ done |
| Evals for the enhancer | ✅ done |
| Web page | ✅ done |
| Reference-file upload + tool-calling agent | ✅ done |

## How it works

**1. Questions** (`/api/questions`). One LLM call finds the gaps in the prompt
and scores each one for **impact** (how much the answer would change) and
**confidence** (how sure the model is of the likely answer). Then plain code
decides:

```
impact <= 1                        → ignore
impact >= 3 and confidence <= 3    → ask the user (max 5, most valuable first)
everything else                    → assume, and show it so the user can flip it
```

Every option carries its **effect**: the exact instruction it adds to the
final prompt. Code also adds one visible assumption to every prompt, "Skip
filler around the answer?" (default yes), because filler is the main reason
answers are long. Rules: [docs/question-design.md](docs/question-design.md).

**2. The precise prompt** (`/api/enhance`). One LLM call writes the prompt from
your answers: it keeps everything you wrote, adds each chosen effect with its
exact meaning, and says nothing about what you marked "Doesn't matter". Code
checks the result (dropped `[placeholders]`, answering the prompt instead of
rewriting it), retries once, and otherwise falls back to your prompt plus your
answers as written, so no decision is ever lost.
Rules: [docs/enhance-design.md](docs/enhance-design.md).

**3. Reference files** (`/api/files`). Attach the resume to improve, the CSV to
analyze, the schema your SQL is for. Short files go to the model whole. Long
ones are read by a **tool-calling agent** (`search_files`, `read_file`) that
picks the facts and line ranges that matter; code copies those lines verbatim
into the final prompt. The questions skip anything the files already answer.
Nothing is stored. Details: [docs/reference-files.md](docs/reference-files.md).

## Setup

Needs Python 3.11+.

1. Get a free NVIDIA API key (no credit card): sign in at
   [build.nvidia.com](https://build.nvidia.com) and click **Get API Key**.
2. Install and configure:

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   cp .env.example .env               # then put your key in .env
   ```

3. Run the server:

   ```bash
   uvicorn app.main:app --reload
   ```

4. Open <http://localhost:8000>: type a prompt, tap your answers, copy the
   result. The API is documented at <http://localhost:8000/docs>.

## API

All endpoints return errors as `{"detail": "..."}` with a message that is safe
to show to users: 422 for bad input, 429 when the free NIM rate limit is hit,
503 when NIM is down, 500 when the server's key or model is misconfigured.

**Questions**

```bash
curl -X POST localhost:8000/api/questions \
  -H "content-type: application/json" \
  -d '{"prompt": "write an email to my boss about leave"}'
```

```json
{
  "task_type": "writing",
  "known": ["format: email", "recipient: the user's boss", "topic: a leave request"],
  "questions": [
    {
      "id": "leave_type",
      "question": "Planned leave (vacation) or sudden (sick or emergency)?",
      "kind": "either",
      "options": [
        {"label": "Planned", "effect": "Write it as a request for planned leave, asking for approval in advance."},
        {"label": "Sudden", "effect": "Write it as a short-notice message about unplanned leave due to illness or an emergency."}
      ],
      "default": 0, "impact": 5, "confidence": 2, "dimension": "purpose"
    }
  ],
  "assumptions": [
    {
      "id": "length",
      "question": "Keep it under 120 words?",
      "kind": "yesno",
      "options": [
        {"label": "Yes", "effect": "Keep the email under 120 words."},
        {"label": "No", "effect": "Allow up to 250 words."}
      ],
      "default": 0, "impact": 3, "confidence": 5, "dimension": "length"
    }
  ],
  "context": null
}
```

**Enhance**: send each decision's chosen effect; `null` means "Doesn't
matter", `custom: true` marks the user's own words. For assumptions the user
didn't change, send the default option's effect.

```bash
curl -X POST localhost:8000/api/enhance \
  -H "content-type: application/json" \
  -d '{
    "prompt": "write an email to my boss about leave",
    "answers": [
      {"id": "leave_type", "question": "Planned leave (vacation) or sudden (sick or emergency)?",
       "effect": "Write it as a short-notice message about unplanned leave due to illness or an emergency."},
      {"id": "handover", "question": "Mention who covers your work while you are away?", "effect": null},
      {"id": "length", "question": "Keep it under 120 words?", "effect": "Keep the email under 120 words."}
    ]
  }'
```

```json
{"prompt": "Write a short email to my boss …", "method": "rewrite", "attach": []}
```

`method` is `"template"` when the model's rewrite failed the checks and your
prompt plus your answers was used as is. `attach` lists files to attach
yourself in your AI tool.

**Files**: upload to get plain text back, then send it with your prompt.

```bash
curl -X POST localhost:8000/api/files -F "files=@schema.sql" -F "files=@resume.pdf"
# → {"files": [{"name": "schema.sql", "text": "...", "chars": 7294, "lines": 197, "truncated": false}, ...]}

curl -X POST localhost:8000/api/questions -H "content-type: application/json" \
  -d '{"prompt": "sql query to get top customers", "files": [{"name": "schema.sql", "text": "..."}]}'
# → questions, plus "context": the facts and excerpts taken from the files.
#   Send that "context" with /api/enhance so the files are not read twice.
```

## Configuration

All settings can be set in `.env` (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | — | Your NIM key (required) |
| `QUESTION_MODEL` | `meta/llama-3.3-70b-instruct` | Finds and scores gaps |
| `ENHANCE_MODEL` | `meta/llama-3.3-70b-instruct` | Writes the final prompt |
| `AGENT_MODEL` | `meta/llama-3.3-70b-instruct` | Reads long files with tools (must support tool calling) |
| `JUDGE_MODEL` | `meta/llama-3.1-405b-instruct` | Evals only: grades the output |
| `MAX_QUESTIONS` | `5` | Most questions asked at once |
| `ASK_MIN_IMPACT` / `ASK_MAX_CONFIDENCE` | `3` / `3` | When a gap is asked instead of assumed |
| `IGNORE_MAX_IMPACT` | `1` | Gaps at or below this impact are ignored |
| `MAX_PROMPT_CHARS` | `4000` | Longest prompt accepted |
| `MAX_FILES` / `MAX_UPLOAD_BYTES` | `5` / `5000000` | Files per request, size per upload |
| `MAX_FILE_CHARS` | `200000` | Text kept per file |
| `INLINE_FILE_CHARS` | `6000` | Files this short (together) skip the agent and go to the model whole |
| `MAX_EXCERPT_CHARS` | `8000` | Most file text carried into the final prompt |
| `AGENT_MAX_STEPS` | `4` | Most model calls the file agent makes |

NVIDIA retires model names now and then. If you get "model not found", pick a
current one on build.nvidia.com and set it in `.env`.

**Free-quota cost per prompt:** 1 call for the questions and 1 for the final
prompt (2 if the first rewrite fails a check). Long reference files add up to
`AGENT_MAX_STEPS` calls, once: the result is reused for the final prompt.

## Tests and evals

**Tests** use a fake LLM: offline, free, and the same result every time.

```bash
pytest
ruff check . && ruff format --check .
```

**Evals** use the real models and your free quota. Run them whenever you change
the instructions in `app/prompts.py`, a threshold, or a model, and compare the
summaries:

```bash
python -m evals.run_questions --tag baseline   # question engine, ~40 calls
python -m evals.run_enhance --tag baseline     # enhancer, ~25 calls
# change something...
python -m evals.run_questions --tag my-change
python -m evals.run_enhance --tag my-change
```

The question evals measure question-count accuracy, words per question,
coverage of the expected gaps, questions about things the prompt or its files
already say, and the phrasing rules (one idea, neutral, specific, same
language). The enhancer evals measure whether every chosen instruction made it
in, whether anything left open was settled anyway, whether facts were kept,
whether the model answered the prompt instead, invented requirements, and the
language. Both are graded by a separate judge model. Cases live in
`evals/questions.jsonl` and `evals/enhance.jsonl`, reference files in
`evals/files/`; add your own.

## Project layout

```
app/
  config.py     settings from .env
  llm.py        NIM client (with tool calling), error mapping, JSON parsing with one retry
  prompts.py    the instructions sent to the models (the core of the product)
  analyzer.py   question engine: parse → drop useless → ask / assume / ignore
  enhancer.py   final prompt: rewrite → check → retry or template → append excerpts
  files.py      text from uploads (text, PDF, Word) and the agent's file tools
  agent.py      file agent: tool loop, then verbatim excerpts within a budget
  schemas.py    data shapes for model output and the API
  main.py       FastAPI app: API + web page
  static/       the web page (plain HTML, CSS, JavaScript; no build step)
docs/
  question-design.md   the rules for questions
  enhance-design.md    the rules for the final prompt
  reference-files.md   files and the file agent
evals/
  questions.jsonl      test prompts with expected gaps
  enhance.jsonl        test prompts with answers, for the enhancer
  files/               reference files used by eval cases
  run_questions.py     question eval runner + LLM judge
  run_enhance.py       enhancer eval runner + LLM judge
tests/                 unit tests (fake LLM)
```
