# PromptEnhancer

LLM answers are long because prompts are vague: the model has to guess the
audience, length, tone and format, so it pads the answer to cover every guess.

PromptEnhancer asks a few **one-tap questions** about what your prompt leaves
open, then turns it into a precise prompt you can copy, download or open
straight in ChatGPT or Claude. It never answers the prompt itself. It runs on free, open-source models via
[NVIDIA NIM](https://build.nvidia.com).

**No hidden assumptions:** every gap in your prompt is either asked about or
shown to you as an assumption you can flip.

## Status

| Part | State |
|---|---|
| Setup, NIM client, `/api/health` | ✅ done |
| Question engine, `/api/questions` | ✅ done |
| Evals for the question engine | ✅ done |
| Prompt enhancer, `/api/enhance` | ✅ done |
| Web page | ✅ done |
| Reference-file upload + tool-calling agent | planned |

## The web page

Run the server (see [Setup](#setup)) and open <http://localhost:8000>.

1. **Type or paste a prompt**, or tap an example. Your draft is saved in the
   browser, so a refresh doesn't lose it.
2. **Answer the questions** with one tap each. The suggested answer is already
   picked, every option shows the exact instruction it adds, and
   **Doesn't matter** leaves that point open. Assumptions sit in a fold below,
   one tap to flip. Facts the prompt already states are shown as "Already clear".
3. **Get the enhanced prompt**: copy it, download it as `.md`, or open it in
   ChatGPT or Claude. **Compare** shows before and after side by side with the
   new words highlighted, and **What went into it** lists every decision and
   whether you picked it or it was suggested.

Also: two ways to write it (**AI rewrite**, or **Quick** with no AI call and no
quota), three layouts (**Paragraph**, **Sections** with Markdown headings,
**XML tags**), **Regenerate**, a searchable **History** of your last 30 prompts
(kept in your browser only), light and dark themes, keyboard shortcut
<kbd>Ctrl</kbd>/<kbd>⌘</kbd> + <kbd>Enter</kbd>, and a layout that works on a
phone. Without an API key the page says so and offers what still works.

## How the enhancer works

`POST /api/enhance` takes the prompt, the decisions from `/api/questions`
(sent back as they came, since the server keeps no state) and your answers:

```json
{
  "prompt": "write an email to my boss about leave",
  "decisions": ["...the questions and assumptions from /api/questions..."],
  "answers": {"leave_type": 1, "tone": 0, "handover": null},
  "mode": "rewrite",
  "layout": "sections"
}
```

- Each decision adds exactly one **effect**: your answer's, or the default if
  you didn't answer. `null` means "Doesn't matter" and adds nothing.
- `mode: "quick"` appends the effects to your prompt with plain code. Instant,
  exact, and it works without an API key.
- `mode: "rewrite"` makes one LLM call that weaves the effects into a natural
  prompt in the chosen layout. Code then checks that every effect made it in,
  and **adds back any the model dropped**, listed in `restored`. So the final
  prompt never silently loses a decision.

The response carries the `enhanced` prompt, every `applied` effect with its
source (`answer` or `default`), the questions `left_open`, `restored`, and word
counts before and after.

## How the questions work

One LLM call finds the gaps in the prompt and scores each one for **impact**
(how much the answer would change) and **confidence** (how sure the model is of
the likely answer). Then plain code decides:

```
impact <= 1                        → ignore
impact >= 3 and confidence <= 3    → ask the user (max 5, most valuable first)
everything else                    → assume, and show it so the user can flip it
```

Every option carries its **effect**: the exact instruction it adds to the
final prompt. Full rules and reasoning: [docs/question-design.md](docs/question-design.md).

Example response for `write an email to my boss about leave`:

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
  ]
}
```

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

4. Open <http://localhost:8000> for the web page, or
   <http://localhost:8000/docs> for the interactive API page, or:

   ```bash
   curl -X POST localhost:8000/api/questions \
     -H "content-type: application/json" \
     -d '{"prompt": "write an email to my boss about leave"}'
   ```

## Configuration

All settings can be set in `.env` (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | — | Your NIM key (required) |
| `QUESTION_MODEL` | `meta/llama-3.3-70b-instruct` | Model that finds and scores gaps |
| `ENHANCE_MODEL` | same as `QUESTION_MODEL` | Model that writes the final prompt |
| `JUDGE_MODEL` | `meta/llama-3.1-405b-instruct` | Evals only: grades the output |
| `MAX_QUESTIONS` | `5` | Most questions asked at once |
| `ASK_MIN_IMPACT` / `ASK_MAX_CONFIDENCE` | `3` / `3` | When a gap is asked instead of assumed |
| `IGNORE_MAX_IMPACT` | `1` | Gaps at or below this impact are ignored |
| `MAX_PROMPT_CHARS` | `4000` | Longest prompt accepted |
| `MAX_DECISIONS` | `20` | Most decisions `/api/enhance` accepts |

NVIDIA retires model names now and then. If you get "model not found", pick a
current one on build.nvidia.com and set it in `.env`.

## Tests and evals

**Tests** use a fake LLM: offline, free, and the same result every time.

```bash
pytest
ruff check . && ruff format --check .
```

**Evals** use the real models and your free quota (~30 calls per full run).
Run them whenever you change the instructions in `app/prompts.py`, a
threshold, or a model, and compare the summaries:

```bash
python -m evals.run_questions --tag baseline
# change something...
python -m evals.run_questions --tag my-change
```

They measure question-count accuracy, words per question, coverage of the
expected gaps, questions about things the prompt already says, and the phrasing
rules (one idea, neutral, specific, same language), graded by a separate judge
model. Test cases live in `evals/questions.jsonl`; add your own.

## Project layout

```
app/
  config.py     settings from .env
  llm.py        NIM client, error mapping, JSON parsing with one retry
  prompts.py    the instructions sent to the model (the core of the product)
  analyzer.py   question engine: parse → drop useless → ask / assume / ignore
  enhancer.py   enhancer: answers → effects → final prompt, with the dropped-effect check
  schemas.py    data shapes for model output and the API
  main.py       FastAPI app, serves the API and the web page
  static/       the web page (plain HTML, CSS and JavaScript, no build step)
docs/
  question-design.md   the rules for questions
evals/
  questions.jsonl      test prompts with expected gaps
  run_questions.py     eval runner + LLM judge
tests/                 unit tests (fake LLM)
```
