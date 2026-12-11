# Enhancer design

This is the spec for how PromptEnhancer turns the user's prompt and answers
into the final, precise prompt. The model instructions (`app/prompts.py`,
`ENHANCE_SYSTEM`) and the code (`app/enhancer.py`) both follow it. When you
change a rule here, change it in both places and re-run the evals
(`python -m evals.run_enhance`).

## Goal

A prompt that settles everything the user settled, and nothing else, so the
assistant does not have to guess, hedge or pad.

| Input | What happens to it |
|---|---|
| The user's prompt | Every fact, name, number and requirement is kept |
| A chosen option | Its **effect** goes in, with its exact meaning |
| A typed answer ("Type my own") | Turned into a clear instruction with the same meaning |
| "Doesn't matter", or a skipped question | **Left open**: the prompt says nothing about it |
| A shown assumption the user did not change | Its default effect goes in, like a chosen option |
| Reference files | Facts used in the instructions; excerpts appended verbatim |

The enhancer never answers the prompt.

## Pipeline

```
prompt + answers (+ file context)
   │
   ▼
1. SPLIT      answers with an effect → <instructions>
              answers without one    → <left_open>
2. REWRITE    one LLM call writes the prompt         (app/prompts.py)
3. CHECK      code checks the result; on a problem, one retry that names it
4. FALLBACK   still failing → the user's prompt + the effects as bullets
5. APPEND     code adds the file excerpts, verbatim, under "Reference material"
```

## The rewrite (LLM)

The model gets the prompt, the instructions (each with the question it answers,
so typed answers make sense), the left-open questions, and the file context.

Rules it follows:

1. Keep every fact, name, number and requirement from the user's prompt.
2. Include every instruction, once each, with its exact meaning. Related ones
   may be merged and reworded; none may be weakened, dropped or changed.
3. Add nothing else: no new requirements, no invented facts, no instruction
   about anything left open. Keep `[placeholders]` exactly as written.
4. Write as the user talking to the assistant, in the imperative. No role
   opener ("You are an expert…"): it costs tokens and changes nothing.
5. One sentence stating the task, then short `- ` bullets: content, then tone
   and style, then length and format. Every sentence must change the answer.
6. Same language as the user's prompt.
7. Refer to files by name; never copy excerpts into the prompt (code appends them).

Output goes inside `<enhanced_prompt>` tags. The extraction is forgiving: a
missing closing tag, a missing tag with a "Here is…:" line, or a code fence
around the prompt are all handled.

Example (`write an email to my boss about leave`, handover left open):

```
Write an email to my boss asking for approval of planned leave.

- Use the placeholders [start date] and [end date] for the leave dates.
- Use a polite, formal tone.
- Keep the email under 120 words.
- Reply with only the email: no preamble before it, no recap after it, and no offers of further help.
```

## Code checks (`check_rewrite`)

Only what code can check reliably:

| Check | Why |
|---|---|
| Not empty | |
| Every `[placeholder]` in the prompt or a chosen effect is still there | A dropped placeholder means a dropped decision |
| At most 2× the length of prompt + effects + file facts (+400 chars) | Much longer usually means the model answered the prompt, or copied excerpts in |

A failing rewrite gets **one retry** that names the problems. If it still
fails, the **template** is used: the user's prompt as written, then each chosen
effect as a bullet (typed answers keep their question for context). The
response says `"method": "template"` so the page can say so. No decision is
ever lost this way.

Whether every instruction made it in with its meaning, whether anything was
invented, and whether the prompt was answered instead are **judged in the
evals**, not checked by code: a word-overlap check would fail on paraphrases
and on prompts in other languages.

Errors from the provider (rate limit, outage, bad key) are not hidden behind
the template: they come back as HTTP errors, like `/api/questions`.

## The built-in "skip filler" assumption

Filler around an answer (an opening line about the request, a closing recap,
offers of more help) is the main reason answers are long. So every analysis
gets one decision added by code, not by the model (`NO_FILLER` in
`app/analyzer.py`):

> Skip filler around the answer (preamble, recap, offers to help)?
> **Yes** (default): "Reply with only what was asked for: no preamble before it,
> no recap after it, and no offers of further help."
> **No**: "A short introduction or closing summary around the answer is fine."

It is shown as an assumption the user can flip, so it is never a hidden rule.
It is worded so it can't be misread as "the blog post should have no
introduction".

## Reference material

When there is file context (see [reference-files.md](reference-files.md)):

- File **facts** are given to the model, to make instructions precise ("rank by
  revenue from orders with status paid, shipped or delivered").
- File **excerpts** are appended by code after the prompt:

  ````
  Reference material:

  shop_schema.sql (lines 16-27):
  ```
  CREATE TABLE customers ( …
  ```
  ````

  The fence is made longer than any fence inside the excerpt.
- With `include_excerpts: false` nothing is appended, the model is told the user
  attaches the files, and the response lists them in `attach`.
- Files the task needs whole but that are too long to include are always in
  `attach`, and the prompt refers to them by name.

## API

`POST /api/enhance`

```json
{
  "prompt": "write an email to my boss about leave",
  "answers": [
    {"id": "leave_type", "question": "Planned leave (vacation) or sudden (sick or emergency)?",
     "effect": "Write it as a request for planned leave, asking for approval in advance."},
    {"id": "dates", "question": "How many days?", "effect": "3 days, from Monday", "custom": true},
    {"id": "handover", "question": "Mention who covers your work while you're away?", "effect": null}
  ],
  "context": null,
  "include_excerpts": true
}
```

- `effect: null` = "Doesn't matter".
- `custom: true` = the effect is the user's own words.
- `context` = the `context` from `/api/questions`, so files are not read again.
  Send `files` instead to have them read here.

Response:

```json
{"prompt": "Write an email to my boss …", "method": "rewrite", "attach": []}
```

## Evals

`evals/enhance.jsonl` gives prompts with answers directly, so the enhancer is
measured on its own. The judge model checks, per case: every chosen instruction
is present with its meaning, nothing settles a left-open question, the prompt's
facts are kept, the output did not carry out the task, nothing was invented,
same language. Code reports how often the rewrite passed the checks
(`rewrite_rate`) and the prompt length.

The set includes the hard cases on purpose: a prompt that is already clear, a
Hindi prompt with Hindi placeholders, typed answers, a prompt-injection attempt,
reference files, and a case where everything is left open (the output should
add nothing).
