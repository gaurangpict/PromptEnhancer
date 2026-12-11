// PromptEnhancer web page. Plain JavaScript, no build step.
// Flow: prompt → /api/questions → one-tap answers → /api/enhance → result.
// All user and model text is written with textContent, never innerHTML.

"use strict";

const $ = (id) => document.getElementById(id);

const EXAMPLES = [
  "write an email to my boss about leave",
  "explain recursion",
  "python script to rename all photos in a folder by date",
  "summarize this article for my team",
  "plan a 3 day trip to Goa",
];

const HISTORY_KEY = "pe.history";
const HISTORY_MAX = 30;
const URL_MAX = 7000; // longer prompts are copied instead of put in a link

const state = {
  maxChars: 4000,
  llmReady: true,
  mode: load("pe.mode", "rewrite"),
  layout: load("pe.layout", "paragraph"),
  analysis: null, // last /api/questions response
  analyzedPrompt: "",
  answers: {}, // decision id -> option index, or null for "Doesn't matter"; only what the user tapped
  result: null, // last /api/enhance response
  resultPrompt: "",
  busy: false,
  controller: null,
};

// --- Storage helpers -------------------------------------------------------------

function load(key, fallback) {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : JSON.parse(v);
  } catch (_) {
    return fallback;
  }
}

function save(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (_) {
    /* storage full or blocked: the app still works without it */
  }
}

// --- Small DOM helpers ---------------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(node.dataset, v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

let toastTimer;
function toast(message, kind = "") {
  const t = $("toast");
  t.textContent = message;
  t.className = `toast show ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = "toast"), kind === "error" ? 6000 : 2600);
}

function setBusy(button, busy) {
  state.busy = busy;
  for (const id of ["ask-btn", "skip-btn", "enhance-btn", "regen-btn"]) {
    const b = $(id);
    b.disabled = busy || ((id === "ask-btn") && !state.llmReady);
  }
  if (button) button.classList.toggle("loading", busy);
}

function show(id, visible = true) {
  $(id).hidden = !visible;
}

// --- API -------------------------------------------------------------------------------

async function api(path, body) {
  state.controller?.abort();
  state.controller = new AbortController();
  let resp;
  try {
    resp = await fetch(path, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: state.controller.signal,
    });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Error("Can't reach the server. Is it running?");
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(errorMessage(data, resp.status));
  return data;
}

function errorMessage(data, status) {
  const d = data && data.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d) && d.length) {
    // FastAPI validation errors: [{loc, msg}, ...]
    return d.map((e) => String(e.msg || "").replace(/^Value error, /, "")).join(" ");
  }
  return `Something went wrong (${status}). Please try again.`;
}

async function checkHealth() {
  const status = $("status");
  try {
    const resp = await fetch("/api/health");
    const h = await resp.json();
    state.maxChars = h.max_prompt_chars || state.maxChars;
    state.llmReady = Boolean(h.llm_configured);
    if (state.llmReady) {
      status.className = "status ok";
      $("status-text").textContent = shortModel(h.enhance_model || h.question_model);
      status.title = `Questions: ${h.question_model}\nWriting: ${h.enhance_model || h.question_model}`;
    } else {
      status.className = "status warn";
      $("status-text").textContent = "No API key: quick mode only";
      status.title = "Add NVIDIA_API_KEY to .env and restart the server to use the AI features.";
    }
  } catch (_) {
    status.className = "status down";
    $("status-text").textContent = "Server offline";
  }
  applyLlmAvailability();
  updateCounter();
}

function shortModel(name) {
  return String(name || "").split("/").pop();
}

function applyLlmAvailability() {
  const rewrite = $("mode-seg").querySelector('[data-value="rewrite"]');
  rewrite.disabled = !state.llmReady;
  $("ask-btn").disabled = !state.llmReady || state.busy;
  $("ask-btn").title = state.llmReady ? "" : "Needs an NVIDIA API key on the server";
  if (!state.llmReady && state.mode === "rewrite") setSeg("mode-seg", "quick", false);
}

// --- Segmented controls ------------------------------------------------------------

function setSeg(segId, value, remember = true) {
  const seg = $(segId);
  for (const b of seg.querySelectorAll("button")) {
    b.setAttribute("aria-checked", String(b.dataset.value === value));
    b.tabIndex = b.dataset.value === value ? 0 : -1;
  }
  if (segId === "mode-seg") {
    state.mode = value;
    if (remember) save("pe.mode", value);
  } else {
    state.layout = value;
    if (remember) save("pe.layout", value);
  }
}

function initSeg(segId) {
  const seg = $(segId);
  seg.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b && !b.disabled) setSeg(segId, b.dataset.value);
  });
  // Arrow keys move between options, as in a native radio group.
  seg.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const buttons = [...seg.querySelectorAll("button:not(:disabled)")];
    const i = buttons.indexOf(document.activeElement);
    const next = buttons[(i + (e.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length];
    if (next) {
      setSeg(segId, next.dataset.value);
      next.focus();
    }
    e.preventDefault();
  });
}

// --- Prompt input ---------------------------------------------------------------------

function promptText() {
  return $("prompt").value.trim();
}

function updateCounter() {
  const n = $("prompt").value.length;
  const c = $("counter");
  c.textContent = `${n.toLocaleString()} / ${state.maxChars.toLocaleString()}`;
  c.classList.toggle("over", n > state.maxChars);
}

function autoGrow() {
  const t = $("prompt");
  t.style.height = "auto";
  t.style.height = `${Math.min(t.scrollHeight + 2, window.innerHeight * 0.5)}px`;
}

function onPromptInput() {
  updateCounter();
  autoGrow();
  save("pe.draft", $("prompt").value);
  if (state.analysis) show("stale", promptText() !== state.analyzedPrompt);
}

function validPrompt() {
  const p = promptText();
  if (!p) {
    toast("Type a prompt first.", "error");
    $("prompt").focus();
    return null;
  }
  if (p.length > state.maxChars) {
    toast(`Your prompt is ${p.length} characters. The limit is ${state.maxChars}.`, "error");
    return null;
  }
  return p;
}

// --- Step 2: questions --------------------------------------------------------------

async function askQuestions() {
  const prompt = validPrompt();
  if (!prompt || state.busy) return;
  setBusy($("ask-btn"), true);
  show("step-questions");
  show("step-result", false);
  show("stale", false);
  const list = $("questions");
  list.replaceChildren(el("div", { class: "skeleton" }), el("div", { class: "skeleton" }));
  show("known", false);
  show("assumptions-box", false);
  show("no-questions", false);
  $("step-questions").scrollIntoView({ behavior: "smooth", block: "start" });
  try {
    const data = await api("/api/questions", { prompt });
    state.analysis = data;
    state.analyzedPrompt = prompt;
    state.answers = {};
    renderQuestions();
    const first = $("questions").querySelector(".chip");
    if (first) first.focus({ preventScroll: true });
  } catch (e) {
    if (e.name === "AbortError") return;
    show("step-questions", false);
    toast(e.message, "error");
  } finally {
    setBusy($("ask-btn"), false);
  }
}

function renderQuestions() {
  const a = state.analysis;
  $("task-type").textContent = a.task_type;

  const known = $("known");
  known.replaceChildren(el("span", { class: "muted", text: "Already clear:" }));
  for (const fact of a.known) known.append(el("span", { class: "fact", text: fact }));
  show("known", a.known.length > 0);

  $("questions").replaceChildren(...a.questions.map((d) => questionCard(d)));
  show("no-questions", a.questions.length === 0);

  $("assumptions").replaceChildren(...a.assumptions.map((d) => questionCard(d)));
  $("assumption-count").textContent = a.assumptions.length;
  show("assumptions-box", a.assumptions.length > 0);
  // With no questions, the assumptions are all there is to look at.
  $("assumptions-box").open = a.questions.length === 0;
}

function selected(d) {
  return d.id in state.answers ? state.answers[d.id] : d.default;
}

function questionCard(d) {
  const card = el("div", { class: "q", dataset: { id: d.id } });
  const qid = `q-${d.id}`;
  card.append(el("div", { class: "q-text", id: qid, text: d.question }));
  const chips = el("div", { class: "chips", role: "radiogroup", "aria-labelledby": qid });
  d.options.forEach((o, i) => {
    const chip = el("button", { type: "button", role: "radio", class: "chip", dataset: { choice: i } }, o.label);
    if (i === d.default) chip.append(el("span", { class: "sugg", text: "· suggested" }));
    chips.append(chip);
  });
  chips.append(
    el("button", {
      type: "button",
      role: "radio",
      class: "chip open",
      dataset: { choice: "open" },
      title: "Leave this open: nothing is added for it",
      text: "Doesn't matter",
    }),
  );
  chips.addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    state.answers[d.id] = chip.dataset.choice === "open" ? null : Number(chip.dataset.choice);
    paintCard(card, d);
  });
  card.append(chips, el("div", { class: "effect" }));
  paintCard(card, d);
  return card;
}

function paintCard(card, d) {
  const choice = selected(d);
  for (const chip of card.querySelectorAll(".chip")) {
    const value = chip.dataset.choice === "open" ? null : Number(chip.dataset.choice);
    chip.setAttribute("aria-checked", String(value === choice));
  }
  card.classList.toggle("answered", d.id in state.answers);
  const effect = card.querySelector(".effect");
  if (choice === null) {
    effect.replaceChildren("Nothing is added for this; the assistant decides.");
  } else {
    effect.replaceChildren("Adds: ", el("b", { text: d.options[choice].effect }));
  }
}

function resetAnswers() {
  state.answers = {};
  renderQuestions();
  toast("Back to the suggested answers.");
}

// --- Step 3: enhance ---------------------------------------------------------------

async function enhanceNow({ withQuestions, button }) {
  const prompt = validPrompt();
  if (!prompt || state.busy) return;
  if (!withQuestions && state.mode === "quick") {
    toast("Quick mode only adds your answers, so ask the questions first, or pick AI rewrite.", "error");
    return;
  }
  const a = withQuestions ? state.analysis : null;
  const body = {
    prompt,
    decisions: a ? [...a.questions, ...a.assumptions] : [],
    answers: a ? state.answers : {},
    mode: state.mode,
    layout: state.layout,
  };
  if (!withQuestions) show("step-questions", false);
  setBusy(button, true);
  try {
    const data = await api("/api/enhance", body);
    state.result = data;
    state.resultPrompt = prompt;
    renderResult();
    addHistory(prompt, data);
    $("step-result").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    if (e.name !== "AbortError") toast(e.message, "error");
  } finally {
    setBusy(button, false);
  }
}

function renderResult() {
  const r = state.result;
  show("step-result");
  $("result").textContent = r.enhanced;

  const stats = $("stats");
  const chip = (strong, rest) => el("span", {}, el("strong", { text: strong }), rest);
  stats.replaceChildren(
    chip(`${r.original_words} → ${r.enhanced_words}`, " words"),
    chip(String(r.applied.length), r.applied.length === 1 ? " decision applied" : " decisions applied"),
  );
  if (r.left_open.length) stats.append(chip(String(r.left_open.length), " left open"));
  stats.append(
    el("span", { text: r.mode === "quick" ? "Quick, no AI" : "AI rewrite" }),
    el("span", { text: { paragraph: "Paragraph", sections: "Sections", xml: "XML tags" }[r.layout] }),
  );

  const note = $("restored-note");
  if (r.restored.length) {
    const n = r.restored.length;
    note.textContent =
      `The AI rewrite left out ${n} of your choices, so ${n === 1 ? "it was" : "they were"} ` +
      "added back at the end. Nothing you picked was lost.";
  }
  show("restored-note", r.restored.length > 0);

  const list = $("applied");
  list.replaceChildren(
    ...r.applied.map((a) =>
      el(
        "li",
        {},
        a.effect,
        el("span", {
          class: "why",
          text: `${a.question} → ${a.label} (${a.source === "answer" ? "your answer" : "suggested"})`,
        }),
      ),
    ),
    ...r.left_open.map((q) => el("li", { class: "open", text: `Left open: ${q}` })),
  );
  $("applied-count").textContent = r.applied.length + r.left_open.length;
  show("applied-box", r.applied.length + r.left_open.length > 0);

  renderCompare(state.resultPrompt, r.enhanced);
  selectTab("result");
}

// --- Word diff for the Compare tab -----------------------------------------------------

function tokens(text) {
  return text.match(/\s+|[^\s]+/g) || [];
}

/** Longest-common-subsequence diff over words; whitespace tokens always match. */
function wordDiff(a, b) {
  const A = tokens(a);
  const B = tokens(b);
  const wa = A.filter((t) => t.trim());
  const wb = B.filter((t) => t.trim());
  const n = wa.length;
  const m = wb.length;
  if (n * m > 4_000_000) return null; // too big to diff in the browser; show plain text
  const norm = (w) => w.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const dp = new Uint32Array((n + 1) * (m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i * (m + 1) + j] =
        norm(wa[i]) === norm(wb[j])
          ? dp[(i + 1) * (m + 1) + j + 1] + 1
          : Math.max(dp[(i + 1) * (m + 1) + j], dp[i * (m + 1) + j + 1]);
    }
  }
  const keepA = new Array(n).fill(false);
  const keepB = new Array(m).fill(false);
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (norm(wa[i]) === norm(wb[j])) {
      keepA[i++] = true;
      keepB[j++] = true;
    } else if (dp[(i + 1) * (m + 1) + j] >= dp[i * (m + 1) + j + 1]) i++;
    else j++;
  }
  return { A, B, keepA, keepB };
}

function paintDiff(target, toks, keep, tag) {
  target.replaceChildren();
  let w = 0;
  let run = null;
  for (const t of toks) {
    if (!t.trim()) {
      (run || target).append(t);
      continue;
    }
    const changed = !keep[w++];
    if (changed) {
      if (!run) {
        run = el(tag);
        target.append(run);
      }
      run.append(t);
    } else {
      run = null;
      target.append(t);
    }
  }
}

function renderCompare(before, after) {
  const d = wordDiff(before, after);
  if (!d) {
    $("before").textContent = before;
    $("after").textContent = after;
    return;
  }
  paintDiff($("before"), d.A, d.keepA, "del");
  paintDiff($("after"), d.B, d.keepB, "mark");
}

function selectTab(which) {
  const isCompare = which === "compare";
  $("tab-result").setAttribute("aria-selected", String(!isCompare));
  $("tab-compare").setAttribute("aria-selected", String(isCompare));
  show("result-view", !isCompare);
  show("compare-view", isCompare);
}

// --- Result actions ------------------------------------------------------------------

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (_) {
    // Older browsers, or http on a LAN address: fall back to a hidden textarea.
    const t = el("textarea", { style: "position:fixed;opacity:0" });
    t.value = text;
    document.body.append(t);
    t.select();
    const ok = document.execCommand("copy");
    t.remove();
    return ok;
  }
}

async function copyResult() {
  if (!state.result) return;
  const ok = await copyText(state.result.enhanced);
  toast(ok ? "Copied to clipboard." : "Couldn't copy. Select the text and copy it yourself.", ok ? "" : "error");
}

function downloadResult() {
  if (!state.result) return;
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "");
  const blob = new Blob([state.result.enhanced + "\n"], { type: "text/markdown;charset=utf-8" });
  const a = el("a", { href: URL.createObjectURL(blob), download: `prompt-${stamp}.md` });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

async function openIn(base, name) {
  if (!state.result) return;
  const text = state.result.enhanced;
  const url = `${base}?q=${encodeURIComponent(text)}`;
  if (url.length <= URL_MAX) {
    window.open(url, "_blank", "noopener");
    return;
  }
  // Too long for a link: copy it and open a blank chat to paste into.
  await copyText(text);
  window.open(base, "_blank", "noopener");
  toast(`The prompt is long, so it was copied. Paste it into ${name}.`);
}

function startOver() {
  state.analysis = null;
  state.result = null;
  state.answers = {};
  $("prompt").value = "";
  save("pe.draft", "");
  onPromptInput();
  show("step-questions", false);
  show("step-result", false);
  window.scrollTo({ top: 0, behavior: "smooth" });
  $("prompt").focus();
}

// --- History --------------------------------------------------------------------------

function getHistory() {
  const h = load(HISTORY_KEY, []);
  return Array.isArray(h) ? h.filter((x) => x && typeof x.prompt === "string" && x.result) : [];
}

function addHistory(prompt, r) {
  const h = getHistory().filter((x) => !(x.prompt === prompt && x.enhanced === r.enhanced));
  h.unshift({
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
    at: Date.now(),
    prompt,
    result: r,
  });
  save(HISTORY_KEY, h.slice(0, HISTORY_MAX));
  renderHistory();
}

function timeAgo(ms) {
  const s = Math.round((Date.now() - ms) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(ms).toLocaleDateString();
}

function renderHistory() {
  const all = getHistory();
  const q = $("history-search").value.trim().toLowerCase();
  const items = q
    ? all.filter((x) => (x.prompt + "\n" + x.result.enhanced).toLowerCase().includes(q))
    : all;
  const count = $("history-count");
  count.textContent = all.length;
  count.hidden = all.length === 0;
  show("history-empty", items.length === 0);
  $("history-empty").textContent = all.length ? "No prompts match your search." : "Prompts you enhance show up here.";
  show("history-clear", all.length > 0);
  $("history-list").replaceChildren(
    ...items.map((x) =>
      el(
        "li",
        { class: "history-item" },
        el(
          "button",
          { type: "button", class: "history-open", onclick: () => restoreHistory(x) },
          el("span", { class: "title", text: x.prompt }),
          el("span", {
            class: "meta",
            text: `${timeAgo(x.at)} · ${x.result.original_words} → ${x.result.enhanced_words} words`,
          }),
        ),
        el("button", {
          type: "button",
          class: "history-del",
          "aria-label": "Delete this prompt from history",
          title: "Delete",
          text: "✕",
          onclick: () => {
            save(HISTORY_KEY, getHistory().filter((y) => y.id !== x.id));
            renderHistory();
          },
        }),
      ),
    ),
  );
}

function restoreHistory(x) {
  $("prompt").value = x.prompt;
  onPromptInput();
  state.analysis = null;
  show("step-questions", false);
  state.result = x.result;
  state.resultPrompt = x.prompt;
  renderResult();
  toggleHistory(false);
  $("step-result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function toggleHistory(open) {
  show("history", open);
  show("scrim", open);
  $("history-btn").setAttribute("aria-expanded", String(open));
  if (open) {
    renderHistory();
    $("history-search").focus();
  } else {
    $("history-btn").focus();
  }
}

// --- Theme ------------------------------------------------------------------------------

function toggleTheme() {
  const root = document.documentElement;
  const dark =
    root.dataset.theme === "dark" ||
    (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  root.dataset.theme = dark ? "light" : "dark";
  try {
    localStorage.setItem("pe.theme", root.dataset.theme);
  } catch (_) {}
}

// --- Wiring --------------------------------------------------------------------------------

function init() {
  const examples = $("examples");
  for (const text of EXAMPLES) {
    examples.append(
      el("button", {
        type: "button",
        class: "example",
        text,
        onclick: () => {
          $("prompt").value = text;
          onPromptInput();
          $("prompt").focus();
        },
      }),
    );
  }

  initSeg("mode-seg");
  initSeg("layout-seg");
  setSeg("mode-seg", state.mode === "quick" ? "quick" : "rewrite", false);
  setSeg("layout-seg", ["paragraph", "sections", "xml"].includes(state.layout) ? state.layout : "paragraph", false);

  const draft = load("pe.draft", "");
  if (typeof draft === "string") $("prompt").value = draft;
  $("prompt").addEventListener("input", onPromptInput);
  onPromptInput();

  $("ask-btn").addEventListener("click", askQuestions);
  $("reask-btn").addEventListener("click", askQuestions);
  $("skip-btn").addEventListener("click", (e) => enhanceNow({ withQuestions: false, button: e.currentTarget }));
  $("enhance-btn").addEventListener("click", (e) => enhanceNow({ withQuestions: true, button: e.currentTarget }));
  $("regen-btn").addEventListener("click", (e) =>
    enhanceNow({ withQuestions: Boolean(state.analysis), button: e.currentTarget }),
  );
  $("reset-answers").addEventListener("click", resetAnswers);

  $("tab-result").addEventListener("click", () => selectTab("result"));
  $("tab-compare").addEventListener("click", () => selectTab("compare"));
  $("copy-btn").addEventListener("click", copyResult);
  $("download-btn").addEventListener("click", downloadResult);
  $("chatgpt-btn").addEventListener("click", () => openIn("https://chatgpt.com/", "ChatGPT"));
  $("claude-btn").addEventListener("click", () => openIn("https://claude.ai/new", "Claude"));
  $("restart-btn").addEventListener("click", startOver);

  $("history-btn").addEventListener("click", () => toggleHistory($("history").hidden));
  $("history-close").addEventListener("click", () => toggleHistory(false));
  $("scrim").addEventListener("click", () => toggleHistory(false));
  $("history-search").addEventListener("input", renderHistory);
  $("history-clear").addEventListener("click", () => {
    if (confirm("Delete all saved prompts from this browser?")) {
      save(HISTORY_KEY, []);
      renderHistory();
    }
  });
  $("theme-btn").addEventListener("click", toggleTheme);

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("history").hidden) toggleHistory(false);
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      // With questions on screen for this prompt, Ctrl+Enter enhances; otherwise it asks.
      const onQuestions = !$("step-questions").hidden && state.analysis && promptText() === state.analyzedPrompt;
      if (onQuestions) enhanceNow({ withQuestions: true, button: $("enhance-btn") });
      else if (state.llmReady) askQuestions();
      else enhanceNow({ withQuestions: false, button: $("skip-btn") });
    }
  });

  renderHistory();
  checkHealth();
}

init();
