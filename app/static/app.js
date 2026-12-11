// PromptEnhancer web page: prompt → one-tap questions → precise prompt.
// Plain JavaScript, no build step. Every piece of text from the server or a
// file is put on the page with textContent, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);

const ui = {
  banner: $("config-banner"),
  prompt: $("prompt"),
  dropzone: $("dropzone"),
  stepPrompt: $("step-prompt"),
  attachBtn: $("attach-btn"),
  fileInput: $("file-input"),
  fileList: $("file-list"),
  askBtn: $("ask-btn"),
  promptError: $("prompt-error"),

  stepQuestions: $("step-questions"),
  staleQuestions: $("stale-questions"),
  reaskBtn: $("reask-btn"),
  knownBox: $("known-box"),
  known: $("known"),
  factsBox: $("facts-box"),
  facts: $("facts"),
  questionsHint: $("questions-hint"),
  questions: $("questions"),
  noQuestions: $("no-questions"),
  assumptionsBox: $("assumptions-box"),
  assumptions: $("assumptions"),
  excerptsToggle: $("excerpts-toggle"),
  includeExcerpts: $("include-excerpts"),
  buildBtn: $("build-btn"),
  answerSummary: $("answer-summary"),
  questionsError: $("questions-error"),

  stepResult: $("step-result"),
  staleResult: $("stale-result"),
  rebuildBtn: $("rebuild-btn"),
  resultNote: $("result-note"),
  result: $("result"),
  attachNote: $("attach-note"),
  copyBtn: $("copy-btn"),
  restartBtn: $("restart-btn"),
  copyStatus: $("copy-status"),

  questionTpl: $("question-tpl"),
};

const state = {
  limits: { max_files: 5, max_upload_bytes: 5_000_000, max_prompt_chars: 4000 },
  files: [], // {name, text, chars, truncated}
  uploading: 0,
  analysis: null, // the /api/questions response
  analyzedInput: null, // inputKey() when the questions were made
  analyzedFiles: null, // filesKey() when the questions were made
  answers: new Map(), // decision id → {pick: number | "none" | "open" | "custom", text}
  builtKey: null, // answersKey() when the prompt was built
};

const UNANSWERED = "none";
const OPEN = "open";
const CUSTOM = "custom";

// --- small helpers ---------------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

function show(node, visible = true) {
  node.hidden = !visible;
}

function showError(node, message) {
  node.textContent = message || "";
  show(node, Boolean(message));
}

function setBusy(button, busy, label) {
  if (busy) {
    button.dataset.label = button.textContent;
    button.textContent = label;
  } else if (button.dataset.label) {
    button.textContent = button.dataset.label;
  }
  button.disabled = busy;
  button.classList.toggle("loading", busy);
  button.setAttribute("aria-busy", String(busy));
}

function scrollToSection(node) {
  const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  node.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
}

function formatSize(chars) {
  if (chars < 1000) return `${chars} chars`;
  if (chars < 1_000_000) return `${Math.round(chars / 1000)}k chars`;
  return `${(chars / 1_000_000).toFixed(1)}M chars`;
}

function errorMessage(body, status) {
  const detail = body && body.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map((e) => String(e.msg || "").replace(/^Value error, /, "")).join("; ");
  }
  if (status === 413) return "That file is too large.";
  return `Something went wrong (HTTP ${status}). Please try again.`;
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Can't reach the PromptEnhancer server. Is it still running?");
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) throw new Error(errorMessage(body, response.status));
  return body;
}

function postJSON(path, data) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

// --- change tracking -------------------------------------------------------------------

const filesKey = () => JSON.stringify(state.files.map((f) => [f.name, f.chars]));
const inputKey = () => JSON.stringify([ui.prompt.value.trim(), filesKey()]);
const answersKey = () =>
  JSON.stringify([ui.prompt.value.trim(), filesKey(), collectAnswers(), ui.includeExcerpts.checked]);

function refreshStale() {
  const questionsShown = state.analysis && !ui.stepQuestions.hidden;
  show(ui.staleQuestions, Boolean(questionsShown && inputKey() !== state.analyzedInput));
  const resultShown = state.builtKey && !ui.stepResult.hidden;
  show(ui.staleResult, Boolean(resultShown && answersKey() !== state.builtKey));
}

// --- reference files -----------------------------------------------------------------

function renderFiles() {
  ui.fileList.replaceChildren(
    ...state.files.map((f, i) =>
      el(
        "li",
        { class: "file-chip", title: f.truncated ? "Only the start of this file is used." : "" },
        el("span", { text: `${f.name} · ${formatSize(f.chars)}${f.truncated ? " (cut)" : ""}` }),
        el("button", {
          type: "button",
          class: "remove",
          "aria-label": `Remove ${f.name}`,
          text: "×",
          onclick: () => {
            state.files.splice(i, 1);
            renderFiles();
            refreshStale();
          },
        }),
      ),
    ),
    ...Array.from({ length: state.uploading }, () =>
      el("li", { class: "file-chip pending", text: "Reading file…" }),
    ),
  );
}

async function addFiles(fileList) {
  showError(ui.promptError, "");
  const problems = [];
  for (const file of Array.from(fileList)) {
    if (state.files.length + state.uploading >= state.limits.max_files) {
      problems.push(`At most ${state.limits.max_files} files.`);
      break;
    }
    if (file.size > state.limits.max_upload_bytes) {
      const mb = Math.round(state.limits.max_upload_bytes / 1_000_000);
      problems.push(`${file.name} is too large (max ${mb} MB).`);
      continue;
    }
    state.uploading += 1;
    renderFiles();
    try {
      const form = new FormData();
      form.append("files", file, file.name);
      const data = await api("/api/files", { method: "POST", body: form });
      state.files.push(...data.files);
    } catch (e) {
      problems.push(e.message);
    } finally {
      state.uploading -= 1;
      renderFiles();
    }
  }
  showError(ui.promptError, problems.join(" "));
  refreshStale();
}

ui.attachBtn.addEventListener("click", () => ui.fileInput.click());
ui.fileInput.addEventListener("change", () => {
  addFiles(ui.fileInput.files);
  ui.fileInput.value = "";
});

let dragDepth = 0;
ui.stepPrompt.addEventListener("dragenter", (e) => {
  if (!e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
  e.preventDefault();
  dragDepth += 1;
  ui.dropzone.classList.add("dragging");
});
ui.stepPrompt.addEventListener("dragover", (e) => {
  if (e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files")) e.preventDefault();
});
ui.stepPrompt.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) ui.dropzone.classList.remove("dragging");
});
ui.stepPrompt.addEventListener("drop", (e) => {
  if (!e.dataTransfer || !e.dataTransfer.files.length) return;
  e.preventDefault();
  dragDepth = 0;
  ui.dropzone.classList.remove("dragging");
  addFiles(e.dataTransfer.files);
});

// --- step 1 → 2: questions ---------------------------------------------------------------

async function askQuestions() {
  if (ui.askBtn.disabled) return; // a request is already running
  const prompt = ui.prompt.value.trim();
  showError(ui.promptError, "");
  if (!prompt) {
    showError(ui.promptError, "Write a prompt first.");
    ui.prompt.focus();
    return;
  }
  if (state.uploading) {
    showError(ui.promptError, "Wait a moment: the files are still being read.");
    return;
  }
  setBusy(ui.askBtn, true, state.files.length ? "Reading your prompt and files…" : "Reading your prompt…");
  try {
    const files = state.files.map((f) => ({ name: f.name, text: f.text }));
    const data = await postJSON("/api/questions", { prompt, files });
    state.analysis = data;
    state.analyzedInput = inputKey();
    state.analyzedFiles = filesKey();
    state.builtKey = null;
    state.answers = new Map();
    for (const d of data.questions) state.answers.set(d.id, { pick: UNANSWERED, text: "" });
    for (const d of data.assumptions) state.answers.set(d.id, { pick: d.default, text: "" });
    renderAnalysis();
    show(ui.stepResult, false);
    show(ui.stepQuestions);
    refreshStale();
    scrollToSection(ui.stepQuestions);
  } catch (e) {
    showError(ui.promptError, e.message);
  } finally {
    setBusy(ui.askBtn, false);
  }
}

function renderAnalysis() {
  const { known, questions, assumptions, context } = state.analysis;

  ui.known.replaceChildren(...known.map((k) => el("li", { text: k })));
  show(ui.knownBox, known.length > 0);

  const facts = context ? context.facts : [];
  const excerpts = context ? context.excerpts : [];
  const attach = context ? context.attach : [];
  const factItems = facts.map((f) => el("li", { text: f }));
  if (excerpts.length) {
    const parts = excerpts.map((e) => `${e.file} (lines ${e.start_line}-${e.end_line})`);
    factItems.push(el("li", { text: `Excerpts used: ${parts.join(", ")}` }));
  }
  if (attach.length) {
    factItems.push(el("li", { text: `Too long to include, attach yourself: ${attach.join(", ")}` }));
  }
  ui.facts.replaceChildren(...factItems);
  show(ui.factsBox, factItems.length > 0);
  show(ui.excerptsToggle, excerpts.length > 0);

  ui.questions.replaceChildren(...questions.map(renderQuestion));
  show(ui.questionsHint, questions.length > 0);
  show(ui.noQuestions, questions.length === 0);

  ui.assumptions.replaceChildren(...assumptions.map(renderAssumption));
  show(ui.assumptionsBox, assumptions.length > 0);

  updateSummary();
}

function pill(label, onclick, { secondary = false, title = "" } = {}) {
  return el("button", {
    type: "button",
    class: secondary ? "pill secondary" : "pill",
    "aria-pressed": "false",
    title,
    text: label,
    onclick,
  });
}

function renderQuestion(d) {
  const item = ui.questionTpl.content.firstElementChild.cloneNode(true);
  item.dataset.id = d.id;
  item.querySelector(".question-text").textContent = d.question;
  const options = item.querySelector(".options");
  options.setAttribute("aria-label", d.question);
  const input = item.querySelector(".custom-input");

  const choose = (pick) => {
    const answer = state.answers.get(d.id);
    // Tapping the selected answer again clears it.
    answer.pick = answer.pick === pick ? UNANSWERED : pick;
    syncPills(item, d);
    if (answer.pick === CUSTOM) input.focus();
    onAnswersChanged();
  };
  d.options.forEach((o, i) => options.append(pill(o.label, () => choose(i), { title: o.effect })));
  options.append(
    pill("Doesn't matter", () => choose(OPEN), {
      secondary: true,
      title: "Leave this open: nothing is added to your prompt about it.",
    }),
    pill("Type my own", () => choose(CUSTOM), { secondary: true }),
  );
  input.addEventListener("input", () => {
    state.answers.get(d.id).text = input.value;
    onAnswersChanged();
  });
  input.setAttribute("aria-label", `Your answer to: ${d.question}`);
  syncPills(item, d);
  return item;
}

function renderAssumption(d) {
  const item = el("li", { class: "assumption" });
  item.dataset.id = d.id;
  const options = el("div", { class: "options", role: "group", "aria-label": d.question });
  const choose = (pick) => {
    state.answers.get(d.id).pick = pick;
    syncPills(item, d);
    onAnswersChanged();
  };
  d.options.forEach((o, i) => options.append(pill(o.label, () => choose(i), { title: o.effect })));
  options.append(
    pill("Doesn't matter", () => choose(OPEN), {
      secondary: true,
      title: "Leave this open: nothing is added to your prompt about it.",
    }),
  );
  item.append(el("span", { class: "assumption-text", text: d.question }), options);
  syncPills(item, d);
  return item;
}

function syncPills(item, d) {
  const { pick } = state.answers.get(d.id);
  const picks = [...d.options.map((_, i) => i), OPEN, CUSTOM];
  item.querySelectorAll(".options .pill").forEach((button, i) => {
    button.setAttribute("aria-pressed", String(picks[i] === pick));
  });
  const custom = item.querySelector(".custom");
  if (custom) show(custom, pick === CUSTOM);
}

function collectAnswers() {
  if (!state.analysis) return [];
  const decisions = [...state.analysis.questions, ...state.analysis.assumptions];
  return decisions.map((d) => {
    const { pick, text } = state.answers.get(d.id);
    const base = { id: d.id, question: d.question };
    if (typeof pick === "number") return { ...base, effect: d.options[pick].effect };
    if (pick === CUSTOM && text.trim()) return { ...base, effect: text.trim(), custom: true };
    return { ...base, effect: null }; // unanswered, or "Doesn't matter"
  });
}

function updateSummary() {
  const questions = state.analysis ? state.analysis.questions : [];
  const answered = questions.filter((d) => {
    const { pick, text } = state.answers.get(d.id);
    return pick !== UNANSWERED && (pick !== CUSTOM || text.trim());
  }).length;
  ui.answerSummary.textContent = questions.length
    ? `${answered} of ${questions.length} answered`
    : "";
}

function onAnswersChanged() {
  updateSummary();
  refreshStale();
}

ui.includeExcerpts.addEventListener("change", refreshStale);

// --- step 2 → 3: the precise prompt -------------------------------------------------------

async function buildPrompt() {
  if (ui.buildBtn.disabled) return; // a request is already running
  const prompt = ui.prompt.value.trim();
  showError(ui.questionsError, "");
  if (!prompt) {
    showError(ui.questionsError, "Your prompt is empty.");
    return;
  }
  setBusy(ui.buildBtn, true, "Writing your prompt…");
  try {
    const filesUnchanged = filesKey() === state.analyzedFiles;
    const body = {
      prompt,
      answers: collectAnswers(),
      include_excerpts: ui.includeExcerpts.checked,
    };
    if (filesUnchanged) body.context = state.analysis.context;
    else body.files = state.files.map((f) => ({ name: f.name, text: f.text }));

    const data = await postJSON("/api/enhance", body);
    state.builtKey = answersKey();
    ui.result.value = data.prompt;
    showError(
      ui.resultNote,
      data.method === "template"
        ? "The model's rewrite didn't pass our checks, so this is your prompt with your answers added as they are."
        : "",
    );
    ui.attachNote.textContent = data.attach.length
      ? `Attach ${data.attach.length === 1 ? "this file" : "these files"} in your AI tool along with the prompt: ${data.attach.join(", ")}`
      : "";
    show(ui.attachNote, data.attach.length > 0);
    ui.copyStatus.textContent = "";
    show(ui.stepResult);
    fitResult(); // measure after showing: hidden elements have no height
    refreshStale();
    scrollToSection(ui.stepResult);
  } catch (e) {
    showError(ui.questionsError, e.message);
  } finally {
    setBusy(ui.buildBtn, false);
  }
}

function fitResult() {
  ui.result.style.height = "auto";
  const max = Math.max(320, window.innerHeight * 0.7);
  ui.result.style.height = `${Math.min(ui.result.scrollHeight + 4, max)}px`;
}

async function copyResult() {
  const text = ui.result.value;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    ui.result.select();
    document.execCommand("copy");
  }
  ui.copyStatus.textContent = "Copied.";
  setTimeout(() => {
    ui.copyStatus.textContent = "";
  }, 2500);
}

function startOver() {
  ui.prompt.value = "";
  state.files = [];
  state.analysis = null;
  state.analyzedInput = null;
  state.analyzedFiles = null;
  state.builtKey = null;
  state.answers = new Map();
  ui.includeExcerpts.checked = true;
  renderFiles();
  [ui.promptError, ui.questionsError].forEach((n) => showError(n, ""));
  show(ui.stepQuestions, false);
  show(ui.stepResult, false);
  window.scrollTo({ top: 0 });
  ui.prompt.focus();
}

// --- wiring ---------------------------------------------------------------------------------

ui.askBtn.addEventListener("click", askQuestions);
ui.reaskBtn.addEventListener("click", askQuestions);
ui.buildBtn.addEventListener("click", buildPrompt);
ui.rebuildBtn.addEventListener("click", buildPrompt);
ui.copyBtn.addEventListener("click", copyResult);
ui.restartBtn.addEventListener("click", startOver);
ui.prompt.addEventListener("input", refreshStale);
ui.prompt.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    askQuestions();
  }
});

async function checkServer() {
  try {
    const health = await api("/api/health");
    Object.assign(state.limits, health.limits || {});
    ui.prompt.maxLength = state.limits.max_prompt_chars;
    if (!health.llm_configured) {
      ui.banner.textContent =
        "This server has no NVIDIA_API_KEY yet. Get a free key at build.nvidia.com, put it in the .env file, and restart the server.";
      show(ui.banner);
    }
  } catch (e) {
    ui.banner.textContent = e.message;
    show(ui.banner);
  }
}

checkServer();
ui.prompt.focus();
