// Aerial VQA demo page. Talks to src/demo/server.py; every piece of text is set with textContent.
"use strict";

const SPLIT_NAMES = { test: "Test · same region", test_phili: "Philadelphia · unseen city" };
const SPLIT_PLACES = { test: "Test region", test_phili: "Philadelphia" };
const KINDS = { presence: "presence", comp: "comparison", area: "area", count: "count" };
const WRITERS = {
  code: ["rgba(86,180,233,.35)", "written by code"],
  llm: ["rgba(240,200,60,.40)", "LLM, checked by code"],
  template: ["rgba(160,168,178,.35)", "fixed template (no LLM, or its text failed a check)"],
};

const state = { meta: null, tiles: [], split: null, tile: null, questions: [], row: null,
                answer: null, view: "map", revealed: false, writers: false, busy: false };
const $ = (id) => document.getElementById(id);

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

// "101 to 1000 square meters" -> "101–1000 m²"
function short(text) {
  return String(text).replace(/(\d+) to (\d+)/, "$1–$2").replace(/ square meters/, " m²");
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

// ---------------------------------------------------------------- picking

function renderSplits() {
  const box = $("split-toggle");
  box.replaceChildren(...state.meta.splits.map((split) => el("button", {
    type: "button", text: SPLIT_NAMES[split] || split, "aria-pressed": String(split === state.split),
    onclick: () => pickSplit(split) })));
}

function renderTiles() {
  const tiles = state.tiles.filter((t) => t.split === state.split);
  const strips = tiles.filter((t) => t.strip).length;
  $("split-label").textContent = `${tiles.length} tiles` + (strips ? ` · ${strips} with strips` : "");
  $("tile-grid").replaceChildren(...tiles.map((t) => {
    const button = el("button", { type: "button", class: "tile-btn", "aria-pressed": String(t.img_id === state.tile),
      "aria-label": `Tile ${t.img_id}` + (t.strip ? ", with a black no-data strip" : ""), onclick: () => pickTile(t.img_id) },
      [el("img", { src: `/api/images/tile/${t.img_id}`, alt: "" })]);
    if (t.strip) button.append(el("span", { class: "strip", text: "strip" }));
    return button;
  }));
}

function renderQuestions() {
  const showcase = state.questions.filter((q) => q.showcase);
  const others = state.questions.filter((q) => !q.showcase);
  $("q-list").replaceChildren(...showcase.map((q) => el("button", {
    type: "button", class: "q-btn", "aria-pressed": String(q.row === state.row), onclick: () => pickRow(q.row) }, [
    el("span", { class: "star", text: "★", "aria-label": "precomputed" }),
    el("span", { class: "text", text: q.question }),
    el("span", { class: "kind", text: KINDS[q.type] || q.type })])));
  const select = $("more-q");
  select.replaceChildren(el("option", { value: "", text: `Choose one of ${others.length} more…` }),
    ...others.map((q) => el("option", { value: String(q.row), text: `${q.question} (${KINDS[q.type] || q.type})` })));
  select.value = others.some((q) => q.row === state.row) ? String(state.row) : "";
}

async function pickSplit(split) {
  state.split = split;
  renderSplits();
  const first = state.tiles.find((t) => t.split === split);
  if (first) await pickTile(first.img_id);
}

async function pickTile(imgId) {
  state.tile = imgId;
  state.questions = await api(`/api/tiles/${imgId}/questions`);
  state.row = state.questions.length ? state.questions[0].row : null;
  $("interpret-note").hidden = true;
  renderTiles();
  renderQuestions();
  if (!state.answer || state.answer.img_id !== imgId) showTileOnly();
}

function pickRow(row) {
  state.row = row;
  renderQuestions();
}

function showTileOnly() {
  $("main-image").src = `/api/images/tile/${state.tile}`;
  $("main-image").alt = `Aerial tile ${state.tile}`;
  $("image-tag").textContent = `tile ${state.tile} · ${SPLIT_PLACES[state.split] || state.split}`;
}

// ---------------------------------------------------------------- free-form

async function interpret(event) {
  event.preventDefault();
  const note = $("interpret-note");
  const text = $("free").value;
  note.hidden = false;
  note.className = "note";
  note.textContent = "Interpreting…";
  try {
    const result = await api("/api/interpret", { img_id: state.tile, text });
    if (result.row === null) {
      note.className = "note bad";
      note.textContent = result.detail;
      return;
    }
    pickRow(result.row);
    note.replaceChildren("Interpreted as ", el("strong", { text: `“${result.question}”` }),
      result.how === "exact" ? " · exact match. Press Ask." : " · chosen by the LLM from this tile's questions. Check it, then press Ask.");
  } catch (error) {
    note.className = "note bad";
    note.textContent = "Could not reach the server.";
  }
}

// ---------------------------------------------------------------- answering

async function ask() {
  if (state.row === null || state.busy) return;
  const showcase = state.questions.some((q) => q.row === state.row && q.showcase);
  state.busy = true;
  $("ask").disabled = true;
  $("loading-text").textContent = showcase ? "Loading the precomputed answer…" : "Running live on this laptop (about 5 s)…";
  $("loading").hidden = false;
  try {
    state.answer = await api("/api/ask", { row: state.row });
    state.revealed = false;
    renderAnswer();
  } catch (error) {
    $("answer").textContent = "Something went wrong";
    $("answer-q").textContent = String(error.message || error);
  } finally {
    state.busy = false;
    $("ask").disabled = false;
    $("loading").hidden = true;
  }
}

function renderImage() {
  const a = state.answer;
  const map = state.view === "map" && a;
  $("view-map").setAttribute("aria-pressed", String(state.view === "map"));
  $("view-tile").setAttribute("aria-pressed", String(state.view !== "map"));
  if (!a) return showTileOnly();
  $("main-image").src = map ? a.occlusion_image : `/api/images/tile/${a.img_id}`;
  $("main-image").alt = map ? `Occlusion map over tile ${a.img_id}` : `Aerial tile ${a.img_id}`;
  $("image-tag").textContent = `tile ${a.img_id} · ${SPLIT_PLACES[a.split] || a.split}`;
}

function renderAnswer() {
  const a = state.answer;
  const isCount = a.qtype === "count";
  $("answer").textContent = isCount ? `${a.answer} object${a.answer === "1" ? "" : "s"}` : short(a.answer);
  $("answer-q").textContent = `“${a.question}” · ${KINDS[a.qtype] || a.qtype} question`;
  $("conf").hidden = a.confidence === null;
  if (a.confidence !== null) {
    $("conf-fill").style.width = `${Math.round(a.confidence * 100)}%`;
    $("conf-text").textContent = `${Math.round(a.confidence * 100)}% confidence`;
  }
  $("warn").hidden = !a.warning;
  $("ok").hidden = a.warning;
  const k = a.neighbours.length;
  const reason = isCount
    ? `The count is outside the true counts of the similar cases (${a.count_range[0]}–${a.count_range[1]}).`
    : `Only ${a.agree} of the ${k} similar cases have this answer as their true answer.`;
  $("warn-text").replaceChildren(el("strong", { text: "Uncertain. " }), reason);
  const timing = Object.entries(a.seconds).map(([name, s]) => `${name} ${s.toFixed(1)} s`).join(", ");
  $("how").textContent = (a.precomputed ? "Precomputed on the GPU." : `Computed live on this laptop${timing ? `: ${timing}` : ""}.`) +
    " No warning does not mean an answer is right.";
  $("truth-btn").hidden = false;
  renderTruth();
  renderImage();
  renderNeighbours();
  renderExplanation();
}

function renderTruth() {
  const a = state.answer;
  $("truth").hidden = !state.revealed;
  $("truth-btn").textContent = state.revealed ? "Hide the true answer" : "Reveal the true answer";
  if (!state.revealed) return;
  $("truth-answer").textContent = a.qtype === "count" ? a.truth : short(a.truth);
  const verdict = $("truth-verdict");
  if (a.correct) {
    verdict.className = "small right";
    verdict.textContent = a.warning ? "The model was right, though the warning fired." : "The model was right.";
  } else {
    verdict.className = "small wrong";
    verdict.textContent = a.warning ? "The model was wrong, and the warning caught it." : "The model was wrong, and no warning fired.";
  }
}

function renderNeighbours() {
  const a = state.answer;
  const isCount = a.qtype === "count";
  $("neighbours-panel").hidden = false;
  $("dots").replaceChildren(...a.neighbours.map((n) => el("span", { class: n.agrees ? "dot on" : "dot" })));
  $("agree-text").replaceChildren(...(isCount
    ? [`True counts of the similar cases: ${a.count_range[0]}–${a.count_range[1]} · the warning fires when the count is outside`]
    : [el("strong", { text: `${a.agree} of ${a.neighbours.length}` }),
       ` have the model's answer as their true answer · the warning fires below ${a.min_agree}`]));
  $("n-grid").replaceChildren(...a.neighbours.map((n) => el("div", { class: n.agrees ? "n-card agrees" : "n-card" }, [
    n.has_thumb ? el("img", { src: `/api/images/thumb/${n.img_id}`, alt: `Training tile ${n.img_id}`, loading: "lazy" })
                : el("div", { class: "muted xs", text: "no picture" }),
    el("div", { class: "body" }, [
      el("span", { class: "xs muted", text: `#${n.rank} · ${n.agrees ? "agrees" : "differs"}` }),
      el("span", { class: "answer", text: isCount ? n.answer : short(n.answer) }),
      el("span", { class: "q", text: n.question })])])));
}

function renderExplanation() {
  const a = state.answer;
  $("explain-panel").hidden = false;
  const p = $("explanation");
  p.className = state.writers ? "explanation show" : "explanation";
  p.replaceChildren(...a.parts.flatMap((part, i) => [i ? " " : "", el("span", { class: part.who, text: part.text })]));
  $("writers-btn").textContent = state.writers ? "Hide who wrote what" : "Show who wrote what";
  $("writers-btn").setAttribute("aria-pressed", String(state.writers));
  const used = [...new Set(a.parts.map((part) => part.who))];
  $("writers-legend").hidden = !state.writers;
  $("writers-legend").replaceChildren(...used.map((who) => el("span", {}, [
    el("i", { style: `background: ${WRITERS[who][0]}` }), WRITERS[who][1]])));
}

// ---------------------------------------------------------------- start

function renderStats() {
  $("about").replaceChildren(...state.meta.key_results.map((r) => el("div", {}, [
    el("div", { class: "value", text: r.value }), el("div", { class: "xs muted", text: r.label })])));
}

async function start() {
  [state.meta, state.tiles] = await Promise.all([api("/api/meta"), api("/api/tiles")]);
  if (!state.meta.llm) $("free").placeholder = "Offline: type a listed question exactly";
  renderStats();
  $("free-form").addEventListener("submit", interpret);
  $("ask").addEventListener("click", ask);
  $("more-q").addEventListener("change", (e) => { if (e.target.value !== "") pickRow(Number(e.target.value)); });
  $("view-map").addEventListener("click", () => { state.view = "map"; renderImage(); });
  $("view-tile").addEventListener("click", () => { state.view = "tile"; renderImage(); });
  $("truth-btn").addEventListener("click", () => { state.revealed = !state.revealed; renderTruth(); });
  $("writers-btn").addEventListener("click", () => { state.writers = !state.writers; if (state.answer) renderExplanation(); });
  renderImage();
  await pickSplit(state.meta.splits[0]);
}

start().catch((error) => { $("answer").textContent = "Could not load the demo"; $("answer-q").textContent = String(error); });
