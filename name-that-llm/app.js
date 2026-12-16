async function getPredictUrl() {
  let response;
  let config;
  try {
    response = await fetch(`./backend.json?v=${Date.now()}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    config = await response.json();
  } catch (_) {
    throw new Error("The GitHub Actions backend is not configured. Start the Temporary 6-hour model server workflow.");
  }

  if (config?.mode !== "actions" || !config.backend_url) {
    throw new Error("The GitHub Actions backend is not active. Start the Temporary 6-hour model server workflow.");
  }
  const expiresAt = Date.parse(config.expires_at || "");
  if (!Number.isFinite(expiresAt) || Date.now() >= expiresAt) {
    throw new Error("The temporary GitHub Actions server is offline or expired. Start its workflow again.");
  }
  return `${config.backend_url.replace(/\/+$/, "")}/gradio_api/call/predict`;
}

const passage = document.querySelector("#passage");
const wordCount = document.querySelector("#word-count");
const identifyButton = document.querySelector("#identify");
const clearButton = document.querySelector("#clear");
const emptyState = document.querySelector("#empty-state");
const loadingState = document.querySelector("#loading-state");
const errorState = document.querySelector("#error-state");
const resultState = document.querySelector("#result-state");

const PROVIDERS = {
  claude: { name: "Anthropic", mark: "A" },
  gpt: { name: "OpenAI", mark: "◉" },
  gemini: { name: "Google", mark: "G" },
  glm: { name: "Z.ai (GLM)", mark: "Z" },
  qwen: { name: "Alibaba (Qwen)", mark: "Q" },
  kimi: { name: "Moonshot AI", mark: "K" },
};

function countWords(text) {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function providerFor(modelName) {
  const family = String(modelName || "").toLowerCase().split("-")[0];
  return PROVIDERS[family] || { name: family ? family.toUpperCase() : "Model", mark: "•" };
}

function setBusy(isBusy) {
  identifyButton.disabled = isBusy;
  identifyButton.querySelector(".button-label").textContent = isBusy ? "Analyzing…" : "Identify model";
  loadingState.hidden = !isBusy;
  emptyState.hidden = isBusy || !resultState.hidden || Boolean(errorState.textContent);
  if (isBusy) {
    resultState.hidden = true;
    errorState.hidden = true;
  }
}

function showError(message) {
  loadingState.hidden = true;
  emptyState.hidden = true;
  resultState.hidden = true;
  errorState.textContent = message;
  errorState.hidden = false;
  identifyButton.disabled = false;
  identifyButton.querySelector(".button-label").textContent = "Identify model";
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderResult(modelOutput, elapsedMs) {
  const candidates = Array.isArray(modelOutput?.confidences) ? [...modelOutput.confidences] : [];
  candidates.sort((a, b) => Number(b.confidence || 0) - Number(a.confidence || 0));
  if (!candidates.length) throw new Error("The model returned no candidate scores. Please try again.");

  const winner = candidates[0];
  const provider = providerFor(winner.label);
  const root = document.createDocumentFragment();

  const top = el("div", "result-top");
  top.append(el("span", "result-kicker", "Attribution result"));
  top.append(el("span", "result-latency", `${Math.round(elapsedMs)} ms`));
  root.append(top);

  const winnerRow = el("div", "winner");
  winnerRow.append(el("div", "provider-mark", provider.mark));
  const identity = el("div", "winner-identity");
  identity.append(el("h2", "winner-name", winner.label));
  identity.append(el("div", "winner-provider", provider.name));
  winnerRow.append(identity);
  root.append(winnerRow);

  const scoreLine = el("div", "score-line");
  scoreLine.append(el("span", "", "Relative model score"));
  const score = Number(winner.confidence || 0);
  scoreLine.append(el("strong", "", `${(score * 100).toFixed(1)}%`));
  root.append(scoreLine);

  const track = el("div", "score-track");
  const fill = el("div", "score-fill");
  fill.style.width = `${Math.min(100, Math.max(0, score * 100))}%`;
  track.append(fill);
  root.append(track);

  root.append(el("h3", "alternatives-heading", "Other likely matches"));
  for (const [index, candidate] of candidates.slice(1, 5).entries()) {
    const row = el("div", "candidate");
    row.append(el("span", "candidate-rank", String(index + 2).padStart(2, "0")));
    row.append(el("span", "candidate-name", candidate.label));
    row.append(el("span", "candidate-score", `${(Number(candidate.confidence || 0) * 100).toFixed(1)}%`));
    root.append(row);
  }

  root.append(el("p", "result-disclaimer", "Statistical attribution only. Short or edited passages can make model identification unreliable."));
  resultState.replaceChildren(root);
  resultState.hidden = false;
  loadingState.hidden = true;
  emptyState.hidden = true;
  errorState.hidden = true;
  identifyButton.disabled = false;
  identifyButton.querySelector(".button-label").textContent = "Identify model";
}

function parseActionHtml(markup) {
  // Older running backend revisions returned a styled HTML result as their
  // only API output. Parse it inertly for backwards compatibility; never inject
  // that HTML into the live page.
  const parsed = new DOMParser().parseFromString(markup, "text/html");
  const root = parsed.body;
  const readScore = (node) => {
    const score = Number.parseFloat(node?.textContent?.replace("%", ""));
    return Number.isFinite(score) ? score / 100 : null;
  };
  const label = root.querySelector(".winner-model")?.textContent?.trim();
  const confidence = readScore(root.querySelector(".score-value"));
  if (!label || confidence === null) return null;

  const confidences = [{ label, confidence }];
  for (const row of root.querySelectorAll(".alt-row")) {
    const name = row.querySelector(".alt-name")?.textContent?.trim();
    const score = readScore(row.querySelector(".alt-score"));
    if (name && score !== null) confidences.push({ label: name, confidence: score });
  }
  return { confidences };
}

async function callBackend(text) {
  const startedAt = performance.now();
  const predictUrl = await getPredictUrl();
  const startResponse = await fetch(predictUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data: [text] }),
  });
  if (!startResponse.ok) throw new Error(`The Actions model backend could not start a prediction (HTTP ${startResponse.status}).`);
  const { event_id: eventId } = await startResponse.json();
  if (!eventId) throw new Error("The Actions backend did not return a prediction job ID.");

  const resultResponse = await fetch(`${predictUrl}/${encodeURIComponent(eventId)}`, {
    headers: { Accept: "text/event-stream" },
  });
  if (!resultResponse.ok) throw new Error(`The Actions backend prediction failed (HTTP ${resultResponse.status}).`);
  const streamText = await resultResponse.text();
  const blocks = streamText.split(/\r?\n\r?\n/);
  for (const block of blocks) {
    const lines = block.split(/\r?\n/);
    const event = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
    const dataLine = lines.find((line) => line.startsWith("data:"));
    if (!dataLine) continue;
    const payload = JSON.parse(dataLine.slice(5).trim());
    if (event === "error") throw new Error(typeof payload === "string" ? payload : "The model could not analyze this passage.");
    if (event === "complete") return { outputs: payload, elapsedMs: performance.now() - startedAt };
  }
  throw new Error("The model response ended before a result was returned. Please try again.");
}

passage.addEventListener("input", () => {
  const count = countWords(passage.value);
  wordCount.textContent = `${count} ${count === 1 ? "word" : "words"}`;
});

identifyButton.addEventListener("click", async () => {
  const text = passage.value.trim();
  if (countWords(text) < 20) {
    showError("Please paste at least 20 words. The model was trained on passages of about 36–274 words.");
    return;
  }
  errorState.textContent = "";
  setBusy(true);
  try {
    const { outputs, elapsedMs } = await callBackend(text);
    const outputValues = Array.isArray(outputs) ? outputs : [outputs];
    let modelOutput = outputValues.find(
      (value) => value && typeof value === "object" && Array.isArray(value.confidences),
    );
    if (!modelOutput) {
      const htmlOutput = outputValues.find(
        (value) => typeof value === "string" && value.includes("winner-model"),
      );
      if (htmlOutput) modelOutput = parseActionHtml(htmlOutput);
    }
    if (!modelOutput) throw new Error("The Actions backend returned an unexpected result. Restart its workflow and try again.");
    renderResult(modelOutput, elapsedMs);
  } catch (error) {
    showError(error?.message || "Something went wrong while contacting the model.");
  }
});

clearButton.addEventListener("click", () => {
  passage.value = "";
  wordCount.textContent = "0 words";
  errorState.textContent = "";
  resultState.replaceChildren();
  resultState.hidden = true;
  errorState.hidden = true;
  loadingState.hidden = true;
  emptyState.hidden = false;
  identifyButton.disabled = false;
  identifyButton.querySelector(".button-label").textContent = "Identify model";
  passage.focus();
});
