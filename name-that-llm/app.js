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

const LOGO_BASE = "./assets/logos/";

// One entry per lab in the classifier taxonomy (20 labs). Keys are the lab names
// returned by the backend; the prefix table below is only a fallback for older
// payloads that carry model labels without a `lab` field.
const LABS = {
  Anthropic: { name: "Anthropic", logo: `${LOGO_BASE}anthropic.svg` },
  OpenAI: { name: "OpenAI", logo: `${LOGO_BASE}openai.svg` },
  Google: { name: "Google", logo: `${LOGO_BASE}google.svg` },
  DeepSeek: { name: "DeepSeek", logo: `${LOGO_BASE}deepseek.svg` },
  Alibaba: { name: "Alibaba (Qwen)", logo: `${LOGO_BASE}qwen.svg` },
  Zhipu: { name: "Z.ai (GLM)", logo: `${LOGO_BASE}zai.svg` },
  Meta: { name: "Meta", logo: `${LOGO_BASE}meta.svg` },
  Moonshot: { name: "Moonshot AI", logo: `${LOGO_BASE}moonshotai.svg` },
  xAI: { name: "xAI", logo: `${LOGO_BASE}x.svg` },
  MiniMax: { name: "MiniMax", logo: `${LOGO_BASE}minimax.svg` },
  Xiaomi: { name: "Xiaomi", logo: `${LOGO_BASE}xiaomi.svg` },
  Mistral: { name: "Mistral AI", logo: `${LOGO_BASE}mistralai.svg` },
  NVIDIA: { name: "NVIDIA", logo: `${LOGO_BASE}nvidia.svg` },
  "Thinking Machines": { name: "Thinking Machines", logo: `${LOGO_BASE}thinkingmachines.svg` },
  Amazon: { name: "Amazon", logo: `${LOGO_BASE}amazon.svg` },
  Baidu: { name: "Baidu", logo: `${LOGO_BASE}baidu.svg` },
  ByteDance: { name: "ByteDance", logo: `${LOGO_BASE}bytedance.svg` },
  StepFun: { name: "StepFun", logo: `${LOGO_BASE}stepfun.svg` },
  Tencent: { name: "Tencent", logo: `${LOGO_BASE}tencent.svg` },
  Meituan: { name: "Meituan", logo: `${LOGO_BASE}meituan.svg` },
};

// class-name prefix -> lab, longest prefix first so "gemini" is never read as "gemma".
const LAB_PREFIXES = [
  ["claude", "Anthropic"], ["gpt", "OpenAI"], ["gemini", "Google"], ["gemma", "Google"],
  ["deepseek", "DeepSeek"], ["qwen", "Alibaba"], ["glm", "Zhipu"], ["kimi", "Moonshot"],
  ["grok", "xAI"], ["muse", "Meta"], ["llama", "Meta"], ["minimax", "MiniMax"],
  ["mimo", "Xiaomi"], ["mistral", "Mistral"], ["nemotron", "NVIDIA"], ["inkling", "Thinking Machines"],
  ["ergo", "Amazon"], ["ernie", "Baidu"], ["seed", "ByteDance"], ["step", "StepFun"],
  ["hunyuan", "Tencent"], ["longcat", "Meituan"],
].sort((a, b) => b[0].length - a[0].length);

const GENERIC = { key: "unknown", name: "Unknown lab", logo: `${LOGO_BASE}generic.svg` };

function labFor(candidate) {
  const declared = typeof candidate === "object" && candidate ? candidate.lab : null;
  if (declared && LABS[declared]) return LABS[declared];
  const normalized = String(
    typeof candidate === "object" && candidate ? candidate.label : candidate || "",
  ).toLowerCase();
  const hit = LAB_PREFIXES.find(([prefix]) => normalized.startsWith(prefix));
  if (hit && LABS[hit[1]]) return LABS[hit[1]];
  return GENERIC;
}

const NAME_FIXES = {
  Gpt: "GPT", Glm: "GLM", Nvidia: "NVIDIA", Minimax: "MiniMax", Mimo: "MiMo",
  Ernie: "ERNIE", Oss: "OSS", Qwen: "Qwen", Kimi: "Kimi", Hm: "HM",
};

function prettyModel(label) {
  return String(label || "")
    .split("/")
    .map((part) =>
      part
        .split(/[-_ ]+/)
        .filter(Boolean)
        .map((token) => {
          const titled = token.charAt(0).toUpperCase() + token.slice(1);
          return NAME_FIXES[titled] || titled;
        })
        .join(" "),
    )
    .join(" / ");
}

function providerLogo(provider, className) {
  const image = document.createElement("img");
  image.className = className;
  image.src = provider.logo;
  image.alt = "";
  image.setAttribute("aria-hidden", "true");
  image.loading = "lazy";
  image.decoding = "async";
  image.addEventListener("error", () => { image.hidden = true; }, { once: true });
  return image;
}

function countWords(text) {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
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
  const winnerProvider = labFor(winner);
  const root = document.createDocumentFragment();

  const top = el("div", "result-top");
  top.append(el("span", "result-kicker", "Attribution result"));
  top.append(el("span", "result-latency", `${Math.round(elapsedMs)} ms`));
  root.append(top);

  const winnerRow = el("div", "winner");
  const winnerBadge = el("div", "provider-mark");
  winnerBadge.append(providerLogo(winnerProvider, "provider-logo provider-logo--winner"));
  winnerRow.append(winnerBadge);
  const identity = el("div", "winner-identity");
  identity.append(el("h2", "winner-name", prettyModel(winner.label)));
  identity.append(el("div", "winner-provider", winnerProvider.name));
  winnerRow.append(identity);
  root.append(winnerRow);

  const frontier = modelOutput?.frontier;
  const tokenCount = Number(modelOutput?.tokens || 0);

  if (frontier) {
    const probability = Math.min(1, Math.max(0, Number(frontier.probability || 0)));
    const isFrontier = (frontier.label || (probability >= 0.5 ? "yes" : "no")) === "yes";
    const frontierRow = el("div", isFrontier ? "frontier-row frontier-row--yes" : "frontier-row frontier-row--no");
    const frontierText = el("div", "frontier-text");
    frontierText.append(el("span", "frontier-label", "Frontier model"));
    frontierText.append(el(
      "span",
      "frontier-note",
      "Fable, Opus 5 and newer, GPT Astra",
    ));
    frontierRow.append(frontierText);
    const verdict = el("span", isFrontier ? "frontier-badge frontier-badge--yes" : "frontier-badge frontier-badge--no", isFrontier ? "yes" : "no");
    frontierRow.append(verdict);
    frontierRow.append(el("strong", "frontier-value", `${Math.round(probability * 100)}%`));
    const frontierTrack = el("div", "frontier-track");
    const frontierFill = el("div", isFrontier ? "frontier-fill frontier-fill--yes" : "frontier-fill frontier-fill--no");
    frontierFill.style.width = `${(probability * 100).toFixed(1)}%`;
    frontierTrack.append(frontierFill);
    frontierRow.append(frontierTrack);
    root.append(frontierRow);
  }

  if (tokenCount) {
    const windows = Number(modelOutput?.windows || 1);
    const meta = el("div", "pill-row");
    meta.append(el("span", "pill", `${tokenCount} tokens · ${windows} window${windows === 1 ? "" : "s"}`));
    meta.append(el("span", "pill", `${candidates.length} classes scored`));
    root.append(meta);
  }

  const score = Number(winner.confidence || 0);
  const scoreLine = el("div", "score-line");
  scoreLine.append(el("span", "", "Relative model score"));
  scoreLine.append(el("strong", "", `${(score * 100).toFixed(1)}%`));
  root.append(scoreLine);
  const track = el("div", "score-track");
  const fill = el("div", "score-fill");
  fill.style.width = `${Math.min(100, Math.max(0, score * 100))}%`;
  track.append(fill);
  root.append(track);

  // The backend sends lab probabilities straight from the model's lab head; older
  // payloads only carry per-model scores, so fall back to summing them by lab.
  let labScores;
  if (Array.isArray(modelOutput?.labs) && modelOutput.labs.length) {
    labScores = modelOutput.labs
      .map((entry) => ({ provider: labFor({ lab: entry.lab, label: entry.lab }), confidence: Math.max(0, Number(entry.confidence || 0)) }))
      .sort((a, b) => b.confidence - a.confidence);
  } else {
    const labTotals = new Map();
    for (const candidate of candidates) {
      const provider = labFor(candidate);
      const confidence = Math.max(0, Number(candidate.confidence || 0));
      const current = labTotals.get(provider.name) || { provider, confidence: 0 };
      current.confidence += confidence;
      labTotals.set(provider.name, current);
    }
    labScores = [...labTotals.values()].sort((a, b) => b.confidence - a.confidence);
  }
  root.append(el("h3", "section-heading", "AI lab probability"));
  root.append(el(
    "p",
    "section-note",
    `Lab scores come from the classifier's own lab head across ${candidates.length} model classes.`,
  ));
  const labList = el("div", "lab-list");
  for (const lab of labScores.slice(0, 8)) {
    const row = el("div", "lab-row");
    const logoBox = el("div", "lab-logo-box");
    logoBox.append(providerLogo(lab.provider, "lab-logo"));
    row.append(logoBox);
    row.append(el("span", "lab-name", lab.provider.name));
    row.append(el("strong", "lab-score", `${(lab.confidence * 100).toFixed(1)}%`));
    const labTrack = el("div", "lab-track");
    const labFill = el("div", "lab-fill");
    labFill.style.width = `${Math.min(100, Math.max(0, lab.confidence * 100))}%`;
    labTrack.append(labFill);
    row.append(labTrack);
    labList.append(row);
  }
  root.append(labList);

  root.append(el("h3", "section-heading model-heading", "Top 8 candidate models"));
  const modelList = el("div", "model-list");
  for (const [index, candidate] of candidates.slice(0, 8).entries()) {
    const provider = labFor(candidate);
    const row = el("div", "candidate");
    row.append(el("span", "candidate-rank", String(index + 1).padStart(2, "0")));
    const logoBox = el("div", "candidate-logo-box");
    logoBox.append(providerLogo(provider, "candidate-logo"));
    row.append(logoBox);
    const details = el("div", "candidate-details");
    details.append(el("span", "candidate-name", prettyModel(candidate.label)));
    details.append(el("span", "candidate-lab", provider.name));
    row.append(details);
    row.append(el("span", "candidate-score", `${(Number(candidate.confidence || 0) * 100).toFixed(1)}%`));
    modelList.append(row);
  }
  root.append(modelList);

  if (!frontier) {
    root.append(el("p", "result-note", "This backend did not return a frontier score — it is running an older classifier. Restart the Temporary 6-hour model server workflow to get the 41-class Peregrine-1 backend."));
  }

  root.append(el("p", "result-disclaimer", "Statistical attribution only. The classifier knows 41 model classes across 20 labs; text from any other model, or from a person, is still assigned to one of them."));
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
  const root = parsed;
  const scoreData = root.querySelector(".prediction-data")?.getAttribute("data-prediction");
  if (scoreData) {
    try {
      const modelOutput = JSON.parse(scoreData);
      if (Array.isArray(modelOutput?.confidences) && modelOutput.confidences.length) return modelOutput;
    } catch (_) {
      // Fall through to the compact legacy HTML scores below.
    }
  }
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

passage.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "Enter") {
    event.preventDefault();
    identifyButton.click();
  }
});

identifyButton.addEventListener("click", async () => {
  const text = passage.value.trim();
  if (countWords(text) < 20) {
    showError("Please paste at least 20 words — the classifier reads 320-token windows, and short samples are unreliable.");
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
