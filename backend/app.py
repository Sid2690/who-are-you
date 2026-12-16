"""Gradio inference API for Name That LLM (CPU-friendly, lazy-loaded classifier)."""
import html
import json
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    # Torch is not needed for this CPU-friendly classifier.
    DEVICE = "cpu"
from scipy.sparse import hstack

try:
    import spaces
    _gpu_decorator = spaces.GPU
except ImportError:
    def _gpu_decorator(fn):
        return fn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model import family_of  # noqa: E402,F401  (required by joblib unpickler)

LAB_META = {
    "claude": {"lab": "Anthropic", "color": "#F97316"},
    "gpt": {"lab": "OpenAI", "color": "#10B981"},
    "gemini": {"lab": "Google", "color": "#3B82F6"},
    "glm": {"lab": "ZAI (GLM)", "color": "#8B5CF6"},
    "qwen": {"lab": "Alibaba (Qwen)", "color": "#06B6D4"},
    "kimi": {"lab": "Moonshot AI", "color": "#EC4899"},
}

CUSTOM_CSS = """
:root { --paper: #f7f8fa; --surface: #ffffff; --ink: #20242a; --muted: #777e88; --line: #e5e8ed; --accent: #526276; --accent-soft: #eef1f5; }
body, .gradio-container { background: var(--paper) !important; color: var(--ink) !important; }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; padding: 30px 26px 56px !important; }
footer { display: none !important; }
#app-shell { gap: 24px; }
.app-header { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding: 2px 0 20px; margin-bottom: 34px; }
.brand-lockup { display:flex; align-items:center; gap:11px; }
.brand-glyph { width:34px; height:34px; display:grid; place-items:center; border:1px solid #d3d9e1; border-radius:9px; color:var(--accent); font:700 17px Georgia,serif; }
.brand-name { font:600 15px/1.2 system-ui,sans-serif; letter-spacing:-.02em; }
.header-meta { color:var(--muted); font-size:12px; letter-spacing:.02em; }
.page-intro { margin: 0 0 25px; }
.eyebrow { text-transform:uppercase; letter-spacing:.14em; font-size:10px; font-weight:700; color:var(--accent); margin:0 0 10px; }
.page-title { font:500 clamp(30px,4vw,42px)/1.08 Georgia,'Times New Roman',serif; letter-spacing:-.035em; margin:0 0 10px; color:var(--ink); }
.page-copy { color:var(--muted); font-size:14px; line-height:1.6; margin:0; max-width:620px; }
.workspace { border:1px solid var(--line) !important; border-radius:14px !important; background:var(--surface) !important; padding:20px !important; box-shadow:0 6px 24px rgba(25,35,25,.035); }
.workspace .form, .workspace label, .workspace span { color:var(--ink); }
textarea { background:#fff !important; color:var(--ink) !important; border:1px solid #dedfd9 !important; border-radius:9px !important; font:14px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace !important; padding:15px !important; box-shadow:none !important; }
textarea:focus { border-color:#8d99a9 !important; box-shadow:0 0 0 3px rgba(82,98,118,.10) !important; }
.input-hint { color:var(--muted); font-size:11px; margin-top:6px; }
button { min-height:40px !important; font-size:13px !important; transition:background .15s ease,border-color .15s ease !important; }
button.primary { background:#343b46 !important; border:1px solid #343b46 !important; border-radius:6px !important; color:white !important; font-weight:550 !important; box-shadow:none !important; }
button.primary:hover { background:#242a33 !important; border-color:#242a33 !important; }
button.secondary { background:white !important; border:1px solid #dfe3e8 !important; border-radius:6px !important; color:#4f5864 !important; box-shadow:none !important; }
button.secondary:hover { background:#f3f5f7 !important; border-color:#ccd2da !important; }
.output-shell { min-height:310px; border:1px solid var(--line); background:#fff; border-radius:14px; padding:20px; }
.empty-state { min-height:265px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; color:#9a9e98; }
.empty-symbol { width:46px; height:46px; border:1px solid var(--line); border-radius:50%; display:grid; place-items:center; font:22px Georgia,serif; color:#7b897c; margin-bottom:15px; }
.empty-title { color:#51574f; font-size:14px; font-weight:600; margin-bottom:5px; }
.empty-copy { font-size:12px; max-width:220px; line-height:1.5; }
.result-topline { display:flex; align-items:center; justify-content:space-between; gap:12px; border-bottom:1px solid var(--line); padding-bottom:16px; margin-bottom:16px; }
.result-label { color:var(--muted); font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:.12em; }
.result-time { color:#9a9e98; font-size:11px; }
.winner-row { display:flex; align-items:center; gap:14px; margin-bottom:17px; }
.brand-mark { flex:none; width:48px; height:48px; display:grid; place-items:center; border-radius:13px; background:var(--accent-soft); color:var(--accent); font:700 17px/1 system-ui,sans-serif; letter-spacing:-.06em; }
.winner-model { color:var(--ink); font:500 25px/1.15 Georgia,'Times New Roman',serif; letter-spacing:-.02em; margin:0 0 4px; overflow-wrap:anywhere; }
.winner-lab { color:var(--muted); font-size:12px; }
.score-row { display:flex; justify-content:space-between; align-items:baseline; color:#777d75; font-size:11px; margin:0 0 7px; }
.score-value { color:var(--accent); font-size:14px; font-weight:700; font-variant-numeric:tabular-nums; }
.score-track { height:5px; border-radius:99px; background:#edf0eb; overflow:hidden; margin-bottom:20px; }
.score-fill { height:100%; background:#718096; border-radius:99px; }
.alternatives-title { color:#6e746c; font-size:10px; text-transform:uppercase; letter-spacing:.1em; font-weight:700; margin-bottom:8px; }
.alt-row { display:grid; grid-template-columns:26px 1fr auto; align-items:center; gap:8px; padding:8px 0; border-top:1px solid #f0f1ed; font-size:12px; }
.alt-rank { color:#a1a59e; font-size:10px; font-variant-numeric:tabular-nums; }
.alt-name { color:#424840; overflow-wrap:anywhere; }
.alt-score { color:#788078; font-variant-numeric:tabular-nums; }
.result-note { color:#959a93; font-size:10px; line-height:1.5; margin-top:16px; padding-top:12px; border-top:1px solid var(--line); }
@media (max-width: 760px) { .gradio-container { padding:18px 14px 36px !important; } .app-header { margin-bottom:26px; } .header-meta { display:none; } .workspace { padding:14px !important; } .output-shell { min-height:220px; } .empty-state { min-height:180px; } }
"""

_LOAD_LOCK = threading.Lock()
_STYLO_MODEL = None
_POOL_BUNDLE = None


def _norm_family(label: str) -> str:
    fam = family_of(label)
    return "qwen" if fam.startswith("qwen") else fam


def _ensure_models():
    """Load model weights lazily on first inference request."""
    global _STYLO_MODEL, _POOL_BUNDLE
    if _STYLO_MODEL is not None:
        return _STYLO_MODEL, _POOL_BUNDLE

    with _LOAD_LOCK:
        if _STYLO_MODEL is None:
            _STYLO_MODEL = joblib.load(HERE / "model.joblib")
            pool_path = HERE / "logreg_222k_bundle.joblib"
            if pool_path.exists():
                _POOL_BUNDLE = joblib.load(pool_path)
    return _STYLO_MODEL, _POOL_BUNDLE


def _forensics_html(ranked_models, latency_ms: float) -> str:
    """Render a compact result with six candidates and inert full-score data."""
    top_model, top_prob = ranked_models[0]
    family = _norm_family(top_model)
    lab_info = LAB_META.get(family, {"lab": family.title(), "color": "#607565"})
    marks = {"claude": "A", "gpt": "◉", "gemini": "G", "glm": "", "qwen": "Q", "kimi": "K"}
    mark = marks.get(family, family[:1].upper())
    alternatives = "".join(
        f"<div class='alt-row'><span class='alt-rank'>{i:02d}</span>"
        f"<span class='alt-name'>{html.escape(name)}</span>"
        f"<span class='alt-score'>{prob * 100:.1f}%</span></div>"
        for i, (name, prob) in enumerate(ranked_models[1:6], start=2)
    )
    score_payload = json.dumps(
        {
            "confidences": [
                {"label": name, "confidence": probability}
                for name, probability in ranked_models
            ]
        },
        separators=(",", ":"),
    )
    score_payload_attr = html.escape(score_payload, quote=True)
    return f"""
    <div class="result-topline">
      <span class="result-label">Attribution result</span>
      <span class="result-time">{latency_ms:.0f} ms</span>
    </div>
    <div class="winner-row">
      <div class="brand-mark" aria-label="{html.escape(lab_info['lab'])} mark">{mark}</div>
      <div><h2 class="winner-model">{html.escape(top_model)}</h2>
      <div class="winner-lab">{html.escape(lab_info['lab'])}</div></div>
    </div>
    <div class="score-row"><span>Relative model score</span><span class="score-value">{top_prob * 100:.1f}%</span></div>
    <div class="score-track"><div class="score-fill" style="width:{min(100, max(0, top_prob * 100)):.1f}%"></div></div>
    <div class="alternatives-title">Other likely matches</div>
    {alternatives}
    <div class="prediction-data" data-prediction="{score_payload_attr}" hidden></div>
    <div class="result-note">Statistical attribution only. Short or edited text can make model identification unreliable.</div>
    """


@_gpu_decorator
def predict(text: str):
    """Estimate which candidate model most resembles the submitted passage."""
    t0 = time.perf_counter()
    clean = (text or "").strip()
    if len(clean.split()) < 20:
        raise gr.Error("Please enter at least 20 words (models trained on 36-274 words).")

    stylo_model, pool_bundle = _ensure_models()
    p_stylo = stylo_model.predict_proba([clean])[0]
    classes = [str(c) for c in stylo_model.classes_]

    if pool_bundle is not None:
        vw, vc, clf = pool_bundle["vw"], pool_bundle["vc"], pool_bundle["model"]
        X = hstack([vw.transform([clean]), vc.transform([clean])]).tocsr()
        p_pool = clf.predict_proba(X)[0]
        pool_classes = [str(c) for c in pool_bundle["classes"]]
        if pool_classes != classes:
            idx_map = {c: i for i, c in enumerate(pool_classes)}
            p_pool = np.array([p_pool[idx_map[c]] for c in classes], dtype=np.float64)
        lp = 0.7 * np.log(np.clip(p_pool, 1e-12, 1.0)) + 0.3 * np.log(np.clip(p_stylo, 1e-12, 1.0))
        probs = np.exp(lp - lp.max())
        probs /= probs.sum()
    else:
        probs = p_stylo

    by_model = {label: float(p) for label, p in zip(classes, probs)}
    sorted_models = sorted(by_model.items(), key=lambda x: -x[1])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    api_result = {
        "confidences": [
            {"label": name, "confidence": probability}
            for name, probability in sorted_models
        ]
    }
    return _forensics_html(sorted_models, latency_ms), api_result


with gr.Blocks(title="Name That LLM", css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:
    gr.HTML(
        """
        <header class="app-header">
          <div class="brand-lockup"><div class="brand-glyph">N</div><div class="brand-name">Name That LLM</div></div>
          <div class="header-meta">Text authorship · 18 model candidates</div>
        </header>
        <section class="page-intro">
          <p class="eyebrow">A small authorship study</p>
          <h1 class="page-title">Who might have written this?</h1>
          <p class="page-copy">Paste a passage to compare its writing patterns against 18 language models. The local classifier runs on this temporary Actions server; no language model is queried.</p>
        </section>
        """
    )

    with gr.Row(elem_id="app-shell", equal_height=True):
        with gr.Column(scale=6, min_width=320):
            with gr.Group(elem_classes=["workspace"]):
                inp = gr.Textbox(
                    lines=14,
                    label="Your text",
                    placeholder="Paste a passage here…\n\nFor a more useful comparison, use a few paragraphs and preserve the original punctuation.",
                    value="",
                    show_label=True,
                )
                gr.HTML("<div class='input-hint'>Best with 36–274 words. Text is processed on this temporary Actions runner.</div>")
                with gr.Row():
                    btn = gr.Button("Identify model", variant="primary", scale=3)
                    clr = gr.Button("Clear", variant="secondary", scale=1)
        with gr.Column(scale=5, min_width=300):
            verdict_html = gr.HTML(
                value="""<div class="empty-state"><div class="empty-symbol">?</div><div class="empty-title">Your result will appear here</div><div class="empty-copy">Paste a passage, then choose Identify model.</div></div>""",
                elem_classes=["output-shell"],
                label="Result",
            )

    verdict_data = gr.JSON(label="Prediction data", visible=False)
    btn.click(predict, inputs=[inp], outputs=[verdict_html, verdict_data])
    clr.click(lambda: ("", """<div class=\"empty-state\"><div class=\"empty-symbol\">?</div><div class=\"empty-title\">Your result will appear here</div><div class=\"empty-copy\">Paste a passage, then choose Identify model.</div></div>"""), outputs=[inp, verdict_html])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
