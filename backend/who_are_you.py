"""Who Are You: which model wrote this text?

Self-contained inference for the **Who Are You** attribution classifier: a ModernBERT-large
encoder with four heads (model class, lab, version, frontier).

    from who_are_you import WhoAreYou
    clf = WhoAreYou("Sidhu2690/Who_Are_You")         # or a local folder
    clf("some text")["model"]                        # {"claude-opus/fable": 0.42, ...}

    clf = WhoAreYou("."); clf.pool([t1, t2, t3])      # samples from ONE model: more accurate

Only numpy, torch, transformers, tokenizers and safetensors are needed.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import ModernBertConfig, ModernBertModel

WINDOW = 320          # tokens per window
FILES = ("model.safetensors", "taxonomy.json")


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def clean(t):
    """Same text cleaning used at training time."""
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    if "</think>" in t:
        t = t.split("</think>")[-1]
    t = t.split("<think>")[0]
    t = re.sub(r"<arena-system-message>.*?</arena-system-message>", "", t, flags=re.S)
    t = re.sub("[\u200b\u200c\u200d\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    t = re.sub(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]{100,}", "", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


class WhoAreYouClassifier(nn.Module):
    """ModernBERT encoder + mean pooling + four linear heads (matches the checkpoint exactly)."""

    def __init__(self, config: ModernBertConfig, n_class: int, n_lab: int, n_version: int):
        super().__init__()
        self.enc = ModernBertModel(config)
        h = config.hidden_size
        self.proj = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Dropout(0.1))
        self.head_class = nn.Linear(h, n_class)
        self.head_lab = nn.Linear(h, n_lab)
        self.head_version = nn.Linear(h, n_version)
        self.head_frontier = nn.Linear(h, 1)

    def forward(self, input_ids, attention_mask):
        x = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        z = self.proj((x * m).sum(1) / m.sum(1))
        return self.head_class(z), self.head_lab(z), self.head_version(z), self.head_frontier(z).squeeze(-1)


class WhoAreYou:
    def __init__(self, folder: str = ".", device: str | None = None):
        if not os.path.isdir(folder):
            from huggingface_hub import snapshot_download
            folder = snapshot_download(folder)
        self.folder = folder
        tax = json.load(open(os.path.join(folder, "taxonomy.json")))
        self.class_names = tax["classes"]
        self.lab_names = tax["labs"]
        self.version_names = tax["versions"]
        self.prior = np.maximum(np.array(tax["class_prior"], dtype=float), 1e-6)
        self.V_CLASS = np.array([self.class_names.index(tax["version_class"][v]) if v in tax["version_class"] else -1
                                 for v in self.version_names])
        self.V_LAB = np.array([self.lab_names.index(tax["version_lab"][v]) for v in self.version_names])
        self.V_FRONT = np.array([float(v in set(tax["frontier"])) for v in self.version_names])
        self.CLASS_LAB = np.array([self.lab_names.index(tax["class_lab"][c]) for c in self.class_names])

        self.cal = {"variant": "mix", "tau": 0.0, "temperature": 1.0, "lab": "classes", "frontier": "versions"}
        cal_path = os.path.join(folder, "calibration.json")
        if os.path.exists(cal_path):
            self.cal.update(json.load(open(cal_path)))

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = ModernBertConfig.from_pretrained(folder, reference_compile=False, attn_implementation="sdpa")
        self.cfg = cfg
        self.model = WhoAreYouClassifier(cfg, len(self.class_names), len(self.lab_names), len(self.version_names))
        from safetensors.torch import load_file
        state = load_file(os.path.join(folder, "model.safetensors"))
        missing, unexpected = self.model.load_state_dict(state, strict=True), None
        self.model.to(self.device).eval()
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))

    # ---- pieces of the scoring pipeline -------------------------------------------------
    def _class_probs(self, c, v):
        head = softmax(c)
        pv = softmax(v)
        summed = np.stack([pv[:, self.V_CLASS == k].sum(1) for k in range(len(self.class_names))], 1)
        summed /= summed.sum(1, keepdims=True)
        return {"head": head, "versions": summed, "mix": (head + summed) / 2}[self.cal["variant"]]

    def _adjust(self, p):
        z = (np.log(p + 1e-9) - self.cal["tau"] * np.log(self.prior)) / self.cal["temperature"]
        return softmax(z)

    def _lab_probs(self, lab_raw, p_class):
        how = self.cal["lab"]
        if how == "head":
            return softmax(lab_raw)
        if how == "versions":
            return p_class  # replaced by caller when needed
        return np.stack([p_class[:, self.CLASS_LAB == k].sum(1) for k in range(len(self.lab_names))], 1)

    def _frontier(self, front_raw, v):
        if self.cal["frontier"] == "head":
            return 1 / (1 + np.exp(-front_raw))
        return softmax(v)[:, self.V_FRONT == 1].sum(1)

    def _windows(self, text):
        ids = self.tok.encode(clean(text), add_special_tokens=False).ids
        cuts = [ids[i:i + WINDOW] for i in range(0, len(ids), WINDOW)]
        if len(cuts) > 1 and len(cuts[-1]) < WINDOW // 2:      # do not judge a stub on its own
            cuts[-1] = ids[-WINDOW:]
        return [[self.cfg.cls_token_id, *c, self.cfg.sep_token_id] for c in cuts if c]

    @torch.no_grad()
    def __call__(self, text: str) -> dict:
        wins = self._windows(text)
        if not wins:
            raise ValueError("no text to classify")
        outs = [[], [], [], []]
        for start in range(0, len(wins), 16):
            part = wins[start:start + 16]
            width = max(map(len, part))
            x = torch.full((len(part), width), self.cfg.pad_token_id, dtype=torch.long)
            m = torch.zeros_like(x)
            for r, w in enumerate(part):
                x[r, :len(w)] = torch.tensor(w)
                m[r, :len(w)] = 1
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                res = self.model(x.to(self.device), m.to(self.device))
            for k in range(4):
                outs[k].append(res[k].float().cpu().numpy())
        outs = [np.concatenate(o) for o in outs]
        weight = np.array([len(w) for w in wins], dtype=float)
        weight /= weight.sum()

        p = self._adjust(self._class_probs(outs[0], outs[2]))
        if self.cal["lab"] == "versions":
            pv = softmax(outs[2])
            lab = np.stack([pv[:, self.V_LAB == k].sum(1) for k in range(len(self.lab_names))], 1)
        else:
            lab = self._lab_probs(outs[1], p)
        front = self._frontier(outs[3], outs[2])
        model = weight @ p
        return {
            "model": dict(zip(self.class_names, model.tolist())),
            "lab": dict(zip(self.lab_names, (weight @ lab).tolist())),
            "frontier": float(weight @ front),
            "tokens": sum(len(w) - 2 for w in wins),
            "windows": len(wins),
        }

    @staticmethod
    def pool(results: list[dict]) -> dict:
        """Several samples believed to come from one model: geometric mean of probabilities."""
        def mix(key):
            names = list(results[0][key])
            logp = np.mean([np.log(np.array([r[key][n] for n in names]) + 1e-9) for r in results], axis=0)
            p = np.exp(logp - logp.max())
            return dict(zip(names, (p / p.sum()).tolist()))

        front = np.clip([r["frontier"] for r in results], 1e-6, 1 - 1e-6)
        odds = np.mean(np.log(front / (1 - front)))
        return {"model": mix("model"), "lab": mix("lab"), "frontier": float(1 / (1 + np.exp(-odds))),
                "tokens": sum(r["tokens"] for r in results), "windows": sum(r["windows"] for r in results)}

    @staticmethod
    def show(name: str, r: dict) -> None:
        top = sorted(r["model"].items(), key=lambda kv: -kv[1])[:5]
        lab = sorted(r["lab"].items(), key=lambda kv: -kv[1])[:3]
        print(f"\n== {name} ({r['tokens']} tokens)")
        print("model:    " + ", ".join(f"{k} {v:.0%}" for k, v in top))
        print("lab:      " + ", ".join(f"{k} {v:.0%}" for k, v in lab))
        print(f"frontier: {'yes' if r['frontier'] >= 0.5 else 'no'} (p={r['frontier']:.2f})")
        if r["tokens"] < 80:
            print("note: very short text, treat this as a guess")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Who Are You — which model wrote this?")
    ap.add_argument("files", nargs="*", help="text files (omit to read stdin)")
    ap.add_argument("--model", default=".", help="local folder or hub repo id")
    ap.add_argument("--device", default=None, help="cuda / cpu")
    ap.add_argument("--together", action="store_true", help="all files come from one model: pool them")
    a = ap.parse_args()
    clf = WhoAreYou(a.model, a.device)
    if not a.files:
        WhoAreYou.show("stdin", clf(__import__("sys").stdin.read()))
        return
    results = []
    for f in a.files:
        r = clf(open(f, encoding="utf-8", errors="replace").read())
        results.append(r)
        WhoAreYou.show(f, r)
    if a.together and len(results) > 1:
        WhoAreYou.show(f"all {len(results)} files together", WhoAreYou.pool(results))


if __name__ == "__main__":
    main()


# Earlier releases shipped this class as `Peregrine`; the alias keeps old imports working.
Peregrine = WhoAreYou
PeregrineClassifier = WhoAreYouClassifier
