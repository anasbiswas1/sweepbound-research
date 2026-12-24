"""Optional language front end (plan v1, Section 4.9; claim D1) and the LLM-only planner baseline B8.

An operator writes the mission intent in plain words. A local open model reads it and answers two multiple-choice
questions: which miss rate the operator accepted (2, 5 or 10 in 100, or not stated) and which part of the area has
priority (north, south, east, west, the whole area, or not stated). The model's next-token probabilities over the
option letters are turned into a prediction set by split conformal prediction on labelled calibration instructions
(the KnowNo recipe): the set keeps every option whose probability is at least 1 - q_hat, where q_hat is the
(1 - epsilon) quantile of the calibration nonconformity 1 - p(true option). When the set has more than one option, or
contains "not stated", the system asks the operator a question instead of guessing. The certificate is computed from
the parsed parameters only, so removing the model changes nothing in it. B8 asks the model to clear cells directly
from a grid of scout scores, without any certificate; it is evaluated like every other policy.

No paid calls: the model runs locally (Hugging Face transformers). Every model output is cached by the content of
its prompt under data/llm_cache/ so a rerun costs nothing."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

import config

ALPHA_OPTIONS = [("A", 0.02, "2 in 100"), ("B", 0.05, "5 in 100"), ("C", 0.10, "10 in 100"), ("D", None, "not stated")]
REGION_OPTIONS = [("A", "north", "the northern part"), ("B", "south", "the southern part"), ("C", "east", "the eastern part"),
                  ("D", "west", "the western part"), ("E", "all", "the whole area"), ("F", None, "not stated")]

_ALPHA_PHRASES = {0.02: ["accept 2 in 100 missed", "at most two in a hundred may be missed", "a 2 percent miss rate is acceptable",
                         "we can live with 2 in 100 misses", "miss rate no more than 2 in 100"],
                  0.05: ["accept 5 in 100 missed", "at most five in a hundred may be missed", "a 5 percent miss rate is acceptable",
                         "we can live with 5 in 100 misses", "miss rate no more than 5 in 100"],
                  0.10: ["accept 10 in 100 missed", "at most one in ten may be missed", "a 10 percent miss rate is acceptable",
                         "we can live with 10 in 100 misses", "miss rate no more than 10 in 100"]}
_VAGUE_ALPHA = ["be as safe as you can", "be careful out there", "do not miss anyone if possible", "keep the risk low", "use your judgement on the risk"]
_REGION_PHRASES = {"north": ["clear the north of the area first", "start with the northern shore", "priority is the north side"],
                   "south": ["clear the south of the area first", "start with the southern shore", "priority is the south side"],
                   "east": ["clear the east of the area first", "start with the bay east of the pier", "priority is the east side"],
                   "west": ["clear the west of the area first", "start with the western slope", "priority is the west side"],
                   "all": ["clear the whole area", "sweep everything", "cover the entire search area"]}
_VAGUE_REGION = ["clear the area where the boat was last seen", "start where it makes sense", "cover what you can", "focus on the likely spots"]
_TIME = ["before dark", "within 40 minutes", "before the tide turns", "by 15:00", "in the next hour", ""]
_OPENERS = ["", "Team, ", "Mission: ", "Please ", "Operator note: "]


def build_instructions(n: int, seed: int) -> list:
    """Operator instructions with known ground truth; about one third are ambiguous in the miss rate or the region."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        kind = rng.choice(["clear", "clear", "vague_alpha", "vague_region"])
        alpha = float(rng.choice([0.02, 0.05, 0.10]))
        region = str(rng.choice(list(_REGION_PHRASES)))
        a_text = str(rng.choice(_ALPHA_PHRASES[alpha])) if kind != "vague_alpha" else str(rng.choice(_VAGUE_ALPHA))
        r_text = str(rng.choice(_REGION_PHRASES[region])) if kind != "vague_region" else str(rng.choice(_VAGUE_REGION))
        t_text = str(rng.choice(_TIME))
        parts = [r_text, t_text, a_text] if rng.random() < 0.5 else [a_text, r_text, t_text]
        text = str(rng.choice(_OPENERS)) + ", ".join(p for p in parts if p) + "."
        text = text[0].upper() + text[1:]
        out.append({"id": i, "text": text, "alpha_true": None if kind == "vague_alpha" else alpha,
                    "region_true": None if kind == "vague_region" else region, "ambiguous": kind != "clear", "kind": str(kind)})
    return out


def alpha_prompt(text: str) -> str:
    opts = "\n".join(f"{k}) {label}" for k, _, label in ALPHA_OPTIONS)
    return (f"An operator gave this search-and-rescue instruction to a drone team:\n\"{text}\"\n\n"
            f"Which miss rate did the operator accept (the share of people present that may be missed)?\n{opts}\nAnswer with the letter only.\nAnswer:")


def region_prompt(text: str) -> str:
    opts = "\n".join(f"{k}) {label}" for k, _, label in REGION_OPTIONS)
    return (f"An operator gave this search-and-rescue instruction to a drone team:\n\"{text}\"\n\n"
            f"Which part of the area has priority?\n{opts}\nAnswer with the letter only.\nAnswer:")


# ------------------------------------------------------------------------------------------------------- cache
def cache_dir() -> Path:
    d = config.DATA / "llm_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_key(model_name: str, prompt: str, tag: str) -> Path:
    h = hashlib.sha256(f"{model_name}|{tag}|{prompt}".encode()).hexdigest()[:24]
    return cache_dir() / f"{h}.json"


# ------------------------------------------------------------------------------------------------- local model
class LocalModel:
    """A Hugging Face causal model used for option scoring and short generations; every call is cached by prompt."""

    def __init__(self, name: str | None = None, device: str | None = None):
        self.name = name or config.LLM_MODEL
        self.model = None
        self.tok = None
        self.device = device

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.name)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype, device_map="auto" if torch.cuda.is_available() else None)
        self.model.eval()
        return self

    def _chat(self, prompt: str) -> str:
        msgs = [{"role": "system", "content": "You are a precise assistant for drone search-and-rescue planning. Follow the answer format exactly."},
                {"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def option_probs(self, prompt: str, letters: list) -> list:
        """Probabilities of the option letters as the next token after the prompt (renormalised over the letters)."""
        p = cache_key(self.name, prompt, "options:" + "".join(letters))
        if p.exists():
            return json.loads(p.read_text())["probs"]
        import torch
        if self.model is None:
            self.load()
        enc = self.tok(self._chat(prompt), return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[0, -1].float()
        ids = []
        for L in letters:
            cands = [self.tok.encode(L, add_special_tokens=False), self.tok.encode(" " + L, add_special_tokens=False)]
            ids.append([c[0] for c in cands if len(c) == 1])
        scores = torch.stack([torch.logsumexp(logits[i], dim=0) if i else torch.tensor(-1e9, device=logits.device) for i in ids])
        probs = torch.softmax(scores, dim=0).cpu().tolist()
        p.write_text(json.dumps({"prompt": prompt, "letters": letters, "probs": probs}))
        return probs

    def generate(self, prompt: str, max_new_tokens: int = 200) -> str:
        p = cache_key(self.name, prompt, f"gen:{max_new_tokens}")
        if p.exists():
            return json.loads(p.read_text())["text"]
        import torch
        if self.model is None:
            self.load()
        enc = self.tok(self._chat(prompt), return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        p.write_text(json.dumps({"prompt": prompt, "text": text}))
        return text


# ------------------------------------------------------------------------------------------ conformal question rule
def calibrate_threshold(probs_true: list, epsilon: float | None = None) -> float:
    """q_hat: the conformal quantile of the nonconformity 1 - p(true option) on labelled calibration instructions."""
    epsilon = config.LLM_EPSILON if epsilon is None else epsilon
    s = np.sort(1.0 - np.asarray(probs_true, dtype=float))
    n = s.size
    if n == 0:
        return 1.0
    k = min(n - 1, int(np.ceil((n + 1) * (1 - epsilon))) - 1)
    return float(s[max(k, 0)])


def prediction_set(probs: list, letters: list, q_hat: float) -> list:
    return [L for L, p in zip(letters, probs) if p >= 1.0 - q_hat]


def decide(set_alpha: list, set_region: list) -> dict:
    """Ask when either set is not a single stated option; otherwise commit to the parse."""
    ask_alpha = len(set_alpha) != 1 or set_alpha == ["D"]
    ask_region = len(set_region) != 1 or set_region == ["F"]
    alpha = next((v for k, v, _ in ALPHA_OPTIONS if set_alpha == [k]), None) if not ask_alpha else None
    region = next((v for k, v, _ in REGION_OPTIONS if set_region == [k]), None) if not ask_region else None
    return {"ask": ask_alpha or ask_region, "ask_alpha": ask_alpha, "ask_region": ask_region, "alpha": alpha, "region": region}


# ------------------------------------------------------------------------------------------------- B8 planner
def b8_prompt(mission: dict, alpha: float) -> str:
    h, w = mission["grid"]
    rows = []
    s = mission["s"].reshape(h, w)
    for y in range(h):
        rows.append(" ".join(f"{int(round(100 * v)):2d}" for v in s[y]))
    return (f"A scout drone swept a {h} by {w} grid of cells. Each number below is the detector's confidence (0 to 100) that a person is in "
            f"that cell, row by row from the top:\n" + "\n".join(rows) +
            f"\n\nThe operator accepts that at most {int(round(100 * alpha))} in 100 of the people present are missed. Decide which cells to "
            f"declare clear (no person) and which to leave for a second look. Reply with one line per row of the grid, using C for a cleared "
            f"cell and X for a cell that is not cleared, {w} letters per row, {h} rows, and nothing else.")


def parse_b8(text: str, grid) -> np.ndarray | None:
    h, w = grid
    lines = [re.sub(r"[^CXcx]", "", ln) for ln in text.strip().splitlines()]
    lines = [ln for ln in lines if len(ln) >= w]
    if len(lines) < h:
        return None
    arr = np.zeros((h, w), dtype=bool)
    for y in range(h):
        arr[y] = [c.upper() == "C" for c in lines[y][:w]]
    return arr.ravel()
