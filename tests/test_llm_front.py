"""Instruction generation, prompts, the conformal question rule and the B8 parser, with a stub scorer (no model)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import llm_front  # noqa: E402


def test_instructions_and_prompts():
    ins = llm_front.build_instructions(60, 1)
    assert len(ins) == 60 and 0.2 < np.mean([i["ambiguous"] for i in ins]) < 0.8
    assert all(i["text"].endswith(".") for i in ins)
    p = llm_front.alpha_prompt(ins[0]["text"]); q = llm_front.region_prompt(ins[0]["text"])
    assert "A) 2 in 100" in p and "F) not stated" in q


def test_conformal_rule_with_stub_scores():
    rng = np.random.default_rng(2)
    # calibration: the true option gets probability 0.9 most of the time
    probs_true = np.clip(rng.normal(0.9, 0.08, 200), 0, 1).tolist()
    q = llm_front.calibrate_threshold(probs_true, 0.1)
    assert 0 < q < 0.5
    letters = [k for k, _, _ in llm_front.ALPHA_OPTIONS]
    confident = [0.02, 0.95, 0.02, 0.01]
    unsure = [0.45, 0.45, 0.05, 0.05]
    assert llm_front.prediction_set(confident, letters, q) == ["B"]
    assert len(llm_front.prediction_set(unsure, letters, q)) != 1          # empty or several: a question is asked
    d = llm_front.decide(["B"], ["A"])
    assert d["ask"] is False and d["alpha"] == 0.05 and d["region"] == "north"
    assert llm_front.decide(["D"], ["A"])["ask"] is True and llm_front.decide(["A", "B"], ["E"])["ask"] is True


def test_b8_prompt_and_parser():
    m = {"grid": [4, 4], "s": np.linspace(0, 1, 16)}
    p = llm_front.b8_prompt(m, 0.05)
    assert "4 by 4" in p and "5 in 100" in p
    arr = llm_front.parse_b8("CCXX\nCXCX\nXXXX\nCCCC\n", (4, 4))
    assert arr is not None and arr.sum() == 8 and arr[0] and not arr[2]
    assert llm_front.parse_b8("garbage", (4, 4)) is None
