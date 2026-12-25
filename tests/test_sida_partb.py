"""R3 Part B: the fixed prompts, the claim parsing, the report rule and the audit draw."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from eviground.baselines import sida_partb, sida_run
from eviground.explain import llm

ROOT = Path(__file__).resolve().parents[1]


def _prereg() -> tuple[str, str]:
    ap = (ROOT / "docs" / "ANALYSIS_PLAN.md").read_text()
    blk = ap[ap.index("> System: You convert") : ap.index("- **Extraction audit:**")]
    lines = [re.sub(r"^>\s?", "", line.strip()) for line in blk.splitlines()]
    txt = " ".join(x for x in lines if x.strip())
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    return norm(txt.split("User:")[0].replace("System:", "")), norm(txt.split("User:", 1)[1])


def test_the_extraction_prompt_is_the_pre_registered_text_word_for_word():
    system, user = _prereg()
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    assert norm(sida_partb.SYSTEM) == system
    assert norm(sida_partb.user_prompt("{text}")) == user
    assert sida_partb.EXTRACT_MAX_TOKENS == 768


def test_the_worker_asks_the_question_sida_description_was_trained_on():
    spec = importlib.util.spec_from_file_location("w", sida_run.WORKER)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    assert w.DESCRIBE_QUESTION == sida_partb.QUESTION
    assert w.DESCRIBE_MAX_NEW_TOKENS == sida_partb.MAX_NEW_TOKENS == 512
    assert sida_partb.QUESTION.endswith("tampered regions if it is tampered and answer why.")


def test_parse_claims_accepts_the_schema_and_refuses_anything_else():
    ok = json.dumps({"claims": [
        {"claim_type": "verdict", "text": "It is tampered.", "verdict": "locally_edited"},
        {"claim_type": "edited_region", "text": "The dog was added.", "verdict": None},
    ]})  # fmt: skip
    assert [c["claim_type"] for c in sida_partb.parse_claims(ok)] == ["verdict", "edited_region"]
    assert sida_partb.parse_claims("```json\n" + ok + "\n```")[0]["verdict"] == "locally_edited"
    bad = [
        "not json",
        json.dumps({"claim": []}),
        json.dumps({"claims": [{"claim_type": "opinion", "text": "x", "verdict": None}]}),
        json.dumps({"claims": [{"claim_type": "verdict", "text": "x", "verdict": None}]}),
        json.dumps({"claims": [{"claim_type": "global", "text": "x", "verdict": "real"}]}),
        # a claim without its text string (Codex review of #202)
        json.dumps({"claims": [{"claim_type": "verdict", "verdict": "real"}]}),
        json.dumps({"claims": [{"claim_type": "verdict", "text": None, "verdict": "real"}]}),
        json.dumps({"claims": [{"claim_type": "verdict", "text": 7, "verdict": "real"}]}),
        json.dumps({"claims": [{"claim_type": "verdict", "text": "  ", "verdict": "real"}]}),
    ]
    for raw in bad:
        with pytest.raises(sida_partb.ExtractionError):
            sida_partb.parse_claims(raw)


def test_the_report_takes_the_texts_verdict_else_the_class_and_boxes_the_mask():
    mask = np.zeros((100, 100), bool)
    mask[10:30, 10:30] = True
    mask[60:90, 50:80] = True
    mask[0, 99] = True  # below the 0.005 share: no claim
    claims = [{"claim_type": "verdict", "text": "a", "verdict": "fully_generated"},
              {"claim_type": "verdict", "text": "b", "verdict": "real"},
              {"claim_type": "edited_region", "text": "c", "verdict": None}]  # fmt: skip
    r = sida_partb.report(claims, 2, mask)
    assert r["verdict"] == "fully_generated"
    assert r["verdict_source"] == "text"
    assert r["text_agrees_with_class"] is False
    assert r["text_region_statements"] == 1
    assert [c["box"] for c in r["claims"]] == [[10, 10, 20, 20], [50, 60, 30, 30]]
    r2 = sida_partb.report(None, 1, None)
    assert r2["verdict"] == "fully_generated"
    assert r2["verdict_source"] == "class"
    assert r2["claims"] == []
    assert sida_partb.report([], None, None)["verdict"] is None


def test_the_audit_draw_is_fixed_and_the_rule_is_more_than_three_wrong():
    uids = [f"u{i}" for i in range(486)]
    a = sida_partb.audit_draw(uids)
    assert len(a) == 30
    assert a == sida_partb.audit_draw(list(reversed(uids)))
    assert sida_partb.audit_verdict(3) == "scorable"
    assert sida_partb.audit_verdict(4) == "not scorable"


def test_the_backend_sends_the_system_message_before_each_prompt():
    seen = []
    be = llm.VLLMBackend.__new__(llm.VLLMBackend)
    be._chat = lambda msgs: seen.extend(msgs) or ["{}"] * len(msgs)
    be.generate_with_system("SYS", ["p1", "p2"])
    sys_msg = {"role": "system", "content": "SYS"}
    assert seen == [[sys_msg, {"role": "user", "content": "p1"}],
                    [sys_msg, {"role": "user", "content": "p2"}]]  # fmt: skip


def test_the_describe_protocol_round_trips_text_class_and_mask(tmp_path):
    rows = [{"uid": f"x/{i}", "path": str(tmp_path / f"{i}.png"), "height": 40, "width": 60}
            for i in range(6)]  # fmt: skip
    q = sida_run.write_queue(tmp_path / "q.jsonl", rows)
    d = str(tmp_path)
    w = sida_run.Worker(sida_run.this_python(), "fake_describe", tmp_path / "out",
                        ["--root", d, "--sida-dir", d, "--model-dir", d, "--clip-dir", d],
                        tmp_path / "w.log")  # fmt: skip
    w.start(q)
    got = list(w.entries(poll=0.02))
    assert [e["uid"] for e in got] == [r["uid"] for r in rows]
    for e in got:
        logits, mask = sida_run.load_description(w.out, e)
        assert int(np.argmax(logits)) == e["sida_class"]
        assert (mask is not None) == (e["sida_class"] == 2)
        if mask is not None:
            assert mask.shape == (40, 60)
            assert mask.sum() == 10 * 15
        assert e["text"]
