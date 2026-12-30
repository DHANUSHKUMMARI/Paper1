"""eviground.eval.precision: Stage 3P, fp32 against bf16 (30 Dec 2026)."""

import pytest

from eviground.eval import precision as P


def _rec(uid, label_pred="real", p_real=0.9, gen="adm", label="real", counts=None):
    r = {"uid": uid, "label": label, "generator": gen, "label_pred": label_pred, "p_real": p_real,
         "probs": {"real": p_real, "generated": 1 - p_real, "edited": 0.0}}  # fmt: skip
    if counts:
        r["counts"] = counts
    return r


def test_p1_sample_is_seeded_per_generator_and_label():
    cells = [(g, lab) for g in ("adm", "sd14") for lab in ("real", "generated")]
    rows = [
        {"uid": f"{g}/{lab}/{k}", "generator": g, "label": lab}
        for g, lab in cells
        for k in range(10)
    ]
    a = P.p1_sample(rows, per_class=3)
    assert len(a) == 12
    assert a == P.p1_sample(list(reversed(rows)), per_class=3)  # order of the rows does not matter
    assert P.p1_sample(rows, per_class=3, seed=1) != a


def test_pooled_iou_and_p1_accuracy():
    recs = [_rec("a", counts={"tp": 3, "fp": 1, "fn": 0, "tn": 6}),
            _rec("b", counts={"tp": 1, "fp": 0, "fn": 3, "tn": 6})]  # fmt: skip
    assert P.pooled_iou(recs) == pytest.approx(4 / 8)
    assert P.pooled_iou([_rec("c")]) is None
    p1 = [_rec("r", p_real=0.9), _rec("g", label="generated", p_real=0.2)]
    assert P.p1_accuracy(p1, "unified") == 1.0


def test_compare_stop_rule():
    a = [_rec("r", p_real=0.9), _rec("g", label="generated", p_real=0.2)]
    same = P.compare(a, a, "unified", P.METRICS["p1"])
    assert same["verdict_agreement"] == 1.0
    assert not same["stop"]
    flipped = [_rec("r", p_real=0.9), _rec("g", label="generated", p_real=0.6, label_pred="real")]
    c = P.compare(a, flipped, "unified", P.METRICS["p1"])
    assert c["p1_mean_acc"]["fp32_minus_bf16"] == pytest.approx(-0.5)
    assert c["stop"]
    assert c["verdicts_differing"] == 0  # label_pred of "g" was "real" in both
    assert P.verdict({"unified/p1": c, "x": same}) == {
        "stop": True,
        "crossed": ["unified/p1"],
        "rule": "|fp32 - bf16| > 0.01",
    }


def test_compare_within_rule_and_metric_choice():
    a = [_rec("e", counts={"tp": 100, "fp": 0, "fn": 0, "tn": 0})]
    b = [_rec("e", counts={"tp": 99, "fp": 0, "fn": 1, "tn": 0})]
    c = P.compare(a, b, "unified", P.METRICS["parity"])
    assert c["pooled_iou"]["fp32_minus_bf16"] == pytest.approx(-0.01)
    assert not c["stop"]  # exactly 0.01 is not above the rule
    assert "p1_mean_acc" not in c


def test_compare_refuses_different_images():
    a, b = [_rec("a")], [_rec("b")]
    with pytest.raises(ValueError, match="different images"):
        P.compare(a, b, "unified")


def _crec(uid, label, gen, p_real, pred):
    return {"uid": uid, "label": label, "generator": gen, "p_real": p_real, "label_pred": pred,
            "probs": {"real": p_real, "generated": 1 - p_real, "edited": 0.0}}  # fmt: skip


def test_cause_summary_and_verdict():
    from eviground.eval import precision as P

    bf = [
        _crec("a", "generated", "g1", 0.2, "generated"),
        _crec("b", "real", "g1", 0.9, "real"),
        _crec("c", "generated", "g2", 0.3, "generated"),
        _crec("d", "real", "g2", 0.8, "real"),
    ]
    key = [_crec("a", "generated", "g1", 0.6, "real"), *bf[1:]]
    sb, sk = P.cause_summary(bf, bf, "m"), P.cause_summary(key, bf, "m")
    assert sb["p1_mean_acc"] == 1.0
    assert sk["p1_mean_acc"] == 0.75
    assert sk["generated_recall"] == 0.5
    assert sk["verdicts_changed_vs_bf16"] == 1
    assert sk["per_generator"]["g1"]["generated_recall"] == 0.0
    v = P.cause_verdict({"m": {"bf16_views_bf16_net": sb, P.KEY_SETTING: sk}})
    assert v["pass"] is False
    assert v["key_minus_bf16"]["m"] == -0.25
    assert P.cause_verdict({"m": {"bf16_views_bf16_net": sb, P.KEY_SETTING: sb}})["pass"] is True


def test_reproduces_and_repro_uids():
    from eviground.eval import precision as P

    bf = [_crec(f"g{i}", "generated", "x", 0.2, "generated") for i in range(5)] + \
         [_crec(f"r{i}", "real", "x", 0.9, "real") for i in range(5)]  # fmt: skip
    assert P.repro_uids(bf, 2) == ["g0", "g1", "r0", "r1"]
    near = [{**r, "probs": {**r["probs"], "real": r["probs"]["real"] + 0.005}} for r in bf[:2]]
    assert P.reproduces(near, bf)["pass"] is True
    far = [{**bf[0], "label_pred": "real"}]
    out = P.reproduces(far, bf)
    assert out["pass"] is False
    assert out["verdicts_differing"] == ["g0"]
    assert out["differences"][0]["uid"] == "g0"
    big = [{**bf[1], "probs": {**bf[1]["probs"], "edited": 0.02}}]
    assert P.reproduces(big, bf)["differences"][0]["max_abs_prob_diff"] == 0.02


def test_cause_reading():
    from eviground.eval import precision as P

    def s(b, f, s3, s4):
        acc = {"bf16_views_bf16_net": b, "fp32_views_fp32_net": f, "fp32_views_bf16_net": s3}
        return {
            **{k: {"p1_mean_acc": v} for k, v in acc.items()},
            P.KEY_SETTING: {"p1_mean_acc": s4},
        }

    r = P.cause_reading({"a": s(0.8, 0.7, 0.705, 0.795), "b": s(0.8, 0.7, 0.79, 0.795),
                         "c": s(0.8, 0.7, 0.75, 0.75)})  # fmt: skip
    assert r["a"]["reading"] == "the views explain the drop"
    assert r["b"]["reading"] == "partly explained"
    assert r["c"]["reading"] == "cause not established"
