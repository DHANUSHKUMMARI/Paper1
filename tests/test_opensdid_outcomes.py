"""reporting.opensdid_outcomes: the primary pooled-MCC difference, per-image MCC and verdicts."""

from reporting import opensdid_outcomes as O


def _r(uid, cluster, counts=None, label="edited", pred="edited"):
    return {"uid": uid, "cluster": cluster, "label": label, "label_pred": pred, "counts": counts}


def test_primary_and_verdicts():
    good = {"tp": 90, "fp": 10, "fn": 10, "tn": 890}
    bad = {"tp": 10, "fp": 90, "fn": 90, "tn": 810}
    ours = [_r(f"u{i}", f"c{i}", good) for i in range(6)] + [_r("r", "cr", None, "real", "edited")]
    other = [_r(f"u{i}", f"c{i}", bad) for i in range(6)]
    out = O.primary(ours, other, n_boot=200)
    assert out["images"] == 6
    assert out["pooled_mcc"]["ours"] > out["pooled_mcc"]["other"]
    assert out["pooled_mcc"]["confirmed"] is True
    assert out["per_image_mcc"]["difference"]["estimate"] > 0
    acc = O.verdict_accuracy(ours)
    assert acc["edited"]["accuracy"] == 1.0
    assert acc["real"]["accuracy"] == 0.0


def test_undefined_mcc_counts_as_zero():
    assert O.per_image_mcc({"tp": 0, "fp": 0, "fn": 5, "tn": 95}) == 0.0
