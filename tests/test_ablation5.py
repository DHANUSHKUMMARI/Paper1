"""Ablation 5 per-image counts (ANALYSIS_PLAN, 15 Dec 2026): ``pooled(per_image(...))`` is
``verifier.hr_gt_summary``, and ``compare`` flags any difference."""

import numpy as np

from eviground.explain import ablation5, evidence, variants, verifier


def _world(n=12, seed=0):
    rng = np.random.default_rng(seed)
    h, w = 96, 128
    uids, label, mask, records, reports, images = [], {}, {}, {}, {}, {}
    for i in range(n):
        lab = ("edited", "real", "generated")[i % 3]
        probs = {"edited": {"real": 0.05, "generated": 0.05, "edited": 0.9},
                 "real": {"real": 0.8, "generated": 0.15, "edited": 0.05},
                 "generated": {"real": 0.1, "generated": 0.85, "edited": 0.05}}[lab]  # fmt: skip
        mp = np.zeros((h, w))
        if lab == "edited":
            mp[10:50, 10:60] = 0.9
            mp[60:90, 70:120] = 0.55  # below tau: as-run vs fixed template differ
        img = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        rec, _ = evidence.evidence_record(probs, 0.6, mp, rng.random((h, w)), img)
        u = f"u{i}"
        m = np.zeros((h, w), bool)
        m[10:50, 10:60] = lab == "edited"
        uids.append(u)
        label[u], mask[u], records[u] = lab, (m if lab == "edited" else None), rec
        reports[u] = variants.template_report(rec, min_mask_conf=None)
        images[u] = {"verdict": "real", "claims": [
            {"claim_type": "edited_region", "box": [0, 0, 20, 20], "text": "x"}]}  # fmt: skip
    return uids, label, mask, records, reports, images


def test_pooled_per_image_equals_hr_gt_summary():
    uids, label, mask, records, reports, images = _world()
    flagged = {"u3"}
    rows = ablation5.per_image(reports, uids, label, mask, records, variant="t", flagged=flagged)
    for inc in (False, True):
        keep = [u for u in uids if inc or u not in flagged]
        want = verifier.hr_gt_summary((reports[u], label[u], mask[u], records[u]) for u in keep)
        got = ablation5.pooled(ablation5.select(rows, uids, include_flagged=inc))
        assert got == want
        assert ablation5.compare(got, want) == []
    # the image baseline: no records, boxes come with the claims; all-boxes sensitivity
    for allb in (False, True):
        rows_i = ablation5.per_image(images, uids, label, mask, None, variant="img",
                                     score_all_boxes=allb)  # fmt: skip
        want = verifier.hr_gt_summary(((images[u], label[u], mask[u], None) for u in uids),
                                      score_all_boxes=allb)  # fmt: skip
        assert ablation5.pooled(rows_i) == want


def test_compare_flags_a_changed_count_and_a_rate_beyond_tolerance():
    uids, label, mask, records, reports, _ = _world()
    rows = ablation5.per_image(reports, uids, label, mask, records, variant="t")
    ok = ablation5.pooled(rows)
    bad = ablation5.pooled(rows)
    bad["wrong_claims"] += 1
    assert any(d.startswith("wrong_claims") for d in ablation5.compare(ok, bad))
    near = dict(ok, hr_gt=ok["hr_gt"] + 1e-13)
    assert ablation5.compare(ok, near) == []
    far = dict(ok, hr_gt=ok["hr_gt"] + 1e-9)
    assert ablation5.compare(ok, far) == [f"hr_gt: {ok['hr_gt']!r} vs {far['hr_gt']!r}"]


def test_a_missing_report_counts_as_one_wrong_verdict():
    uids, label, mask, records, reports, _ = _world(n=3)
    reports["u0"] = None
    r = ablation5.per_image(reports, uids, label, mask, records, variant="t")[0]
    assert (r["checkable"], r["wrong"], r["verdict_right"]) == (1, 1, 0)
