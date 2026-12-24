# Manuscript v2: section-by-section outline (for Dhanush to confirm before any prose)

24 Dec 2026. v2 is written from scratch in `paper/v2/` on this branch. `paper/v1/` stays frozen.

**Rules for every section**
- Every number comes from `docs/RESULTS.md` (main `26d4e43`), its table CSVs, or the verified v1
  text, with a `% source:` comment beside it. Nothing is typed from memory.
- The wording rules in "Notes for v2" (RESULTS.md, items a–g) apply throughout.
- Post-hoc results (R1, T3, R2, error breakdown, multi-region, the Claims-Edit rebuild) carry the
  label "post hoc" wherever they appear.
- Total length about 9,500 words plus appendix (Springer `sn-jnl`, as v1).

## The paper's claim, in one paragraph

EviGround is a unified detector-localizer whose reports are grounded in an ID-tagged evidence
record and checked claim by claim by a rule-based verifier, with a frozen LLM that never sees
pixels. Its strength is **localization that transfers to unseen editors and grounded reports that
hallucinate far less than an image-seeing MLLM**. Detection is not state of the art: on raw files
the released NPR and AIDE weights are ahead. The paper says both.

## Title, abstract, keywords

- **Title (keep v1's):** "EviGround: Verifiable, Evidence-Grounded Explanations for Detecting and
  Localizing AI-Generated and AI-Edited Images".
- **Abstract (~230 words).** Problem; method in two sentences; four results:
  - HR-GT 0.158 vs 0.591 for an image-seeing MLLM on the same 486 images (Notes c);
  - BR-Gen (P3, never trained on) IoU 0.389 [0.367, 0.406] (v1 text, tag); lead over a DeepLab v3+
    trained on our split +0.215 [+0.199, +0.229] (R2, post hoc);
  - P7 Claims-Edit (new set, 296 images): ACC 0.774, pixel F1 0.583, HR-GT 0.265 (RESULTS C4);
  - one limit stated: detection on raw files is below NPR and AIDE (R1).
- **Keywords:** keep v1's six.

## 1. Introduction (~900 words)

- Problem: whole-image synthesis and local edits; forensic outputs are labels or untested text.
- Gap: MLLM explainers see pixels and can describe what is not there; few systems check claims
  against the detector's evidence, and fewer measure hallucination against ground-truth masks.
- **Contributions (4):**
  1. One parameter-efficient model (19.5 M trainable on a frozen CLIP encoder; 322.7 M in all)
     for real / fully generated / edited with an edit mask. Shared with EviDet and SIDA, so stated
     as a design, not a novelty.
  2. Evidence-grounded reports: frozen, swappable LLM restricted to an ID-tagged record; a
     rule-based verifier at inference; no LLM fine-tuning.
  3. An evaluation protocol for explanations against edit masks (HR-GT, CC, EPG) and a new
     Claims-Edit set (P7) with pre-registered metrics.
  4. A full account of pre-registered gates, including the ones that failed.
- Findings paragraph: the four abstract results plus the main limits.

## 2. Related work (~1,100 words)

- 2.1 Detection and generalization: GenImage, NPR, AIDE, CLIP probes; the compression shortcut
  (b50, "Fake or JPEG?") motivates harmonized files.
- 2.2 Localization: TruFor, DiffSeg30k, BR-Gen, SID-Set/SIDA.
- 2.3 Explainable forensics with MLLMs: FakeShield, SIDA, ForgeryVCR (b39), agentic tools (b40);
  **new:** REVEAL, FORGE, FakeXplain, Defake-o3 (learned verifier, unlike ours).
- 2.4 Closest work: **EviDet** (new). Credit it for the unified three-class model and the
  explainer without pixels; its keep/drop test is analogous to our CC.
- **Table 1, positioning (updated):** add EviDet, Defake-o3, REVEAL, FORGE, FakeXplain rows.
  D1, D2, D4 remain ours; D3 marked shared with EviDet.

## 3. Method (~1,800 words)

- **Fig. 1: the new architecture diagram** (`paper/v2/figs/fig_architecture.pdf`, approved).
- M1 views (RGB; SRM residual + DCT) · M2 CLIP + LoRA · M3 EfficientNet-B0 trace branch ·
  M4 cross-attention fusion with a scalar gate, class head, mask decoder · tile aggregation
  (tile mean for real/generated, tile max for edited, threshold 0.5).
- M5 evidence record (PRED, G1–G3, E regions, A regions) · M6 frozen LLM (Qwen2.5-7B-Instruct-AWQ,
  pinned) · verifier rules (schema, a, b, c, c′), two retries, then drop. Algorithm 1 kept.
- Equations E1–E16 as checked in `docs/EQUATIONS_REVIEW.md` (E13 trace-only forward; E14 pooled
  IoU/F1 and over-marking as FP / all pixels; E15 bootstrap p rules; E16 Holm and the three-part
  rule). Notation table kept.

## 4. Experimental setup (~1,300 words)

- **Table 2, data and protocols P1–P7.** P7 now describes the rebuild: 150 COCO photos, 146 edited
  copies, 4 dropped (limit 15), 296 images.
- Implementation table (v1, unchanged).
- Metrics: IoU/F1 pooled, pixel AUC, boundary F1, OM = FP / all pixels, GR, HR-E, HR-GT, CC, EPG,
  token-deletion AUC.
- Statistics: paired image bootstrap, 95% intervals; p = (k+1)/(B+1); Holm; the three-part rule.
- Pre-registration: dates of the plan and amendments; what is post hoc and why.

## 5. Results (~2,600 words)

**5.1 Detection.** P1 test 0.7825 [0.7790, 0.7861] (C1), above the CLIP probe (McNemar Holm
p 2.59e-44). Harmonized P1: +0.017 [0.010, 0.023] over NPR; Chameleon (P4): +0.064 [0.045, 0.083]
(detection-protocol model, v1 table). **Raw P1 (R1, post hoc): NPR 0.8806, AIDE 0.8717, about 0.10
and 0.09 above ours**; said plainly, tied to the compression shortcut. P4 unified 0.7204, detection
0.6794 (C1). Figures: per-generator detection (and ROC/reliability, see open decision 3).

**5.2 Localization.** P2 (1,948 images) IoU 0.523 [0.510, 0.537], F1 0.687; P3 BR-Gen 0.389,
unseen methods 0.396; 3-seed means. Against TruFor (zero-shot) and DeepLab v3+ trained on our split
(R2): P2 lead +0.026 [+0.007, +0.045] at threshold 0.5 but pixel AUC favours DeepLab (0.872 vs
0.830): threshold-dependent; P3 lead +0.215 and AUC 0.703 vs 0.633: the robust claim (Notes b).
Error breakdown (post hoc, descriptive) and the multi-region check. Fig.: localization breakdown;
one table merging TruFor and DeepLab rows.

**5.3 Grounded explanations.** CP6 criterion 1: 0 failing claims in 1,500 final reports.
Ablation 5: grounded − template −0.0459 [−0.0593, −0.0333]; grounded − image-seeing MLLM −0.4324
[−0.4868, −0.3787]; grounded − no verifier −0.0026 [−0.0049, −0.0006], Holm p 0.0115, detectable
but negligible (Notes d). Region claims first: 0.131 vs 0.183, interval includes 0, no significance
claim; the HR-GT gap 0.158 vs 0.591 is mostly verdict accuracy 0.819 vs 0.313 (Notes c).
**CP6 read (criterion 2):** 23 of 30 supported; all 7 unsupported restate a wrong detector verdict
(4 SID-Set tampered called real, 2 ADM, 1 BR-Gen); no claim contradicts its record. Descriptive,
30 reports. Figs.: record example, hallucination; claim-flow table.

**5.4 Evidence faithfulness.** CP5 validation FAIL (Grad-CAM++ EPG 1.38× < 1.5×; decoder SSIM
0.545 ≥ 0.5); token deletion on P6 PASS for both maps. Fig.: faithfulness. Ablation 4 descriptive.

**5.5 Claims-Edit (P7).** First build failed its drop rule (24/150) and was not scored; the
pre-registered rebuild passed (4/150). ACC 0.774, pixel F1 0.583, CC 0.332; HR-GT 0.265 for the
grounded reports and 0.303 for the template, side by side, no test pre-registered (Notes e).
Observations from the six seeded examples (`docs/P7_EXAMPLES.md`). New Table: P7.

**5.6 Ablations.** Ablation 2: semantic-only and trace-only arms (T3, post hoc; full − trace-only
P2 IoU about +0.11, quoted from table `ablation2_trace`), with the three-part rule.

**5.7 Robustness and cost.** P5 degradations (descriptive); efficiency: 19.5 M / 322.7 M
parameters, 86.96 images/s on P1 (table `efficiency`), against NPR, AIDE, TruFor.

## 6. Discussion (~1,000 words)

- What the measurements show: transfer of localization; grounding cuts hallucination.
- Failure analysis:
  - a wrong verdict passes through the verifier;
  - region claims inherit mask errors (P7 example 5);
  - the verifier checks numbers and IDs, not interpretation (P7 example 1: G2 read as "not
    frequently encountered");
  - SID-Set tampered and ADM are the hard cases.
- **Limitations:** detection below NPR and AIDE on raw files; P2 IoU far below the 0.80 target
  (CP4 FAIL); CP5 validation FAIL; one seed for most results; no human study (CP9 not run); Kolors
  in both P2 and P7; post-hoc analyses labelled; Qwen2-VL baseline is one MLLM.

## 7. Conclusion (~250 words)

## Declarations and appendix

- Declarations: data and code availability, AI-use disclosure (author to complete), funding,
  competing interests.
- Appendix A.1 prompt and schema; A.2 pre-registered gates table, including P7 and the rebuild;
  A.3 the six P7 reports as text (no photos printed).

## Figures and tables

- **Figures (10):** 1 architecture (new) · 2 record example · 3 detection per generator ·
  4 ranking · 5 localization · 6 faithfulness · 7 hallucination · 8 robustness · 9 confusion ·
  10 ablation. Data figures are unchanged from `paper/figs/`; the record-example photo is the
  cleared one in v1.
- **Tables:** positioning (updated) · notation · data/protocols (P7 updated) · implementation ·
  detection · per-generator · localization vs TruFor and DeepLab (merged) · evidence-map checks ·
  explanation results · claim flow · P7 (new) · cost.

## Open decisions for Dhanush

1. **Target journal**: it sets length and reference style. Options from Part D: Multimedia Systems
   (SJR 0.669, Q1), The Visual Computer (0.599, Q2), Applied Intelligence (0.889, Q2), IJMIR
   (1.071, Q1), PAA (0.662, Q2). All Springer, so the template stays.
2. **Title**: keep v1's, or lead with localization and grounded explanations.
3. **Figure count**: 10 figures is long; move ranking (4) and confusion (9) to the appendix?
4. **CP6 per-source split**: in the main text, or only in the failure analysis?
