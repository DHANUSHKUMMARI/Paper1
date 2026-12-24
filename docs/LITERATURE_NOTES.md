# Literature notes: closest explainable-forensics work (read 24 Dec 2026)

**Scope.** Five papers closest to EviGround's claim, read in full text (arXiv versions via alphaXiv;
FakeXplain from the ICLR 2026 proceedings PDF). Each note records what the paper does on the five
points EviGround's positioning rests on:
1. Does the language model train?
2. Does it see pixels?
3. How are claims checked?
4. Does it localize edits?
5. How is hallucination measured?

The positioning table and the verdict on each differentiator are in `docs/RESEARCH_SPEC.md`,
section 11. None of these five is in the v1 reference list. All five go into v2's related work.

## EviDet (closest)

**Citation:** Zhang, J., Chen, H., Yu, P., Xia, Z. and Zhou, X., 2026. EviDet: Learning
Decision-Relevant Evidence for AI-Generated Image Detection and Faithful Explanation. arXiv
2611.41218 (30 Nov 2026).

- **Detector:** DINOv3 ViT-L/16 + LoRA, fused with multi-scale resampling residuals (SRM).
  - It learns a patch evidence map E (32 × 32) that weights the pooled features of a three-class
    classifier (real / fully synthetic / tampered).
  - Training-only "Evidence Masking Verification" enforces two conditions: keeping the patches E
    selects must preserve the fake prediction, and dropping them must lower it.
- **Explainer:** Qwen3-VL-8B, but its vision tower is skipped.
  - It reads the frozen detector's features, the predicted class and E through a projector.
  - It is trained (projector + rank-16 LoRA) and decoded with evidence-null contrastive decoding.
- **Checks:**
  - No claim-by-claim verifier.
  - Decision relevance of E is tested by sufficiency and comprehensiveness (DeYoung et al.,
    2020): Δ 0.723 on SID-Set.
  - Hallucination by TriDF metrics against human artifact labels: CHAIR 0.73 → 0.54.
- **Localization:** E upsampled to mask resolution, IoU 64.2% on SID-Set.
- **Results:** 99.4% three-class accuracy on SID-Set; 97.7% on the unseen generators of OpenSDID.
- **Against EviGround:**
  - Shared: one model for the three classes with localization, and an explainer that does not
    see pixels.
  - Different: EviDet trains its LLM and checks no claim. EviGround keeps the LLM frozen, writes
    an ID-tagged record, verifies every claim by rules, and scores reports against edit masks
    (HR-GT).
  - EviDet's keep/drop test is the closest analogue to our CC: cite it.

## Defake-o3

**Citation:** Deng, B., Zhan, J., Ji, Y., Yan, H. and Zhang, J., 2026. Defake-o3: From
Speculative Rationales to Verifiable Evidence for Explainable AIGI Detection. ACM MM 2026,
doi:10.1145/3767308.3835683; arXiv 2608.16259.

- **Model:** Qwen3-VL-8B with LoRA, which sees the image and zooms into regions with a crop tool.
  The output is a verdict, global evidence, and boxed local evidence.
- **Training:**
  - SFT on GroundFake: 16k images; Gemini-proposed evidence, filtered by three human annotators.
  - Then GRPO with a hybrid reward: rule-based matching plus a learned **Evidence Verifier**, an
    MLLM classifier trained on the human valid/invalid labels.
- **Checks:** the verifier is a training reward, not an inference-time check.
  - Evaluation: n-gram overlap and box IoU with references (IoU 0.311).
  - On FakeFrontier: an MLLM-judge quality and persuasiveness score.
- **Scope:** real vs fake only; boxes, no masks; no locally edited images.
- **Against EviGround:**
  - Its "verifiable evidence" means human-checkable boxes, and its "verifier" is learned.
  - v2 must therefore say "rule-based verifier at inference".

## REVEAL

**Citation:** Cao, H., Mei, Q., Li, Z., et al., 2026. REVEAL: Reasoning-Enhanced Forensic
Evidence Analysis for Explainable AI-Generated Image Detection. ECCV 2026, LNCS,
doi:10.1007/978-3-032-37520-9_31; arXiv 2511.23158.

- **Data:** eight lightweight expert models produce artifact evidence offline. Qwen2.5-VL-72B
  consolidates it into chain-of-evidence traces (60K curated).
- **Training:** an MLLM (LLaVA-1.5 or Qwen2.5-VL) that sees the image.
  - SFT, then R-GRPO with answer, think and multi-view rewards.
  - The think reward comes from a Qwen3-VL-8B agent judge.
- **Inference:** the experts are not used.
- **Evaluation:** detection accuracy, plus a human preference study against AIGI-Holmes.
- **Scope:** binary; no localization output.

## FORGE

**Citation:** Kundu, R., Jia, S., Mohanty, V., Balachandran, A. and Roy-Chowdhury, A.K., 2026.
FORGE: Forensic Reasoning with Grounded Evidence. Findings of EMNLP 2026,
doi:10.18653/2026.findings-emnlp.2054; arXiv 2503.15867.

- **Model:** PaliGemma2 plus a DINOv2 patch stream, token-interleaved on a shared grid.
- **Training:** in two stages, adapter then adapter + LLM. The model sees the image.
- **Scope:** face-manipulated and fully synthetic images (DD-VQA, DVF). Partial inpainting is
  explicitly out of scope. Region names appear in text, with no masks.
- **Checks:**
  - a human study;
  - a GPT-4o judge;
  - region and attribute hallucination rates against attribute labels (RHR 12.7% / 15.4%).

## FakeXplain

**Citation:** Ji, Y., Hong, Y., Fan, Q., Lan, J., Zhu, H., Wang, W., Zhang, L. and Zhang, J.,
2026. FakeXplain: AI-Generated Image Detection via Human-Aligned Grounded Reasoning. ICLR 2026.
(Earlier arXiv version: 2506.07045.)

- **Data:** FakeXplained, 8,772 AI-generated images with human boxes, captions and tags. It has no
  real images.
- **Model:** Qwen2.5-VL (up to 32B), which sees the image. Trained by SFT, then progressive GRPO
  (label, relaxed-IoU and format rewards).
- **Results:** 98.2% accuracy, 36.0% box IoU.
- **Evaluation:** n-gram overlap and human preference.
- **Scope:** fully generated images; boxes.

## What changes for v2

- **Keep as core contributions:**
  - a frozen, swappable LLM;
  - an ID-tagged evidence record;
  - a deterministic per-claim verifier at inference;
  - hallucination measured against edit masks (HR-GT), with CC and EPG.
- **State as shared, not novel:**
  - one model for real / fully generated / edited images with localization (EviDet, SIDA);
  - an explainer that does not see pixels (EviDet).
- **Wording:** "verifier" always qualified as rule-based and used at inference (against
  Defake-o3's learned verifier).
- **Cite:**
  - EviDet's keep/drop test beside our CC;
  - TriDF (b5, already cited) as the hallucination benchmark EviDet uses.
