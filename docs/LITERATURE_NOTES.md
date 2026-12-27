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

## Added 25 Dec 2026 (overall plan, step D)

Read in full text via alphaXiv on 25 Dec 2026. Each published version was found on Crossref,
OpenAIRE or OpenAlex, and the venue is the one the record shows.

### So-Fake / So-Fake-R1 (SIDA's authors)

**Citation:** Huang, Z., Li, X., Yang, X., Peng, B., Huang, X., Wu, B., Tao, D., Yang, M.-H. and
Cheng, G. So-Fake: Benchmarking Social-Media Image Forgery Detection. arXiv 2505.18660 (v5,
31 Jul 2026). Preprint only: no published version found. The v1 author list on OpenAIRE differs, so
cite v5.

- **Model:** So-Fake-R1. A Visual Observer (an MLLM that sees the image) and a Forensic Evidence
  Provider (frozen visual features, two evidence heads, five topology descriptors) each write a
  record.
- **The deterministic part:** a **deterministic evidence gate** (their Algorithm 1). It accepts a
  case directly when the two records agree and are supported, and otherwise routes it to a Decision
  Maker. The Decision Maker is an MLLM that sees the image and the records, trained by SFT and then
  GRPO, and writes the final label, box and explanation.
- **LLM trained?** Yes: two LoRA adapters plus FETA, 81 M trainable on a frozen 7B.
- **Claims checked?** No per-claim check of the final text. The gate decides routing from the two
  records' labels and support.
- **Localization:** tampered boxes, converted to masks by SAM2 for scoring.
- **Evaluation:** ROUGE-L and CSS against rationales written by an LLM and revised by humans; a
  500-sample human preference study.
- **For v2:** the closest design to ours in having a deterministic component. Our verifier checks
  every claim of the final report against the evidence record, at inference. Their gate routes
  cases between records. Say exactly this; do not claim we are the only system with a deterministic
  step.

### LEGION

**Citation:** Kang, H., Wen, S., Wen, Z., Ye, J., Li, W., Feng, P., Zhou, B., Wang, B., Lin, D.,
Zhang, L. and He, C., 2025. LEGION: Learning to Ground and Explain for Synthetic Image Detection.
ICCV 2025, doi:10.1109/ICCV51701.2025.01760 (arXiv 2503.15264).

- **Model:** a GLaMM-based MLLM that sees the image, LoRA fine-tuned, with a SAM-style pixel
  decoder after each `<SEG>`.
- **Scope:** artifact masks and explanations for **fully synthetic** images (SynthScars), not
  local edits.
- **Evaluation:** ROUGE-L and CSS; mIoU and F1 for the masks.

### FakeVLM ("Spot the Fake")

**Citation:** Wen, S., Ye, J., Feng, P., Kang, H., Wen, Z., Chen, Y., Wu, J., Wu, W., He, C. and
Li, W., 2025. Spot the Fake: Large Multimodal Model-Based Synthetic Image Detection with Artifact
Explanation. NeurIPS 2025, doi:10.52202/085713-1974 (arXiv 2503.14905).

- **Model:** LLaVA-1.5-7B with full-parameter fine-tuning; it sees the image.
- **Scope:** real vs fake with text artifact explanations; no localization.
- **Evaluation:** ROUGE-L and CSS (FakeClue, LOKI).

### AIGI-Holmes

**Citation:** Zhou, Z., Luo, Y., Wu, Y., Sun, K., Ji, J., Yan, K., Ding, S., Sun, X., Wu, Y. and
Ji, R., 2025. AIGI-Holmes: Towards Explainable and Generalizable AI-Generated Image Detection via
Multimodal Large Language Models. ICCV 2025, doi:10.1109/ICCV51701.2025.01742 (arXiv 2507.02664).

- **Model:** LLaVA plus an NPR visual expert, trained by SFT and then DPO (LoRA). At inference,
  collaborative decoding mixes the expert's logits into the real/fake tokens.
- **Scope:** fully generated images only; no localization.
- **Evaluation:** BLEU, ROUGE, METEOR, CIDEr; MLLM-as-judge; human ELO.

### DiffSeg30k: published numbers and label definition (read 27 Dec 2026, arXiv 2511.19111v3)

- **Label ("Annotations", p. 4):** "for real base images, unedited pixels are labeled as real, whereas
  for AI-generated base images, unedited pixels retain their AI-generated labels". In the binary task
  an AI-generated base is therefore positive everywhere. Ours reads an AI base as background
  (`eviground.data.diffseg_mask`, rule of 14 Nov 2026), so our positive class is edited pixels only.
- **Binary mIoU, background excluded (Table 4, p. 5), Glide + Kolors held out:** DeepLab v3+
  (ResNet-50) 0.927, SegFormer-B2 0.951. All eight editors (Table 2): DeepLab v3+ 0.974,
  SegFormer-B2 0.961.
- **By base type (Table 13, DeepLab v3+, all eight editors, binary mIoU):** real bases 0.911, AI
  bases 0.999.
- **Training mix (Table 8):** trained on AI bases only, real bases 0.235 and AI bases 0.999. Mixed:
  real bases 0.911, AI bases 0.999.
- **Code:** none released (alphaXiv lists none; the Hugging Face dataset holds the card and two zip
  files). The binary mapping is therefore taken from the paper's text, together with our measurement
  that AI-base masks contain no 0 pixel (notebook 03).
- **Rescoring ours under their label:** `tools/review_checks.py`, `results/tables/t12_review_checks.md`.

### FakeScope (read 27 Dec 2026, arXiv 2503.24267v2)

**Citation:** Li, Y., Tian, Y., Huang, Y., Lu, W., Wang, S., Lin, W. and Rocha, A. FakeScope: Large
Multimodal Expert Model for Transparent AI-Generated Image Forensics. arXiv 2503.24267 (v2, 13 Mar
2026; under review).

- **Model:** a LLaVA-style MLLM (LLaVA-v1.5 or mPLUG-Owl2, 7B) that sees the image.
- **LLM trained?** Yes. The vision encoder is frozen; the projector and the language model are fully
  fine-tuned on FakeInstruct (2 M visual instructions).
- **Localization:** none. It detects and explains fully generated images; the explanations name
  regions in text only ("right eye").
- **Explanations checked?** BLEU, ROUGE, BERTScore and an LLM judge against reference answers
  (FakeBench), and multiple-choice accuracy on local attributes. There is no check of the text
  against detector evidence.
- **For v4 Table 1:** writer sees pixels; LM trained; no localization; text compared with reference
  answers.

### ManipShield (read 27 Dec 2026, arXiv 2511.14259v4, NeurIPS 2026)

**Citation:** Xu, Z., Duan, H., Wang, X., Cai, Z., Zhang, K., Min, X. and Zhai, G. ManipShield: A
Unified Framework for Image Manipulation Detection, Localization and Explanation. NeurIPS 2026;
arXiv 2511.14259 (v4, 13 Oct 2026).

- **Model:** InternVL3.5 (8B), which sees the image. LoRA is applied to the vision encoder
  (contrastive) and to the LLM. Three MLP decoders read one LLM layer and give a detection label,
  unrealistic attributes and bounding boxes. Their outputs form a structured prompt from which the
  MLLM, seeing the image again, writes the explanation.
- **Localization:** bounding boxes of AI-edited regions in real photos (ManipBench, 25 editors).
- **Explanations checked?** CSS against reference explanations, and ratings by five experts. There
  is no check of each claim against the decoders' outputs.
- **For v4 Table 1:** writer sees pixels; LM trained (LoRA); boxes of local edits; text compared
  with references and rated by experts. It is the closest design to ours in feeding structured
  detector outputs to the writer, but the writer also sees the image and nothing checks its claims.

### Localization baselines and statistics (verified 25 Dec 2026)

| Reference | Venue | DOI or id |
| --- | --- | --- |
| PSCC-Net (Liu et al., 2022) | IEEE TCSVT | 10.1109/TCSVT.2022.3189545 |
| MVSS-Net (Dong et al., 2023) | IEEE TPAMI | 10.1109/TPAMI.2022.3180556 |
| HiFi-Net (Guo et al., 2023) | CVPR 2023 | 10.1109/CVPR52729.2023.00308 |
| DeepLab v3+ (Chen et al., 2018) | ECCV 2018 | 10.1007/978-3-030-01234-2_49 |
| SegFormer (Xie et al., 2021) | NeurIPS 2021 (no DOI; arXiv 2105.15203) | 10.48550/arXiv.2105.15203 |
| Holm (1979) | Scandinavian Journal of Statistics 6(2) | no DOI on OpenAlex (W2121044470) |
| Efron (1979) | Annals of Statistics | 10.1214/aos/1176344552 |

### Publication status of four v1 entries (checked 25 Dec 2026)

- **b39 ForgeryVCR:** ACM MM 2026, doi:10.1145/3767308.3836185, resolves. Published.
- **b40 Agentic tool-augmented reasoning:** ACM MM 2026, doi:10.1145/3767308.3836203, resolves.
  Published.
- **b41 VRAG-DFD:** CVPR 2026 Findings, doi:10.1109/CVPRF71909.2026.00915, resolves. Published.
- **b42 VIGIL:** arXiv 2603.21526 only; no published version found. Stays a preprint.
- **FakeXplain:** ICLR 2026, confirmed on OpenAlex (W7236542955) with its proceedings PDF; the
  earlier arXiv 2506.07045 is the same work.

### SID-Set: published numbers on SID-Set's own split (for the v2 row; not comparable with ours)

| System | Three-class accuracy | Tampered localization | Source |
| --- | --- | --- | --- |
| SIDA-7B | 93.5 | AUC 87.3, F1 73.9, IoU 43.8 | SIDA paper (v3), Tables 2 and 3 |
| EviDet | 99.4 | AUC 99.1, F1 75.0, IoU 64.2 | EviDet (arXiv 2611.41218), Table 1 and App. F.3 |

- **Notes:**
  - EviDet's localization comes from its 32 × 32 evidence map upsampled to mask size; it has no
    segmentation head.
  - EviDet's Table 1 lists SIDA-7B tampered accuracy as 91.2, where the SIDA paper says 92.7.
  - SIDA's released `test.py` computes "F1" as 2·IoU·Acc/(IoU+Acc) and "AUC" as mean precision ×
    mean recall (R3 amendment, 25 Dec 2026). Whether Table 3 used it is not stated.
- **For v2:** both systems are higher than our P3b on SID-Set. Say so plainly. Our P3b tampered
  class is unseen in our training; it is SID-Set validation, not the official test split. R3 gives
  the same-image SIDA comparison.

## What changes for v2

- **Keep as core contributions:**
  - a frozen, swappable LLM;
  - an ID-tagged evidence record;
  - a deterministic per-claim verifier at inference;
  - hallucination measured against edit masks (HR-GT), with CC and EPG.
- **State as shared, not novel:**
  - one model for real / fully generated / edited images with localization (EviDet, SIDA);
  - an explainer that does not see pixels (EviDet).
- **Wording:** "verifier" always written as "rule-based verifier at inference" (against
  Defake-o3's learned verifier and So-Fake-R1's deterministic routing gate).
- **SIDA** is "the closest prior system", never a base paper.
- **Preprints:** prefer published versions; keep preprints to about a quarter of the references or
  fewer.
- **Cite:**
  - EviDet's keep/drop test beside our CC;
  - TriDF (b5, already cited) as the hallucination benchmark EviDet uses.
