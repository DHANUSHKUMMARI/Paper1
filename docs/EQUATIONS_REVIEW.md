# EviGround: review of the figures and equations (22 Dec 2026)

> Committed 24 Dec 2026 (Dhanush). Part 2 (E1–E12) is the source for v2's method section. The
> re-check against current `main` and the added equations E13–E16 are in Part 3, at the end. The
> over-marking definition is resolved everywhere as the code's: **OM = FP / all pixels**.

Checked: the 9 PNG previews in Drive `Paper 1/runs/figures/previews/` (and the 3 COCO match images). For the equations, `paper/eviground_manuscript.tex` on `main` at `8a6d776` was compared line by line with the code (`src/eviground/models/{views,fusion,heads}.py`, `train/losses.py`, `models/eviground.py`, `eval/tiled.py`, `explain/{cc,faithfulness,cp5,verifier}.py`, `configs/base.yaml`).

Severity: **A** = wrong or misleading (must fix). **B** = a reviewer will flag it. **C** = polish.

---

## Part 1: Figures

### Missing figures
- **claim-flow** and **record-example** have no preview, and the `record-example` slot is still in the manuscript (Sec. M5). **A.** Either render both, or remove the slot and its `Fig.~\ref`.

### 1. robustness
- **A: the resize axis is out of order.** It reads clean, 0.5, 0.75, 1.5, but clean is scale 1.0. That puts 1.0 at the left and draws a false "V" shape. Order it 0.5, 0.75, **1.0 (clean)**, 1.5. Do the same for the other panels: clean first is correct for JPEG, blur and noise only.
- **A: the unified model is missing from (a).** The spec's P5 row says "both models", and `block_p5_uni` exists. Add the unified model's accuracy on the GenImage part to (a), with its own colour and marker.
- **B:** AIDE resize 0.5 must show as a gap with a small "n/c" marker. The caption explains it (32×32 patches; N images under 64 px).
- **B:** the noise axis needs units, "σ (0–255 scale)". Label the y axis of (b) with the metric, "score". Rename the legend entry "edited images called edited" to "edited-image recall".
- **B:** only our model has error bars. Either give every series 95% CIs (bootstrap over images, from the per-image CSVs) or say in the caption that the baselines have none, and why.
- **C:** the legend says "detection". Use "EviGround (detection)" and "EviGround (unified)".

### 2. ablation
- **A: the verdict label on ablation 2 P1 is confusing.** The CI excludes 0 and Holm p = 0.0006, yet the panel says "no detectable difference". Under the pre-registered 3-part rule the result is "not real" because |Δ| < 2 × SD, so say exactly that: "significant, but within seed variation (|Δ| < 2 SD)". Also, Δ is negative here, meaning semantic-only is slightly *better* on P1 accuracy. The text must report that plainly.
- **A: tick labels overlap** in the P3 panels ("−0.0250.0000.025"). Use 3 ticks, or put the axis labels in percentage points.
- **B:** each row needs a direction note ("← full model worse | better →"; for HR-GT, "← grounded better"; for deletion AUC, "← α more faithful"). The grey band (±2 SD of the 3 seeds) needs a legend entry. Write titles in proper case: "P2 IoU", "P2 F1", "P1 mean accuracy". Change "vs template fixed" to "vs fixed template".
- **C:** rows (b) and (c) leave large empty space. Use a 5 + 3 + 2 grid or a single forest plot with grouped rows.

### 3. hallucination
- **B:** the right panel has no panel letter. Make it (b), then (c) verdict vs region and (d) by source, and fix the caption to match.
- **B:** the verdict vs region panel needs the claim counts (n) under each bar, as planned, and CIs or a "descriptive" note.
- **B:** "by source": real 0.43 and generated 0.61 are much higher than the edited sets (0.05–0.22), because the verdict claim is wrong whenever the detector misclassifies. The caption must say so, or a reader will think the LLM hallucinates more on real images.

### 4. confusion
- **C:** fine. The counts and F1 match the text (detection: 9,978/22 and 4,350/5,650). Add "true" as the y label in (b) and (c), and state in the caption that colour is the row-normalised share on one scale shared by all three panels.

### 5. localization
- **A:** the y axis of (b) has no label. Name the measures. Code: over-marked = FP / all pixels (`fp_share_of_pixels`), missed = FN / (TP+FN). The manuscript defines over-marking differently, as FP / predicted (see Part 2, E7). One definition must be used everywhere.
  - *Resolved (24 Dec 2026):* the panel's label is `Over-marked: FP / all pixels` (`reporting/msfigures.py`, `OVER_MARKED`), and the manuscript uses the same OM (E7).
- **A:** the x label of (c) is cut off ("exploratory bi…"), and the panel has no y label ("pooled edited IoU").
- **B:** in (a) the legend sits on top of the real-base bar. The CLIP-probe line comes from the CP4 dev split while the bars come from the P2 test set. Keep the line, but the legend must say "dev split" (it does) and the caption must say the splits differ. Write "AI base", not "ai base".

### 6. ranking
- **A: the series in (c) can't be told apart.** ADM and VQDM are both solid blue, and BigGAN and Wukong both vermillion. The probe "×" markers inherit the same clash. Use 8 distinct colour and line-style pairs, or small multiples.
- **A:** the title for (b) ("weak generators: …") is drawn under panel (a), so it reads as a caption of (a). Move it into (b)'s title.
- **B:** the ROC panels have no axis labels (FPR, TPR), and the 3 seeds (solid, dashed, dotted) have no legend. Each panel shows "probe AP" with nothing to compare it with, since AP is not read off a ROC curve. Print **our AP** (detection and unified, mean over 3 seeds) beside the probe AP in each panel.
- **B:** mark SD v1.4 as the training generator (†), as in the per-generator figure.

### 7. faithfulness
- **A: the colour scale in (c) misleads.** The trained map is dark, but every randomized map is near-uniform bright yellow. Per-map min–max normalisation stretches a nearly flat map into a "hot everywhere" map. Use one colour scale per row (the trained map's range), add a colourbar, and add two columns showing the input image and its ground-truth mask, so the reader can judge.
- **A:** "(c)" appears only in the bottom caption line. Make it a proper panel label, and move the long sentence into the LaTeX caption.
- **B:** replace code names with proper labels: "gradcam" → "Grad-CAM++", "diffseg_heldout" → "DiffSeg30k held-out", "sidset_tampered" → "SID-Set tampered", "brgen" → "BR-Gen", "semantic_lora" → "semantic LoRA", "p6" → "P6". Explain "UNINFORMATIVE" in the caption. (a) needs CIs, or the caption says "descriptive".
- **C:** in (b), start with a "trained" point at SSIM 1 so the cascade reads from left to right.

### 8. localization_examples
- **A: the predicted-mask column is missing.** Only the image and the ground truth are shown, so the figure says nothing about our model. If this is the pre-declared fallback (the L4 counts didn't match), the caption must say so. Otherwise, add the prediction overlay and the FP/FN difference columns as planned.
- **A: the "AI base, good (IoU 0.898)" ground-truth mask is entirely white.** Either the whole image is labelled edited, or the mask failed to load. Check it. A whole-image mask is not a localization example. Add to the selection rule, before the draw, that the edited share is between 1% and 90% (the training-crop rule).
- **A:** the last row is landscape while every other row is square, so the grid is misaligned. Check whether that row shows the **COCO match image** instead of the DiffSeg30k image. Every row must show the DiffSeg30k test image itself.
- **B:** "failure" for IoU 0.536 (real base) is misleading. Label rows "lowest / middle / highest third of IoU", and give the legend "white = edited".
- **B:** per-image attribution for the COCO rows (author, licence, URL) goes in the caption.

### 9. detection_per_generator
- **B:** it still shows seed 42 only. Three seeds exist, so plot the mean with ±SD (or the 3 seed points) to match the rest of the paper and the fixed text at line 342.
- **C:** the legend touches the "chance" label. In (b), say "at threshold 0.5" in the x label.

### All figures
- Use proper case for every label (AI, IoU, F1, P1–P6). No snake_case anywhere.
- Every panel needs axis labels and a panel letter. Any panel without CIs says "descriptive" or "single seed" in the caption.
- Use the same colour per model in every figure: detection, unified, NPR, AIDE, probe.
- Check each figure at final print width (84 or 174 mm). Text must stay ≥ 7 pt after scaling; several previews currently have 10–11 pt text at full width, so confirm it at real size.

---

## Part 2: Equations (manuscript vs code)

**E1 Forensic views, Sec. M1: A (incomplete).** The code applies SRM to the **grey** image ×255, clips to ±3 and divides by 3 (3 channels). F is the orthonormal 8×8 DCT-II of the grey image, log-magnitude, then standardised per image. Replace with:
```latex
\begin{equation}
R=\tfrac13\,\mathrm{clip}\bigl(\mathrm{SRM}(255\,I_{\mathrm{gray}}),-3,3\bigr),\qquad
F=\mathrm{std}\Bigl(\log\bigl(1+\bigl|D\,X_b\,D^{\top}\bigr|\bigr)\Bigr),
\end{equation}
where $I_{\mathrm{gray}}=0.299\,I_R+0.587\,I_G+0.114\,I_B$, SRM applies three fixed $5\times5$ high-pass kernels \cite{b46}, $X_b$ is an $8\times8$ block of $255\,I_{\mathrm{gray}}$, $D$ is the orthonormal DCT-II matrix, and $\mathrm{std}(\cdot)$ standardises to zero mean and unit variance over each image.
```

**E2 Fusion, Sec. M4: A (wrong; resolves the \VC tag).** The code uses **pre-norm** blocks with an MLP residual, stacked L = 2 times, with both branches updated from the previous layer's inputs. The gate is **one scalar per image**, from an MLP on the mean-pooled patch tokens, not per token.
```latex
\begin{equation}
\begin{aligned}
S^{(l)}&=\mathrm{B}\bigl(S^{(l-1)},T^{(l-1)}\bigr),\qquad T^{(l)}=\mathrm{B}\bigl(T^{(l-1)},S^{(l-1)}\bigr),\qquad l=1,2,\\
\mathrm{B}(X,Y)&=X'+\mathrm{MLP}\bigl(\mathrm{LN}(X')\bigr),\quad X'=X+\mathrm{CA}\bigl(\mathrm{LN}(X),\mathrm{LN}(Y),\mathrm{LN}(Y)\bigr),\\
g&=\sigma\Bigl(\mathrm{MLP}_g\bigl[\overline{\tilde S}\,;\,\overline{\tilde T}\bigr]\Bigr)\in(0,1),\qquad
Z=g\,\tilde S_{\mathrm{patch}}+(1-g)\,\tilde T,
\end{aligned}
\end{equation}
where $\tilde S=S^{(2)}$, $\tilde T=T^{(2)}$, the bar is the mean over the 256 patch tokens (the class token is excluded), $\mathrm{CA}$ is 8-head cross-attention and $\mathrm{MLP}$ has hidden width $4d$; $g$ is one scalar per image.
```
Also update the Notation table: "$g$: learned per-image gate".

**E3 Classification head: B (missing).** Give the attention pooling as an equation, since α is used by L_att and by ablation 4:
```latex
\begin{equation}
\alpha_p=\frac{\exp\bigl(w^{\top}\tanh(V z_p)\bigr)}{\sum_{q}\exp\bigl(w^{\top}\tanh(V z_q)\bigr)},\qquad
\hat{\mathbf p}=\mathrm{softmax}\Bigl(\mathrm{MLP}\bigl(\mathrm{LN}[\tilde s_{\mathrm{cls}}\,;\,\textstyle\sum_p\alpha_p z_p]\bigr)\Bigr),
\end{equation}
```
Cite Ilse et al. (2018) for attention-based pooling.

**E4 Loss: A (imprecise).** In the code, CE has label smoothing 0.05, BCE covers **all** samples, and **Dice and L_att cover edited samples only**. The mask target is average-pooled to the 16×16 grid for L_att. λ_seg = 1.0 and λ_att = 0.1 (`configs/base.yaml`), so that \PENDING can now be filled.
```latex
\begin{equation}
\mathcal L=\mathcal L_{\mathrm{CE}}^{\varepsilon}+\lambda_{\mathrm{seg}}\Bigl(\mathcal L_{\mathrm{BCE}}+\mathbf 1_{[y=\mathrm{edit}]}\,\mathcal L_{\mathrm{Dice}}\Bigr)+\lambda_{\mathrm{att}}\,\mathbf 1_{[y=\mathrm{edit}]}\,\mathcal L_{\mathrm{att}},
\qquad \varepsilon=0.05,\ \lambda_{\mathrm{seg}}=1,\ \lambda_{\mathrm{att}}=0.1,
\end{equation}
\begin{equation}
\mathcal L_{\mathrm{Dice}}=1-\frac{2\sum_i \hat m_i m_i+1}{\sum_i\hat m_i+\sum_i m_i+1},\qquad
\mathcal L_{\mathrm{att}}=1-\sum_{p}\alpha_p\,\bar M_p,
\end{equation}
where $\hat m_i$ is the predicted edit probability of pixel $i$, $m_i\in\{0,1\}$ its label, and $\bar M_p$ the share of edited pixels under token $p$ (average pooling to the $16\times16$ grid). The batch losses are means over the samples each term applies to.
```
Remove "with/without L_att ablation" from the \PENDING (ablation 3 was not run, per the 16 Dec note).

**E5 Verifier tolerance (b): B (incomplete).** The code also accepts a **percentage** quoted for a 0–1 value within **1 percentage point** (`PCT_TOL = 1.0`), and `area_pct` within 1 point. Add after the equation: "a percentage quoted for a value in [0,1] is accepted within 1 percentage point of $100x$." Apply the same in Algorithm 1.

**E6 Inference rule: correct** (it matches `aggregate_tiles` and `decide`). Two optional additions: ties go to "real", and the stitched map is the mean where the last border tile overlaps.

**E7 IoU and over-marking: A (definition mismatch).** The pooled IoU matches the code; write it in counts: $\mathrm{IoU}=\sum_i TP_i/\sum_i(TP_i+FP_i+FN_i)$, with $\hat M_i$ thresholded at 0.5. **But** the text defines over-marking as "the share of predicted pixels outside the true mask" (FP / (TP+FP)), while the code and figure report FP / all pixels. *Resolved (24 Dec 2026): the code's definition, FP / all pixels, is used in the text, the tables and localization panel (b):*
```latex
\mathrm{OM}=\frac{\sum_i FP_i}{\sum_i |\Omega_i|},\qquad \mathrm{Miss}=\frac{\sum_i FN_i}{\sum_i (TP_i+FN_i)}.
```

**E8 EPG: A (resolves the \VC tag; aggregation differs).** The code uses the **ratio of means**, with negative attributions clipped at 0, and a one-sided paired Wilcoxon test (EPG > area share):
```latex
\begin{equation}
\mathrm{EPG}_i=\frac{\sum_{p\in G_i}A^+_{i,p}}{\sum_{p\in\Omega_i}A^+_{i,p}},\qquad
\rho=\frac{\frac1n\sum_i\mathrm{EPG}_i}{\frac1n\sum_i |G_i|/|\Omega_i|},
\end{equation}
with $A^+=\max(A,0)$; the pre-registered criterion is $\rho\ge1.5$ together with a one-sided paired Wilcoxon test of $\mathrm{EPG}_i>|G_i|/|\Omega_i|$ at $p<0.01$.
```
(P_MAX = 0.01 in `explain/cp5.py`.)

**E9 Counterfactual consistency: A (describes a different procedure).** The code does **not** blank pixels and does not use the edited-class probability. It replaces the region's **tokens** (those with ≥ 25% of their pixels inside the region, in every tile the region covers) by the tile's mean token, then re-runs fusion and the heads. It reads the drop in **P(predicted class)**, compares it with 10 equal-count random token sets drawn per tile, and scores **each region separately**. CC is the **share of passing regions**, and regions with no qualifying token are not scored.
```latex
\begin{equation}
\mathrm{pass}(E)=\mathbf 1\bigl[\Delta(E)\ge\delta\ \wedge\ \Delta(E)>\bar\Delta_{\mathrm{rand}}(E)\bigr],\qquad
\mathrm{CC}=\frac{1}{|\mathcal R|}\sum_{E\in\mathcal R}\mathrm{pass}(E),
\end{equation}
where $\Delta(E)=p_{\hat y}(I)-p_{\hat y}(I\setminus E)$ is the fall in the image-level probability of the predicted class $\hat y$ when the tokens of region $E$ (those with at least 25\% of their pixels inside $E$, in every tile $E$ covers) are replaced by their tile's mean token, $\bar\Delta_{\mathrm{rand}}(E)$ is the mean fall over ten random token sets of the same size per tile, $\delta=0.2$, and $\mathcal R$ is the set of scored cited regions.
```
Update the prose before it and the Notation entry for δ to match.

**E10 HR-GT: B (precise it).** The code pools over images. Each report adds 1 verdict check plus 1 check per cited region **box**, and a missing report counts as 1 checkable, 1 wrong:
```latex
\begin{equation}
\mathrm{HR\text{-}GT}=\frac{\sum_{i}\bigl(\mathbf 1[v_i\ne y_i]+\sum_{b\in\mathcal B_i}\mathbf 1[\phi(b,M_i)<0.1]\bigr)}{\sum_i\bigl(1+|\mathcal B_i|\bigr)},
\qquad
\phi(b,M)=\begin{cases}|b\cap M|/|b|, & |b|>0,\\ 0, & |b|=0,\end{cases}
\end{equation}
where $v_i$ is the report's verdict, $y_i$ the true class, $\mathcal B_i$ the boxes of the edited-region claims of report $i$ (attribution and global claims are not checkable), and $M_i$ the true mask (empty for real and generated images). $|b|$ is the box's full area: the part of a box outside the image counts as outside the mask. An edited-region claim that cites no region is scored on an empty box ($|b|=0$, so $\phi=0$) and always counts as wrong.
```
*Updated 24 Dec 2026 (Codex on #187):* $\phi$ makes the empty-box case explicit, as `verifier.box_inside_fraction` returns 0 for it (`NO_REGION_BOX`). The working manuscript states this rule in words; v2 should use $\phi$ in the equation.

**E11 GR / HR-E: B.** Make it explicit that HR-E = 1 − GR is over the **first-pass** claims (as the verifier text says).

**E12 Stale text around the equations: A.** Line 342 still says "one training seed (42)" and mentions the human study. The data table still lists P2 as "486 … development" and has a \PENDING for robustness. These are handled in the PR F fill, but the equations section must not keep the "human study, Fleiss' κ" sentence.

---

## Order of work
1. PR E2a: the figure fixes above, then a re-render (CPU) and a fresh set of previews for a second look.
2. PR F (manuscript): replace E1–E11, fill λ, remove both \VC tags, and confirm every equation against the code with a test or a comment line (`% source: file:function`), as the verifier tolerance already has.
3. Check that the manuscript compiles, then rerun nb25.

---

## Part 3: re-check against `main` and added equations (24 Dec 2026)

Checked on `main` at `3fc227e`, against the same files as Part 2 plus `models/{trace,eviground,heads}.py`,
`eval/rescore.py`, `reporting/{stats,ablation2,ablation2_trace,ablation5}.py`.

### Re-check of E1–E12

- **No equation changed.** Since `8a6d776` (the commit Part 2 was checked on), only
  `models/eviground.py` and `models/heads.py` changed, and only by adding the trace-only arm (T3,
  23 Dec). The full model's code paths are unchanged:
  - `MaskDecoder` still builds `top = _conv(2d)` and concatenates `[Z, \tilde T]` unless `top_in` is given;
  - the fused forward pass is unchanged;
  - `param_groups` only guards for a missing semantic branch.
- `train/losses.py`, `eval/tiled.py`, `explain/{cc,faithfulness,cp5,verifier}.py`, `models/views.py`,
  `models/fusion.py` and `configs/base.yaml` are byte-identical to `8a6d776`.
- **The working manuscript carries every fix.** All of E1–E11 are in `paper/eviground_manuscript.tex`,
  and the stale text of E12 is gone (no "one training seed", no Fleiss' κ). The two `\VC` hits are
  only the macro's definition, not uses.
- **Over-marking (E7, Part 1 item 5):** one definition everywhere, OM = FP / all pixels:
  - code: `rescore.ratios`, `tiled.pooled`, `fp_share_of_pixels`;
  - manuscript: the OM equation;
  - localization figure: panel (b);
  - ledger: "over-marking … of pixels".
  The error table (`reporting/errors.py`) reports a different, separately named measure, **false
  marks = FP / edited pixels**. It is never called over-marking (`docs/V2_NOTES.md` corrected the same day).

### E13 Trace-only forward pass (ablation 2's trace-only arm, T3): new

Code: `EviGround._trace_only_heads`, `_trace_tokens`, `MaskDecoder(top_in=d)`
(`models/eviground.py`, `models/heads.py`).

- **Removed:** the semantic branch (no CLIP, no LoRA), the RGB view, the fusion and the gate.
- **Kept:**
  - the trace branch (EfficientNet-B0 on $[R;F]$, 4 channels);
  - its stride-16 map, projected by a $1\times1$ convolution to width $d=512$ and pooled to CLIP's
    $16\times16$ grid only if it is not already that size;
  - the class head (E3), with the mean trace token in place of $\tilde s_{\mathrm{cls}}$;
  - the decoder, with both trace laterals and $Z$ alone at the top.
```latex
\begin{equation}
\begin{aligned}
(S_4,S_8,S_{16})&=\mathrm{EffNet}\bigl([R\,;\,F]\bigr),\qquad
Z=\mathrm{tok}_{16\times16}\bigl(W_{1\times1}*S_{16}\bigr)\in\mathbb R^{256\times d},\\
\hat{\mathbf p}&=\mathrm{softmax}\Bigl(\mathrm{MLP}\bigl(\mathrm{LN}[\bar z\,;\,\textstyle\sum_p\alpha_p z_p]\bigr)\Bigr),\qquad
\bar z=\tfrac1{256}\textstyle\sum_p z_p,\\
\hat M&=\sigma\bigl(\mathrm{Dec}(Z;\,S_8,S_4)\bigr),
\end{aligned}
\end{equation}
```
where $\mathrm{tok}_{16\times16}$ average-pools to $16\times16$ when needed and flattens to tokens, and
$\alpha_p$ is E3's attention pooling over $Z$. $\mathrm{Dec}$ is the full model's FPN-lite decoder with
its top convolution reading $Z$ ($d$ channels) instead of $[Z;\tilde T]$ ($2d$). The loss is E4,
unchanged. The output has no gate.

### E14 Pooled localization metrics, as computed: new (consolidates E7)

Code: `rescore.pooled_counts`, `rescore.ratios`; the same as `tiled.pooled`.

Every term is a ratio of counts **summed over all pixels of all images in the set** (pooled), never
a mean of per-image values. $\hat M_i$ is thresholded at 0.5. The pixel set $\Omega_i$ is the whole
image. The edited class is the positive class.
```latex
\begin{equation}
\mathrm{IoU}=\frac{\sum_i TP_i}{\sum_i(TP_i+FP_i+FN_i)},\qquad
\mathrm{F1}=\frac{2\sum_i TP_i}{2\sum_i TP_i+\sum_i FP_i+\sum_i FN_i},
\end{equation}
\begin{equation}
\mathrm{OM}=\frac{\sum_i FP_i}{\sum_i|\Omega_i|},\qquad
\mathrm{Miss}=\frac{\sum_i FN_i}{\sum_i(TP_i+FN_i)},\qquad
\mathrm{PixAcc}=\frac{\sum_i(TP_i+TN_i)}{\sum_i|\Omega_i|}.
\end{equation}
```
- A ratio whose denominator is 0 is undefined (`None`), not 0.
- A per-image F1 (`mean_f1_per_image`) exists only as a separately named descriptive value. The
  reported F1 is the pooled one above.
- Confidence intervals resample whole images, so the counts of an image stay together (E15).

### E15 Paired bootstrap, CIs and p-values: new

Code: `reporting/stats.py` (`paired_bootstrap_draws`, `paired_bootstrap_diff`, `bootstrap_p`,
`share_p`). $B=10{,}000$ resamples, seed 42, $\alpha=0.05$.

- **Paired:** both models' statistics are computed on the **same** resampled images in every draw.
- **Resampling unit:**
  - the image (P2, P6);
  - the image stratified by generator × label (P1);
  - the BR-Gen source image as a cluster (P3).
- **CI:** the plain percentile interval of the $B$ draws of $\Delta^{*}_b=\theta_A^{*}-\theta_B^{*}$.
  Draws where a statistic is undefined are dropped, and $B$ counts only the defined draws.
```latex
\begin{equation}
\mathrm{CI}_{95}=\bigl[q_{0.025}(\Delta^{*}),\,q_{0.975}(\Delta^{*})\bigr].
\end{equation}
```
There are **two p rules**. Each was fixed in its own amendment, and they must not be mixed.
- **Ablation 5** (ANALYSIS_PLAN, 15 Dec 2026; `bootstrap_p`). A draw equal to 0 counts on both
  sides; the floor $1/(B+1)$ is reported as "< 1/B":
```latex
\begin{equation}
p=\frac{k+1}{B+1},\qquad k=\min\bigl(B,\;2\min(\#\{\Delta^{*}_b\le0\},\,\#\{\Delta^{*}_b\ge0\})\bigr).
\end{equation}
```
- **Ablation 2, both arms** (ANALYSIS_PLAN, Tranche 2 amendment of 15 Dec 2026; `share_p`). This
  rule has no $+1$, so $p=0$ is possible when no draw crosses 0:
```latex
\begin{equation}
p=\min\Bigl(1,\;\tfrac{2}{B}\min\bigl(\#\{\Delta^{*}_b\le0\},\,\#\{\Delta^{*}_b\ge0\}\bigr)\Bigr).
\end{equation}
```

### E16 Holm correction and the three-part "real" rule: new

Code: `stats.holm`; `ablation2.decide` (both arms, via `ablation2_trace`).

**Holm step-down.** The adjusted p is computed within one family:
- ablation 2 semantic-only: 5 tests;
- ablation 2 trace-only: its own 5;
- ablation 5: 3.

Order the family's $m$ raw p-values $p_{(1)}\le\dots\le p_{(m)}$ (stable order for ties):
```latex
\begin{equation}
\tilde p_{(j)}=\max_{l\le j}\,\min\bigl(1,\,(m-l+1)\,p_{(l)}\bigr).
\end{equation}
```
**Three-part rule (ablation 2).** A difference $\Delta$ (full model − ablation, seed 42) is called
**real** only if all three hold. Otherwise it is "no detectable difference":
```latex
\begin{equation}
\mathrm{real}\iff 0\notin\mathrm{CI}_{95}(\Delta)\ \wedge\ \tilde p<0.05\ \wedge\ |\Delta|>2\,\mathrm{SD}_3,
\end{equation}
```
- $\mathrm{SD}_3$ is the sample SD ($n-1$) of the full model's three seeds (42, 123, 2026) for that
  metric.
- $2\,\mathrm{SD}_3$ was **fixed in the amendment before any ablation result** (`ablation2.TWO_SD`,
  15 Dec 2026):
  - P1 mean accuracy 0.0094;
  - P3 IoU 0.0287 and P3 F1 0.0300;
  - P2 values on all 2,434 images.
- The trace-only arm reuses these, except for P2. Its P2 values are on the 1,948 images outside the
  CP4 dev hold-out (IoU $2\times0.00225$, F1 $2\times0.00195$; amendment of 23 Dec 2026,
  `ablation2_trace.TWO_SD`).
- The comparison is strict ($>$).
- Ablation 5 has no SD term: its result is the CI and the Holm p alone.
- *Example of reading the rule:* ablation 2 P1 has a CI that excludes 0 and Holm p = 0.0006, but
  $|\Delta|<2\,\mathrm{SD}_3$, so it is "significant, but within seed variation", not "real" (Part 1, item 2).
