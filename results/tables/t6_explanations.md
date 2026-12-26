### Hallucination against the real masks (HR-GT)

HR-GT: share of checkable claims the ground-truth mask contradicts (lower is better), flagged masks excluded; 95% bootstrap CIs (image unit, 10,000 resamples, seed 42). Verdict accuracy follows our detector for every variant built on it; the image-shown baseline gives its own verdict. Paired comparisons come from ablation 5 (Holm family for no verifier, fixed template and image shown; descriptive for the others).

| Model | All claims · HR-GT | All claims · 95% CI | Region claims · HR-GT | Region claims · 95% CI | Verdict · Accuracy | Verdict · 95% CI |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: |
| *P6, 1,474 images* | | | | | | |
| Grounded (final) | **0.174** | [0.157, 0.191] | **0.161** | [0.139, 0.185] | 0.816 | [0.796, 0.836] |
| No verifier | 0.176 | [0.159, 0.194] | 0.167 | [0.145, 0.191] | 0.816 | [0.796, 0.836] |
| Fixed template | 0.220 | [0.201, 0.238] | 0.241 | [0.218, 0.266] | 0.816 | [0.796, 0.836] |
| Template as run | 0.228 | [0.209, 0.247] | 0.254 | [0.229, 0.279] | 0.816 | [0.796, 0.836] |
| *P6 image subset, 486 images* | | | | | | |
| Grounded (final), subset | 0.158 | [0.130, 0.188] | 0.131 n.s. | [0.097, 0.167] | 0.819 | [0.784, 0.852] |
| No verifier, subset | 0.162 | [0.133, 0.193] | 0.140 | [0.105, 0.179] | 0.819 | [0.784, 0.852] |
| Fixed template, subset | 0.200 | [0.170, 0.232] | 0.212 | [0.171, 0.253] | 0.819 | [0.784, 0.852] |
| Template as run, subset | 0.213 | [0.181, 0.246] | 0.231 | [0.189, 0.275] | 0.819 | [0.784, 0.852] |
| Image shown, subset | 0.591 | [0.542, 0.639] | 0.183 | [0.112, 0.255] | 0.313 | [0.272, 0.354] |
| Image shown, all boxes, subset | 0.478 | [0.443, 0.512] | 0.333 | [0.287, 0.382] | 0.313 | [0.272, 0.354] |

- Bold: best in its column and block, with the paired 95% CI against every other row of the block excluding 0.
- n.s.: best value, but a paired 95% CI against another row includes 0.
