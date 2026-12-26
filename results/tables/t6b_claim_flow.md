### Claims through the verifier (P6)

Claims of the 1,474 P6 reports with unflagged masks, limitation statements left out; checkable and wrong claims are scored against the ground truth as in HR-GT, the verdict once per report. A retry rewrites the whole report, so a rejected claim cannot be matched to a claim of the final report: first pass = accepted at once + rejected; final = kept unchanged + written in a retry; an accepted claim not in the final report was lost when a retry rewrote its report (its fate is not tracked). Dropped: claims still failing after the last retry (a subset of the rejected). † Post hoc: notebook 29's claim flow from CP6's per-report file, used only after it reproduced every hashed CP6 count (reporting/claimflow.py).

| Stage | Claims | Checkable | Wrong |
| :--- | ---: | ---: | ---: |
| *First pass†* | | | |
| Accepted at once | 4,753 | 1,220 | 198 |
| – kept unchanged | 4,749 | 1,219 | 198 |
| – not in the final report | 4 | 1 | 0 |
| Rejected | 240 | 41 | 13 |
| Verdict (one per report) | 1,474 | 1,474 | 271 |
| Total | — | 2,735 | 482 |
| *Final reports†* | | | |
| Kept unchanged | 4,749 | 1,219 | 198 |
| Written in a retry | 98 | 14 | 1 |
| Verdict (one per report) | 1,474 | 1,474 | 271 |
| Total | — | 2,707 | 470 |
| Dropped after the last retry | 74 | — | — |
