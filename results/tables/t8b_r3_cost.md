### R3 (SIDA-7B) compute and Part B

CU by balance as read by Dhanush (docs/EXPERIMENT_LOG.md); runtime hours as recorded. Part B (SIDA-7B-description on the 486-image P6 subset): not run (budget); the probe described 21 of 486 images, and the projected R3 total was 37.47 CU against the pre-registered cap of 15.0 CU.

| Session | Notebook | GPU | Hours | CU by balance | Balance |
| :--- | :---: | :---: | ---: | ---: | :---: |
| Fidelity subset (CPU) | 35a | none (CPU runtime) | 0.76 | 0.01 | 48.95 → 48.94 |
| Session 1: failed at the end of the fidelity block | 35 | L4 | — | 2.21 | 48.94 → 46.73 |
| Session 2: fidelity done; Part A stopped after 3 × 50 images | 35 | L4 | 0.86 | 2.20 | 46.73 → 44.53 |
| Part A | 35 | L4 (bf16, batch 1) | 2.67 | 7.18 | 44.53 → 37.35 |
| Part B probe (stopped: over budget) | 35b | L4 (bf16, batch 1) | 0.46 | 1.37 | 37.35 → 35.98 |
