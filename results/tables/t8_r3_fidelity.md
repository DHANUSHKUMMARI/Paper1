### R3†: SIDA-7B fidelity check

The authors' released test code on the 2,000-image SID-Set test subset, against the SIDA paper (Tables 2 and 3). Both checks within their pre-registered limits: yes. Part B (SIDA's explanations): not run (budget); 21 of 486 images described before the projection rule stopped it (projected R3 total 37.47 CU, cap 15.00 CU).

| Check | Our run | SIDA paper | Difference (points) | Limit (± points) |
| :--- | ---: | ---: | ---: | ---: |
| Tampered-region cIoU (%) | 42.69 | 43.8 | −1.11 | 5.0 |
| Class-mean accuracy (%) | 95.10 | 93.5 | 1.60 | 3.0 |

- †: post hoc (dated ANALYSIS_PLAN amendments); descriptive, CIs only.
