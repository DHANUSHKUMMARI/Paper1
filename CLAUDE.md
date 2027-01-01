# CLAUDE.md

## Token & Workflow Efficiency
- Read only the specific files and functions needed for the task.
- Run targeted unit tests (`-q`) during iteration; run full checks only once before pushing.
- Keep status updates and explanations concise and bulleted.

## Run instructions for Colab notebooks
Never give run instructions from memory. Before telling anyone to run a notebook, check each point against that notebook's generator (`tools/notebooks/make_nbXX.py`) on the branch that will run:
- **GPU:** quote the `gpuType` in `META` and any GPU check in the notebook (e.g. `session.gpu_type(GPU) == 'T4'`).
- **Inputs to type:** list every `REQUIRED` value (e.g. `CU_BALANCE_START`) and the value to enter.
- **Prerequisites:** confirm that the previous run's outputs pass every check the notebook runs at the start (status fields, hashes, file counts).
- **Time and cost:** compute both at that GPU's rate (`session.CU_RATES`) and the notebook's `BALANCE_FACTOR`. Also give the latest time at which the notebook stops itself.

If any point cannot be checked, say so instead of guessing.
