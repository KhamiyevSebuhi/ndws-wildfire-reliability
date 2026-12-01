# Rules for AI coding assistants (Claude Code, Codex) in this repo

Project: next-day wildfire spread prediction on the NDWS dataset + reliability analysis. See README.md.

Must never change:
- Channel order and names: only from `src/constants.py`.
- Interfaces: `get_dataloaders()` -> `(x, y, valid)`; `model(x)` -> logits `(B,1,64,64)`;
  `compute_metrics(prob, y, valid, threshold)`; run outputs in `runs/<name>/`.
- Normalization statistics come from TRAIN only (`data/processed/stats.json`).
- Pixels with label -1 are excluded from loss and metrics through `valid`.
- The test split is used ONCE, after the code freeze (`--final-test`). Never pick thresholds,
  epochs or hyperparameters on test.
- Fake data (`src/fake_data.py`) is for tests only; never report its numbers.

Workflow:
- Run `python -m pytest -q tests` after every change; all tests must pass.
- Small changes, one task per branch `feat/<name>-<task>`, pull request reviewed by the partner.
- Explain every change so the team member can defend it line by line (individual defense).
