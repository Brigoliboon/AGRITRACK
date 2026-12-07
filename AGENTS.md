# AGENTS.md

Fieldscope is a Streamlit app that upscales plant photos 4× with three bundled TorchScript models (SRGAN, SR3, SwinIR).

## Source of truth

[REQUIREMENTS.md](REQUIREMENTS.md) and [IMPLEMENTATION.md](IMPLEMENTATION.md) are the source of truth. If something is not in them, ask first. Do not invent features, numbers or deadlines; mark unknowns as "TBD (confirm with Boon)".

## Repo layout

Committed tree at the repo root: `app.py`, `inference.py`, `requirements.txt`, `README.md`, `sample.png`, `Fieldscope_Streamlit.zip`. The `models/` directory is extracted from `Fieldscope_Streamlit.zip` at startup by `app.py` when those files are missing; it is not committed loose at the root. `examples/` and `.streamlit/config.toml` live inside the zip.

`app.py` extracts only `models/` members (no path traversal). `inference.load_models()` reads `models/manifest.json`, concatenates each model's listed parts, verifies the SHA-256 hash, and `torch.jit.load`s each graph on CPU. Google Drive is used only by Colab training and the export notebook `07_Fieldscope_Streamlit` for raw checkpoints; runtime inference never talks to Drive.

## Fixed stack

Python and Streamlit on Community Cloud; PyTorch for CPU inference. Training happens in Google Colab starting from the existing weights. No Colab session or Drive credentials at runtime.

## Build loop

1. Pick the first unchecked item in [IMPLEMENTATION.md](IMPLEMENTATION.md).
2. Branch off `main`: `feat/...`, `fix/...`, `docs/...` or `ci/...`. Never push to `main` directly.
3. Make the smallest change that satisfies the cited requirement ids.
4. Run the available checks (lint, tests/smoke check) and fix all failures.
5. Open one PR per item.
6. In the same PR, tick the checkbox and add a dated progress log line to `IMPLEMENTATION.md`.
7. The owner merges. Merging to `main` redeploys the live Streamlit Community Cloud app.

## Commits

Use conventional commits: `feat:`, `fix:`, `docs:`, `chore:`, `ci:`, `refactor:`, optionally with a scope, e.g. `fix(inference): use per-tile SR3 seed`.

## PR template

```markdown
## What
<what changed>

## Covers
<requirement ids, e.g. FR-7, NFR-2>

## Tests
<commands run and results>

## Notes
<risks, follow-ups or "none">
```

## Rules

- Never commit secrets, raw checkpoints, dataset images or client photos.
- The exported `Fieldscope_Streamlit.zip` (TorchScript graphs plus `models/manifest.json` with pinned hashes) is intentionally in the repo.
- Re-export produces a new `Fieldscope_Streamlit.zip` with new hashes in `models/manifest.json`, committed through a PR.
- Keep inference preprocessing identical to training: RGB input in [0,1], 64 px tiles with the existing pad/step/crop, clamp output.
- Weight changes must update the pinned hashes in `models/manifest.json` and ship a new `Fieldscope_Streamlit.zip` in the same PR.
- Do not change the frozen train/validation/test split.
- Merging to `main` redeploys the live Streamlit Community Cloud app, so never push to `main` directly.
- If it is not in `REQUIREMENTS.md` or `IMPLEMENTATION.md`, ask first.
