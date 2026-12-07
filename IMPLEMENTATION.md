# Fieldscope implementation plan

Milestones in order. Each item cites its requirement id in [REQUIREMENTS.md](REQUIREMENTS.md). All items are unchecked until merged through a PR.

## M1 — Docs and CI

- [ ] Write `REQUIREMENTS.md`, `IMPLEMENTATION.md`, `AGENTS.md` and update `README.md` (drafted, awaiting review — not yet merged) — FR-1–FR-12, NFR-1–NFR-3, C-1–C-4
- [-] Add minimal CI: `ruff` lint plus an import/smoke check of `inference.py` — NFR-3, C-1 — **dropped per Boon 2026-12-07, quick job, no CI**
- [-] Add a PR template (What / Covers / Tests / Notes) — C-1 — **dropped per Boon 2026-12-07, quick job, no CI**

## M2 — App cleanup

While doing this work, keep CPU inference and reasonable latency (NFR-1, NFR-2, C-1).

- [x] Show full-size SRGAN, SR3 and SwinIR outputs on the page instead of thumbnails — FR-7
- [x] Stop pre-shrinking uploads over 512 px; upscale small images or a chosen crop, and say "already high-res" when appropriate — FR-8
- [x] Label the test mode as synthetic, or add a realistic-degradation option — FR-9
- [x] Use a per-tile SR3 noise seed instead of the fixed 85000 — FR-10
- [x] Handle alpha channels and 16-bit PNGs correctly — FR-11

## M3 — Dataset rebuild

- [ ] Build HR targets from random 256 px crops of the full originals instead of whole-photo thumbnails — FR-12, C-4
- [ ] Drop or down-weight the 143 small originals (min side < 512 px) and the roughly 27 softest HR images — FR-12, C-4
- [ ] Cap the large bursts in validation and test, and add a one-image-per-source-group evaluation subset — FR-12, C-4
- [ ] Down-weight the 50-shot training burst — FR-12, C-4
- [ ] Keep the frozen source-group-aware train/validation/test split unchanged — C-4

## M4 — Retrain with realistic degradation in Colab

- [ ] Apply Real-ESRGAN-style degradation on the fly: two rounds of blur, resize, noise and JPEG at quality 30–95 — FR-12, C-2
- [x] Fine-tune SwinIR first from the current `best.pth` — FR-12, C-2
- [x] Retrain SRGAN: L1 warm-up, then GAN training with the discriminator reset — FR-12, C-2
- [x] Retrain SR3 and try 50 DDIM steps; drop SR3 if it still trails bicubic — FR-12, C-2
- [ ] Validate on a degraded validation set plus 20–30 real phone photos — FR-12

## M5 — Re-export and deploy

- [ ] Re-run export notebook `07_Fieldscope_Streamlit` with the new checkpoint IDs and hashes. This produces a new `Fieldscope_Streamlit.zip` with updated hashes in `models/manifest.json` — NFR-3, C-2
- [ ] Commit the new `Fieldscope_Streamlit.zip` and any app updates through a PR; never commit raw checkpoints, dataset images or client photos — NFR-3, C-3
- [ ] Confirm the live Streamlit Community Cloud app redeploys from `main`, then obtain client sign-off — NFR-1, C-1

Runtime still loads the TorchScript graphs from the committed `Fieldscope_Streamlit.zip` / extracted `models/` directory with hash verification. It does not pull weights from Drive; Drive is only used by Colab training and the export notebook.

## Progress log

- **2026-12-07** — Diagnosis done. The inference pipeline matches training; the failures come from clean-bicubic-only training data. The dataset scan found the pairs intact and no leakage. Root docs drafted, awaiting review and commit.
- **2026-12-07** — M2 app cleanup done on `fix/m2-app-cleanup` (FR-7 to FR-11), plus one light usability polish commit at Boon's request. M1 CI and PR template dropped per Boon, quick job, no CI. Delivered through a PR at Boon's request.
- **2026-12-08** — SwinIR fine-tuned with realistic degradation and swapped into `Fieldscope_Streamlit.zip` (realistic-capped test PSNR 19.80→20.88, SSIM 0.467→0.508, LPIPS 0.575→0.485; old clean test dropped 24.13→23.04, as expected). SRGAN and SR3 unchanged for now.
- **2026-12-08** — Fine-tuned SRGAN and SR3 with realistic degradation and swapped them into `Fieldscope_Streamlit.zip`. Realistic-capped test, old→new: SRGAN PSNR 19.90→19.95, LPIPS 0.503→0.447; SR3 PSNR 18.79→19.31, LPIPS 0.605→0.426. SR3 also improved on the clean set.
