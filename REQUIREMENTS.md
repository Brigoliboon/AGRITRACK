# Fieldscope requirements

Source of truth for what the app does today and what has been agreed to change. If a requirement is not listed here, confirm with Boon before building it.

## Functional requirements

### FR-1 Photo input (today)
The app accepts a PNG, JPEG or WebP upload, with a bundled `sample.png` fallback. Images over 32 megapixels are rejected and undecodable files show an error. Today uploads are converted with `.convert("RGB")` and EXIF-transposed.

### FR-2 Per-model 4× outputs (today)
For a 64 × 64 input the app returns one 256 × 256 upscale per model: SRGAN, SR3 (diffusion) and SwinIR. Larger inputs are processed as 64 px tiles with the existing pad/step/crop logic and stitched into one full-size canvas per model.

### FR-3 Detail inspector (today)
A "Inspect a detail" section compares the same region across a chosen model and a bicubic baseline, with horizontal/vertical position sliders.

### FR-4 Model results tab (today)
A "Model results" tab shows PSNR, SSIM and LPIPS on 79 held-out crop pairs for SRGAN, SR3, SwinIR and bicubic.

### FR-5 PNG download (today)
Each model's card in "Full images" has a "Download PNG" button producing `<model>-4x.png`.

### FR-6 Test against the original photo (today)
When the visitor has uploaded a photo whose shorter side is at least 256 px, a checkbox enables a mode where a 256 × 256 region is selected, reduced to a clean bicubic 64 × 64 crop, run through the models, and compared to the original region with mean absolute RGB error and optional error maps. The bundled sample does not offer this mode.

### FR-7 Visible full-size outputs
Full-size outputs for SRGAN, SR3 and SwinIR must be visible on the page. Today they render as tiny thumbnails in the "Full images" cards.

### FR-8 No pre-shrink of larger uploads
Do not shrink uploads whose long edge exceeds 512 px before upscaling. Only upscale small images or a chosen crop, and say "already high-res" when appropriate. Today the default-on "faster preview" checkbox shrinks such uploads to 512 px first; if that checkbox is turned off and the image is over 1 megapixel, the app refuses to run.

### FR-9 Synthetic label for test mode and realistic degradation
Label the "Test against the original photo" mode as synthetic, or add a realistic-degradation option. Today it feeds a clean bicubic 64 × 64 shrink of a 256 × 256 crop.

### FR-10 Per-tile SR3 noise seed
The SR3 diffusion seed must vary per tile. Today `inference.py` uses a single fixed seed, 85000, for every tile.

### FR-11 Alpha and 16-bit PNG handling
Handle alpha channels and 16-bit PNGs correctly. Today images are converted with `.convert("RGB")`, which discards alpha and can mishandle 16-bit data.

### FR-12 Real-world photo quality
The models must perform well on real blurry phone photos, including blur, noise and JPEG compression at quality around 60–75. Today training uses clean bicubic-only 64 → 256 pairs, and SR3 trails bicubic on held-out pairs.

## Non-functional requirements

### NFR-1 CPU inference on Streamlit Cloud
Inference runs on CPU on Streamlit Community Cloud with no Drive credentials and no Colab session at runtime.

### NFR-2 Reasonable latency
Interactive latency for a typical upload must stay reasonable. Concrete target: TBD (confirm with Boon).

### NFR-3 Verified weights
`inference.load_models()` verifies each model's SHA-256 against `models/manifest.json` before `torch.jit.load`; a mismatch fails loudly.

## Constraints

### C-1 Fixed stack
Python and Streamlit on Community Cloud, with PyTorch for inference.

### C-2 Training in Colab
Training happens in Google Colab starting from the existing weights.

### C-3 Client data locality
Client data stays in the client's Drive. Never commit raw checkpoints, dataset images or client photos. The exported `Fieldscope_Streamlit.zip` (TorchScript graphs plus `models/manifest.json` with pinned hashes) is intentionally in the repo and is updated through a PR.

### C-4 Frozen split
The frozen source-group-aware train/validation/test split must be kept.

## Out of scope

- New models beyond SRGAN, SR3 and SwinIR.
- User accounts or authentication.

## Change log

- **2026-12-07** — Initial requirements written from the current code and the agreed fixes; unknowns marked TBD (confirm with Boon).
