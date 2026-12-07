# Fieldscope

Fieldscope is a Streamlit app for agricultural photo enlargement. A user uploads a low-res plant photo (or uses the bundled sample) and three trained models — SRGAN, SR3 diffusion and SwinIR — each produce a 4× upscale from 64 × 64 tiles to 256 × 256, side by side on the same input. Results can be inspected at detail level and downloaded as PNG. Uploaded images are processed on the server and the current result is kept in the visitor's session.

Published scores use the held-out set of 79 crop pairs shown in the app's **Model results** tab.

| Model | PSNR | SSIM | LPIPS |
| --- | --- | --- | --- |
| SRGAN | 22.1228 | 0.6276 | 0.2527 |
| SR3 | 20.0928 | 0.4252 | 0.4280 |
| SwinIR | 23.1242 | 0.6950 | 0.2857 |
| Bicubic | 21.4282 | 0.5703 | 0.5206 |

Higher PSNR and SSIM indicate closer pixel and structure matches; lower LPIPS indicates a closer perceptual match.

## Run locally

The committed tree at the repo root is `app.py`, `inference.py`, `requirements.txt`, `README.md`, `sample.png` and `Fieldscope_Streamlit.zip`. Use Python 3.11, then:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

`app.py` creates the `models/` directory at startup by extracting the `models/` members of `Fieldscope_Streamlit.zip` when those files are missing. The loose `models/` directory, `examples/` and `.streamlit/config.toml` are **not** in the committed root tree; they live inside the zip.

## Deployment

The app is hosted on Streamlit Community Cloud and auto-redeploys on pushes to the connected branch. Set up the app against `GreyHat25/AGRITRACK`, branch `main`, entry point `app.py`, with Python 3.11 under Advanced settings. Live URL: https://agritrack-ojmjsigmvqe5xvxvxpuc6q.streamlit.app/

Cloud inference runs on CPU. No Colab session or Drive credentials are needed at runtime.

## Where the model weights come from

The deployed app does **not** load weights from Google Drive.

- The TorchScript inference graphs are bundled in the repo in `Fieldscope_Streamlit.zip`: `models/SR3.00.bin`, `models/SRGAN.00.bin`, `models/SwinIR.00.bin` and `models/manifest.json`.
- At startup `app.py` extracts the missing `models/` files from that zip (only `models/` members, no path traversal).
- `inference.load_models()` reads `models/manifest.json`, concatenates each model's listed parts, verifies the SHA-256 hash against the manifest, and `torch.jit.load`s each graph on CPU.

Google Drive is only where Colab training and the export notebook `07_Fieldscope_Streamlit` read the raw checkpoints from. Runtime inference never talks to Drive.

Re-exporting produces a new `Fieldscope_Streamlit.zip` with new hashes in `models/manifest.json`, and that zip is committed through a PR. Never commit raw checkpoints, dataset images or client photos. The exported `Fieldscope_Streamlit.zip` is intentionally in the repo.

## Documents

- [REQUIREMENTS.md](REQUIREMENTS.md) — what the app does today and the agreed fixes and constraints.
- [IMPLEMENTATION.md](IMPLEMENTATION.md) — milestones, requirement-id coverage and progress log.
- [AGENTS.md](AGENTS.md) — repo rules, build loop and PR template.
