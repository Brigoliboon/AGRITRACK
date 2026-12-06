# Fieldscope
Agricultural 4× super-resolution with SRGAN, SR3 and SwinIR. Use the sample or upload a 64 × 64 RGB crop. Compare live reconstructions and download each 256 × 256 PNG. Uploaded images are processed on the server and the current result is kept in the visitor's session.

## Run locally
Use Python 3.11, run `pip install -r requirements.txt`, then `streamlit run app.py`.

## Publish
Extract this package and commit its contents to the root of your GitHub repository, including models/, examples/, sample.png and .streamlit/config.toml. In Streamlit Community Cloud create an app, select GreyHat25/AGRITRACK and branch main, choose app.py and set Python to 3.11 under Advanced settings. Deploy and use the generated streamlit.app URL. No Colab session or Drive credentials are needed after export.

## Model assets
The models directory contains frozen inference graphs exported from the team's verified checkpoints. Keep all numbered parts together. Published scores use the held-out set of 79 pairs. Cloud inference uses CPU and the test-set timings were measured separately on a Tesla T4.
