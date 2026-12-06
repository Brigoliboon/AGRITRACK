from pathlib import Path
import hashlib
import io

from PIL import Image, UnidentifiedImageError
import streamlit as st
from inference import NAMES, load_models, reconstruct

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Fieldscope · Crop reconstruction", page_icon="🌱", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"] {background:#17392e}
[data-testid="stSidebar"] :is(h1,h2,h3,p,label,span) {color:#f0f5ec}
.block-container {max-width:1240px;padding-top:2.7rem}
h1 {font-family:Georgia,serif!important;font-weight:500!important;letter-spacing:-.045em}
[data-testid="stImage"] img {border-radius:8px}
</style>""", unsafe_allow_html=True)
st.sidebar.title("Fieldscope")
st.sidebar.caption("Agricultural super-resolution")
view = st.sidebar.radio("Workspace", ["Reconstruction studio", "Test results"])
st.sidebar.divider()
st.sidebar.caption("ITIM 85 · 4× single-image super-resolution")

if view == "Test results":
    st.title("Test results")
    st.write("All methods received the same 79 held-out crops. Times are mean inference times on the Tesla T4 used for evaluation.")
    st.table([
        {"Method":name,"PSNR ↑ (dB)":psnr,"SSIM ↑":ssim,"LPIPS ↓":lpips,"Time (ms)":ms}
        for name, psnr, ssim, lpips, ms in [
            ("SRGAN","22.1228","0.6276","0.2527",7.7),("SR3","20.0928","0.4252","0.4280",201.2),
            ("SwinIR","23.1242","0.6950","0.2857",35.7),("Bicubic","21.4282","0.5703","0.5206",0.3)]
    ])
    st.write("SwinIR recorded the highest pixel fidelity (PSNR) and structural similarity (SSIM). SRGAN had the smallest perceptual distance (LPIPS) and the shortest runtime among the three trained models.")
    st.stop()

st.title("Reconstruction studio")
st.write("Compare how three trained models reconstruct fine detail from the same low-resolution crop.")
source = st.radio("Input source", ["Sample crop", "Upload image"], horizontal=True)
if source == "Sample crop":
    raw = (ROOT / "sample.png").read_bytes()
    name = "Sample crop"
else:
    upload = st.file_uploader("Choose a 64 × 64 pixel crop", type=["png","jpg","jpeg"], help="Use a PNG or JPEG up to 2 MB. Images are processed on the app server.")
    if upload is None:
        st.info("Choose an image to preview it and compare the three models.")
        st.stop()
    raw, name = upload.getvalue(), upload.name

try:
    with Image.open(io.BytesIO(raw)) as opened:
        if opened.format not in ("PNG","JPEG") or opened.size != (64,64):
            st.warning(f"Your image is {opened.width} × {opened.height}. Choose a 64 × 64 PNG or JPEG crop.")
            st.stop()
        image = opened.convert("RGB")
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("This file could not be read as a PNG or JPEG.")
    st.stop()

digest = hashlib.sha256(raw).hexdigest()
with st.container(border=True):
    preview, controls = st.columns([1,4])
    preview.image(image, width=100)
    controls.subheader("Input crop")
    controls.caption(f"{name} · 64 × 64 pixels → 256 × 256 pixels")
    run = controls.button("Compare models", type="primary")
if run:
    try:
        with st.spinner("Reconstructing with SRGAN, SR3 and SwinIR…"):
            bundle = st.cache_resource(load_models)()
            st.session_state["result"] = (digest, reconstruct(image, bundle))
    except Exception as error:
        st.exception(error)
        st.stop()
saved = st.session_state.get("result")
if saved and saved[0] == digest:
    outputs = saved[1]
    st.subheader("Your reconstructions")
elif source == "Sample crop":
    outputs = {n:(ROOT/"examples"/f"{n}.png").read_bytes() for n in NAMES}
    st.subheader("Sample reconstructions")
    st.caption("Saved outputs for this sample. Select Compare models to run it live.")
else:
    st.stop()
descriptions = {"SRGAN":"Adversarial generator", "SR3":"Diffusion · 20 steps", "SwinIR":"Transformer"}
for column, model in zip(st.columns(3), NAMES):
    with column.container(border=True):
        st.subheader(model)
        st.caption(descriptions[model])
        st.image(outputs[model], use_container_width=True)
        st.download_button("Download PNG", outputs[model], file_name=f"{model}-256.png", mime="image/png", key=model)
st.caption("Each output is an estimate. Fine textures can differ from those in the original high-resolution image.")
