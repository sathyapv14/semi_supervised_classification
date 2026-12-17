"""Streamlit app for the semi-supervised ResNet-18 animal classifier.

Run locally:   streamlit run app.py
"""
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from src.model import CLASSES, ENGLISH, find_checkpoints, load_model
from src.predict import predict_probs, top_k

MODELS_DIR = Path(__file__).parent / "models"

EMOJI = {"dog": "🐕", "horse": "🐎", "elephant": "🐘", "butterfly": "🦋", "chicken": "🐔",
         "cat": "🐈", "cow": "🐄", "sheep": "🐑", "spider": "🕷️", "squirrel": "🐿️"}

st.set_page_config(page_title="Animal Classifier", page_icon="🐾", layout="centered")
torch.set_num_threads(2)


# ---------------- Loading and prediction (cached) ----------------
@st.cache_resource            # load each model only once
def get_model(path: str):
    return load_model(path)


@st.cache_data(show_spinner=False)   # same image + same settings -> reuse the answer
def classify(image_bytes: bytes, model_paths: tuple, size: int, tta: bool, rotation: int = 0):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    if rotation:
        image = image.rotate(rotation, expand=True)
    models = [get_model(p) for p in model_paths]
    return predict_probs(models, image, size=size, tta=tta).numpy()


def confidence_label(p: float) -> str:
    if p >= 0.8:
        return ":green[High confidence]"
    if p >= 0.5:
        return ":orange[Medium confidence]"
    return ":red[Low confidence: this may not be one of the 10 animals]"


# ---------------- Sidebar ----------------
available = find_checkpoints(MODELS_DIR)
if not available:
    st.error(
        f"No model files found in `{MODELS_DIR}`.\n\n"
        "Copy `phase2_r1.pt`, `teacher_rot.pt` and/or `phase1_best.pt` "
        "from the `hv_ckpt` folder on Google Drive into the `models/` folder, then refresh."
    )
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    if len(available) > 1:
        chosen = st.multiselect("Models (more than one = ensemble)",
                                options=list(available), default=list(available))
    else:
        chosen = list(available)
        st.write(f"**Model:** {chosen[0]}")
    tta = st.toggle("Rotation averaging", value=True,
                    help="Predict on 4 rotations × horizontal flip and average the results.")
    size = st.select_slider("Input size (px)", options=[224, 256, 288], value=256,
                            help="The final model was tuned for 256.")
    st.divider()
    st.caption("Final submission: 3 models, rotation averaging, 256 px · "
               "**86.31%** test accuracy.")

if not chosen:
    st.warning("Pick at least one model in the sidebar.")
    st.stop()
model_paths = tuple(str(available[name]) for name in chosen)


# ---------------- Header ----------------
st.title("🐾 Animal Classifier")
st.caption("ResNet-18 trained with semi-supervised **Noisy Student** self-training · "
           "works on rotated and greyscale photos")
st.write(" ".join(f"{EMOJI[ENGLISH[c]]} {ENGLISH[c]}" for c in CLASSES))

# ---------------- Input ----------------
upload_tab, camera_tab = st.tabs(["📁 Upload a photo", "📷 Use camera"])
with upload_tab:
    uploaded = st.file_uploader("Upload an animal photo", label_visibility="collapsed",
                                type=["jpg", "jpeg", "png", "webp", "bmp"])
with camera_tab:
    snapped = st.camera_input("Take a photo", label_visibility="collapsed")

source = uploaded or snapped
if source is None:
    st.info("👆 Upload a photo or take one with your camera to get a prediction.")
    st.stop()

image_bytes = source.getvalue()
image = Image.open(BytesIO(image_bytes)).convert("RGB")

with st.spinner("Looking at your photo..."):
    probs = classify(image_bytes, model_paths, size, tta)

results = top_k(torch.from_numpy(probs), 3)
best_it, best_en, best_p = results[0]

# ---------------- Result ----------------
st.divider()
col_img, col_res = st.columns([1, 1], gap="large")
with col_img:
    st.image(image, width="stretch")
with col_res:
    st.markdown(f"## {EMOJI[best_en]} {best_en.capitalize()}")
    st.caption(f"Italian label: *{best_it}*")
    st.progress(best_p, text=f"Confidence: **{best_p:.1%}**")
    st.markdown(confidence_label(best_p))

    lines = [f"{EMOJI[en]} {en.capitalize()} — {p:.1%}" for _, en, p in results]
    st.markdown("**Top 3 guesses**  \n" + "  \n".join(lines))

# ---------------- Details ----------------
st.divider()
chart_tab, rot_tab, about_tab = st.tabs(["📊 All classes", "🔄 Rotation test", "ℹ️ About the model"])

with chart_tab:
    chart = pd.DataFrame({"animal": [ENGLISH[c] for c in CLASSES], "probability": probs})
    st.bar_chart(chart, x="animal", y="probability", horizontal=True,
                 sort="-probability", height=320)

with rot_tab:
    st.write("The test images were rotated by 90°, 180° or 270°, so the model was trained to "
             "handle any orientation. Here is your photo at all four rotations:")
    cols = st.columns(4)
    for col, angle in zip(cols, [0, 90, 180, 270]):
        p = classify(image_bytes, model_paths, size, tta, rotation=angle)
        i = int(p.argmax())
        en = ENGLISH[CLASSES[i]]
        with col:
            thumb = ImageOps.pad(image.rotate(angle, expand=True), (240, 240), color=(30, 41, 59))
            st.image(thumb, width="stretch")
            st.markdown(f"**{angle}°**  \n{EMOJI[en]} {en} · {p[i]:.0%}")
    if not tta:
        st.caption("Rotation averaging is off: predictions may change between rotations. "
                   "Turn it on in the sidebar to compare.")

with about_tab:
    st.markdown("""
**Task:** classify 10 animals using only ResNet-18, with **779 labelled** and
**14,800 unlabelled** images.

**Key finding:** the labelled photos were greyscale and upright, but the unlabelled and
test photos were in colour and rotated. The fix: convert everything to greyscale, train with
random 90° rotations, and average predictions over all 4 rotations.

**How it was trained (Noisy Student):**
1. Train a *teacher* model on the labelled images.
2. The teacher labels the unlabelled images; the most confident ~500 per class are kept.
3. A fresh *student* model trains on labelled + pseudo-labelled images, with heavy augmentation.

| Version | Test accuracy |
|---|---|
| Labelled data only | 80.46% |
| + unlabelled data (3-model ensemble) | **86.31%** |
""")
