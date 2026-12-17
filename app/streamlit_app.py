from pathlib import Path

import streamlit as st
from PIL import Image

from classifier import PneumoniaClassifier

EXAMPLES = sorted((Path(__file__).parent / "examples").glob("*.jpeg"))

st.set_page_config(page_title="Pneumonia Detection", page_icon="🩻")
st.title("🩻 Pneumonia Detection on Chest X-Rays")
st.warning("Student project for demonstration. Not a medical device: do not use it for a diagnosis.")


@st.cache_resource
def get_classifier():
    return PneumoniaClassifier()


source = st.radio("X-ray", ["Example", "Upload"], horizontal=True)
if source == "Example":
    file = st.selectbox("Example", EXAMPLES, format_func=lambda p: p.stem.replace("_", " "))
else:
    file = st.file_uploader("Chest X-ray", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file)
    score = get_classifier().predict(image)
    st.image(image, width=400)
    st.subheader("Pneumonia suspected" if score >= 0.5 else "No pneumonia found")
    st.progress(score, text=f"Pneumonia score: {score:.0%}")

st.caption(
    "On the 624 test images the model finds almost every pneumonia, "
    "but also reports about half of the normal X-rays as pneumonia."
)
