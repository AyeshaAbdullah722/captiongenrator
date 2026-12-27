import streamlit as st
from PIL import Image
import torch
import re
from transformers import BlipProcessor, BlipForConditionalGeneration
from nltk.tokenize import word_tokenize
import nltk

st.set_page_config(page_title="Image Caption Studio", page_icon="🖼️", layout="wide")

# Download required NLTK tokenizer data on first launch.
@st.cache_resource
def ensure_nltk():
    for package in ("punkt", "punkt_tab"):
        try:
            nltk.download(package, quiet=True)
        except Exception:
            pass
    return True

@st.cache_resource
def load_blip():
    model_name = "Salesforce/blip-image-captioning-large"
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return processor, model, device

NOISE_WORDS = {"arafed", "araffe", "arafe", "araffed", "arrafed", "arafly"}

def clean_caption(caption):
    try:
        tokens = [t for t in word_tokenize(caption.lower()) if t.isalpha() and t not in NOISE_WORDS]
    except Exception:
        tokens = re.findall(r"[a-z]+", caption.lower())
        tokens = [t for t in tokens if t not in NOISE_WORDS]
    tokens = [t for i, t in enumerate(tokens) if i == 0 or t != tokens[i - 1]]
    if tokens[:2] in (["there", "is"], ["there", "are"]):
        tokens = tokens[2:]
    for i in range(len(tokens) - 1):
        if tokens[i] in ("a", "an"):
            tokens[i] = "an" if tokens[i + 1][0] in "aeiou" else "a"
    return " ".join(tokens).capitalize()

def generate_caption(image, beams, max_words):
    processor, model, device = load_blip()
    inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            num_beams=beams,
            max_new_tokens=max_words,
            repetition_penalty=1.3
        )
    raw = processor.decode(output_ids[0], skip_special_tokens=True)
    return clean_caption(raw)

st.markdown("""
<style>
.main {background: linear-gradient(180deg, #f5f8ff 0%, #ffffff 70%);}
.hero {padding: 1.3rem 1.5rem; border-radius: 20px; background: linear-gradient(120deg,#14213d,#315c9b); color:white;}
.hero h1 {color:white; margin-bottom:.2rem;}
.hero p {color:#e3edff; margin:0;}
.caption-card {padding:1.1rem 1.25rem; background:#eef5ff; border-left:5px solid #3468b2; border-radius:12px; font-size:1.25rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🖼️ Image Caption Studio</h1>
  <p>AI-powered image description using BLIP Transformer and NLTK text cleaning.</p>
</div>
""", unsafe_allow_html=True)

st.write("")
left, right = st.columns([1, 1.15], gap="large")

with left:
    st.subheader("Upload your image")
    uploaded = st.file_uploader("Choose an image (JPG, JPEG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Your uploaded image", use_container_width=True)
    else:
        st.info("Upload a picture to generate its caption.")

with right:
    st.subheader("Caption settings")
    beams = st.slider("Beam Search (number of beams)", min_value=1, max_value=8, value=5)
    max_words = st.slider("Maximum caption length", min_value=10, max_value=50, value=30)
    st.caption("Higher beam values may improve caption quality but can take longer.")
    run = st.button("✨ Generate Caption", type="primary", use_container_width=True, disabled=uploaded is None)

    if run and uploaded:
        ensure_nltk()
        with st.spinner("Loading AI model and analyzing the image... (first run downloads model weights)"):
            try:
                caption = generate_caption(image, beams, max_words)
                st.success("Caption generated!")
                st.markdown(f'<div class="caption-card">“{caption}”</div>', unsafe_allow_html=True)
                st.download_button("⬇️ Download caption (.txt)", data=caption, file_name="image_caption.txt", mime="text/plain")
            except Exception as e:
                st.error("Caption generation failed. Check internet connection and installed packages.")
                st.exception(e)

st.divider()
st.markdown("### About this project")
a, b, c = st.columns(3)
a.metric("AI Model", "BLIP Large")
b.metric("NLP Library", "NLTK")
c.metric("Caption Method", "Beam Search")
st.caption("Academic project demo. Model downloads from Hugging Face on the first launch; an internet connection is needed.")
