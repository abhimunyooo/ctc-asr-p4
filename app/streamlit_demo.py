# ============================================================
# streamlit_demo.py
# ============================================================
# A simple web app to demo the ASR model.
#
# Run with:  streamlit run app/streamlit_demo.py
#
# Features:
#   - Upload an audio file
#   - Choose greedy or beam decoding
#   - See the transcription
# ============================================================

import streamlit as st
import torch
import torchaudio
import sys, os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import build_model
from feature_extractor import extract_features
from decoder import greedy_decode, beam_search_decode
from tokenizer import BLANK_IDX

# ============================================================
# Page Config
# ============================================================
st.set_page_config(page_title="CTC ASR Demo", page_icon="🎙️")
st.title("🎙️ CTC Speech Recognition Demo")
st.markdown("Upload a `.wav` or `.flac` file and see it transcribed!")

# ============================================================
# Load Model (cached so it's only loaded once)
# ============================================================

@st.cache_resource
def load_model(checkpoint_path):
    device = torch.device("cpu")  # CPU for demo
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get('config', {'hidden_size': 256, 'num_layers': 2})
    model = build_model(
        hidden_size = config['hidden_size'],
        num_layers  = config['num_layers'],
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

# ============================================================
# UI
# ============================================================

checkpoint_path = st.sidebar.text_input(
    "Checkpoint path",
    value="./checkpoints/model.pt"
)

if os.path.exists(checkpoint_path):
    model = load_model(checkpoint_path)
    st.sidebar.success("✅ Model loaded!")
else:
    st.sidebar.error("❌ No checkpoint found. Train the model first.")
    st.stop()

# Decode method selector
decode_method = st.radio(
    "Decoding method",
    ["Greedy", "Beam Search"],
    horizontal=True
)

beam_width = 5
if decode_method == "Beam Search":
    beam_width = st.slider("Beam width", min_value=1, max_value=20, value=5)

# File upload
uploaded_file = st.file_uploader("Upload audio file", type=["wav", "flac", "mp3"])

if uploaded_file is not None:
    # Save to temp file (torchaudio needs a file path)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Play audio
    st.audio(uploaded_file)

    # Load and process
    with st.spinner("Transcribing..."):
        waveform, sample_rate = torchaudio.load(tmp_path)
        features = extract_features(waveform, sample_rate)  # [T, 80]

        with torch.no_grad():
            log_probs = model(features.unsqueeze(0))  # [1, T, vocab]
            log_probs = log_probs.squeeze(0)          # [T, vocab]

        if decode_method == "Greedy":
            result = greedy_decode(log_probs)
        else:
            result = beam_search_decode(log_probs, beam_width=beam_width)

    st.subheader("Transcription")
    st.success(result if result else "(empty — model may need more training)")

    os.unlink(tmp_path)  # cleanup temp file

st.divider()
st.caption("Project 2 — CTC ASR | Built with PyTorch + torchaudio + Streamlit")