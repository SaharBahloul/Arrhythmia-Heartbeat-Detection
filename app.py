# ============================================================
# ECG Arrhythmia Analysis System — Final Clinical Demo Version
# ============================================================

import streamlit as st
import wfdb
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os

# ============================
# STREAMLIT CONFIG
# ============================
st.set_page_config(
    page_title="ECG Arrhythmia Analyzer",
    layout="wide"
)

st.markdown("""
<style>
.big-title {font-size:40px; font-weight:700;}
.subtle {color:#6c757d;}
</style>
""", unsafe_allow_html=True)

# ============================
# MODEL (MATCHES CHECKPOINT)
# ============================
class ECGTransformer(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        self.input_proj = nn.Linear(1, 128)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=8,
            dim_feedforward=512,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)     # (B, 250, 1)
        x = self.input_proj(x)     # (B, 250, 128)
        x = self.transformer(x)    # (B, 250, 128)
        x = x.mean(dim=1)
        return self.classifier(x)

# ============================
# HEADER
# ============================
st.markdown("<div class='big-title'>🫀 ECG Arrhythmia Analysis System</div>", unsafe_allow_html=True)
st.markdown("<p class='subtle'>Transformer‑based ECG analysis (MIT‑BIH)</p>", unsafe_allow_html=True)
st.info("⚠️ Educational use only — not a medical diagnostic device.")

# ============================
# LOAD MODEL
# ============================
MODEL_PATH = "transformer_raw_gan.pth"
assert os.path.exists(MODEL_PATH), "❌ Model file not found!"

@st.cache_resource
def load_model():
    model = ECGTransformer()
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model_dict = model.state_dict()

    filtered = {
        k: v for k, v in checkpoint.items()
        if k in model_dict and v.shape == model_dict[k].shape
    }

    model_dict.update(filtered)
    model.load_state_dict(model_dict)
    model.eval()
    return model

model = load_model()

# ============================
# SIDEBAR
# ============================
st.sidebar.header("⚙️ Configuration")
record_id = st.sidebar.selectbox(
    "MIT‑BIH Record",
    ["100", "101", "103", "105", "109", "111", "118", "200", "202", "232"]
)
run = st.sidebar.button("🔍 Run Analysis", use_container_width=True)

# ============================
# PIPELINE
# ============================
if run:
    # -------- Load ECG --------
    record = wfdb.rdrecord(record_id, pn_dir="mitdb")
    annotation = wfdb.rdann(record_id, "atr", pn_dir="mitdb")

    ecg = record.p_signal[:, 0]
    r_peaks = annotation.sample

    # -------- Beat Segmentation --------
    beats, valid_r = [], []
    for r in r_peaks:
        if r - 100 >= 0 and r + 150 < len(ecg):
            beats.append(ecg[r - 100:r + 150])
            valid_r.append(r)

    beats = np.array(beats)

    col1, col2, col3 = st.columns(3)
    col1.metric("Detected Beats", len(beats))
    col2.metric("Signal Length", f"{len(ecg)} samples")
    col3.metric("Sampling Rate", f"{record.fs} Hz")

    # -------- Classification --------
    with torch.no_grad():
        X = torch.tensor(beats, dtype=torch.float32).unsqueeze(1)
        preds = torch.argmax(model(X), dim=1).numpy()

    # Model → Clinical labels
    class_map = {
        0: "Normal",
        4: "Fusion Beat",
        8: "SVEB",
        12: "VEB"
    }
    labels = np.array([class_map.get(p, "Other") for p in preds])

    # ============================
    # BUILD ABNORMAL REGIONS
    # ============================
    abnormal_regions = []
    start, prev_r = None, None
    region_labels = []

    for i, lab in enumerate(labels):
        if lab != "Normal":
            r = valid_r[i]
            if start is None:
                start = r - 100
                region_labels = [lab]
            elif r - prev_r > 300:
                abnormal_regions.append(
                    (start, prev_r + 150, max(set(region_labels), key=region_labels.count))
                )
                start = r - 100
                region_labels = [lab]
            else:
                region_labels.append(lab)
            prev_r = r
        else:
            if start is not None:
                abnormal_regions.append(
                    (start, prev_r + 150, max(set(region_labels), key=region_labels.count))
                )
                start, prev_r, region_labels = None, None, []

    if start is not None:
        abnormal_regions.append(
            (start, prev_r + 150, max(set(region_labels), key=region_labels.count))
        )

    # ============================
    # SELECT ONE REPRESENTATIVE REGION
    # ============================
    selected_region = None
    if abnormal_regions:
        selected_region = max(
            abnormal_regions,
            key=lambda x: x[1] - x[0]  # longest region
        )

    # ============================
    # FULL ECG WITH ONE HIGHLIGHT
    # ============================
    st.header("🚨 Detected Abnormal ECG Segment")

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(ecg, color="black", alpha=0.7)

    if selected_region:
        start, end, _ = selected_region
        ax.axvspan(start, end, color="red", alpha=0.3)

    ax.set_xlabel("Samples")
    ax.set_ylabel("Amplitude")
    ax.set_title("ECG Signal with Detected Abnormal Segment")
    st.pyplot(fig)

    # ============================
    # ZOOMED VIEW
    # ============================
    if selected_region:
        st.header("🔍 Zoomed View of Abnormal Segment")

        start, end, label = selected_region
        margin = 2000
        zs = max(0, start - margin)
        ze = min(len(ecg), end + margin)

        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(ecg[zs:ze], color="#0d6efd")
        ax.axvspan(start - zs, end - zs, color="red", alpha=0.35)
        ax.set_title("Zoomed ECG Segment")
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)

        # ============================
        # CLINICAL INTERPRETATION
        # ============================
        st.header("🩺 Clinical Interpretation")

        explanation_map = {
            "VEB": "Ventricular Ectopic Beats detected, indicating premature ventricular activation.",
            "SVEB": "Supraventricular Ectopic Beats detected, suggesting abnormal atrial activity.",
            "Fusion Beat": "Fusion beats detected, caused by simultaneous normal and ectopic activation.",
            "Other": "Abnormal cardiac activity detected by the model."
        }

        st.warning(f"**Detected Condition:** {label}")
        st.write(explanation_map.get(label, "Abnormal cardiac rhythm detected."))

    else:
        st.success("No abnormal ECG segment detected.")
