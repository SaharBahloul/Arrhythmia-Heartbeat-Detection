# 🫀 ECG Arrhythmia Analysis System

An end-to-end ECG Arrhythmia Analysis System that integrates **signal processing**, **Transformer-based deep learning**, **GAN-based data augmentation**, and **interactive visualization** to detect, localize, and interpret abnormal cardiac rhythms from ECG signals.

⚠️ *For educational and research purposes only. Not a medical diagnostic device.*

---

## 🎥 Demo Video
A demonstration of the ECG arrhythmia classification system and LLM output testing is available at:  
👉[https://drive.google.com/file/d/XXXXXXXX/view](https://drive.google.com/file/d/19kcP2pCBIciRvlH24_Tml4GCzInWDCGL/view?usp=sharing)

---

## 📌 Project Overview

This project presents a complete pipeline for automated ECG analysis using records from the **MIT-BIH Arrhythmia Database**. The system transforms raw ECG signals into clinically interpretable insights through:

- Signal inspection and preprocessing  
- Beat segmentation using annotated R-peaks  
- Transformer-based beat classification  
- GAN-based data augmentation for minority classes  
- Abnormal segment localization  
- Rhythm-level inference  
- Interactive visualization via Streamlit  

The objective is to bridge the gap between raw ECG data and explainable, interpretable AI-driven cardiac analysis.

---

## 🔍 Key Features

- ECG loading from the **MIT-BIH Arrhythmia Database**  
- R-peak–based heartbeat segmentation  
- Raw, clean, and mixed beat preprocessing pipelines  
- Label standardization to AAMI heartbeat classes  
- GAN-based synthetic beat generation for class imbalance  
- Transformer-based beat-level arrhythmia classification  
- Automatic detection of abnormal ECG regions  
- Zoomed visualization of representative abnormal segments  
- Rhythm-level inference (Normal, VEB, SVEB)  
- Interactive Streamlit web application (`app.py`)  
- Modular and extensible system design  

---

## 🧠 Deep Learning Models

### 🔹 ECG Classification Model
- Transformer-based neural network  
- Trained on segmented ECG beats (fixed-length windows)  
- Learns temporal dependencies in ECG morphology  
- Supports multiple clinically meaningful arrhythmia classes  
- Robust inference on noisy and mixed signals  

### 🔹 GAN for Data Augmentation
- Generative Adversarial Network trained on ECG beats  
- Used to synthesize realistic heartbeats for minority classes  
- Addresses severe class imbalance in arrhythmia datasets  
- Improves classifier generalization and sensitivity to rare events  
- Augmented data combined with real beats during training  

### 🔹 Large Language Model (LLM)
- Pretrained decoder-only Transformer: **TinyLlama‑1.1B‑Chat**  
- Used for structured explanations of ML/medical concepts  
- Prompt-based inference (no fine-tuning)  
- Demonstrated via notebook for clean output generation  
- Designed for future integration with ECG Transformer outputs to produce automated clinical reports  

---

## 🧪 Data Preprocessing & Normalization

The ECG beats undergo multiple preprocessing strategies:

- **Raw beats:** Original segmented heartbeats  
- **Clean beats:** Denoised using NeuroKit ECG cleaning methods  
- **Mixed beats:** Combination of raw and clean beats to improve robustness  

Additional steps include:
- Amplitude normalization  
- Fixed-length padding/truncation  
- Removal of non-beat annotations  
- Label encoding into AAMI-compatible heartbeat classes  

These steps ensure consistent model input and improved training stability.

---

## 🖥️ Streamlit Application

The complete system is deployed using **Streamlit** (`app.py`), providing:

- ECG record selection from MIT-BIH  
- Real-time beat segmentation and inference  
- Detection and highlighting of abnormal ECG regions  
- Zoomed visualization of a representative pathological segment  
- Display of detected abnormality type (e.g., VEB, SVEB)  
- Rhythm-level interpretation summary  
- Clean, user-friendly clinical demo interface  

Screenshots of the interface are available in the `images/` directory.

---

## ⚙️ Installation & Requirements
pip install streamlit torch wfdb numpy matplotlib neurokit2 transformers
▶️ How to Run
bash
Copier le code
streamlit run app.py
Make sure:

transformer_raw_gan.pth is in the project root

Internet access is available (for PhysioNet loading via wfdb)

---

## 📊 Dataset
MIT-BIH Arrhythmia Database

Publicly available via PhysioNet

Expert-annotated ECG recordings with R-peaks and beat labels

Widely used benchmark for arrhythmia research

---

## 🚀 Future Work
Tight integration of ECG Transformer outputs with the LLM

Automatic generation of full clinical ECG reports

Support for additional arrhythmias (AF, VT, etc.)

Multi-lead (12-lead) ECG analysis

Attention-based explainability visualization

Edge deployment for wearable devices

Clinical-grade validation on large patient cohorts

---

## 👥 Contributors
Achref Elarbi — 50%

Sahar Bahloul — 50%

Both contributors worked jointly on all stages of the project, including:

Pipeline design

Data loading and preprocessing

Beat segmentation and labeling

GAN-based augmentation

Transformer model development

Evaluation and visualization

Streamlit deployment

Report writing and documentation

---

## 📜 License
This project is intended for academic and research use only.
Not approved for clinical or diagnostic use.

