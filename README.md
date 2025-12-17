# 🫀 ECG Arrhythmia Analysis System

An end-to-end ECG Arrhythmia Analysis System that integrates signal processing, Transformer-based deep learning, and interactive visualization to detect, localize, and interpret abnormal cardiac rhythms from ECG signals.

---

## 🎥 Demo Video

A demonstration of the ECG arrhythmia classification system and LLM output
testing is available at the following link:

👉 [https://drive.google.com/file/d/XXXXXXXX/view](https://drive.google.com/file/d/19kcP2pCBIciRvlH24_Tml4GCzInWDCGL/view?usp=sharing)


## 📌 Project Overview

This project presents a complete pipeline for automated ECG analysis using records from the **MIT-BIH Arrhythmia Database**. The system performs beat segmentation, arrhythmia classification, abnormal segment localization, rhythm-level inference, and interactive visualization through a Streamlit web application.

The objective is to bridge the gap between raw ECG signals and clinically interpretable insights using modern deep learning and explainable visualization techniques.

⚠️ **For educational and research purposes only. Not a medical diagnostic device.**

---

## 🔍 Key Features

- ECG signal loading from the MIT-BIH Arrhythmia Database  
- R-peak–based heartbeat segmentation  
- Transformer-based beat-level arrhythmia classification  
- Automatic detection of abnormal ECG regions  
- Zoomed visualization of a representative abnormal segment  
- Rhythm-level inference (Normal, VEB, SVEB)  
- Interactive Streamlit web application  
- Modular and extensible design  

---

## 🧠 Deep Learning Models

### ECG Classification Model
- Transformer-based neural network
- Trained on segmented ECG beats
- Supports clinically meaningful arrhythmia classes
- Robust to class imbalance through GAN-augmented training data

### Large Language Model (LLM)
- Pretrained decoder-only Transformer: **TinyLlama‑1.1B‑Chat**
- Used for structured medical and machine learning explanations
- Prompt-based inference (no fine-tuning)
- Designed for future integration with ECG Transformer outputs

---

## 🖥️ Streamlit Application

The complete system is deployed using **Streamlit** (`app.py`), providing:
- ECG record selection
- Real-time model inference
- Abnormal segment detection and highlighting
- Zoomed visualization of pathological ECG regions
- Concise clinical interpretation

Screenshots of the interface are available in the `images/` directory.

---



## ⚙️ Installation & Requirements

pip install streamlit torch wfdb numpy matplotlib transformers

yaml
Copier le code

---

## ▶️ How to Run

streamlit run app.py


Make sure:
- `transformer_raw_gan.pth` is located in the project root
- Internet access is available for loading MIT-BIH records via `wfdb`

---

## 📊 Dataset

- **MIT-BIH Arrhythmia Database**
- Publicly available via PhysioNet
- Annotated ECG recordings with expert-labeled R-peaks

---

## 🚀 Future Work

- Integration of ECG Transformer outputs with the LLM
- Automatic generation of clinical ECG reports
- Support for additional arrhythmia types (AF, VT)
- Multi-lead ECG analysis
- Explainability via attention visualization
- Clinical-grade validation on larger datasets

---

## 👥 Contributors

- **Achref Elarbi** — 50%  
- **Sahar Bahloul** — 50%  

Both contributors worked jointly on all stages of the project, including data processing, model development, evaluation, visualization, deployment, and report writing.

---

## 📜 License

This project is intended for **academic and research use only**.
