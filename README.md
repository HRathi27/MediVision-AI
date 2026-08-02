<p align="center">
  <img src="assets/logo.png" alt="MediVision AI Logo" width="220"/>
</p>

<h1 align="center">
MediVision AI
</h1>

<p align="center">
<b>AI-Powered Pneumonia Detection from Chest X-ray Images</b>
</p>

<p align="center">
An end-to-end deep learning application that analyzes chest X-ray images and assists in pneumonia screening using a Convolutional Neural Network (CNN). The application provides instant predictions, clinical recommendations, and downloadable patient reports through an intuitive web interface.
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?style=for-the-badge&logo=streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green?style=for-the-badge&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)

</p>

---

## 🌐 Live Demo

> **Live Application:** *(https://medivision-ai-c22t.onrender.com)*

---
## 📖 Project Overview

**MediVision AI** is an AI-powered medical imaging application designed to assist in the early screening of **pneumonia** from **Chest X-ray (CXR) images**. The application leverages a Convolutional Neural Network (CNN) trained on labeled chest X-ray datasets to classify uploaded images as **Pneumonia** or **Normal**.

The primary objective of this project is to demonstrate the practical integration of **Deep Learning**, **Computer Vision**, and **Healthcare AI** into a complete, end-to-end application. Beyond prediction, MediVision AI provides a user-friendly web interface, AI-assisted clinical recommendations, downloadable patient reports, and cloud deployment for real-world accessibility.

Unlike a standalone machine learning notebook, this project covers the complete AI application lifecycle—from model training and inference to report generation and deployment—making it a comprehensive portfolio project.

---

### 🎯 Project Objectives

- Develop a CNN-based pneumonia detection model.
- Build a complete AI inference pipeline for Chest X-ray images.
- Provide a simple and intuitive interface for medical image analysis.
- Generate downloadable patient reports automatically.
- Demonstrate deployment of an end-to-end Deep Learning application.
- Showcase best practices in project architecture and software engineering.

---
## ✨ Key Features

- 🩺 **AI-Powered Pneumonia Detection**
- ⚡ **Fast Inference with Cached Model Loading**
- 📄 **Automatic PDF Patient Report Generation**
- 💡 **AI-Assisted Clinical Recommendations**
- ☁️ **Cloud Deployment on Render**
- 🧩 **Modular Project Architecture**
- 📷 **Medical Image Processing Pipeline**
- 🖥️ **Interactive Streamlit Interface**
- 🚀 **Production-Oriented Design**

---

# 📸 Application Preview

<table>
<tr>
<td align="center">

### 🏠 Home Interface

<img src="assets/screenshots/home.png" width="500"/>

</td>
<td align="center">

### 📤 Upload Chest X-ray

<img src="assets/screenshots/upload.png" width="450"/>

</td>
</tr>

<tr>
<td align="center">

### 🔴 Pneumonia Detection

<img src="assets/screenshots/pneumonia.png" width="450"/>

</td>
<td align="center">

### 🟢 Normal Detection

<img src="assets/screenshots/normal.png" width="450"/>

</td>
</tr>

<tr>
<td colspan="2" align="center">

### 📄 Generated Patient Report

<img src="assets/screenshots/report.png" width="700"/>

</td>
</tr>
</table>

---

# 🛠️ Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming Language | Python 3.11 |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Pillow |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Web Framework | Streamlit |
| PDF Generation | ReportLab |
| Deployment | Render |
| Version Control | Git & GitHub |

---
# 🏗️ Project Architecture

```text
                          MediVision AI

                      ┌─────────────────────┐
                      │  Chest X-ray Image  │
                      └──────────┬──────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │   Image Preprocessing   │
                    │ • Resize                │
                    │ • Normalize             │
                    │ • Tensor Conversion     │
                    └──────────┬──────────────┘
                               │
                               ▼
                    ┌────────────────────────────┐
                    │  CNN Deep Learning Model   │
                    │     (TensorFlow/Keras)     │
                    └──────────┬─────────────────┘
                               │
                      ┌────────┴────────────┐
                      ▼                     ▼
              ┌────────────────┐   ┌────────────────┐
              │   Pneumonia    │   │     Normal     │
              └────────┬───────┘   └────────┬───────┘
                       │                    │
                       └─────────┬──────────┘
                                 ▼
                    ┌──────────────────────────┐
                    │ AI Recommendation Engine │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │ PDF Report Generation      │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────────┐
                    │ Streamlit Web Application   │
                    └─────────────────────────────┘
```

---

# ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/HRathi27/MediVision-AI.git
```

### Navigate to the project

```bash
cd MediVision-AI
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run streamlitapp/streamlit_app.py
```

---
# ⚠️ Disclaimer

MediVision AI is intended for educational and research purposes only.

The predictions generated by this application should not be considered a medical diagnosis.

Always consult a qualified healthcare professional before making clinical decisions.

# Future Roadmap

✅ CNN Model

✅ PDF Reports

✅ Cloud Deployment

⬜ Multi-class Disease Detection

⬜ User Authentication

⬜ REST API

⬜ Docker Deployment

## 👨‍💻 Author

**Harsh Rathi**

AI | Machine Learning | Deep Learning

GitHub:
https://github.com/HRathi27

LinkedIn:
https://linkedin.com/in/harsh-rathi-71a717270