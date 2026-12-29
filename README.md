# MediVision AI 🩺
### AI-Powered Pneumonia Detection from Chest X-Ray Images

MediVision AI is a deep learning-based medical image analysis application designed to assist in the preliminary identification of pneumonia from chest X-ray images. It uses a two-stage classification pipeline to validate uploaded images and classify valid chest X-rays as **NORMAL** or **PNEUMONIA**.

The application integrates EfficientNetB0-based models with a Streamlit interface, allowing users to upload images, view prediction results and generate PDF reports.

---

## 📌 Project Overview

Pneumonia is a respiratory infection that can cause abnormalities in lung regions visible through chest X-ray images. MediVision AI explores the use of deep learning and computer vision techniques to identify patterns associated with pneumonia.

The system follows a two-stage approach:

1. **Chest X-ray Validation:** Determines whether the uploaded image is a chest X-ray or a non-chest image.
2. **Pneumonia Classification:** Classifies a valid chest X-ray into NORMAL or PNEUMONIA.

This validation stage helps prevent unrelated images from being passed directly to the pneumonia classification model.

---

## ⚙️ System Architecture

```text
              User
                |
                v
         Upload X-ray Image
                |
                v
       Chest X-ray Validation
          (Stage 1 Model)
                |
          +-----+-----+
          |           |
          v           v
        CHEST      NON-CHEST
          |           |
          v           v
Image Preprocessing Reject Image
          |
          v
  Pneumonia Classification
       (Stage 2 Model)
          |
     +----+-----+
     |          |
     v          v
   NORMAL    PNEUMONIA
     |          |
     +----+-----+
          |
          v
     Display Result
          |
          v
    Generate PDF Report
```

### Stage 1: Chest X-ray Validation

The first model checks whether the uploaded image belongs to the CHEST or NON-CHEST category.

- **CHEST:** The image is accepted for further analysis.
- **NON-CHEST:** The image is rejected and is not passed to the pneumonia classifier.

### Stage 2: Pneumonia Classification

The second model uses EfficientNetB0 with transfer learning to classify valid chest X-ray images into:

- **NORMAL:** The model classifies the image as normal.
- **PNEUMONIA:** The model classifies the image as showing patterns associated with pneumonia.

---

## ✨ Key Features

- Two-stage deep learning classification pipeline.
- Chest X-ray validation to filter unrelated images.
- Pneumonia classification using EfficientNetB0.
- Interactive Streamlit-based user interface.
- Image upload and prediction functionality.
- Automated PDF report generation.
- Simple and user-friendly interface.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11.9 | Primary programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| EfficientNetB0 | Image feature extraction and classification |
| Scikit-learn | Machine learning evaluation |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization |
| ReportLab | PDF report generation |

---

## 💻 Installation and Setup

### Prerequisites

- Python 3.11.9
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/HRathi27/MediVision-AI.git
cd MediVision-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run streamlitapp/streamlit_app_hybrid.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 📸 Application Screenshots

## 📸 Application Screenshots

Explore the MediVision AI application interface and its key functionalities.

<table>
  <tr>
    <td align="center" width="50%">
      <h3>Dashboard</h3>
      <img src="assets/screenshots/Homepage.jpeg" width="420"  alt="MediVision AI Dashboard">
      <p><sub>Main dashboard and application overview</sub></p>
    </td>
    <td align="center" width="50%">
      <h3>New Analysis</h3>
      <img src="assets/screenshots/Analysis.jpeg" width="420" alt="New Analysis">
      <p><sub>Upload a chest X-ray image for analysis</sub></p>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <h3>Image Upload</h3>
      <img src="assets/screenshots/Uploading.jpeg" width="420" height="200" alt="Image Upload">
      <p><sub>Preview uploaded X-ray image</sub></p>
    </td>
    <td align="center" width="50%">
      <h3>Analysis Result</h3>
      <img src="assets/screenshots/Result.jpeg" width="420" height="200"alt="Analysis Result">
      <p><sub>Classification result and report details</sub></p>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <h3>Image Validation</h3>
      <img src="assets/screenshots/filter.jpeg" width="420" alt="Image Validation">
      <p><sub>Non-chest image validation and rejection</sub></p>
    </td>
    <td align="center" width="50%">
      <h3>About MediVision AI</h3>
      <img src="assets/screenshots/About.jpeg" width="420" alt="About MediVision AI">
      <p><sub>Project information and system overview</sub></p>
    </td>
  </tr>
</table>

---

## 🔬 Future Improvements

- Expand the classification system to identify additional lung diseases.
- Train and evaluate models using larger and more diverse datasets.
- Improve generalization across different imaging devices and clinical environments.
- Explore explainable AI techniques to visualize image regions influencing predictions.
- Improve application security and explore secure deployment options.
- Conduct further evaluation and clinical validation with medical professionals.

---

## ⚠️ Limitations and Disclaimer

MediVision AI is an educational and research prototype developed to demonstrate the application of deep learning in medical image analysis.

The predictions generated by this application are not medical diagnoses and should not be used as a substitute for professional medical advice, radiological interpretation or clinical evaluation.

The system has not undergone clinical validation and may produce incorrect predictions.

---

## 👨‍💻 Author

**Harsh Rathi**

B.Tech – Computer Science and Engineering  
Specialization: Data Science and Artificial Intelligence

**GitHub:** [HRathi27](https://github.com/HRathi27)

---

## ⭐ Acknowledgements

This project was developed as part of an academic project to explore deep learning, transfer learning and computer vision applications in healthcare-related image analysis.
