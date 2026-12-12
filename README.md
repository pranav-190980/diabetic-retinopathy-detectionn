# 🧠 Diabetic Retinopathy Detection & Classification Using Deep Learning

\<p align="center">   \*\*An AI-powered computer vision project for automated detection and severity classification of Diabetic Retinopathy from retinal fundus images.\*\* \</p>

\<p align="center">   ![Python]\([https://img.shields.io/badge/Python-3.x-blue?logo=python](https://img.shields.io/badge/Python-3.x-blue?logo=python))   ![PyTorch]\([https://img.shields.io/badge/Framework-PyTorch-orange?logo=pytorch](https://img.shields.io/badge/Framework-PyTorch-orange?logo=pytorch))   ![Deep Learning]\([https://img.shields.io/badge/Domain-Deep%20Learning-purple](https://img.shields.io/badge/Domain-Deep%20Learning-purple))   ![Computer Vision]\([https://img.shields.io/badge/Field-Computer%20Vision-green](https://img.shields.io/badge/Field-Computer%20Vision-green)) \</p>

## 📌 Project Overview

Diabetic Retinopathy (DR) is a diabetes-related eye disease that can lead to vision impairment and blindness if not identified at an early stage. Manual examination of retinal fundus images requires specialized expertise and can be time-consuming.

This project explores a deep learning-based approach to automate the detection and classification of Diabetic Retinopathy using retinal fundus images.

The proposed approach combines **U-Net for retinal image segmentation** with deep learning-based classification models, including **EfficientNetB0 and ResNet50**, to identify disease severity across five stages.

The primary objective is to develop a computer vision pipeline that improves the consistency and efficiency of retinal image analysis.

## 🎯 Project Objectives

- Develop an automated pipeline for detecting Diabetic Retinopathy from retinal fundus images.
- Apply image preprocessing techniques to improve image quality and model performance.
- Use U-Net architecture for image segmentation and extraction of relevant retinal regions.
- Implement deep learning classification models to identify different DR severity levels.
- Evaluate model performance using standard classification metrics.
- Explore the application of deep learning in medical image analysis.

## 🏗️ System Architecture & Methodology

The project follows a modular deep learning pipeline consisting of the following stages:

### 1. Data Collection

The project utilizes publicly available retinal fundus image datasets:

- **APTOS 2019 Blindness Detection Dataset**
- **IDRiD (Indian Diabetic Retinopathy Image Dataset)**

These datasets provide retinal images with associated diabetic retinopathy severity annotations.

### 2. Image Preprocessing

Preprocessing is performed to improve image quality and ensure consistency before model training.

Key preprocessing operations include:

- Image resizing and normalization.
- Noise reduction and image enhancement.
- Contrast enhancement to improve retinal feature visibility.
- Dataset preparation and label mapping.
- Training and validation data preparation.

### 3. Retinal Image Segmentation – U-Net

U-Net is used as the segmentation architecture to identify relevant retinal structures and regions of interest.

Key aspects:

- Encoder-decoder architecture with skip connections.
- Extraction of spatial features from retinal images.
- Segmentation of relevant image regions.
- Improved focus on important retinal structures.

### 4. DR Classification – EfficientNetB0 & ResNet50

Deep learning-based classification architectures are used to identify the severity of Diabetic Retinopathy.

**EfficientNetB0**

- Utilizes compound scaling to balance network depth, width and resolution.
- Extracts discriminative visual features from retinal images.
- Provides an efficient architecture for image classification.

**ResNet50**

- Uses residual connections to facilitate deeper feature learning.
- Helps capture complex visual patterns in retinal images.
- Supports robust feature extraction for disease classification.

The classification task covers five DR severity categories:

| Class | Severity Level   |
| ----- | ---------------- |
| 0     | No DR            |
| 1     | Mild             |
| 2     | Moderate         |
| 3     | Severe           |
| 4     | Proliferative DR |

### 5. Model Evaluation

The trained models are evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics help assess classification performance across different disease severity levels.

## 🛠️ Technology Stack

| Category                     | Technologies                    |
| ---------------------------- | ------------------------------- |
| Programming Language         | Python                          |
| Deep Learning                | PyTorch                         |
| Computer Vision              | OpenCV                          |
| Neural Network Architectures | U-Net, EfficientNetB0, ResNet50 |
| Data Processing              | NumPy, Pandas                   |
| Model Evaluation             | Scikit-learn                    |
| Image Processing             | PIL, OpenCV                     |
| Version Control              | Git, GitHub                     |

## 📂 Project Structure

```text
diabetic-retinopathy-detectionn/
│
├── data/
│   └── Dataset and processed image data
│
├── models/
│   └── Model architectures and saved weights
│
├── train/
│   └── Model training scripts
│
├── inference/
│   └── Prediction and inference scripts
│
├── utils/
│   └── Preprocessing and helper functions
│
├── outputs/
│   └── Training results and prediction outputs
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.x
- Git
- pip
- CUDA-enabled GPU (recommended for faster training)

### Step 1: Clone the Repository

```bash
git clone https://github.com/pranav-190980/diabetic-retinopathy-detectionn.git

cd diabetic-retinopathy-detectionn
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download the required retinal fundus image datasets and organize the images and annotations according to the data-loading configuration used in the training scripts.

### Step 5: Train the Model

```bash
python train/train_classification.py
```

### Step 6: Run Inference

```bash
python inference/predict.py
```

## 📊 Results & Performance

Model performance should be evaluated using a consistent validation or test dataset.

| Evaluation Metric | Result             |
| ----------------- | ------------------ |
| Accuracy          | Add measured value |
| Precision         | Add measured value |
| Recall            | Add measured value |
| F1-Score          | Add measured value |

**Note:** Replace the placeholders with actual evaluation results from your trained models. Do not report estimated or unverified performance values.

## 📸 Sample Predictions

Add actual prediction outputs and relevant segmentation visualizations to demonstrate the model's performance.

Suggested visuals:

- Original retinal fundus image.
- U-Net segmentation output.
- Classification prediction.
- Confusion matrix.
- Training and validation accuracy/loss curves.

Example:

```markdown
![Sample Prediction](outputs/results/sample.png)
```

## 🔍 Key Technical Highlights

- Designed a modular deep learning workflow for retinal image analysis.
- Applied U-Net-based segmentation for extracting relevant retinal regions.
- Explored EfficientNetB0 and ResNet50 architectures for multi-class image classification.
- Implemented image preprocessing and data preparation workflows.
- Evaluated model performance using classification metrics and confusion matrices.
- Organized the implementation into separate training, inference, model and utility modules.

## 🚀 Future Enhancements

- Experiment with attention-based segmentation architectures.
- Improve model generalization through data augmentation and transfer learning.
- Explore model optimization for faster inference.
- Develop a user-friendly interface for uploading retinal images and viewing predictions.
- Investigate model explainability techniques such as Grad-CAM.
- Evaluate performance across diverse retinal image datasets.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. It is not a clinically validated diagnostic system and should not be used as a replacement for professional medical evaluation.

## 👨‍💻 Author

**Pranav Patil**

Computer Engineering Graduate | Application Developer | AI & Software Engineering Enthusiast

- GitHub: [https://github.com/pranav-190980](https://github.com/pranav-190980)
- LinkedIn: Add your LinkedIn profile URL

---

⭐ If you find this project interesting, feel free to star the repository!
